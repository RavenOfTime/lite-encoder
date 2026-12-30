//! One slice: a rectangle of the picture that is coded by itself (RFC 9043, 4.5
//! to 4.9).

use super::config::{Coder, Config, QuantSet};
use super::planar::{Colours, Layout};
use super::range::{Moves, RangeDecoder, RangeEncoder, States, FRESH};
use crate::avx2::{self, Kernel};
use super::rice::{self, BitReader, Course, Run};

/// The part of a picture that a slice has, in samples of luma.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Area {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Area {
    /// What `count` places from `place` on are in a raster of `raster` places
    /// over a picture of this size.
    pub fn in_raster(place: [u32; 2], count: [u32; 2], raster: (u32, u32), size: (usize, usize)) -> Area {
        let edge = |place: u32, raster: u32, size: usize| {
            (u64::from(place) * size as u64 / u64::from(raster)) as usize
        };
        let (x, y) = (edge(place[0], raster.0, size.0), edge(place[1], raster.1, size.1));
        Area {
            x,
            y,
            width: edge(place[0] + count[0], raster.0, size.0) - x,
            height: edge(place[1] + count[1], raster.1, size.1) - y,
        }
    }

    /// Where the samples of a plane are, and how many.
    pub fn in_plane(self, layout: Layout, plane: usize) -> Area {
        let (across, down) = layout.shifts(plane);
        let (width, height) = layout.plane_size(plane, (self.width, self.height));
        Area { x: self.x >> across, y: self.y >> down, width, height }
    }
}

/// What a slice says about itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// The first place in the raster, and how many places.
    pub place: [u32; 2],
    pub count: [u32; 2],
    /// The set of each kind of plane.
    pub sets: [usize; 3],
}

impl Header {
    /// That of the only slice in versions 0 and 1.
    pub const WHOLE: Header = Header { place: [0; 2], count: [1; 2], sets: [0; 3] };

    /// `None` if it is damaged.
    pub fn read(coder: &mut RangeDecoder, config: &Config) -> Option<Header> {
        let usual = &config.moves;
        let mut states = FRESH;
        let mut number = || coder.unsigned(usual, &mut states);
        let place = [number()?, number()?];
        let count = [number()?.checked_add(1)?, number()?.checked_add(1)?];
        let fits = |i: usize, raster: u32| place[i].checked_add(count[i]).is_some_and(|end| end <= raster);
        if !fits(0, config.raster.0) || !fits(1, config.raster.1) {
            return None;
        }
        let mut sets = [0; 3];
        for set in &mut sets[..config.plane_kinds()] {
            *set = number()? as usize;
            config.sets.get(*set)?;
        }
        // Which field comes first, and the shape of a pixel. The container has
        // both.
        for _ in 0..3 {
            number()?;
        }
        Some(Header { place, count, sets })
    }

    /// `shape` is that of a pixel, its width and its height.
    pub fn write(&self, coder: &mut RangeEncoder, config: &Config, shape: [u32; 2]) {
        let mut states = FRESH;
        let sets = self.sets[..config.plane_kinds()].iter().map(|&set| set as u32);
        let numbers = [self.place[0], self.place[1], self.count[0] - 1, self.count[1] - 1];
        // Nothing is said about fields.
        for number in numbers.into_iter().chain(sets).chain([0]).chain(shape) {
            coder.unsigned(&config.moves, &mut states, number);
        }
    }
}

/// What a slice has learned, which the same slice of the next picture goes on
/// with unless that is a key picture.
#[derive(Debug, Clone)]
pub enum Learned {
    Range(Vec<Vec<States>>),
    Rice(Vec<Vec<Course>>),
}

impl Learned {
    /// How each key picture begins. Takes the memory of `old`, if there is any.
    pub fn new(config: &Config, header: &Header, old: Option<Learned>) -> Learned {
        let sets = || header.sets[..config.plane_kinds()].iter();
        match config.coder {
            Coder::Range => {
                let mut kinds = match old {
                    Some(Learned::Range(kinds)) => kinds,
                    _ => Vec::new(),
                };
                kinds.resize_with(config.plane_kinds(), Vec::new);
                for (states, &set) in kinds.iter_mut().zip(sets()) {
                    states.clear();
                    match &config.initial[set] {
                        Some(initial) => states.extend_from_slice(initial),
                        None => states.resize(config.sets[set].contexts, FRESH),
                    }
                }
                Learned::Range(kinds)
            }
            Coder::Rice => {
                Learned::Rice(sets().map(|&set| vec![rice::START; config.sets[set].contexts]).collect())
            }
        }
    }

    /// Whether it is about these sets.
    fn fits(&self, config: &Config, header: &Header) -> bool {
        let sets = &header.sets[..config.plane_kinds()];
        let lengths: Vec<usize> = match self {
            Learned::Range(kinds) if config.coder == Coder::Range => kinds.iter().map(Vec::len).collect(),
            Learned::Rice(kinds) if config.coder == Coder::Rice => kinds.iter().map(Vec::len).collect(),
            _ => return false,
        };
        lengths.len() == sets.len()
            && lengths.iter().zip(sets).all(|(&length, &set)| length == config.sets[set].contexts)
    }
}

/// Columns in front of a row and behind it that belong to no picture.
const LEFT: usize = 2;
const RIGHT: usize = 1;

/// The row that is coded and the two above it.
struct Rows {
    above2: Vec<i32>,
    above: Vec<i32>,
    row: Vec<i32>,
}

impl Rows {
    fn new(width: usize) -> Rows {
        let blank = vec![0; LEFT + width + RIGHT];
        Rows { above2: blank.clone(), above: blank.clone(), row: blank }
    }

    /// Sets the samples left of the row that is next (3.1).
    fn begin(&mut self) {
        self.row[0] = 0;
        self.row[1] = self.above[LEFT];
    }

    fn samples(&self) -> &[i32] {
        &self.row[LEFT..self.row.len() - RIGHT]
    }

    fn finish(&mut self) {
        let end = self.row.len() - 1;
        self.row[end] = self.row[end - 1];
        std::mem::swap(&mut self.above2, &mut self.above);
        std::mem::swap(&mut self.above, &mut self.row);
    }
}

#[inline(always)]
fn median(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

/// What the neighbours of the sample at `x` say: the context, its sign, and the
/// value the sample probably has. With `WIDE` more neighbours have a say, and
/// with `HALVED` large values count as negative (3.3.1).
#[inline(always)]
fn neighbours<const WIDE: bool, const HALVED: bool>(
    set: &QuantSet,
    (above2, above, row): (&[i32], &[i32], &[i32]),
    x: usize,
) -> (i32, i32) {
    let (left, corner, top, right) = (row[x + 1], above[x + 1], above[x + 2], above[x + 3]);
    let part = |table: usize, difference: i32| i32::from(set.tables[table][difference as u8 as usize]);
    let mut context = part(0, left - corner) + part(1, corner - top) + part(2, top - right);
    if WIDE {
        context += part(3, row[x] - left) + part(4, above2[x + 2] - top);
    }
    let half = |sample: i32| if HALVED { i32::from(sample as u16 as i16) } else { sample };
    let (left, top, corner) = (half(left), half(top), half(corner));
    (context, median(left, top, left + top - corner))
}

/// Where differences come from.
enum Source<'a> {
    Range(RangeDecoder<'a>, &'a Moves),
    /// With how well runs went so far.
    Rice(BitReader<'a>, usize),
}

/// Reads one row. `None` if the data is damaged.
fn read_range_row<const WIDE: bool, const HALVED: bool>(
    coder: &mut RangeDecoder,
    moves: &Moves,
    set: &QuantSet,
    states: &mut [States],
    rows: &mut Rows,
    bits: u32,
) -> Option<()> {
    let (above2, above, row) = (&rows.above2[..], &rows.above[..], &mut rows.row[..]);
    let width = row.len() - LEFT - RIGHT;
    let (above2, above) = (&above2[..width + 3], &above[..width + 3]);
    let mask = (1 << bits) - 1;
    // A copy that nobody else can see stays in registers.
    let mut own = coder.clone();
    for x in 0..width {
        let (context, guess) = neighbours::<WIDE, HALVED>(set, (above2, above, row), x);
        let states = states.get_mut(context.unsigned_abs() as usize)?;
        let difference = own.signed(moves, states)?;
        let flip = context >> 31;
        row[x + LEFT] = guess.wrapping_add((difference ^ flip) - flip) & mask;
    }
    *coder = own;
    Some(())
}

fn read_rice_row<const WIDE: bool>(
    reader: &mut BitReader,
    level: &mut usize,
    set: &QuantSet,
    courses: &mut [Course],
    rows: &mut Rows,
    bits: u32,
) -> Option<()> {
    let (above2, above, row) = (&rows.above2[..], &rows.above[..], &mut rows.row[..]);
    let width = row.len() - LEFT - RIGHT;
    let mask = (1 << bits) - 1;
    let mut run = Run::default();
    for x in 0..width {
        let (context, guess) = neighbours::<WIDE, false>(set, (above2, above, row), x);
        let in_run = run.is_on(context == 0);
        if in_run && run.goes_on(reader, level, x, width) {
            row[x + LEFT] = guess & mask;
            continue;
        }
        let course = courses.get_mut(context.unsigned_abs() as usize)?;
        let mut difference = rice::difference(reader, course, bits);
        if in_run && difference >= 0 {
            // A run doesn't end with a sample that is as predicted.
            difference += 1;
        }
        let difference = if context < 0 { -difference } else { difference };
        row[x + LEFT] = guess.wrapping_add(difference) & mask;
    }
    Some(())
}

/// The samples of a slice, plane by plane.
#[derive(Debug, Default)]
pub struct Samples {
    pub area: Area,
    pub planes: Vec<Vec<u16>>,
}

impl Samples {
    /// Makes room for this area; what the samples are is not said.
    pub fn resize(&mut self, layout: Layout, area: Area) {
        self.area = area;
        self.planes.resize_with(layout.planes(), Vec::new);
        for (i, plane) in self.planes.iter_mut().enumerate() {
            let Area { width, height, .. } = area.in_plane(layout, i);
            plane.resize(width * height, 0);
        }
    }

    /// Copies the samples that `from` has of this area.
    pub fn copy_from(&mut self, layout: Layout, from: &Samples) {
        for (i, (plane, theirs)) in self.planes.iter_mut().zip(&from.planes).enumerate() {
            copy_area(plane, self.area.in_plane(layout, i), theirs, from.area.in_plane(layout, i));
        }
    }
}

/// Copies what two areas of a plane have in common.
pub fn copy_area(to: &mut [u16], to_area: Area, from: &[u16], from_area: Area) {
    let (left, top) = (to_area.x.max(from_area.x), to_area.y.max(from_area.y));
    let right = (to_area.x + to_area.width).min(from_area.x + from_area.width);
    let bottom = (to_area.y + to_area.height).min(from_area.y + from_area.height);
    if left >= right {
        return;
    }
    for y in top..bottom {
        let at = |area: Area| (y - area.y) * area.width + left - area.x;
        let count = right - left;
        to[at(to_area)..][..count].copy_from_slice(&from[at(from_area)..][..count]);
    }
}

/// Reads the samples of a slice whose header `coder` has read from `data`, the
/// slice without what stands behind it. `None` if it is damaged.
pub fn read_samples(
    config: &Config,
    header: &Header,
    mut coder: RangeDecoder,
    data: &[u8],
    learned: &mut Learned,
    out: &mut Samples,
) -> Option<()> {
    if !learned.fits(config, header) {
        return None;
    }
    let mut length = data.len();
    let source = match config.coder {
        Coder::Range => Source::Range(coder, &config.moves),
        Coder::Rice => {
            if config.version >= 3 {
                // Shows where the range coder ends.
                coder.bit(&config.moves, &mut 129);
            }
            let bits = data.get(coder.position() - 1..)?;
            length = bits.len();
            Source::Rice(BitReader::new(bits), 0)
        }
    };
    let Samples { area, planes } = out;
    let layout = config.layout;
    let is_rgb = layout.colours == Colours::Rgb;
    let mut reader = PlaneReader {
        config,
        header,
        learned,
        source,
        bits: config.bits + u32::from(is_rgb),
        length,
    };
    if is_rgb {
        let mut rows: Vec<Rows> = planes.iter().map(|_| Rows::new(area.width)).collect();
        for y in 0..area.height {
            for (plane, rows) in rows.iter_mut().enumerate() {
                reader.row(plane, rows)?;
            }
            let start = y * area.width;
            let mut out: Vec<&mut [u16]> =
                planes.iter_mut().map(|plane| &mut plane[start..start + area.width]).collect();
            store_rgb(config, &rows, &mut out);
            rows.iter_mut().for_each(Rows::finish);
        }
    } else {
        for (plane, out) in planes.iter_mut().enumerate() {
            let area = area.in_plane(layout, plane);
            let mut rows = Rows::new(area.width);
            if let Source::Rice(_, level) = &mut reader.source {
                *level = 0;
            }
            for out in out.chunks_exact_mut(area.width.max(1)) {
                reader.row(plane, &mut rows)?;
                for (out, &sample) in out.iter_mut().zip(rows.samples()) {
                    *out = sample as u16;
                }
                rows.finish();
            }
        }
    }
    reader.is_within().then_some(())
}

struct PlaneReader<'a> {
    config: &'a Config,
    header: &'a Header,
    learned: &'a mut Learned,
    source: Source<'a>,
    bits: u32,
    length: usize,
}

impl PlaneReader<'_> {
    fn row(&mut self, plane: usize, rows: &mut Rows) -> Option<()> {
        rows.begin();
        // Both planes of chroma learn together. The number of what comes after
        // them does not depend on whether there are any.
        let has_chroma = self.config.layout.colours != Colours::Grey;
        let kind = match plane {
            0 => 0,
            1 | 2 if has_chroma => 1,
            _ => self.config.plane_kinds() - 1,
        };
        let set = &self.config.sets[self.header.sets[kind]];
        let bits = self.bits;
        match (&mut self.source, &mut *self.learned) {
            (Source::Range(coder, moves), Learned::Range(states)) => {
                let is_halved = bits == 16 && self.config.layout.colours != Colours::Rgb;
                let read = match (set.is_wide(), is_halved) {
                    (false, false) => read_range_row::<false, false>,
                    (false, true) => read_range_row::<false, true>,
                    (true, false) => read_range_row::<true, false>,
                    (true, true) => read_range_row::<true, true>,
                };
                read(coder, moves, set, &mut states[kind], rows, bits)?;
            }
            (Source::Rice(reader, level), Learned::Rice(courses)) => {
                let read = if set.is_wide() { read_rice_row::<true> } else { read_rice_row::<false> };
                read(reader, level, set, &mut courses[kind], rows, bits)?;
            }
            _ => return None,
        }
        self.is_within().then_some(())
    }

    /// Whether the data was enough so far. The coders read a little ahead.
    fn is_within(&self) -> bool {
        let position = match &self.source {
            Source::Range(coder, _) => coder.position(),
            Source::Rice(reader, _) => reader.position(),
        };
        position <= self.length + 2
    }
}

/// Undoes the change of colours (3.7.2) for a row.
fn store_rgb(config: &Config, rows: &[Rows], out: &mut [&mut [u16]]) {
    let offset = 1 << config.bits;
    let mask = offset - 1;
    // Between 9 and 15 bits green and blue have changed places (3.7.2.1).
    let is_swapped = (9..=15).contains(&config.bits) && !config.layout.alpha;
    let (first, second) = if is_swapped { (1, 0) } else { (0, 1) };
    let (y, cb, cr) = (rows[0].samples(), rows[1].samples(), rows[2].samples());
    for x in 0..y.len() {
        let (cb, cr) = (cb[x] - offset, cr[x] - offset);
        let base = y[x] - ((cb + cr) >> 2);
        out[first][x] = (base & mask) as u16;
        out[second][x] = ((cb + base) & mask) as u16;
        out[2][x] = ((cr + base) & mask) as u16;
    }
    if let (Some(rows), Some(out)) = (rows.get(3), out.get_mut(3)) {
        for (out, &sample) in out.iter_mut().zip(rows.samples()) {
            *out = sample as u16;
        }
    }
}

/// The row that is coded and the two above it, for writing. 8 bits need no more
/// than 16.
struct SourceRows {
    above2: Vec<i16>,
    above: Vec<i16>,
    row: Vec<i16>,
}

/// What each sample of `row` is off from what its neighbours say.
struct Differences<'a> {
    out: &'a mut [i16],
    above: &'a [i16],
    row: &'a [i16],
}

impl Kernel for Differences<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let width = self.out.len();
        let (left, own) = (&self.row[1..][..width], &self.row[LEFT..][..width]);
        let (corner, top) = (&self.above[1..][..width], &self.above[LEFT..][..width]);
        for x in 0..width {
            let (a, b) = (left[x], top[x]);
            let guess = a.max(b).min(a.min(b).max(a + b - corner[x]));
            // Only the lowest 8 bits count, as a number with a sign.
            self.out[x] = i16::from((own[x] - guess) as i8);
        }
    }
}

/// Writes the samples of a slice: 8 bits, with the range coder. `planes` are
/// those of the whole picture with their strides.
pub fn write_samples(
    config: &Config,
    header: &Header,
    area: Area,
    planes: [(&[u8], usize); 3],
    learned: &mut Learned,
    coder: &mut RangeEncoder,
) {
    let Learned::Range(states) = learned else { unreachable!("made for the range coder") };
    for (plane, (samples, stride)) in planes.into_iter().enumerate() {
        let area = area.in_plane(config.layout, plane);
        let kind = plane.min(1);
        let set = &config.sets[header.sets[kind]];
        let write = if set.is_wide() { write_row::<true> } else { write_row::<false> };
        let blank = vec![0; LEFT + area.width + RIGHT];
        let mut rows = SourceRows { above2: blank.clone(), above: blank.clone(), row: blank };
        let mut differences = vec![0; area.width];
        for y in area.y..area.y + area.height {
            let SourceRows { above2, above, row } = &mut rows;
            let source = &samples[y * stride + area.x..][..area.width];
            row[1] = above[LEFT];
            for (to, &from) in row[LEFT..].iter_mut().zip(source) {
                *to = from.into();
            }
            row[LEFT + area.width] = row[LEFT + area.width - 1];
            avx2::run(Differences { out: &mut differences, above, row });
            write(coder, &config.moves, set, &mut states[kind], (above2, above, row), &differences);
            std::mem::swap(&mut rows.above2, &mut rows.above);
            std::mem::swap(&mut rows.above, &mut rows.row);
        }
    }
}

fn write_row<const WIDE: bool>(
    coder: &mut RangeEncoder,
    moves: &Moves,
    set: &QuantSet,
    states: &mut [States],
    (above2, above, row): (&[i16], &[i16], &[i16]),
    differences: &[i16],
) {
    let width = differences.len();
    let (above2, above, row) = (&above2[..width + 3], &above[..width + 3], &row[..width + 3]);
    for (x, &difference) in differences.iter().enumerate() {
        let (left, corner, top, right) = (row[x + 1], above[x + 1], above[x + 2], above[x + 3]);
        let part = |table: usize, difference: i16| i32::from(set.tables[table][difference as u8 as usize]);
        let mut context = part(0, left - corner) + part(1, corner - top) + part(2, top - right);
        if WIDE {
            context += part(3, row[x] - left) + part(4, above2[x + 2] - top);
        }
        let flip = context >> 31;
        let states = &mut states[context.unsigned_abs() as usize];
        coder.signed(moves, states, (i32::from(difference) ^ flip) - flip);
    }
}
