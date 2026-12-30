//! The constrained directional enhancement filter, CDEF (7.15).
//!
//! It works in place, by bands of eight luma rows: the samples a band is
//! made from, two more rows above and below included, are copied first, and
//! the next band takes the ones it shares with it from that copy. Planes of
//! half the width are in one copy together, a sample of U and one of V in
//! turn, so that a block always has eight samples in a row.
//!
//! Neighbouring blocks with the same strengths and the same direction are
//! filtered together, see [`Run`]. Blocks at the edge of the picture have
//! samples that don't count, and go one by one through a filter of their own,
//! see [`EdgeRows`].

use std::hint::black_box;
use std::ops::Range;

use super::frame::{Frame, Plane};
use super::header::FrameHeader;
use super::lanes::{row_by_row, spread, transpose};
use super::sample::{Depth, Sample};
use crate::avx2::{self, Kernel};

/// `Cdef_Uv_Dir` (7.15.1) for 4:2:2. The other formats keep the direction.
const CDEF_UV_DIR_422: [usize; 8] = [7, 0, 2, 4, 5, 6, 6, 6];
/// `Cdef_Pri_Taps` and `Cdef_Sec_Taps` (7.15.3).
const CDEF_PRI_TAPS: [[i16; 2]; 2] = [[4, 2], [3, 3]];
const CDEF_SEC_TAPS: [i16; 2] = [2, 1];
/// `Cdef_Directions` (7.15.3): rows and columns.
const CDEF_DIRECTIONS: [[(isize, isize); 2]; 8] = [
    [(-1, 1), (-2, 2)],
    [(0, 1), (-1, 2)],
    [(0, 1), (0, 2)],
    [(0, 1), (1, 2)],
    [(1, 1), (2, 2)],
    [(1, 0), (2, 1)],
    [(1, 0), (2, 0)],
    [(1, 0), (2, -1)],
];

/// How far the filter reaches.
const REACH: usize = 2;
/// Stands for a sample outside the picture (`CdefAvailable` 0) in a [`Window`].
/// It is so far from every sample that it has no weight. As an `i16` it is lower
/// than all of them, for when the highest is looked for, and as a `u16` higher,
/// for the lowest.
const OUTSIDE: i16 = i16::MIN;
/// Columns of a band to the left of the picture: what the filter reaches in two
/// planes at once.
const BORDER: usize = 2 * REACH;
/// Columns of a band to the right of the picture, so that vectors can be read
/// whole.
const MORE: usize = BORDER + 16;

/// The samples a band is made from: `REACH` more rows above and below, and
/// `BORDER` and `MORE` more columns, of which nothing counts.
#[derive(Debug)]
pub struct Band<S> {
    samples: Vec<S>,
    stride: usize,
    /// How many rows are to be filtered: 4 or 8.
    h: usize,
    /// From one sample to the next of the same plane: how many planes are in
    /// here.
    step: usize,
    /// The first row of the band that was loaded last.
    loaded: Option<usize>,
    /// The columns with samples, of all planes together, and the rows of the
    /// picture.
    limits: (usize, usize),
}

impl<S> Default for Band<S> {
    fn default() -> Self {
        Band { samples: Vec::new(), stride: 0, h: 0, step: 1, loaded: None, limits: (0, 0) }
    }
}

impl<S: Sample> Band<S> {
    /// Takes the rows from `y` on, `h` and those around them, from one plane
    /// or from two, of which `width` columns and `height` rows count. Rows
    /// that `planes` doesn't have any more or that are filtered there already
    /// are in `above`.
    fn load(
        &mut self,
        planes: &[Plane<S>],
        above: &[Plane<S>],
        y: usize,
        h: usize,
        (width, height): (usize, usize),
    ) {
        (self.h, self.step) = (h, planes.len());
        self.limits = (width * self.step, height);
        let stride = BORDER + width * self.step + MORE;
        self.stride = stride;
        self.samples.resize(stride * (h + 2 * REACH), S::default());
        let mut first = 0;
        if self.loaded.is_some_and(|loaded| loaded + h == y) {
            // The two rows above are filtered already.
            self.samples.copy_within(h * stride.., 0);
            first = 2 * REACH;
        }
        self.loaded = Some(y);
        for (i, to) in self.samples.chunks_exact_mut(stride).enumerate().skip(first) {
            // Row i is y + i - 2.
            let Some(row) = (y + i).checked_sub(REACH).filter(|row| *row < height) else {
                continue;
            };
            let to = &mut to[BORDER..][..width * planes.len()];
            let is_above = above.first().is_some_and(|above| above.holds(row));
            match if is_above { above } else { planes } {
                [plane] => to.copy_from_slice(&plane.row(row)[..width]),
                [u, v] => {
                    let (u, v) = (&u.row(row)[..width], &v.row(row)[..width]);
                    avx2::run(InTurns { u, v, to });
                }
                _ => {}
            }
        }
    }

    /// The block of `h` rows at column `x` of the band with two more samples on
    /// each side.
    fn window(&self, x: usize, h: usize) -> Window {
        let mut window = [OUTSIDE; WINDOW_SIZE];
        let (width, height) = self.limits;
        let border = REACH * self.step;
        for (i, to) in window.as_chunks_mut::<WINDOW_STRIDE>().0.iter_mut().enumerate() {
            let row = (self.loaded.unwrap_or(0) + i).checked_sub(REACH);
            if i >= h + 2 * REACH || row.is_none_or(|row| row >= height) {
                continue;
            }
            let from = &self.samples[i * self.stride + BORDER..][..width];
            let first = border.saturating_sub(x);
            let from = &from[(x + first - border).min(width)..];
            for (to, sample) in to[first..8 + 2 * border].iter_mut().zip(from) {
                *to = sample.to_i16();
            }
        }
        window
    }
}

/// Copies two rows into one, a sample of the first and one of the second in
/// turn.
struct InTurns<'a, S> {
    u: &'a [S],
    v: &'a [S],
    to: &'a mut [S],
}

impl<S: Sample> Kernel for InTurns<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (to, (&u, &v)) in self.to.as_chunks_mut().0.iter_mut().zip(self.u.iter().zip(self.v)) {
            *to = [u, v];
        }
    }
}

/// The opposite, 32 samples at a time.
struct Apart<'a, S> {
    from: &'a [[S; 32]],
    u: &'a mut [[S; 16]],
    v: &'a mut [[S; 16]],
}

impl<S: Sample> Kernel for Apart<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for ((from, u), v) in self.from.iter().zip(self.u).zip(self.v) {
            row_by_row();
            for i in 0..16 {
                u[i] = from[2 * i];
                v[i] = from[2 * i + 1];
            }
        }
    }
}

/// The CDEF process (7.15) of one frame.
pub struct Cdef<S> {
    bands: [Band<S>; 3],
    room: Room,
}

impl<S> Default for Cdef<S> {
    fn default() -> Self {
        Cdef { bands: Default::default(), room: Room::default() }
    }
}

impl<S: Sample> Cdef<S> {
    /// Gets ready for a frame. Gives whether it uses CDEF at all.
    pub fn start(&mut self, header: &FrameHeader) -> bool {
        for band in &mut self.bands {
            band.loaded = None;
        }
        let used = 1 << header.cdef.bits;
        let has_strength = |set: &[(u8, u8); 8]| set[..used].iter().any(|s| *s != (0, 0));
        has_strength(&header.cdef.y) || has_strength(&header.cdef.uv)
    }

    /// Filters the rows `mi_rows` of 4x4 blocks, in pairs. `planes` holds two
    /// rows more below them, not filtered yet, and `above` the two rows above
    /// them from before CDEF.
    pub fn filter_rows(
        &mut self,
        frame: &Frame,
        header: &FrameHeader,
        depth: Depth<S>,
        planes: &mut [Plane<S>; 3],
        above: &[Plane<S>; 3],
        mi_rows: Range<usize>,
    ) {
        let Self { bands, room } = self;
        let shift = depth.above_8();
        let cols64 = frame.mi_cols.div_ceil(16);
        let groups = groups(frame);
        for row in mi_rows.step_by(2) {
            let mut is_loaded = false;
            let mut runs: [Option<Run>; 3] = [None; 3];
            let coded = frame.coded_blocks(row).iter().enumerate();
            for ((first, &coded), idx) in coded.zip(&frame.cdef_idx[row / 16 * cols64..]) {
                let Ok(idx) = usize::try_from(*idx) else { continue };
                let strengths = [header.cdef.y[idx], header.cdef.uv[idx]];
                if strengths == [(0, 0); 2] {
                    continue;
                }
                let mut left = coded;
                while left != 0 {
                    let col = first * 16 + left.trailing_zeros() as usize * 2;
                    left &= left - 1;
                    if !is_loaded {
                        is_loaded = true;
                        for (group, band) in groups.iter().zip(bands.iter_mut()) {
                            let (sx, sy) = frame.subsampling(group.start);
                            let limits = ((frame.mi_cols * 4) >> sx, (frame.mi_rows * 4) >> sy);
                            let (planes, above) = (&planes[group.clone()], &above[group.clone()]);
                            band.load(planes, above, (row * 4) >> sy, 8 >> sy, limits);
                        }
                    }
                    let filters =
                        filters(frame, header.cdef.damping, strengths, shift, &bands[0], room, col);
                    // Whether the filters look past the edge of the picture.
                    let is_at_edge = row == 0
                        || col == 0
                        || row + 2 >= frame.mi_rows
                        || col + 2 >= frame.mi_cols;
                    for (i, filter) in filters.into_iter().enumerate() {
                        let Some(filter) = filter else { continue };
                        let x = col * 4;
                        if let Some(run) = &mut runs[i] {
                            if run.takes(x, &filter, is_at_edge) {
                                run.w += 8;
                                continue;
                            }
                            run.filter(&bands[i], &mut planes[groups[i].clone()]);
                        }
                        runs[i] = Some(Run { x, w: 8, filter, is_at_edge });
                    }
                }
            }
            for (i, run) in runs.iter().enumerate() {
                if let Some(run) = run {
                    run.filter(&bands[i], &mut planes[groups[i].clone()]);
                }
            }
        }
    }
}

/// Which planes are filtered together, each group from a band of its own.
fn groups(frame: &Frame) -> [Range<usize>; 3] {
    match (frame.plane_count, frame.sub_x) {
        (1, _) => [0..1, 0..0, 0..0],
        (_, 1) => [0..1, 1..3, 0..0],
        _ => [0..1, 1..2, 2..3],
    }
}

/// The CDEF block process (7.15.1) for the block at column `col` of `luma` in 4x4
/// blocks: the filter for each of [`groups`], if it has one. `strengths` are the
/// primary and the secondary one for luma, then those for chroma.
#[inline]
fn filters<S: Sample>(
    frame: &Frame,
    damping: u8,
    strengths: [(u8, u8); 2],
    shift: u32,
    luma: &Band<S>,
    room: &mut Room,
    col: usize,
) -> [Option<Filter>; 3] {
    // Only a primary filter has a direction.
    let (direction, variance) = if strengths[0].0 != 0 || strengths[1].0 != 0 {
        find_direction(luma, col * 4, shift, room)
    } else {
        (0, 0)
    };
    let filter = |primary: u16, secondary: u8, damping: u32, dir: usize| {
        let secondary = u16::from(secondary) << shift;
        let filter = Filter { primary, secondary, damping, dir, shift };
        ((primary, secondary) != (0, 0)).then_some(filter)
    };
    let [luma, chroma] = strengths.map(|(primary, _)| u16::from(primary) << shift);
    let damping = u32::from(damping) + shift;
    // Stronger where the direction is clearer. Where there is none the
    // direction still counts for the secondary filter, as long as the frame
    // header gives a primary one.
    let strength = match variance >> 6 {
        0 => 0,
        v => v.ilog2().min(12) as u16,
    };
    let adjusted = if variance != 0 { (luma * (4 + strength) + 8) >> 4 } else { 0 };
    let dir = if luma == 0 { 0 } else { direction };
    let luma = filter(adjusted, strengths[0].1, damping, dir);
    if frame.plane_count == 1 {
        return [luma, None, None];
    }
    let dir = match (frame.sub_x, frame.sub_y) {
        _ if chroma == 0 => 0,
        (1, 0) => CDEF_UV_DIR_422[direction],
        _ => direction,
    };
    let chroma = filter(chroma, strengths[1].1, damping - 1, dir);
    [luma, chroma, if frame.sub_x == 1 { None } else { chroma }]
}

/// The CDEF direction process (7.15.2) for the luma block at column `x`: the
/// direction and its variance.
fn find_direction<S: Sample>(
    luma: &Band<S>,
    x: usize,
    shift: u32,
    room: &mut Room,
) -> (usize, i32) {
    let samples = &luma.samples[REACH * luma.stride + BORDER + x..];
    let cost = avx2::run(Costs { samples, stride: luma.stride, shift, room });
    // The highest one, and the first of those. With the number of the direction
    // below the cost it takes no branch, which nothing could predict.
    let mut best = 0;
    for (i, &cost) in cost.iter().enumerate() {
        best = best.max(u64::from(cost) << 3 | (7 - i as u64));
    }
    let direction = 7 - (best & 7) as usize;
    (direction, ((cost[direction] - cost[(direction + 4) & 7]) >> 10) as i32)
}

/// A row of eight values between zeros, so that the row can be read moved to the
/// right by up to eight places.
type Padded = [i16; 24];

/// A block for `Costs`.
#[derive(Debug, Default)]
struct Room {
    rows: [Padded; 8],
    /// The sums of two rows each, and of two columns.
    row_pairs: [Padded; 4],
    column_pairs: [Padded; 4],
}

/// `cost` for each direction, but for one thing: the process takes 128 from
/// every sample first. That lowers all eight costs by the same, so neither
/// the best one nor the difference of two depends on it.
struct Costs<'a, S> {
    /// From the first one of the block on.
    samples: &'a [S],
    stride: usize,
    /// What makes samples of 8 bits.
    shift: u32,
    room: &'a mut Room,
}

/// The 15 lines of a diagonal direction, those with the same weight next to each
/// other, and `Div_Table` (7.15.2) for each pair.
const DIAGONAL: [usize; 16] = [0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8, 7, 15];
/// The same for the 11 lines in a direction between a diagonal and an axis, and
/// for the 8 along an axis.
const BETWEEN: [usize; 16] = [0, 10, 1, 9, 2, 8, 3, 7, 4, 6, 5, 11, 12, 13, 14, 15];
const STRAIGHT: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
static WEIGHTS: [[u32; 8]; 8] = {
    const DIAGONAL: [u32; 8] = [840, 420, 280, 210, 168, 140, 120, 105];
    const BETWEEN: [u32; 8] = [420, 210, 140, 105, 105, 105, 0, 0];
    const STRAIGHT: [u32; 8] = [105; 8];
    [DIAGONAL, BETWEEN, STRAIGHT, BETWEEN, DIAGONAL, BETWEEN, STRAIGHT, BETWEEN]
};

impl<S: Sample> Kernel for Costs<'_, S> {
    type Output = [u32; 8];

    /// `black_box` keeps steps apart that the compiler would otherwise join. It
    /// then follows every sample on its own from the first step to the last,
    /// which takes three times as long.
    #[inline(always)]
    fn run(self) -> [u32; 8] {
        let mut block = [0i16; 64];
        for (i, to) in block.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            row_by_row();
            // With as many samples behind the block. The compiler makes no
            // vector of eight bytes.
            let from: &[S; 16] =
                self.samples[i * self.stride..].first_chunk().expect("a band has more columns");
            let mut row = [0; 16];
            for k in 0..16 {
                row[k] = (from[k].to_u16() >> (self.shift & 15)) as i16;
            }
            *to = *row.first_chunk().expect("there are 16");
        }
        for (to, from) in self.room.rows.iter_mut().zip(block.as_chunks::<8>().0) {
            to[8..16].copy_from_slice(from);
        }
        add_pairs(&mut self.room.row_pairs, &block);
        transpose(&mut block);
        add_pairs(&mut self.room.column_pairs, &block);

        // Every row is moved by some samples against the one above it, after
        // which the samples of a line are below each other.
        let Room { rows, row_pairs, column_pairs } = &*black_box(self.room);
        let lines = [
            lines(rows, [0, 1, 2, 3, 4, 5, 6, 7], DIAGONAL),
            lines(column_pairs, [0, 1, 2, 3], BETWEEN),
            lines(column_pairs, [0; 4], STRAIGHT),
            lines(column_pairs, [3, 2, 1, 0], BETWEEN),
            lines(rows, [7, 6, 5, 4, 3, 2, 1, 0], DIAGONAL),
            lines(row_pairs, [3, 2, 1, 0], BETWEEN),
            lines(row_pairs, [0; 4], STRAIGHT),
            lines(row_pairs, [0, 1, 2, 3], BETWEEN),
        ];

        let mut squares = [[0u32; 8]; 8];
        let lines = black_box(&lines).iter().zip(black_box(&WEIGHTS));
        for (squares, (lines, weights)) in squares.iter_mut().zip(lines) {
            row_by_row();
            let mut products = [0; 16];
            for i in 0..16 {
                products[i] = i32::from(lines[i]) * i32::from(lines[i]);
            }
            // At most 64 * 255 * 255 * 840 for all together, which fits.
            for i in 0..8 {
                squares[i] = (products[2 * i] + products[2 * i + 1]) as u32 * weights[i];
            }
        }
        let squares = black_box(&squares).as_flattened().first_chunk().expect("8 times 8");
        halve::<8, 16>(&halve::<16, 32>(&halve::<32, 64>(squares)))
    }
}

/// Adds two neighbours each.
#[inline(always)]
fn halve<const N: usize, const TWICE: usize>(values: &[u32; TWICE]) -> [u32; N] {
    let mut sums = [0; N];
    for i in 0..N {
        sums[i] = values[2 * i].wrapping_add(values[2 * i + 1]);
    }
    sums
}

/// Puts the sums of two rows of a block each between their zeros.
#[inline(always)]
fn add_pairs(pairs: &mut [Padded; 4], block: &[i16; 64]) {
    for (to, from) in pairs.iter_mut().zip(block.as_chunks::<16>().0) {
        row_by_row();
        for i in 0..8 {
            to[8 + i] = from[i] + from[8 + i];
        }
    }
}

/// The sums of the columns after row `i` was moved to the right by `moves[i]`, in
/// a certain order.
#[inline(always)]
fn lines<const R: usize>(rows: &[Padded; R], moves: [usize; R], order: [usize; 16]) -> [i16; 16] {
    let mut lines = [0i16; 16];
    for (row, by) in rows.iter().zip(moves) {
        let row: &[i16; 16] = row[8 - by..].first_chunk().expect("rows of 24");
        for k in 0..16 {
            // Eight samples of 8 bits never get near the limit. But such sums
            // can't be put in another order, which keeps vectors whole.
            lines[k] = lines[k].saturating_add(row[k]);
        }
    }
    let mut ordered = [0; 16];
    for k in 0..16 {
        ordered[k] = lines[order[k]];
    }
    ordered
}

/// The parameters of the CDEF filter process (7.15.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Filter {
    primary: u16,
    secondary: u16,
    damping: u32,
    dir: usize,
    /// `coeffShift`.
    shift: u32,
}

impl Filter {
    /// The primary and the secondary samples, each at the place that `at` gives
    /// for a distance in rows and columns.
    fn sides<P>(&self, at: impl Fn((isize, isize)) -> P) -> (Side<P, 2>, Side<P, 4>) {
        // dampingAdj of constrain().
        let adjusted = |strength: u16| match strength {
            0 => 0,
            s => self.damping.saturating_sub(s.ilog2()),
        };
        let place = |turn: usize, k: usize| at(CDEF_DIRECTIONS[(self.dir + turn) & 7][k]);
        let primary = Side {
            places: [place(0, 0), place(0, 1)],
            strength: self.primary,
            shift: adjusted(self.primary),
        };
        let secondary = Side {
            places: [place(6, 0), place(2, 0), place(6, 1), place(2, 1)],
            strength: self.secondary,
            shift: adjusted(self.secondary),
        };
        (primary, secondary)
    }

    /// Which of `Cdef_Pri_Taps` count: 4 and 2, or 3 twice.
    fn has_odd_taps(&self) -> bool {
        self.primary >> self.shift & 1 == 1
    }
}

/// Which samples a filter compares with: at `places` and as far on the opposite
/// side, with the strength and the shift for the damping of `constrain()`.
struct Side<P, const N: usize> {
    places: [P; N],
    strength: u16,
    shift: u32,
}

/// The most columns in a run: those of blocks that share their strengths.
const MAX_RUN: usize = 64;
/// Samples in the highest run of the most columns.
const RUN_AREA: usize = MAX_RUN * 8;

/// Blocks next to each other with the same filter. Most blocks with only a
/// secondary filter are in one, since they have no direction.
#[derive(Debug, Clone, Copy)]
struct Run {
    /// Columns of a band.
    x: usize,
    w: usize,
    filter: Filter,
    /// Only for a single block.
    is_at_edge: bool,
}

impl Run {
    /// Whether the block at column `x` belongs to this run.
    fn takes(&self, x: usize, filter: &Filter, is_at_edge: bool) -> bool {
        !(is_at_edge || self.is_at_edge)
            && (x == self.x + self.w && self.w < MAX_RUN)
            && *filter == self.filter
    }

    /// Filters the run in one plane or in two.
    fn filter<S: Sample>(&self, band: &Band<S>, planes: &mut [Plane<S>]) {
        let y = band.loaded.unwrap_or(0);
        match planes {
            [plane] => {
                let (at, stride) = (plane.at(self.x, y), plane.stride);
                self.write(band, &mut plane.data[at..], stride);
            }
            // Clearing room for the longest run takes longer than most runs.
            [u, v] => match self.w * band.h {
                0..=32 => self.filter_two::<S, 1>(band, [u, v]),
                33..=128 => self.filter_two::<S, 4>(band, [u, v]),
                _ => self.filter_two::<S, { RUN_AREA / 32 }>(band, [u, v]),
            },
            _ => {}
        }
    }

    /// The same for the two planes in a band, with up to `N` times 32 samples.
    fn filter_two<S: Sample, const N: usize>(&self, band: &Band<S>, planes: [&mut Plane<S>; 2]) {
        let y = band.loaded.unwrap_or(0);
        let mut both = [[S::default(); 32]; N];
        let both = &mut both[..self.w * band.h / 32];
        self.write(band, both.as_flattened_mut(), self.w);
        let mut apart = [[[S::default(); 16]; N]; 2];
        let [us, vs] = &mut apart;
        avx2::run(Apart { from: both, u: us, v: vs });
        let w = self.w / 2;
        for (plane, rows) in planes.into_iter().zip(&apart) {
            let (at, stride) = (plane.at(self.x / 2, y), plane.stride);
            let (out, rows) = (&mut plane.data[at..], &rows.as_flattened()[..w * band.h]);
            match w {
                4 => spread::<S, 4>(rows.as_chunks().0, out, stride, 4),
                8 => spread::<S, 8>(rows.as_chunks().0, out, stride, 8),
                _ => {
                    for (i, row) in rows.chunks_exact(w).enumerate() {
                        out[i * stride..][..w].copy_from_slice(row);
                    }
                }
            }
        }
    }

    /// The same for the samples as they are in the band, to rows of `stride`.
    fn write<S: Sample>(&self, band: &Band<S>, out: &mut [S], stride: usize) {
        if self.is_at_edge {
            let mut rows = [[S::default(); 16]; 4];
            let rows = &mut rows[..band.h / 2];
            self.filter.edge_rows(&band.window(self.x, band.h), band.step, rows);
            spread::<S, 8>(rows.as_flattened().as_chunks().0, out, stride, 8);
            return;
        }
        let mut done = 0;
        if S::IS_SMALL {
            let w = self.w & !31;
            self.columns::<S, 32, 1, 32, 48>(band, (done, w), out, stride);
            done += w;
            let w = self.w & 16;
            self.columns::<S, 16, 2, 32, 32>(band, (done, w), out, stride);
            done += w;
            let w = self.w & 8;
            self.columns::<S, 8, 4, 32, 24>(band, (done, w), out, stride);
        } else {
            let w = self.w & !15;
            self.columns::<S, 16, 1, 16, 32>(band, (done, w), out, stride);
            done += w;
            let w = self.w & 8;
            self.columns::<S, 8, 2, 16, 24>(band, (done, w), out, stride);
        }
    }

    /// The columns of the run from `first` on, `w`, with [`Rows`].
    fn columns<S: Sample, const C: usize, const R: usize, const L: usize, const W: usize>(
        &self,
        band: &Band<S>,
        (first, w): (usize, usize),
        out: &mut [S],
        out_stride: usize,
    ) {
        if w == 0 {
            return;
        }
        let place = |(dy, dx): (isize, isize)| {
            let step = band.step as isize;
            ((REACH as isize + dy) as usize, (BORDER as isize + dx * step) as usize)
        };
        let (primary, secondary) = self.filter.sides(place);
        let area = Area {
            samples: &band.samples[self.x + first..],
            stride: band.stride,
            size: (w, band.h),
            out: &mut out[first..],
            out_stride,
        };
        let is_odd = self.filter.has_odd_taps();
        match (primary.strength != 0, secondary.strength != 0) {
            (true, false) => {
                avx2::run(Rows::<S, C, R, L, W, true, false> { area, primary, secondary, is_odd });
            }
            (false, _) => {
                avx2::run(Rows::<S, C, R, L, W, false, true> { area, primary, secondary, is_odd });
            }
            (true, true) => {
                avx2::run(Rows::<S, C, R, L, W, true, true> { area, primary, secondary, is_odd });
            }
        }
    }
}

/// What [`Rows`] reads and writes.
struct Area<'a, S> {
    /// Of a band, from `REACH` rows above and `BORDER` columns left of the first
    /// sample on.
    samples: &'a [S],
    stride: usize,
    size: (usize, usize),
    out: &'a mut [S],
    out_stride: usize,
}

/// The CDEF filter process (7.15.3) with primary samples, secondary ones or
/// both, for blocks whose samples all count.
///
/// It works on `L` samples at once: `C` columns of `R` rows. `W` is `C` and the
/// columns that the filter sees on both sides.
///
/// Everything has as many bits as a sample. Differences up and down are kept
/// apart, so there are no signs. With 8 bits the weights times the strengths
/// add up to 228 at most.
struct Rows<
    'a,
    S,
    const C: usize,
    const R: usize,
    const L: usize,
    const W: usize,
    const PRIMARY: bool,
    const SECONDARY: bool,
> {
    area: Area<'a, S>,
    /// The places are rows and columns from the first sample of [`Area`] on.
    primary: Side<(usize, usize), 2>,
    secondary: Side<(usize, usize), 4>,
    is_odd: bool,
}

impl<
        S: Sample,
        const C: usize,
        const R: usize,
        const L: usize,
        const W: usize,
        const PRIMARY: bool,
        const SECONDARY: bool,
    > Kernel for Rows<'_, S, C, R, L, W, PRIMARY, SECONDARY>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { area, primary, secondary, is_odd } = self;
        let Area { samples, stride, size: (w, h), out, out_stride } = area;
        // The largest number or 0, of which the lower one with a value is the
        // value or 0.
        let odd = S::from_u16(if is_odd { u16::MAX } else { 0 });
        let even = S::from_u16(if is_odd { 0 } else { u16::MAX });
        for y in (0..h).step_by(R) {
            for at in (0..w).step_by(C) {
                row_by_row();
                // Those of the `R` rows and two more above and below.
                let rows: [&[S; W]; 8] = std::array::from_fn(|i| {
                    let row = if i < R + 2 * REACH { y + i } else { y };
                    samples[row * stride + at..].first_chunk().expect("a band has more columns")
                });
                let x = lanes::<S, C, R, L, W>(&rows, (REACH, BORDER));
                let mut sums = Sums::new(x);
                if PRIMARY {
                    // 4 and 2, or 3 and 3, are twice both and once two more.
                    let limit = (S::from_u16(primary.strength), primary.shift);
                    let mut near = [[S::default(); L]; 2];
                    let mut far = [[S::default(); L]; 2];
                    let [a, b] = primary.places;
                    sums.pull::<C, R, W, SECONDARY>(&rows, a, limit, &mut near);
                    sums.pull::<C, R, W, SECONDARY>(&rows, b, limit, &mut far);
                    for d in 0..2 {
                        for i in 0..L {
                            let (near, far) = (near[d][i], far[d][i]);
                            sums.twice[d][i] = near.plus(far);
                            sums.once[d][i] = near.plus(near.min(even)).plus(far.min(odd));
                        }
                    }
                }
                if SECONDARY {
                    let limit = (S::from_u16(secondary.strength), secondary.shift);
                    let [a, b, c, d] = secondary.places;
                    let (mut twice, mut once) = (sums.twice, sums.once);
                    sums.pull::<C, R, W, PRIMARY>(&rows, a, limit, &mut twice);
                    sums.pull::<C, R, W, PRIMARY>(&rows, b, limit, &mut twice);
                    sums.pull::<C, R, W, PRIMARY>(&rows, c, limit, &mut once);
                    sums.pull::<C, R, W, PRIMARY>(&rows, d, limit, &mut once);
                    (sums.twice, sums.once) = (twice, once);
                }
                let Sums { x, twice, once, max, min } = &sums;
                let mut filtered = [S::default(); L];
                for i in 0..L {
                    let [up, down] = [0, 1].map(|d| twice[d][i].plus(twice[d][i]).plus(once[d][i]));
                    let eight = S::from_u16(8);
                    // Rounding is the same in both directions.
                    let more = up.minus(down).plus(eight).shifted(4);
                    let less = down.minus(up).plus(eight).shifted(4);
                    let y = x[i].plus_at_most(more).minus(less);
                    // One set of samples alone weighs 12 / 16 at most, so the
                    // result can't pass the farthest of them.
                    filtered[i] = if PRIMARY && SECONDARY { y.max(min[i]).min(max[i]) } else { y };
                }
                for r in 0..R {
                    let out = &mut out[(y + r) * out_stride + at..][..C];
                    out.copy_from_slice(&filtered[r * C..][..C]);
                }
            }
        }
    }
}

/// `C` samples of each of `R` rows, from a row and a column on.
#[inline(always)]
fn lanes<S: Sample, const C: usize, const R: usize, const L: usize, const W: usize>(
    rows: &[&[S; W]; 8],
    (row, column): (usize, usize),
) -> [S; L] {
    let mut lanes = [S::default(); L];
    for r in 0..R {
        lanes[r * C..][..C].copy_from_slice(&rows[(row + r) & 7][column & 15..][..C]);
    }
    lanes
}

/// What [`Rows`] adds up for the samples `x`: first what pulls them up, then
/// what pulls them down, of which one part counts twice.
struct Sums<S, const L: usize> {
    x: [S; L],
    twice: [[S; L]; 2],
    once: [[S; L]; 2],
    max: [S; L],
    min: [S; L],
}

impl<S: Sample, const L: usize> Sums<S, L> {
    #[inline(always)]
    fn new(x: [S; L]) -> Self {
        let none = [[S::default(); L]; 2];
        Sums { x, twice: none, once: none, max: x, min: x }
    }

    /// Adds what `constrain()` (7.15.3) lets through of the differences to the
    /// samples at `place` and opposite of it. With `LIMITS` the highest and the
    /// lowest of them are kept too.
    #[inline(always)]
    fn pull<const C: usize, const R: usize, const W: usize, const LIMITS: bool>(
        &mut self,
        rows: &[&[S; W]; 8],
        place: (usize, usize),
        (strength, shift): (S, u32),
        [up, down]: &mut [[S; L]; 2],
    ) {
        // Around row `REACH` and column `BORDER`.
        let opposite = (4usize.wrapping_sub(place.0), 8usize.wrapping_sub(place.1));
        let (a, b) = (lanes::<S, C, R, L, W>(rows, place), lanes::<S, C, R, L, W>(rows, opposite));
        for i in 0..L {
            let x = self.x[i];
            let constrain = |p: S| {
                let (higher, lower) = (p.minus(x), x.minus(p));
                // One of them is 0.
                let limit = strength.minus(higher.max(lower).shifted(shift));
                (higher.min(limit), lower.min(limit))
            };
            let (a_up, a_down) = constrain(a[i]);
            let (b_up, b_down) = constrain(b[i]);
            up[i] = up[i].plus(a_up).plus(b_up);
            down[i] = down[i].plus(a_down).plus(b_down);
            if LIMITS {
                self.max[i] = self.max[i].max(a[i]).max(b[i]);
                self.min[i] = self.min[i].min(a[i]).min(b[i]);
            }
        }
    }
}

const WINDOW_STRIDE: usize = 16;
const WINDOW_SIZE: usize = 256 + WINDOW_STRIDE + 8;

/// A block at the edge of the picture with two more samples of each plane on
/// every side, in rows of `WINDOW_STRIDE`. It is so long that eight samples from
/// any place that fits in a `u8` and those in the next row are inside it.
type Window = [i16; WINDOW_SIZE];

/// Samples of two rows, eight of each, or what is computed for them.
type Lanes = [i16; 16];

/// Eight samples of the window from a place on, and those below them.
#[inline(always)]
fn two_rows(window: &Window, at: u8) -> Lanes {
    let at = usize::from(at);
    let mut rows = [0; 16];
    rows[..8].copy_from_slice(&window[at..][..8]);
    rows[8..].copy_from_slice(&window[at + WINDOW_STRIDE..][..8]);
    rows
}

impl Filter {
    /// The CDEF filter process (7.15.3) for the block in `window`, of `step`
    /// planes. Each part of `out` is for two rows.
    fn edge_rows<S: Sample>(&self, window: &Window, step: usize, out: &mut [[S; 16]]) {
        // Distances in the window, which wrap around.
        let place = |(dy, dx): (isize, isize)| {
            (dy * WINDOW_STRIDE as isize + dx * step as isize) as u8
        };
        let start = (REACH * (WINDOW_STRIDE + step)) as u8;
        let (primary, secondary) = self.sides(place);
        let block = (window, start);
        let taps = CDEF_PRI_TAPS[usize::from(self.has_odd_taps())];
        match (primary.strength != 0, secondary.strength != 0) {
            (true, false) => {
                avx2::run(EdgeRows::<S, true, false> { block, primary, taps, secondary, out });
            }
            (false, _) => {
                avx2::run(EdgeRows::<S, false, true> { block, primary, taps, secondary, out });
            }
            (true, true) => {
                avx2::run(EdgeRows::<S, true, true> { block, primary, taps, secondary, out });
            }
        }
    }
}

/// `constrain()` (7.15.3) for the difference between `p` and `x`: as much of it
/// as `strength` lets through.
#[inline(always)]
fn constrain(p: i16, x: i16, strength: u16, shift: u32) -> i16 {
    let difference = p.wrapping_sub(x);
    let size = difference.wrapping_abs() as u16;
    let limit = strength.saturating_sub(size >> (shift & 15)) as i16;
    difference.max(-limit).min(limit)
}

/// What the filter adds up for the samples `x`.
struct EdgeSums {
    x: Lanes,
    sum: Lanes,
    max: Lanes,
    min: Lanes,
}

impl EdgeSums {
    /// Takes in the two samples `a` and `b` on opposite sides of each. With
    /// `LIMITS` the highest and the lowest are kept too.
    #[inline(always)]
    fn add<const LIMITS: bool>(
        &mut self,
        [a, b]: [Lanes; 2],
        tap: i16,
        strength: u16,
        shift: u32,
    ) {
        // All in one loop, so long that the compiler makes vectors of it before
        // it could unroll it.
        for i in 0..16 {
            let near = constrain(a[i], self.x[i], strength, shift);
            let far = constrain(b[i], self.x[i], strength, shift);
            self.sum[i] += tap * (near + far);
            if LIMITS {
                self.max[i] = self.max[i].max(a[i]).max(b[i]);
                self.min[i] = (self.min[i] as u16).min(a[i] as u16).min(b[i] as u16) as i16;
            }
        }
    }
}

/// The filter for a block of whose samples some may be [`OUTSIDE`], two rows at
/// a time.
struct EdgeRows<'a, S, const PRIMARY: bool, const SECONDARY: bool> {
    /// A window with the place of the first sample.
    block: (&'a Window, u8),
    primary: Side<u8, 2>,
    /// For the primary samples.
    taps: [i16; 2],
    secondary: Side<u8, 4>,
    out: &'a mut [[S; 16]],
}

impl<S: Sample, const PRIMARY: bool, const SECONDARY: bool> Kernel
    for EdgeRows<'_, S, PRIMARY, SECONDARY>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { block: (window, start), primary, taps, secondary, out } = self;
        for (y, out) in out.iter_mut().enumerate() {
            let at = start + (y * 2 * WINDOW_STRIDE) as u8;
            let x = two_rows(window, at);
            let mut sums = EdgeSums { x, sum: [0; 16], max: x, min: x };
            // Written out for each pair of samples: the compiler makes no
            // vectors of a loop over them.
            macro_rules! add {
                ($side:expr, $k:literal, $tap:expr) => {{
                    let Side { places, strength, shift } = &$side;
                    let ends = [at.wrapping_add(places[$k]), at.wrapping_sub(places[$k])];
                    let ends = ends.map(|at| two_rows(window, at));
                    if PRIMARY && SECONDARY {
                        sums.add::<true>(ends, $tap, *strength, *shift);
                    } else {
                        sums.add::<false>(ends, $tap, *strength, *shift);
                    }
                }};
            }
            if PRIMARY {
                add!(primary, 0, taps[0]);
                add!(primary, 1, taps[1]);
            }
            if SECONDARY {
                let [near, far] = CDEF_SEC_TAPS;
                add!(secondary, 0, near);
                add!(secondary, 1, near);
                add!(secondary, 2, far);
                add!(secondary, 3, far);
            }
            let EdgeSums { x, sum, max, min } = sums;
            for i in 0..16 {
                let y = x[i] + ((8 + sum[i] + (sum[i] >> 15)) >> 4);
                // One set of samples alone weighs 12 / 16 at most, so the
                // result can't pass the farthest of them.
                let y = if PRIMARY && SECONDARY { y.max(min[i]).min(max[i]) } else { y };
                out[i] = S::from_u16(y as u16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::testing;
    use super::*;

    /// An 8x8 block, in the middle of others.
    fn plane(sample: impl Fn(usize, usize) -> u16) -> Plane<u16> {
        let mut plane = Plane::new(24, 24, (24, 24));
        for i in 0..8 {
            for j in 0..8 {
                plane.row_mut(8 + i)[8 + j] = sample(i, j);
            }
        }
        plane
    }

    /// The band from row `y` on.
    fn band(plane: &Plane<u16>, y: usize) -> Band<u16> {
        let mut band = Band::default();
        band.load(std::slice::from_ref(plane), &[], y, 8, (24, 24));
        band
    }

    /// The direction of the block in the middle.
    fn direction(plane: &Plane<u16>, shift: u32) -> (usize, i32) {
        find_direction(&band(plane, 8), 8, shift, &mut Room::default())
    }

    #[test]
    fn the_direction_is_the_one_along_which_samples_are_equal() {
        // The number of the line through a sample, for each direction.
        let lines: [fn(usize, usize) -> usize; 8] = [
            |i, j| i + j,
            |i, j| i + j / 2,
            |i, _| i,
            |i, j| 3 + i - j / 2,
            |i, j| 7 + i - j,
            |i, j| 3 + j - i / 2,
            |_, j| j,
            |i, j| j + i / 2,
        ];
        for (wanted, line) in lines.iter().enumerate() {
            let sample = |i, j| ((line(i, j) + 1).pow(2) * 37 % 251) as u16;
            let (found, variance) = direction(&plane(sample), 0);
            assert_eq!(found, wanted);
            // More bits only matter in the filter itself.
            let ten_bits = plane(|i, j| sample(i, j) << 2 | (i as u16 & 3));
            assert_eq!(direction(&ten_bits, 2), (wanted, variance));
        }
    }

    #[test]
    fn the_variance_of_a_clear_and_of_no_direction() {
        assert_eq!(direction(&plane(|_, _| 77), 0).1, 0);
        assert_eq!(direction(&plane(|_, _| 128), 0), (0, 0));
        // Rows of 16 above and below the middle: each sums to 128, so the
        // best direction has 8 * 128 * 128 * 105 and the one across it 0.
        let rows = plane(|i, _| if i % 2 == 0 { 144 } else { 112 });
        assert_eq!(direction(&rows, 0), (2, 13440));
    }

    /// 7.15.1: the primary strength depends on the variance, but whether there
    /// is a direction only on the strength in the frame header.
    #[test]
    fn a_faint_direction_counts_without_a_primary_filter() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut frame = Frame::default();
        let faint = band(&plane(|i, _| 128 + (i as u16 & 1)), 8);
        frame.start(&parts.seq, &parts.header);
        let get = |strengths: [(u8, u8); 2]| {
            filters(&frame, 5, strengths, 0, &faint, &mut Room::default(), 2)
        };
        let filter = |primary: u16, secondary: u16, damping: u32, dir: usize| {
            Some(Filter { primary, secondary, damping, dir, shift: 0 })
        };
        // The variance is 13. 1 * 4 / 16 is rounded to 0 and 2 * 4 / 16 to 1.
        let all = get([(1, 2), (1, 2)]);
        assert_eq!(all, [filter(0, 2, 5, 2), filter(1, 2, 4, 2), None]);
        let all = get([(2, 0), (0, 2)]);
        assert_eq!(all, [filter(1, 0, 5, 2), filter(0, 2, 4, 0), None]);
        let all = get([(0, 2), (3, 0)]);
        assert_eq!(all, [filter(0, 2, 5, 0), filter(3, 0, 4, 2), None]);
        assert_eq!(get([(1, 0), (0, 0)]), [None; 3]);
    }

    /// `Cdef_Uv_Dir`: 4:2:2 has other directions for chroma, but none for
    /// blocks without a primary filter.
    #[test]
    fn chroma_of_half_the_width_turns_the_direction() {
        let mut parts = testing::first_frame(testing::DEFAULT);
        Arc::make_mut(&mut parts.seq).subsampling_y = false;
        let mut frame = Frame::default();
        frame.start(&parts.seq, &parts.header);
        let block = band(&plane(|i, j| 100 + 10 * (i + j) as u16), 8);
        let dirs = |strengths| {
            filters(&frame, 5, strengths, 0, &block, &mut Room::default(), 2)
                .map(|filter| filter.map(|filter| filter.dir))
        };
        assert_eq!(dirs([(4, 0), (4, 0)]), [Some(0), Some(7), None]);
        assert_eq!(dirs([(4, 0), (0, 1)]), [Some(0), Some(0), None]);
    }

    /// The rows of the block at column `x` of `band`, which are the same as
    /// samples of 8 bits.
    fn filtered(
        filter: Filter,
        band: &Band<u16>,
        x: usize,
        is_at_edge: bool,
    ) -> [[u16; 8]; 8] {
        let run = Run { x, w: 8, filter, is_at_edge };
        let mut out = [[0; 8]; 8];
        run.write(band, out.as_flattened_mut(), 8);
        let mut small = [[0; 8]; 8];
        run.write(&small_band(band), small.as_flattened_mut(), 8);
        assert_eq!(small.map(|row| row.map(u16::from)), out);
        out
    }

    fn small_band(band: &Band<u16>) -> Band<u8> {
        let Band { stride, h, step, loaded, limits, .. } = *band;
        let samples = band.samples.iter().map(|&sample| sample as u8).collect();
        Band { samples, stride, h, step, loaded, limits }
    }

    #[test]
    fn a_lone_sample_is_pulled_towards_its_neighbours() {
        let mut plane = plane(|_, _| 100);
        plane.data.fill(100);
        plane.row_mut(12)[12] = 110;
        // A primary filter of strength 4 along rows, damping 3 + 2.
        let filter = Filter { primary: 4, secondary: 0, damping: 5, dir: 2, shift: 0 };
        let out = filtered(filter, &band(&plane, 8), 8, false);
        assert_eq!(out, filtered(filter, &band(&plane, 8), 8, true));
        // Each difference of 10 counts 4 - (10 >> 3) = 3, with the weights
        // 4 and 2 on both sides: -36 / 16 is rounded to -2.
        assert_eq!(out[4], [100, 100, 100, 101, 108, 101, 100, 100]);
        assert_eq!(out[3], [100; 8]);
    }

    #[test]
    fn samples_outside_the_picture_do_not_count() {
        let mut plane = plane(|_, _| 100);
        plane.data.fill(100);
        plane.row_mut(1)[22] = 108;
        plane.row_mut(1)[0] = 90;
        let band = band(&plane, 0);
        let row = |x: usize, i: usize| -> [i16; 16] {
            *band.window(x, 8)[i * WINDOW_STRIDE..].first_chunk().unwrap()
        };
        assert_eq!([row(16, 0), row(16, 1), row(0, 1)], [[OUTSIDE; 16]; 3]);
        assert_eq!(row(0, 3)[..4], [OUTSIDE, OUTSIDE, 90, 100]);
        assert_eq!(row(8, 3)[..12], [100; 12]);
        assert_eq!(row(16, 3)[7..10], [100, 108, 100]);
        assert_eq!(row(16, 3)[10..], [OUTSIDE; 6]);
        // Both filters in the corner, the primary one along rows.
        let filter = Filter { primary: 4, secondary: 4, damping: 5, dir: 2, shift: 0 };
        let out = filtered(filter, &band, 16, true);
        assert_eq!((out[0][0], out[7]), (100, [100; 8]));
        // A difference of 8 counts 4 - (8 >> 3) = 3. The primary samples: 4
        // on both sides, 2 on the left only. The secondary ones: (1, 1),
        // (1, -1), (-1, 1) and (-1, -1) with 2, and those two away, of which
        // only (2, -2) is in the picture, with 1. -(30 + 24 + 3) / 16 is
        // rounded to -4.
        assert_eq!(out[1][6], 104);
        // The highest and the lowest sample leave the missing ones out.
        let mut window = band.window(16, 8);
        for sample in window.iter_mut().filter(|sample| **sample != OUTSIDE) {
            *sample = 0;
        }
        let mut out = [[1u8; 16]; 4];
        filter.edge_rows(&window, 1, &mut out);
        assert_eq!(out, [[0; 16]; 4]);
    }

    #[test]
    fn a_band_keeps_the_rows_above_from_before_the_filter() {
        let mut plane = plane(|_, _| 0);
        for y in 0..24 {
            plane.row_mut(y).fill(y as u16);
        }
        let mut band = band(&plane, 0);
        // The filter writes the first band.
        plane.data[..8 * 24].fill(77);
        band.load(std::slice::from_ref(&plane), &[], 8, 8, (24, 24));
        let column = |band: &Band<u16>| -> Vec<u16> {
            band.samples.chunks(band.stride).map(|row| row[BORDER]).collect()
        };
        let expected: Vec<u16> = (6..18).collect();
        assert_eq!(column(&band), expected);
        // Without the band before it, the rows come from those that were
        // kept, even if the plane has them.
        band.loaded = None;
        let kept = Plane { data: [[6; 24], [7; 24]].concat(), top: 6, ..plane.clone() };
        band.load(std::slice::from_ref(&plane), &[kept], 8, 8, (24, 24));
        assert_eq!(column(&band), expected);
    }

    #[test]
    fn two_planes_share_a_band() {
        let u = plane(|i, j| (10 * i + j) as u16);
        let v = plane(|i, j| (100 + 10 * i + j) as u16);
        let mut band = Band::default();
        band.load(&[u, v], &[], 8, 4, (24, 24));
        let (window, start) = (band.window(8 * 2, 4), 2 * (16 + 2));
        let second_row = two_rows(&window, start + 16);
        assert_eq!(second_row[..8], [10, 110, 11, 111, 12, 112, 13, 113]);
        // The next sample of the same plane is two places further.
        let next = two_rows(&window, start + 16 + 2);
        assert_eq!(next[..8], [11, 111, 12, 112, 13, 113, 14, 114]);
    }

    /// Every way to filter many blocks at once against the filter for the edge,
    /// which works on one with signed numbers.
    fn check_runs<S: Sample>(bits: u8) {
        let mut state = 9u32;
        let mut noise = |range: u32| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (state >> 12) % range
        };
        let (shift, max) = (u32::from(bits) - 8, (1 << bits) - 1);
        // Smooth areas, where much gets through, and the lowest and the highest
        // samples side by side.
        let planes = [0, 1].map(|_| {
            let mut plane = Plane::<S>::new(96, 24, (96, 24));
            for sample in &mut plane.data {
                let value = [noise(8 << shift), max, max - noise(20), noise(max + 1)];
                *sample = S::from_u16(value[noise(4) as usize] as u16);
            }
            plane
        });
        for (planes, h) in [(&planes[..1], 8), (&planes[..], 4), (&planes[..], 8)] {
            let mut band = Band::default();
            band.load(planes, &[], 8, h, (96 / planes.len(), 24));
            for i in 0..8 * 4 * 5 * 8 {
                let filter = Filter {
                    primary: [0, 1, 4, 15, 6][i / 32 % 5] << shift,
                    secondary: [0, 1, 2, 4][i / 8 % 4] << shift,
                    damping: 2 + noise(5) + shift,
                    dir: i % 8,
                    shift,
                };
                if (filter.primary, filter.secondary) == (0, 0) {
                    continue;
                }
                let run = Run { x: 16, w: 8 * (1 + i / 160), filter, is_at_edge: false };
                let mut out = [S::default(); 80 * 8];
                run.write(&band, &mut out, 80);
                let mut expected = [S::default(); 80 * 8];
                for x in (0..run.w).step_by(8) {
                    let one = Run { x: 16 + x, w: 8, filter, is_at_edge: true };
                    one.write(&band, &mut expected[x..], 80);
                }
                assert_eq!(out, expected, "{bits} bits, {run:?}, {h} rows, {}", band.step);
            }
        }
    }

    #[test]
    fn blocks_filtered_together_are_the_same_as_one_by_one() {
        check_runs::<u8>(8);
        check_runs::<u16>(10);
        check_runs::<u16>(12);
    }

    #[test]
    fn a_run_goes_back_into_its_planes() {
        let samples = |first: usize| {
            let mut plane = Plane::<u16>::new(48, 24, (48, 24));
            for (at, sample) in plane.data.iter_mut().enumerate() {
                *sample = (first + 10 * (at / plane.stride) + at % plane.stride) as u16;
            }
            plane
        };
        let mut planes = [samples(1), samples(501)];
        let before = planes.clone();
        // Every difference is too large for these strengths.
        let filter = Filter { primary: 1, secondary: 0, damping: 0, dir: 2, shift: 0 };
        for h in [4, 8] {
            let mut band = Band::default();
            band.load(&before, &[], 8, h, (48, 24));
            // All lengths, for which there is room of different sizes.
            for i in 0..=8 {
                let (w, is_at_edge) = if i == 0 { (8, true) } else { (8 * i, false) };
                for plane in &mut planes {
                    plane.data.fill(7);
                }
                Run { x: 16, w, filter, is_at_edge }.filter(&band, &mut planes);
                for (plane, before) in planes.iter().zip(&before) {
                    for y in 0..24 {
                        let mut expected = [7; 48];
                        if (8..8 + h).contains(&y) {
                            expected[8..][..w / 2].copy_from_slice(&before.row(y)[8..][..w / 2]);
                        }
                        assert_eq!(plane.row(y)[..48], expected, "{w} columns, {h} rows, row {y}");
                    }
                }
            }
        }
    }
}
