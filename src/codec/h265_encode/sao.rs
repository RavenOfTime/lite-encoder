//! Sample adaptive offset, spec 8.7.3: small corrections of the deblocked
//! samples, chosen for each coding tree block and sent with it.
//!
//! There are two kinds. Either four neighbouring bands of the 32 that the range
//! of samples is divided into are moved; or samples are sorted by how they
//! compare with two neighbours in one of four directions, and local peaks are
//! cut and valleys filled. For each kind the encoder adds up how far the
//! samples are from the source, which gives the best offsets and what they save
//! at once (Fu and others, "Sample adaptive offset in the HEVC standard",
//! 2012).

use super::bins::{at, Bins, Contexts, Tally};
use super::field::SHIFT;
use super::plane::{Picture, Plane};
use super::price::Price;
use crate::avx2::{self, Kernel};

/// The offsets of one component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Offsets {
    #[default]
    None,
    /// The first of four bands (`sao_band_position`).
    Bands { first: u8, offsets: [i8; 4] },
    /// The direction (`SaoEoClass`), and the offsets of valleys, of two kinds of
    /// corners, and of peaks.
    Edges { direction: u8, offsets: [i8; 4] },
}

/// Those of a coding tree block, and where they come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Correction {
    pub(super) components: [Offsets; 3],
    pub(super) source: Source,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Source {
    #[default]
    Own,
    /// The same as in the block to the left, or in the one above.
    Left,
    Above,
}

/// The neighbour before a sample in each direction, as column and row. The one
/// after it is on the other side.
const DIRECTIONS: [(isize, isize); 4] = [(-1, 0), (0, -1), (-1, -1), (1, -1)];

/// The largest offset of 8-bit samples.
const MOST: i32 = 7;

/// `sao` of a coding tree block, spec 7.3.8.3. `beside` is whether there are
/// blocks to the left and above.
pub(super) fn write<B: Bins>(bins: &mut B, correction: &Correction, beside: [bool; 2]) {
    for (there, source) in beside.into_iter().zip([Source::Left, Source::Above]) {
        if there {
            bins.bin(at::SAO_MERGE, (correction.source == source).into());
            if correction.source == source {
                return;
            }
        }
    }
    let [luma, cb, cr] = &correction.components;
    write_kind(bins, luma);
    write_offsets(bins, luma, true);
    write_kind(bins, cb);
    write_offsets(bins, cb, true);
    write_offsets(bins, cr, false);
}

/// `sao_type_idx_luma` or `sao_type_idx_chroma`.
fn write_kind<B: Bins>(bins: &mut B, offsets: &Offsets) {
    bins.bin(at::SAO_TYPE, (*offsets != Offsets::None).into());
    match offsets {
        Offsets::None => {}
        Offsets::Bands { .. } => bins.even(0, 1),
        Offsets::Edges { .. } => bins.even(1, 1),
    }
}

/// The offsets of one component. Both of chroma have the same direction, which
/// only comes with the first of them.
fn write_offsets<B: Bins>(bins: &mut B, offsets: &Offsets, is_first: bool) {
    let mut sizes = |offsets: &[i8; 4]| {
        for offset in offsets {
            let size = u32::from(offset.unsigned_abs());
            let end = u32::from(size < MOST as u32);
            bins.even(((1 << size) - 1) << end, size + end);
        }
    };
    match offsets {
        Offsets::None => {}
        Offsets::Bands { first, offsets } => {
            sizes(offsets);
            for offset in offsets.iter().filter(|&&offset| offset != 0) {
                bins.even((*offset < 0).into(), 1);
            }
            bins.even(u32::from(*first), 5);
        }
        Offsets::Edges { direction, offsets } => {
            sizes(offsets);
            if is_first {
                bins.even(u32::from(*direction), 2);
            }
        }
    }
}

/// How many samples of a kind there are, and how much they are too low
/// together.
#[derive(Debug, Clone, Copy, Default)]
struct Class {
    count: i32,
    missing: i32,
}

impl Class {
    /// By how much the squared error changes with this offset.
    fn change(&self, offset: i32) -> i64 {
        i64::from(offset) * (i64::from(offset) * i64::from(self.count) - 2 * i64::from(self.missing))
    }

    /// The best offset within limits, weighed against its bits, and its cost
    /// over that of none.
    fn best(&self, (low, high): (i32, i32), weigh: &impl Fn(i64) -> i64) -> (i32, i64) {
        if self.count == 0 {
            return (0, 0);
        }
        let mut offset = (2 * self.missing + self.count).div_euclid(2 * self.count).clamp(low, high);
        let mut best = (0, 0);
        while offset != 0 {
            // A one for each step, more than an offset of 0 takes.
            let cost = weigh(self.change(offset)) + i64::from(offset.abs()) * i64::from(super::bins::BIT);
            if cost < best.1 {
                best = (offset, cost);
            }
            offset -= offset.signum();
        }
        best
    }
}

/// What was measured in one component of a coding tree block.
#[derive(Clone, Copy)]
struct Measured {
    edges: [[Class; 5]; 4],
    bands: [Class; 32],
}

/// A block of samples in a plane.
#[derive(Debug, Clone, Copy)]
pub(super) struct Region {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

/// 0 to 4 by how a sample compares with its two neighbours: a valley, a corner
/// below, nothing special, a corner above, and a peak.
#[inline(always)]
fn compare(sample: u8, a: u8, b: u8) -> usize {
    let sign = |other: u8| i32::from(sample > other) - i32::from(sample < other);
    (2 + sign(a) + sign(b)) as usize
}

fn measure(deblocked: &Plane, source: &Plane, region: Region) -> Measured {
    Measured {
        edges: DIRECTIONS.map(|direction| avx2::run(Edges { deblocked, source, region, direction })),
        bands: bands(deblocked, source, region),
    }
}

fn bands(deblocked: &Plane, source: &Plane, region: Region) -> [Class; 32] {
    // Both sums of a band are in one number, the count above 32 bits. Samples
    // next to each other are often in the same band, and take turns so that one
    // need not wait for the other.
    let mut turns = [[0i64; 32]; 4];
    for row in region.y..region.y + region.height {
        let line = |plane: &Plane| plane.offset(region.x as i32, row as i32);
        let from = &source.samples[line(source)..][..region.width];
        let line = &deblocked.samples[line(deblocked)..][..region.width];
        for (from, line) in from.as_chunks::<4>().0.iter().zip(line.as_chunks::<4>().0) {
            for ((turn, &source), &sample) in turns.iter_mut().zip(from).zip(line) {
                turn[usize::from(sample >> 3)] += (1 << 32) + i64::from(source) - i64::from(sample);
            }
        }
    }
    std::array::from_fn(|band| {
        let sum: i64 = turns.iter().map(|turn| turn[band]).sum();
        let missing = sum as i32;
        Class { count: ((sum - i64::from(missing)) >> 32) as i32, missing }
    })
}

/// Sorts the samples of a region by how they compare with their neighbours in
/// one direction.
struct Edges<'a> {
    deblocked: &'a Plane,
    source: &'a Plane,
    region: Region,
    direction: (isize, isize),
}

/// How many samples are compared at once.
const WIDTH: usize = 16;

/// So many samples of a line, or fewer: the others are all the same, and with
/// them nothing special.
#[inline(always)]
fn load(plane: &Plane, at: usize, count: usize) -> [u8; WIDTH] {
    if count == WIDTH {
        return *plane.samples[at..].first_chunk().expect("the region lies in the plane");
    }
    let mut samples = [0; WIDTH];
    samples[..count].copy_from_slice(&plane.samples[at..][..count]);
    samples
}

impl Kernel for Edges<'_> {
    type Output = [Class; 5];

    #[inline(always)]
    fn run(self) -> [Class; 5] {
        let Edges { deblocked, source, region, direction } = self;
        let mut classes = [Class::default(); 5];
        let Region { x, y, width, height } = region;
        let (first, end) = columns(deblocked, x, width, direction);
        let (top, bottom) = lines(deblocked, y, height, direction);
        let step = direction.1 * deblocked.stride as isize + direction.0;
        for left in (first..end).step_by(WIDTH) {
            let count = (end - left).min(WIDTH);
            // No sum gets above 64 times 255.
            let (mut counts, mut missing) = ([[0i16; WIDTH]; 4], [[0i16; WIDTH]; 4]);
            for row in top..bottom {
                let at = deblocked.offset((x + left) as i32, row as i32);
                let sample = load(deblocked, at, count);
                let a = load(deblocked, at.wrapping_add_signed(step), count);
                let b = load(deblocked, at.wrapping_add_signed(-step), count);
                let source = load(source, source.offset((x + left) as i32, row as i32), count);
                for i in 0..WIDTH {
                    let sign = |other: u8| i16::from(sample[i] > other) - i16::from(sample[i] < other);
                    let (class, off) = (sign(a[i]) + sign(b[i]), i16::from(source[i]) - i16::from(sample[i]));
                    for (kind, wanted) in [-2, -1, 1, 2].into_iter().enumerate() {
                        let mask = -i16::from(class == wanted);
                        counts[kind][i] -= mask;
                        missing[kind][i] += off & mask;
                    }
                }
            }
            for (kind, class) in [0, 1, 3, 4].into_iter().enumerate() {
                classes[class].count += counts[kind].iter().map(|&count| i32::from(count)).sum::<i32>();
                classes[class].missing += missing[kind].iter().map(|&missing| i32::from(missing)).sum::<i32>();
            }
        }
        classes
    }
}

/// The columns of a region whose two neighbours are in the picture.
#[inline(always)]
fn columns(plane: &Plane, x: usize, width: usize, direction: (isize, isize)) -> (usize, usize) {
    match direction.0 {
        0 => (0, width),
        _ => (usize::from(x == 0), width - usize::from(x + width == plane.width)),
    }
}

/// The same for its lines, which are those of the plane.
#[inline(always)]
fn lines(plane: &Plane, y: usize, height: usize, direction: (isize, isize)) -> (usize, usize) {
    match direction.1 {
        0 => (y, y + height),
        _ => (y.max(1), (y + height).min(plane.height - 1)),
    }
}

/// The neighbours of these columns of a line that begins at `at`.
#[inline(always)]
fn beside(plane: &Plane, at: usize, direction: (isize, isize), (first, end): (usize, usize)) -> (&[u8], &[u8]) {
    let step = direction.1 * plane.stride as isize + direction.0;
    let line = |step: isize| &plane.samples[(at + first).wrapping_add_signed(step)..][..end - first];
    (line(step), line(-step))
}

/// Chooses the correction of a coding tree block.
///
/// `region` is what can be measured of it already, in luma samples: the filter
/// still changes the lowest lines when the next row comes. `left` and `above`
/// are the corrections of the blocks there.
pub(super) fn choose(
    deblocked: &Picture,
    source: &Picture,
    region: Region,
    neighbours: [Option<&Correction>; 2],
    contexts: &Contexts,
    price: &Price,
) -> Correction {
    let measured: [Measured; 3] = std::array::from_fn(|component| {
        let shift = SHIFT[component];
        let (deblocked, source) = match component {
            0 => (&deblocked.luma, &source.luma),
            _ => (&deblocked.chroma[component - 1], &source.chroma[component - 1]),
        };
        let region = Region {
            x: region.x >> shift,
            y: region.y >> shift,
            width: region.width >> shift,
            height: region.height >> shift,
        };
        measure(deblocked, source, region)
    });
    let weigh = |component: usize, change: i64| {
        let cost = price.errors(component, change.unsigned_abs().min(u32::MAX.into()) as u32) as i64;
        if change < 0 { -cost } else { cost }
    };
    let bits = |correction: &Correction| {
        let mut contexts = contexts.clone();
        let mut tally = Tally::new(&mut contexts);
        write(&mut tally, correction, neighbours.map(|neighbour| neighbour.is_some()));
        i64::from(tally.price)
    };
    let cost_of = |correction: &Correction| {
        let changes: i64 = (0..3)
            .map(|component| weigh(component, change(&measured[component], &correction.components[component])))
            .sum();
        changes + bits(correction)
    };

    let luma = best_offsets(&measured[..1], &|change| weigh(0, change))[0];
    let chroma = best_offsets(&measured[1..], &|change| weigh(1, change));
    let mut best = Correction { components: [luma, chroma[0], chroma[1]], source: Source::Own };
    let mut least = cost_of(&best);
    for (neighbour, from) in neighbours.into_iter().zip([Source::Left, Source::Above]) {
        if let Some(neighbour) = neighbour {
            let same = Correction { components: neighbour.components, source: from };
            let cost = cost_of(&same);
            if cost < least {
                (best, least) = (same, cost);
            }
        }
    }
    let nothing = Correction::default();
    if cost_of(&nothing) < least { nothing } else { best }
}

/// By how much offsets change the squared error.
fn change(measured: &Measured, offsets: &Offsets) -> i64 {
    match offsets {
        Offsets::None => 0,
        Offsets::Bands { first, offsets } => (0..4)
            .map(|i| measured.bands[(usize::from(*first) + i) % 32].change(offsets[i].into()))
            .sum(),
        Offsets::Edges { direction, offsets } => [0, 1, 3, 4]
            .iter()
            .zip(offsets)
            .map(|(&class, &offset)| measured.edges[usize::from(*direction)][class].change(offset.into()))
            .sum(),
    }
}

/// The best offsets for luma, or for both chroma components, which have the
/// same kind and direction.
fn best_offsets(measured: &[Measured], weigh: &impl Fn(i64) -> i64) -> [Offsets; 2] {
    let bit = i64::from(super::bins::BIT);
    let mut best = [Offsets::None; 2];
    let mut least = 0;
    for direction in 0..4 {
        let mut trial = [Offsets::None; 2];
        // The kind and the direction, and the end of each offset.
        let mut cost = (1 + 2 + 4 * measured.len() as i64) * bit;
        for (measured, trial) in measured.iter().zip(&mut trial) {
            let classes = &measured.edges[usize::from(direction)];
            let mut offsets = [0; 4];
            for (i, class) in [0, 1, 3, 4].into_iter().enumerate() {
                let limits = if class < 2 { (0, MOST) } else { (-MOST, 0) };
                let (offset, more) = classes[class].best(limits, weigh);
                offsets[i] = offset as i8;
                cost += more;
            }
            *trial = Offsets::Edges { direction, offsets };
        }
        if cost < least {
            (best, least) = (trial, cost);
        }
    }
    let mut trial = [Offsets::None; 2];
    let mut cost = bit;
    for (measured, trial) in measured.iter().zip(&mut trial) {
        // Each band by itself, with a sign for its offset, and then the best
        // four in a row.
        let bands = measured.bands.map(|class| {
            let (offset, cost) = class.best((-MOST, MOST), weigh);
            if cost + bit < 0 { (offset, cost + bit) } else { (0, 0) }
        });
        let sum = |first: usize| (0..4).map(|i| bands[(first + i) % 32].1).sum::<i64>();
        let first = (0..32).min_by_key(|&first| sum(first)).unwrap_or(0);
        *trial = Offsets::Bands { first: first as u8, offsets: std::array::from_fn(|i| bands[(first + i) % 32].0 as i8) };
        cost += sum(first) + (4 + 5) * bit;
    }
    if cost < least { trial } else { best }
}

/// Copies a region of a deblocked plane and corrects it on the way.
pub(super) fn apply(from: &Plane, to: &mut Plane, region: Region, offsets: &Offsets) {
    let Region { x, y, width, height } = region;
    for row in y..y + height {
        let at = from.offset(x as i32, row as i32);
        let line = &from.samples[at..][..width];
        let out = to.offset(x as i32, row as i32);
        let out = &mut to.samples[out..][..width];
        out.copy_from_slice(line);
        match offsets {
            Offsets::None => {}
            Offsets::Bands { first, offsets } => {
                for (out, &sample) in out.iter_mut().zip(line) {
                    let band = (sample >> 3).wrapping_sub(*first) & 31;
                    if let Some(&offset) = offsets.get(usize::from(band)) {
                        *out = sample.saturating_add_signed(offset);
                    }
                }
            }
            Offsets::Edges { direction, offsets } => {
                let direction = DIRECTIONS[usize::from(*direction & 3)];
                let (first, end) = columns(from, x, width, direction);
                if direction.1 != 0 && (row == 0 || row + 1 == from.height) {
                    continue;
                }
                let (before, after) = beside(from, at, direction, (first, end));
                let by_class = [offsets[0], offsets[1], 0, offsets[2], offsets[3]];
                for (((out, &sample), &a), &b) in out[first..end].iter_mut().zip(&line[first..end]).zip(before).zip(after) {
                    *out = sample.saturating_add_signed(by_class[compare(sample, a, b)]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::bins::Start;
    use super::*;

    fn picture(width: usize, height: usize, mut sample: impl FnMut(usize) -> u8) -> Picture {
        let mut picture = Picture::new(width, height, 0);
        let Picture { luma, chroma: [cb, cr] } = &mut picture;
        for plane in [luma, cb, cr] {
            plane.samples.iter_mut().enumerate().for_each(|(i, to)| *to = sample(i));
        }
        picture
    }

    /// Steps as a decoder leaves them, and the smoother source.
    fn pictures(width: usize, height: usize) -> [Picture; 2] {
        let mut state = 5u32;
        let mut next = move || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            state >> 16
        };
        let source = picture(width, height, |i| (100.0 + 80.0 * (i as f64 * 0.013).sin()) as u8);
        let mut rebuilt = picture(width, height, |_| (next() % 7) as u8);
        let Picture { luma, chroma: [cb, cr] } = &mut rebuilt;
        for (to, from) in [luma, cb, cr].into_iter().zip([&source.luma, &source.chroma[0], &source.chroma[1]]) {
            for (to, from) in to.samples.iter_mut().zip(&from.samples) {
                *to += from / 6 * 6;
            }
        }
        [rebuilt, source]
    }

    /// The clause as it is written, sample by sample.
    #[test]
    fn samples_are_sorted_as_defined() {
        let (width, height) = (88, 72);
        let [Picture { luma: rebuilt, .. }, Picture { luma: source, .. }] = pictures(width, height);
        let regions = [(0, 0, 64, 64), (64, 0, 24, 60), (0, 60, 64, 12), (64, 60, 24, 12), (0, 0, 88, 72), (32, 32, 8, 8)];
        for (x, y, width_in, height_in) in regions {
            let region = Region { x, y, width: width_in, height: height_in };
            let mut expected = Measured { edges: [[Class::default(); 5]; 4], bands: [Class::default(); 32] };
            let at = |x: usize, y: usize| rebuilt.samples[rebuilt.offset(x as i32, y as i32)];
            for (x, y) in (0..width_in * height_in).map(|i| (x + i % width_in, y + i / width_in)) {
                let sample = at(x, y);
                let missing = i32::from(source.samples[source.offset(x as i32, y as i32)]) - i32::from(sample);
                let note = |class: &mut Class| *class = Class { count: class.count + 1, missing: class.missing + missing };
                note(&mut expected.bands[usize::from(sample / 8)]);
                for ((dx, dy), classes) in DIRECTIONS.into_iter().zip(&mut expected.edges) {
                    let beside = [(dx, dy), (-dx, -dy)].map(|(dx, dy)| (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy)));
                    if beside.iter().all(|&(x, y)| x < width && y < height) {
                        let [a, b] = beside.map(|(x, y)| at(x, y));
                        note(&mut classes[compare(sample, a, b)]);
                    }
                }
            }
            let measured = measure(&rebuilt, &source, region);
            for (mine, expected) in measured.edges.iter().zip(&expected.edges) {
                // Nobody asks for what is nothing special.
                for class in [0, 1, 3, 4] {
                    assert_eq!((mine[class].count, mine[class].missing), (expected[class].count, expected[class].missing));
                }
            }
            for (mine, expected) in measured.bands.iter().zip(&expected.bands) {
                assert_eq!((mine.count, mine.missing), (expected.count, expected.missing));
            }
        }
    }

    /// Correcting changes the error by just what was expected of it, and for
    /// the better.
    #[test]
    fn corrections_save_what_they_promise() {
        let [rebuilt, source] = pictures(96, 64);
        let contexts = Contexts::new(Start::Intra, 32);
        let price = Price::new(32, 0.6);
        let region = Region { x: 0, y: 0, width: 96, height: 64 };
        let chosen = choose(&rebuilt, &source, region, [None, None], &contexts, &price);
        let planes = |picture: &Picture| [picture.luma.clone(), picture.chroma[0].clone(), picture.chroma[1].clone()];
        let error = |a: &Plane, b: &Plane| -> i64 {
            a.samples.iter().zip(&b.samples).map(|(a, b)| i64::from(a.abs_diff(*b)).pow(2)).sum()
        };
        for (component, ((from, source), offsets)) in
            planes(&rebuilt).iter().zip(&planes(&source)).zip(&chosen.components).enumerate()
        {
            let shift = SHIFT[component];
            let region = Region { x: 0, y: 0, width: 96 >> shift, height: 64 >> shift };
            let mut to = from.clone();
            apply(from, &mut to, region, offsets);
            let saved = error(&to, source) - error(from, source);
            assert_eq!(saved, change(&measure(from, source, region), offsets));
            assert!(*offsets != Offsets::None && saved < 0, "component {component}: {offsets:?} changes {saved}");
        }
    }
}
