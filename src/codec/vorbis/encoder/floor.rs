//! The floor: how large a step of the residue is along the spectrum (section 7
//! of the specification).
//!
//! It is drawn with straight lines between points, in dB. The points stand on
//! the ear's scale, and each is sent as its distance from the line between two
//! that come before it in the list, coarse ones first. A point on that line
//! costs next to nothing, so the choice is for each point whether what it
//! saves in the residue is worth its bits.

use super::bits::BitWriter;
use super::book::Book;
use crate::avx2::{self, Kernel};
use crate::codec::sound_coding::cost::FAR;
use crate::codec::sound_coding::math::{log2, sum};
use crate::codec::vorbis::bits::bit_length;
use crate::codec::vorbis::tables::INVERSE_DB;

/// Heights go in steps of so many entries of the table, up to `RANGE`.
pub(super) const STEP: usize = 4;
const RANGE: i32 = 64;

/// Points of a long and a short block between the two ends: one less than a
/// power of two, each round of the list halving the distances.
const ROUNDS: [u32; 2] = [3, 4];
const MOST_POINTS: usize = 17;
const MOST_PARTS: usize = 4;

/// Entries of the table per octave of the step, and the last one, for 1.0.
const PER_OCTAVE: f32 = 11.009;
const TOP: f32 = 255.0;
/// What it costs in bits if the step for a line is off by one entry of the
/// table: the second order of `error + bits` around the best step.
const OFF_BY_ONE: f32 = 0.007;
/// Share of that for lines that are likely 0 whatever the step.
const SILENT_LINES: f32 = 0.01;

/// How the points of a part of the list are sent: a book tells for all of them
/// how large they are, and one for each size the rest. The first size is 0.
pub(super) const SIZES: usize = 4;
/// The first value of each size, and the end of the last.
pub(super) const FIRST: [usize; SIZES + 1] = [0, 1, 3, 7, 47];
/// How far a point may be from where it is expected.
const FURTHEST: i32 = 23;

pub(super) struct Class {
    pub points: usize,
    pub sizes: Book,
    /// For each size but the first.
    pub values: [Book; SIZES - 1],
}

/// The points for one block size.
pub(super) struct Points {
    /// In the order of the list, the first line and the end coming first.
    pub positions: Vec<usize>,
    /// The nearest points on both sides of each that come before it.
    neighbours: Vec<[usize; 2]>,
    /// The points' numbers from the lowest to the highest.
    sorted: Vec<usize>,
    /// The number of the class of each part, and its first point.
    pub parts: Vec<(usize, usize)>,
    /// The part each point is in, and the place of its size in the entry there.
    part_of: Vec<(usize, u32)>,
    /// How far along the way from its lower neighbour to the higher one each
    /// point is, in 2^32ths, rounded up.
    along: Vec<u64>,
    /// The neighbours' places among the sorted points: what is between them
    /// depends on the point.
    reach: Vec<[usize; 2]>,
}

impl Points {
    pub(super) fn new(sample_rate: u32, long: bool, lines: usize, classes: &[Class]) -> Points {
        let bark = |frequency: f64| 7.0 * (frequency / 650.0).asinh();
        let width = f64::from(sample_rate) / (2 * lines) as f64;
        let top = bark((f64::from(sample_rate) / 2.0).min(20_000.0));
        let rounds = ROUNDS[usize::from(long)];
        let count = 1usize << rounds;
        let mut places = vec![0; count + 1];
        for (i, place) in places.iter_mut().enumerate().skip(1) {
            *place = (650.0 * (top * i as f64 / count as f64 / 7.0).sinh() / width).round() as usize;
        }
        // At high sample rates they come closer than lines at the bottom.
        for i in 1..count {
            places[i] = places[i].max(places[i - 1] + 1);
        }
        places[count] = lines;
        let mut positions = vec![0, lines];
        for round in 0..rounds {
            positions.extend((0..1 << round).map(|i| places[((2 * i + 1) * count) >> (round + 1)]));
        }
        let mut sorted: Vec<usize> = (0..positions.len()).collect();
        sorted.sort_by_key(|&n| positions[n]);
        let neighbours: Vec<[usize; 2]> = (0..positions.len())
            .map(|n| {
                let before = |below: bool| {
                    (0..n).filter(|&m| (positions[m] < positions[n]) == below).min_by_key(|&m| positions[m].abs_diff(positions[n]))
                };
                [before(true).unwrap_or(0), before(false).unwrap_or(1)]
            })
            .collect();
        // The first two rounds share a part, later ones have parts of four
        // points and a class of their own.
        let first = if long { 0 } else { ROUNDS[1] as usize - 1 };
        let mut parts = vec![(first, 2)];
        let mut start = 5;
        for round in 2..rounds as usize {
            for _ in 0..(1 << round) / classes[first + round - 1].points {
                parts.push((first + round - 1, start));
                start += classes[first + round - 1].points;
            }
        }
        let mut part_of = vec![(0, 0); positions.len()];
        for (part, &(class, first)) in parts.iter().enumerate() {
            for (n, of) in part_of[first..first + classes[class].points].iter_mut().enumerate() {
                *of = (part, 2 * n as u32);
            }
        }
        let along = (0..positions.len())
            .map(|n| {
                let [low, high] = neighbours[n].map(|end| positions[end]);
                (positions[n] - low) as u64 * (1u64 << 32).div_ceil((high - low) as u64)
            })
            .collect();
        let reach = neighbours.iter().map(|ends| ends.map(|end| sorted.iter().position(|&n| n == end).unwrap_or(0))).collect();
        Points { positions, neighbours, sorted, parts, part_of, along, reach }
    }

    /// The height at a point of the line between its neighbours: the
    /// specification's `render_point`.
    #[inline(always)]
    fn expected(&self, heights: &[i32; MOST_POINTS], n: usize) -> i32 {
        let [low, high] = self.neighbours[n].map(|end| heights[end]);
        // The rounded factor gives the same as a division: it is off by less
        // than one part in 2^32 of at most 86 times 1024 squared.
        let rise = ((u64::from((high - low).unsigned_abs()) * self.along[n]) >> 32) as i32;
        if high < low { low - rise } else { low + rise }
    }

    pub(super) fn count(&self) -> usize {
        self.positions.len()
    }
}

/// How a height is sent that was expected to be another one.
#[inline(always)]
fn value(height: i32, expected: i32) -> usize {
    let (above, below) = (RANGE - expected, expected);
    let room = above.min(below);
    let difference = height - expected;
    (if difference >= 0 && difference < room {
        2 * difference
    } else if difference < 0 && -difference <= room {
        -2 * difference - 1
    } else if above > below {
        height
    } else {
        RANGE - 1 - height
    }) as usize
}

#[inline(always)]
fn size(value: usize) -> usize {
    FIRST[1..SIZES].iter().map(|&first| usize::from(value >= first)).sum()
}

/// One channel's floor as it is sent.
#[derive(Clone, Default)]
pub(super) struct Floor {
    /// The heights of the two ends, then what is sent for each other point.
    pub values: [u8; MOST_POINTS],
}

struct Draw<'a> {
    drawer: &'a Drawer<'a>,
    wanted: &'a Wanted<'a>,
}

impl Kernel for Draw<'_> {
    type Output = Floor;

    #[inline(always)]
    fn run(self) -> Floor {
        self.drawer.find(self.wanted)
    }
}

/// What the floor should be like.
pub(super) struct Wanted<'a> {
    /// The first line of each partition of the ear, and the end of the last.
    pub starts: &'a [usize],
    /// The best step in each.
    pub steps: &'a [f32],
    /// For how many lines the step matters.
    pub active: &'a [f32],
}

/// The error of the line from one point to the next: a square form in the two
/// heights.
#[derive(Clone, Copy, Default)]
struct Segment {
    constant: f32,
    linear: [f32; 2],
    square: [f32; 3],
}

impl Segment {
    #[inline(always)]
    fn add(&mut self, along: f32, height: f32, weight: f32) {
        let share = [1.0 - along, along];
        self.constant += weight * height * height;
        self.linear[0] += weight * height * share[0];
        self.linear[1] += weight * height * share[1];
        self.square[0] += weight * share[0] * share[0];
        self.square[1] += weight * share[0] * share[1];
        self.square[2] += weight * share[1] * share[1];
    }

    #[inline(always)]
    fn error(&self, a: f32, b: f32) -> f32 {
        self.constant - 2.0 * (a * self.linear[0] + b * self.linear[1])
            + a * a * self.square[0]
            + 2.0 * a * b * self.square[1]
            + b * b * self.square[2]
    }
}

/// A drawing being worked on. The points of the list form a tree: the two that
/// point `n` is halfway to in the next round are `2 n - 1` and `2 n`.
#[derive(Clone, Copy)]
struct Drawing {
    /// Points that aren't simply on the line between their neighbours.
    own: [bool; MOST_POINTS],
    heights: [i32; MOST_POINTS],
    values: [u8; MOST_POINTS],
    /// The bits of the values, and the entry for the sizes of each part.
    bits: [f32; MOST_POINTS],
    words: [u16; MOST_PARTS],
    /// The error between each point and the next one above it.
    errors: [f32; MOST_POINTS],
}

pub(super) struct Drawer<'a> {
    pub points: &'a Points,
    pub classes: &'a [Class],
}

impl Drawer<'_> {
    /// Move a point to `height`, or onto the line, and with it all points whose
    /// place depends on it.
    #[inline(always)]
    fn set(&self, drawing: &mut Drawing, segments: &[Segment], n: usize, height: Option<i32>) {
        let points = self.points;
        drawing.own[n] = height.is_some();
        if let Some(height) = height {
            drawing.heights[n] = height;
        }
        let (mut first, mut last) = (n, n);
        if n < 2 {
            drawing.values[n] = drawing.heights[n] as u8;
            (first, last) = (2, 2);
        }
        while first < points.count() {
            for n in first..=last {
                self.settle(drawing, n);
            }
            (first, last) = (2 * first - 1, 2 * last);
        }
        let reach = if n < 2 { 0..points.count() - 1 } else { points.reach[n][0]..points.reach[n][1] };
        for at in reach {
            let [a, b] = [at, at + 1].map(|at| drawing.heights[points.sorted[at]] as f32);
            drawing.errors[at] = segments[at].error(a, b);
        }
    }

    /// What is sent for a point after its neighbours have moved.
    #[inline(always)]
    fn settle(&self, drawing: &mut Drawing, n: usize) {
        let expected = self.points.expected(&drawing.heights, n);
        let height = if drawing.own[n] { drawing.heights[n].clamp(expected - FURTHEST, expected + FURTHEST) } else { expected };
        drawing.heights[n] = height;
        let value = value(height, expected);
        drawing.values[n] = value as u8;
        let size = size(value);
        let (part, place) = self.points.part_of[n];
        let word = &mut drawing.words[part];
        *word = *word & !(3 << place) | (size as u16) << place;
        drawing.bits[n] = if size == 0 {
            0.0
        } else {
            match self.classes[self.points.parts[part].0].values[size - 1].lengths[value] {
                0 => FAR,
                length => f32::from(length),
            }
        };
    }

    #[inline(always)]
    fn cost(&self, drawing: &Drawing) -> f32 {
        let sizes = self.points.parts.iter().zip(&drawing.words);
        let sizes: f32 = sizes.map(|(&(class, _), &word)| f32::from(self.classes[class].sizes.lengths[usize::from(word)])).sum();
        sizes + sum(&drawing.bits) + sum(&drawing.errors)
    }

    /// The floor that costs least, its own bits and what the residue costs more
    /// because it isn't exactly what is wanted.
    pub(super) fn draw(&self, wanted: &Wanted) -> Floor {
        avx2::run(Draw { drawer: self, wanted })
    }

    #[inline(always)]
    fn find(&self, wanted: &Wanted) -> Floor {
        let points = self.points;
        let count = points.count();
        let mut segments = [Segment::default(); MOST_POINTS];
        let mut at = 0;
        for ((edge, &step), &active) in wanted.starts.windows(2).zip(wanted.steps).zip(wanted.active) {
            let middle = 0.5 * (edge[0] + edge[1] - 1) as f32;
            let height = ((TOP + PER_OCTAVE * log2(step)) / STEP as f32).clamp(0.0, (RANGE - 1) as f32);
            let lines = (edge[1] - edge[0]) as f32;
            let weight = (active + SILENT_LINES * lines) * OFF_BY_ONE * (STEP * STEP) as f32;
            while points.positions[points.sorted[at + 1]] as f32 <= middle {
                at += 1;
            }
            let [from, to] = [at, at + 1].map(|n| points.positions[points.sorted[n]] as f32);
            segments[at].add((middle - from) / (to - from), height, weight);
        }
        let segments = &segments[..count - 1];
        let best = smooth(segments, count);
        let mut drawing = Drawing {
            own: [true; MOST_POINTS],
            heights: [0; MOST_POINTS],
            values: [0; MOST_POINTS],
            bits: [0.0; MOST_POINTS],
            words: [0; MOST_PARTS],
            errors: [0.0; MOST_POINTS],
        };
        for (n, &point) in points.sorted.iter().enumerate() {
            drawing.heights[point] = ((best[n] + 0.5) as i32).clamp(0, RANGE - 1);
        }
        for n in 0..2 {
            let height = drawing.heights[n];
            self.set(&mut drawing, segments, n, Some(height));
        }
        let mut least = self.cost(&drawing);
        // First leave out what isn't worth its bits, the finest points first,
        // then see whether any point should move or come back.
        for moving in [false, true] {
            for n in (0..count).rev() {
                let height = drawing.heights[n];
                let tries = [None, Some(height - 1), Some(height + 1), Some(height)];
                for tried in tries {
                    let useless = match tried {
                        None => n < 2 || !drawing.own[n],
                        Some(tried) => !moving && n >= 2 || tried == drawing.heights[n] && drawing.own[n] || !(0..RANGE).contains(&tried),
                    };
                    if useless {
                        continue;
                    }
                    let mut other = drawing;
                    self.set(&mut other, segments, n, tried);
                    let cost = self.cost(&other);
                    if cost < least {
                        (least, drawing) = (cost, other);
                    }
                }
            }
        }
        Floor { values: drawing.values }
    }

    pub(super) fn write(&self, floor: &Floor, out: &mut BitWriter) {
        let bits = bit_length(RANGE as u32 - 1);
        out.put(floor.values[0].into(), bits);
        out.put(floor.values[1].into(), bits);
        for &(class, first) in &self.points.parts {
            let class = &self.classes[class];
            let values = floor.values[first..first + class.points].iter().map(|&value| usize::from(value));
            class.sizes.put(values.clone().rev().fold(0, |word, value| word * SIZES + size(value)), out);
            for value in values.filter(|&value| value > 0) {
                class.values[size(value) - 1].put(value, out);
            }
        }
    }

    /// The step for every line, as the decoder works it out.
    pub(super) fn render(&self, floor: &Floor, steps: &mut [f32]) {
        let points = self.points;
        let mut heights = [0; MOST_POINTS];
        let mut is_end = [false; MOST_POINTS];
        for n in 0..points.count() {
            let sent = i32::from(floor.values[n]);
            if n < 2 {
                (heights[n], is_end[n]) = (sent, true);
                continue;
            }
            let expected = points.expected(&heights, n);
            heights[n] = expected;
            if sent > 0 {
                is_end[n] = true;
                for end in points.neighbours[n] {
                    is_end[end] = true;
                }
                let room = (RANGE - expected).min(expected);
                heights[n] = if sent < 2 * room {
                    if sent % 2 == 1 { expected - (sent + 1) / 2 } else { expected + sent / 2 }
                } else if RANGE - expected > expected {
                    sent
                } else {
                    RANGE - 1 - sent
                };
            }
        }
        let mut ends = points.sorted.iter().filter(|&&n| is_end[n]).map(|&n| (points.positions[n], heights[n] * STEP as i32));
        let Some(mut from) = ends.next() else { return };
        for to in ends {
            line(from, to, &mut steps[from.0..to.0]);
            from = to;
        }
    }
}

/// The specification's `render_line`.
fn line((x0, y0): (usize, i32), (x1, y1): (usize, i32), steps: &mut [f32]) {
    let width = (x1 - x0) as i32;
    let rise = y1 - y0;
    let base = rise / width;
    let extra = rise.abs() - base.abs() * width;
    let mut y = y0;
    let mut error = 0;
    for step in steps {
        *step = INVERSE_DB[y as usize & 255];
        error += extra;
        let is_over = error >= width;
        error -= if is_over { width } else { 0 };
        y += base + if is_over { rise.signum() } else { 0 };
    }
}

/// The heights, from the lowest to the highest point, with the least error if
/// they needn't be whole numbers and cost nothing.
#[inline(always)]
fn smooth(segments: &[Segment], count: usize) -> [f32; MOST_POINTS] {
    // A system with three diagonals. A little is added so that points nobody
    // cares about stay close to their neighbours.
    const HOLD: f32 = 1e-4;
    let mut diagonal = [0.0f32; MOST_POINTS];
    let mut beside = [0.0f32; MOST_POINTS];
    let mut right = [0.0f32; MOST_POINTS];
    for (n, segment) in segments.iter().enumerate() {
        diagonal[n] += segment.square[0] + HOLD;
        diagonal[n + 1] += segment.square[2] + HOLD;
        beside[n] = segment.square[1] - HOLD;
        right[n] += segment.linear[0];
        right[n + 1] += segment.linear[1];
    }
    for n in 1..count {
        let share = beside[n - 1] / diagonal[n - 1];
        diagonal[n] -= share * beside[n - 1];
        right[n] -= share * right[n - 1];
    }
    let mut out = [0.0; MOST_POINTS];
    out[count - 1] = right[count - 1] / diagonal[count - 1];
    for n in (0..count - 1).rev() {
        out[n] = (right[n] - beside[n] * out[n + 1]) / diagonal[n];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::set::Set;
    use super::*;

    /// Partitions of 8 lines, and a floor for some steps in them.
    fn drawn(sample_rate: u32, long: bool, lines: usize, step: impl Fn(usize) -> f32) -> (Vec<f32>, Vec<f32>, usize) {
        let set = Set::new(true, true);
        let points = Points::new(sample_rate, long, lines, &set.floor);
        let drawer = Drawer { points: &points, classes: &set.floor };
        let starts: Vec<usize> = (0..=lines / 8).map(|n| 8 * n).collect();
        let steps: Vec<f32> = (0..lines / 8).map(|n| step(8 * n + 4)).collect();
        let active = vec![8.0; lines / 8];
        let floor = drawer.draw(&Wanted { starts: &starts, steps: &steps, active: &active });
        let mut out = BitWriter::default();
        drawer.write(&floor, &mut out);
        let mut got = vec![0.0; lines];
        drawer.render(&floor, &mut got);
        (steps, got, out.bit_length())
    }

    #[test]
    fn the_points_are_in_order_at_every_rate() {
        let set = Set::new(true, true);
        for sample_rate in [8_000, 11_025, 22_050, 44_100, 96_000, 192_000] {
            for (long, lines) in [(false, 64), (true, 512), (false, 128), (true, 1024)] {
                let points = Points::new(sample_rate, long, lines, &set.floor);
                let mut positions = points.positions.clone();
                positions.sort_unstable();
                positions.dedup();
                assert_eq!(positions.len(), points.count(), "{sample_rate} {lines}");
                assert_eq!((positions[0], positions[points.count() - 1]), (0, lines));
                let in_parts: usize = points.parts.iter().map(|&(class, _)| set.floor[class].points).sum();
                assert_eq!(in_parts + 2, points.count());
                // Twice the children's number, as the list is a tree.
                for n in 3..points.count() {
                    assert!(points.neighbours[n].contains(&n.div_ceil(2)), "{n}");
                }
            }
        }
    }

    /// Every height within reach has a value of its own, from which the
    /// specification's steps (section 7.2.4) find it again.
    #[test]
    fn every_height_can_be_told_from_its_value() {
        for expected in 0..RANGE {
            for height in (expected - FURTHEST).max(0)..=(expected + FURTHEST).min(RANGE - 1) {
                let sent = value(height, expected) as i32;
                let (above, below) = (RANGE - expected, expected);
                let found = if sent >= 2 * above.min(below) {
                    if above > below { sent - below + expected } else { expected - sent + above - 1 }
                } else if sent % 2 == 1 {
                    expected - (sent + 1) / 2
                } else {
                    expected + sent / 2
                };
                assert_eq!(found, height, "{sent} where {expected} is expected");
                assert!((sent as usize) < FIRST[SIZES]);
            }
        }
    }

    /// The step a line has is close to the one that is wanted.
    #[test]
    fn the_floor_follows_what_is_wanted() {
        for (long, lines) in [(false, 128), (true, 1024)] {
            let slope = |line: usize| 0.02 * (-4.0 * line as f32 / lines as f32).exp2();
            let (steps, got, _) = drawn(48_000, long, lines, slope);
            for (n, step) in steps.iter().enumerate() {
                let off = (got[8 * n + 4] / step).log2().abs();
                assert!(off < 0.6, "line {}: {} for {step}", 8 * n + 4, got[8 * n + 4]);
            }
            let (_, flat, _) = drawn(48_000, long, lines, |_| 0.001);
            assert!(flat.iter().all(|step| (step / 0.001).log2().abs() < 0.4));
        }
    }

    /// Steps far apart from one partition to the next are still sent somehow.
    #[test]
    fn a_wild_floor_can_be_sent() {
        let mut state = 5u32;
        for _ in 0..200 {
            let steps: Vec<f32> = (0..128)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (-((state >> 8) as f32 / (1 << 24) as f32) * 30.0).exp2()
                })
                .collect();
            let (_, got, bits) = drawn(44_100, true, 1024, |line| steps[line / 8]);
            assert!(bits < 300 && got.iter().all(|step| (1e-7..=1.0).contains(step)));
        }
    }
}
