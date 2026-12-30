//! A few rows of macroblocks: how each of them is predicted, and what remains.

use std::ops::Range;

use super::blocks::{multiply, transform, Chooser, Parts, Samples, Ways, BLOCKS};
use super::codes::{Event, INTRA_LENGTHS, OTHER_LENGTHS};
use super::search::{difference, predict_luma, Bounds, Costs, Difference, Found, Search};
use super::shot::{Anchor, Shot};
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::cost::{sad, sad_quarters, ssd, Block};
use crate::codec::encode_common::plane::Picture;
use crate::codec::mpeg2::dct::{put_blocks, put_flat, Coefficients, Place};
use crate::codec::mpeg4::macroblock::{split, Around};
use crate::codec::mpeg4::motion::{put_halves, Target, Vector, Way};
use crate::codec::mpeg4::picture::{Mode, Motion};
use crate::codec::mpeg4::tables::{dc_scale, SCANS};

/// How a macroblock is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kind {
    /// As it is at the same place in the picture before.
    #[default]
    Skipped,
    /// With one vector, or in a B picture with one from the picture before.
    Forward,
    Four,
    Intra,
    /// Only in B pictures: from the one after, from both, or from both with the
    /// vectors that the macroblock at its place in the next picture has.
    Backward,
    Both,
    Direct,
}

/// What the second pass has to know about a macroblock.
#[derive(Debug, Clone, Copy, Default)]
pub struct Coded {
    pub kind: Kind,
    /// Which blocks have levels, the first one highest.
    pub pattern: u8,
    /// Where they begin in [`Band::events`], or for an intra macroblock its place
    /// in [`Band::levels`].
    pub at: u32,
    /// Those of a B picture.
    pub vectors: [Vector; 2],
}

/// What the first pass makes of a few rows.
#[derive(Debug, Default)]
pub struct Band {
    pub coded: Vec<Coded>,
    pub events: Vec<Event>,
    /// All levels of the intra macroblocks, before anything is predicted.
    pub levels: Vec<[Coefficients; 6]>,
    /// The vectors of a picture that is not a B picture, behind what is guessed
    /// for the row above the band.
    motion: Vec<Motion>,
    /// The three planes as a decoder will have them, if anyone wants to know.
    pub planes: [Vec<u8>; 3],
}

impl Band {
    /// The vectors of the band.
    pub fn motion(&self) -> &[Motion] {
        &self.motion[self.motion.len() - self.coded.len()..]
    }
}

/// What does not change within a picture.
pub struct Rules {
    /// What the bits of vectors cost, forward and backward.
    costs: [Costs; 2],
    /// What one bit costs in a sum of differences, and in a sum of squares.
    price: f32,
    square_price: f32,
    inter: Chooser,
    intra: Chooser,
    /// A block that differs by less has no level but 0.
    least_error: u32,
}

const FOUR: bool = false;

/// What a bit costs in squared levels, which are twice the scale. Larger numbers
/// make smaller files of less quality.
const PRICE: f32 = 0.2;

impl Rules {
    pub fn new(scale: i32, f_code: [u32; 2]) -> Self {
        let price = 0.9 * scale as f32;
        Self {
            costs: f_code.map(|f_code| Costs::new(f_code, price)),
            price,
            square_price: PRICE * (4 * scale * scale) as f32,
            inter: Chooser::new(&OTHER_LENGTHS, 0, scale, PRICE),
            intra: Chooser::new(&INTRA_LENGTHS, 1, scale, PRICE),
            // The largest factor of a sample in a coefficient is a little less
            // than a quarter, and a level needs twice the scale.
            least_error: (8 * scale) as u32,
        }
    }
}

/// Goes through the macroblocks of a band.
pub struct Coder<'a> {
    shot: &'a Shot,
    rules: &'a Rules,
    /// How a prediction is made.
    way: Way,
    across: usize,
    /// The first row of the band.
    first_row: usize,
    band: Band,
    /// How well the last macroblocks were found in the pictures before and after,
    /// one in each column: the error of the best place in whole samples.
    errors: Vec<[u32; 2]>,
    /// The last vectors in each direction, in a B picture.
    near: [Vector; 2],
    desk: Box<Desk>,
}

/// What a macroblock needs while it is coded.
struct Desk {
    source: Samples,
    /// First the prediction, then what a decoder makes of it.
    samples: Samples,
    /// Another way to code the same.
    other: Samples,
    parts: [Parts; 6],
    coefficients: [Coefficients; 6],
    ways: Ways,
}

/// Which macroblock it is.
#[derive(Clone, Copy)]
struct Spot {
    x: usize,
    row: usize,
    /// Its place in [`Band::motion`], and the first one there that counts.
    number: usize,
    first: usize,
}

impl Spot {
    fn place(&self) -> (usize, usize) {
        (self.x, self.row)
    }
}

/// What a macroblock costs that is coded at all: a flag, its type, and the
/// pattern of luma.
const HEAD: f32 = 4.0;

impl<'a> Coder<'a> {
    /// `rows` are those of the band. `band` is one that is not needed any more.
    pub fn code(shot: &'a Shot, rows: Range<usize>, mut band: Band) -> Band {
        let across = shot.size.0;
        let count = rows.len() * across;
        band.coded.clear();
        band.events.clear();
        band.levels.clear();
        band.motion.clear();
        // The vectors of the row above are not known yet, because the band above
        // is coded at the same time. Those it had in the picture before are
        // likely to be close.
        if let (Some(above), Some(before)) = (rows.start.checked_sub(1), &shot.before) {
            band.motion.extend_from_slice(&before.motion[above * across..][..across]);
        }
        band.motion.resize(across + count, Motion::one([0; 2]));
        if shot.keeps_samples {
            for (plane, samples) in band.planes.iter_mut().zip([256, 64, 64]) {
                plane.resize(samples * count, 0);
            }
        }
        let mut coder = Self {
            shot,
            rules: &shot.rules,
            way: Way {
                is_quarter: shot.shift == 2,
                rounds_down: shot.opening.rounds_down,
                ..Way::default()
            },
            across,
            first_row: rows.start,
            band,
            errors: vec![[0; 2]; across],
            near: Default::default(),
            desk: Box::new(Desk {
                source: [0; 384],
                samples: [0; 384],
                other: [0; 384],
                parts: [[[0.0; 8]; 8]; 6],
                coefficients: [[0; 64]; 6],
                ways: Ways::default(),
            }),
        };
        let first = if rows.start == 0 { across } else { 0 };
        for (i, row) in rows.enumerate() {
            for x in 0..across {
                let spot = Spot { x, row, number: (i + 1) * across + x, first };
                load(&shot.source, (x, row), &mut coder.desk.source);
                let coded = match (&shot.before, &shot.after) {
                    (Some(before), Some(after)) => coder.bidirectional([before, after], spot),
                    (Some(before), None) => coder.predicted(before, spot),
                    _ => coder.intra(),
                };
                coder.band.coded.push(coded);
                if shot.keeps_samples {
                    coder.store(spot);
                }
            }
        }
        coder.band
    }

    /// Puts the finished macroblock in its place.
    fn store(&mut self, spot: Spot) {
        let row = spot.row - self.first_row;
        let (luma, chroma) = self.desk.samples.split_at(256);
        let [y, cb, cr] = &mut self.band.planes;
        store::<16>(y, 16 * self.across, (spot.x, row), luma);
        store::<8>(cb, 8 * self.across, (spot.x, row), &chroma[..64]);
        store::<8>(cr, 8 * self.across, (spot.x, row), &chroma[64..]);
    }

    /// Whether the macroblock is so much like the one at the same place in the
    /// picture before that there would be nothing to send for it. `error` is that
    /// of its luma.
    fn is_still(&self, before: &Picture, (x, row): (usize, usize), error: u32) -> bool {
        let least = self.rules.least_error;
        if error >= 4 * least {
            return false;
        }
        let (luma, chroma) = self.desk.source.split_at(256);
        let from = before.luma.block(16 * x as i32, 16 * row as i32);
        sad_quarters(Block::new(luma, 16), from).iter().all(|&error| error < least)
            && before.chroma.iter().zip(chroma.as_chunks::<64>().0).all(|(plane, source)| {
                let from = plane.block(8 * x as i32, 8 * row as i32);
                sad::<8>(Block::new(source, 8), from, 8) < least
            })
    }

    /// Codes a macroblock of a P picture.
    fn predicted(&mut self, before: &Anchor, spot: Spot) -> Coded {
        let across = self.across;
        let Spot { x, row, number, first } = spot;
        let near = Around { motion: &self.band.motion, number, x, across, first }.predicted(0, &[[0; 2]; 4]);
        let search = Search {
            source: &self.desk.source,
            plane: &before.picture.luma,
            at: (16 * x as i32, 16 * row as i32),
            bounds: self.shot.bounds(spot.place(), 0),
            costs: &self.rules.costs[0],
            near,
            good: self.good(x, 0),
        };
        // Where the ones around it came from, and the one here the last time.
        let at = row * across + x;
        let old = &before.motion;
        let beside = if x > 0 { self.band.motion[number - 1].vectors[1] } else { near };
        let (still_error, best) = search.first(&[near, beside, old[at].vectors[0]]);
        if self.is_still(&before.picture, spot.place(), still_error) {
            load(&before.picture, spot.place(), &mut self.desk.samples);
            return self.skipped(number);
        }
        let mut starts = [near; 4];
        starts[0] = self.band.motion[number - across].vectors[2];
        if x + 1 < across {
            starts[1] = self.band.motion[number + 1 - across].vectors[2];
            starts[2] = old[at + 1].vectors[0];
        }
        if let Some(below) = old.get(at + across) {
            starts[3] = below.vectors[0];
        }
        let found = search.whole(best, &starts);
        self.errors[x][0] = found.whole_error;
        let mut motion = Motion::one(found.vector);
        let mut cost = found.cost;
        if FOUR && found.error > 4 * self.rules.least_error {
            let mut four = Motion { mode: Mode::Four, ..Motion::default() };
            // The type is longer.
            let mut sum = (2.0 * self.rules.price) as u32;
            for block in 0..4 {
                let around = Around { motion: &self.band.motion, number, x, across, first };
                let near = around.predicted(block, &four.vectors);
                let beside = if block > 0 { four.vectors[block - 1] } else { beside };
                let Found { cost, vector, .. } = search.part(block, near, &[found.vector, near, beside]);
                four.vectors[block] = vector;
                sum += cost;
                if sum >= found.cost {
                    break;
                }
            }
            if sum < cost {
                (motion, cost) = (four, sum);
            }
        }

        compensate(&before.picture, &motion, spot.place(), self.way, &mut self.desk.samples);
        let events = self.band.events.len();
        let pattern = self.inter();
        let has_moved = motion.mode == Mode::Four || motion.vectors[0] != [0; 2];
        if !has_moved && pattern == 0 {
            return self.skipped(number);
        }
        // The same measure for everything that can be done instead.
        let square_price = self.rules.square_price;
        let bits = self.event_bits(events) as f32 + HEAD + self.vector_bits(&motion, spot);
        let price = ssd(&self.desk.source, &self.desk.samples) as f32 + square_price * bits;
        // Skipping leaves a larger error than the search did. If that is small
        // enough, it can still pay.
        if still_error as f32 <= found.cost as f32 + self.rules.price * bits {
            load(&before.picture, spot.place(), &mut self.desk.other);
            if ssd(&self.desk.source, &self.desk.other) as f32 + square_price <= price {
                self.desk.samples = self.desk.other;
                self.band.events.truncate(events);
                return self.skipped(number);
            }
        }
        // Whether the samples of each block are closer to their mean than to the
        // prediction.
        let head = (24.0 * self.rules.price) as u32;
        if cost > head && cost - head > avx2::run(Flatness(&self.desk.source)) {
            self.desk.other = self.desk.samples;
            let levels = self.band.levels.len();
            let new = self.intra();
            let bits = self.intra_bits(&self.band.levels[levels]);
            if ssd(&self.desk.source, &self.desk.samples) as f32 + square_price * bits < price {
                self.band.events.truncate(events);
                self.band.motion[number] = Motion::one([0; 2]);
                return new;
            }
            self.desk.samples = self.desk.other;
            self.band.levels.truncate(levels);
        }
        self.band.motion[number] = motion;
        let kind = if motion.mode == Mode::Four { Kind::Four } else { Kind::Forward };
        Coded { kind, pattern, at: events as u32, vectors: Default::default() }
    }

    /// The error in a search that is about as good as those of the neighbours.
    fn good(&self, x: usize, direction: usize) -> u32 {
        let [above, beside] = [x, x.saturating_sub(1)].map(|x| self.errors[x][direction]);
        (above.max(beside) * 3 / 2).max(4 * self.rules.least_error)
    }

    /// Codes a macroblock of a B picture.
    fn bidirectional(&mut self, anchors: [&Anchor; 2], spot: Spot) -> Coded {
        let Spot { x, row, .. } = spot;
        let place = spot.place();
        if x == 0 {
            self.near = Default::default();
        }
        let other = &anchors[1].motion[row * self.across + x];
        if other.mode == Mode::Skipped {
            // Then this one is skipped as well, and nothing says so.
            if self.shot.keeps_samples {
                load(&anchors[0].picture, place, &mut self.desk.samples);
            }
            return Coded::default();
        }
        let pictures = anchors.map(|anchor| &anchor.picture);
        let bounds = [0, 1].map(|direction| self.shot.bounds(place, direction));
        let price = self.rules.price;
        let square_price = self.rules.square_price;

        // The vectors that the next picture has here cost nothing.
        let [since, distance] = self.shot.times;
        // Quarter samples are made block by block then.
        let mode = if self.way.is_quarter { Mode::Four } else { other.mode };
        let mut direct = [Motion { mode, ..*other }; 2];
        for (block, &vector) in other.vectors.iter().enumerate() {
            let both = split(vector, [0; 2], since, distance);
            for (direct, vector) in direct.iter_mut().zip(both) {
                direct.vectors[block] = vector;
            }
        }
        // A block may lie further outside than the planes go. And where blocks move
        // one by one, ffmpeg does not let them begin beyond what is shown of a
        // picture, though the rest of the last macroblocks lies there.
        let shown = self.shot.shown;
        let is_near = |direction: usize| {
            direct[direction].vectors.iter().enumerate().all(|(block, &vector)| {
                let (x, y) = (16 * x + 8 * (block % 2), 16 * row + 8 * (block / 2));
                let begins_inside = || {
                    x as i32 + (i32::from(vector[0]) >> 2) < shown.0
                        && y as i32 + (i32::from(vector[1]) >> 2) < shown.1
                };
                bounds[direction].is_near(vector) && (!self.way.is_quarter || begins_inside())
            })
        };
        let has_direct = is_near(0) && is_near(1);
        let mut direct_error = u32::MAX;
        if has_direct {
            compensate_both(pictures, &direct, place, self.way, &mut self.desk.samples);
            direct_error = self.luma_error();
            if self.is_close(direct_error) {
                return Coded { kind: Kind::Direct, ..Coded::default() };
            }
        }
        let mut best = (direct_error.saturating_add((3.0 * price) as u32), Kind::Direct);

        let mut found = [Found::default(); 2];
        for direction in 0..2 {
            let search = Search {
                source: &self.desk.source,
                plane: &pictures[direction].luma,
                at: (16 * x as i32, 16 * row as i32),
                bounds: bounds[direction],
                costs: &self.rules.costs[direction],
                near: self.near[direction],
                good: self.good(x, direction),
            };
            let near = self.near[direction];
            let (_, first) = search.first(&[near, direct[direction].vectors[0], direct[direction].vectors[3]]);
            found[direction] = search.whole(first, &[near; 4]);
            self.errors[x][direction] = found[direction].whole_error;
        }
        let motions = found.map(|found| Motion::one(found.vector));
        let vectors = found.map(|found| found.vector);
        for (found, kind, bits) in [(&found[0], Kind::Forward, 6.0), (&found[1], Kind::Backward, 5.0)] {
            best = cheaper(best, (found.cost + (bits * price) as u32, kind));
        }
        self.desk.other = self.desk.samples;
        compensate_both(pictures, &motions, place, self.way, &mut self.desk.samples);
        let vector_costs: u32 = found.iter().map(|found| found.cost - found.error).sum();
        best = cheaper(best, (self.luma_error() + vector_costs + (4.0 * price) as u32, Kind::Both));
        let (_, kind) = best;
        match kind {
            Kind::Direct => self.desk.samples = self.desk.other,
            Kind::Forward => compensate(pictures[0], &motions[0], place, self.way, &mut self.desk.samples),
            Kind::Backward => compensate(pictures[1], &motions[1], place, self.way, &mut self.desk.samples),
            _ => {}
        }

        let events = self.band.events.len();
        let pattern = self.inter();
        if has_direct && (pattern != 0 || kind != Kind::Direct) {
            // Leaving out what remains may pay.
            let bits = self.event_bits(events) as f32 + 8.0 + vector_costs as f32 / price;
            let error = ssd(&self.desk.source, &self.desk.samples) as f32;
            if ssd(&self.desk.source, &self.desk.other) as f32 <= error + square_price * bits {
                self.desk.samples = self.desk.other;
                self.band.events.truncate(events);
                return Coded { kind: Kind::Direct, ..Coded::default() };
            }
        }
        for direction in 0..2 {
            let uses = [Kind::Forward, Kind::Backward][direction] == kind || kind == Kind::Both;
            if uses {
                self.near[direction] = vectors[direction];
            }
        }
        Coded { kind, pattern, at: events as u32, vectors }
    }

    /// The error of the luma of the prediction.
    fn luma_error(&self) -> u32 {
        avx2::run(Difference(luma(&self.desk.source), luma(&self.desk.samples)))
    }

    /// Whether the prediction is so good that nothing would remain. `error` is that
    /// of its luma.
    fn is_close(&self, error: u32) -> bool {
        let least = self.rules.least_error;
        let Desk { source, samples, .. } = &*self.desk;
        error < 4 * least
            && sad_quarters(block(source, 0), block(samples, 0)).iter().all(|&error| error < least)
            && (4..6).all(|i| sad::<8>(block(source, i), block(samples, i), 8) < least)
    }

    fn skipped(&mut self, number: usize) -> Coded {
        self.band.motion[number] = Motion { mode: Mode::Skipped, ..Motion::default() };
        Coded::default()
    }

    fn vector_bits(&self, motion: &Motion, Spot { x, number, first, .. }: Spot) -> f32 {
        let around = Around { motion: &self.band.motion, number, x, across: self.across, first };
        let count = if motion.mode == Mode::Four { 4 } else { 1 };
        let cost: u32 = (0..count)
            .map(|block| {
                let near = around.predicted(block, &motion.vectors);
                self.rules.costs[0].of(motion.vectors[block], near)
            })
            .sum();
        cost as f32 / self.rules.price
    }

    /// Codes what the prediction is off from the source, and adds it. Returns
    /// which blocks have levels.
    fn inter(&mut self) -> u8 {
        let Desk { source, samples, parts, coefficients, ways, .. } = &mut *self.desk;
        let scale = self.shot.opening.scale;
        // Even with twice the least error there is hardly ever a level that pays.
        let large = transform(source, samples, 2 * self.rules.least_error, scale, parts);
        if large == [0; 6] {
            return 0;
        }
        let mut pattern = 0;
        let mut places = [Place::default(); 6];
        let mut count = 0;
        for (i, &large) in large.iter().enumerate() {
            let from = self.band.events.len();
            if large == 0 || !self.rules.inter.choose(&parts[i], large, ways, &mut self.band.events) {
                continue;
            }
            pattern |= 32 >> i;
            let (at, step) = BLOCKS[i];
            let block = &mut coefficients[i];
            if multiply(&self.band.events[from..], 0, scale, block) {
                let dc = i32::from(std::mem::take(&mut block[0]));
                put_flat(&mut samples[at..], step, (dc + 4) >> 3, false);
            } else {
                places[count] = Place { block: i, plane: 0, at, step };
                count += 1;
            }
        }
        if count > 0 {
            let planes = &mut [&mut samples[..], &mut [], &mut []];
            put_blocks::<false>(coefficients, &places[..count], planes);
        }
        pattern
    }

    /// Codes a macroblock by itself.
    fn intra(&mut self) -> Coded {
        let Desk { source, samples, parts, coefficients, ways, .. } = &mut *self.desk;
        let scale = self.shot.opening.scale;
        let large = transform(source, &[0; 384], 0, scale, parts);
        let mut places = [Place::default(); 6];
        let mut count = 0;
        let at_levels = self.band.levels.len();
        self.band.levels.push([[0; 64]; 6]);
        let levels = &mut self.band.levels[at_levels];
        let from = self.band.events.len();
        for (i, large) in large.into_iter().enumerate() {
            let dc_scale = dc_scale(scale)[usize::from(i > 3)];
            let dc = (parts[i][0][0] / (8 * dc_scale) as f32).round() as i32;
            let dc = dc.clamp(1, 2047 / dc_scale);
            self.rules.intra.choose(&parts[i], large, ways, &mut self.band.events);
            let block = &mut coefficients[i];
            let (at, step) = BLOCKS[i];
            if multiply(&self.band.events[from..], 1, scale, block) {
                put_flat(&mut samples[at..], step, (dc * dc_scale + 4) >> 3, true);
            } else {
                block[0] = (dc * dc_scale) as i16;
                places[count] = Place { block: i, plane: 0, at, step };
                count += 1;
            }
            let mut number = 1;
            for event in self.band.events.drain(from..) {
                number += event.run();
                levels[i][usize::from(SCANS.zigzag[number & 63])] = event.level() as i16;
                number += 1;
            }
            levels[i][0] = dc as i16;
        }
        let planes = &mut [&mut samples[..], &mut [], &mut []];
        put_blocks::<true>(coefficients, &places[..count], planes);
        Coded { kind: Kind::Intra, at: at_levels as u32, ..Coded::default() }
    }

    /// How many bits the levels from `from` on take.
    fn event_bits(&self, from: usize) -> u32 {
        let one = |event: &Event| {
            let size = event.level().unsigned_abs().min(63) as usize;
            u32::from(OTHER_LENGTHS[event.run()][size][usize::from(event.is_last())])
        };
        self.band.events[from..].iter().map(one).sum()
    }

    /// About how many bits an intra macroblock takes, not knowing what its
    /// neighbours predict.
    fn intra_bits(&self, levels: &[Coefficients; 6]) -> f32 {
        let mut bits = 10;
        let mut near = 1024 / dc_scale(self.shot.opening.scale)[0];
        for (i, block) in levels.iter().enumerate() {
            if i >= 4 {
                near = 1024 / dc_scale(self.shot.opening.scale)[1];
            }
            let dc = i32::from(block[0]);
            bits += 2 + 2 * (32 - (dc - near).unsigned_abs().leading_zeros());
            near = dc;
            let count = block[1..].iter().filter(|&&level| level != 0).count() as u32;
            let sum: u32 = block[1..].iter().map(|level| u32::from(level.unsigned_abs())).sum();
            bits += 4 * count + sum;
        }
        bits as f32
    }
}

/// The one of two ways that costs less, or the first one.
fn cheaper(a: (u32, Kind), b: (u32, Kind)) -> (u32, Kind) {
    if b.0 < a.0 { b } else { a }
}

fn luma(samples: &Samples) -> &[u8; 256] {
    samples.first_chunk().expect("it begins with the luma")
}

fn block(samples: &Samples, block: usize) -> Block<'_> {
    let (at, step) = BLOCKS[block];
    Block::new(&samples[at..], step)
}

/// How far the samples of the blocks of luma are from their means.
struct Flatness<'a>(&'a Samples);

impl Kernel for Flatness<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let luma = luma(self.0);
        let mut sum = 0;
        for lines in luma.as_chunks::<128>().0 {
            let mut sums = [0; 16];
            for line in lines.as_chunks::<16>().0 {
                add(line, &mut sums);
                // Otherwise the compiler adds up column by column.
                std::hint::black_box(&mut sums);
            }
            let mut means = [0; 32];
            for i in 0..4 {
                let sum: u32 = sums.as_chunks::<8>().0[i % 2].iter().map(|&sum| u32::from(sum)).sum();
                means[8 * i..][..8].fill((sum / 64) as u8);
            }
            std::hint::black_box(&mut means);
            for lines in lines.as_chunks::<32>().0 {
                sum += difference(lines, &means);
                std::hint::black_box(());
            }
        }
        sum
    }
}

#[inline(always)]
fn add(line: &[u8; 16], sums: &mut [u16; 16]) {
    for x in 0..16 {
        sums[x] += u16::from(line[x]);
    }
}

/// Copies the samples of a macroblock of a picture.
fn load(picture: &Picture, (x, row): (usize, usize), out: &mut Samples) {
    let (luma, chroma) = out.split_at_mut(256);
    let from = picture.luma.block(16 * x as i32, 16 * row as i32);
    for (y, line) in luma.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        *line = *from.row::<16>(y);
    }
    for (plane, out) in picture.chroma.iter().zip(chroma.as_chunks_mut::<64>().0) {
        let from = plane.block(8 * x as i32, 8 * row as i32);
        for (y, line) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            *line = *from.row::<8>(y);
        }
    }
}

/// Puts a square block of `SIZE` lines in its place.
fn store<const SIZE: usize>(plane: &mut [u8], stride: usize, (x, row): (usize, usize), block: &[u8]) {
    let to = &mut plane[row * SIZE * stride..][..SIZE * stride];
    for (line, block) in to.chunks_exact_mut(stride).zip(block.as_chunks::<SIZE>().0) {
        line[x * SIZE..][..SIZE].copy_from_slice(block);
    }
}

/// Predicts a macroblock with the mean of two others.
fn compensate_both(
    from: [&Picture; 2],
    motions: &[Motion; 2],
    place: (usize, usize),
    way: Way,
    out: &mut Samples,
) {
    compensate(from[0], &motions[0], place, way, out);
    compensate(from[1], &motions[1], place, Way { is_second: true, ..way }, out);
}

/// Predicts a macroblock.
pub fn compensate(
    from: &Picture,
    motion: &Motion,
    (x, row): (usize, usize),
    way: Way,
    out: &mut Samples,
) {
    let place = (16 * x as i32, 16 * row as i32);
    let vector = if motion.mode == Mode::Four {
        for (&vector, (to, step)) in motion.vectors.iter().zip(BLOCKS) {
            let place = (place.0 + to as i32 % 16, place.1 + to as i32 / 16);
            let target = Target { samples: &mut out[to..256], stride: step, size: (8, 8) };
            predict_luma(target, &from.luma, place, vector, way);
        }
        way.chroma_of_four(&motion.vectors)
    } else {
        let target = Target { samples: &mut out[..256], stride: 16, size: (16, 16) };
        predict_luma(target, &from.luma, place, motion.vectors[0], way);
        way.chroma(motion.vectors[0].map(i32::from))
    };
    for (plane, (to, step)) in from.chroma.iter().zip([BLOCKS[4], BLOCKS[5]]) {
        let at = plane.offset(place.0 / 2 + (vector[0] >> 1), place.1 / 2 + (vector[1] >> 1));
        let from = &plane.samples[at..];
        let target = Target { samples: &mut out[to..], stride: step, size: (8, 8) };
        put_halves(target, from, plane.stride, vector.map(|part| part & 1 != 0), way);
    }
}

impl Shot {
    /// The vectors a macroblock may have, forward or backward.
    pub fn bounds(&self, (x, row): (usize, usize), direction: usize) -> Bounds {
        let size = (16 * self.size.0, 16 * self.size.1);
        let reach = (16 << self.opening.f_code[direction]) >> self.shift;
        let bounds = Bounds::new((16 * x as i32, 16 * row as i32), size, reach, self.shift);
        // In a picture one macroblock wide there is only the vector above to go
        // by. The standard and XviD take that one, ffmpeg takes 0. If all of them
        // are 0 it is the same.
        let is_narrow = self.size.0 == 1 && self.after.is_none();
        if is_narrow { bounds.without_vectors() } else { bounds }
    }
}
