//! Rows of macroblocks: how each of them is predicted, what remains, and the
//! bits for all of that.
//!
//! Each row is a slice of its own. Nothing in a slice is coded against another
//! one, so it can be written at once.

use std::ops::{Range, RangeInclusive};

use super::blocks::{
    has_fields_apart, sort_lines, transform, Chooser, Parts, Samples, Way, Ways, ALTERNATE, BLOCKS, ZIGZAG,
};
use super::codes::{dc_length, Event, Writer, ONE, PATTERNS, TYPES, ZERO};
use super::pace::Sends;
use super::predict::{compensate, compensate_all, load, Mean, Motion, BOTH};
use super::search::{luma_error, Bounds, Costs, Found, Search, Vector, View};
use super::shot::{Anchor, Shot};
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::cost::ssd;
use crate::codec::encode_common::plane::Picture;
use crate::codec::mpeg2::dct::{put_blocks, put_flat, Coefficients, Place};
use crate::codec::mpeg2::header::{Matrices, PictureKind};
use crate::codec::mpeg2::tables::kind::{BACKWARD, FORWARD, INTRA, PATTERN, QUANT};

/// What becomes of a few rows.
#[derive(Debug, Default)]
pub struct Band {
    /// The slices.
    pub bytes: Vec<u8>,
    /// Where each macroblock comes from, unless it is one of a B picture, behind
    /// what is guessed for the row above the band.
    motion: Vec<Vector>,
    count: usize,
    /// How many macroblocks are intra.
    pub intra: usize,
    /// The three planes as a decoder will have them, if anyone wants to know.
    pub planes: [Vec<u8>; 3],
}

impl Band {
    /// The vectors of the band.
    pub fn motion(&self) -> &[Vector] {
        &self.motion[self.motion.len() - self.count..]
    }
}

/// How a picture is coded, all that its macroblocks have to know.
#[derive(Debug, Clone, Copy)]
pub struct Tools {
    pub is_mpeg1: bool,
    /// Whether levels of intra blocks have the codes of Table B-15.
    pub has_intra_codes: bool,
    pub has_alternate_scan: bool,
    /// Whether macroblocks can use the fields of a frame apart.
    pub has_fields: bool,
    /// How many bits the DC has more than 8.
    pub dc_precision: u32,
    /// How many blocks a macroblock has: 6, or 8 with 4:2:2.
    pub blocks: usize,
    /// How much is sent.
    pub sends: Sends,
}

/// The rules for each scale that a picture has.
pub struct RuleBook {
    /// The lowest code.
    first: u32,
    rules: Vec<Rules>,
}

impl RuleBook {
    /// For the scales of these codes, which `scale` gives.
    pub fn new(
        codes: RangeInclusive<u32>,
        scale: impl Fn(u32) -> i32,
        f_code: [[u32; 2]; 2],
        tools: Tools,
        matrices: &Matrices,
        kind: PictureKind,
    ) -> Self {
        let first = *codes.start();
        Self { first, rules: codes.map(|code| Rules::new(scale(code), f_code, tools, matrices, kind)).collect() }
    }

    fn of(&self, code: u32) -> &Rules {
        &self.rules[(code - self.first) as usize]
    }
}

/// What does not change as long as the scale is the same.
struct Rules {
    /// What the bits of vectors cost, forward and backward.
    costs: [Costs; 2],
    /// What one bit costs in a sum of differences, and in a sum of squares.
    price: f32,
    square_price: f32,
    other: Chooser,
    intra: Chooser,
    /// A block that differs by less has no level but 0.
    least_error: u32,
}

/// What a bit costs in squares of the scale.
const PRICE: f32 = 0.2;
/// What it costs in a sum of differences, in scales.
const SUM_PRICE: f32 = 0.35;
/// The bits that an intra macroblock takes more than another one with the same
/// levels: six DCs and as many ends.
const HEAD: f32 = 24.0;

impl Rules {
    /// `scale` is twice that of MPEG-1.
    fn new(scale: i32, f_code: [[u32; 2]; 2], tools: Tools, matrices: &Matrices, kind: PictureKind) -> Self {
        let price = SUM_PRICE * scale as f32;
        // Without a vector the type of a macroblock takes one bit more.
        let still = (kind == PictureKind::Predicted).then_some(price as u32);
        let way = Way { is_intra: false, is_mpeg1: tools.is_mpeg1, scale, price: PRICE };
        let scan = if tools.has_alternate_scan { &ALTERNATE } else { &ZIGZAG };
        let codes = if tools.has_intra_codes { &ONE } else { &ZERO };
        Self {
            costs: f_code.map(|f_code| Costs::new(f_code, price, still)),
            price,
            square_price: PRICE * (scale * scale) as f32,
            other: Chooser::new(way, &ZERO, scan, &matrices.other[0]),
            intra: Chooser::new(Way { is_intra: true, ..way }, codes, scan, &matrices.intra[0]),
            // The largest factor of a sample in a coefficient is a little less
            // than a quarter.
            least_error: (4 * scale) as u32,
        }
    }
}

impl Rules {
    /// With an error that is not above this, fields are not worth a look.
    fn least_fields(&self) -> u32 {
        4 * self.least_error
    }
}

/// Whether a picture takes fewer bits if its intra blocks have the codes of Table
/// B-15. Those are shorter for levels but not for the end of a block. A part of
/// the macroblocks shows it.
pub fn intra_codes_pay(source: &Picture, blocks: usize, scale: i32, matrices: &Matrices) -> bool {
    const NOTHING: Samples = [[0; 16]; 32];
    /// One in so many.
    const PART: usize = 7;
    let way = Way { is_intra: true, is_mpeg1: false, scale, price: PRICE };
    let choosers = [&ZERO, &ONE].map(|codes| Chooser::new(way, codes, &ZIGZAG, &matrices.intra[0]));
    let mut bits = [0; 2];
    let (mut macroblock, mut parts) = (NOTHING, [[[0.0; 8]; 8]; 8]);
    let (mut ways, mut events) = (Ways::default(), Vec::with_capacity(64));
    let across = source.luma.width / 16;
    for number in (0..across * (source.luma.height / 16)).step_by(PART) {
        load(source, (number % across, number / across), blocks, &mut macroblock);
        let large = transform(&macroblock, &NOTHING, blocks, 0, &choosers[0].smallest, &mut parts);
        for (parts, large) in parts.iter().zip(large).take(blocks) {
            for (bits, chooser) in bits.iter_mut().zip(&choosers) {
                events.clear();
                let count = chooser.choose(parts, large, &mut ways, &mut events);
                *bits += u64::from(count.max(chooser.codes.end.length()));
            }
        }
    }
    bits[1] < bits[0]
}

/// One way to code a macroblock.
struct Trial {
    /// First the prediction, then what a decoder makes of it.
    samples: Samples,
    events: Vec<Event>,
    /// Where the events of each block end.
    ends: [u16; 8],
    /// Which blocks have any, the first one lowest.
    pattern: u32,
    /// Whether each block has lines of one field.
    has_field_blocks: bool,
    /// How far the DCs of an intra macroblock are from those before them, and
    /// what they are.
    differences: [i32; 8],
    dc: [i32; 3],
    /// How many bits the blocks take.
    bits: u32,
}

impl Trial {
    fn new() -> Box<Self> {
        Box::new(Self {
            samples: [[0; 16]; 32],
            events: Vec::with_capacity(512),
            ends: [0; 8],
            pattern: 0,
            has_field_blocks: false,
            differences: [0; 8],
            dc: [0; 3],
            bits: 0,
        })
    }
}

/// Goes through the macroblocks of a band.
pub struct Coder<'a> {
    shot: &'a Shot,
    /// The rules for the scale of the macroblock at hand, and its code.
    rules: &'a Rules,
    code: u32,
    /// The code that a decoder has.
    sent: u32,
    across: usize,
    /// The first row of the band.
    first_row: usize,
    band: Band,
    out: Writer,
    /// How well the last macroblocks were found in the pictures before and after,
    /// one in each column: the error of the best place in whole samples.
    errors: Vec<[u32; 2]>,
    /// The vectors of the last macroblocks of a B picture, one in each column.
    above: Vec<[Vector; 2]>,
    /// What the next vectors in each direction are coded against, for the upper
    /// field and all lines and for the lower field, and the next DCs.
    near: [[Vector; 2]; 2],
    dc: [i32; 3],
    /// How many macroblocks were skipped since the last one that was not.
    skipped: usize,
    /// What a skipped macroblock of a B picture would do.
    last: Option<Motion>,
    source: Box<Samples>,
    /// The same with the lines sorted by fields, if there are any.
    sorted: Box<Samples>,
    trials: [Box<Trial>; 3],
    desk: Box<Desk>,
}

/// Room for the transform.
struct Desk {
    parts: [Parts; 8],
    coefficients: [Coefficients; 8],
    ways: Ways,
}

/// Which macroblock it is.
#[derive(Clone, Copy)]
struct Spot {
    x: usize,
    row: usize,
    /// Its place in [`Band::motion`].
    number: usize,
    /// Whether it may be skipped. The ends of a slice may not.
    can_skip: bool,
}

impl<'a> Coder<'a> {
    /// `rows` are those of the band. `band` is one that is not needed any more.
    pub fn code(shot: &'a Shot, rows: Range<usize>, mut band: Band) -> Band {
        let across = shot.size.0;
        band.count = rows.len() * across;
        band.intra = 0;
        band.motion.clear();
        // The vectors of the row above are not known yet, because the band above
        // is coded at the same time. Those it had in the picture before are
        // likely to be close.
        if let (Some(above), Some(before)) = (rows.start.checked_sub(1), &shot.before) {
            band.motion.extend_from_slice(&before.motion[above * across..][..across]);
        }
        band.motion.resize(across + band.count, [0; 2]);
        if shot.keeps_samples {
            let chroma = shot.tools.blocks * 32 - 128;
            for (plane, samples) in band.planes.iter_mut().zip([256, chroma, chroma]) {
                plane.resize(samples * band.count, 0);
            }
        }
        let mut bytes = std::mem::take(&mut band.bytes);
        bytes.clear();
        let mut coder = Self {
            shot,
            rules: shot.rules.of(shot.code(rows.start * across)),
            code: 0,
            sent: 0,
            across,
            first_row: rows.start,
            band,
            out: Writer::after(bytes),
            errors: vec![[0; 2]; across],
            above: vec![[[0; 2]; 2]; across],
            near: Default::default(),
            dc: [0; 3],
            skipped: 0,
            last: None,
            source: Box::new([[0; 16]; 32]),
            sorted: Box::new([[0; 16]; 32]),
            trials: [Trial::new(), Trial::new(), Trial::new()],
            desk: Box::new(Desk {
                parts: [[[0.0; 8]; 8]; 8],
                coefficients: [[0; 64]; 8],
                ways: Ways::default(),
            }),
        };
        for (i, row) in rows.enumerate() {
            coder.start_slice(row);
            for x in 0..across {
                let can_skip = x > 0 && x + 1 < across;
                let spot = Spot { x, row, number: (i + 1) * across + x, can_skip };
                load(&shot.source, (x, row), shot.tools.blocks, &mut coder.source);
                if shot.tools.has_fields {
                    sort_lines(&coder.source, shot.tools.blocks, false, &mut coder.sorted);
                }
                coder.code = shot.code(row * across + x);
                coder.rules = shot.rules.of(coder.code);
                match (&shot.before, &shot.after) {
                    (Some(before), after) if shot.tools.sends != Sends::Everything => {
                        coder.repeated(before, after.as_deref(), spot);
                    }
                    (Some(before), Some(after)) => coder.bidirectional([before, after], spot),
                    (Some(before), None) => coder.predicted(before, spot),
                    _ => coder.intra_only(),
                }
                if shot.keeps_samples {
                    coder.store(spot);
                }
            }
        }
        coder.band.bytes = coder.out.finish();
        coder.band
    }

    /// 6.2.4.
    fn start_slice(&mut self, row: usize) {
        let shot = self.shot;
        if 16 * shot.size.1 > 2800 && !shot.tools.is_mpeg1 {
            self.out.start((row % 128 + 1) as u8);
            self.out.put(row as u32 / 128, 3);
        } else {
            self.out.start((row + 1) as u8);
        }
        self.sent = shot.code(row * self.across);
        self.out.put(self.sent, 5);
        self.out.flag(false);
        self.near = Default::default();
        self.start_dc();
        self.last = None;
        debug_assert_eq!(self.skipped, 0);
    }

    fn start_dc(&mut self) {
        self.dc = [128 << self.shot.tools.dc_precision; 3];
    }

    /// Puts the finished macroblock in its place.
    fn store(&mut self, spot: Spot) {
        let (across, row, x) = (self.across, spot.row - self.first_row, spot.x);
        let (luma, chroma) = self.trials[0].samples.split_at(16);
        let [y, cb, cr] = &mut self.band.planes;
        let to = y[row * 256 * across..].chunks_exact_mut(16 * across);
        for (line, samples) in to.zip(luma) {
            line[16 * x..][..16].copy_from_slice(samples);
        }
        let lines = self.shot.tools.blocks * 4 - 16;
        let from = row * 8 * lines * across;
        let planes = cb[from..].chunks_exact_mut(8 * across).zip(cr[from..].chunks_exact_mut(8 * across));
        for ((cb, cr), samples) in planes.zip(&chroma[..lines]) {
            cb[8 * x..][..8].copy_from_slice(&samples[..8]);
            cr[8 * x..][..8].copy_from_slice(&samples[8..]);
        }
    }

    /// What it costs to code the macroblock as a trial has it, with so many bits
    /// besides those of its blocks.
    fn price(&self, trial: usize, bits: u32) -> f32 {
        let trial = &self.trials[trial];
        self.error(trial) as f32 + self.rules.square_price * (trial.bits + bits) as f32
    }

    /// The squares of what a trial is off.
    fn error(&self, trial: &Trial) -> u32 {
        let (source, samples) = (self.source.as_flattened(), trial.samples.as_flattened());
        const FITS: &str = "there are 512";
        if self.shot.tools.blocks == 6 {
            ssd::<384>(source.first_chunk().expect(FITS), samples.first_chunk().expect(FITS))
        } else {
            ssd::<512>(source.first_chunk().expect(FITS), samples.first_chunk().expect(FITS))
        }
    }

    /// Codes a macroblock of a P picture.
    fn predicted(&mut self, before: &Anchor, spot: Spot) {
        let Spot { x, row, number, can_skip } = spot;
        let across = self.across;
        let rules = self.rules;
        let near = self.near[0][0];
        let old = &before.motion;
        let at = row * across + x;
        let bounds = self.shot.bounds((x, row), 0);
        let source: [_; 16] = *self.source.first_chunk().expect("it begins with the luma");
        let search = Search {
            source: &source,
            view: View::new(&before.picture.luma, 16 * x as i32, 16 * row as i32),
            bounds,
            costs: &rules.costs[0],
            near,
            good: self.good(x, 0),
        };
        // Where the ones around it came from, and the one here the last time.
        let above = self.band.motion[number - across];
        let (still_error, best) = search.first(&[near, above, old[at]]);
        if can_skip && self.is_still(before, spot, still_error) {
            return self.skip(spot);
        }
        let mut starts = [near; 4];
        if x + 1 < across {
            starts[0] = self.band.motion[number + 1 - across];
            starts[1] = old[at + 1];
        }
        if let Some(&below) = old.get(at + across) {
            starts[2] = below;
        }
        let found = search.whole(best, &starts);
        self.errors[x][0] = found.whole_error;

        let vector = found.vector;
        let mut motion = Motion::whole(FORWARD, [vector, [0; 2]]);
        let mut cost = found.cost;
        if self.shot.tools.has_fields && found.error > rules.least_fields() {
            let fields = self.search_fields(&before.picture, spot, 0, vector);
            if fields.cost < cost {
                cost = fields.cost;
                (motion.has_fields, motion.vectors[0], motion.is_lower[0]) = (true, fields.vectors, fields.is_lower);
            }
        }
        compensate_all([&before.picture; 2], &motion, (x, row), self.shot.tools.blocks, &mut self.trials[0].samples);
        self.code_other(0);
        let has_levels = self.trials[0].pattern != 0;
        if !motion.has_fields && vector == [0; 2] && !has_levels && can_skip {
            return self.skip(spot);
        }
        // Without a direction it comes from the same place.
        if has_levels && motion == Motion::whole(FORWARD, [[0; 2]; 2]) {
            motion.directions = 0;
        }
        let bits = 1 + self.head_bits(0, &motion);
        let price = self.price(0, bits);
        // Skipping leaves a larger error than the search did. If that is small
        // enough, it can still pay.
        if can_skip && still_error as f32 <= cost as f32 + rules.price * (bits + self.trials[0].bits) as f32 {
            compensate(&before.picture, [0; 2], (x, row), self.shot.tools.blocks, &mut self.trials[1].samples);
            if self.error(&self.trials[1]) as f32 <= price {
                self.trials.swap(0, 1);
                return self.skip(spot);
            }
        }
        // Whether the samples of each block are closer to their mean than to the
        // prediction.
        let head = (HEAD * rules.price) as u32;
        if cost > head && cost - head > avx2::run(Flatness(&self.source)) {
            self.code_intra(1);
            let bits = 1 + self.head_bits(1, &Motion::INTRA);
            if self.price(1, bits) < price {
                self.trials.swap(0, 1);
                return self.write(&Motion::INTRA);
            }
        }
        self.band.motion[number] = vector;
        self.write(&motion);
    }

    /// Codes a macroblock of a B picture.
    fn bidirectional(&mut self, anchors: [&Anchor; 2], spot: Spot) {
        let Spot { x, row, can_skip, .. } = spot;
        let rules = self.rules;
        let blocks = self.shot.tools.blocks;
        let pictures = anchors.map(|anchor| &anchor.picture);
        let bounds = [0, 1].map(|direction| self.shot.bounds((x, row), direction));
        // What the last macroblock did costs nothing here.
        let last = self.last.filter(|last| {
            (0..2).all(|i| !last.has(i) || bounds[i].has_halves(last.vectors[i][0]))
        });
        let mut last_error = u32::MAX;
        if let Some(last) = last {
            compensate_all(pictures, &last, (x, row), blocks, &mut self.trials[2].samples);
            last_error = luma_error(&self.source, &self.trials[2].samples);
            if can_skip && self.is_close(2, last_error) {
                self.trials.swap(0, 2);
                return self.skip(spot);
            }
        }

        // Where the macroblock at this place in the next picture comes from says
        // where this one could.
        let through = anchors[1].motion[row * self.across + x];
        let [since, distance] = self.shot.times;
        let through = [
            through.map(|part| part * since / distance),
            through.map(|part| part * (since - distance) / distance),
        ];
        let source: [_; 16] = *self.source.first_chunk().expect("it begins with the luma");
        let mut found = [Found::default(); 2];
        for direction in 0..2 {
            let near = self.near[direction][0];
            let search = Search {
                source: &source,
                view: View::new(&pictures[direction].luma, 16 * x as i32, 16 * row as i32),
                bounds: bounds[direction],
                costs: &rules.costs[direction],
                near,
                good: self.good(x, direction),
            };
            let above = self.above[x][direction];
            let (_, first) = search.first(&[near, through[direction], above]);
            let further = self.above.get(x + 1).map_or(near, |above| above[direction]);
            found[direction] = search.whole(first, &[further, near, near, near]);
            self.errors[x][direction] = found[direction].whole_error;
        }
        let vectors = found.map(|found| found.vector);
        self.above[x] = vectors;
        let [first, second, _] = &mut self.trials;
        compensate(pictures[0], vectors[0], (x, row), blocks, &mut first.samples);
        compensate(pictures[1], vectors[1], (x, row), blocks, &mut second.samples);
        // The mean of both, in place of the first one if it is better.
        let mut mean = [[0; 16]; 32];
        avx2::run(Mean(&first.samples, &second.samples, &mut mean));
        let vector_costs: u32 = found.iter().map(|found| found.cost - found.error).sum();
        let error = luma_error(&self.source, &mean);
        let bits = |bits: f32| (bits * rules.price) as u32;
        let mut best = (error + vector_costs + bits(2.0), BOTH);
        for (found, directions, count) in [(&found[1], BACKWARD, 3.0), (&found[0], FORWARD, 4.0)] {
            if found.cost + bits(count) < best.0 {
                best = (found.cost + bits(count), directions);
            }
        }
        let mut motion = Motion::whole(best.1, vectors);
        if let Some(last) = last {
            // Vectors that do not change take a bit for each part.
            let count = match last.directions {
                BOTH => 2.0 + 4.0,
                BACKWARD => 3.0 + 2.0,
                _ => 4.0 + 2.0,
            };
            if last_error.saturating_add(bits(count)) < best.0 {
                best = (last_error + bits(count), last.directions);
                motion = last;
            }
        }
        match (Some(motion) == last, motion.directions) {
            (true, _) => self.trials[0].samples = self.trials[2].samples,
            (_, BOTH) => self.trials[0].samples = mean,
            (_, BACKWARD) => self.trials.swap(0, 1),
            _ => {}
        }
        if self.shot.tools.has_fields && best.0 > rules.least_fields() {
            if let Some((cost, fields)) = self.better_fields(pictures, spot, vectors, best.0) {
                (best.0, motion) = (cost, fields);
            }
        }
        self.code_other(0);
        let has_levels = self.trials[0].pattern != 0;
        if can_skip && !has_levels && Some(motion) == last {
            return self.skip(spot);
        }
        let bits = 1 + self.head_bits(0, &motion);
        let price = self.price(0, bits);
        // Doing as the last one did, without anything that remains.
        if can_skip && last.is_some() && self.error(&self.trials[2]) as f32 <= price {
            self.trials.swap(0, 2);
            return self.skip(spot);
        }
        let head = (HEAD * rules.price) as u32;
        if best.0 > head && best.0 - head > avx2::run(Flatness(&self.source)) {
            self.code_intra(1);
            let bits = 1 + self.head_bits(1, &Motion::INTRA);
            if self.price(1, bits) < price {
                self.trials.swap(0, 1);
                return self.write(&Motion::INTRA);
            }
        }
        self.write(&motion);
    }

    /// Shows what one of the pictures next to this one has at the same place.
    fn repeated(&mut self, before: &Anchor, after: Option<&Anchor>, spot: Spot) {
        let [since, distance] = self.shot.times;
        let (anchor, directions) = match after {
            Some(after) if 2 * since > distance => (after, BACKWARD),
            _ => (before, FORWARD),
        };
        load(&anchor.picture, (spot.x, spot.row), self.shot.tools.blocks, &mut self.trials[0].samples);
        if spot.can_skip {
            return self.skip(spot);
        }
        self.trials[0].pattern = 0;
        self.write(&Motion::whole(directions, [[0; 2]; 2]));
    }

    fn intra_only(&mut self) {
        self.code_intra(0);
        self.write(&Motion::INTRA);
    }

    /// The error in a search that is about as good as those of the neighbours.
    fn good(&self, x: usize, direction: usize) -> u32 {
        let [above, beside] = [x, x.saturating_sub(1)].map(|x| self.errors[x][direction]);
        (above.max(beside) * 3 / 2).max(4 * self.rules.least_error)
    }

    /// Whether the macroblock is so much like the one at the same place in the
    /// picture before that there would be nothing to send for it. `error` is that
    /// of its luma. If so, that one is in the first trial.
    fn is_still(&mut self, before: &Anchor, spot: Spot, error: u32) -> bool {
        if error >= 4 * self.rules.least_error {
            return false;
        }
        load(&before.picture, (spot.x, spot.row), self.shot.tools.blocks, &mut self.trials[0].samples);
        self.is_close(0, error)
    }

    /// Whether a prediction is so good that nothing would remain. `error` is that
    /// of its luma.
    fn is_close(&self, trial: usize, error: u32) -> bool {
        let least = self.rules.least_error;
        error < 4 * least && {
            let kernel = BlockErrors(&self.source, &self.trials[trial].samples);
            avx2::run(kernel)[..self.shot.tools.blocks].iter().all(|&error| error < least)
        }
    }

    /// Leaves the macroblock out. The first trial has its samples.
    fn skip(&mut self, spot: Spot) {
        self.skipped += 1;
        self.start_dc();
        if self.shot.after.is_none() {
            self.near = Default::default();
            self.band.motion[spot.number] = [0; 2];
        } else if let Some(last) = self.last {
            self.above[spot.x] = last.vectors.map(|[vector, _]| vector);
        }
    }

    /// The best places for each field of a macroblock in one of the pictures next to
    /// this one. `whole` is the best vector for all lines.
    fn search_fields(&self, picture: &Picture, spot: Spot, direction: usize, whole: Vector) -> FoundFields {
        let Spot { x, row, .. } = spot;
        let bounds = self.shot.field_bounds((x, row), direction);
        let mut all = FoundFields { cost: (4.0 * self.rules.price) as u32, ..FoundFields::default() };
        let whole = [whole[0], whole[1] >> 1];
        for field in 0..2 {
            let source: &[_; 8] = self.sorted[8 * field..].first_chunk().expect("luma has 16 lines");
            let near = self.near[direction][field];
            let near = [near[0], near[1] >> 1];
            let mut best = Found { cost: u32::MAX, ..Found::default() };
            // The same field first, which is as good as the other one where nothing
            // moves.
            for lower in [field, 1 - field] {
                let view = View::new(&picture.luma, 16 * x as i32, (16 * row + lower) as i32);
                let search = Search {
                    source,
                    view: View { stride: 2 * view.stride, ..view },
                    bounds,
                    costs: &self.rules.costs[direction],
                    near,
                    good: self.good(x, direction) / 2,
                };
                let (_, first) = search.first(&[near, whole, [0; 2]]);
                let found = search.whole(first, &[whole; 4]);
                if found.cost < best.cost {
                    best = found;
                    all.is_lower[field] = lower == 1;
                }
            }
            all.vectors[field] = best.vector;
            all.cost += best.cost;
            all.error += best.error;
        }
        all
    }

    /// Predicts the fields of a macroblock of a B picture apart, if that costs less
    /// than `most`. The first trial has the samples then.
    fn better_fields(
        &mut self,
        pictures: [&Picture; 2],
        spot: Spot,
        whole: [Vector; 2],
        most: u32,
    ) -> Option<(u32, Motion)> {
        let found = [0, 1].map(|i| self.search_fields(pictures[i], spot, i, whole[i]));
        let both = Motion {
            directions: BOTH,
            has_fields: true,
            vectors: found.map(|found| found.vectors),
            is_lower: found.map(|found| found.is_lower),
        };
        let bits = |bits: f32| (bits * self.rules.price) as u32;
        let mut samples = [[0; 16]; 32];
        let place = (spot.x, spot.row);
        compensate_all(pictures, &both, place, self.shot.tools.blocks, &mut samples);
        let vector_costs: u32 = found.iter().map(|found| found.vector_cost()).sum();
        let mut best = (luma_error(&self.source, &samples) + vector_costs + bits(2.0), BOTH);
        for (i, directions, count) in [(1, BACKWARD, 3.0), (0, FORWARD, 4.0)] {
            if found[i].cost + bits(count) < best.0 {
                best = (found[i].cost + bits(count), directions);
            }
        }
        if best.0 >= most {
            return None;
        }
        let motion = Motion { directions: best.1, ..both };
        if best.1 == BOTH {
            self.trials[0].samples = samples;
        } else {
            compensate_all(pictures, &motion, place, self.shot.tools.blocks, &mut self.trials[0].samples);
        }
        Some((best.0, motion))
    }

    /// The bits of a macroblock but for its address and its blocks.
    fn head_bits(&self, trial: usize, motion: &Motion) -> u32 {
        let directions = motion.directions;
        let pattern = self.trials[trial].pattern;
        let has_pattern = pattern != 0 && directions != INTRA;
        let has_blocks = has_pattern || directions == INTRA;
        let has_scale = has_blocks && self.code != self.sent;
        let kind = directions | if has_pattern { PATTERN } else { 0 } | if has_scale { QUANT } else { 0 };
        let mut bits = TYPES[self.shot.order()][usize::from(kind)].length() + 5 * u32::from(has_scale);
        if self.shot.tools.has_fields {
            bits += 2 * u32::from(directions & BOTH != 0) + u32::from(has_blocks);
        }
        if has_pattern {
            bits += PATTERNS[luma_first(pattern)].length() + self.shot.tools.blocks as u32 - 6;
        }
        for direction in (0..2).filter(|&direction| motion.has(direction)) {
            for field in 0..1 + usize::from(motion.has_fields) {
                let vector = motion.vectors[direction][field];
                let near = self.near[direction][field];
                if motion.has_fields {
                    bits += 1 + self.shot.vector_bits(vector, [near[0], near[1] >> 1], direction);
                } else {
                    bits += self.shot.vector_bits(vector, near, direction);
                }
            }
        }
        bits
    }

    /// Writes the macroblock that the first trial has.
    fn write(&mut self, motion: &Motion) {
        let Self { shot, rules, out, .. } = self;
        let trial = &self.trials[0];
        let directions = motion.directions;
        let is_intra = directions == INTRA;
        let has_pattern = trial.pattern != 0 && !is_intra;
        let has_scale = (has_pattern || is_intra) && self.code != self.sent;
        let kind = directions | if has_pattern { PATTERN } else { 0 } | if has_scale { QUANT } else { 0 };
        out.increment(std::mem::take(&mut self.skipped));
        out.code(TYPES[shot.order()][usize::from(kind)]);
        if shot.tools.has_fields {
            if directions & BOTH != 0 {
                // Table 6-17: 1 for fields, 2 for all lines.
                out.put(if motion.has_fields { 1 } else { 2 }, 2);
            }
            if has_pattern || is_intra {
                out.flag(trial.has_field_blocks);
            }
        }
        if has_scale {
            out.put(self.code, 5);
            self.sent = self.code;
        }
        for direction in (0..2).filter(|&direction| motion.has(direction)) {
            let f_code = shot.opening.f_code[direction];
            let near = &mut self.near[direction];
            if motion.has_fields {
                for (field, near) in near.iter_mut().enumerate() {
                    let vector = motion.vectors[direction][field];
                    out.flag(motion.is_lower[direction][field]);
                    out.motion(vector[0] - near[0], f_code[0]);
                    out.motion(vector[1] - (near[1] >> 1), f_code[1]);
                    *near = [vector[0], 2 * vector[1]];
                }
            } else {
                let vector = motion.vectors[direction][0];
                for i in 0..2 {
                    out.motion(vector[i] - near[0][i], f_code[i]);
                }
                *near = [vector; 2];
            }
        }
        if has_pattern {
            out.code(PATTERNS[luma_first(trial.pattern)]);
            if shot.tools.blocks == 8 {
                out.put(trial.pattern >> 6 & 1, 1);
                out.put(trial.pattern >> 7, 1);
            }
        }
        let is_mpeg1 = shot.tools.is_mpeg1;
        let codes = if is_intra { rules.intra.codes } else { rules.other.codes };
        let mut from = 0;
        for block in 0..shot.tools.blocks {
            let end = usize::from(trial.ends[block]);
            let mut events = trial.events[from..end].iter();
            from = end;
            if is_intra {
                out.dc(trial.differences[block], block > 3);
            } else if let Some(&first) = events.next() {
                out.first_event(codes, first, is_mpeg1);
            } else {
                continue;
            }
            for &event in events {
                out.event(codes, event, is_mpeg1);
            }
            out.code(codes.end);
        }
        if is_intra {
            self.dc = trial.dc;
            self.near = Default::default();
            self.last = None;
            self.band.intra += 1;
        } else {
            if directions == 0 {
                self.near = Default::default();
            }
            self.start_dc();
            // Without fields, whatever the last one had, 7.6.6.4.
            self.last = Some(if motion.has_fields {
                Motion::whole(directions, self.near.map(|[near, _]| near))
            } else {
                *motion
            });
        }
    }

    /// Codes what the prediction in a trial is off from the source, and adds it.
    fn code_other(&mut self, trial: usize) {
        let trial = &mut *self.trials[trial];
        let Desk { parts, coefficients, ways } = &mut *self.desk;
        let (rules, count) = (self.rules, self.shot.tools.blocks);
        trial.events.clear();
        (trial.pattern, trial.bits) = (0, 0);
        let has_fields = self.shot.tools.has_fields && has_fields_apart(&self.source, &trial.samples);
        trial.has_field_blocks = has_fields;
        let source = if has_fields { &self.sorted } else { &self.source };
        if has_fields {
            sort_lines(&trial.samples.clone(), count, false, &mut trial.samples);
        }
        // Even with twice the least error there is hardly ever a level that pays.
        let least = 2 * rules.least_error;
        let smallest = &rules.other.smallest;
        let large = transform(source, &trial.samples, count, least, smallest, parts);
        if large == [0; 8] {
            trial.ends = [0; 8];
            if has_fields {
                sort_lines(&trial.samples.clone(), count, true, &mut trial.samples);
            }
            return;
        }
        let mut places = [Place::default(); 8];
        let mut used = 0;
        for (i, &large) in large[..count].iter().enumerate() {
            let from = trial.events.len();
            let bits = if large == 0 { 0 } else { rules.other.choose(&parts[i], large, ways, &mut trial.events) };
            trial.ends[i] = trial.events.len() as u16;
            if bits == 0 {
                continue;
            }
            trial.pattern |= 1 << i;
            trial.bits += bits;
            let at = 16 * BLOCKS[i].0 + BLOCKS[i].1;
            let block = &mut coefficients[i];
            if rules.other.multiply(&trial.events[from..], block) {
                let dc = i32::from(std::mem::take(&mut block[0]));
                put_flat(&mut trial.samples.as_flattened_mut()[at..], 16, (dc + 4) >> 3, false);
            } else {
                places[used] = Place { block: i, plane: 0, at, step: 16 };
                used += 1;
            }
        }
        if used > 0 {
            let planes = &mut [trial.samples.as_flattened_mut(), &mut [], &mut []];
            put_blocks::<false>(coefficients, &places[..used], planes);
        }
        if has_fields {
            sort_lines(&trial.samples.clone(), count, true, &mut trial.samples);
        }
    }

    /// Codes a macroblock by itself.
    fn code_intra(&mut self, trial: usize) {
        const NOTHING: Samples = [[0; 16]; 32];
        let trial = &mut *self.trials[trial];
        let Desk { parts, coefficients, ways } = &mut *self.desk;
        let (rules, count) = (self.rules, self.shot.tools.blocks);
        trial.events.clear();
        (trial.pattern, trial.bits, trial.dc) = (!0, 0, self.dc);
        let precision = self.shot.tools.dc_precision;
        let dc_scale = 8 >> precision;
        let sends = self.shot.tools.sends;
        let has_fields = self.shot.tools.has_fields && has_fields_apart(&self.source, &NOTHING);
        trial.has_field_blocks = has_fields;
        let source = if has_fields { &self.sorted } else { &self.source };
        let mut large = transform(source, &NOTHING, count, 0, &rules.intra.smallest, parts);
        if sends != Sends::Everything {
            large = [0; 8];
        }
        let mut places = [Place::default(); 8];
        let mut used = 0;
        for (i, &large) in large[..count].iter().enumerate() {
            let dc = (parts[i][0][0] / (8 * dc_scale) as f32).round() as i32;
            let dc = if sends == Sends::Nothing { 128 << precision } else { dc.clamp(0, (256 << precision) - 1) };
            let near = &mut trial.dc[if i < 4 { 0 } else { 1 + i % 2 }];
            trial.differences[i] = dc - *near;
            *near = dc;
            let from = trial.events.len();
            let bits = rules.intra.choose(&parts[i], large, ways, &mut trial.events);
            trial.bits += dc_length(trial.differences[i], i > 3) + bits.max(rules.intra.codes.end.length());
            trial.ends[i] = trial.events.len() as u16;
            let at = 16 * BLOCKS[i].0 + BLOCKS[i].1;
            let block = &mut coefficients[i];
            block[0] = (dc * dc_scale) as i16;
            if rules.intra.multiply(&trial.events[from..], block) {
                let dc = i32::from(std::mem::take(&mut block[0]));
                put_flat(&mut trial.samples.as_flattened_mut()[at..], 16, (dc + 4) >> 3, true);
            } else {
                places[used] = Place { block: i, plane: 0, at, step: 16 };
                used += 1;
            }
        }
        if used > 0 {
            let planes = &mut [trial.samples.as_flattened_mut(), &mut [], &mut []];
            put_blocks::<true>(coefficients, &places[..used], planes);
        }
        if has_fields {
            sort_lines(&trial.samples.clone(), count, true, &mut trial.samples);
        }
    }
}

/// The places of both fields of a macroblock.
#[derive(Debug, Clone, Copy, Default)]
struct FoundFields {
    /// The errors and what the vectors cost.
    cost: u32,
    vectors: [Vector; 2],
    is_lower: [bool; 2],
    error: u32,
}

impl FoundFields {
    fn vector_cost(&self) -> u32 {
        self.cost - self.error
    }
}

/// The pattern of the first six blocks as Table B-9 has it.
fn luma_first(pattern: u32) -> usize {
    ((pattern & 63).reverse_bits() >> 26) as usize
}

/// How far the samples of the blocks of luma are from their means.
struct Flatness<'a>(&'a Samples);

impl Kernel for Flatness<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let mut sum = 0;
        for lines in self.0[..16].as_chunks::<8>().0 {
            let mut sums = [0; 16];
            for line in lines {
                add(line, &mut sums);
                // Otherwise the compiler adds up column by column.
                std::hint::black_box(&mut sums);
            }
            let mut means = [0; 16];
            for (means, sums) in means.as_chunks_mut::<8>().0.iter_mut().zip(sums.as_chunks::<8>().0) {
                let sum: u32 = sums.iter().map(|&sum| u32::from(sum)).sum();
                means.fill((sum / 64) as u8);
            }
            std::hint::black_box(&mut means);
            for line in lines {
                sum += super::search::difference(line, &means);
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

/// The sum of the differences for each block of a macroblock.
struct BlockErrors<'a>(&'a Samples, &'a Samples);

impl Kernel for BlockErrors<'_> {
    type Output = [u32; 8];

    #[inline(always)]
    fn run(self) -> [u32; 8] {
        let mut sums = [0; 8];
        for ((sums, a), b) in
            sums.as_chunks_mut::<2>().0.iter_mut().zip(self.0.as_chunks::<8>().0).zip(self.1.as_chunks::<8>().0)
        {
            for (a, b) in a.iter().zip(b) {
                let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
                sums[0] += super::search::difference(&a[0], &b[0]);
                sums[1] += super::search::difference(&a[1], &b[1]);
            }
        }
        sums
    }
}

impl Shot {
    /// The vectors a macroblock may have, forward or backward.
    fn bounds(&self, (x, row): (usize, usize), direction: usize) -> Bounds {
        let size = [16 * self.size.0 as i32, 16 * self.size.1 as i32];
        let reach = self.opening.f_code[direction].map(|f_code| 4 << f_code);
        Bounds::new([16 * x as i32, 16 * row as i32], [16; 2], size, reach)
    }

    /// The same for one of its fields. There, vectors go half as far down, Table 7-8.
    fn field_bounds(&self, (x, row): (usize, usize), direction: usize) -> Bounds {
        let size = [16 * self.size.0 as i32, 8 * self.size.1 as i32];
        let [across, down] = self.opening.f_code[direction].map(|f_code| 4 << f_code);
        Bounds::new([16 * x as i32, 8 * row as i32], [16, 8], size, [across, down / 2])
    }

    /// The code of the scale of a macroblock.
    fn code(&self, macroblock: usize) -> u32 {
        self.codes.get(macroblock).map_or(self.opening.code, |&code| code.into())
    }

    /// The place of the kind of picture in [`TYPES`].
    fn order(&self) -> usize {
        match self.opening.kind {
            PictureKind::Intra | PictureKind::DcOnly => 0,
            PictureKind::Predicted => 1,
            PictureKind::Bidirectional => 2,
        }
    }

    fn vector_bits(&self, vector: Vector, near: Vector, direction: usize) -> u32 {
        let f_code = self.opening.f_code[direction];
        (0..2).map(|i| super::codes::motion_length(vector[i] - near[i], f_code[i])).sum()
    }
}
