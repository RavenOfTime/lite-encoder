//! Choosing how to code each macroblock, and coding it.
//!
//! Every choice minimises `error + price * bits`. Vectors and prediction
//! modes are first compared by transformed difference, which is quick; the
//! few that remain are then coded in full, with their real bits and the real
//! squared error of what a decoder shows.

use super::bits::{ue_length, BitWriter, Counter, Sink};
use super::cost::{satd, Block};
use super::headers::Level;
use super::intra::{Edges, DC_4X4};
use super::macroblock::{
    write_pcm, write_residual, Around, Counts, Header, Kind, Motion, Record, MOST_BITS, PCM_BITS,
};
use super::motion::{Depth, Limits, Search, COST_SHIFT};
use super::plan::{predict, Plan, Planner, Samples};
use super::planes::{Mv, Picture, Reference};
use super::residual::{ChromaCoded, LumaCoded, ResidualCoder};
use super::{Effort, Statistics};

/// What each effort does and leaves out. The margins are factors on a cost:
/// something that looks worse than the best so far by more than that is not
/// tried in full.
#[derive(Debug, Clone, Copy)]
pub(super) struct Tools {
    /// Weigh each level against its bits.
    pub(super) weigh_levels: bool,
    /// How many ways of splitting a macroblock are searched.
    pub(super) shapes: usize,
    /// For splitting, against one vector for the whole macroblock.
    pub(super) split_margin: f64,
    /// Split 8x8 blocks further.
    pub(super) small_blocks: bool,
    /// For coding a second inter plan, against the best one.
    plan_margin: f64,
    /// For intra prediction in a P picture, against the best inter plan.
    /// Above 1 because predicting 4x4 blocks can do much better than
    /// predicting the whole macroblock, by which this is judged.
    intra_margin: f64,
    /// For Intra_4x4, against the best type so far, by how much the
    /// macroblock costs as Intra_16x16.
    intra_4x4_margin: f64,
    /// How many Intra_4x4 modes per block are coded in full.
    pub(super) modes_tried: usize,
    depth: Depth,
}

impl Tools {
    pub(super) fn new(effort: Effort) -> Self {
        match effort {
            Effort::Fast => Tools {
                weigh_levels: false,
                shapes: 0,
                split_margin: 1.0,
                small_blocks: false,
                plan_margin: 1.0,
                intra_margin: 1.25,
                intra_4x4_margin: 1.0,
                modes_tried: 1,
                depth: Depth { steps: 4, fine: [1, 1], part_fine: [0, 0] },
            },
            Effort::Normal => Tools {
                weigh_levels: true,
                shapes: 1,
                split_margin: 1.1,
                small_blocks: false,
                plan_margin: 1.125,
                intra_margin: 2.0,
                intra_4x4_margin: 1.3,
                modes_tried: 2,
                depth: Depth { steps: 8, fine: [1, 2], part_fine: [0, 3] },
            },
            Effort::Slow => Tools {
                weigh_levels: true,
                shapes: 3,
                split_margin: 1.25,
                small_blocks: true,
                plan_margin: 1.25,
                intra_margin: 3.0,
                intra_4x4_margin: 2.0,
                modes_tried: 4,
                depth: Depth { steps: 32, fine: [4, 4], part_fine: [2, 4] },
            },
        }
    }
}

/// The price of a bit in squared differences: the usual formula from the
/// quantizer, which comes from fitting the slope of error against bits
/// (Sullivan and Wiegand, 1998).
pub(super) fn bit_price(qp: u8) -> f64 {
    0.85 * 2f64.powf((f64::from(qp) - 12.0) / 3.0)
}

/// The macroblock being coded and what surrounds it.
pub(super) struct Current {
    /// In macroblocks.
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) source: Samples,
    pub(super) around: Around,
    pub(super) counts: Counts,
}

/// One way of coding a macroblock, finished down to its samples.
pub(super) struct Candidate {
    pub(super) header: Header,
    pub(super) luma: LumaCoded,
    pub(super) chroma: ChromaCoded,
    pub(super) modes: [u8; 16],
    motion: [Mv; 16],
    bits: u32,
    /// Error and bits together; `u64::MAX` when it cannot be used.
    pub(super) cost: u64,
}

impl Candidate {
    fn new() -> Box<Self> {
        Box::new(Candidate {
            header: Header::new(Kind::Skip),
            luma: LumaCoded::EMPTY,
            chroma: ChromaCoded::EMPTY,
            modes: [DC_4X4; 16],
            motion: [Mv::ZERO; 16],
            bits: 0,
            cost: u64::MAX,
        })
    }
}

/// What a [`PictureCoder`] reads and writes.
pub(super) struct Inputs<'a> {
    pub(super) source: &'a Picture,
    /// `None` in an IDR picture.
    pub(super) reference: Option<&'a Reference>,
    /// The picture as a decoder has it, not deblocked yet.
    pub(super) picture: &'a mut Picture,
    pub(super) records: &'a mut [Record],
    /// The records of the reference picture.
    pub(super) earlier: &'a [Record],
    pub(super) residual: &'a ResidualCoder,
    pub(super) statistics: &'a mut Statistics,
}

/// Codes one picture as one slice.
pub(super) struct PictureCoder<'a> {
    pub(super) io: Inputs<'a>,
    pub(super) tools: Tools,
    level: Level,
    /// The price of a bit in squared differences, in 256ths.
    pub(super) lambda: u64,
    /// The price of a bit in absolute differences, in parts.
    pub(super) price: u32,
    /// The best candidate so far and the one being tried. They change places
    /// instead of being copied.
    pub(super) best: Box<Candidate>,
    pub(super) trial: Box<Candidate>,
    /// Kept only to save making it again for every macroblock.
    plans: Vec<Plan>,
}

impl<'a> PictureCoder<'a> {
    pub(super) fn new(io: Inputs<'a>, qp: u8, tools: Tools, level: Level) -> Self {
        let lambda = bit_price(qp);
        PictureCoder {
            io,
            tools,
            level,
            lambda: (lambda * 256.0).round() as u64,
            // Absolute differences grow with the root of squared ones.
            price: (lambda.sqrt() * f64::from(1 << COST_SHIFT)).round() as u32,
            best: Candidate::new(),
            trial: Candidate::new(),
            plans: Vec::new(),
        }
    }

    /// Codes every macroblock into `w`, after the slice header.
    pub(super) fn run(&mut self, w: &mut BitWriter) {
        let width = self.io.source.luma.width / 16;
        let height = self.io.source.luma.height / 16;
        let mut skipped = 0;
        for y in 0..height {
            for x in 0..width {
                let around = Around::new(self.io.records, width, x, y);
                let counts = Counts::new(&around);
                let current = Current { x, y, source: self.read_source(x, y), around, counts };
                self.best.cost = u64::MAX;
                match self.io.reference {
                    None => self.try_intra(&current, None),
                    Some(reference) => self.choose_inter(&current, reference),
                }
                self.finish(&current, w, &mut skipped);
            }
        }
        if skipped > 0 {
            w.ue(skipped);
        }
    }

    fn read_source(&self, x: usize, y: usize) -> Samples {
        let mut source = Samples::EMPTY;
        let block = self.io.source.luma.block(x as i32 * 16, y as i32 * 16);
        for (r, row) in source.luma.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            *row = *block.row(r);
        }
        for (plane, chroma) in self.io.source.chroma.iter().zip(&mut source.chroma) {
            let block = plane.block(x as i32 * 8, y as i32 * 8);
            for (r, row) in chroma.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                *row = *block.row(r);
            }
        }
        source
    }

    /// Writes the chosen candidate and notes what later ones need of it.
    fn finish(&mut self, current: &Current, w: &mut BitWriter, skipped: &mut u32) {
        let inter_picture = self.io.reference.is_some();
        let (x, y) = (current.x, current.y);
        // Raw samples have no error and a known size. That is the better deal
        // for noise at a fine quantizer, and the only legal way out when a
        // macroblock would take more bits than the standard allows.
        let raw = self.best.bits > MOST_BITS || self.best.cost > self.cost(0, PCM_BITS);
        let kind = if raw { Kind::Pcm } else { self.best.header.kind };
        let best = &*self.best;
        let mut record = Record { kind, ..Record::EMPTY };
        let (luma, chroma) = if raw {
            record.counts = [16; 24];
            (&current.source.luma, &current.source.chroma)
        } else {
            record.counts[..16].copy_from_slice(&best.luma.counts);
            record.counts[16..].copy_from_slice(&best.chroma.counts);
            match kind {
                Kind::Intra4x4 => record.modes = best.modes,
                Kind::Skip | Kind::Inter(_) => record.motion = best.motion,
                _ => {}
            }
            (&best.luma.samples, &best.chroma.samples)
        };

        if kind == Kind::Skip {
            *skipped += 1;
        } else {
            if inter_picture {
                w.ue(std::mem::take(skipped));
            }
            if raw {
                write_pcm(w, inter_picture, luma, chroma);
            } else {
                best.header.write(w, inter_picture, best.luma.pattern | best.chroma.pattern << 4);
                write_residual(w, &current.counts, &best.luma, &best.chroma);
            }
        }
        self.io.picture.luma.write::<16>(x * 16, y * 16, luma);
        for (plane, samples) in self.io.picture.chroma.iter_mut().zip(chroma) {
            plane.write::<8>(x * 8, y * 8, samples);
        }
        self.io.records[y * (self.io.source.luma.width / 16) + x] = record;
        self.io.statistics.count(kind);
    }

    /// Error and bits as one number.
    pub(super) fn cost(&self, error: u32, bits: u32) -> u64 {
        if error == u32::MAX {
            return u64::MAX;
        }
        u64::from(error) * 256 + self.lambda * u64::from(bits)
    }

    /// Works out bits and cost of the trial, and makes it the best if it is.
    /// Returns the cost.
    fn compare(&mut self) -> u64 {
        let inter_picture = self.io.reference.is_some();
        let trial = &*self.trial;
        // In a P picture the run of skipped macroblocks before this one takes
        // at least one bit.
        let mut counter = Counter(u32::from(inter_picture));
        let pattern = trial.luma.pattern | trial.chroma.pattern << 4;
        trial.header.write(&mut counter, inter_picture, pattern);
        let bits = counter.0 + trial.luma.bits + trial.chroma.bits;
        let cost = self.cost(trial.luma.error.saturating_add(trial.chroma.error), bits);
        self.trial.bits = bits;
        self.trial.cost = cost;
        if cost < self.best.cost {
            std::mem::swap(&mut self.best, &mut self.trial);
        }
        cost
    }

    /// Tries skipping, moving, and where that goes badly intra prediction.
    fn choose_inter(&mut self, current: &Current, reference: &Reference) {
        let origin = (current.x as i32 * 16, current.y as i32 * 16);
        let limits = Limits::new(reference, origin, self.level.vertical_range);
        let mut motion = Motion::new(&current.around);

        // Skipping first: when its prediction leaves nothing to code, no
        // vector can do much better, and the search is saved. Most of a still
        // picture ends here.
        let skip = motion.skip_vector(&current.around);
        if limits.contains(skip) && self.try_skip(current, reference, origin, skip) {
            return;
        }

        // What the same place did in the picture before, and the places that
        // are not coded yet in this one.
        let width = self.io.source.luma.width / 16;
        let address = current.y * width + current.x;
        let earlier = self.io.earlier;
        let earlier = [address, address + 1, address + width]
            .into_iter()
            .filter_map(|address| earlier.get(address))
            .map(|record| record.motion[5]);
        let planner = Planner {
            search: Search {
                reference,
                source: &current.source.luma,
                origin,
                limits,
                price: self.price,
                depth: self.tools.depth,
            },
            tools: &self.tools,
            // Half of what two macroblocks may have together, so that any two
            // in a row are fine.
            most_vectors: (self.level.vectors_per_pair / 2) as usize,
            limits_spread: self.level.limits_spread,
        };
        let mut plans = std::mem::take(&mut self.plans);
        planner.plan(&mut motion, [Mv::ZERO, skip].into_iter().chain(earlier), &mut plans);

        let least = plans.iter().map(|plan| plan.cost).min().expect("one plan at least");
        for plan in &plans {
            let most = f64::from(least) * self.tools.plan_margin;
            if plan.cost == least || f64::from(plan.cost) < most {
                let prediction = predict(reference, origin, plan);
                self.code_inter(current, &prediction, plan);
                self.compare();
            }
        }
        self.plans = plans;
        self.try_intra(current, Some(least));
    }

    /// Tries to skip the macroblock, which then moves by `mv`. Returns true
    /// when that leaves nothing to code, so that nothing else needs trying.
    fn try_skip(
        &mut self,
        current: &Current,
        reference: &Reference,
        origin: (i32, i32),
        mv: Mv,
    ) -> bool {
        let source = &current.source;
        let prediction = predict(reference, origin, &Plan::whole(mv));
        let nothing_left = self.io.residual.is_empty(
            (&source.luma, &source.chroma),
            (&prediction.luma, &prediction.chroma),
        );
        let trial = &mut *self.trial;
        trial.luma.set_plain(&source.luma, &prediction.luma);
        trial.chroma.set_plain(&source.chroma, &prediction.chroma);
        trial.header = Header::new(Kind::Skip);
        trial.motion = [mv; 16];
        trial.bits = 1;
        let error = trial.luma.error + trial.chroma.error;
        self.trial.cost = self.cost(error, 1);
        std::mem::swap(&mut self.best, &mut self.trial);
        nothing_left
    }

    /// Codes the residual of a plan into the trial.
    fn code_inter(&mut self, current: &Current, prediction: &Samples, plan: &Plan) {
        let trial = &mut *self.trial;
        let (source, counts) = (&current.source, &current.counts);
        let residual = self.io.residual;
        residual.inter_luma(&source.luma, &prediction.luma, counts, &mut trial.luma);
        residual.chroma(&source.chroma, &prediction.chroma, false, counts, &mut trial.chroma);
        trial.header = plan.header.clone();
        trial.motion = plan.motion;
    }

    /// Tries the intra types. `inter` is what the best inter plan costs by
    /// transformed difference.
    fn try_intra(&mut self, current: &Current, inter: Option<u32>) {
        let source = &current.source;
        let (x, y) = (current.x, current.y);
        // What `cost` may not exceed in a P picture.
        let most = inter.map(|inter| f64::from(inter) * self.tools.intra_margin);
        let least = INTRA_BITS * self.price;
        if most.is_some_and(|most| f64::from(least) > most) {
            return;
        }
        let edges = Edges::<16>::read(&self.io.picture.luma, x * 16, y * 16);
        let mut prediction = Samples::EMPTY;
        let mut best = (u32::MAX, 0);
        for mode in (0..4).filter(|&mode| edges.allows(mode)) {
            edges.predict(mode, &mut prediction.luma);
            let predicted = Block::new(&prediction.luma, 16);
            best = best.min((satd::<16>(Block::new(&source.luma, 16), predicted, 16), mode));
        }
        let (cost, mode) = best;
        if most.is_some_and(|most| f64::from((cost << COST_SHIFT) + least) > most) {
            return;
        }
        edges.predict(mode, &mut prediction.luma);
        let chroma_mode = self.predict_chroma(current, &mut prediction.chroma);

        let trial = &mut *self.trial;
        let (counts, residual) = (&current.counts, self.io.residual);
        residual.chroma(&source.chroma, &prediction.chroma, true, counts, &mut trial.chroma);
        let chroma = trial.chroma.clone();
        residual.intra_luma(&source.luma, &prediction.luma, counts, &mut trial.luma);
        trial.header = Header::new(Kind::Intra16x16(mode));
        trial.header.chroma_mode = chroma_mode;
        let cost = self.compare();
        if cost as f64 > self.best.cost as f64 * self.tools.intra_4x4_margin {
            return;
        }
        self.trial.chroma = chroma;
        self.trial.header = Header::new(Kind::Intra4x4);
        self.trial.header.chroma_mode = chroma_mode;
        if self.code_4x4(current) {
            self.compare();
        }
    }

    /// Finds the best intra prediction for chroma, writes it to `out` and
    /// returns its mode.
    fn predict_chroma(&self, current: &Current, out: &mut [[u8; 64]; 2]) -> u8 {
        let source = &current.source.chroma;
        let read = |plane| Edges::<8>::read(plane, current.x * 8, current.y * 8);
        let edges = self.io.picture.chroma.each_ref().map(read);
        let mut best = (u32::MAX, 0);
        for mode in (0..4).filter(|&mode| edges[0].allows(mode)) {
            let mut cost = self.price * ue_length(u32::from(mode));
            for ((edges, out), source) in edges.iter().zip(&mut *out).zip(source) {
                edges.predict(mode, out);
                cost += satd::<8>(Block::new(source, 8), Block::new(out, 8), 8) << COST_SHIFT;
            }
            best = best.min((cost, mode));
        }
        for (edges, out) in edges.iter().zip(out) {
            edges.predict(best.1, out);
        }
        best.1
    }
}

/// About what the header of an intra macroblock takes in a P picture.
const INTRA_BITS: u32 = 7;
