//! Blocks that are predicted from other pictures.
//!
//! Each of up to three pictures offers a block the vectors of its neighbours,
//! no movement, and a new vector that has to be searched for. All of these are
//! compared by how far the prediction is off, and the best are coded.

use std::ops::Range;

use super::decide::{Area, Coder, Decided, Likely, Spot, Window, NEVER, STRIDE};
use super::interp::{predict, Motion};
use super::measure::{hadamard, hadamard_of_half, mean};
use super::search::{limits, Found, Reach, Reference, Search};
use super::syntax::{size_in_plane, Note};
use crate::codec::encode_common::cost::Block;
use crate::codec::vp9::header::ReferenceMode;
use crate::codec::vp9::inter::{average_mv, clamp_mv, Position};
use crate::codec::vp9::mode_info::{BlockInfo, BlockMvs, Mv, Neighbours};
use crate::codec::vp9::mvpred::{use_mv_hp, MvSearch};
use crate::codec::vp9::tables::*;

/// The vectors that were found last at each position of a superblock, for each
/// reference. A smaller block begins its search with that of the larger one.
pub(super) type Trail = [[Mv; 64]; 3];

/// A way to predict a block.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    refs: [u8; 2],
    mode: u8,
    mvs: [Mv; 2],
    filter: u8,
    /// What it costs to say, but for the filter.
    bits: u32,
    /// The error of the luma and the bits, in absolute errors.
    rough: f32,
}

/// What the neighbours offer from one reference.
#[derive(Clone, Copy, Default)]
struct Offer {
    nearest: Mv,
    near: Mv,
    new: Option<Mv>,
}

impl Coder<'_> {
    pub(super) fn reference(&self, frame: u8) -> Option<&Reference> {
        self.task.references[usize::from(frame) - 1].as_deref()
    }

    fn mv_search(&self, spot: Spot) -> MvSearch<'_> {
        let rules = &self.task.rules;
        MvSearch {
            here: self.here,
            above: self.above,
            prev: self.prev,
            sign_bias: rules.header.ref_frame_sign_bias,
            mi_row: spot.row,
            mi_col: spot.col,
            mi_size: spot.size,
            mi_col_start: self.here.col,
            mi_col_end: self.here.cols().end,
            mi_rows: rules.mi_rows,
            mi_cols: rules.mi_cols,
        }
    }

    /// What it costs to say which pictures a block is predicted from.
    fn price_of_references(&self, near: &Neighbours, refs: [u8; 2]) -> u32 {
        let (rules, prices) = (&self.task.rules, &self.task.prices);
        let compound = refs[1] > INTRA_FRAME;
        let mut bits = 0;
        if rules.says.reference_mode == ReferenceMode::Select {
            bits += u32::from(prices.comp_mode[near.comp_mode_ctx(rules.compound.fixed)][usize::from(compound)]);
        }
        if compound {
            let var = 1 - usize::from(rules.header.ref_frame_sign_bias[usize::from(rules.compound.fixed)]);
            let context = near.comp_ref_ctx(&rules.compound, var);
            return bits + u32::from(prices.comp_ref[context][usize::from(refs[var] == rules.compound.var[1])]);
        }
        let last = refs[0] == LAST_FRAME;
        bits += u32::from(prices.single_ref[near.single_ref_p1_ctx()][0][usize::from(!last)]);
        if !last {
            let altref = usize::from(refs[0] == ALTREF_FRAME);
            bits += u32::from(prices.single_ref[near.single_ref_p2_ctx()][1][altref]);
        }
        bits
    }

    /// Whether a new vector is told in eighths of a sample.
    fn has_eighths(&self, best: Mv) -> bool {
        self.task.rules.header.allow_high_precision_mv && use_mv_hp(best)
    }

    /// A search for the vector of a block, or of a part of one.
    fn search(&self, spot: Spot, part: Area, frame: u8, best: Mv) -> Option<Search<'_>> {
        let task = self.task;
        let reference = task.references[usize::from(frame) - 1].as_deref()?;
        let (x, y) = (((spot.col & !7) * 8 + part.x) as i32, ((spot.row & !7) * 8 + part.y) as i32);
        let width = task.rules.mi_cols as i32 * 8;
        let height = task.rules.mi_rows as i32 * 8;
        Some(Search {
            source: task.source.luma.block(x, y),
            wide: part.wide,
            high: part.high,
            x,
            y,
            reference,
            best,
            high_precision: self.has_eighths(best),
            prices: &task.prices,
            root: self.grade().root,
            limits: limits(x, y, part.wide, part.high, width, height),
        })
    }

    /// Where a block's vectors lead, in sixteenths of a sample of the plane.
    fn motion<'r>(&self, reference: &'r Reference, spot: Spot, plane: usize, (x, y): (usize, usize), mv: Mv) -> Motion<'r> {
        let sub = usize::from(plane > 0);
        let rules = &self.task.rules;
        let at = Position {
            mi_row: spot.row,
            mi_col: spot.col,
            mi_rows: rules.mi_rows,
            mi_cols: rules.mi_cols,
            mi_size: spot.size,
        };
        let (down, across) = clamp_mv(mv, at, sub as u32);
        let picture = &reference.picture;
        Motion {
            plane: if plane == 0 { &picture.luma } else { &picture.chroma[plane - 1] },
            x: ((((spot.col * 8) >> sub) + x) as i32) * 16 + across,
            y: ((((spot.row * 8) >> sub) + y) as i32) * 16 + down,
            filter: 0,
            average: false,
        }
    }

    /// Predicts some planes of a block into the bench's prediction.
    pub(super) fn predict_inter(&mut self, spot: Spot, info: &BlockInfo, mvs: &BlockMvs, planes: Range<usize>) {
        let task = self.task;
        let area = spot.area();
        for plane in planes {
            let sub = usize::from(plane > 0);
            let (wide, high) = size_in_plane(spot.size, plane);
            let small = spot.size < BLOCK_8X8;
            for (list, &frame) in info.ref_frame.iter().enumerate().filter(|(_, &frame)| frame > INTRA_FRAME) {
                let Some(reference) = task.references[usize::from(frame) - 1].as_deref() else { continue };
                let pieces = if small && plane == 0 { 4 } else { 1 };
                for piece in 0..pieces {
                    let (x, y) = (4 * (piece & 1), 4 * (piece >> 1));
                    let (wide, high) = if pieces == 4 { (4, 4) } else { (4 * wide, 4 * high) };
                    let mv = if small && plane > 0 { average_mv(mvs, list) } else { mvs[piece][list] };
                    let motion = self.motion(reference, spot, plane, (x, y), mv);
                    let motion = Motion { filter: info.interp_filter, average: list == 1, ..motion };
                    let at = Window::offset((area.x >> sub) + x, (area.y >> sub) + y);
                    predict(&mut self.bench.prediction.planes[plane][at..], STRIDE, motion, wide, high);
                }
            }
        }
    }

    /// How far the luma of the prediction is off.
    fn rough_error(&self, spot: Spot) -> f32 {
        let area = spot.area();
        let prediction = self.bench.prediction.block(0, area.x, area.y);
        let measure = if self.task.tries.half_seen { hadamard_of_half } else { hadamard };
        measure(self.task.source(0, spot), prediction, area.wide, area.high) as f32
    }

    /// The best way to predict a block from other pictures, if there is one that
    /// costs less than `limit`.
    pub(super) fn inter_block(
        &mut self,
        spot: Spot,
        near: &Neighbours,
        limit: f32,
        likely: &mut Likely,
    ) -> Option<Decided> {
        if spot.size < BLOCK_8X8 {
            return self.inter_sub_blocks(spot, near, limit);
        }
        let task = self.task;
        let root = self.grade().root;
        let area = spot.area();
        let allow_eighths = task.rules.header.allow_high_precision_mv;
        let context = self.mv_search(spot).mode_context();
        let fixed = u32::from(task.prices.is_inter[near.is_inter_ctx()][1]);
        let mode_prices = task.prices.inter_mode[context];
        let place = (spot.row & 7) * 8 + (spot.col & 7);
        let filter = if task.rules.header.interpolation_filter == SWITCHABLE {
            0
        } else {
            task.rules.header.interpolation_filter
        };

        let mut offers = [Offer::default(); 4];
        let mut candidates: Vec<Candidate> = std::mem::take(&mut self.bench.candidates.0);
        candidates.clear();
        self.bench.shelf.keys.clear();
        // A quick look at all references first.
        let mut found = [Found { mv: Mv::default(), cost: NEVER }; 4];
        for frame in LAST_FRAME..=ALTREF_FRAME {
            if self.reference(frame).is_none() || !likely.references[usize::from(frame)] {
                continue;
            }
            let [nearest, second] = self.mv_search(spot).best_ref_mvs(frame, allow_eighths, 2);
            offers[usize::from(frame)] = Offer { nearest, near: second, new: None };
            let trail = &self.bench.trail[usize::from(frame) - 1];
            let starts = [trail[place], second, Mv::default(), trail[(place + area.wide / 16) & 63]];
            if let Some(search) = self.search(spot, area, frame, nearest) {
                let steps = if likely.light { 1 } else { task.tries.reach.steps };
                found[usize::from(frame)] = search.rough(&starts, Reach { steps, ..task.tries.reach });
            }
        }
        let least = found.iter().map(|found| found.cost).fold(NEVER, f32::min);
        let close = least * task.tries.reference_spread;
        for frame in LAST_FRAME..=ALTREF_FRAME {
            let rough = found[usize::from(frame)];
            if rough.cost >= NEVER {
                continue;
            }
            let Offer { nearest, near: second, .. } = offers[usize::from(frame)];
            let mut new = None;
            if rough.cost <= close {
                let known = self.bench.fine[usize::from(frame) - 1][place].then(|| self.bench.trail[usize::from(frame) - 1][place]);
                new = self.search(spot, area, frame, nearest).map(|search| search.refine(rough, known, task.tries.reach).mv);
            }
            let mv = new.unwrap_or(rough.mv);
            let trail = &mut self.bench.trail[usize::from(frame) - 1];
            for row in trail[place..].chunks_mut(8).take(area.high / 8) {
                row[..area.wide / 8].fill(mv);
            }
            let fine = &mut self.bench.fine[usize::from(frame) - 1];
            for row in fine[place..].chunks_mut(8).take(area.high / 8) {
                row[..area.wide / 8].fill(new.is_some());
            }
            offers[usize::from(frame)] = Offer { nearest, near: second, new };
            if rough.cost > least * task.tries.candidate_spread {
                continue;
            }
            let refs = [frame, 0];
            let bits = fixed + self.price_of_references(near, refs);
            let modes = [(NEARESTMV, Some(nearest)), (NEARMV, Some(second)), (ZEROMV, Some(Mv::default())), (NEWMV, new)];
            let first = candidates.len();
            for (mode, mv) in modes {
                let Some(mv) = mv else { continue };
                let mut bits = bits + u32::from(mode_prices[usize::from(mode - NEARESTMV)]);
                if mode == NEWMV {
                    bits += task.prices.vector_from(mv, nearest, self.has_eighths(nearest));
                }
                let mvs = [mv, Mv::default()];
                // The same vector is only worth saying in the cheapest way.
                if let Some(same) = candidates[first..].iter_mut().find(|other| other.mvs == mvs) {
                    if bits < same.bits {
                        same.rough -= root * (same.bits - bits) as f32;
                        (same.bits, same.mode) = (bits, mode);
                    }
                    continue;
                }
                self.consider(spot, Candidate { refs, mode, mvs, filter, bits, rough: 0.0 }, &mut candidates);
            }
        }
        if task.rules.says.reference_mode != ReferenceMode::Single {
            self.consider_pairs(spot, near, (&offers, &found), (fixed, &mode_prices, filter), &mut candidates);
        }
        candidates.sort_by(|a, b| a.rough.total_cmp(&b.rough));
        self.bench.rough = candidates.first().map_or(NEVER, |best| best.rough);
        // Which references are worth a look for smaller blocks.
        let most = self.bench.rough * task.tries.pass_on;
        for frame in LAST_FRAME..=ALTREF_FRAME {
            let of_it = |candidate: &&Candidate| candidate.refs.contains(&frame);
            let is_good = |candidate: &Candidate| candidate.rough <= most && candidate.refs[1] == 0;
            let is_best = candidates.first().is_some_and(|best| best.refs.contains(&frame));
            likely.references[usize::from(frame)] &= is_best || candidates.iter().filter(of_it).any(is_good);
        }

        let mut best: Option<Decided> = None;
        let mut known = None;
        let most = candidates.first().map_or(0.0, |best| best.rough * task.tries.inter_spread);
        for candidate in candidates.iter().take(if likely.light { 1 } else { task.tries.inter }).take_while(|candidate| candidate.rough <= most) {
            let mut candidate = *candidate;
            let filter_prices = task.prices.filter[near.interp_filter_ctx()];
            let mut filter_bits = 0;
            if task.rules.header.interpolation_filter == SWITCHABLE {
                match known.filter(|_| task.tries.filter_once) {
                    Some(filter) => candidate.filter = filter,
                    None => self.choose_filter(spot, near, &mut candidate, &filter_prices),
                }
                known = Some(candidate.filter);
                filter_bits = u32::from(filter_prices[usize::from(candidate.filter)]);
            }
            let info = BlockInfo {
                segment_id: self.segment,
                mi_size: spot.size,
                y_mode: candidate.mode,
                ref_frame: candidate.refs,
                interp_filter: candidate.filter,
                ..BlockInfo::default()
            };
            let note = Note {
                context: context as u8,
                modes: [candidate.mode; 4],
                best: candidate.refs.map(|frame| if frame == 0 { Mv::default() } else { offers[usize::from(frame)].nearest }),
            };
            let least = best.as_ref().map_or(limit, |best| best.cost);
            let bits = candidate.bits + filter_bits;
            let size = best.as_ref().map(|best| best.info.tx_size).filter(|_| task.tries.size_once);
            if let Some(decided) = self.code_inter(spot, near, info, [candidate.mvs; 4], note, bits, size, least) {
                self.drop_decided(best.replace(decided));
            }
        }
        self.bench.candidates.0 = candidates;
        if spot.size == BLOCK_8X8 {
            self.bench.eight = best.as_ref().map(|best| best.info);
        }
        best
    }

    /// Where the prediction of the block at hand from one picture is on the
    /// shelf. It is made if nobody has asked for it yet.
    fn single(&mut self, spot: Spot, frame: u8, mv: Mv, filter: u8) -> usize {
        let key = (frame, mv);
        if let Some(at) = self.bench.shelf.keys.iter().position(|&other| other == key) {
            return at;
        }
        let area = spot.area();
        let at = self.bench.shelf.keys.len();
        let shelf = &mut self.bench.shelf;
        shelf.keys.push(key);
        if shelf.samples.len() == at {
            shelf.samples.push(Box::new([0; 4096]));
        }
        if let Some(reference) = self.task.references[usize::from(frame) - 1].as_deref() {
            let motion = Motion { filter, ..self.motion(reference, spot, 0, (0, 0), mv) };
            predict(&mut self.bench.shelf.samples[at][..], 64, motion, area.wide, area.high);
        }
        at
    }

    /// Adds a candidate with its rough cost.
    fn consider(&mut self, spot: Spot, mut candidate: Candidate, candidates: &mut Vec<Candidate>) {
        let [frame, second] = candidate.refs;
        let first = self.single(spot, frame, candidate.mvs[0], candidate.filter);
        let second = (second > INTRA_FRAME).then(|| self.single(spot, second, candidate.mvs[1], candidate.filter));
        let area = spot.area();
        let source = self.task.source(0, spot);
        let measure = if self.task.tries.half_seen { hadamard_of_half } else { hadamard };
        let shelf = &mut self.bench.shelf;
        let error = match second {
            None => measure(source, Block::new(&shelf.samples[first][..], 64), area.wide, area.high),
            Some(second) => {
                let [a, b] = [first, second].map(|at| Block::new(&shelf.samples[at][..], 64));
                mean(a, b, area.wide, area.high, &mut shelf.room);
                measure(source, Block::new(&shelf.room[..], 64), area.wide, area.high)
            }
        };
        candidate.rough = error as f32 + self.grade().root * candidate.bits as f32;
        candidates.push(candidate);
    }

    /// Predictions from the mean of two pictures, one of them the fixed one.
    fn consider_pairs(
        &mut self,
        spot: Spot,
        near: &Neighbours,
        (offers, found): (&[Offer; 4], &[Found; 4]),
        (fixed, mode_prices, filter): (u32, &[u16; 4], u8),
        candidates: &mut Vec<Candidate>,
    ) {
        let task = self.task;
        let rules = &task.rules;
        let second = usize::from(rules.header.ref_frame_sign_bias[usize::from(rules.compound.fixed)]);
        // The better one of the two that go with the fixed one first.
        let rough_of = |frame: u8| {
            let of_it = candidates.iter().filter(|candidate| candidate.refs == [frame, 0]);
            of_it.map(|candidate| candidate.rough).fold(NEVER, f32::min)
        };
        let mut vars = rules.compound.var;
        vars.sort_by(|&a, &b| rough_of(a).total_cmp(&rough_of(b)));
        for var in vars.into_iter().take(task.tries.pairs) {
            let mut refs = [0; 2];
            refs[second] = rules.compound.fixed;
            refs[1 - second] = var;
            if refs.iter().any(|&frame| found[usize::from(frame)].cost >= NEVER) {
                continue;
            }
            let bits = fixed + self.price_of_references(near, refs);
            let pair = refs.map(|frame| offers[usize::from(frame)]);
            let new = match pair.map(|offer| offer.new) {
                [Some(a), Some(b)] => Some([a, b]),
                _ => None,
            };
            let modes = [
                (NEARESTMV, Some(pair.map(|offer| offer.nearest))),
                (NEARMV, Some(pair.map(|offer| offer.near))),
                (ZEROMV, Some([Mv::default(); 2])),
                (NEWMV, new),
            ];
            let first = candidates.len();
            for (mode, mvs) in modes {
                let Some(mvs) = mvs.filter(|_| mode != NEARMV || task.tries.near_pairs) else { continue };
                if candidates[first..].iter().any(|other| other.mvs == mvs) {
                    continue;
                }
                let mut bits = bits + u32::from(mode_prices[usize::from(mode - NEARESTMV)]);
                if mode == NEWMV {
                    for (mv, offer) in mvs.iter().zip(&pair) {
                        bits += task.prices.vector_from(*mv, offer.nearest, self.has_eighths(offer.nearest));
                    }
                }
                self.consider(spot, Candidate { refs, mode, mvs, filter, bits, rough: 0.0 }, candidates);
            }
        }
    }

    /// Finds out which filter fits a candidate best.
    fn choose_filter(&mut self, spot: Spot, near: &Neighbours, candidate: &mut Candidate, prices: &[u16; 3]) {
        let root = self.grade().root;
        let mut best = candidate.rough + root * f32::from(prices[usize::from(candidate.filter)]);
        let is_whole = |mv: &Mv| mv.row & 7 == 0 && mv.col & 7 == 0;
        let whole = candidate.mvs.iter().all(is_whole);
        // Two neighbours with the same filter are a good sign, unless they are of
        // another superblock: somewhere each filter has to get its chance.
        let of = |block: Option<BlockInfo>| block.filter(BlockInfo::is_inter).map(|block| block.interp_filter);
        let same = of(near.above).filter(|&filter| of(near.left) == Some(filter));
        let same = same.filter(|_| self.task.tries.like_neighbours && spot.row & 7 > 0 && spot.col & 7 > 0);
        for filter in 0..3 {
            if same.is_some_and(|same| same != filter) {
                continue;
            }
            // Without a fraction there is nothing to filter in luma, and the
            // cheapest one will do.
            if filter == candidate.filter || !whole && self.task.tries.filters < 3 && filter == 2 {
                continue;
            }
            let bits = root * f32::from(prices[usize::from(filter)]);
            let error = if whole {
                candidate.rough
            } else {
                let info = BlockInfo { ref_frame: candidate.refs, interp_filter: filter, ..BlockInfo::default() };
                self.predict_inter(spot, &info, &[candidate.mvs; 4], 0..1);
                self.rough_error(spot) + root * candidate.bits as f32
            };
            if error + bits < best {
                (best, candidate.filter) = (error + bits, filter);
            }
        }
    }

    /// Codes a block with a prediction that is decided. `bits` is what it costs
    /// to say it.
    #[allow(clippy::too_many_arguments)]
    fn code_inter(
        &mut self,
        spot: Spot,
        near: &Neighbours,
        mut info: BlockInfo,
        mvs: BlockMvs,
        note: Note,
        bits: u32,
        only_size: Option<u8>,
        limit: f32,
    ) -> Option<Decided> {
        let task = self.task;
        let lambda = self.grade().lambda;
        let said = lambda * bits as f32;
        if said >= limit {
            return None;
        }
        self.predict_inter(spot, &info, &mvs, 0..1);
        let (mut luma, mut now, mut chroma) = (self.spare_layer(), self.spare_layer(), self.spare_layer());
        let largest = MAX_TXSIZE_LOOKUP[usize::from(spot.size)];
        let least_size = if spot.size < BLOCK_8X8 { 0 } else { largest.saturating_sub(task.tries.smaller_transforms) };
        let sizes = only_size.map_or(least_size..=largest, |size| size..=size);
        let first = *sizes.end();
        let mut least = NEVER;
        let mut size = first;
        let mut energy = 0.0;
        for tx_size in sizes.rev() {
            info.tx_size = tx_size;
            let transform = lambda * self.price_of_transform(&info, near) as f32;
            self.start_from_prediction(spot, 0..1);
            // To find out that nothing is best takes all of it once.
            let most = if tx_size == first { NEVER } else { least - transform };
            let cost = transform + self.code(&info, spot, 0..1, most, &mut now);
            if tx_size == first {
                energy = now.energy;
            }
            if cost < least {
                (least, size) = (cost, tx_size);
                self.hide(spot, &mut now, 0..1);
                std::mem::swap(&mut luma, &mut now);
            }
            // Smaller ones hardly help where the largest is better left out.
            if least >= energy * task.tries.worth_coding {
                break;
            }
        }
        self.give_back(now);
        info.tx_size = size;
        let skipped = BlockInfo { skip: true, tx_size: largest, ..info };
        let price_of_skipping = lambda * self.price_of_transform(&skipped, near) as f32;
        // The chroma cannot make it any cheaper.
        if said + least.min(energy + price_of_skipping) >= limit {
            self.give_back(luma);
            self.give_back(chroma);
            return None;
        }
        self.predict_inter(spot, &info, &mvs, 1..3);
        self.start_from_prediction(spot, 1..3);
        least += self.code(&info, spot, 1..3, NEVER, &mut chroma);
        self.hide(spot, &mut chroma, 1..3);
        energy += chroma.energy;

        // Without coefficients.
        let skipped_cost = energy + price_of_skipping;
        let nothing = luma.ends.iter().chain(&chroma.ends).all(|&end| end == 0);
        if nothing || skipped_cost <= least {
            info = skipped;
            least = skipped_cost;
            self.start_from_prediction(spot, 0..3);
            self.hide(spot, &mut luma, 0..1);
            self.hide(spot, &mut chroma, 1..3);
        }
        let cost = said + least;
        if cost >= limit {
            self.give_back(luma);
            self.give_back(chroma);
            return None;
        }
        Some(Decided { info, mvs, note, luma, chroma, cost })
    }

    /// Copies the prediction into the window.
    fn start_from_prediction(&mut self, spot: Spot, planes: Range<usize>) {
        let bench = &mut *self.bench;
        Window::copy(&bench.prediction, &mut bench.window, planes, spot.area());
    }

    /// A block of 8x8 samples of which each half or quarter has a vector of its
    /// own, from the reference that was best for all of it.
    fn inter_sub_blocks(&mut self, spot: Spot, near: &Neighbours, limit: f32) -> Option<Decided> {
        let task = self.task;
        let whole = self.bench.eight?;
        let frame = whole.ref_frame[0];
        if whole.ref_frame[1] > INTRA_FRAME || frame == INTRA_FRAME {
            return None;
        }
        let root = self.grade().root;
        let refs = [frame, 0];
        let info = BlockInfo {
            segment_id: self.segment,
            mi_size: spot.size,
            ref_frame: refs,
            interp_filter: whole.interp_filter,
            ..BlockInfo::default()
        };
        let search = self.mv_search(spot);
        let context = search.mode_context();
        let best = search.best_ref_mvs(frame, task.rules.header.allow_high_precision_mv, 1)[0];
        let mode_prices = task.prices.inter_mode[context];
        let mut bits = u32::from(task.prices.is_inter[near.is_inter_ctx()][1]) + self.price_of_references(near, refs);
        if task.rules.header.interpolation_filter == SWITCHABLE {
            bits += u32::from(task.prices.filter[near.interp_filter_ctx()][usize::from(info.interp_filter)]);
        }
        let size = usize::from(spot.size);
        let (wide, high) = (usize::from(NUM_4X4_BLOCKS_WIDE_LOOKUP[size]), usize::from(NUM_4X4_BLOCKS_HIGH_LOOKUP[size]));
        let area = spot.area();
        let place = (spot.row & 7) * 8 + (spot.col & 7);
        let start = self.bench.trail[usize::from(frame) - 1][place];
        let mut mvs = BlockMvs::default();
        let mut note = Note { context: context as u8, modes: [0; 4], best: [best, Mv::default()] };
        let reference = task.references[usize::from(frame) - 1].as_deref()?;
        let mut last = start;
        for y in (0..2).step_by(high) {
            for x in (0..2).step_by(wide) {
                let index = 2 * y + x;
                let done = mvs.map(|mvs| mvs[0]);
                let [nearest, second] = self.mv_search(spot).sub8x8_mvs(frame, index, done);
                let part = Area { x: area.x + 4 * x, y: area.y + 4 * y, wide: 4 * wide, high: 4 * high };
                let new = self.search(spot, part, frame, best)?.run(&[start, last, nearest], task.tries.reach).mv;
                let mut least = (NEVER, NEWMV, new, 0);
                let source = task.source(0, spot).at(4 * x, 4 * y);
                for (mode, mv) in [(NEARESTMV, nearest), (NEARMV, second), (ZEROMV, Mv::default()), (NEWMV, new)] {
                    let mut bits = u32::from(mode_prices[usize::from(mode - NEARESTMV)]);
                    if mode == NEWMV {
                        bits += task.prices.vector_from(mv, best, self.has_eighths(best));
                    }
                    let mut room = [0; 64 * 8];
                    // Predicted in pieces of 4x4, which is the same.
                    let motion = Motion { filter: info.interp_filter, ..self.motion(reference, spot, 0, (4 * x, 4 * y), mv) };
                    predict(&mut room, 64, motion, 4 * wide, 4 * high);
                    let error = hadamard(source, Block::new(&room, 64), 4 * wide, 4 * high);
                    let cost = error as f32 + root * bits as f32;
                    if cost < least.0 {
                        least = (cost, mode, mv, bits);
                    }
                }
                let (_, mode, mv, mode_bits) = least;
                bits += mode_bits;
                last = mv;
                for y in y..y + high {
                    for x in x..x + wide {
                        mvs[2 * y + x] = [mv, Mv::default()];
                        note.modes[2 * y + x] = mode;
                    }
                }
            }
        }
        let info = BlockInfo { y_mode: note.modes[3], ..info };
        self.code_inter(spot, near, info, mvs, note, bits, None, limit)
    }
}

/// Room for candidates that is kept.
#[derive(Default)]
pub(super) struct Candidates(Vec<Candidate>);

/// The luma of the predictions of a block from one picture each, in lines of 64
/// samples. Those from two are the means of these.
pub(super) struct Shelf {
    keys: Vec<(u8, Mv)>,
    samples: Vec<Box<[u8; 4096]>>,
    room: Box<[u8; 4096]>,
}

impl Default for Shelf {
    fn default() -> Self {
        Shelf { keys: Vec::new(), samples: Vec::new(), room: Box::new([0; 4096]) }
    }
}
