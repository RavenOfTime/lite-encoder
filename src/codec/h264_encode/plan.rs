//! Planning an inter macroblock: which parts it is split into, and which
//! vector each part gets.
//!
//! One search for the whole macroblock also tells how well its halves and
//! quarters could do with vectors of their own, see
//! [`Survey`](super::motion::Survey). Only the shapes that look promising by
//! that are searched for themselves.

use super::bits::ue_length;
use super::decide::Tools;
use super::macroblock::{Header, Kind, Motion, Shape, Split};
use super::motion::{Found, Part, Search};
use super::planes::{Mv, Reference};
use crate::codec::h264::inter::Partition;

/// Samples of a macroblock: the source, or a prediction.
#[derive(Clone)]
pub(super) struct Samples {
    pub(super) luma: [u8; 256],
    pub(super) chroma: [[u8; 64]; 2],
}

impl Samples {
    pub(super) const EMPTY: Samples = Samples { luma: [0; 256], chroma: [[0; 64]; 2] };
}

/// How an inter macroblock would be split and moved, before it is coded.
pub(super) struct Plan {
    pub(super) header: Header,
    pub(super) motion: [Mv; 16],
    /// In parts of a unit of absolute difference.
    pub(super) cost: u32,
}

/// One quarter of a macroblock, split in some way. As many parts count as
/// the split has.
#[derive(Clone, Copy)]
struct Quarter {
    split: Split,
    /// What was found for each part, and the vector predicted for it.
    parts: [(Found, Mv); 4],
    cost: u32,
}

/// Where the quarters of a macroblock start, in 4x4 blocks.
const QUARTERS: [(usize, usize); 4] = [(0, 0), (2, 0), (0, 2), (2, 2)];

impl Plan {
    /// `cost` is that of the macroblock type.
    pub(super) fn new(shape: Shape, cost: u32) -> Self {
        Plan { header: Header::new(Kind::Inter(shape)), motion: [Mv::ZERO; 16], cost }
    }

    /// The whole macroblock with one vector, the way a skipped one has it.
    pub(super) fn whole(mv: Mv) -> Self {
        Plan { motion: [mv; 16], ..Plan::new(Shape::Whole, 0) }
    }

    /// Adds one part, given in 4x4 blocks.
    fn push(
        &mut self,
        (x, y): (usize, usize),
        (width, height): (usize, usize),
        found: Found,
        predicted: Mv,
    ) {
        self.header.push_difference(found.mv, predicted);
        for row in self.motion.as_chunks_mut::<4>().0[y..y + height].iter_mut() {
            row[x..x + width].fill(found.mv);
        }
        self.cost += found.cost;
    }
}

/// Plans one macroblock.
pub(super) struct Planner<'a> {
    pub(super) search: Search<'a>,
    pub(super) tools: &'a Tools,
    /// Most vectors one macroblock may have.
    pub(super) most_vectors: usize,
    /// Whether the parts of a quarter may only reach so far apart.
    pub(super) limits_spread: bool,
}

impl Planner<'_> {
    /// Searches vectors for the whole macroblock, and for parts of it when
    /// one vector does not fit well. Leaves the plan with one vector first in
    /// `plans`. `starts` are vectors worth trying.
    pub(super) fn plan(
        &self,
        motion: &mut Motion,
        starts: impl Iterator<Item = Mv>,
        plans: &mut Vec<Plan>,
    ) {
        let bits = |count: u32| self.search.price * count;
        plans.clear();
        let predicted = motion.predict(0, 0, 4, Partition::Other);
        let starts = motion.nearby(0, 0, 4).chain(starts);
        let mut whole = Plan::new(Shape::Whole, bits(ue_length(0)));
        if self.tools.shapes == 0 {
            whole.push((0, 0), (4, 4), self.search.glance(predicted, starts), predicted);
            plans.push(whole);
            return;
        }
        let survey = self.search.survey(predicted, starts);
        whole.push((0, 0), (4, 4), survey.whole, predicted);
        let whole_cost = whole.cost;
        plans.push(whole);

        // Splitting costs at least two more vectors. It cannot pay when there
        // is less to win than that.
        if whole_cost < bits(LEAST_TO_SPLIT) {
            return;
        }
        let [top, bottom, left, right, quarters @ ..] = survey.parts;
        let in_quarters = quarters.iter().map(|q| q.cost).sum::<u32>();
        let mut shapes = [
            (top.cost + bottom.cost + bits(ue_length(1)), Shape::Rows),
            (left.cost + right.cost + bits(ue_length(2)), Shape::Columns),
            (
                in_quarters + bits(ue_length(3) + 4 * ue_length(0)),
                Shape::Quarters([Split::Whole; 4]),
            ),
        ];
        shapes.sort_by_key(|&(cost, _)| cost);
        for (cost, shape) in shapes.into_iter().take(self.tools.shapes) {
            if f64::from(cost) > f64::from(whole_cost) * self.tools.split_margin {
                break;
            }
            motion.clear();
            plans.push(match shape {
                Shape::Rows => self.rows(motion, [top.mv, bottom.mv]),
                Shape::Columns => self.columns(motion, [left.mv, right.mv]),
                _ => self.quarters(motion, quarters.map(|q| q.mv)),
            });
        }
    }

    /// Two halves of 16x8.
    fn rows(&self, motion: &mut Motion, starts: [Mv; 2]) -> Plan {
        let mut plan = Plan::new(Shape::Rows, self.search.price * ue_length(1));
        let halves = [(0, Partition::Top16x8), (2, Partition::Bottom16x8)];
        for ((y, partition), start) in halves.into_iter().zip(starts) {
            let predicted = motion.predict(0, y, 4, partition);
            let part = Part { x: 0, y: y * 4, height: 8 };
            let found = self.search.refine::<16>(part, predicted, std::iter::once(start));
            plan.push((0, y), (4, 2), found, predicted);
            motion.set((0, y), (4, 2), found.mv);
        }
        plan
    }

    /// Two halves of 8x16.
    fn columns(&self, motion: &mut Motion, starts: [Mv; 2]) -> Plan {
        let mut plan = Plan::new(Shape::Columns, self.search.price * ue_length(2));
        let halves = [(0, Partition::Left8x16), (2, Partition::Right8x16)];
        for ((x, partition), start) in halves.into_iter().zip(starts) {
            let predicted = motion.predict(x, 0, 2, partition);
            let part = Part { x: x * 4, y: 0, height: 16 };
            let found = self.search.refine::<8>(part, predicted, std::iter::once(start));
            plan.push((x, 0), (2, 4), found, predicted);
            motion.set((x, 0), (2, 4), found.mv);
        }
        plan
    }

    /// Four quarters of 8x8, each split again where that helps.
    fn quarters(&self, motion: &mut Motion, starts: [Mv; 4]) -> Plan {
        let price = self.search.price;
        let mut plan = Plan::new(Shape::Quarters([Split::Whole; 4]), price * ue_length(3));
        let mut splits = [Split::Whole; 4];
        let mut vectors = 0;
        for (i, ((x, y), start)) in QUARTERS.into_iter().zip(starts).enumerate() {
            let mut best = self.quarter::<8>(motion, (x, y), Split::Whole, start);
            if self.tools.small_blocks && best.cost > price * LEAST_TO_SPLIT_QUARTER {
                // The quarters still to come need one vector each.
                let left = self.most_vectors - vectors - (3 - i);
                let start = best.parts[0].0.mv;
                for split in [Split::Rows, Split::Columns, Split::Quarters] {
                    if split.vectors() > left {
                        continue;
                    }
                    let quarter = match split {
                        Split::Rows => self.quarter::<8>(motion, (x, y), split, start),
                        _ => self.quarter::<4>(motion, (x, y), split, start),
                    };
                    let allowed = !self.limits_spread || quarter.is_compact();
                    if allowed && quarter.cost < best.cost {
                        best = quarter;
                    }
                }
            }
            splits[i] = best.split;
            vectors += best.split.vectors();
            plan.cost += price * ue_length(best.split as u32);
            let (width, height) = best.split.part();
            for ((dx, dy), (found, predicted)) in best.split.places().zip(best.parts) {
                plan.push((x + dx, y + dy), (width, height), found, predicted);
                motion.set((x + dx, y + dy), (width, height), found.mv);
            }
        }
        plan.header.kind = Kind::Inter(Shape::Quarters(splits));
        plan
    }

    /// Finds the vectors for one quarter split in one way, whose parts are
    /// `W` samples wide.
    fn quarter<const W: usize>(
        &self,
        motion: &mut Motion,
        (x, y): (usize, usize),
        split: Split,
        start: Mv,
    ) -> Quarter {
        motion.forget_quarter(x, y);
        let (width, height) = split.part();
        let nothing = (Found { mv: Mv::ZERO, cost: 0 }, Mv::ZERO);
        let cost = self.search.price * ue_length(split as u32);
        let mut quarter = Quarter { split, parts: [nothing; 4], cost };
        for ((dx, dy), out) in split.places().zip(&mut quarter.parts) {
            let (x, y) = (x + dx, y + dy);
            let predicted = motion.predict(x, y, width, Partition::Other);
            let starts = motion.nearby(x, y, width).chain(std::iter::once(start));
            let part = Part { x: x * 4, y: y * 4, height: height * 4 };
            let found = self.search.refine::<W>(part, predicted, starts);
            motion.set((x, y), (width, height), found.mv);
            *out = (found, predicted);
            quarter.cost += found.cost;
        }
        quarter
    }
}

/// Bits a macroblock's prediction must cost, difference included, before
/// splitting it is considered.
const LEAST_TO_SPLIT: u32 = 24;
/// The same for one quarter.
const LEAST_TO_SPLIT_QUARTER: u32 = 12;

impl Quarter {
    /// Whether the samples its prediction reads lie close enough together:
    /// levels up to 3 give decoders a small memory for them, spec A.3.3.1.
    fn is_compact(&self) -> bool {
        /// `MaxSubMbRectSize`, table A-3.
        const LARGEST: i32 = 576;
        if self.split == Split::Whole {
            return true;
        }
        let (width, height) = self.split.part();
        // Where each part starts, in whole samples.
        let start = |place: usize, component: i16| 4 * place as i32 + (i32::from(component) >> 2);
        let (mut least, mut most) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN));
        for ((x, y), (Found { mv, .. }, _)) in self.split.places().zip(&self.parts) {
            let (x, y) = (start(x, mv.x), start(y, mv.y));
            least = (least.0.min(x), least.1.min(y));
            most = (most.0.max(x), most.1.max(y));
        }
        // From the first to the last sample of all parts together, and what
        // the filters read around them.
        let across = most.0 - least.0 + 4 * width as i32 - 1 + 6;
        let down = most.1 - least.1 + 4 * height as i32 - 1 + 6;
        across * down <= LARGEST
    }
}

/// The prediction of a planned macroblock at `origin` in luma samples.
pub(super) fn predict(reference: &Reference, origin: (i32, i32), plan: &Plan) -> Samples {
    let mut out = Samples::EMPTY;
    let mut part = |x: usize, y: usize, width: usize, height: usize| {
        let mv = plan.motion[y * 4 + x];
        let at = (origin.0 + 4 * x as i32, origin.1 + 4 * y as i32);
        let luma = &mut out.luma[y * 64 + x * 4..];
        match width {
            4 => reference.predict_luma::<16>(at, mv, height * 4, luma, 16),
            2 => reference.predict_luma::<8>(at, mv, height * 4, luma, 16),
            _ => reference.predict_luma::<4>(at, mv, height * 4, luma, 16),
        }
        let at = (at.0 / 2, at.1 / 2);
        for (component, out) in out.chroma.iter_mut().enumerate() {
            let out = &mut out[y * 16 + x * 2..];
            match width {
                4 => reference.predict_chroma::<8>(component, at, mv, height * 2, out, 8),
                2 => reference.predict_chroma::<4>(component, at, mv, height * 2, out, 8),
                _ => reference.predict_chroma::<2>(component, at, mv, height * 2, out, 8),
            }
        }
    };
    let Kind::Inter(shape) = plan.header.kind else {
        unreachable!("plans are for inter macroblocks")
    };
    match shape {
        Shape::Whole => part(0, 0, 4, 4),
        Shape::Rows => [0, 2].into_iter().for_each(|y| part(0, y, 4, 2)),
        Shape::Columns => [0, 2].into_iter().for_each(|x| part(x, 0, 2, 4)),
        Shape::Quarters(splits) => {
            for (split, (x, y)) in splits.into_iter().zip(QUARTERS) {
                let (width, height) = split.part();
                for (dx, dy) in split.places() {
                    part(x + dx, y + dy, width, height);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::macroblock::{Around, Record};
    use super::super::motion::{Depth, Limits, COST_SHIFT};
    use super::super::Effort;
    use super::*;

    #[test]
    fn parts_of_a_quarter_may_only_reach_so_far_apart() {
        let quarter = |split: Split, vectors: [(i16, i16); 4]| Quarter {
            split,
            parts: vectors.map(|(x, y)| (Found { mv: Mv::new(x.into(), y.into()), cost: 0 }, Mv::ZERO)),
            cost: 0,
        };
        // All in one place: 13 by 13 samples.
        assert!(quarter(Split::Quarters, [(400, -80); 4]).is_compact());
        // 8x4 blocks 32 rows apart read 13 by 45 samples: 585.
        assert!(!quarter(Split::Rows, [(0, 0), (0, 4 * 32), (0, 0), (0, 0)]).is_compact());
        // One row less is 572, and a fraction does not count.
        assert!(quarter(Split::Rows, [(0, 0), (0, 4 * 31 + 3), (0, 0), (0, 0)]).is_compact());
        // Only as many parts count as there are.
        assert!(quarter(Split::Columns, [(0, 0), (8, 8), (4000, 0), (0, 400)]).is_compact());
        // Both directions add up: 24 by 24 fits, 25 by 24 does not.
        let spread = |x: i16| quarter(Split::Quarters, [(0, 0), (x, 0), (0, 44), (0, 0)]).is_compact();
        assert!(spread(44));
        assert!(!spread(48));
    }

    /// Noise makes every small block want a vector of its own, which the
    /// higher levels don't allow, and in all directions, which the lower ones
    /// don't.
    #[test]
    fn plans_keep_to_the_limits_of_the_level() {
        let mut state = 3u32;
        let mut noise = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) as u8
        };
        let mut reference = Reference::new(5, 5);
        let luma = &mut reference.picture.luma;
        for y in 0..80 {
            for x in 0..80 {
                let at = luma.offset(x, y);
                luma.samples[at] = noise();
            }
        }
        reference.prepare();
        let tools = Tools::new(Effort::Slow);
        let mut split = [0; 2];
        for _ in 0..60 {
            // The macroblocks before went two ways, and each small block
            // follows either.
            let mut away = || (i32::from(noise()) % 49 - 24) * 4;
            let ways = [(); 2].map(|()| Mv::new(away(), away()));
            let [left, above] = ways.map(|mv| {
                let kind = Kind::Inter(Shape::Whole);
                Some(Record { kind, motion: [mv; 16], ..Record::EMPTY })
            });
            let around = Around { left, above, above_right: None, above_left: None };
            let mut source = [0; 256];
            for b in 0..16 {
                let (x, y) = (b % 4 * 4, b / 4 * 4);
                let mv = ways[usize::from(noise() >> 7)];
                let at = (32 + x as i32, 32 + y as i32);
                reference.predict_luma::<4>(at, mv, 4, &mut source[y * 16 + x..], 16);
            }
            for (most_vectors, limits_spread) in [(8, false), (16, true)] {
                let origin = (32, 32);
                let planner = Planner {
                    search: Search {
                        reference: &reference,
                        source: &source,
                        origin,
                        limits: Limits::new(&reference, origin, 128),
                        price: 2 << COST_SHIFT,
                        depth: Depth { steps: 16, fine: [2, 2], part_fine: [2, 2] },
                    },
                    tools: &tools,
                    most_vectors,
                    limits_spread,
                };
                let mut plans = Vec::new();
                planner.plan(&mut Motion::new(&around), std::iter::empty(), &mut plans);
                for plan in &plans {
                    assert!(plan.header.vectors <= most_vectors);
                    let Kind::Inter(Shape::Quarters(splits)) = plan.header.kind else {
                        continue;
                    };
                    let vectors: usize = splits.iter().map(|split| split.vectors()).sum();
                    assert_eq!(plan.header.vectors, vectors);
                    split[usize::from(limits_spread)] = split[usize::from(limits_spread)].max(vectors);
                    for (split, (x, y)) in splits.into_iter().zip(QUARTERS) {
                        let mut parts = [(Found { mv: Mv::ZERO, cost: 0 }, Mv::ZERO); 4];
                        for ((dx, dy), part) in split.places().zip(&mut parts) {
                            part.0.mv = plan.motion[(y + dy) * 4 + x + dx];
                        }
                        let quarter = Quarter { split, parts, cost: 0 };
                        assert!(!limits_spread || quarter.is_compact());
                    }
                }
            }
        }
        // Both limits were worth testing.
        assert_eq!(split[0], 8);
        assert!(split[1] > 8, "at most {} vectors", split[1]);
    }
}
