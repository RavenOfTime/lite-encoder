//! Planning an inter macroblock: which parts it is split into, and which
//! vector each part gets.
//!
//! One search for the whole macroblock also tells how well its halves and
//! quarters could do with vectors of their own, see
//! [`Survey`](super::motion::Survey). Only the shapes that look promising by
//! that are searched for themselves.

use super::arith::BIT;
use super::decide::Tools;
use super::macroblock::{ChoicePrices, Header, Kind, Motion, Moves, Shape, Split};
use super::motion::{Found, Part, Search, Survey};
use super::planes::{Lens, Mv};
use crate::codec::h264::inter::{average, Partition};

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
    pub(super) moves: [Moves; 2],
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
pub(super) const QUARTERS: [(usize, usize); 4] = [(0, 0), (2, 0), (0, 2), (2, 2)];

impl Plan {
    /// `cost` is that of the macroblock type.
    pub(super) fn new(kind: Kind, cost: u32) -> Self {
        Plan { header: Header::new(kind), moves: [Moves::NONE; 2], cost }
    }

    /// Adds one part, given in 4x4 blocks, or what it takes from one list.
    pub(super) fn push(
        &mut self,
        list: usize,
        (place, size): ((usize, usize), (usize, usize)),
        found: Found,
        predicted: Mv,
    ) {
        self.header.push_difference(list, found.mv, predicted);
        self.moves[list].set(place, size, (found.reference, found.mv));
        self.header.references[list] = self.moves[list].references;
        self.cost += found.cost;
    }
}

/// Plans one macroblock from one list of reference pictures.
pub(super) struct Planner<'a> {
    /// The pictures, the nearest first.
    pub(super) references: &'a [Lens<'a>],
    /// Which list it is.
    pub(super) list: usize,
    /// The search in the first of them.
    pub(super) search: Search<'a>,
    pub(super) tools: &'a Tools,
    /// What types and splits cost.
    pub(super) choices: &'a ChoicePrices,
    /// Most vectors one macroblock may have.
    pub(super) most_vectors: usize,
    /// Whether the parts of a quarter may only reach so far apart.
    pub(super) limits_spread: bool,
}

impl<'a> Planner<'a> {
    pub(super) fn bits(&self, price: u32) -> u32 {
        self.search.worth(price)
    }

    /// What it costs to say which picture a part comes from.
    fn place(&self, reference: i8) -> u32 {
        self.bits(self.choices.references[self.list][reference as usize])
    }

    /// What it costs to say where a part comes from.
    pub(super) fn telling(&self, found: Found, predicted: Mv) -> u32 {
        self.search.bits(found.mv, predicted) + self.place(found.reference)
    }

    /// The search in one of the reference pictures.
    pub(super) fn search_in(&self, index: i8) -> Search<'a> {
        Search { reference: self.references[index as usize], index, ..self.search }
    }

    /// Looks for the whole macroblock in one reference picture after the
    /// other, for as long as that helps.
    pub(super) fn survey(&self, motion: &Motion, starts: impl Iterator<Item = Mv>) -> (Survey, Mv) {
        let look = |index: usize, starts: &mut dyn Iterator<Item = Mv>| {
            let search = self.search_in(index as i8);
            let predicted = motion.predict((0, 0), 4, index as i8, Partition::Other);
            let mut survey = match self.tools.shapes {
                0 => search.glance(predicted, starts),
                _ => search.survey(predicted, starts),
            };
            survey.charge(self.place(index as i8));
            (survey, predicted)
        };
        let mut starts = motion.nearby(0, 0, 4).chain(starts);
        let (mut best, mut predicted) = look(0, &mut starts);
        for index in 1..self.references.len() {
            if best.whole.cost < self.bits(LEAST_FOR_ANOTHER) {
                break;
            }
            // The same movement as in the first one, but for a longer time.
            let distance = |index: usize| self.references[index].distance;
            let Found { mv, reference, .. } = best.whole;
            let start = mv.stretched(distance(index), distance(reference as usize));
            let (survey, own) = look(index, &mut [start, Mv::ZERO].into_iter());
            let better = survey.whole.cost < best.whole.cost;
            if better {
                predicted = own;
            }
            best.merge(&survey);
            if !better {
                break;
            }
        }
        (best, predicted)
    }

    /// Searches vectors for the whole macroblock, and for parts of it when
    /// one vector does not fit well. Leaves the plan with one vector first in
    /// `plans`. `starts` are vectors worth trying.
    pub(super) fn plan(
        &self,
        motion: &mut Motion,
        starts: impl Iterator<Item = Mv>,
        plans: &mut Vec<Plan>,
    ) {
        let shapes = self.choices.shapes;
        plans.clear();
        let (survey, predicted) = self.survey(motion, starts);
        let mut whole = Plan::new(Kind::Inter(Shape::Whole), self.bits(shapes[0]));
        whole.push(0, ((0, 0), (4, 4)), survey.whole, predicted);
        let whole_cost = whole.cost;
        plans.push(whole);

        // Splitting costs at least two more vectors. It cannot pay when there
        // is less to win than that.
        if self.tools.shapes == 0 || whole_cost < self.bits(LEAST_TO_SPLIT) {
            return;
        }
        let [top, bottom, left, right, quarters @ ..] = survey.parts;
        let in_quarters = quarters.iter().map(|q| q.cost).sum::<u32>();
        let mut shapes = [
            (top.cost + bottom.cost + self.bits(shapes[1]), Shape::Rows),
            (left.cost + right.cost + self.bits(shapes[2]), Shape::Columns),
            (
                in_quarters + self.bits(shapes[3] + 4 * self.choices.splits[0]),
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
                Shape::Rows => self.rows(motion, [top, bottom]),
                Shape::Columns => self.columns(motion, [left, right]),
                _ => self.quarters(motion, quarters),
            });
        }
    }

    /// Finds the vector of a part `W` samples wide in the picture where
    /// `start` leads, from there on.
    pub(super) fn refine<const W: usize>(
        &self,
        motion: &Motion,
        (x, y): (usize, usize),
        height: usize,
        partition: Partition,
        start: Found,
        others: impl Iterator<Item = Mv>,
    ) -> (Found, Mv) {
        let predicted = motion.predict((x, y), W / 4, start.reference, partition);
        let part = Part { x: x * 4, y: y * 4, height };
        let starts = others.chain(std::iter::once(start.mv));
        let mut found = self.search_in(start.reference).refine::<W>(part, predicted, starts);
        found.cost += self.place(start.reference);
        (found, predicted)
    }

    /// Two halves of 16x8.
    fn rows(&self, motion: &mut Motion, starts: [Found; 2]) -> Plan {
        let mut plan = Plan::new(Kind::Inter(Shape::Rows), self.bits(self.choices.shapes[1]));
        let halves = [(0, Partition::Top16x8), (2, Partition::Bottom16x8)];
        for ((y, partition), start) in halves.into_iter().zip(starts) {
            let (found, predicted) =
                self.refine::<16>(motion, (0, y), 8, partition, start, std::iter::empty());
            plan.push(0, ((0, y), (4, 2)), found, predicted);
            motion.set((0, y), (4, 2), Some((found.reference, found.mv)));
        }
        plan
    }

    /// Two halves of 8x16.
    fn columns(&self, motion: &mut Motion, starts: [Found; 2]) -> Plan {
        let mut plan = Plan::new(Kind::Inter(Shape::Columns), self.bits(self.choices.shapes[2]));
        let halves = [(0, Partition::Left8x16), (2, Partition::Right8x16)];
        for ((x, partition), start) in halves.into_iter().zip(starts) {
            let (found, predicted) =
                self.refine::<8>(motion, (x, 0), 16, partition, start, std::iter::empty());
            plan.push(0, ((x, 0), (2, 4)), found, predicted);
            motion.set((x, 0), (2, 4), Some((found.reference, found.mv)));
        }
        plan
    }

    /// Four quarters of 8x8, each split again where that helps.
    fn quarters(&self, motion: &mut Motion, starts: [Found; 4]) -> Plan {
        let start = self.bits(self.choices.shapes[3]);
        let mut plan = Plan::new(Kind::Inter(Shape::Quarters([Split::Whole; 4])), start);
        let mut splits = [Split::Whole; 4];
        let mut vectors = 0;
        for (i, ((x, y), start)) in QUARTERS.into_iter().zip(starts).enumerate() {
            let mut best = self.quarter::<8>(motion, (x, y), Split::Whole, start);
            if self.tools.small_blocks && best.cost > self.bits(LEAST_TO_SPLIT_QUARTER) {
                // The quarters still to come need one vector each.
                let left = self.most_vectors - vectors - (3 - i);
                let start = best.parts[0].0;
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
            plan.cost += self.bits(self.choices.splits[best.split as usize]);
            let size = best.split.part();
            for ((dx, dy), (found, predicted)) in best.split.places().zip(best.parts) {
                plan.push(0, ((x + dx, y + dy), size), found, predicted);
                motion.set((x + dx, y + dy), size, Some((found.reference, found.mv)));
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
        start: Found,
    ) -> Quarter {
        motion.forget_quarter(x, y);
        let (width, height) = split.part();
        let nothing = (Found { mv: Mv::ZERO, cost: 0, reference: 0 }, Mv::ZERO);
        let cost = self.bits(self.choices.splits[split as usize]);
        let mut quarter = Quarter { split, parts: [nothing; 4], cost };
        for (i, ((dx, dy), out)) in split.places().zip(&mut quarter.parts).enumerate() {
            let place = (x + dx, y + dy);
            let nearby = motion.nearby(place.0, place.1, width);
            let (mut found, predicted) =
                self.refine::<W>(motion, place, height * 4, Partition::Other, start, nearby);
            if i > 0 {
                // The picture is said once for the whole quarter.
                found.cost -= self.place(start.reference);
            }
            motion.set(place, (width, height), Some((found.reference, found.mv)));
            *out = (found, predicted);
            quarter.cost += found.cost;
        }
        quarter
    }
}

/// Bits that the prediction from one reference picture must cost, difference
/// included, before the next one is looked at. On four clips this keeps nearly
/// all that a second picture saves, which is 4 % of the bits; from 200 on it
/// gets less.
const LEAST_FOR_ANOTHER: u32 = 130 * BIT;

/// Bits a macroblock's prediction must cost, difference included, before
/// splitting it is considered.
pub(super) const LEAST_TO_SPLIT: u32 = 24 * BIT;
/// The same for one quarter.
const LEAST_TO_SPLIT_QUARTER: u32 = 12 * BIT;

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

/// The prediction of an inter macroblock at `origin` in luma samples, from the
/// pictures of each list: the mean of both for a part that uses both, spec
/// 8.4.2.3.1. `shape` says how its parts lie. All of `out` is overwritten.
pub(super) fn predict(
    lists: [&[Lens<'_>]; 2],
    origin: (i32, i32),
    shape: Shape,
    moves: &[Moves; 2],
    out: &mut Samples,
) {
    let mut other = None;
    let mut part = |place: (usize, usize), size: (usize, usize)| {
        let [first, second] = moves.each_ref().map(|moves| moves.of(place.1 * 4 + place.0));
        if let Some((reference, mv)) = first {
            predict_part(lists[0][reference as usize], origin, place, size, mv, out);
        }
        if let Some((reference, mv)) = second {
            let lens = lists[1][reference as usize];
            if first.is_some() {
                let other = other.get_or_insert(Samples::EMPTY);
                predict_part(lens, origin, place, size, mv, other);
                average_part(place, size, other, out);
            } else {
                predict_part(lens, origin, place, size, mv, out);
            }
        }
    };
    match shape {
        Shape::Whole => part((0, 0), (4, 4)),
        Shape::Rows => [0, 2].into_iter().for_each(|y| part((0, y), (4, 2))),
        Shape::Columns => [0, 2].into_iter().for_each(|x| part((x, 0), (2, 4))),
        Shape::Quarters(splits) => {
            for (split, (x, y)) in splits.into_iter().zip(QUARTERS) {
                for (dx, dy) in split.places() {
                    part((x + dx, y + dy), split.part());
                }
            }
        }
    }
}

/// Makes a part the mean of itself and of the same one elsewhere.
fn average_part((x, y): (usize, usize), (width, height): (usize, usize), other: &Samples, out: &mut Samples) {
    if (width, height) == (4, 4) {
        average(&mut out.luma, &other.luma);
        average(out.chroma.as_flattened_mut(), other.chroma.as_flattened());
        return;
    }
    let plane = |out: &mut [u8], other: &[u8], unit: usize| {
        let rows = out.chunks_mut(4 * unit).zip(other.chunks(4 * unit));
        for (out, other) in rows.skip(y * unit).take(height * unit) {
            let part = x * unit..(x + width) * unit;
            average(&mut out[part.clone()], &other[part]);
        }
    };
    plane(&mut out.luma, &other.luma, 4);
    for (out, other) in out.chroma.iter_mut().zip(&other.chroma) {
        plane(out, other, 2);
    }
}

/// One part of it from one picture, in 4x4 blocks.
fn predict_part(
    lens: Lens<'_>,
    origin: (i32, i32),
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    mv: Mv,
    out: &mut Samples,
) {
    let at = (origin.0 + 4 * x as i32, origin.1 + 4 * y as i32);
    let luma = &mut out.luma[y * 64 + x * 4..];
    match width {
        4 => lens.predict_luma::<16>(at, mv, height * 4, luma, 16),
        2 => lens.predict_luma::<8>(at, mv, height * 4, luma, 16),
        _ => lens.predict_luma::<4>(at, mv, height * 4, luma, 16),
    }
    let at = (at.0 / 2, at.1 / 2);
    let (start, chroma) = (y * 16 + x * 2, &mut out.chroma);
    match width {
        4 => lens.predict_chroma::<8>(at, mv, height * 2, start, chroma),
        2 => lens.predict_chroma::<4>(at, mv, height * 2, start, chroma),
        _ => lens.predict_chroma::<2>(at, mv, height * 2, start, chroma),
    }
}

#[cfg(test)]
mod tests {
    use super::super::macroblock::{Around, Record};
    use super::super::motion::{Depth, Limits, COST_SHIFT};
    use super::super::planes::Canvas;
    use super::super::Effort;
    use super::*;

    #[test]
    fn parts_of_a_quarter_may_only_reach_so_far_apart() {
        let quarter = |split: Split, vectors: [(i16, i16); 4]| Quarter {
            split,
            parts: vectors.map(|(x, y)| (Found { mv: Mv::new(x.into(), y.into()), cost: 0, reference: 0 }, Mv::ZERO)),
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
        let mut canvas = Canvas::new(5, 5);
        let luma = &mut canvas.picture.luma;
        for y in 0..80 {
            for x in 0..80 {
                let at = luma.offset(x, y);
                luma.samples[at] = noise();
            }
        }
        let reference = canvas.reference();
        let tools = Tools::new(Effort::Slow);
        let mut split = [0; 2];
        for _ in 0..60 {
            // The macroblocks before went two ways, and each small block
            // follows either.
            let mut away = || (i32::from(noise()) % 49 - 24) * 4;
            let ways = [(); 2].map(|()| Mv::new(away(), away()));
            let [left, above] = ways.map(|mv| {
                let kind = Kind::Inter(Shape::Whole);
                Record { kind, moves: [Moves::whole(0, mv), Moves::NONE], ..Record::EMPTY }
            });
            let around = Around { left: Some(&left), above: Some(&above), above_right: None, above_left: None };
            let mut source = [0; 256];
            for b in 0..16 {
                let (x, y) = (b % 4 * 4, b / 4 * 4);
                let mv = ways[usize::from(noise() >> 7)];
                let at = (32 + x as i32, 32 + y as i32);
                reference.plain().predict_luma::<4>(at, mv, 4, &mut source[y * 16 + x..], 16);
            }
            for (most_vectors, limits_spread) in [(8, false), (16, true)] {
                let origin = (32, 32);
                let planner = Planner {
                    references: &[reference.plain()],
                    list: 0,
                    search: Search {
                        reference: reference.plain(),
                        index: 0,
                        source: &source,
                        origin,
                        limits: Limits::new(&reference, origin, 128),
                        price: 2 << COST_SHIFT,
                        vectors: &ChoicePrices::CAVLC.vectors[0],
                        depth: Depth { steps: 16, fine: [2, 2], part_fine: [2, 2] },
                    },
                    tools: &tools,
                    choices: &ChoicePrices::CAVLC,
                    most_vectors,
                    limits_spread,
                };
                let mut plans = Vec::new();
                planner.plan(&mut Motion::new(&around, 0), std::iter::empty(), &mut plans);
                for plan in &plans {
                    assert!(plan.header.vectors[0] <= most_vectors);
                    let Kind::Inter(Shape::Quarters(splits)) = plan.header.kind else {
                        continue;
                    };
                    let vectors: usize = splits.iter().map(|split| split.vectors()).sum();
                    assert_eq!(plan.header.vectors[0], vectors);
                    split[usize::from(limits_spread)] = split[usize::from(limits_spread)].max(vectors);
                    for (split, (x, y)) in splits.into_iter().zip(QUARTERS) {
                        let mut parts = [(Found { mv: Mv::ZERO, cost: 0, reference: 0 }, Mv::ZERO); 4];
                        for ((dx, dy), part) in split.places().zip(&mut parts) {
                            part.0.mv = plan.moves[0].vectors[(y + dy) * 4 + x + dx];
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
