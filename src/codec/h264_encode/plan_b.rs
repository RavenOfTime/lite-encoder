//! Planning an inter macroblock of a B picture: from which of two lists of
//! reference pictures each part comes, or from both.
//!
//! Both lists are searched for the whole macroblock as in a P picture, see
//! [`super::plan`], and the mean of what they found is a third way. That also
//! tells for each half and quarter which way suits it, and whether the vectors
//! that need no bits at all do.

use super::cost::{sad_quarters, satd, satd_quarters, Block, Fours};
use super::macroblock::{b_halves, ChoicePrices, Kind, Motion, Moves, Shape, Side, Split, B_QUARTERS};
use super::motion::{Found, Part, Survey, COST_SHIFT};
use super::plan::{Plan, Planner, Samples, LEAST_TO_SPLIT, QUARTERS};
use super::planes::{average, Mv};
use crate::codec::h264::inter::Partition;

/// Plans one macroblock from both lists.
pub(super) struct Between<'a> {
    pub(super) sides: [Planner<'a>; 2],
}

/// What moving as the macroblocks around suggest comes to, see
/// [`direct_moves`](super::macroblock::direct_moves).
#[derive(Clone, Copy)]
pub(super) struct Direct<'a> {
    pub(super) moves: &'a [Moves; 2],
    pub(super) prediction: &'a Samples,
}

/// One part of a macroblock: where it comes from in each list, with the vector
/// predicted for it, and which of the two it uses.
#[derive(Clone, Copy)]
struct Way {
    side: Side,
    found: [(Found, Mv); 2],
    /// With everything but the type.
    cost: u32,
}

impl Plan {
    /// Adds a part, given in 4x4 blocks.
    fn take(&mut self, motion: &mut [Motion; 2], place: ((usize, usize), (usize, usize)), way: &Way) {
        for (list, (motion, &(found, predicted))) in motion.iter_mut().zip(&way.found).enumerate() {
            let used = way.side.has(list);
            if used {
                self.push(list, place, Found { cost: 0, ..found }, predicted);
            }
            motion.set(place.0, place.1, used.then_some((found.reference, found.mv)));
        }
        self.cost += way.cost;
    }

    /// Lets a quarter move as those around suggest.
    fn follow(&mut self, motion: &mut [Motion; 2], quarter: usize, direct: &[Moves; 2]) {
        let place = QUARTERS[quarter];
        for (list, motion) in motion.iter_mut().enumerate() {
            let to = direct[list].of(place.1 * 4 + place.0);
            if let Some(to) = to {
                self.moves[list].set(place, (2, 2), to);
                self.header.references[list] = self.moves[list].references;
            }
            motion.set(place, (2, 2), to);
        }
        self.header.direct |= 1 << quarter;
    }
}

/// The quarters in the halves and quarters that a [`Survey`] knows about.
const PARTS: [&[usize]; 8] = [&[0, 1], &[2, 3], &[0, 2], &[1, 3], &[0], &[1], &[2], &[3]];

impl Between<'_> {
    fn choices(&self) -> &ChoicePrices {
        self.sides[0].choices
    }

    fn bits(&self, price: u32) -> u32 {
        self.sides[0].bits(price)
    }

    /// The mean of what two vectors predict for a part.
    #[inline]
    fn mean<const W: usize>(&self, part: Part, found: [Found; 2]) -> [[u8; W]; 16] {
        let mut out = [[0; W]; 16];
        let [first, second] = [0, 1].map(|list| self.sides[list].search_in(found[list].reference));
        first.predicted::<W, _>(part, found[0].mv, |a| {
            second.predicted::<W, _>(part, found[1].mv, |b| {
                for (r, out) in out[..part.height].iter_mut().enumerate() {
                    average(a.row(r), b.row(r), out);
                }
            });
        });
        out
    }

    /// Leaves the ways worth coding in `plans`: moving as those around, one
    /// way for the whole macroblock, and parts where these look better.
    /// `starts` are vectors worth trying, by list.
    pub(super) fn plan(
        &self,
        motion: &mut [Motion; 2],
        starts: [&[Mv]; 2],
        direct: Option<Direct<'_>>,
        plans: &mut Vec<Plan>,
    ) {
        let choices = self.choices();
        let tools = self.sides[0].tools;
        let source = Block::new(self.sides[0].search.source, 16);
        let fours = (tools.shapes != 0).then(|| Fours::new(source));
        let measure = |prediction: &[u8]| match &fours {
            Some(fours) => satd_quarters(fours, Block::new(prediction, 16)),
            None => sad_quarters(source, Block::new(prediction, 16)),
        };
        plans.clear();
        let quarters = direct.map(|direct| measure(&direct.prediction.luma));
        if let (Some(direct), Some(quarters)) = (direct, quarters) {
            let mut plan = Plan::new(Kind::Direct, self.bits(choices.b_types[0]));
            plan.cost += quarters.iter().sum::<u32>() << COST_SHIFT;
            plan.moves = *direct.moves;
            plans.push(plan);
        }

        let survey = |list: usize| self.sides[list].survey(&motion[list], starts[list].iter().copied());
        let surveys = [survey(0), survey(1)];
        let whole = [0, 1].map(|list| (surveys[list].0.whole, surveys[list].1));
        let mean = self.mean::<16>(Part { x: 0, y: 0, height: 16 }, whole.map(|(found, _)| found));
        let mean = measure(mean.as_flattened());
        let telling = [0, 1].map(|list| self.sides[list].telling(whole[list].0, whole[list].1));
        let telling = telling[0] + telling[1];

        // The cheapest way for some quarters, with the vectors found so far.
        let way = |quarters: &[usize], of: &dyn Fn(&Survey) -> Found| {
            let found = [0, 1].map(|list| (of(&surveys[list].0), surveys[list].1));
            let mean = quarters.iter().map(|&quarter| mean[quarter]).sum::<u32>() << COST_SHIFT;
            let costs = [found[0].0.cost, found[1].0.cost, mean + telling];
            (found, costs)
        };
        let (found, costs) = way(&[0, 1, 2, 3], &|survey| survey.whole);
        let typed = |side: Side| costs[side as usize] + self.bits(choices.b_types[1 + side as usize]);
        let side = Side::ALL.into_iter().min_by_key(|&side| typed(side)).expect("three sides");
        let mut plan = Plan::new(Kind::Inter(Shape::Whole), typed(side) - costs[side as usize]);
        plan.take(motion, ((0, 0), (4, 4)), &Way { side, found, cost: costs[side as usize] });
        let least = plans.iter().map(|plan| plan.cost).fold(plan.cost, u32::min);
        plans.push(plan);

        if tools.shapes == 0 || least < self.bits(LEAST_TO_SPLIT) {
            return;
        }
        let parts: [(Side, u32); 8] = std::array::from_fn(|i| {
            let (_, costs) = way(PARTS[i], &|survey| survey.parts[i]);
            let side = Side::ALL.into_iter().min_by_key(|&side| costs[side as usize]).expect("three sides");
            (side, costs[side as usize])
        });
        let [top, bottom, left, right, four @ ..] = parts;
        let halves = |a: (Side, u32), b: (Side, u32), more: usize| {
            a.1 + b.1 + self.bits(choices.b_types[b_halves([a.0, b.0]) as usize + more])
        };
        // Which quarters do best without vectors of their own.
        let mut follows = [false; 4];
        let mut in_quarters = self.bits(choices.b_types[B_QUARTERS as usize]);
        for (i, (side, cost)) in four.into_iter().enumerate() {
            let own = cost + self.bits(choices.b_quarters[1 + side as usize]);
            let free = quarters.map(|quarters| (quarters[i] << COST_SHIFT) + self.bits(choices.b_quarters[0]));
            follows[i] = free.is_some_and(|free| free <= own);
            in_quarters += free.map_or(own, |free| free.min(own));
        }
        let mut shapes = [
            (halves(top, bottom, 0), Shape::Rows),
            (halves(left, right, 1), Shape::Columns),
            (in_quarters, Shape::Quarters([Split::Whole; 4])),
        ];
        shapes.sort_by_key(|&(cost, _)| cost);
        for (cost, shape) in shapes.into_iter().take(tools.shapes) {
            if f64::from(cost) > f64::from(least) * tools.split_margin {
                break;
            }
            let is_split = shape != Shape::Rows && shape != Shape::Columns;
            if is_split && follows == [true; 4] {
                // That is what the first plan does.
                continue;
            }
            motion.iter_mut().for_each(Motion::clear);
            let starts = |i: usize| ([0, 1].map(|list| surveys[list].0.parts[i]), parts[i].0);
            let mut plan = Plan::new(Kind::Inter(shape), 0);
            match shape {
                Shape::Rows => {
                    let halves = [(0, Partition::Top16x8), (2, Partition::Bottom16x8)];
                    for (i, (y, partition)) in halves.into_iter().enumerate() {
                        let way = self.part::<16>(motion, (0, y), 8, partition, starts(i));
                        plan.take(motion, ((0, y), (4, 2)), &way);
                    }
                }
                Shape::Columns => {
                    let halves = [(0, Partition::Left8x16), (2, Partition::Right8x16)];
                    for (i, (x, partition)) in halves.into_iter().enumerate() {
                        let way = self.part::<8>(motion, (x, 0), 16, partition, starts(2 + i));
                        plan.take(motion, ((x, 0), (2, 4)), &way);
                    }
                }
                _ => {
                    for (i, place) in QUARTERS.into_iter().enumerate() {
                        match (direct, quarters) {
                            (Some(direct), Some(quarters)) if follows[i] => {
                                plan.follow(motion, i, direct.moves);
                                plan.cost += quarters[i] << COST_SHIFT;
                            }
                            _ => {
                                let way = self.part::<8>(motion, place, 8, Partition::Other, starts(4 + i));
                                plan.take(motion, (place, (2, 2)), &way);
                            }
                        }
                        let kind = plan.header.b_quarter_type(i);
                        plan.cost += self.bits(choices.b_quarters[kind as usize]);
                    }
                }
            }
            plan.cost += self.bits(choices.b_types[plan.header.b_type() as usize]);
            plans.push(plan);
        }
    }

    /// Finds the vectors of a part `W` samples wide, given in 4x4 blocks, that
    /// probably comes from this side.
    fn part<const W: usize>(
        &self,
        motion: &[Motion; 2],
        (x, y): (usize, usize),
        height: usize,
        partition: Partition,
        (starts, likely): ([Found; 2], Side),
    ) -> Way {
        let found = [0, 1].map(|list| match likely.has(list) {
            true => self.sides[list]
                .refine::<W>(&motion[list], (x, y), height, partition, starts[list], std::iter::empty()),
            false => (Found { cost: u32::MAX, ..starts[list] }, Mv::ZERO),
        });
        let mut costs = [found[0].0.cost, found[1].0.cost, u32::MAX];
        if likely == Side::Both {
            let part = Part { x: x * 4, y: y * 4, height };
            let mean = self.mean::<W>(part, found.map(|(found, _)| found));
            let source = Block::new(self.sides[0].search.source, 16).at(part.x, part.y);
            let telling = |list: usize| self.sides[list].telling(found[list].0, found[list].1);
            let left = satd::<W>(source, Block::new(mean.as_flattened(), W), height);
            costs[2] = (left << COST_SHIFT) + telling(0) + telling(1);
        }
        let side = Side::ALL.into_iter().min_by_key(|&side| costs[side as usize]).expect("three sides");
        Way { side, found, cost: costs[side as usize] }
    }
}
