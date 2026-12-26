//! Motion search: where in the reference picture a block came from.
//!
//! The search starts from vectors that are likely by themselves, those of the
//! neighbours and of the same place in the picture before. From the best of
//! them it walks downhill over whole samples in a hexagon pattern (Zhu, Lin
//! and Chau, 2002), and then over half and quarter samples in a small
//! diamond. Every candidate pays for the bits its vector takes.

use super::arith::BIT;
use super::cost::{sad, sad_of_mean_up_to, sad_quarters, sad_up_to, satd, satd_quarters, Block, Fours};
use super::macroblock::VectorPrices;
use super::planes::{lowest_reach, Lens, Mv, Reference, REACH};

/// Costs count in this many parts of one unit of absolute difference, so that
/// the price of a bit can be a fraction.
pub(super) const COST_SHIFT: u32 = 6;

/// The vectors a macroblock may use.
#[derive(Debug, Clone, Copy)]
pub(super) struct Limits {
    pub(super) min: Mv,
    pub(super) max: Mv,
}

impl Limits {
    /// The limits for the macroblock at (`x`, `y`) in luma samples: so far
    /// outside the picture as the reference has samples, no further than the
    /// level allows, and downwards no further than [`lowest_reach`]. Spec A.3.1 gives -2048 to 2047.75 for the horizontal
    /// range of every level.
    pub(super) fn new(reference: &Reference, (x, y): (i32, i32), vertical_range: i32) -> Self {
        let span = |at: i32, size: usize, range: i32| {
            let least = (-at - REACH).max(-range);
            let most = (size as i32 - 16 - at + REACH).min(range - 1);
            (4 * least, 4 * most)
        };
        let (left, right) = span(x, reference.width, 2048);
        let (up, down) = span(y, reference.height, vertical_range);
        let down = down.min(4 * lowest_reach(reference.height) as i32);
        Limits { min: Mv::new(left, up), max: Mv::new(right, down) }
    }

    #[inline(always)]
    pub(super) fn contains(&self, mv: Mv) -> bool {
        (self.min.x..=self.max.x).contains(&mv.x) && (self.min.y..=self.max.y).contains(&mv.y)
    }

    #[inline(always)]
    fn clamp(&self, mv: Mv) -> Mv {
        Mv { x: mv.x.clamp(self.min.x, self.max.x), y: mv.y.clamp(self.min.y, self.max.y) }
    }
}

/// How much work a search does.
#[derive(Debug, Clone, Copy)]
pub(super) struct Depth {
    /// Steps of the hexagon.
    pub(super) steps: u32,
    /// Steps of the diamond over half and then over quarter samples.
    pub(super) fine: [u32; 2],
    /// The same for a part, which starts from what the search for the whole
    /// macroblock found.
    pub(super) part_fine: [u32; 2],
}

/// A vector and what it costs, difference and bits together.
#[derive(Debug, Clone, Copy)]
pub(super) struct Found {
    pub(super) mv: Mv,
    pub(super) cost: u32,
    /// The place in the list of the picture it leads to.
    pub(super) reference: i8,
}

/// A block of the macroblock, in luma samples.
#[derive(Debug, Clone, Copy)]
pub(super) struct Part {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) height: usize,
}

/// The search for one macroblock.
#[derive(Clone, Copy)]
pub(super) struct Search<'a> {
    pub(super) reference: Lens<'a>,
    /// Its place in the list.
    pub(super) index: i8,
    pub(super) source: &'a [u8; 256],
    /// Where the macroblock is, in luma samples.
    pub(super) origin: (i32, i32),
    pub(super) limits: Limits,
    /// The price of a bit, in parts of a unit of absolute difference.
    pub(super) price: u32,
    /// What vectors take, given the predicted one.
    pub(super) vectors: &'a VectorPrices,
    pub(super) depth: Depth,
}

/// What searching for the whole macroblock found out, about its parts too.
///
/// The difference of the whole is the sum over its four quarters. Keeping
/// those apart costs nothing and tells, for each vector tried, how well it
/// would do for every half and quarter.
#[derive(Debug, Clone, Copy)]
pub(super) struct Survey {
    pub(super) whole: Found,
    /// Upper, lower, left and right half, then the quarters.
    pub(super) parts: [Found; 8],
}

impl Survey {
    fn new(mv: Mv, reference: i8) -> Self {
        let nothing = Found { mv, cost: u32::MAX, reference };
        Survey { whole: nothing, parts: [nothing; 8] }
    }

    /// Takes over what is better in another one, for the whole and for each
    /// part.
    pub(super) fn merge(&mut self, other: &Survey) {
        let ours = std::iter::once(&mut self.whole).chain(&mut self.parts);
        for (ours, theirs) in ours.zip(std::iter::once(&other.whole).chain(&other.parts)) {
            if theirs.cost < ours.cost {
                *ours = *theirs;
            }
        }
    }

    /// Adds what it costs to say which picture it is about.
    pub(super) fn charge(&mut self, cost: u32) {
        for found in std::iter::once(&mut self.whole).chain(&mut self.parts) {
            found.cost = found.cost.saturating_add(cost);
        }
    }

    /// Takes in one vector: the difference of each quarter, and the price of
    /// its bits. Returns whether it is the best for the whole so far.
    #[inline(always)]
    fn add(&mut self, mv: Mv, quarters: [u32; 4], bits: u32) -> bool {
        let [a, b, c, d] = quarters.map(|difference| difference << COST_SHIFT);
        let sums = [a + b, c + d, a + c, b + d, a, b, c, d];
        for (part, sum) in self.parts.iter_mut().zip(sums) {
            if sum + bits < part.cost {
                *part = Found { mv, cost: sum + bits, ..*part };
            }
        }
        self.add_whole(mv, sums[0] + sums[1] + bits)
    }

    /// The same without looking at the parts.
    #[inline(always)]
    fn add_whole(&mut self, mv: Mv, cost: u32) -> bool {
        let better = cost < self.whole.cost;
        if better {
            self.whole = Found { mv, cost, ..self.whole };
        }
        better
    }
}

impl Search<'_> {
    #[inline(always)]
    fn part_source(&self, part: Part) -> Block<'_> {
        Block::new(self.source, 16).at(part.x, part.y)
    }

    /// What it costs to write a vector.
    #[inline(always)]
    pub(super) fn bits(&self, mv: Mv, predicted: Mv) -> u32 {
        let difference = |a: i16, b: i16| i32::from(a) - i32::from(b);
        self.worth(self.vectors.of(difference(mv.x, predicted.x), difference(mv.y, predicted.y)))
    }

    /// Bits, given in parts of [`BIT`], as parts of a unit of absolute
    /// difference.
    #[inline(always)]
    pub(super) fn worth(&self, bits: u32) -> u32 {
        (self.price * bits) / BIT
    }

    /// Calls `with` with the prediction for any vector, `W` wide.
    #[inline(always)]
    pub(super) fn predicted<const W: usize, R>(&self, part: Part, mv: Mv, with: impl FnOnce(Block<'_>) -> R) -> R {
        let (x, y) = (self.origin.0 + part.x as i32, self.origin.1 + part.y as i32);
        self.reference.luma::<W, R>((x, y), mv, part.height, with)
    }

    /// Transformed difference of a block `W` wide, and the bits of the vector.
    #[inline]
    fn fine<const W: usize>(&self, part: Part, mv: Mv, predicted: Mv) -> u32 {
        let source = self.part_source(part);
        let difference = self.predicted::<W, _>(part, mv, |block| satd::<W>(source, block, part.height));
        (difference << COST_SHIFT) + self.bits(mv, predicted)
    }

    /// Searches for the whole macroblock. `starts` are the places to try
    /// first, besides the predicted vector itself.
    pub(super) fn survey(&self, predicted: Mv, starts: impl Iterator<Item = Mv>) -> Survey {
        let mut rough = Rough { search: self, predicted, survey: Survey::new(predicted, self.index) };
        self.walk_whole(predicted, starts, &mut rough);
        let rough = rough.survey;

        // From here on the transformed difference decides, which tells more
        // about the bits of the residual.
        let source = Fours::new(Block::new(self.source, 16));
        let survey = Survey::new(rough.whole.mv, self.index);
        let mut fine = Fine { search: self, source, predicted, survey };
        fine.look(rough.whole.mv);
        self.walk_between(predicted, &mut fine);
        let mut survey = fine.survey;

        // A part may have gone another way than the whole. Its own best place
        // has only been compared by plain differences yet.
        let centre = rough.whole.mv;
        for (i, (part, found)) in rough.parts.into_iter().zip(&mut survey.parts).enumerate() {
            if part.mv != centre {
                let (x, y, height) = match i {
                    0 | 1 => (0, 8 * i, 8),
                    2 | 3 => (8 * (i - 2), 0, 16),
                    _ => (i % 2 * 8, (i - 4) / 2 * 8, 8),
                };
                let block = Part { x, y, height };
                let cost = match i {
                    0 | 1 => self.fine::<16>(block, part.mv, predicted),
                    _ => self.fine::<8>(block, part.mv, predicted),
                };
                if cost < found.cost {
                    *found = Found { mv: part.mv, cost, ..part };
                }
            }
        }
        survey
    }

    /// Searches for the whole macroblock by plain differences only, which is a
    /// good deal quicker, and leaves its parts alone.
    pub(super) fn glance(&self, predicted: Mv, starts: impl Iterator<Item = Mv>) -> Survey {
        let best = Found { mv: predicted, cost: u32::MAX, reference: self.index };
        let mut plain = Plain { search: self, predicted, best };
        self.walk_whole(predicted, starts, &mut plain);
        self.walk_between(predicted, &mut plain);
        Survey { whole: plain.best, ..Survey::new(plain.best.mv, self.index) }
    }

    /// The search over whole samples: tries the places to start from, and
    /// then goes on from the best one.
    #[inline(always)]
    fn walk_whole(&self, predicted: Mv, starts: impl Iterator<Item = Mv>, to: &mut impl Look) {
        let first = rounded(self.limits.clamp(predicted));
        let mut seen = Seen::around(first);
        to.look_whole(first);
        for start in starts {
            let mv = rounded(self.limits.clamp(start));
            if seen.is_new(mv) {
                to.look_whole(mv);
            }
        }
        self.hexagon(&mut seen, to);
    }

    /// The search between the samples, from the best whole one on.
    #[inline(always)]
    fn walk_between(&self, predicted: Mv, to: &mut impl Look) {
        let [half, quarter] = self.depth.fine;
        self.diamond(2, half, to);
        // The predicted vector is the cheapest of all to write, and often
        // lies between the places tried so far.
        if self.limits.contains(predicted) && predicted != to.best() {
            to.look(predicted);
        }
        self.diamond(1, quarter, to);
    }

    /// Finds the vector of a part, given its real predicted vector and a few
    /// places to start from.
    pub(super) fn refine<const W: usize>(
        &self,
        part: Part,
        predicted: Mv,
        starts: impl Iterator<Item = Mv>,
    ) -> Found {
        let mv = self.limits.clamp(predicted);
        let best = Found { mv, cost: self.fine::<W>(part, mv, predicted), reference: self.index };
        let mut refine = Refine::<W> { search: self, part, predicted, best };
        let mut last = mv;
        for start in starts {
            let mv = self.limits.clamp(start);
            if mv != last && mv != refine.best.mv {
                last = mv;
                refine.look(mv);
            }
        }
        for (step, steps) in [2, 1].into_iter().zip(self.depth.part_fine) {
            self.diamond(step, steps, &mut refine);
        }
        refine.best
    }

    /// Walks over whole samples until no point of the hexagon is better, then
    /// looks at the eight samples around the place it reached.
    #[inline(always)]
    fn hexagon(&self, seen: &mut Seen, to: &mut impl Look) {
        /// In order around the hexagon, so that after a step only the three
        /// points on the side it went to are new.
        const POINTS: [(i16, i16); 6] = [(-8, 0), (-4, -8), (4, -8), (8, 0), (4, 8), (-4, 8)];
        let mut towards = None;
        for _ in 0..self.depth.steps {
            let centre = to.best();
            let mut next = None;
            let (from, points) = towards.map_or((0, 6), |side: usize| (side + 5, 3));
            for point in from..from + points {
                let (dx, dy) = POINTS[point % 6];
                let mv = Mv { x: centre.x + dx, y: centre.y + dy };
                if self.limits.contains(mv) && seen.is_new(mv) && to.look_whole(mv) {
                    next = Some(point % 6);
                }
            }
            if next.is_none() {
                break;
            }
            towards = next;
        }
        const AROUND: [(i16, i16); 8] =
            [(0, -4), (-4, 0), (4, 0), (0, 4), (-4, -4), (4, -4), (-4, 4), (4, 4)];
        let centre = to.best();
        for (dx, dy) in AROUND {
            let mv = Mv { x: centre.x + dx, y: centre.y + dy };
            if self.limits.contains(mv) && seen.is_new(mv) {
                to.look_whole(mv);
            }
        }
    }

    /// Walks in steps of `step` quarter samples to the best of the four
    /// points around, until none is better.
    #[inline(always)]
    fn diamond(&self, step: i16, steps: u32, to: &mut impl Look) {
        let mut came_from = (0, 0);
        for _ in 0..steps {
            let centre = to.best();
            let mut back = None;
            for (dx, dy) in [(0, -step), (0, step), (-step, 0), (step, 0)] {
                let mv = Mv { x: centre.x + dx, y: centre.y + dy };
                if (dx, dy) != came_from && self.limits.contains(mv) && to.look(mv) {
                    back = Some((-dx, -dy));
                }
            }
            let Some(back) = back else { break };
            came_from = back;
        }
    }
}

/// Compares vectors during a search.
trait Look {
    /// Whether this vector is better than all before.
    fn look(&mut self, mv: Mv) -> bool;
    /// The same for a whole-sample vector.
    fn look_whole(&mut self, mv: Mv) -> bool {
        self.look(mv)
    }
    /// The best one so far.
    fn best(&self) -> Mv;
}

/// The whole-sample vectors that a search has tried. Many of the places it
/// starts from are the same, or next to each other.
struct Seen {
    /// The corner of a square of 32 by 32 vectors.
    from: (i32, i32),
    /// One bit for each of them.
    rows: [u32; 32],
}

impl Seen {
    /// Knows only this one, which is in the middle of the square.
    #[inline(always)]
    fn around(first: Mv) -> Self {
        let mut rows = [0; 32];
        rows[16] = 1 << 16;
        Seen { from: (i32::from(first.x) - 4 * 16, i32::from(first.y) - 4 * 16), rows }
    }

    /// Notes a vector, and says whether it was not there yet. All those
    /// outside the square are called new, which does no harm.
    #[inline(always)]
    fn is_new(&mut self, mv: Mv) -> bool {
        let (x, y) = ((i32::from(mv.x) - self.from.0) as u32 / 4, (i32::from(mv.y) - self.from.1) as u32 / 4);
        let Some(row) = self.rows.get_mut(y as usize).filter(|_| x < 32) else { return true };
        let is_new = *row >> x & 1 == 0;
        *row |= 1 << x;
        is_new
    }
}

/// Compares by plain differences of the whole macroblock.
struct Plain<'a> {
    search: &'a Search<'a>,
    predicted: Mv,
    best: Found,
}

impl Plain<'_> {
    /// Compares a vector, given what its bits cost and how to get the
    /// difference if it is not above some number.
    #[inline(always)]
    fn weigh(&mut self, mv: Mv, difference: impl FnOnce(&Search<'_>, u32) -> u32) -> bool {
        let bits = self.search.bits(mv, self.predicted);
        let Some(room) = self.best.cost.checked_sub(bits + 1) else { return false };
        // With a larger difference it would not be better.
        let most = room >> COST_SHIFT;
        let difference = match self.search.reference.weights.luma {
            None => difference(self.search, most),
            Some(_) => self.search.weighted(mv),
        };
        let better = difference <= most;
        if better {
            self.best = Found { mv, cost: (difference << COST_SHIFT) + bits, ..self.best };
        }
        better
    }
}

impl Look for Plain<'_> {
    #[inline(always)]
    fn look(&mut self, mv: Mv) -> bool {
        self.weigh(mv, |search, most| {
            match search.reference.picture.luma(search.origin.0, search.origin.1, mv) {
                (whole, None) => sad_up_to(search.source, whole, most),
                (first, Some(second)) => sad_of_mean_up_to(search.source, first, second, most),
            }
        })
    }

    #[inline(always)]
    fn look_whole(&mut self, mv: Mv) -> bool {
        self.weigh(mv, |search, most| {
            let (x, y) = (i32::from(mv.x) >> 2, i32::from(mv.y) >> 2);
            let block = search.reference.picture.whole(search.origin.0 + x, search.origin.1 + y);
            sad_up_to(search.source, block, most)
        })
    }

    #[inline(always)]
    fn best(&self) -> Mv {
        self.best.mv
    }
}

impl Search<'_> {
    /// The plain difference when the reference is made brighter or darker.
    #[inline(never)]
    fn weighted(&self, mv: Mv) -> u32 {
        self.predicted::<16, _>(WHOLE, mv, |block| sad::<16>(Block::new(self.source, 16), block, 16))
    }
}

/// The first part of [`Search::survey`]: compares by the plain differences of
/// the four quarters.
struct Rough<'a> {
    search: &'a Search<'a>,
    predicted: Mv,
    survey: Survey,
}

impl Look for Rough<'_> {
    #[inline(always)]
    fn look(&mut self, mv: Mv) -> bool {
        let search = self.search;
        let source = Block::new(search.source, 16);
        let (x, y) = (search.origin.0 + (i32::from(mv.x) >> 2), search.origin.1 + (i32::from(mv.y) >> 2));
        let quarters = search.reference.whole(x, y, |block| sad_quarters(source, block));
        self.survey.add(mv, quarters, search.bits(mv, self.predicted))
    }

    #[inline(always)]
    fn best(&self) -> Mv {
        self.survey.whole.mv
    }
}

/// The second part: compares by their transformed differences.
struct Fine<'a> {
    search: &'a Search<'a>,
    source: Fours,
    predicted: Mv,
    survey: Survey,
}

impl Look for Fine<'_> {
    #[inline]
    fn look(&mut self, mv: Mv) -> bool {
        let search = self.search;
        let quarters = search.predicted::<16, _>(WHOLE, mv, |block| satd_quarters(&self.source, block));
        self.survey.add(mv, quarters, search.bits(mv, self.predicted))
    }

    fn best(&self) -> Mv {
        self.survey.whole.mv
    }
}

/// See [`Search::refine`].
struct Refine<'a, const W: usize> {
    search: &'a Search<'a>,
    part: Part,
    predicted: Mv,
    best: Found,
}

impl<const W: usize> Look for Refine<'_, W> {
    fn look(&mut self, mv: Mv) -> bool {
        let cost = self.search.fine::<W>(self.part, mv, self.predicted);
        let better = cost < self.best.cost;
        if better {
            self.best = Found { mv, cost, ..self.best };
        }
        better
    }

    fn best(&self) -> Mv {
        self.best.mv
    }
}

const WHOLE: Part = Part { x: 0, y: 0, height: 16 };

/// The nearest whole-sample vector.
#[inline(always)]
fn rounded(mv: Mv) -> Mv {
    Mv { x: (mv.x + 2) & !3, y: (mv.y + 2) & !3 }
}

#[cfg(test)]
mod tests {
    use super::super::macroblock::ChoicePrices;
    use super::super::planes::Canvas;
    use super::*;

    /// A picture of smooth waves, 96 samples wide and high, and one
    /// macroblock from the middle of it moved by `mv`.
    fn moved(mv: Mv) -> (Reference, [u8; 256]) {
        let mut canvas = Canvas::new(6, 6);
        let luma = &mut canvas.picture.luma;
        for y in 0..96 {
            for x in 0..96 {
                let (u, v) = (f64::from(x), f64::from(y));
                let value = 128.0 + 50.0 * (u * 0.19 + v * 0.05).sin() + 50.0 * (v * 0.23).cos();
                let at = luma.offset(x, y);
                luma.samples[at] = value as u8;
            }
        }
        let reference = canvas.reference();
        let mut source = [0; 256];
        reference.plain().predict_luma::<16>((32, 32), mv, 16, &mut source, 16);
        (reference, source)
    }

    fn search<'a>(reference: &'a Reference, source: &'a [u8; 256]) -> Search<'a> {
        Search {
            reference: reference.plain(),
            index: 0,
            source,
            origin: (32, 32),
            limits: Limits::new(reference, (32, 32), 128),
            price: 4 << COST_SHIFT,
            vectors: &ChoicePrices::CAVLC.vectors[0],
            depth: Depth { steps: 16, fine: [2, 2], part_fine: [2, 4] },
        }
    }

    #[test]
    fn a_moved_block_is_found_to_the_quarter_sample() {
        for (x, y) in [(0, 0), (12, -8), (-23, 17), (6, 31), (-40, -3)] {
            let mv = Mv::new(x, y);
            let (reference, source) = moved(mv);
            let search = search(&reference, &source);
            let survey = search.survey(Mv::ZERO, std::iter::empty());
            // Nothing but the bits of the vector is left.
            let bits = search.bits(mv, Mv::ZERO);
            assert_eq!((survey.whole.mv, survey.whole.cost), (mv, bits));
            assert_eq!(search.glance(Mv::ZERO, std::iter::empty()).whole.mv, mv);
            // Its parts went the same way.
            for part in survey.parts {
                assert_eq!((part.mv, part.cost), (mv, bits));
            }
            let part = Part { x: 8, y: 0, height: 16 };
            let near = Mv::new(x + 3, y - 2);
            let found = search.refine::<8>(part, Mv::ZERO, std::iter::once(near));
            assert_eq!((found.mv, found.cost), (mv, bits));
        }
    }

    /// Wherever a search starts, and however much better it would be further
    /// on, it stays where the reference has samples.
    #[test]
    fn no_vector_leaves_the_limits() {
        let mut canvas = Canvas::new(2, 2);
        let luma = &mut canvas.picture.luma;
        for y in 0..32 {
            for x in 0..32 {
                let at = luma.offset(x, y);
                luma.samples[at] = (4 * x + 3 * y) as u8;
            }
        }
        let reference = canvas.reference();
        for (level, source) in [(0, [0; 256]), (0, [255; 256]), (1, [128; 256])] {
            for origin in [(0, 0), (16, 0), (0, 16), (16, 16)] {
                let limits = Limits::new(&reference, origin, [128, 8][level]);
                let search = Search { origin, limits, ..search(&reference, &source) };
                for start in [Mv::new(-32_768, 32_767), Mv::new(32_767, -32_768), Mv::ZERO] {
                    let survey = search.survey(start, [start, Mv::new(5, 5)].into_iter());
                    let glance = search.glance(start, std::iter::once(start));
                    assert!(limits.contains(survey.whole.mv) && limits.contains(glance.whole.mv));
                    assert!(survey.parts.iter().all(|part| limits.contains(part.mv)));
                    let part = Part { x: 8, y: 8, height: 8 };
                    let found = search.refine::<8>(part, start, std::iter::once(start));
                    assert!(limits.contains(found.mv));
                }
            }
        }
        // The level's range is the narrower one where it applies.
        let limits = Limits::new(&reference, (0, 0), 8);
        assert_eq!((limits.min.y, limits.max.y), (-32, 28));
    }
}
