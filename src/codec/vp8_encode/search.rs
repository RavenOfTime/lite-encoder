//! Looking for the place in another picture that a macroblock came from.
//!
//! The search begins at places that are likely: where the macroblocks around came
//! from, and a rough look at the whole picture. From the best of them it walks to
//! better ones next to it, first in whole samples, then in halves and quarters.
//! There halves are worked out as a decoder does it, and quarters are taken to be
//! the mean of what is next to them, which is close to what the filters make of them.
//!
//! Between samples a vector is always tried for the whole macroblock, and a
//! [`Ledger`] keeps what each of its 4x4 blocks thinks of it. So it is known for
//! every way to divide the macroblock which of the vectors suits which part.

use super::interp::{predict, Surroundings};
use super::places::Prices;
use super::vectors::Bounds;
use crate::codec::encode_common::cost::{sad_quarters, sad_up_to, satd_of_blocks, Block};
use crate::codec::encode_common::plane::{Mv, Picture};

/// How long to look.
#[derive(Clone, Copy, Debug)]
pub struct Reach {
    /// Steps over whole samples.
    pub steps: usize,
    /// Steps of the quarters of a macroblock together.
    pub part_steps: usize,
    /// A quarter of a macroblock is only looked at in fractions if a vector of its own
    /// leaves at most this part of the error.
    pub part_gain: f32,
    /// Look at all places around in halves and quarters, not only at the likely ones.
    pub thorough: bool,
}

/// A place in quarters of a sample, and how bad it is there.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub mv: Mv,
    pub cost: f32,
}

/// The samples of a macroblock in two orders.
pub struct Wanted {
    samples: [u8; 256],
    blocks: Blocks,
}

/// Rows 0 to 3 of sixteen blocks of 4x4 samples.
pub type Blocks = [[[u8; 4]; 16]; 4];

fn in_blocks(samples: &[u8; 256]) -> Blocks {
    let mut blocks = Blocks::default();
    for (y, line) in samples.as_chunks::<16>().0.iter().enumerate() {
        blocks[y % 4].as_chunks_mut::<4>().0[y / 4] = *line.as_chunks().0.first_chunk().expect("four of four");
    }
    blocks
}

impl Wanted {
    pub fn new(samples: &[u8; 256]) -> Self {
        Wanted { samples: *samples, blocks: in_blocks(samples) }
    }
}

/// Numbers for all parts of a macroblock: 16 blocks, then the four quarters, the upper
/// and the lower half, and the left and the right one. There are some more, so that
/// they fill registers.
pub type ByPart = [u16; 32];

/// The sums of absolute transformed differences in all parts, given those of the
/// blocks.
fn by_part(blocks: &[u32; 16]) -> ByPart {
    let mut all = [0; 32];
    all.iter_mut().zip(blocks).for_each(|(sum, &block)| *sum = block as u16);
    for (quarter, first) in [0, 2, 8, 10].into_iter().enumerate() {
        all[16 + quarter] = all[first] + all[first + 1] + all[first + 4] + all[first + 5];
    }
    let [a, b, c, d] = [16, 17, 18, 19].map(|i| all[i]);
    all[20..24].copy_from_slice(&[a + b, c + d, a + c, b + d]);
    all
}

/// The vectors that were tried, and what they leave in each part.
#[derive(Default)]
pub struct Ledger {
    pub vectors: Vec<Mv>,
    /// The same as single numbers, which are looked through faster.
    keys: Vec<u32>,
    pub errors: Vec<ByPart>,
    /// The samples of the one that was tried last.
    samples: Blocks,
    /// The last place that was looked at in fractions, and what is there.
    centre: Option<(i32, i32)>,
    surroundings: Option<Box<Surroundings>>,
}

impl Ledger {
    pub fn clear(&mut self) {
        self.vectors.clear();
        self.keys.clear();
        self.errors.clear();
        self.centre = None;
    }

    fn find(&self, mv: Mv) -> Option<usize> {
        let key = key(mv);
        self.keys.iter().position(|&other| other == key)
    }
}

fn key(mv: Mv) -> u32 {
    u32::from(mv.x as u16) << 16 | u32::from(mv.y as u16)
}

/// The error of the whole macroblock.
fn whole(errors: &ByPart) -> f32 {
    f32::from(errors[20]) + f32::from(errors[21])
}

/// How many samples away there is another look if nothing good is near.
const FAR: [i32; 3] = [8, 16, 32];

/// What is looked for, and where.
pub struct Search<'a> {
    pub wanted: &'a Wanted,
    /// Where it is in the picture, in samples.
    pub at: (i32, i32),
    pub reference: &'a Picture,
    /// The vector that a new one is told from.
    pub best: Mv,
    pub prices: &'a Prices,
    /// What a 256th of a bit is worth in absolute errors.
    pub worth: f32,
    pub bounds: Bounds,
}

impl Search<'_> {
    pub fn price(&self, mv: Mv) -> f32 {
        self.worth * self.prices.vector(mv, self.best) as f32
    }

    fn there(&self, (x, y): (i32, i32)) -> Block<'_> {
        self.reference.luma.block(self.at.0 + x, self.at.1 + y)
    }

    /// The cost at a whole sample, or something above `most`.
    fn whole(&self, place: (i32, i32), most: f32) -> f32 {
        let price = self.price(Mv::new(4 * place.0, 4 * place.1));
        if price >= most {
            return price;
        }
        price + sad_up_to(&self.wanted.samples, self.there(place), (most - price) as u32) as f32
    }

    /// The nearest whole sample that a vector may go to.
    fn round(&self, mv: Mv) -> (i32, i32) {
        let Bounds { from, to } = self.bounds;
        let near = |v: i16, from: i32, to: i32| ((i32::from(v) + 2) >> 2).clamp(from >> 2, to >> 2);
        (near(mv.x, from.0, to.0), near(mv.y, from.1, to.1))
    }

    fn is_allowed(&self, (x, y): (i32, i32)) -> bool {
        self.bounds.has((4 * x, 4 * y))
    }

    /// The best one of these places, in whole samples.
    pub fn begin(&self, starts: &[Mv]) -> Found {
        let mut at = self.round(self.best);
        let mut cost = self.whole(at, f32::INFINITY);
        let mut seen = [at; 12];
        let mut count = 1;
        for start in starts.iter().map(|&mv| self.round(mv)) {
            if seen[..count].contains(&start) {
                continue;
            }
            if count < seen.len() {
                seen[count] = start;
                count += 1;
            }
            let there = self.whole(start, cost);
            if there < cost {
                (at, cost) = (start, there);
            }
        }
        Found { mv: Mv::new(4 * at.0, 4 * at.1), cost }
    }

    /// Goes from a whole sample to better ones next to it.
    pub fn walk(&self, Found { mv, mut cost }: Found, reach: Reach) -> Found {
        let mut at = (i32::from(mv.x >> 2), i32::from(mv.y >> 2));
        // Around a hexagon first, which has the same distance to all its corners and
        // needs only three new ones after a step (C. Zhu, X. Lin and L.-P. Chau,
        // "Hexagon-based search pattern for fast block motion estimation", 2002).
        const HEXAGON: [(i32, i32); 6] = [(2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2)];
        let mut last = None;
        for _ in 0..reach.steps {
            let corners = match last {
                None => 0..6,
                Some(last) => last + 5..last + 8,
            };
            let mut next = None;
            for i in corners {
                let (dx, dy) = HEXAGON[i % 6];
                let there = (at.0 + dx, at.1 + dy);
                if self.is_allowed(there) {
                    let new = self.whole(there, cost);
                    if new < cost {
                        (cost, next) = (new, Some((i % 6, there)));
                    }
                }
            }
            let Some((i, there)) = next else { break };
            (at, last) = (there, Some(i));
        }
        const SQUARE: [(i32, i32); 8] = [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
        let middle = at;
        for (dx, dy) in SQUARE.into_iter().take(if reach.thorough { 8 } else { 4 }) {
            let there = (middle.0 + dx, middle.1 + dy);
            if self.is_allowed(there) {
                let new = self.whole(there, cost);
                if new < cost {
                    (at, cost) = (there, new);
                }
            }
        }
        Found { mv: Mv::new(4 * at.0, 4 * at.1), cost }
    }

    /// Looks further away than a walk from place to place would get to, for patterns
    /// that come again and things that moved far.
    pub fn look_far(&self, from: Found, reach: Reach) -> Found {
        const AROUND: [(i32, i32); 8] = [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
        let middle = (i32::from(from.mv.x >> 2), i32::from(from.mv.y >> 2));
        let mut found = from;
        for distance in FAR {
            for (dx, dy) in AROUND {
                let there = (middle.0 + distance * dx, middle.1 + distance * dy);
                if self.is_allowed(there) {
                    let cost = self.whole(there, found.cost);
                    if cost < found.cost {
                        found = Found { mv: Mv::new(4 * there.0, 4 * there.1), cost };
                    }
                }
            }
        }
        if found.mv == from.mv { from } else { self.walk(found, reach) }
    }

    /// Tries a vector on all parts, unless that has been done. Returns where it is in
    /// the ledger.
    pub fn try_out(&self, ledger: &mut Ledger, mv: Mv) -> usize {
        if let Some(i) = ledger.find(mv) {
            return i;
        }
        let (x, y) = (i32::from(mv.x), i32::from(mv.y));
        let near = ledger.centre.map(|(cx, cy)| (x - cx, y - cy)).filter(|(dx, dy)| dx.abs().max(dy.abs()) < 4);
        match (&ledger.surroundings, near) {
            (Some(surroundings), Some(near)) => surroundings.between(near, &mut ledger.samples),
            _ => {
                let mut samples = [0; 256];
                let place = (8 * self.at.0 + 2 * x, 8 * self.at.1 + 2 * y);
                predict::<16>(&mut samples, 16, &self.reference.luma, place, 16);
                ledger.samples = in_blocks(&samples);
            }
        }
        ledger.vectors.push(mv);
        ledger.keys.push(key(mv));
        ledger.errors.push(by_part(&satd_of_blocks(self.wanted.blocks.each_ref(), ledger.samples.each_ref())));
        ledger.vectors.len() - 1
    }

    /// The error with a vector, without what it takes to say it.
    pub fn error(&self, ledger: &mut Ledger, mv: Mv) -> f32 {
        let i = self.try_out(ledger, mv);
        whole(&ledger.errors[i])
    }

    /// From a whole sample to a fraction, by a measure that takes the errors of all
    /// parts.
    fn refine_by(&self, ledger: &mut Ledger, mv: Mv, reach: Reach, measure: impl Fn(&ByPart) -> f32) -> Found {
        let centre = (i32::from(mv.x), i32::from(mv.y));
        if ledger.centre != Some(centre) {
            ledger.centre = Some(centre);
            let place = (self.at.0 + (centre.0 >> 2), self.at.1 + (centre.1 >> 2));
            ledger.surroundings.get_or_insert_with(Surroundings::new).fill(&self.reference.luma, place);
        }
        let mut try_out = |(x, y): (i32, i32)| {
            if !self.bounds.has((x, y)) {
                return f32::INFINITY;
            }
            let mv = Mv::new(x, y);
            let i = self.try_out(ledger, mv);
            self.price(mv) + measure(&ledger.errors[i])
        };
        let mut at = (i32::from(mv.x), i32::from(mv.y));
        let mut cost = try_out(at);
        // Halves on all four sides, and at the corner between the better ones.
        let mut sides = [f32::INFINITY; 4];
        for step in [2, 1] {
            let middle = at;
            let mut look = |(dx, dy): (i32, i32)| {
                let there = (middle.0 + dx, middle.1 + dy);
                let new = try_out(there);
                if new < cost {
                    (at, cost) = (there, new);
                }
                new
            };
            // A quarter that is on the way to the worse one of two halves is not
            // better.
            let is_seen = |axis: usize| step == 1 && !reach.thorough && (if axis == 0 { middle.0 == centre.0 } else { middle.1 == centre.1 });
            let before = sides;
            for (i, (dx, dy)) in [(-step, 0), (step, 0), (0, -step), (0, step)].into_iter().enumerate() {
                if !is_seen(i / 2) || before[i] <= before[i ^ 1] {
                    sides[i] = look((dx, dy));
                } else {
                    sides[i] = f32::INFINITY;
                }
            }
            let [left, right, above, below] = sides;
            let better = |less: f32, more: f32| if more < less { step } else { -step };
            let corner = (better(left, right), better(above, below));
            for (dx, dy) in [(-step, -step), (step, -step), (-step, step), (step, step)] {
                if reach.thorough || (dx, dy) == corner {
                    look((dx, dy));
                }
            }
        }
        Found { mv: Mv::new(at.0, at.1), cost }
    }

    /// The same for the whole macroblock.
    pub fn refine(&self, ledger: &mut Ledger, mv: Mv, reach: Reach) -> Found {
        self.refine_by(ledger, mv, reach, whole)
    }

    /// Looks for vectors that suit the quarters of the macroblock, and puts them into
    /// the ledger with what is around them.
    pub fn divide(&self, ledger: &mut Ledger, starts: &[Mv], reach: Reach) {
        // They walk together: each place is tried by all of them.
        let mut best = [(f32::INFINITY, (0, 0)); 4];
        let mut seen: [(i32, i32); 48] = [(i32::MAX, 0); 48];
        let mut count = 0;
        let mut look = |best: &mut [(f32, (i32, i32)); 4], place: (i32, i32)| {
            if count == seen.len() || seen[..count].contains(&place) || !self.is_allowed(place) {
                return;
            }
            seen[count] = place;
            count += 1;
            let price = self.price(Mv::new(4 * place.0, 4 * place.1));
            let sums = sad_quarters(Block::new(&self.wanted.samples, 16), self.there(place));
            for (best, sum) in best.iter_mut().zip(sums) {
                if sum as f32 + price < best.0 {
                    *best = (sum as f32 + price, place);
                }
            }
        };
        look(&mut best, self.round(starts[0]));
        let whole = best;
        starts[1..].iter().for_each(|&start| look(&mut best, self.round(start)));
        for _ in 0..reach.part_steps {
            let before = best.map(|(_, place)| place);
            for (i, (x, y)) in before.into_iter().enumerate() {
                if !before[..i].contains(&(x, y)) {
                    [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().for_each(|(dx, dy)| look(&mut best, (x + dx, y + dy)));
                }
            }
            if best.map(|(_, place)| place) == before {
                break;
            }
        }
        for (i, (cost, (x, y))) in best.into_iter().enumerate() {
            if cost > whole[i].0 * reach.part_gain {
                continue;
            }
            self.refine_by(ledger, Mv::new(4 * x, 4 * y), reach, |errors| errors[16 + i].into());
        }
    }
}
