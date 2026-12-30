//! Looking for the place in another picture that a block came from.
//!
//! The search begins at places that are likely: where the blocks around came
//! from, the block that this one is a part of, and a rough look at the whole
//! picture. From the best of them it walks to better ones next to it, first in
//! whole samples, then in halves and quarters, and at the end in eighths where
//! the stream has them.

use std::sync::Arc;

use super::interp::{predict, Halves, Motion, BETWEEN_MARGIN};
use super::measure::{difference_up_to, hadamard, hadamard_of_half, mean};
use super::prices::Prices;
use crate::codec::encode_common::cost::Block;
use crate::codec::encode_common::plane::Picture;
use crate::codec::vp9::mode_info::Mv;

/// A picture that others are predicted from.
pub(super) struct Reference {
    pub(super) picture: Arc<Picture>,
    pub(super) halves: Halves,
}

/// How long to look.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reach {
    /// Steps over whole samples.
    pub(super) steps: usize,
    /// Compare transformed differences between samples, not plain ones.
    pub(super) transformed: bool,
    /// Whether large blocks are compared at half of their samples then.
    pub(super) half: bool,
    /// Whether a block that moves like the larger one around it is only searched
    /// for next to that one's vector.
    pub(super) follows: bool,
    /// Whether the last look around at whole samples leaves out the corners.
    pub(super) cross: bool,
    /// Look at all places around in each step, not only at the likely ones.
    pub(super) thorough: bool,
}

/// What is looked for, and where.
pub(super) struct Search<'a> {
    pub(super) source: Block<'a>,
    pub(super) wide: usize,
    pub(super) high: usize,
    /// Its place in the picture, in samples.
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) reference: &'a Reference,
    /// The vector that a new one is told from.
    pub(super) best: Mv,
    pub(super) high_precision: bool,
    pub(super) prices: &'a Prices,
    /// What a part of a bit is worth in absolute errors.
    pub(super) root: f32,
    /// How far the block may go, in samples: left, right, up and down.
    pub(super) limits: [i32; 4],
}

/// A place in eighths of a sample, and how bad it is there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Found {
    pub(super) mv: Mv,
    pub(super) cost: f32,
}

/// The vectors that a block of this size may have at this place: it must not be
/// further outside the picture than what the margin has room for.
pub(super) fn limits(x: i32, y: i32, wide: usize, high: usize, width: i32, height: i32) -> [i32; 4] {
    // Some samples more than the block, for the filters.
    let reach = |size: usize| (size as i32 + 4).min(BETWEEN_MARGIN as i32 - 12);
    // A vector and its difference from another one have to be below 2048
    // samples.
    const MOST: i32 = 1000;
    let least = |at: i32, size: usize| (-reach(size) - at).max(-MOST);
    let most = |at: i32, length: i32| (length + 4 - at).min(MOST);
    [least(x, wide), most(x, width), least(y, high), most(y, height)]
}

impl Search<'_> {
    fn price(&self, mv: Mv) -> f32 {
        self.root * self.prices.vector_from(mv, self.best, self.high_precision) as f32
    }

    fn is_allowed(&self, (x, y): (i32, i32)) -> bool {
        let [left, right, up, down] = self.limits;
        (left..=right).contains(&x) && (up..=down).contains(&y)
    }

    /// The cost at a whole sample, or something above `most`.
    fn whole(&self, (x, y): (i32, i32), most: f32) -> f32 {
        let price = self.price(eighths(x * 8, y * 8));
        if price >= most {
            return price;
        }
        let there = self.reference.picture.luma.block(self.x + x, self.y + y);
        price + difference_up_to(self.source, there, self.wide, self.high, (most - price) as u32) as f32
    }

    /// The best vector that is found from these places on.
    pub(super) fn run(&self, starts: &[Mv], reach: Reach) -> Found {
        let found = self.rough(starts, reach);
        self.refine(found, None, reach)
    }

    /// The best one of whole samples.
    pub(super) fn rough(&self, starts: &[Mv], reach: Reach) -> Found {
        let [left, right, up, down] = self.limits;
        let round = |mv: Mv| {
            let near = |v: i16| (i32::from(v) + 4) >> 3;
            (near(mv.col).clamp(left, right), near(mv.row).clamp(up, down))
        };
        let mut at = round(self.best);
        let mut cost = self.whole(at, f32::INFINITY);
        let mut seen = [at; 12];
        let mut count = 1;
        for start in starts.iter().map(|&mv| round(mv)) {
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
        // Around a hexagon first, which has the same distance to all its
        // corners and needs only three new ones after a step (C. Zhu, X. Lin
        // and L.-P. Chau, "Hexagon-based search pattern for fast block motion
        // estimation", 2002).
        const HEXAGON: [(i32, i32); 6] = [(2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2)];
        let mut from = None;
        for _ in 0..reach.steps {
            let corners = match from {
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
            (at, from) = (there, Some(i));
        }
        const SQUARE: [(i32, i32); 8] = [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
        let middle = at;
        for (dx, dy) in SQUARE.into_iter().take(if reach.cross { 4 } else { 8 }) {
            let there = (middle.0 + dx, middle.1 + dy);
            if self.is_allowed(there) {
                let new = self.whole(there, cost);
                if new < cost {
                    (at, cost) = (there, new);
                }
            }
        }
        Found { mv: eighths(8 * at.0, 8 * at.1), cost }
    }

    /// The error at a place in quarters of a sample.
    fn between(&self, (x, y): (i32, i32), room: &mut [u8; 4096], reach: Reach) -> f32 {
        let reference = self.reference;
        // In halves of a sample: which plane that is in, and where.
        let there = |x: i32, y: i32| {
            let which = (x & 1 | (y & 1) << 1) as usize;
            let plane = if which == 0 { &reference.picture.luma } else { &reference.halves.0[which - 1] };
            plane.block(self.x + (x >> 1), self.y + (y >> 1))
        };
        let (left, up) = (x >> 1, y >> 1);
        let block = match (x & 1, y & 1) {
            (0, 0) => there(left, up),
            (odd, even) => {
                // Of the two diagonals the one with the planes that are filtered
                // only once.
                let (a, b) = if odd == 1 && even == 1 && (left + up) & 1 == 0 {
                    (there(left + 1, up), there(left, up + 1))
                } else {
                    (there(left, up), there(left + odd, up + even))
                };
                mean(a, b, self.wide, self.high, room);
                Block::new(&room[..], 64)
            }
        };
        self.error(block, reach) as f32
    }

    fn error(&self, there: Block, reach: Reach) -> u32 {
        if reach.transformed {
            let measure = if reach.half { hadamard_of_half } else { hadamard };
            measure(self.source, there, self.wide, self.high)
        } else {
            difference_up_to(self.source, there, self.wide, self.high, u32::MAX)
        }
    }

    /// From a whole sample to a fraction. `known` is the vector of a larger block
    /// that this one is a part of.
    pub(super) fn refine(&self, Found { mv, cost }: Found, known: Option<Mv>, reach: Reach) -> Found {
        let mut room = [0; 4096];
        let whole = |v: i16| (v + 4) >> 3;
        let known = known.filter(|known| reach.follows && whole(known.col) * 8 == mv.col && whole(known.row) * 8 == mv.row);
        let start = known.unwrap_or(mv);
        let mut at = (i32::from(start.col) >> 1, i32::from(start.row) >> 1);
        let price = |(x, y): (i32, i32)| self.price(eighths(2 * x, 2 * y));
        let is_measured = !reach.transformed && known.is_none();
        let mut cost = if is_measured { cost } else { price(at) + self.between(at, &mut room, reach) };
        for step in if known.is_some() { 1..2 } else { 1..3 }.rev() {
            // The four next to it, and then the corners, or in a hurry only
            // the one between the better ones.
            let middle = at;
            let mut around = [0.0; 4];
            for (i, (dx, dy)) in [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().enumerate() {
                let there = (middle.0 + dx * step, middle.1 + dy * step);
                let new = price(there) + self.between(there, &mut room, reach);
                around[i] = new;
                if new < cost {
                    (at, cost) = (there, new);
                }
            }
            let better = |a: usize, b: usize| if around[b] < around[a] { step } else { -step };
            let corner = (better(0, 1), better(2, 3));
            for (dx, dy) in [(-step, -step), (step, -step), (-step, step), (step, step)] {
                if !reach.thorough && (dx, dy) != corner {
                    continue;
                }
                let there = (middle.0 + dx, middle.1 + dy);
                let new = price(there) + self.between(there, &mut room, reach);
                if new < cost {
                    (at, cost) = (there, new);
                }
            }
        }
        let mut found = Found { mv: eighths(2 * at.0, 2 * at.1), cost };
        if self.high_precision {
            // What was compared so far is not quite what is predicted.
            found.cost = self.exact(found.mv, &mut room, reach);
            let middle = found.mv;
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let mv = Mv { row: middle.row + dy, col: middle.col + dx };
                let cost = self.exact(mv, &mut room, reach);
                if cost < found.cost {
                    found = Found { mv, cost };
                }
            }
        }
        found
    }

    fn exact(&self, mv: Mv, room: &mut [u8; 4096], reach: Reach) -> f32 {
        let motion = Motion {
            plane: &self.reference.picture.luma,
            x: 16 * self.x + 2 * i32::from(mv.col),
            y: 16 * self.y + 2 * i32::from(mv.row),
            filter: 0,
            average: false,
        };
        predict(room, 64, motion, self.wide, self.high);
        self.price(mv) + self.error(Block::new(&room[..], 64), reach) as f32
    }
}

fn eighths(x: i32, y: i32) -> Mv {
    Mv { row: y as i16, col: x as i16 }
}

#[cfg(test)]
mod tests {
    use super::super::filter::blank;
    use super::super::interp::half_plane;
    use super::*;
    use crate::codec::vp9::probs::ProbContext;

    /// Hills of different sizes, so that no place looks like another.
    fn hills(x: f64, y: f64) -> u8 {
        let wave = |v: f64, length: f64| (v / length).sin();
        (128.0 + 45.0 * wave(x + 0.3 * y, 7.0) + 35.0 * wave(y - 0.2 * x, 5.0) + 30.0 * wave(x + y, 21.0)) as u8
    }

    fn picture(dx: f64, dy: f64) -> Picture {
        let mut picture = blank(192, 128);
        for y in 0..128 {
            for x in 0..192 {
                let at = picture.luma.offset(x, y);
                picture.luma.samples[at] = hills(f64::from(x) + dx, f64::from(y) + dy);
            }
        }
        picture.luma.extend(0..128);
        picture
    }

    #[test]
    fn movement_is_found_to_a_fraction() {
        let picture_before = picture(0.0, 0.0);
        let halves = Halves([0, 1, 2].map(|which| half_plane(&picture_before.luma, which)));
        let reference = Reference { picture: Arc::new(picture_before), halves };
        let prices = Prices::new(&ProbContext::default(), false);
        for (row, col) in [(0, 0), (12, -20), (-34, 6), (9, 3), (-7, 61)] {
            let now = picture(f64::from(col) / 8.0, f64::from(row) / 8.0);
            for (wide, high) in [(16, 16), (64, 64), (8, 16)] {
                let search = Search {
                    source: now.luma.block(64, 64),
                    wide,
                    high,
                    x: 64,
                    y: 64,
                    reference: &reference,
                    best: Mv::default(),
                    high_precision: true,
                    prices: &prices,
                    root: 0.01,
                    limits: limits(64, 64, wide, high, 192, 128),
                };
                for transformed in [false, true] {
                    let found = search.run(&[Mv { row: row + 14, col: col - 10 }], Reach { steps: 16, transformed, half: false, follows: false, cross: false, thorough: transformed });
                    let off = (found.mv.row - row).abs().max((found.mv.col - col).abs());
                    assert!(off <= if transformed { 1 } else { 4 }, "{wide}x{high}, {row} {col}: {found:?}");
                }
            }
        }
    }

    #[test]
    fn blocks_stay_near_the_picture() {
        assert_eq!(limits(0, 0, 64, 64, 1920, 1080), [-68, 1000, -68, 1000]);
        assert_eq!(limits(1856, 8, 8, 8, 1920, 1080), [-1000, 68, -20, 1000]);
    }

    /// Neighbours and rough guides may point where this block must not go:
    /// there are no samples to read that far out.
    #[test]
    fn a_start_too_far_out_is_brought_back() {
        let before = picture(0.0, 0.0);
        let halves = Halves([0, 1, 2].map(|which| half_plane(&before.luma, which)));
        let reference = Reference { picture: Arc::new(before), halves };
        let prices = Prices::new(&ProbContext::default(), false);
        let now = picture(0.0, 0.0);
        for (x, y) in [(0, 0), (176, 112), (64, 48)] {
            for far in [(-8000, -8000), (8000, 8000), (-8000, 8000), (8000, -8000)].map(|(row, col)| Mv { row, col }) {
                let bounds = limits(x, y, 16, 16, 192, 128);
                let search = Search {
                    source: now.luma.block(x, y),
                    wide: 16,
                    high: 16,
                    x,
                    y,
                    reference: &reference,
                    best: far,
                    high_precision: true,
                    prices: &prices,
                    root: 0.01,
                    limits: bounds,
                };
                let found = search.rough(&[far], Reach { steps: 0, transformed: false, half: false, follows: false, cross: false, thorough: false });
                let [left, right, up, down] = bounds.map(|limit| 8 * limit);
                let (row, col) = (i32::from(found.mv.row), i32::from(found.mv.col));
                assert!((left..=right).contains(&col) && (up..=down).contains(&row), "{x} {y}, {far:?}: {:?}", found.mv);
            }
        }
    }
}
