//! Motion vectors: what the macroblocks around one suggest, and how a vector is
//! said (RFC 6386, sections 16.3, 16.4 and 17.1).
//!
//! Everything that is said about a vector goes to a function that takes decisions,
//! which are the number of a probability and a bit, see [`places`](super::places).
//! So the same code finds out what it costs, counts it, and writes it.

use super::places::{Prices, GOLDEN, INTRA, LAST, VECTORS};
use crate::codec::encode_common::plane::Mv;
use crate::codec::vp8::tables::{PART_MODES, VECTOR_MODES};

/// The largest difference there can be between a vector and the one that it is told
/// from, in quarters of a sample.
pub const MOST: i32 = 1023;

/// What the macroblocks after one need to know of it. The default stands for one
/// outside of the picture, or one that is not predicted from another picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Neighbour {
    /// That of its last part if it has several.
    pub mv: Mv,
    /// 0 for none, 1 to 3 for the last picture, golden and altref.
    pub reference: u8,
    pub is_split: bool,
}

/// How far a vector that is taken over from a neighbour may go: to the macroblock
/// just outside of the picture (16.3). Ours never go any further.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub from: (i32, i32),
    pub to: (i32, i32),
}

impl Bounds {
    pub fn new((column, row): (usize, usize), (columns, rows): (usize, usize)) -> Self {
        let before = |at: usize| -64 * (at as i32 + 1);
        let after = |at: usize, count: usize| 64 * (count - at) as i32;
        Bounds { from: (before(column), before(row)), to: (after(column, columns), after(row, rows)) }
    }

    pub fn clamp(&self, mv: Mv) -> Mv {
        // The largest pictures have room for more than a vector does.
        let within = |v: i16, from: i32, to: i32| i32::from(v).clamp(from, to).clamp(i16::MIN.into(), i16::MAX.into());
        Mv::new(within(mv.x, self.from.0, self.to.0), within(mv.y, self.from.1, self.to.1))
    }

    pub fn has(&self, (x, y): (i32, i32)) -> bool {
        (self.from.0..=self.to.0).contains(&x) && (self.from.1..=self.to.1).contains(&y)
    }
}

/// What the macroblocks around one suggest for its vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Near {
    pub nearest: Mv,
    pub near: Mv,
    /// What new vectors are the difference from.
    pub best: Mv,
    /// How much speaks for no motion, `nearest`, `near` and several vectors.
    pub weights: [u8; 4],
}

impl Near {
    /// `around` are the macroblocks above, to the left, and above that one, and
    /// `turned` says for which references vectors point the other way.
    pub fn find(around: &[Neighbour; 3], turned: &[bool; 4], reference: u8, bounds: &Bounds) -> Near {
        let mut found = [Mv::ZERO; 4];
        let mut weights = [0; 4];
        let mut last = 0;
        for (neighbour, weight) in around.iter().zip([2, 2, 1]).filter(|(neighbour, _)| neighbour.reference > 0) {
            if neighbour.mv == Mv::ZERO {
                weights[0] += weight;
                continue;
            }
            let mut mv = neighbour.mv;
            if turned[usize::from(neighbour.reference)] != turned[usize::from(reference)] {
                mv = Mv { x: mv.x.wrapping_neg(), y: mv.y.wrapping_neg() };
            }
            // Only the one found last counts as the same.
            if last == 0 || mv != found[last] {
                last += 1;
                found[last] = mv;
            }
            weights[last] += weight;
        }
        if weights[3] > 0 && found[3] == found[1] {
            weights[1] += 1;
        }
        weights[3] = around.iter().zip([2, 2, 1]).map(|(n, weight)| if n.is_split { weight } else { 0 }).sum();
        if weights[2] > weights[1] {
            weights.swap(1, 2);
            found.swap(1, 2);
        }
        let best = if weights[1] >= weights[0] { found[1] } else { Mv::ZERO };
        let [nearest, near, best] = [found[1], found[2], best].map(|mv| bounds.clamp(mv));
        Near { nearest, near, best, weights }
    }
}

/// How a macroblock gets its vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Zero,
    Nearest,
    Near,
    New,
    Split,
}

/// How a macroblock is divided among several vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parts {
    /// An upper half and a lower one.
    Rows,
    Columns,
    Quarters,
    Sixteenths,
}

impl Parts {
    pub fn are_sixteenths(self) -> bool {
        self == Parts::Sixteenths
    }

    /// The first 4x4 block of each part.
    pub fn first(self) -> &'static [usize] {
        match self {
            Parts::Rows => &[0, 8],
            Parts::Columns => &[0, 2],
            Parts::Quarters => &[0, 2, 8, 10],
            Parts::Sixteenths => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        }
    }

    /// The number of part `n` among the parts of all kinds, as [`super::search`] keeps them.
    pub fn number(self, n: usize) -> usize {
        n + match self {
            Parts::Rows => 20,
            Parts::Columns => 22,
            Parts::Quarters => 16,
            Parts::Sixteenths => 0,
        }
    }

    /// How wide and how high they are, in blocks.
    pub fn size(self) -> (usize, usize) {
        match self {
            Parts::Rows => (4, 2),
            Parts::Columns => (2, 4),
            Parts::Quarters => (2, 2),
            Parts::Sixteenths => (1, 1),
        }
    }

    pub fn say(self, say: &mut impl FnMut(u16, bool)) {
        say(110, self != Parts::Sixteenths);
        if self != Parts::Sixteenths {
            say(111, self != Parts::Quarters);
            if self != Parts::Quarters {
                say(150, self == Parts::Columns);
            }
        }
    }
}

/// The vectors of a macroblock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vectors {
    One(Mv),
    /// One for each 4x4 block, the same in all blocks of a part.
    Several(Parts, [Mv; 16]),
}

impl Vectors {
    /// The one that counts for the macroblocks after it.
    pub fn last(&self) -> Mv {
        match self {
            Vectors::One(mv) => *mv,
            Vectors::Several(_, all) => all[15],
        }
    }

    /// Those of the lowest row of blocks, and of the column to the right.
    pub fn edges(&self) -> [[Mv; 4]; 2] {
        match self {
            Vectors::One(mv) => [[*mv; 4]; 2],
            Vectors::Several(_, all) => [[12, 13, 14, 15].map(|i| all[i]), [3, 7, 11, 15].map(|i| all[i])],
        }
    }
}

/// Says which picture a macroblock is predicted from.
pub fn say_reference(reference: u8, say: &mut impl FnMut(u16, bool)) {
    say(INTRA, reference > 0);
    if reference > 0 {
        say(LAST, reference > 1);
        if reference > 1 {
            say(GOLDEN, reference > 2);
        }
    }
}

pub fn say_mode(weights: &[u8; 4], mode: Mode, say: &mut impl FnMut(u16, bool)) {
    let probability = |which: usize| u16::from(VECTOR_MODES[usize::from(weights[which])][which]);
    let steps = match mode {
        Mode::Zero => 0,
        Mode::Nearest => 1,
        Mode::Near => 2,
        Mode::New | Mode::Split => 3,
    };
    for which in 0..steps {
        say(probability(which), true);
    }
    say(probability(steps), mode == Mode::Split);
}

/// One part of a vector, `which` is 0 for the vertical one and 1 for the other.
pub fn say_component(value: i32, which: u16, say: &mut impl FnMut(u16, bool)) {
    // The numbers in the table of 17.1.
    const SIGN: u16 = 1;
    const SHORT: u16 = 2;
    const BITS: u16 = 9;
    let first = VECTORS + 19 * which;
    let size = value.unsigned_abs();
    let bit = |at: u16| size >> at & 1 == 1;
    say(first, size > 7);
    if size > 7 {
        for at in [0, 1, 2, 9, 8, 7, 6, 5, 4] {
            say(first + BITS + at, bit(at));
        }
        // Without a higher bit this one has to be set, or it would be a short one.
        if size > 15 {
            say(first + BITS + 3, bit(3));
        }
    } else {
        // A tree of three levels, whose nodes stand in the order of a walk.
        let second = if bit(2) { 4 } else { 1 };
        let third = second + if bit(1) { 2 } else { 1 };
        for (node, at) in [(0, 2), (second, 1), (third, 0)] {
            say(first + SHORT + node, bit(at));
        }
    }
    if size > 0 {
        say(first + SIGN, value < 0);
    }
}

pub fn say_vector(mv: Mv, best: Mv, say: &mut impl FnMut(u16, bool)) {
    say_component(i32::from(mv.y) - i32::from(best.y), 0, say);
    say_component(i32::from(mv.x) - i32::from(best.x), 1, say);
}

/// Whether a vector can be told as a difference from this one.
pub fn is_near_enough(mv: Mv, best: Mv) -> bool {
    let is_small = |a: i16, b: i16| (i32::from(a) - i32::from(b)).abs() <= MOST;
    is_small(mv.x, best.x) && is_small(mv.y, best.y)
}

/// The ways to give a part of a macroblock its vector: take over the one to the
/// left, the one above, none, or a new one.
pub const PART_PATHS: [&[bool]; 4] = [&[false], &[true, false], &[true, true, false], &[true, true, true]];

/// Which probabilities a part has with these vectors to the left of it and above.
pub fn part_context(left: Mv, above: Mv) -> usize {
    match (left == above, left == Mv::ZERO, above == Mv::ZERO) {
        (true, true, _) => 4,
        (true, false, _) => 3,
        (false, _, true) => 2,
        (false, true, false) => 1,
        (false, false, false) => 0,
    }
}

/// The cheapest way to say the vector of a part, and what it costs.
pub fn best_part_mode(mv: Mv, best: Mv, left: Mv, above: Mv, prices: &Prices) -> (usize, u32) {
    let mut found = (3, u32::MAX);
    for (mode, &price) in prices.parts[part_context(left, above)].iter().enumerate() {
        let is_right = match mode {
            0 => mv == left,
            1 => mv == above,
            2 => mv == Mv::ZERO,
            _ => is_near_enough(mv, best),
        };
        if !is_right {
            continue;
        }
        let cost = price + if mode == 3 { prices.vector(mv, best) } else { 0 };
        if cost < found.1 {
            found = (mode, cost);
        }
    }
    found
}

/// Says the vectors of a macroblock with several. `above` and `left` are those of
/// the blocks next to it.
pub fn say_parts(
    (parts, all): (Parts, &[Mv; 16]),
    best: Mv,
    (above, left): (&[Mv; 4], &[Mv; 4]),
    prices: &Prices,
    say: &mut impl FnMut(u16, bool),
) {
    parts.say(say);
    for &block in parts.first() {
        let (mv_left, mv_above) = beside(all, block, above, left);
        let (mode, _) = best_part_mode(all[block], best, mv_left, mv_above, prices);
        for (&bit, &p) in PART_PATHS[mode].iter().zip(&PART_MODES[part_context(mv_left, mv_above)]) {
            say(p.into(), bit);
        }
        if mode == 3 {
            say_vector(all[block], best, say);
        }
    }
}

/// The vectors to the left of a block and above it.
fn beside(all: &[Mv; 16], block: usize, above: &[Mv; 4], left: &[Mv; 4]) -> (Mv, Mv) {
    (
        if block.is_multiple_of(4) { left[block / 4] } else { all[block - 1] },
        if block < 4 { above[block] } else { all[block - 4] },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads one part of a vector again, as 17.1 has it.
    fn read(said: &[(u16, bool)]) -> i32 {
        let mut said = said.iter().copied();
        let mut next = |number: u16| {
            let (at, bit) = said.next().expect("one more");
            assert_eq!(at, VECTORS + number);
            i32::from(bit)
        };
        let size = if next(0) == 1 {
            let mut size = [0, 1, 2, 9, 8, 7, 6, 5, 4].iter().fold(0, |size, &at| size + (next(9 + at) << at));
            if size <= 15 || next(9 + 3) == 1 {
                size += 8;
            }
            size
        } else {
            let first = next(2);
            let second = next(if first == 1 { 6 } else { 3 });
            4 * first + 2 * second + next([4, 5, 7, 8][(2 * first + second) as usize])
        };
        let is_negative = size > 0 && next(1) == 1;
        assert!(said.next().is_none());
        if is_negative { -size } else { size }
    }

    #[test]
    fn differences_come_back_as_far_as_they_may_go() {
        for value in -MOST..=MOST {
            let mut said = Vec::new();
            say_component(value, 0, &mut |number, bit| said.push((number, bit)));
            assert_eq!(read(&said), value);
        }
        let at = |x: i32, y: i32| Mv::new(x, y);
        assert!(is_near_enough(at(MOST, 5 - MOST), at(0, 5)));
        assert!(!is_near_enough(at(MOST + 1, 0), at(0, 0)) && !is_near_enough(at(0, 0), at(0, MOST + 1)));
    }
}
