//! The probabilities that stand behind what is said about macroblocks, each with a
//! number, and what the decisions cost with them.
//!
//! What a macroblock is like is written down as decisions first. Their
//! probabilities are only known once all of the picture has been counted.

use super::bits::BoolWriter;
use super::tokens::price;
use super::vectors::{say_component, MOST, PART_PATHS};
use crate::codec::encode_common::plane::Mv;
use crate::codec::vp8::header::Probabilities;
use crate::codec::vp8::tables::{PART_MODES, VECTOR_UPDATES};

/// Up to 256 a number is the probability itself, for those that never change.
pub const INTRA: u16 = 256;
pub const LAST: u16 = 257;
pub const GOLDEN: u16 = 258;
/// Of a macroblock that has coefficients.
pub const FILLED: u16 = 259;
/// Three of them, for the segments.
pub const SEGMENTS: u16 = 260;
/// From here on they last from picture to picture: four for the modes of luma,
/// three for those of chroma, and 19 for each part of a vector.
pub const LUMA_MODES: u16 = 263;
pub const CHROMA_MODES: u16 = 267;
pub const VECTORS: u16 = 270;
pub const COUNT: usize = 308;

/// A decision, to be written later: twice the number, and the bit.
pub type Decision = u16;

/// How often each decision was made, by the number it has as a [`Decision`].
#[derive(Clone)]
pub struct Uses(pub [u32; 2 * COUNT]);

impl Default for Uses {
    fn default() -> Self {
        Uses([0; 2 * COUNT])
    }
}

impl Uses {
    pub fn see(&mut self, tape: &[Decision]) {
        for &decision in tape {
            self.0[usize::from(decision)] += 1;
        }
    }

    pub fn add(&mut self, other: &Uses) {
        self.0.iter_mut().zip(&other.0).for_each(|(sum, count)| *sum += count);
    }

    /// How often this one was off and on.
    fn of(&self, number: u16) -> [u32; 2] {
        [0, 1].map(|bit| self.0[2 * usize::from(number) + bit])
    }
}

/// The probability of "no" that suits these counts.
fn share([no, yes]: [u32; 2]) -> u8 {
    let (no, all) = (u64::from(no), u64::from(no) + u64::from(yes));
    ((no * 256 + all / 2) / all.max(1)).clamp(1, 255) as u8
}

/// What so many decisions cost with this probability, in 256ths of a bit.
fn cost([no, yes]: [u32; 2], probability: u8) -> u64 {
    u64::from(no) * u64::from(price(false, probability)) + u64::from(yes) * u64::from(price(true, probability))
}

/// The probabilities themselves, by number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table([u8; COUNT]);

impl Default for Table {
    /// What a key picture leaves behind, with a guess for those that every picture
    /// has of its own.
    fn default() -> Self {
        let Probabilities { luma_modes, chroma_modes, vectors, .. } = Probabilities::default();
        let mut table = [0; COUNT];
        for (i, value) in table.iter_mut().enumerate().take(256) {
            *value = i.max(1) as u8;
        }
        table[usize::from(INTRA)..usize::from(LUMA_MODES)].copy_from_slice(&[20, 220, 128, 128, 255, 255, 255]);
        table[usize::from(LUMA_MODES)..][..4].copy_from_slice(&luma_modes);
        table[usize::from(CHROMA_MODES)..][..3].copy_from_slice(&chroma_modes);
        table[usize::from(VECTORS)..].copy_from_slice(vectors.as_flattened());
        Table(table)
    }
}

impl Table {
    #[inline(always)]
    pub fn of(&self, number: u16) -> u8 {
        self.0[usize::from(number)]
    }

    /// The same with those that every picture has of its own from another table.
    pub fn with_own(&self, other: &Table) -> Table {
        let mut table = self.clone();
        let own = usize::from(INTRA)..usize::from(LUMA_MODES);
        table.0[own.clone()].copy_from_slice(&other.0[own]);
        table
    }

    fn part(&self, first: u16, count: usize) -> &[u8] {
        &self.0[usize::from(first)..][..count]
    }

    /// The probabilities that suit a picture: those of its own as they come, the
    /// others where it pays to say so.
    pub fn fitting(&self, uses: &Uses) -> Self {
        let mut new = self.clone();
        for number in INTRA..LUMA_MODES {
            // Segments that nobody uses are 255, which takes no bits to say.
            let of = uses.of(number);
            let is_unused = of == [0, 0];
            new.0[usize::from(number)] = if is_unused && number >= SEGMENTS { 255 } else { share(of) };
        }
        for (first, count) in [(LUMA_MODES, 4), (CHROMA_MODES, 3)] {
            let numbers = || first..first + count;
            let better: Vec<u8> = numbers().map(|n| if uses.of(n) == [0, 0] { self.of(n) } else { share(uses.of(n)) }).collect();
            let old: u64 = numbers().map(|n| cost(uses.of(n), self.of(n))).sum();
            let now: u64 = numbers().zip(&better).map(|(n, &p)| cost(uses.of(n), p)).sum();
            if now + u64::from(count) * 8 * 256 < old {
                new.0[usize::from(first)..][..usize::from(count)].copy_from_slice(&better);
            }
        }
        for (number, &update) in (VECTORS..).zip(VECTOR_UPDATES.as_flattened()) {
            let of = uses.of(number);
            if of == [0, 0] {
                continue;
            }
            // They have seven bits, and none is 0.
            let better = (u16::from(share(of)).div_ceil(2) * 2).clamp(1, 254) as u8;
            let extra = u64::from(price(true, update) + 7 * 256 - price(false, update));
            if cost(of, better) + extra < cost(of, self.of(number)) {
                new.0[usize::from(number)] = better;
            }
        }
        new
    }

    /// Writes what every picture but a key picture says about them, and what is new
    /// since `old` (9.10, 16.2, 17.2).
    pub fn write(&self, old: &Table, bits: &mut BoolWriter) {
        for number in [INTRA, LAST, GOLDEN] {
            bits.literal(self.of(number).into(), 8);
        }
        for (first, count) in [(LUMA_MODES, 4), (CHROMA_MODES, 3)] {
            let new = self.part(first, count);
            bits.flag(new != old.part(first, count));
            if new != old.part(first, count) {
                new.iter().for_each(|&p| bits.literal(p.into(), 8));
            }
        }
        for (number, &update) in (VECTORS..).zip(VECTOR_UPDATES.as_flattened()) {
            let new = self.of(number);
            bits.put(new != old.of(number), update);
            if new != old.of(number) {
                bits.literal(u32::from(new) >> 1, 7);
            }
        }
    }

    pub fn write_tape(&self, tape: &[Decision], bits: &mut BoolWriter) {
        for &decision in tape {
            bits.put(decision & 1 == 1, self.of(decision >> 1));
        }
    }
}

/// What decisions cost, in 256ths of a bit.
pub struct Prices {
    by_number: [[u16; 2]; COUNT],
    /// For each part of a vector, from the smallest difference on.
    vectors: [Vec<u16>; 2],
    /// The ways to give a part of a macroblock its vector, by what is next to it.
    pub parts: [[u32; 4]; 5],
}

impl Prices {
    pub fn new(table: &Table) -> Self {
        let by_number = std::array::from_fn(|i| [false, true].map(|bit| price(bit, table.0[i]) as u16));
        let mut prices = Prices { by_number, vectors: Default::default(), parts: Default::default() };
        prices.vectors = [0, 1].map(|which| {
            let of = |value: i32| {
                let mut sum = 0;
                say_component(value, which, &mut |number, bit| sum += prices.of(number, bit));
                sum as u16
            };
            (-MOST..=MOST).map(of).collect()
        });
        prices.parts = PART_MODES.map(|probabilities| {
            PART_PATHS.map(|path| path.iter().zip(probabilities).map(|(&bit, p)| prices.of(p.into(), bit)).sum())
        });
        prices
    }

    #[inline(always)]
    pub fn of(&self, number: u16, bit: bool) -> u32 {
        self.by_number[usize::from(number)][usize::from(bit)].into()
    }

    /// A vector that is told as a difference. Those that are too far away for that
    /// cost far too much.
    #[inline(always)]
    pub fn vector(&self, mv: Mv, best: Mv) -> u32 {
        let of = |which: usize, difference: i32| {
            self.vectors[which].get((difference + MOST) as usize).map_or(1 << 20, |&price| u32::from(price))
        };
        of(0, i32::from(mv.y) - i32::from(best.y)) + of(1, i32::from(mv.x) - i32::from(best.x))
    }
}
