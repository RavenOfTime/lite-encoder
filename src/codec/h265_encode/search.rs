//! Looking for the place in another picture that a block came from.
//!
//! The search walks over whole samples first, from the best of the places that
//! are likely, with sums of absolute differences. The six places around it on a
//! hexagon show where to go on (Zhu, Lin and Chau, "Hexagon-based search
//! pattern for fast block motion estimation", 2002). Half and quarter samples
//! come after that, with transformed differences.

use super::bins::BIT;
use super::cost::Block;
use super::interp::{mean, Fine, Halves, ROW};
use super::measure::hadamard;
use super::picture::{Reference, MARGIN};
use super::plane::Mv;
use super::price::Price;
use crate::avx2::{self, Kernel};

/// The largest distance of a block from where it came from, in whole samples,
/// so that all vectors fit their type.
const FARTHEST: i32 = 8000;

/// Where blocks may begin in another picture, in whole samples: far enough out
/// that all of a block is outside, but within what is stored.
#[derive(Debug, Clone, Copy)]
pub(super) struct Reach {
    first: i32,
    last: (i32, i32),
}

impl Reach {
    /// `lowest` is how far down a block may begin in what is finished.
    pub(super) fn new(width: usize, lowest: i32) -> Self {
        Reach { first: 8 - MARGIN as i32, last: (width as i32 + 8, lowest) }
    }

    /// Whether the block at `place` may come from `mv` away.
    #[inline(always)]
    pub(super) fn allows(&self, place: (i32, i32), mv: Mv) -> bool {
        self.allows_whole(place, (i32::from(mv.x) >> 2, i32::from(mv.y) >> 2))
    }

    #[inline(always)]
    fn allows_whole(&self, place: (i32, i32), (x, y): (i32, i32)) -> bool {
        let (to_x, to_y) = (place.0 + x, place.1 + y);
        x.abs() <= FARTHEST
            && y.abs() <= FARTHEST
            && to_x >= self.first
            && to_y >= self.first
            && to_x <= self.last.0
            && to_y <= self.last.1
    }

    /// The nearest place that is allowed.
    fn nearest(&self, place: (i32, i32), (x, y): (i32, i32)) -> (i32, i32) {
        let clamp = |v: i32, place: i32, last: i32| (v + place).clamp(self.first, last) - place;
        (clamp(x, place.0, self.last.0), clamp(y, place.1, self.last.1))
    }
}

/// About what a difference between vectors takes, in parts of a bit.
#[inline(always)]
pub(super) fn difference_bits(difference: Mv) -> u32 {
    // One bit that there is any, one that it is larger than 1, a sign, and a
    // number that doubles its length with the size.
    let side = |v: i16| match u32::from(v.unsigned_abs()) {
        0 => BIT * 3 / 4,
        1 => BIT * 5 / 2,
        size => (4 + 2 * (size / 2).ilog2()) * BIT,
    };
    side(difference.x) + side(difference.y)
}

/// The vector that costs least of those that `mv` can be counted from, and what
/// the difference takes.
#[inline(always)]
pub(super) fn nearest_guess(guesses: &[Mv; 2], mv: Mv) -> (u8, u32) {
    let [first, second] = guesses.map(|guess| difference_bits(less(mv, guess)));
    if second < first { (1, second) } else { (0, first) }
}

/// The difference between two vectors, as it is coded.
#[inline(always)]
pub(super) fn less(mv: Mv, guess: Mv) -> Mv {
    Mv { x: mv.x.wrapping_sub(guess.x), y: mv.y.wrapping_sub(guess.y) }
}

/// A block and where to look for it.
pub(super) struct Hunt<'a> {
    pub(super) source: Block<'a>,
    pub(super) picture: &'a Reference,
    /// Where the block is in the picture.
    pub(super) place: (i32, i32),
    pub(super) size: (usize, usize),
    pub(super) reach: Reach,
    pub(super) guesses: [Mv; 2],
    pub(super) price: &'a Price,
}

/// How long to look.
#[derive(Debug, Clone, Copy)]
pub(super) struct Patience {
    /// Steps between whole samples.
    pub(super) steps: usize,
    /// Whether to look at places farther away as well.
    pub(super) far: bool,
    /// Steps between half and between quarter samples.
    pub(super) halves: usize,
    pub(super) quarters: usize,
}

/// Buffers for predictions.
#[derive(Default)]
pub(super) struct Bench {
    pub(super) halves: Halves,
    pub(super) fine: Buffer,
    pub(super) flat: Flat,
    /// The two halves of a prediction from two pictures.
    pub(super) both: [Flat; 2],
}

/// A prediction that is not rounded yet.
pub(super) struct Buffer(pub(super) Fine);

impl Default for Buffer {
    fn default() -> Self {
        Buffer([0; ROW * ROW])
    }
}

/// A prediction of luma.
pub(super) struct Flat(pub(super) [u8; ROW * ROW]);

impl Default for Flat {
    fn default() -> Self {
        Flat([0; ROW * ROW])
    }
}

/// What a search came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Found {
    pub(super) mv: Mv,
    /// Transformed differences, and the same with the bits of the vector.
    pub(super) differences: u32,
    pub(super) cost: u32,
}

impl Hunt<'_> {
    /// Looks around the best of `starts`, of which there is at least one.
    pub(super) fn run(&self, starts: &[Mv], patience: Patience, bench: &mut Bench) -> Found {
        let mut best = (u32::MAX, (0, 0));
        for (i, start) in starts.iter().enumerate() {
            let near = |mv: &Mv| ((i32::from(mv.x) + 2) >> 2, (i32::from(mv.y) + 2) >> 2);
            let place = self.reach.nearest(self.place, near(start));
            if !starts[..i].iter().any(|other| near(other) == near(start)) {
                best = best.min((self.whole(place), place));
            }
        }
        if patience.far {
            let middle = best.1;
            for apart in [16, 8, 4] {
                for (x, y) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let place = (middle.0 + apart * x, middle.1 + apart * y);
                    best = best.min((self.whole(place), place));
                }
            }
        }
        const HEXAGON: [(i32, i32); 6] = [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2)];
        for _ in 0..patience.steps {
            let middle = best.1;
            for (x, y) in HEXAGON {
                let place = (middle.0 + x, middle.1 + y);
                best = best.min((self.whole(place), place));
            }
            if best.1 == middle {
                break;
            }
        }
        let middle = best.1;
        for (x, y) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
            let place = (middle.0 + x, middle.1 + y);
            best = best.min((self.whole(place), place));
        }

        let mut best = self.fine(Mv::new(4 * best.1 .0, 4 * best.1 .1), bench);
        for (apart, steps) in [(2, patience.halves), (1, patience.quarters)] {
            let mut from = None;
            for _ in 0..steps {
                let middle = best.mv;
                for (x, y) in [(-apart, 0), (apart, 0), (0, -apart), (0, apart)] {
                    let mv = Mv::new(i32::from(middle.x) + x, i32::from(middle.y) + y);
                    // Not back to where it came from.
                    if from != Some(mv) && self.reach.allows(self.place, mv) {
                        let found = self.fine(mv, bench);
                        if found.cost < best.cost {
                            best = found;
                        }
                    }
                }
                if best.mv == middle {
                    break;
                }
                from = Some(middle);
            }
        }
        best
    }

    /// The differences between whole samples, with the price of the vector.
    #[inline(always)]
    fn whole(&self, (x, y): (i32, i32)) -> u32 {
        if !self.reach.allows_whole(self.place, (x, y)) {
            return u32::MAX;
        }
        let there = self.picture.block(0, self.place.0 + x, self.place.1 + y);
        let (_, bits) = nearest_guess(&self.guesses, Mv::new(4 * x, 4 * y));
        self.price.rough(sad(self.source, there, self.size), bits)
    }

    /// The transformed differences, with the price of the vector.
    pub(super) fn fine(&self, mv: Mv, bench: &mut Bench) -> Found {
        let differences = self.differences(mv, bench);
        let (_, bits) = nearest_guess(&self.guesses, mv);
        Found { mv, differences, cost: self.price.rough(differences, bits) }
    }

    fn differences(&self, mv: Mv, bench: &mut Bench) -> u32 {
        let (width, height) = self.size;
        let there = match self.picture.about(self.place.0, self.place.1, mv) {
            (one, None) => one,
            (one, Some(other)) => {
                mean(one, other, self.size, &mut bench.flat.0);
                Block::new(&bench.flat.0, ROW)
            }
        };
        hadamard(self.source, there, width, height)
    }
}

/// Sum of absolute differences. Of tall blocks only every second line counts,
/// for two.
#[inline]
fn sad(a: Block, b: Block, size: (usize, usize)) -> u32 {
    avx2::run(Sad { a, b, size })
}

struct Sad<'a> {
    a: Block<'a>,
    b: Block<'a>,
    size: (usize, usize),
}

impl Kernel for Sad<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let Sad { a, b, size: (width, height) } = self;
        let step = if height > 16 { 2 } else { 1 };
        let sum = match width {
            4 => columns::<4>(a, b, 0, height, step),
            8 => columns::<8>(a, b, 0, height, step),
            12 => columns::<8>(a, b, 0, height, step) + columns::<4>(a, b, 8, height, step),
            16 => columns::<16>(a, b, 0, height, step),
            24 => columns::<16>(a, b, 0, height, step) + columns::<8>(a, b, 16, height, step),
            32 => columns::<32>(a, b, 0, height, step),
            48 => columns::<32>(a, b, 0, height, step) + columns::<16>(a, b, 32, height, step),
            _ => columns::<64>(a, b, 0, height, step),
        };
        sum * step as u32
    }
}

#[inline(always)]
fn columns<const W: usize>(a: Block, b: Block, x: usize, height: usize, step: usize) -> u32 {
    let mut sum = 0;
    for y in (0..height).step_by(step) {
        let a: &[u8; W] = a.samples[y * a.stride + x..].first_chunk().expect("the block lies inside");
        let b: &[u8; W] = b.samples[y * b.stride + x..].first_chunk().expect("the block lies inside");
        for i in 0..W {
            sum += u32::from(a[i].abs_diff(b[i]));
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::super::picture::{Canvas, Reference};
    use super::super::sao::Correction;
    use super::*;

    const SIZE: (usize, usize) = (128, 96);

    /// A finished picture of soft spots, no two alike.
    fn picture() -> Reference {
        let mut canvas = Canvas::new(SIZE.0, SIZE.1);
        let luma = &mut canvas.deblocked.luma;
        let stride = luma.stride;
        for (i, sample) in luma.samples.iter_mut().enumerate() {
            let (x, y) = ((i % stride) as f64, (i / stride) as f64);
            let wave = (x * 0.31 + y * 0.07).sin() + (y * 0.27 - x * 0.05).sin() + (x * y * 0.003).sin();
            *sample = (128.0 + 40.0 * wave) as u8;
        }
        let corrections = [Correction::default(); 4];
        canvas.correct([&[], &corrections], 0, SIZE.1, 64);
        let reference = Reference::new(SIZE.0, SIZE.1);
        canvas.give(&reference);
        reference
    }

    fn hunt<'a>(source: Block<'a>, picture: &'a Reference, place: (i32, i32), price: &'a Price) -> Hunt<'a> {
        let reach = Reach::new(SIZE.0, picture.part_for(usize::MAX / 2).1);
        Hunt { source, picture, place, size: (16, 16), reach, guesses: [Mv::ZERO; 2], price }
    }

    const PATIENCE: Patience = Patience { steps: 16, far: true, halves: 3, quarters: 3 };

    #[test]
    fn a_moved_block_is_found_to_the_quarter_sample() {
        let picture = picture();
        let price = Price::new(10, 0.6);
        let mut bench = Bench::default();
        for (i, wanted) in [(0, 0), (5, -3), (-14, 9), (18, 22), (-7, -31), (-2, 2), (33, 1)].into_iter().enumerate() {
            let wanted = Mv { x: wanted.0, y: wanted.1 };
            // Within the picture, and from above and to the left of it.
            let place = if i % 2 == 0 { (48, 32) } else { (0, 0) };
            let (a, b) = picture.about(place.0, place.1, wanted);
            let mut source = [0; ROW * ROW];
            match b {
                Some(b) => mean(a, b, (16, 16), &mut source),
                None => (0..16).for_each(|y| source[y * ROW..][..16].copy_from_slice(a.row::<16>(y))),
            }
            let found = hunt(Block::new(&source, ROW), &picture, place, &price).run(&[Mv::ZERO], PATIENCE, &mut bench);
            assert_eq!((found.mv, found.differences), (wanted, 0), "{found:?}");
        }
    }

    /// Vectors that point as far as they can still have samples to come from.
    #[test]
    fn no_vector_leaves_what_is_stored() {
        let picture = picture();
        let price = Price::new(51, 0.6);
        let mut bench = Bench::default();
        let flat = [255; ROW * ROW];
        for place in [(0, 0), (112, 0), (0, 80), (112, 80)] {
            for start in [(-32_768, -32_768), (32_767, 32_767), (-32_768, 32_767), (32_767, -200)] {
                let hunt = hunt(Block::new(&flat, ROW), &picture, place, &price);
                let found = hunt.run(&[Mv { x: start.0, y: start.1 }], PATIENCE, &mut bench);
                assert!(hunt.reach.allows(place, found.mv) && found.cost < u32::MAX, "{found:?}");
            }
        }
    }
}
