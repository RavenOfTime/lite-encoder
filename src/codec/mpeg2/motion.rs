//! Making a prediction out of a block of another picture: ITU-T H.262, 7.6.4
//! and 7.6.7.

/// Half samples to the right and down.
pub type Vector = [i32; 2];

/// One block of one plane: from where it is read and where it goes.
pub struct Move<'a> {
    /// From its first sample on, and how far it is from one line to the next.
    pub to: &'a mut [u8],
    pub to_step: usize,
    /// The block it is predicted from: one more sample each way than the block
    /// has, where a half sample needs that.
    pub from: &'a [u8],
    pub step: usize,
    pub height: usize,
    /// Whether half a sample is added to the right and down.
    pub halves: [bool; 2],
}

/// Predicts a block of `WIDTH` samples across, 16 or 8. With `SECOND` the
/// result is the mean of this prediction and what is there already.
#[inline(always)]
pub fn predict<const WIDTH: usize, const SECOND: bool>(block: Move) {
    // A block 8 wide is computed 16 wide too, unless its last line has nothing
    // behind it to read.
    let last = block.height - 1 + usize::from(block.halves[1]);
    let is_followed = block.from.len() >= last * block.step + 1 + 16
        && block.to.len() >= (block.height - 1) * block.to_step + 16;
    if WIDTH == 16 {
        by_half::<[u8; 16], SECOND>(block);
    } else if is_followed {
        by_half::<FirstEight, SECOND>(block);
    } else {
        by_half::<u64, SECOND>(block);
    }
}

#[inline(always)]
fn by_half<L: Lanes, const SECOND: bool>(block: Move) {
    match block.halves {
        [false, false] => means::<L, SECOND, false, false>(block),
        [true, false] => means::<L, SECOND, true, false>(block),
        [false, true] => means::<L, SECOND, false, true>(block),
        [true, true] => means_of_four::<L, SECOND>(block),
    }
}

/// Copies a block, or makes the mean of each sample and the next one to the
/// right (`ACROSS`) or down (`DOWN`).
fn means<L: Lanes, const SECOND: bool, const ACROSS: bool, const DOWN: bool>(block: Move) {
    let Move { to, to_step, from, step, height, .. } = block;
    // The compiler must not know that this is 1. It would load both rows at
    // once then and take them apart again, which takes twice as long.
    let right = std::hint::black_box(1usize) & 1;
    // Small numbers can't overflow when they are added as large ones, which
    // saves half of the checks.
    let (mut line, mut out_line) = (0u32, 0u32);
    for _ in 0..height {
        let (at, out) = (line as usize, out_line as usize);
        let new = L::load(from, at);
        let new = match (ACROSS, DOWN) {
            (true, _) => new.mean(L::load(from, at + right)),
            (_, true) => new.mean(L::load(from, at + step)),
            _ => new,
        };
        let new = if SECOND { new.mean(L::load(to, out)) } else { new };
        new.store(to, out);
        line += step as u32;
        out_line += to_step as u32;
    }
}

/// The means of four samples that form a square, 7.6.4: `(a + b + c + d + 2) >> 2`.
///
/// The mean of the means of two would sometimes be one too large, as it rounds
/// up twice. That is so where the two means differ in their last bit, and one of
/// them was rounded.
fn means_of_four<L: Lanes, const SECOND: bool>(block: Move) {
    let Move { to, to_step, from, step, height, .. } = block;
    let right = std::hint::black_box(1usize) & 1;
    let (mut above, mut above_rounded) = pair::<L>(from, 0, right);
    let (mut line, mut out_line) = (step as u32, 0u32);
    for _ in 0..height {
        let (at, out) = (line as usize, out_line as usize);
        let (below, below_rounded) = pair::<L>(from, at, right);
        let new = above.mean_of_means(below, above_rounded, below_rounded);
        let new = if SECOND { new.mean(L::load(to, out)) } else { new };
        new.store(to, out);
        (above, above_rounded) = (below, below_rounded);
        line += step as u32;
        out_line += to_step as u32;
    }
}

/// The means of the samples at `at` with those `right` of them, and in the last
/// bit whether each was rounded up.
#[inline(always)]
fn pair<L: Lanes>(from: &[u8], at: usize, right: usize) -> (L, L) {
    let (a, b) = (L::load(from, at), L::load(from, at + right));
    (a.mean(b), a.xor(b))
}

/// The samples of a line that are computed at once.
trait Lanes: Copy {
    fn load(from: &[u8], at: usize) -> Self;
    fn store(self, to: &mut [u8], at: usize);
    fn xor(self, other: Self) -> Self;
    /// The mean of each pair, a half rounded up.
    fn mean(self, other: Self) -> Self;
    /// The mean of `self` and `other`, less one where the last bits of the two
    /// differ and the last bit of one of the others is set.
    fn mean_of_means(self, other: Self, rounded: Self, other_rounded: Self) -> Self;
}

impl Lanes for [u8; 16] {
    #[inline(always)]
    fn load(from: &[u8], at: usize) -> Self {
        *from[at..at + 16].as_array().expect("it was cut to this length")
    }

    #[inline(always)]
    fn store(self, to: &mut [u8], at: usize) {
        *to[at..at + 16].as_mut_array().expect("it was cut to this length") = self;
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        let mut out = [0; 16];
        for i in 0..16 {
            out[i] = self[i] ^ other[i];
        }
        out
    }

    #[inline(always)]
    fn mean(self, other: Self) -> Self {
        let mut out = [0; 16];
        for i in 0..16 {
            out[i] = ((u16::from(self[i]) + u16::from(other[i]) + 1) >> 1) as u8;
        }
        out
    }

    #[inline(always)]
    fn mean_of_means(self, other: Self, rounded: Self, other_rounded: Self) -> Self {
        let mean = self.mean(other);
        let mut out = [0; 16];
        for i in 0..16 {
            let less = (rounded[i] | other_rounded[i]) & (self[i] ^ other[i]) & 1;
            out[i] = mean[i].wrapping_sub(less);
        }
        out
    }
}

/// Sixteen samples of which only the first eight are wanted. The compiler makes
/// no vectors of eight bytes, and this takes half as long as [`u64`].
#[derive(Clone, Copy)]
struct FirstEight([u8; 16]);

impl Lanes for FirstEight {
    #[inline(always)]
    fn load(from: &[u8], at: usize) -> Self {
        Self(Lanes::load(from, at))
    }

    #[inline(always)]
    fn store(self, to: &mut [u8], at: usize) {
        to[at..at + 8].copy_from_slice(&self.0[..8]);
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0.xor(other.0))
    }

    #[inline(always)]
    fn mean(self, other: Self) -> Self {
        Self(self.0.mean(other.0))
    }

    #[inline(always)]
    fn mean_of_means(self, other: Self, rounded: Self, other_rounded: Self) -> Self {
        Self(self.0.mean_of_means(other.0, rounded.0, other_rounded.0))
    }
}

/// Eight samples in one number, of which no sum here goes over from one into the
/// next.
impl Lanes for u64 {
    #[inline(always)]
    fn load(from: &[u8], at: usize) -> Self {
        u64::from_le_bytes(*from[at..at + 8].as_array().expect("it was cut to this length"))
    }

    #[inline(always)]
    fn store(self, to: &mut [u8], at: usize) {
        to[at..at + 8].copy_from_slice(&self.to_le_bytes());
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        self ^ other
    }

    /// `a + b` is `2 * (a | b) - (a ^ b)`.
    #[inline(always)]
    fn mean(self, other: Self) -> Self {
        (self | other) - ((self ^ other) >> 1 & 0x7f7f_7f7f_7f7f_7f7f)
    }

    #[inline(always)]
    fn mean_of_means(self, other: Self, rounded: Self, other_rounded: Self) -> Self {
        let less = (rounded | other_rounded) & (self ^ other) & 0x0101_0101_0101_0101;
        self.mean(other) - less
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Samples without any order.
    fn noise(seed: u32, count: usize) -> Vec<u8> {
        let mut state = seed;
        std::iter::repeat_with(|| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .take(count)
        .collect()
    }

    fn check<const WIDTH: usize>(height: usize) {
        const STEP: usize = 40;
        let from = noise(1, 17 * STEP + 17);
        let at = |x: usize, y: usize| u32::from(from[y * STEP + x]);
        for (half_x, half_y) in [(false, false), (true, false), (false, true), (true, true)] {
            let (dx, dy) = (usize::from(half_x), usize::from(half_y));
            // Averaging the same sample again changes nothing in these.
            let single = |x: usize, y: usize| match dx + dy {
                2 => (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) + 2) / 4,
                _ => (at(x, y) + at(x + dx, y + dy)).div_ceil(2),
            };
            let before = noise(2, height * 20);
            let mut first = before.clone();
            let mut second = before.clone();
            let halves = [half_x, half_y];
            let (from, step, to_step) = (&from[..], STEP, 20);
            predict::<WIDTH, false>(Move { to: &mut first, to_step, from, step, height, halves });
            predict::<WIDTH, true>(Move { to: &mut second, to_step, from, step, height, halves });
            for (i, &old) in before.iter().enumerate() {
                let (x, y) = (i % 20, i / 20);
                if x < WIDTH {
                    assert_eq!(u32::from(first[i]), single(x, y));
                    let mean = (u32::from(old) + single(x, y)).div_ceil(2);
                    assert_eq!(u32::from(second[i]), mean);
                } else {
                    assert_eq!((first[i], second[i]), (old, old));
                }
            }
        }
    }

    #[test]
    fn half_samples_are_means_rounded_up() {
        check::<16>(16);
        check::<16>(8);
        check::<8>(8);
        check::<8>(4);
    }
}
