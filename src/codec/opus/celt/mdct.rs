//! The inverse MDCT with its overlapping window (RFC 6716, section 4.3.7).
//!
//! A block of M coefficients goes through a type IV cosine transform, done with
//! a complex FFT of M/2 points. Its output is one half of the block, the other
//! half being a mirror image; the window overlaps it with its neighbours over
//! only 120 samples, whatever M is.
//!
//! The FFT works on up to 8 values at a time, a [`Lanes`]. With short blocks each
//! of them belongs to another block. One long block of `120 * L` coefficients is
//! taken apart in such a way that all but the last step are the same as for L
//! short ones, but for the factors.

use std::f64::consts::PI;
use std::sync::LazyLock;

use crate::avx2::{self, Kernel};

/// Samples over which two blocks overlap, and the size of the smallest block.
pub(crate) const OVERLAP: usize = 120;
/// Coefficients in the largest block, 20 ms.
pub(crate) const MAX_BLOCK: usize = 960;
/// The points of the smallest block's FFT.
const POINTS: usize = OVERLAP / 2;

/// The rising half of the window. Its square and its mirror image's add up to 1.
pub(crate) static WINDOW: LazyLock<[f32; OVERLAP]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let inner = (PI / 2.0 * (i as f64 + 0.5) / OVERLAP as f64).sin();
        (PI / 2.0 * inner * inner).sin() as f32
    })
});

/// `L` complex numbers.
#[derive(Debug, Clone, Copy)]
struct Lanes<const L: usize> {
    re: [f32; L],
    im: [f32; L],
}

impl<const L: usize> Lanes<L> {
    const ZERO: Self = Lanes { re: [0.0; L], im: [0.0; L] };

    /// `e^(i * angle)` for each lane's angle.
    fn units(angle: impl Fn(usize) -> f64) -> Self {
        Lanes {
            re: std::array::from_fn(|lane| angle(lane).cos() as f32),
            im: std::array::from_fn(|lane| angle(lane).sin() as f32),
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Lanes {
            re: std::array::from_fn(|i| self.re[i] + other.re[i]),
            im: std::array::from_fn(|i| self.im[i] + other.im[i]),
        }
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Lanes {
            re: std::array::from_fn(|i| self.re[i] - other.re[i]),
            im: std::array::from_fn(|i| self.im[i] - other.im[i]),
        }
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Lanes {
            re: std::array::from_fn(|i| self.re[i] * other.re[i] - self.im[i] * other.im[i]),
            im: std::array::from_fn(|i| self.re[i] * other.im[i] + self.im[i] * other.re[i]),
        }
    }

    #[inline(always)]
    fn scale(self, by: f32) -> Self {
        Lanes {
            re: std::array::from_fn(|i| self.re[i] * by),
            im: std::array::from_fn(|i| self.im[i] * by),
        }
    }

    /// Times -i.
    #[inline(always)]
    fn turn(self) -> Self {
        Lanes {
            re: self.im,
            im: std::array::from_fn(|i| -self.re[i]),
        }
    }
}

/// The type IV cosine transform of one block of `120 * L` values if it is `LONG`,
/// or of L blocks of 120, whose values take turns.
struct Transform<const L: usize, const LONG: bool> {
    /// `e^(-i * pi * (8n + 1) / 8M)`: applied before and after the FFT.
    turns: [Lanes<L>; POINTS],
    /// The factors of a butterfly's second and later outputs, for the first three
    /// passes, and for a long block's last ones.
    fives: [[Lanes<L>; 4]; POINTS / 5],
    threes: [[Lanes<L>; 2]; POINTS / 15],
    fours: [Lanes<L>; 3],
    across: [[Lanes<L>; 3]; 2],
}

/// Where the first three passes leave point k.
const PLACES: [usize; POINTS] = {
    let mut places = [0; POINTS];
    let mut k = 0;
    while k < POINTS {
        places[k] = k % 5 * 12 + k / 5 % 3 * 4 + k / 15;
        k += 1;
    }
    places
};

#[inline(always)]
fn two<const L: usize>([a, b]: [Lanes<L>; 2]) -> [Lanes<L>; 2] {
    [a.add(b), a.sub(b)]
}

#[inline(always)]
fn three<const L: usize>([a, b, c]: [Lanes<L>; 3]) -> [Lanes<L>; 3] {
    const SIN: f32 = 0.866_025_4;
    let sum = b.add(c);
    let across = b.sub(c).scale(SIN).turn();
    let centre = a.sub(sum.scale(0.5));
    [a.add(sum), centre.add(across), centre.sub(across)]
}

#[inline(always)]
fn four<const L: usize>([a, b, c, d]: [Lanes<L>; 4]) -> [Lanes<L>; 4] {
    let (even, even_across) = (a.add(c), a.sub(c));
    let (odd, odd_across) = (b.add(d), b.sub(d).turn());
    [
        even.add(odd),
        even_across.add(odd_across),
        even.sub(odd),
        even_across.sub(odd_across),
    ]
}

#[inline(always)]
fn five<const L: usize>([a, b, c, d, e]: [Lanes<L>; 5]) -> [Lanes<L>; 5] {
    // Cosines and sines of 72 and 144 degrees.
    const COS1: f32 = 0.309_017;
    const COS2: f32 = -0.809_017;
    const SIN1: f32 = 0.951_056_5;
    const SIN2: f32 = 0.587_785_25;
    let (outer, outer_across) = (b.add(e), b.sub(e));
    let (inner, inner_across) = (c.add(d), c.sub(d));
    let centre1 = a.add(outer.scale(COS1)).add(inner.scale(COS2));
    let centre2 = a.add(outer.scale(COS2)).add(inner.scale(COS1));
    let across1 = outer_across.scale(SIN1).add(inner_across.scale(SIN2)).turn();
    let across2 = outer_across.scale(SIN2).sub(inner_across.scale(SIN1)).turn();
    [
        a.add(outer).add(inner),
        centre1.add(across1),
        centre2.add(across2),
        centre2.sub(across2),
        centre1.sub(across1),
    ]
}

impl<const L: usize, const LONG: bool> Transform<L, LONG> {
    fn new() -> Self {
        // The points of one FFT, and which of them each lane has.
        let points = if LONG { POINTS * L } else { POINTS };
        let place = |row: usize, lane: usize| if LONG { row * L + lane } else { row };
        let factor = |size: usize, group: usize, output: usize| {
            Lanes::units(|lane| {
                let turn = place(group, lane) * output;
                -2.0 * PI * turn as f64 / size as f64
            })
        };
        Transform {
            turns: std::array::from_fn(|row| {
                Lanes::units(|lane| -PI * (8 * place(row, lane) + 1) as f64 / (16 * points) as f64)
            }),
            fives: std::array::from_fn(|group| {
                std::array::from_fn(|i| factor(points, group, i + 1))
            }),
            threes: std::array::from_fn(|group| {
                std::array::from_fn(|i| factor(points / 5, group, i + 1))
            }),
            fours: std::array::from_fn(|i| factor(points / 15, 0, i + 1)),
            across: std::array::from_fn(|group| {
                std::array::from_fn(|i| {
                    Lanes::units(|_| -2.0 * PI * (group * (i + 1)) as f64 / L as f64)
                })
            }),
        }
    }

    /// The first three passes, each in place: butterflies of 5, 3 and 4 points.
    #[inline(always)]
    fn passes(&self, rows: &mut [Lanes<L>; POINTS]) {
        for (j, w) in self.fives.iter().enumerate() {
            let [a, b, c, d, e] = five([rows[j], rows[j + 12], rows[j + 24], rows[j + 36], rows[j + 48]]);
            rows[j] = a;
            rows[j + 12] = b.mul(w[0]);
            rows[j + 24] = c.mul(w[1]);
            rows[j + 36] = d.mul(w[2]);
            rows[j + 48] = e.mul(w[3]);
        }
        for part in rows.as_chunks_mut::<12>().0 {
            for (j, w) in self.threes.iter().enumerate() {
                let [a, b, c] = three([part[j], part[j + 4], part[j + 8]]);
                part[j] = a;
                part[j + 4] = b.mul(w[0]);
                part[j + 8] = c.mul(w[1]);
            }
        }
        for part in rows.as_chunks_mut::<4>().0 {
            let [a, b, c, d] = four(*part);
            // The factors of short blocks are all 1 here.
            *part = if LONG {
                [a, b.mul(self.fours[0]), c.mul(self.fours[1]), d.mul(self.fours[2])]
            } else {
                [a, b, c, d]
            };
        }
    }

    /// The rest of a long block's FFT: the lanes of each row are put together by a
    /// transform of L points.
    #[inline(always)]
    fn join(&self, rows: &[Lanes<L>; POINTS], re: &mut [f32], im: &mut [f32]) {
        let quarter = L / 4;
        for start in (0..POINTS).step_by(L) {
            // The last 8 rows overlap those before.
            let start = start.min(POINTS - L);
            let picked: [&Lanes<L>; L] = std::array::from_fn(|i| &rows[PLACES[start + i]]);
            let mut lanes = [Lanes::<L>::ZERO; L];
            for (lane, to) in lanes.iter_mut().enumerate() {
                for (i, from) in picked.iter().enumerate() {
                    to.re[i] = from.re[lane];
                    to.im[i] = from.im[lane];
                }
            }
            for group in 0..quarter {
                let at = [group, group + quarter, group + 2 * quarter, group + 3 * quarter];
                let [a, b, c, d] = four([lanes[at[0]], lanes[at[1]], lanes[at[2]], lanes[at[3]]]);
                let w = &self.across[group];
                lanes[at[0]] = a;
                lanes[at[1]] = b.mul(w[0]);
                lanes[at[2]] = c.mul(w[1]);
                lanes[at[3]] = d.mul(w[2]);
            }
            let halves = if L == 2 || L == 8 { 2 } else { 1 };
            if halves == 2 {
                for pair in lanes.as_chunks_mut::<2>().0 {
                    *pair = two(*pair);
                }
            }
            for (i, lanes) in lanes.iter().enumerate() {
                let output = i / halves + i % halves * (L / halves);
                let at = output * POINTS + start;
                re[at..at + L].copy_from_slice(&lanes.re);
                im[at..at + L].copy_from_slice(&lanes.im);
            }
        }
    }
}

/// [`Transform`] of `values` in place, times `scale`.
struct Cosine<'a, const L: usize, const LONG: bool> {
    transform: &'a Transform<L, LONG>,
    values: &'a mut [[f32; L]],
    scale: f32,
}

impl<const L: usize, const LONG: bool> Kernel for Cosine<'_, L, LONG> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Cosine { transform, values, scale } = self;
        let turns = &transform.turns;
        let values = values.as_chunks_mut::<2>().0;
        let mut rows = [Lanes::<L>::ZERO; POINTS];
        if !LONG {
            // Even values from the bottom are the real parts, odd ones from the top
            // the imaginary parts.
            for (((row, turn), even), odd) in rows.iter_mut().zip(turns).zip(values.iter()).zip(values.iter().rev()) {
                *row = Lanes { re: even[0], im: odd[1] }.mul(*turn);
            }
            transform.passes(&mut rows);
            // One more turn gives the cosine transform: even outputs from the
            // bottom, odd ones (negated) from the top.
            for (n, turn) in turns.iter().enumerate() {
                let row = rows[PLACES[n]].mul(*turn);
                values[n][0] = row.re.map(|value| scale * value);
                values[POINTS - 1 - n][1] = row.im.map(|value| -scale * value);
            }
            return;
        }
        for (((row, turn), even), odd) in rows.iter_mut().zip(turns).zip(values.iter()).zip(values.iter().rev()) {
            let (even, odd) = (even.as_flattened(), odd.as_flattened());
            *row = Lanes {
                re: std::array::from_fn(|i| even[2 * i]),
                im: std::array::from_fn(|i| odd[2 * L - 1 - 2 * i]),
            }
            .mul(*turn);
        }
        transform.passes(&mut rows);
        let mut re = [[0.0; L]; POINTS];
        let mut im = [[0.0; L]; POINTS];
        transform.join(&rows, re.as_flattened_mut(), im.as_flattened_mut());
        for ((re, im), turn) in re.iter_mut().zip(im.iter_mut()).zip(turns) {
            let row = Lanes { re: *re, im: *im }.mul(*turn);
            *re = row.re.map(|value| scale * value);
            *im = row.im.map(|value| -scale * value);
        }
        for ((pair, even), odd) in values.iter_mut().zip(&re).zip(im.iter().rev()) {
            let pair = pair.as_flattened_mut();
            for i in 0..L {
                pair[2 * i] = even[i];
                pair[2 * i + 1] = odd[L - 1 - i];
            }
        }
    }
}

static LONG1: LazyLock<Transform<1, true>> = LazyLock::new(Transform::new);
static LONG2: LazyLock<Transform<2, true>> = LazyLock::new(Transform::new);
static LONG4: LazyLock<Transform<4, true>> = LazyLock::new(Transform::new);
static LONG8: LazyLock<Transform<8, true>> = LazyLock::new(Transform::new);
static SHORT2: LazyLock<Transform<2, false>> = LazyLock::new(Transform::new);
static SHORT4: LazyLock<Transform<4, false>> = LazyLock::new(Transform::new);
static SHORT8: LazyLock<Transform<8, false>> = LazyLock::new(Transform::new);

/// The type IV cosine transform, times `scale`, of a whole frame, in place. It is
/// its own inverse, but for a factor of 2 over the size of a block. The frame is
/// one block or as many as there can be, whose values take turns.
pub(crate) fn cosine_transform(frame: &mut [f32], blocks: usize, scale: f32) {
    fn go<const L: usize, const LONG: bool>(transform: &Transform<L, LONG>, frame: &mut [f32], scale: f32) {
        avx2::run(Cosine { transform, values: frame.as_chunks_mut().0, scale });
    }
    match (frame.len() / OVERLAP, blocks) {
        (1, _) => go(&LONG1, frame, scale),
        (2, 1) => go(&LONG2, frame, scale),
        (4, 1) => go(&LONG4, frame, scale),
        (8, 1) => go(&LONG8, frame, scale),
        (2, _) => go(&SHORT2, frame, scale),
        (4, _) => go(&SHORT4, frame, scale),
        _ => go(&SHORT8, frame, scale),
    }
}

/// Turns one frame back into samples. It has as many coefficients as samples, in
/// one block or in as many as there can be, whose coefficients take turns.
///
/// `tail` is the windowed end of the block before, which overlaps the first 120
/// samples of `out`; it takes the end of this frame.
pub(crate) fn inverse(coefficients: &[f32], blocks: usize, out: &mut [f32], tail: &mut [f32; OVERLAP]) {
    let size = out.len();
    let mut cosines = [0.0f32; MAX_BLOCK];
    let cosines = &mut cosines[..size];
    cosines.copy_from_slice(coefficients);
    cosine_transform(cosines, blocks, 1.0);
    avx2::run(Overlap { cosines, blocks, window: &WINDOW, out, tail });
}

struct Overlap<'a> {
    cosines: &'a [f32],
    blocks: usize,
    window: &'a [f32; OVERLAP],
    out: &'a mut [f32],
    tail: &'a mut [f32; OVERLAP],
}

impl Kernel for Overlap<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Overlap { cosines, blocks, window, out, tail } = self;
        let block = out.len() / blocks;
        let (rising, falling) = window.split_at(HALF);
        let mut one = [0.0f32; OVERLAP];
        for (i, out) in out.chunks_exact_mut(block).enumerate() {
            let cosines = if blocks == 1 {
                cosines
            } else {
                for (one, values) in one.iter_mut().zip(cosines.chunks_exact(blocks)) {
                    *one = values[i];
                }
                &one
            };
            // The block is twice as long as c[], and starts with the upper half of
            // it, then all of it backwards and negated, then the lower half
            // negated. The window is zero up to 60 samples before the first turning
            // point, and from 60 samples after the second.
            let first = &cosines[block - HALF..];
            let (start, rest) = out.split_at_mut(OVERLAP);
            let (up, down) = start.split_at_mut(HALF);
            let (old_up, old_down) = tail.split_at(HALF);
            for (((out, old), weight), value) in up.iter_mut().zip(old_up).zip(rising).zip(first) {
                *out = old + weight * value;
            }
            let down = down.iter_mut().zip(old_down).zip(falling);
            for (((out, old), weight), value) in down.zip(first.iter().rev()) {
                *out = old - weight * value;
            }
            for (value, &source) in rest.iter_mut().zip(cosines[HALF..block - HALF].iter().rev()) {
                *value = -source;
            }
            let last = &cosines[..HALF];
            let (up, down) = tail.split_at_mut(HALF);
            for ((tail, weight), value) in up.iter_mut().zip(falling.iter().rev()).zip(last.iter().rev()) {
                *tail = -weight * value;
            }
            for ((tail, weight), value) in down.iter_mut().zip(rising.iter().rev()).zip(last) {
                *tail = -weight * value;
            }
        }
    }
}

/// Half of the overlap: the window's two halves meet where a block's mirror image
/// begins.
pub(crate) const HALF: usize = OVERLAP / 2;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_keeps_the_power() {
        for i in 0..OVERLAP {
            let (rising, falling) = (WINDOW[i], WINDOW[OVERLAP - 1 - i]);
            assert!((rising * rising + falling * falling - 1.0).abs() < 1e-6);
            assert!(i == 0 || rising > WINDOW[i - 1]);
        }
        // Section 4.3.7's formula, at its middle.
        let middle = (WINDOW[59] + WINDOW[60]) / 2.0;
        assert!((middle - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
    }

    /// The definition: 2M samples of one block of M coefficients, windowed. Only
    /// the 120 samples around each quarter are faded.
    fn slow_inverse(coefficients: &[f32]) -> Vec<f64> {
        let block = coefficients.len();
        let flat = (block - OVERLAP) / 2;
        let window = |n: usize| match n.checked_sub(flat) {
            None => 0.0,
            Some(n) if n < OVERLAP => f64::from(WINDOW[n]),
            Some(_) => 1.0,
        };
        (0..2 * block)
            .map(|n| {
                let sum: f64 = coefficients
                    .iter()
                    .enumerate()
                    .map(|(k, &value)| {
                        let phase = (2 * n + 1 + block) as f64 * (2 * k + 1) as f64;
                        // Whole turns off first, to keep the angle exact.
                        let turn = (phase % (8 * block) as f64) / (4 * block) as f64;
                        f64::from(value) * (PI * turn).cos()
                    })
                    .sum();
                sum * window(n) * window(2 * block - 1 - n)
            })
            .collect()
    }

    /// Numbers without a pattern.
    fn numbers(count: usize) -> Vec<f32> {
        let mut seed = 1u32;
        let next = |_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 >> 16) as f32 / 32768.0
        };
        (0..count).map(next).collect()
    }

    #[test]
    fn matches_the_direct_sum() {
        for (size, blocks) in [(120, 1), (240, 1), (480, 1), (960, 1), (240, 2), (480, 4), (960, 8)] {
            let block = size / blocks;
            let spectrum = numbers(size);
            // What the blocks add up to, after what was there before.
            let before: [f32; OVERLAP] = std::array::from_fn(|i| i as f32);
            let mut expected = before.map(f64::from).to_vec();
            expected.resize(size + OVERLAP, 0.0);
            for i in 0..blocks {
                let coefficients: Vec<f32> = spectrum[i..].iter().copied().step_by(blocks).collect();
                let values = slow_inverse(&coefficients);
                let values = &values[(block - OVERLAP) / 2..][..block + OVERLAP];
                for (sum, value) in expected[i * block..].iter_mut().zip(values) {
                    *sum += value;
                }
            }
            let mut out = vec![0.0; size];
            let mut tail = before;
            inverse(&spectrum, blocks, &mut out, &mut tail);
            for (i, (&value, want)) in out.iter().chain(&tail).zip(expected).enumerate() {
                let error = (f64::from(value) - want).abs();
                assert!(error < 3e-5, "{size} {blocks} {i}: {value} not {want}");
            }
        }
    }

    /// The transform is done in the same steps for all sizes, with AVX2 and
    /// without: every rounding is the same.
    #[test]
    fn transforms_round_the_same_without_avx2() {
        fn both<const L: usize, const LONG: bool>() {
            let transform = &Transform::<L, LONG>::new();
            let values = numbers(OVERLAP * L);
            let (mut plain, mut fast) = (values.clone(), values);
            Cosine { transform, values: plain.as_chunks_mut().0, scale: 0.3 }.run();
            avx2::run(Cosine { transform, values: fast.as_chunks_mut().0, scale: 0.3 });
            assert_eq!(plain, fast, "{L} {LONG}");
        }
        both::<1, true>();
        both::<2, true>();
        both::<4, true>();
        both::<8, true>();
        both::<2, false>();
        both::<4, false>();
        both::<8, false>();
    }
}
