//! From coefficients to samples, clause 6.9: the inverse transform of 512
//! samples or the two of 256, the window, and the overlap with the block
//! before.

use std::sync::OnceLock;

use super::header::BLOCK;
use crate::avx2::{self, Kernel};

/// Eight numbers side by side. The compiler makes one or two registers of it.
type Lane = [f32; 8];

#[inline(always)]
fn zip(a: Lane, b: Lane, f: impl Fn(f32, f32) -> f32) -> Lane {
    std::array::from_fn(|i| f(a[i], b[i]))
}

/// Eight complex numbers.
#[derive(Clone, Copy)]
struct Complex {
    re: Lane,
    im: Lane,
}

impl Complex {
    #[inline(always)]
    fn add(self, other: Complex) -> Complex {
        Complex {
            re: zip(self.re, other.re, |a, b| a + b),
            im: zip(self.im, other.im, |a, b| a + b),
        }
    }

    #[inline(always)]
    fn sub(self, other: Complex) -> Complex {
        Complex {
            re: zip(self.re, other.re, |a, b| a - b),
            im: zip(self.im, other.im, |a, b| a - b),
        }
    }

    /// Times i.
    #[inline(always)]
    fn turned(self) -> Complex {
        Complex { re: self.im.map(|v| -v), im: self.re }
    }

    #[inline(always)]
    fn mul(self, by: &Complex) -> Complex {
        Complex {
            re: std::array::from_fn(|i| self.re[i] * by.re[i] - self.im[i] * by.im[i]),
            im: std::array::from_fn(|i| self.re[i] * by.im[i] + self.im[i] * by.re[i]),
        }
    }

    /// Times `re + i im`, the same for all eight.
    #[inline(always)]
    fn rotate(self, re: f32, im: f32) -> Complex {
        self.mul(&Complex { re: [re; 8], im: [im; 8] })
    }
}

/// An inverse transform of 4: `y[k] = sum x[n] i^(n k)`.
#[inline(always)]
fn four([a, b, c, d]: [Complex; 4]) -> [Complex; 4] {
    let (even, odd) = (a.add(c), b.add(d));
    let (even_less, odd_less) = (a.sub(c), b.sub(d).turned());
    [even.add(odd), even_less.add(odd_less), even.sub(odd), even_less.sub(odd_less)]
}

/// An inverse transform of 8.
#[inline(always)]
fn eight(x: [Complex; 8]) -> [Complex; 8] {
    const R: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let even = four([x[0], x[2], x[4], x[6]]);
    let odd = four([x[1], x[3], x[5], x[7]]);
    let odd = [odd[0], odd[1].rotate(R, R), odd[2].turned(), odd[3].rotate(-R, R)];
    std::array::from_fn(|k| match k {
        0..4 => even[k].add(odd[k]),
        _ => even[k - 4].sub(odd[k - 4]),
    })
}

/// An inverse transform of 16.
#[inline(always)]
fn sixteen(x: &[Complex; 16]) -> [Complex; 16] {
    // cos and sin of pi / 8.
    const C: f32 = 0.923_879_5;
    const S: f32 = 0.382_683_43;
    const R: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let a = four([x[0], x[4], x[8], x[12]]);
    let b = four([x[1], x[5], x[9], x[13]]);
    let c = four([x[2], x[6], x[10], x[14]]);
    let d = four([x[3], x[7], x[11], x[15]]);
    let columns = [
        four([a[0], b[0], c[0], d[0]]),
        four([a[1], b[1].rotate(C, S), c[1].rotate(R, R), d[1].rotate(S, C)]),
        four([a[2], b[2].rotate(R, R), c[2].turned(), d[2].rotate(-R, R)]),
        four([a[3], b[3].rotate(S, C), c[3].rotate(-R, R), d[3].rotate(-C, -S)]),
    ];
    std::array::from_fn(|k| columns[k % 4][k / 4])
}

/// Rows become columns.
#[inline(always)]
fn transpose(x: [Lane; 8]) -> [Lane; 8] {
    // In three steps, each of which is one instruction per row: pairs, then
    // fours, then halves change places.
    let low = |a: Lane, b: Lane| [a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]];
    let high = |a: Lane, b: Lane| [a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]];
    let p = [
        low(x[0], x[1]),
        high(x[0], x[1]),
        low(x[2], x[3]),
        high(x[2], x[3]),
        low(x[4], x[5]),
        high(x[4], x[5]),
        low(x[6], x[7]),
        high(x[6], x[7]),
    ];
    let low = |a: Lane, b: Lane| [a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]];
    let high = |a: Lane, b: Lane| [a[2], a[3], b[2], b[3], a[6], a[7], b[6], b[7]];
    let q = [
        low(p[0], p[2]),
        high(p[0], p[2]),
        low(p[1], p[3]),
        high(p[1], p[3]),
        low(p[4], p[6]),
        high(p[4], p[6]),
        low(p[5], p[7]),
        high(p[5], p[7]),
    ];
    let low = |a: Lane, b: Lane| [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
    let high = |a: Lane, b: Lane| [a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]];
    [
        low(q[0], q[4]),
        low(q[1], q[5]),
        low(q[2], q[6]),
        low(q[3], q[7]),
        high(q[0], q[4]),
        high(q[1], q[5]),
        high(q[2], q[6]),
        high(q[3], q[7]),
    ]
}

/// The second half of the transform of `8 * 8` numbers: over the eight that
/// each row holds side by side.
#[inline(always)]
fn finish(rows: [Complex; 8]) -> [Complex; 8] {
    let re = transpose(rows.map(|row| row.re));
    let im = transpose(rows.map(|row| row.im));
    eight(std::array::from_fn(|n| Complex { re: re[n], im: im[n] }))
}

/// The rotations before and after a transform of `8 * ROWS`, and those between
/// its two halves.
struct Rotations<const ROWS: usize> {
    /// `xcos1` and `xsin1`, or `xcos2` and `xsin2`.
    outer: [Complex; ROWS],
    inner: [Complex; ROWS],
}

impl<const ROWS: usize> Rotations<ROWS> {
    fn new() -> Self {
        let length = (8 * ROWS) as f64;
        let table = |angle: &dyn Fn(f64, f64) -> f64| {
            std::array::from_fn(|row| Complex {
                re: std::array::from_fn(|i| angle(row as f64, i as f64).cos() as f32),
                im: std::array::from_fn(|i| angle(row as f64, i as f64).sin() as f32),
            })
        };
        let turn = std::f64::consts::TAU;
        Rotations {
            // The minus of the standard is half a turn. A block of 4 L
            // samples has a transform of L: 2 pi (8 k + 1) / (8 (4 L)).
            outer: table(&|row, i| turn * (0.5 + (8.0 * (8.0 * row + i) + 1.0) / (32.0 * length))),
            inner: table(&|row, i| turn * row * i / length),
        }
    }
}

struct Tables {
    long: Rotations<16>,
    short: Rotations<8>,
    /// The rising half, times 2 for the headroom that the encoder leaves.
    window: [f32; BLOCK],
    falling: [f32; BLOCK],
}

/// The window of table 6.33. That table has five digits; this is what it was
/// made from, the Kaiser-Bessel-derived window with alpha = 5.
pub(super) fn window() -> [f64; BLOCK] {
    let bessel = |x: f64| {
        let (mut sum, mut term) = (1.0, 1.0);
        for k in 1..60 {
            term *= x * x / 4.0 / f64::from(k * k);
            sum += term;
        }
        sum
    };
    let half = BLOCK as f64 / 2.0;
    let kernel: Vec<f64> = (0..=BLOCK)
        .map(|n| {
            let place = (n as f64 - half) / half;
            bessel(5.0 * std::f64::consts::PI * (1.0 - place * place).max(0.0).sqrt())
        })
        .collect();
    let total: f64 = kernel.iter().sum();
    let mut sum = 0.0;
    std::array::from_fn(|n| {
        sum += kernel[n];
        (sum / total).sqrt()
    })
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let window = window().map(|w| 2.0 * w as f32);
        Tables {
            long: Rotations::new(),
            short: Rotations::new(),
            window,
            falling: std::array::from_fn(|n| window[BLOCK - 1 - n]),
        }
    })
}

/// The second half of a channel's last block, already under its window.
pub(super) type Overlap = [f32; BLOCK];

/// Steps 2 to 4 of clause 6.9.4: `y` from the coefficients `at(n)`, of which
/// there are `16 * ROWS`.
#[inline(always)]
fn rotated<const ROWS: usize>(
    rotations: &Rotations<ROWS>,
    at: impl Fn(usize) -> f32,
) -> [Complex; ROWS] {
    std::array::from_fn(|row| {
        let first = 16 * row;
        let input = Complex {
            re: std::array::from_fn(|i| at(16 * ROWS - 1 - first - 2 * i)),
            im: std::array::from_fn(|i| at(first + 2 * i)),
        };
        input.mul(&rotations.outer[row])
    })
}

/// Turns the coefficients of one block into 256 samples.
struct Synthesis<'a> {
    tables: &'a Tables,
    coefficients: &'a [f32; BLOCK],
    gain: f32,
    /// Two transforms of 256 samples in place of one of 512.
    short: bool,
    overlap: &'a mut Overlap,
    out: &'a mut [f32; BLOCK],
}

impl Kernel for Synthesis<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        // The parts of `y` that make the first and the second half of the
        // block. In the standard's names, for a long block: yr[n], yi[n] for
        // n from 0 to 63, and from 64 to 127.
        let (first, second);
        if self.short {
            let rotations = &self.tables.short;
            let transform = |offset: usize| {
                let input = rotated(rotations, |n| self.coefficients[2 * n + offset]);
                let rows = eight(input);
                let rows = std::array::from_fn(|k| rows[k].mul(&rotations.inner[k]));
                let out = finish(rows);
                let y: [Complex; 8] = std::array::from_fn(|k| out[k].mul(&rotations.outer[k]));
                y
            };
            (first, second) = (transform(0), transform(1));
        } else {
            let rotations = &self.tables.long;
            let input = rotated(rotations, |n| self.coefficients[n]);
            let rows = sixteen(&input);
            let rows: [Complex; 16] =
                std::array::from_fn(|k| rows[k].mul(&rotations.inner[k]));
            let left = finish(std::array::from_fn(|k| rows[k]));
            let right = finish(std::array::from_fn(|k| rows[8 + k]));
            // Each half holds every other row of the result.
            let row = |n: usize| if n.is_multiple_of(2) { left[n / 2] } else { right[n / 2] };
            let y: [Complex; 16] =
                std::array::from_fn(|n| row(n).mul(&rotations.outer[n]));
            (first, second) =
                (std::array::from_fn(|n| y[n]), std::array::from_fn(|n| y[8 + n]));
        }

        // Step 5: which part of `y` goes where. `x` is the block, still
        // without its window.
        let mut x = [0.0f32; 2 * BLOCK];
        {
            let (one, two) = x.split_at_mut(BLOCK);
            let (a, b) = one.split_at_mut(BLOCK / 2);
            let (c, d) = two.split_at_mut(BLOCK / 2);
            let flat = |part: &[Complex; 8], im: bool| -> [f32; 64] {
                std::array::from_fn(|n| {
                    let row = &part[n / 8];
                    if im { row.im[n % 8] } else { row.re[n % 8] }
                })
            };
            let (first_re, first_im) = (flat(&first, false), flat(&first, true));
            let (second_re, second_im) = (flat(&second, false), flat(&second, true));
            if self.short {
                weave(a, &first_im, &first_re, -1.0);
                weave(b, &first_re, &first_im, -1.0);
                weave(c, &second_re, &second_im, -1.0);
                weave(d, &second_im, &second_re, 1.0);
            } else {
                weave(a, &second_im, &first_re, -1.0);
                weave(b, &first_re, &second_im, -1.0);
                weave(c, &second_re, &first_im, -1.0);
                weave(d, &first_im, &second_re, 1.0);
            }
        }

        // Step 6.
        let gain = self.gain;
        let (now, later) = x.split_at(BLOCK);
        let rising = now.iter().zip(&self.tables.window);
        for ((out, (x, window)), overlap) in self.out.iter_mut().zip(rising).zip(self.overlap.iter()) {
            *out = x * window * gain + overlap;
        }
        let falling = later.iter().zip(&self.tables.falling);
        for (overlap, (x, window)) in self.overlap.iter_mut().zip(falling) {
            *overlap = x * window * gain;
        }
    }
}

/// Every other sample from `even`, times `sign`, and those between from `odd`
/// backwards, times the opposite.
#[inline(always)]
fn weave(out: &mut [f32], even: &[f32; 64], odd: &[f32; 64], sign: f32) {
    for (n, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate().take(64) {
        *pair = [sign * even[n], -sign * odd[63 - n]];
    }
}

/// Turns one block of a channel into samples, `gain` times as loud.
pub(super) fn synthesize(
    coefficients: &[f32; BLOCK],
    gain: f32,
    short: bool,
    overlap: &mut Overlap,
    out: &mut [f32; BLOCK],
) {
    let tables = tables();
    avx2::run(Synthesis { tables, coefficients, gain, short, overlap, out });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// The transform by its definition (clause 7.2.3.2 turned around): the
    /// block before the window. `phase` is 0 for a long block, and -1 and 1
    /// for the two short ones, whose alias is on one side each.
    fn direct(coefficients: &[f64], length: usize, phase: f64) -> Vec<f64> {
        (0..length)
            .map(|n| {
                let place = 2.0 * n as f64 + 1.0;
                let wave = |k: usize| {
                    let k = 2.0 * k as f64 + 1.0;
                    let length = length as f64;
                    (2.0 * PI / (4.0 * length) * place * k + PI / 4.0 * k * (1.0 + phase)).cos()
                };
                -coefficients.iter().enumerate().map(|(k, x)| x * wave(k)).sum::<f64>()
            })
            .collect()
    }

    fn sound(seed: u32) -> [f32; BLOCK] {
        let mut state = seed;
        std::array::from_fn(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 as f32 / 2f32.powi(33)
        })
    }

    #[test]
    fn both_transforms_match_the_definition() {
        let tables = tables();
        for short in [false, true] {
            let x = sound(3);
            let wide = x.map(f64::from);
            let block = if short {
                let half = |n| wide.iter().skip(n).step_by(2).copied().collect::<Vec<_>>();
                [direct(&half(0), 256, -1.0), direct(&half(1), 256, 1.0)].concat()
            } else {
                direct(&wide, 512, 0.0)
            };
            let mut overlap = [0.25; BLOCK];
            let mut out = [0.0; BLOCK];
            let kernel = |overlap, out| Synthesis {
                tables,
                coefficients: &x,
                gain: 0.5,
                short,
                overlap,
                out,
            };
            avx2::run(kernel(&mut overlap, &mut out));
            let (mut other_overlap, mut other) = ([0.25; BLOCK], [0.0; BLOCK]);
            kernel(&mut other_overlap, &mut other).run();
            assert_eq!((out, overlap), (other, other_overlap), "with and without AVX2");
            let window = window();
            for n in 0..BLOCK {
                let want = block[n] * window[n] + 0.25;
                assert!((f64::from(out[n]) - want).abs() < 2e-6, "{short} {n}: {} {want}", out[n]);
                let want = block[BLOCK + n] * window[BLOCK - 1 - n];
                let got = f64::from(overlap[n]);
                assert!((got - want).abs() < 2e-6, "{short} {n} overlap: {got} {want}");
            }
        }
    }

    #[test]
    fn the_window_is_that_of_the_table() {
        let window = window();
        for (n, value) in [
            (0, 0.00014),
            (1, 0.00024),
            (32, 0.02292),
            (100, 0.44030),
            (127, 0.70269),
            (128, 0.71150),
            (180, 0.97635),
            (255, 1.0),
        ] {
            assert!((window[n] - value).abs() < 5.1e-6, "{n}: {}", window[n]);
        }
        for n in 0..BLOCK {
            let power = window[n].powi(2) + window[BLOCK - 1 - n].powi(2);
            assert!((power - 1.0).abs() < 1e-12);
        }
    }
}
