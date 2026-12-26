//! A complex fast Fourier transform, for the ear model and for cosine
//! transforms.

use std::f64::consts::PI;

use crate::avx2::{self, Kernel};

/// The twiddle factors of a stage that joins four transforms of `size`
/// points: `e^(-i pi k / (2 size))` to the powers 1, 2 and 3, `cos` and then
/// `sin` of each.
type Stage = [Vec<f32>; 6];

/// A complex FFT of a fixed power-of-two length, at least 4.
pub(crate) struct Fft {
    length: usize,
    /// Index pairs the bit-reversal permutation swaps.
    swaps: Vec<(u16, u16)>,
    stages: Vec<Stage>,
    /// For a length that is no power of 4, the twiddles of the last stage,
    /// which joins two transforms.
    last: Option<[Vec<f32>; 2]>,
}

/// `cos` and `sin` of `-2 pi k step / length` for `count` values of k.
fn twiddles(count: usize, step: usize, length: usize) -> [Vec<f32>; 2] {
    let angle = |k: usize| -2.0 * PI * (k * step) as f64 / length as f64;
    [
        (0..count).map(|k| angle(k).cos() as f32).collect(),
        (0..count).map(|k| angle(k).sin() as f32).collect(),
    ]
}

/// Join four transforms of as many points as there are twiddles, given in
/// bit-reversed order: those of the inputs 0, 2, 1 and 3 modulo 4. It works on
/// `W` points at a time, a divisor of their number.
#[inline(always)]
fn join_four<const W: usize>(re: &mut [f32], im: &mut [f32], twiddles: &[Vec<f32>; 6]) {
    let n = twiddles[0].len();
    let (ar, re) = re.split_at_mut(n);
    let (br, re) = re.split_at_mut(n);
    let (cr, dr) = re.split_at_mut(n);
    let (ai, im) = im.split_at_mut(n);
    let (bi, im) = im.split_at_mut(n);
    let (ci, di) = im.split_at_mut(n);
    let [ar, br, cr, dr] = [ar, br, cr, dr].map(|x| x.as_chunks_mut::<W>().0);
    let [ai, bi, ci, di] = [ai, bi, ci, di].map(|x| x.as_chunks_mut::<W>().0);
    let [c1, s1, c2, s2, c3, s3] = twiddles.each_ref().map(|x| x.as_chunks::<W>().0);
    for at in 0..n / W {
        // What is worked on lies apart from its results, so the compiler need
        // not ask whether they overlap.
        let (xr, xi) = turned(&br[at], &bi[at], &c2[at], &s2[at]);
        let (yr, yi) = turned(&cr[at], &ci[at], &c1[at], &s1[at]);
        let (zr, zi) = turned(&dr[at], &di[at], &c3[at], &s3[at]);
        let (wr, wi) = (ar[at], ai[at]);
        let mut out = [[0.0f32; W]; 8];
        for k in 0..W {
            let (sum_r, sum_i, dif_r, dif_i) = (wr[k] + xr[k], wi[k] + xi[k], wr[k] - xr[k], wi[k] - xi[k]);
            let (odd_r, odd_i, odr, odi) = (yr[k] + zr[k], yi[k] + zi[k], yr[k] - zr[k], yi[k] - zi[k]);
            out[0][k] = sum_r + odd_r;
            out[1][k] = dif_r + odi;
            out[2][k] = sum_r - odd_r;
            out[3][k] = dif_r - odi;
            out[4][k] = sum_i + odd_i;
            out[5][k] = dif_i - odr;
            out[6][k] = sum_i - odd_i;
            out[7][k] = dif_i + odr;
        }
        [ar[at], br[at], cr[at], dr[at], ai[at], bi[at], ci[at], di[at]] = out;
    }
}

/// Complex products of `W` values and twiddles.
#[inline(always)]
fn turned<const W: usize>(re: &[f32; W], im: &[f32; W], c: &[f32; W], s: &[f32; W]) -> ([f32; W], [f32; W]) {
    (std::array::from_fn(|k| re[k] * c[k] - im[k] * s[k]), std::array::from_fn(|k| re[k] * s[k] + im[k] * c[k]))
}

/// Join two transforms of as many points as there are twiddles, `W` at a time.
#[inline(always)]
fn join_two<const W: usize>(re: &mut [f32], im: &mut [f32], [c, s]: &[Vec<f32>; 2]) {
    let n = c.len();
    let (ar, br) = re.split_at_mut(n);
    let (ai, bi) = im.split_at_mut(n);
    let [ar, br, ai, bi] = [ar, br, ai, bi].map(|x| x.as_chunks_mut::<W>().0);
    let (c, s) = (c.as_chunks::<W>().0, s.as_chunks::<W>().0);
    for at in 0..n / W {
        let (a_re, a_im) = (ar[at], ai[at]);
        let (xr, xi) = turned(&br[at], &bi[at], &c[at], &s[at]);
        let mut out = [[0.0f32; W]; 4];
        for k in 0..W {
            out[0][k] = a_re[k] + xr[k];
            out[1][k] = a_im[k] + xi[k];
            out[2][k] = a_re[k] - xr[k];
            out[3][k] = a_im[k] - xi[k];
        }
        [ar[at], ai[at], br[at], bi[at]] = out;
    }
}

impl Fft {
    pub(crate) fn new(length: usize) -> Fft {
        debug_assert!(length.is_power_of_two() && length >= 4);
        let bits = length.trailing_zeros();
        let swaps = (0..length)
            .map(|i| (i, i.reverse_bits() >> (usize::BITS - bits)))
            .filter(|&(i, j)| i < j)
            .map(|(i, j)| (i as u16, j as u16))
            .collect();
        let mut stages = Vec::new();
        let mut size = 4;
        while 4 * size <= length {
            let [c1, s1] = twiddles(size, 1, 4 * size);
            let [c2, s2] = twiddles(size, 2, 4 * size);
            let [c3, s3] = twiddles(size, 3, 4 * size);
            stages.push([c1, s1, c2, s2, c3, s3]);
            size *= 4;
        }
        let last = (size < length).then(|| twiddles(size, 1, length));
        Fft { length, swaps, stages, last }
    }

    /// Forward transform in place: `X[k] = sum x[n] e^(-2 pi i n k / L)`.
    pub(crate) fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        avx2::run(Forward { fft: self, re: &mut re[..self.length], im: &mut im[..self.length] });
    }
}

struct Forward<'a> {
    fft: &'a Fft,
    re: &'a mut [f32],
    im: &'a mut [f32],
}

impl Kernel for Forward<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Forward { fft, re, im } = self;
        for &(i, j) in &fft.swaps {
            re.swap(usize::from(i), usize::from(j));
            im.swap(usize::from(i), usize::from(j));
        }
        // The first stage's twiddles are all 1.
        for (r, i) in re.as_chunks_mut::<4>().0.iter_mut().zip(im.as_chunks_mut::<4>().0) {
            let (ar, ai, br, bi) = (r[0] + r[1], i[0] + i[1], r[0] - r[1], i[0] - i[1]);
            let (cr, ci, dr, di) = (r[2] + r[3], i[2] + i[3], r[2] - r[3], i[2] - i[3]);
            *r = [ar + cr, br + di, ar - cr, br - di];
            *i = [ai + ci, bi - dr, ai - ci, bi + dr];
        }
        for twiddles in &fft.stages {
            let size = twiddles[0].len();
            for (re, im) in re.chunks_exact_mut(4 * size).zip(im.chunks_exact_mut(4 * size)) {
                if size >= 8 {
                    join_four::<8>(re, im, twiddles);
                } else {
                    join_four::<4>(re, im, twiddles);
                }
            }
        }
        if let Some(twiddles) = &fft.last {
            if twiddles[0].len() >= 8 {
                join_two::<8>(re, im, twiddles);
            } else {
                join_two::<4>(re, im, twiddles);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_the_definition() {
        for length in [4, 8, 64, 128] {
            let mut state = 7u32;
            let x: Vec<f32> = (0..2 * length)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    state as i32 as f32 / 2f32.powi(31)
                })
                .collect();
            let (mut re, mut im) = (x[..length].to_vec(), x[length..].to_vec());
            Fft::new(length).forward(&mut re, &mut im);
            for k in 0..length {
                let (mut sum_re, mut sum_im) = (0f64, 0f64);
                for n in 0..length {
                    let angle = -2.0 * PI * (n * k) as f64 / length as f64;
                    let (a, b) = (f64::from(x[n]), f64::from(x[length + n]));
                    sum_re += a * angle.cos() - b * angle.sin();
                    sum_im += a * angle.sin() + b * angle.cos();
                }
                assert!((sum_re - f64::from(re[k])).abs() < 1e-5, "{length} {k}");
                assert!((sum_im - f64::from(im[k])).abs() < 1e-5, "{length} {k}");
            }
        }
    }
}
