//! The Fourier transform of real samples, for the filters that work on
//! frequencies.

use std::f64::consts::TAU;

use crate::avx2::{self, Kernel};
use crate::codec::sound_coding::fft::Fft;

/// Transforms of a fixed length, a power of two from 8 to 65,536 times 2.
pub struct RealFft {
    /// Pairs of samples are taken as complex numbers, so half is enough.
    half: Fft,
    /// `cos` and `sin` of `-2 pi k / length`.
    turns: [Vec<f32>; 2],
    parts: [Vec<f32>; 2],
}

impl RealFft {
    pub fn new(length: usize) -> Self {
        assert!(length.is_power_of_two() && (8..=1 << 17).contains(&length));
        let half = length / 2;
        let angle = |k: usize| TAU * k as f64 / length as f64;
        RealFft {
            half: Fft::new(half),
            turns: [
                (0..=half).map(|k| angle(k).cos() as f32).collect(),
                (0..=half).map(|k| -angle(k).sin() as f32).collect(),
            ],
            parts: [vec![0.0; half], vec![0.0; half]],
        }
    }

    /// How many samples there are.
    pub fn length(&self) -> usize {
        2 * self.parts[0].len()
    }

    /// How many frequencies there are, from 0 to half the sample rate.
    pub fn bins(&self) -> usize {
        self.parts[0].len() + 1
    }

    /// `X[k] = sum x[n] e^(-2 pi i n k / length)`, for each of [`Self::bins`].
    pub fn forward(&mut self, samples: &[f32], re: &mut [f32], im: &mut [f32]) {
        let [even, odd] = &mut self.parts;
        for ((pair, even), odd) in samples.as_chunks::<2>().0.iter().zip(&mut *even).zip(&mut *odd) {
            (*even, *odd) = (pair[0], pair[1]);
        }
        self.half.forward(even, odd);
        avx2::run(Apart { from: [even, odd], turns: &self.turns, re, im });
    }

    /// The samples that [`Self::forward`] gives these frequencies for.
    pub fn inverse(&mut self, re: &[f32], im: &[f32], samples: &mut [f32]) {
        let [even, odd] = &mut self.parts;
        avx2::run(Together { re, im, turns: &self.turns, to: [&mut *even, &mut *odd] });
        // With both parts exchanged it goes the other way.
        self.half.forward(odd, even);
        let scale = 0.5 / even.len() as f32;
        for ((pair, even), odd) in samples.as_chunks_mut::<2>().0.iter_mut().zip(even).zip(odd) {
            *pair = [*even * scale, *odd * scale];
        }
    }
}

/// Takes the transforms of the even and the odd samples out of the one of both.
struct Apart<'a> {
    from: [&'a [f32]; 2],
    turns: &'a [Vec<f32>; 2],
    re: &'a mut [f32],
    im: &'a mut [f32],
}

impl Kernel for Apart<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Apart { from: [zr, zi], turns: [cos, sin], re, im } = self;
        let half = zr.len();
        let (re, im) = (&mut re[..=half], &mut im[..=half]);
        (re[0], im[0], re[half], im[half]) = (zr[0] + zi[0], 0.0, zr[0] - zi[0], 0.0);
        let back = zr[1..].iter().rev().zip(zi[1..].iter().rev());
        let ahead = zr[1..].iter().zip(&zi[1..]).zip(back);
        let turns = cos[1..half].iter().zip(&sin[1..half]);
        let out = re[1..half].iter_mut().zip(&mut im[1..half]);
        for ((((ar, ai), (br, bi)), (cos, sin)), (re, im)) in ahead.zip(turns).zip(out) {
            let (even_r, even_i) = (0.5 * (ar + br), 0.5 * (ai - bi));
            let (odd_r, odd_i) = (0.5 * (ai + bi), 0.5 * (br - ar));
            *re = even_r + odd_r * cos - odd_i * sin;
            *im = even_i + odd_r * sin + odd_i * cos;
        }
    }
}

/// The other way round.
struct Together<'a> {
    re: &'a [f32],
    im: &'a [f32],
    turns: &'a [Vec<f32>; 2],
    to: [&'a mut [f32]; 2],
}

impl Kernel for Together<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Together { re, im, turns: [cos, sin], to: [even, odd] } = self;
        let half = even.len();
        let ahead = re[..half].iter().zip(&im[..half]);
        let back = re[1..=half].iter().rev().zip(im[1..=half].iter().rev());
        let turns = cos[..half].iter().zip(&sin[..half]);
        let to = even.iter_mut().zip(odd.iter_mut());
        for ((((ar, ai), (br, bi)), (cos, sin)), (even, odd)) in ahead.zip(back).zip(turns).zip(to) {
            let (dr, di) = (ar - br, ai + bi);
            // i e^(2 pi i k / length) times the difference.
            let (tr, ti) = (cos * dr + sin * di, cos * di - sin * dr);
            (*even, *odd) = (ar + br - ti, ai - bi + tr);
        }
    }
}

/// The window that rises and falls like a cosine, and is 0 at one end only, so
/// that shifted ones add up to the same everywhere.
pub fn hann(length: usize) -> impl Iterator<Item = f64> + Clone {
    (0..length).map(move |n| 0.5 - 0.5 * (TAU * n as f64 / length as f64).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_the_definition_and_goes_back() {
        for length in [8, 16, 64, 512] {
            let samples: Vec<f32> =
                (0..length).map(|n| ((n * n * 7 + 3 * n) % 31) as f32 / 31.0 - 0.4).collect();
            let mut fft = RealFft::new(length);
            let (mut re, mut im) = (vec![0.0; fft.bins()], vec![0.0; fft.bins()]);
            fft.forward(&samples, &mut re, &mut im);
            for k in 0..fft.bins() {
                let turn = |n: usize| -TAU * (n * k) as f64 / length as f64;
                let sum = |of: fn(f64) -> f64| -> f64 {
                    samples.iter().enumerate().map(|(n, x)| f64::from(*x) * of(turn(n))).sum()
                };
                assert!((sum(f64::cos) - f64::from(re[k])).abs() < 1e-4, "{length} {k}");
                assert!((sum(f64::sin) - f64::from(im[k])).abs() < 1e-4, "{length} {k}");
            }
            let mut back = vec![0.0; length];
            fft.inverse(&re, &im, &mut back);
            assert!(samples.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-6), "{length}");
        }
    }
}
