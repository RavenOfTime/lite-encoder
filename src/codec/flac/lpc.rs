//! Finding LPC predictors for the encoder: autocorrelation of the windowed
//! signal, the Levinson-Durbin recursion for the predictor of every order,
//! and quantisation of its coefficients to the precision and shift a FLAC
//! LPC subframe stores.

use std::array;
use std::hint::black_box;

use crate::avx2::{self, Kernel};

/// The Welch window: a parabola, 1 in the middle and near 0 at the ends.
/// Tapering the block stops its edges from looking like a jump.
pub fn welch_window(len: usize) -> Vec<f64> {
    if len < 2 {
        return vec![1.0; len];
    }
    let half = (len - 1) as f64 / 2.0;
    (0..len)
        .map(|i| {
            let x = (i as f64 - half) / half;
            1.0 - x * x
        })
        .collect()
}

/// Autocorrelation of `samples` after tapering them with `window`, at lags 0
/// to `max_lag`.
pub fn autocorrelation(samples: &[i32], window: &[f64], max_lag: usize) -> Vec<f64> {
    let mut windowed = vec![0.0; samples.len()];
    avx2::run(Taper { samples, window, out: &mut windowed });
    let mut out = vec![0.0; max_lag + 1];
    let (groups, rest) = out.as_chunks_mut::<4>();
    for (group, out) in groups.iter_mut().enumerate() {
        *out = products(&windowed, 4 * group);
    }
    let done = 4 * groups.len();
    for (lag, out) in rest.iter_mut().enumerate() {
        [*out] = products(&windowed, done + lag);
    }
    out
}

/// So many running sums for each lag, so that the additions can go side by
/// side.
const SUMS: usize = 8;

/// The sums of the products of all samples with the ones `lag` places
/// earlier, and the same for the next lags, `N` in all.
fn products<const N: usize>(windowed: &[f64], lag: usize) -> [f64; N] {
    let mut sums = [[0.0; SUMS]; N];
    let at = avx2::run(Products { windowed, lag, sums: &mut sums });
    let mut lags = lag..;
    sums.map(|mut sums| {
        // The rows that not all of the lags have.
        let late = lags.next().and_then(|lag| windowed.get(at + lag..)).unwrap_or(&[]);
        let (rows, rest) = late.as_chunks::<SUMS>();
        let early = &windowed[at..];
        for (late, early) in rows.iter().zip(early.as_chunks::<SUMS>().0) {
            for ((sum, a), b) in sums.iter_mut().zip(late).zip(early) {
                *sum += a * b;
            }
        }
        let rest: f64 = rest.iter().zip(&early[rows.len() * SUMS..]).map(|(a, b)| a * b).sum();
        sums.iter().sum::<f64>() + rest
    })
}

struct Taper<'a> {
    samples: &'a [i32],
    window: &'a [f64],
    out: &'a mut [f64],
}

impl Kernel for Taper<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for ((out, &sample), &weight) in self.out.iter_mut().zip(self.samples).zip(self.window) {
            *out = f64::from(sample) * weight;
        }
    }
}

/// Adds the products of the rows that all `N` lags from `lag` on have, and
/// says how many samples that were.
struct Products<'a, const N: usize> {
    windowed: &'a [f64],
    lag: usize,
    sums: &'a mut [[f64; SUMS]; N],
}

impl<const N: usize> Kernel for Products<'_, N> {
    type Output = usize;

    #[inline(always)]
    fn run(self) -> usize {
        let Products { windowed, lag, sums: out } = self;
        let mut sums = [[0.0; SUMS]; N];
        let mut at = 0;
        // The last of the lags has the fewest products.
        while let Some(late) = windowed.get(at + lag..).and_then(|late| late.get(..SUMS + N - 1)) {
            let Some(early) = windowed[at..].first_chunk::<SUMS>() else { break };
            for (more, sums) in sums.iter_mut().enumerate() {
                let Some(late) = late[more..].first_chunk::<SUMS>() else { break };
                for ((sum, a), b) in sums.iter_mut().zip(late).zip(early) {
                    *sum += a * b;
                }
            }
            at += SUMS;
        }
        *out = sums;
        at
    }
}

/// A predictor as the recursion finds it.
#[derive(Debug, Clone)]
pub struct Predictor {
    /// One weight for each earlier sample, the first for the previous one.
    pub coefs: Vec<f64>,
    /// What is left of `autoc[0]`, the energy, after predicting.
    pub error: f64,
}

/// Predictors of every order from 1 up to `max_order` (fewer if the signal
/// is fully predicted earlier): entry `k` holds the `k + 1` coefficients.
pub fn levinson_durbin(autoc: &[f64], max_order: usize) -> Vec<Predictor> {
    let mut predictors = Vec::with_capacity(max_order);
    let mut error = autoc[0];
    if error <= 0.0 {
        return predictors;
    }
    let mut coefs: Vec<f64> = Vec::with_capacity(max_order);
    for order in 0..max_order.min(autoc.len() - 1) {
        let mut acc = autoc[order + 1];
        for (j, c) in coefs.iter().enumerate() {
            acc -= c * autoc[order - j];
        }
        let reflection = acc / error;
        let previous = coefs.clone();
        for (j, c) in coefs.iter_mut().enumerate() {
            *c -= reflection * previous[order - 1 - j];
        }
        coefs.push(reflection);
        error *= 1.0 - reflection * reflection;
        predictors.push(Predictor {
            coefs: coefs.clone(),
            error,
        });
        if error <= 0.0 {
            break;
        }
    }
    predictors
}

/// Quantises `coefs` to signed `precision`-bit integers and a right shift
/// (0 to 15), carrying each coefficient's rounding error into the next.
pub fn quantize(coefs: &[f64], precision: u32) -> (Vec<i32>, u32) {
    let limit = (1i64 << (precision - 1)) - 1;
    let largest = coefs.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    if largest <= 0.0 || !largest.is_finite() {
        return (vec![0; coefs.len()], 0);
    }
    // Largest power of two not above `largest`, so `largest << shift` stays
    // below 2^(precision - 1).
    let exponent = largest.log2().floor() as i32;
    let shift = (precision as i32 - 2 - exponent).clamp(0, 15) as u32;
    let scale = f64::from(1u32 << shift);
    let mut carry = 0.0;
    let quantized = coefs
        .iter()
        .map(|&c| {
            let wanted = c * scale + carry;
            let q = (wanted.round() as i64).clamp(-limit - 1, limit);
            carry = wanted - q as f64;
            q as i32
        })
        .collect();
    (quantized, shift)
}

/// The samples of a channel, laid out so that predicting them is quick.
pub struct History<'a> {
    samples: &'a [i32],
    /// At least the magnitude of each sample.
    largest: u32,
    /// The samples again, if all of them fit.
    shorts: Vec<i16>,
    /// And again. Only made when those don't do.
    real: Vec<f64>,
}

impl<'a> History<'a> {
    pub fn new(samples: &'a [i32], largest: u32) -> Self {
        let mut shorts = Vec::new();
        if largest < 1 << 15 {
            shorts = vec![0; samples.len()];
            avx2::run(Shorten { samples, shorts: &mut shorts });
        }
        History { samples, largest, shorts, real: Vec::new() }
    }

    /// Residual under an LPC predictor, from sample `coefs.len()` on, or
    /// `None` if a value does not fit in 32 bits.
    pub fn residual(&mut self, coefs: &[i32], shift: u32) -> Option<Vec<i32>> {
        let History { samples, largest, .. } = *self;
        let order = coefs.len();
        let weight: u64 = coefs.iter().map(|c| u64::from(c.unsigned_abs())).sum();
        let bound = weight * u64::from(largest);
        if bound >= 1 << 50 || (bound >> shift) + u64::from(largest) >= (1 << 31) - 1 {
            return residual_checked(samples, coefs, shift);
        }
        let mut out = vec![0; samples.len().saturating_sub(order)];
        let is_small = |coef: &i32| i16::try_from(*coef).is_ok();
        if !self.shorts.is_empty() && bound < 1 << 31 && coefs.iter().all(is_small) {
            // Oldest sample first, as the samples are stored.
            let mut weights = [0i16; 32];
            for (weight, &coef) in weights[..order].iter_mut().rev().zip(coefs) {
                *weight = coef as i16;
            }
            let weights = &weights[..order];
            avx2::run(ByShorts { samples, shorts: &self.shorts, weights, shift, out: &mut out });
            return Some(out);
        }
        if self.real.is_empty() {
            self.real = samples.iter().map(|&s| f64::from(s)).collect();
        }
        let mut weights = [0.0; 32];
        for (weight, &coef) in weights[..order].iter_mut().rev().zip(coefs) {
            *weight = f64::from(coef);
        }
        avx2::run(ByFloats { samples, real: &self.real, weights: &weights[..order], shift, out: &mut out });
        Some(out)
    }
}

struct Shorten<'a> {
    samples: &'a [i32],
    shorts: &'a mut [i16],
}

impl Kernel for Shorten<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (short, &sample) in self.shorts.iter_mut().zip(self.samples) {
            *short = sample as i16;
        }
    }
}

/// For samples and weights of 16 bits and sums that fit in 32: there is an
/// instruction for products of such numbers, several times quicker than the
/// one for any.
struct ByShorts<'a> {
    samples: &'a [i32],
    shorts: &'a [i16],
    /// Oldest sample first, as the samples are stored.
    weights: &'a [i16],
    shift: u32,
    out: &'a mut [i32],
}

impl Kernel for ByShorts<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const LANES: usize = 16;
        let ByShorts { samples, shorts, weights, shift, out } = self;
        let order = weights.len();
        let (rows, rest) = out.as_chunks_mut::<LANES>();
        let done = rows.len() * LANES;
        for (at, row) in rows.iter_mut().enumerate() {
            let at = at * LANES;
            // `order` samples of history, then all but the last of this row.
            let history = &shorts[at..at + order + LANES];
            let mut sums = [0i32; LANES];
            for (&weight, before) in weights.iter().zip(history.windows(LANES)) {
                let Some(before) = before.first_chunk::<LANES>() else { break };
                for (sum, &sample) in sums.iter_mut().zip(before) {
                    *sum += i32::from(weight) * i32::from(sample);
                }
                // Costs nothing, but keeps the compiler from taking several
                // weights at once, which only pays for more of them.
                black_box(());
            }
            let Some(current) = samples[at + order..].first_chunk::<LANES>() else { break };
            // All at once, as the compiler can't know that writing one leaves
            // the samples as they are.
            *row = array::from_fn(|at| current[at] - (sums[at] >> shift));
        }
        for (i, out) in (done + order..).zip(rest) {
            let products = weights.iter().zip(&shorts[i - order..i]);
            let sum: i32 = products.map(|(&w, &s)| i32::from(w) * i32::from(s)).sum();
            *out = samples[i] - (sum >> shift);
        }
    }
}

/// The sums are worked out in `f64`, which is exact here: samples of 25 bits
/// times 32 coefficients of 15 bits stay far below 2^53.
struct ByFloats<'a> {
    samples: &'a [i32],
    real: &'a [f64],
    /// Oldest sample first, as the samples are stored.
    weights: &'a [f64],
    shift: u32,
    out: &'a mut [i32],
}

impl Kernel for ByFloats<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const LANES: usize = 8;
        // Adding 1.5 * 2^52 rounds to a whole number and leaves it, in two's
        // complement, in the low bits. Rounding goes to the nearest; taking off
        // just under a half first makes it go down, as the format's shift does.
        const TO_WHOLE: f64 = 6_755_399_441_055_744.0;
        let ByFloats { samples, real, weights, shift, out } = self;
        let order = weights.len();
        let scale = 1.0 / f64::from(1u32 << shift);
        let down = 0.5 - 0.5 * scale;
        let (rows, rest) = out.as_chunks_mut::<LANES>();
        let done = rows.len() * LANES;
        for (at, row) in rows.iter_mut().enumerate() {
            let at = at * LANES;
            // `order` samples of history, then all but the last of this row.
            let history = &real[at..at + order + LANES];
            let mut sums = [0.0; LANES];
            for (weight, before) in weights.iter().zip(history.windows(LANES)) {
                let Some(before) = before.first_chunk::<LANES>() else { break };
                for (sum, sample) in sums.iter_mut().zip(before) {
                    *sum += weight * sample;
                }
                black_box(());
            }
            let Some(current) = samples[at + order..].first_chunk::<LANES>() else { break };
            *row = array::from_fn(|at| {
                current[at].wrapping_sub((sums[at] * scale - down + TO_WHOLE).to_bits() as i32)
            });
        }
        for (i, out) in (done + order..).zip(rest) {
            let sum: f64 = weights.iter().zip(&real[i - order..i]).map(|(w, s)| w * s).sum();
            *out = samples[i].wrapping_sub((sum * scale - down + TO_WHOLE).to_bits() as i32);
        }
    }
}

/// The same in whole numbers, refusing values that do not fit.
fn residual_checked(samples: &[i32], coefs: &[i32], shift: u32) -> Option<Vec<i32>> {
    let order = coefs.len();
    (order..samples.len())
        .map(|i| {
            let sum: i64 = coefs
                .iter()
                .zip(samples[i - order..i].iter().rev())
                .map(|(&c, &s)| i64::from(c) * i64::from(s))
                .sum();
            i32::try_from(i64::from(samples[i]) - (sum >> shift)).ok()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_a_sine() {
        let signal: Vec<i32> = (0..1024)
            .map(|i| (10_000.0 * (i as f64 * 0.05).sin()).round() as i32)
            .collect();
        let autoc = autocorrelation(&signal, &welch_window(signal.len()), 8);
        let predictors = levinson_durbin(&autoc, 8);
        assert_eq!(predictors.len(), 8);
        // A sine obeys s[n] = 2 cos(w) s[n-1] - s[n-2].
        let second = &predictors[1].coefs;
        assert!((second[0] - 2.0 * 0.05f64.cos()).abs() < 0.01, "{second:?}");
        assert!((second[1] + 1.0).abs() < 0.01, "{second:?}");
        let (coefs, shift) = quantize(second, 15);
        assert!(coefs.iter().all(|c| c.abs() < 1 << 14));
        let residual = History::new(&signal, 10_000).residual(&coefs, shift).unwrap();
        assert!(residual.iter().all(|r| r.abs() <= 4), "{:?}", &residual[..16]);
    }

    #[test]
    fn autocorrelation_is_the_plain_sum() {
        for length in [61, 64, 200] {
            let x: Vec<i32> = (0..length).map(|i| (i * 37) % 23 - 11).collect();
            for lags in [0, 3, 8, 12, 20, 32] {
                let window: Vec<f64> = (0..length).map(|i| f64::from(i % 3 + 1)).collect();
                let got = autocorrelation(&x, &window, lags);
                assert_eq!(got.len(), lags + 1);
                let windowed = |i: usize| f64::from(x[i]) * window[i];
                for (lag, got) in got.into_iter().enumerate() {
                    let plain: f64 = (lag..x.len()).map(|i| windowed(i) * windowed(i - lag)).sum();
                    assert_eq!(got, plain, "lag {lag} of {length} samples");
                }
            }
        }
        // More lags than samples: nothing to add up.
        assert_eq!(autocorrelation(&[2, 3], &[1.0; 2], 3), [13.0, 6.0, 0.0, 0.0]);
    }

    /// The quick ways against whole numbers: every order, shifts 0 to 15,
    /// both signs, samples up to 25 bits, and lengths that leave a rest.
    #[test]
    fn residual_equals_whole_number_arithmetic() {
        let mut x = 1u32;
        let mut next = |bits: u32| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as i32) >> (32 - bits)
        };
        for order in 1..=32usize {
            for (sample_bits, coef_bits) in [(25, 15), (25, 8), (17, 15), (16, 15), (16, 11), (8, 12)] {
                for length in [order, order + 1, order + 9, order + 43] {
                    let shift = (order as u32 * 7 + coef_bits) % 16;
                    let mut samples: Vec<i32> = (0..length).map(|_| next(sample_bits)).collect();
                    samples[0] = -(1 << (sample_bits - 1)) + 1;
                    let coefs: Vec<i32> = (0..order).map(|_| next(coef_bits)).collect();
                    let largest = samples.iter().map(|sample| sample.unsigned_abs()).max().unwrap();
                    assert_eq!(
                        History::new(&samples, largest).residual(&coefs, shift),
                        residual_checked(&samples, &coefs, shift),
                        "order {order}, {sample_bits} bits, {length} samples, shift {shift}"
                    );
                }
            }
        }
        // Too large for 32 bits.
        let samples = [1 << 24; 3];
        assert_eq!(History::new(&samples, 1 << 24).residual(&[-(1 << 14)], 0), None);
    }

    /// Sums that only just fit in 32 bits, and one that doesn't.
    #[test]
    fn residual_at_the_limit_of_32_bits() {
        for weight in [8191, 8192] {
            let samples: Vec<i32> = (0..40).map(|i| if i % 5 < 3 { 32_767 } else { -32_767 }).collect();
            let coefs = [weight, -weight, weight, -weight, weight, weight, -weight, weight];
            for shift in [0, 13] {
                assert_eq!(
                    History::new(&samples, 32_767).residual(&coefs, shift),
                    residual_checked(&samples, &coefs, shift)
                );
            }
        }
        // -32768 has no magnitude that fits, so it goes the other way.
        let samples = [-32_768, 5, -32_768, 7, 32_767, 1, 2, 3, 4, 5, 6, 7, 8];
        let coefs = [3, -2];
        assert_eq!(History::new(&samples, 32_768).residual(&coefs, 1), residual_checked(&samples, &coefs, 1));
    }

    #[test]
    fn quantize_keeps_within_precision() {
        let (coefs, shift) = quantize(&[1.999, -0.999], 12);
        assert_eq!(shift, 10);
        assert!(coefs.iter().all(|&c| (-2048..=2047).contains(&c)));
        let (coefs, shift) = quantize(&[0.0, 0.0], 15);
        assert_eq!((coefs, shift), (vec![0, 0], 0));
        // Coefficients too large for any positive shift are clamped.
        let (coefs, shift) = quantize(&[100_000.0], 8);
        assert_eq!((coefs, shift), (vec![127], 0));
    }
}
