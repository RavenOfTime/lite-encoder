//! Finding LPC predictors for the encoder: autocorrelation of the windowed
//! signal, the Levinson-Durbin recursion for the predictor of every order,
//! and quantisation of its coefficients to the precision and shift a FLAC
//! LPC subframe stores.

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

/// Autocorrelation of an already windowed block at lags 0 to `max_lag`.
pub fn autocorrelation(windowed: &[f64], max_lag: usize) -> Vec<f64> {
    const LANES: usize = 8;
    (0..=max_lag)
        .map(|lag| {
            // Eight running sums, so that the additions can go side by side.
            let mut sums = [0.0; LANES];
            let late = windowed.get(lag..).unwrap_or(&[]);
            let (late_rows, late_rest) = late.as_chunks::<LANES>();
            let (rows, _) = windowed.as_chunks::<LANES>();
            for (a, b) in late_rows.iter().zip(rows) {
                for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                    *sum += a * b;
                }
            }
            let done = late.len() - late_rest.len();
            let rest: f64 = late_rest.iter().zip(&windowed[done..]).map(|(a, b)| a * b).sum();
            sums.iter().sum::<f64>() + rest
        })
        .collect()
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

/// Residual of `samples` under an LPC predictor, from sample `coefs.len()`
/// on, or `None` if a value does not fit in 32 bits. `real` holds the same
/// samples as `f64`, and `largest` is at least the magnitude of each.
///
/// The sums are worked out in `f64`, which is exact here: samples of 25 bits
/// times 32 coefficients of 15 bits stay far below 2^53.
pub fn residual(samples: &[i32], real: &[f64], largest: u32, coefs: &[i32], shift: u32) -> Option<Vec<i32>> {
    const LANES: usize = 8;
    let order = coefs.len();
    let weight: u64 = coefs.iter().map(|c| u64::from(c.unsigned_abs())).sum();
    let bound = weight * u64::from(largest);
    if bound >= 1 << 50 || (bound >> shift) + u64::from(largest) >= (1 << 31) - 1 {
        return residual_checked(samples, coefs, shift);
    }
    // Oldest sample first, as the samples are stored.
    let weights: Vec<f64> = coefs.iter().rev().map(|&c| f64::from(c)).collect();
    // Adding 1.5 * 2^52 rounds to a whole number and leaves it, in two's
    // complement, in the low bits. Rounding goes to the nearest; taking off
    // just under a half first makes it go down, as the format's shift does.
    const TO_WHOLE: f64 = 6_755_399_441_055_744.0;
    let scale = 1.0 / f64::from(1u32 << shift);
    let down = 0.5 - 0.5 * scale;
    let predict = |sum: f64| (sum * scale - down + TO_WHOLE).to_bits() as i32;

    let coded = samples.len().saturating_sub(order);
    let mut out = vec![0; coded];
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
        }
        let current = &samples[at + order..at + order + LANES];
        for ((out, &sample), &sum) in row.iter_mut().zip(current).zip(&sums) {
            *out = sample.wrapping_sub(predict(sum));
        }
    }
    for (i, out) in (done + order..).zip(rest) {
        let sum = weights.iter().zip(&real[i - order..i]).map(|(w, s)| w * s).sum();
        *out = samples[i].wrapping_sub(predict(sum));
    }
    Some(out)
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
        let real: Vec<f64> = signal.iter().map(|&s| f64::from(s)).collect();
        let window = welch_window(signal.len());
        let windowed: Vec<f64> = real.iter().zip(&window).map(|(s, w)| s * w).collect();
        let autoc = autocorrelation(&windowed, 8);
        let predictors = levinson_durbin(&autoc, 8);
        assert_eq!(predictors.len(), 8);
        // A sine obeys s[n] = 2 cos(w) s[n-1] - s[n-2].
        let second = &predictors[1].coefs;
        assert!((second[0] - 2.0 * 0.05f64.cos()).abs() < 0.01, "{second:?}");
        assert!((second[1] + 1.0).abs() < 0.01, "{second:?}");
        let (coefs, shift) = quantize(second, 15);
        assert!(coefs.iter().all(|c| c.abs() < 1 << 14));
        let residual = residual(&signal, &real, 10_000, &coefs, shift).unwrap();
        assert!(residual.iter().all(|r| r.abs() <= 4), "{:?}", &residual[..16]);
    }

    #[test]
    fn autocorrelation_is_the_plain_sum() {
        let x: Vec<f64> = (0..61).map(|i| f64::from((i * 37) % 23 - 11)).collect();
        for (lag, got) in autocorrelation(&x, 20).into_iter().enumerate() {
            let plain: f64 = (lag..x.len()).map(|i| x[i] * x[i - lag]).sum();
            assert_eq!(got, plain, "lag {lag}");
        }
        // More lags than samples: nothing to add up.
        assert_eq!(autocorrelation(&[2.0, 3.0], 3), [13.0, 6.0, 0.0, 0.0]);
    }

    /// The quick way against whole numbers: every order, shifts 0 to 15,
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
            for (sample_bits, coef_bits) in [(25, 15), (25, 8), (17, 15), (8, 12)] {
                let shift = (order as u32 * 7 + coef_bits) % 16;
                let samples: Vec<i32> = (0..order + 43).map(|_| next(sample_bits)).collect();
                let coefs: Vec<i32> = (0..order).map(|_| next(coef_bits)).collect();
                let real: Vec<f64> = samples.iter().map(|&s| f64::from(s)).collect();
                assert_eq!(
                    residual(&samples, &real, 1 << (sample_bits - 1), &coefs, shift),
                    residual_checked(&samples, &coefs, shift),
                    "order {order}, {sample_bits} bits, shift {shift}"
                );
            }
        }
        // Too large for 32 bits.
        let samples = [1 << 24; 3];
        assert_eq!(residual(&samples, &[f64::from(1 << 24); 3], 1 << 24, &[-(1 << 14)], 0), None);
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
