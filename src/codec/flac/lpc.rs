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

/// Autocorrelation of `samples` times `window` at lags 0 to `max_lag`.
pub fn autocorrelation(samples: &[i32], window: &[f64], max_lag: usize) -> Vec<f64> {
    let windowed: Vec<f64> = samples
        .iter()
        .zip(window)
        .map(|(&s, &w)| f64::from(s) * w)
        .collect();
    (0..=max_lag)
        .map(|lag| {
            windowed
                .iter()
                .zip(windowed.iter().skip(lag))
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// Predictors of every order from 1 up to `max_order` (fewer if the signal
/// is fully predicted earlier): entry `k` holds the `k + 1` coefficients,
/// the first weighing the previous sample.
pub fn levinson_durbin(autoc: &[f64], max_order: usize) -> Vec<Vec<f64>> {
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
        predictors.push(coefs.clone());
        error *= 1.0 - reflection * reflection;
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
/// on, or `None` if a value does not fit in 32 bits.
pub fn residual(samples: &[i32], coefs: &[i32], shift: u32) -> Option<Vec<i32>> {
    let order = coefs.len();
    let mut out = Vec::with_capacity(samples.len().saturating_sub(order));
    for i in order..samples.len() {
        let sum: i64 = coefs
            .iter()
            .zip(samples[i - order..i].iter().rev())
            .map(|(&c, &s)| i64::from(c) * i64::from(s))
            .sum();
        out.push(i32::try_from(i64::from(samples[i]) - (sum >> shift)).ok()?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_a_sine() {
        let signal: Vec<i32> = (0..1024)
            .map(|i| (10_000.0 * (i as f64 * 0.05).sin()).round() as i32)
            .collect();
        let window = welch_window(signal.len());
        let autoc = autocorrelation(&signal, &window, 8);
        let predictors = levinson_durbin(&autoc, 8);
        assert_eq!(predictors.len(), 8);
        // A sine obeys s[n] = 2 cos(w) s[n-1] - s[n-2].
        let second = &predictors[1];
        assert!((second[0] - 2.0 * 0.05f64.cos()).abs() < 0.01, "{second:?}");
        assert!((second[1] + 1.0).abs() < 0.01, "{second:?}");
        let (coefs, shift) = quantize(second, 15);
        assert!(coefs.iter().all(|c| c.abs() < 1 << 14));
        let residual = residual(&signal, &coefs, shift).unwrap();
        assert!(residual.iter().all(|r| r.abs() <= 4), "{:?}", &residual[..16]);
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
