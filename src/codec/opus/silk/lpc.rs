//! Filters of the short-term prediction: from line spectral frequencies to
//! coefficients (RFC 6716, section 4.2.7.5.6 to 4.2.7.5.8, with RFC 8251,
//! section 6), and the filter that takes the prediction out again.

use super::fixed::{invert, mul32, mul_high, round_shift, round_shift64, saturate16};
use super::tables::COSINES;

/// The longest filter, for wide band. Narrow and medium band have 10
/// coefficients.
pub(super) const MAX_ORDER: usize = 16;

/// Coefficients in Q12. The first `order` are used.
pub(super) type Filter = [i16; MAX_ORDER];

/// The coefficients of a stable filter for frequencies in Q15, in rising order.
pub(super) fn from_nlsf(nlsf: &[i16]) -> Filter {
    /// The order in which the frequencies are multiplied in, which keeps the
    /// rounding errors small (table 27).
    static ORDER_16: [u8; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    static ORDER_10: [u8; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];
    let order = nlsf.len();
    let places: &[u8] = if order == 16 { &ORDER_16 } else { &ORDER_10 };

    // -2 * cos() of each frequency, in Q16.
    let mut cosines = [0; MAX_ORDER];
    for (&frequency, &place) in nlsf.iter().zip(places) {
        let frequency = i32::from(frequency);
        let index = (frequency >> 8) as usize;
        let start = i32::from(COSINES[index]);
        let step = i32::from(COSINES[index + 1]) - start;
        cosines[usize::from(place)] = round_shift((start << 8) + step * (frequency & 0xff), 4);
    }
    let even = polynomial(&cosines[..order], 0);
    let odd = polynomial(&cosines[..order], 1);

    // The two polynomials together make the filter, in Q17.
    let half = order / 2;
    let mut exact = [0i32; MAX_ORDER];
    for k in 0..half {
        let sum = even[k + 1].wrapping_add(even[k]);
        let difference = odd[k + 1].wrapping_sub(odd[k]);
        exact[k] = difference.wrapping_neg().wrapping_sub(sum);
        exact[order - 1 - k] = difference.wrapping_sub(sum);
    }
    let exact = &mut exact[..order];

    // First make the coefficients fit in 16 bits, ten times at most.
    let mut fits = false;
    for _ in 0..10 {
        let (index, largest) = exact
            .iter()
            .map(|value| value.wrapping_abs())
            .enumerate()
            .fold((0, 0), |best, next| if next.1 > best.1 { next } else { best });
        let largest = round_shift(largest, 5);
        if largest <= i32::from(i16::MAX) {
            fits = true;
            break;
        }
        let largest = largest.min(163_838);
        let chirp = 65470
            - ((largest - i32::from(i16::MAX)) << 14) / ((largest * (index as i32 + 1)) >> 2);
        widen_exact(exact, chirp);
    }
    let mut filter = [0i16; MAX_ORDER];
    for (value, exact) in filter.iter_mut().zip(exact.iter_mut()) {
        if fits {
            *value = round_shift(*exact, 5) as i16;
        } else {
            *value = saturate16(round_shift(*exact, 5));
            *exact = i32::from(*value) << 5;
        }
    }

    // Then make it stable: its gain must stay under 10000.
    for round in 0..16 {
        if inverse_gain(&filter[..order]) >= 107_374 {
            break;
        }
        widen_exact(exact, 65536 - (2 << round));
        for (value, &exact) in filter.iter_mut().zip(exact.iter()) {
            *value = round_shift(exact, 5) as i16;
        }
    }
    filter
}

/// Multiplies out every other frequency's `1 - 2 cos(w) z^-1 + z^-2`, from the
/// one at `first` on. The result is symmetric; only its first half is worked out.
fn polynomial(cosines: &[i32], first: usize) -> [i32; MAX_ORDER / 2 + 1] {
    let half = cosines.len() / 2;
    let mut result = [0i32; MAX_ORDER / 2 + 1];
    let times = |a: i32, b: i32| round_shift64(i64::from(a) * i64::from(b), 16) as i32;
    result[0] = 1 << 16;
    result[1] = -cosines[first];
    for k in 1..half {
        let cosine = cosines[first + 2 * k];
        result[k + 1] = (result[k - 1] << 1).wrapping_sub(times(cosine, result[k]));
        for n in (2..=k).rev() {
            result[n] = result[n]
                .wrapping_add(result[n - 2])
                .wrapping_sub(times(cosine, result[n - 1]));
        }
        result[1] = result[1].wrapping_sub(cosine);
    }
    result
}

/// Takes the resonances down a little: each coefficient is multiplied by one more
/// power of `chirp`, in Q16.
fn widen_exact(filter: &mut [i32], mut chirp: i32) {
    let step = chirp - 65536;
    for value in filter {
        *value = mul32(chirp, *value);
        chirp += round_shift(chirp.wrapping_mul(step), 16);
    }
}

/// The same for coefficients in Q12.
pub(super) fn widen(filter: &mut [i16], mut chirp: i32) {
    let step = chirp - 65536;
    for value in filter {
        *value = round_shift(chirp.wrapping_mul(i32::from(*value)), 16) as i16;
        chirp += round_shift(chirp.wrapping_mul(step), 16);
    }
}

/// One over the gain of the filter, in Q30, or 0 if it is not stable (section
/// 4.2.7.5.8). Works back from the last coefficient to the reflection
/// coefficients.
pub(super) fn inverse_gain(filter: &[i16]) -> i32 {
    /// 0.99975 in Q24.
    const LIMIT: i32 = 16_773_022;
    if filter.iter().map(|&value| i32::from(value)).sum::<i32>() >= 4096 {
        return 0;
    }
    let mut current = [0i32; MAX_ORDER];
    for (value, &coefficient) in current.iter_mut().zip(filter) {
        *value = i32::from(coefficient) << 12;
    }
    let mut gain = 1i32 << 30;
    for k in (0..filter.len()).rev() {
        if !(-LIMIT..=LIMIT).contains(&current[k]) {
            return 0;
        }
        let reflection = -(current[k] << 7);
        let rest = (1 << 30) - mul_high(reflection, reflection);
        gain = mul_high(gain, rest) << 2;
        if k == 0 {
            break;
        }
        let shift = 32 - rest.leading_zeros();
        let factor = invert(rest, shift as i32 + 30);
        let old = current;
        for n in 0..k {
            let product = i64::from(old[k - 1 - n]) * i64::from(reflection);
            let value = old[n].saturating_sub(round_shift64(product, 31) as i32);
            let value = round_shift64(i64::from(value) * i64::from(factor), shift);
            // RFC 8251, section 6: a filter whose numbers get this large is not
            // stable either.
            let Ok(value) = i32::try_from(value) else {
                return 0;
            };
            current[n] = value;
        }
    }
    gain
}

/// What is left of `input` after its prediction. The first `filter.len()` samples
/// of `output` have no full history, and are zero.
pub(super) fn residual(filter: &[i16], input: &[i16], output: &mut [i16]) {
    let order = filter.len();
    output[..order].fill(0);
    for (window, value) in input.windows(order + 1).zip(&mut output[order..]) {
        // The sum may wrap round and come back: the reference counts on it.
        let predicted = window[..order]
            .iter()
            .rev()
            .zip(filter)
            .fold(0i32, |sum, (&sample, &weight)| {
                sum.wrapping_add(i32::from(sample) * i32::from(weight))
            });
        let rest = (i32::from(window[order]) << 12).wrapping_sub(predicted);
        *value = saturate16(round_shift(rest, 12));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gains_of_simple_filters() {
        // Without a prediction the gain is 1.
        assert_eq!(inverse_gain(&[0; 10]), 1 << 30);
        // One coefficient a: 1 - a^2. A half gives 3/4.
        let mut filter = [0; 10];
        filter[0] = 2048;
        assert!((inverse_gain(&filter) - 3 * (1 << 28)).abs() < 8);
        // From 1 on it is not stable, with either sign.
        filter[0] = 4096;
        assert_eq!(inverse_gain(&filter), 0);
        filter[0] = -4096;
        assert_eq!(inverse_gain(&filter), 0);
        // Numbers that get out of hand on the way (RFC 8251, section 6).
        assert_eq!(inverse_gain(&[-32768, 32767, -32768, 32767, -32768, 32767, 0, 4000]), 0);
    }

    #[test]
    fn residual_takes_the_prediction_out() {
        // Every sample is half of the one before, so nothing is left.
        let input = [16384, 8192, 4096, 2048, 1024, 512];
        let mut output = [1; 6];
        residual(&[2048, 0], &input, &mut output);
        assert_eq!(output, [0; 6]);
        residual(&[0, 4096], &input, &mut output);
        assert_eq!(output, [0, 0, 4096 - 16384, 2048 - 8192, 1024 - 4096, 512 - 2048]);
    }
}
