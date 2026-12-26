//! Fast sums, and a fast logarithm and power of two for the ear model, which
//! needs thousands of them per frame and no more than four digits.

/// `log2(x)` for positive, normal `x`, within 2e-4.
#[inline(always)]
pub(crate) fn log2(x: f32) -> f32 {
    let bits = x.to_bits();
    let exponent = (bits >> 23) as i32 - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    // A minimax fit of log2(m) / (m - 1) for m in 1 to 2.
    let p = 3.115_790_9 + m * (-3.324_199 + m * (2.598_845_2 + m * (-1.231_530_3 + m * (0.318_212_4 - 0.034_436_006 * m))));
    p * (m - 1.0) + exponent as f32
}

/// `2^x` for `x` within ±126, to 2e-4 of its value.
#[inline(always)]
pub(crate) fn exp2(x: f32) -> f32 {
    let x = x.clamp(-126.0, 126.0);
    // Shift the whole part into the low bits of a large number's mantissa.
    let shifted = x + 12_582_912.0;
    let whole = shifted.to_bits().wrapping_sub(0x4b40_0000);
    let f = x - (shifted - 12_582_912.0);
    let p = 1.0 + f * (std::f32::consts::LN_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * 0.009_618_13)));
    f32::from_bits(whole.wrapping_add(127) << 23) * p
}

/// The sum of `term` over two equally long slices, added up in eight lanes so
/// that the compiler can use vector instructions.
#[inline(always)]
pub(crate) fn sum_of(a: &[f32], b: &[f32], term: impl Fn(f32, f32) -> f32) -> f32 {
    let mut sums = [0.0f32; 8];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += term(a[i], b[i]);
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(&a, &b)| term(a, b)).sum();
    sums.iter().sum::<f32>() + rest
}

/// The sum of a slice.
#[inline(always)]
pub(crate) fn sum(x: &[f32]) -> f32 {
    sum_of(x, x, |x, _| x)
}

/// The sum of the squares of a slice.
#[inline(always)]
pub(crate) fn energy(x: &[f32]) -> f32 {
    sum_of(x, x, |x, _| x * x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_take_every_value_once() {
        for count in 0..40 {
            let x: Vec<f32> = (0..count).map(|i| (1 + i) as f32).collect();
            let n = count as f32;
            assert_eq!(sum(&x), n * (n + 1.0) / 2.0);
            assert_eq!(energy(&x), n * (n + 1.0) * (2.0 * n + 1.0) / 6.0);
        }
    }

    #[test]
    fn close_to_the_exact_functions() {
        let mut x = 1.3e-30f32;
        while x < 1e30 {
            assert!((log2(x) - x.log2()).abs() < 2e-4, "log2({x}) = {}", log2(x));
            x *= 1.037;
        }
        let mut y = -100.0f32;
        while y < 100.0 {
            assert!((exp2(y) / y.exp2() - 1.0).abs() < 2e-4, "exp2({y}) = {}", exp2(y));
            y += 0.0173;
        }
    }
}
