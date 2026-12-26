//! The fixed-point arithmetic SILK is defined in: RFC 6716 gives its parameters
//! and filters as integer steps (section 4.2), and the ones here are those of
//! the RFC's `silk/macros.h`, `silk/Inlines.h`, `silk/log2lin.c` and
//! `silk/sum_sqr_shift.c`.
//!
//! The C code relies on 32-bit sums wrapping round. Only damaged streams get
//! that far, but they must not stop the decoder, so these wrap too.

/// `a * b / 2^16`, rounded down, `b` having 16 bits.
#[inline(always)]
pub(super) fn mul16(a: i32, b: i16) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 16) as i32
}

/// `a * b / 2^16`, rounded down, of two 32-bit numbers.
#[inline(always)]
pub(super) fn mul32(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 16) as i32
}

/// The top half of the 64-bit product.
#[inline(always)]
pub(super) fn mul_high(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 32) as i32
}

/// `a / 2^shift`, rounded to the nearest, halves up.
#[inline(always)]
pub(super) fn round_shift(a: i32, shift: u32) -> i32 {
    if shift == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (shift - 1)) + 1) >> 1
    }
}

/// `round_shift` for 64 bits.
#[inline(always)]
pub(super) fn round_shift64(a: i64, shift: u32) -> i64 {
    if shift == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (shift - 1)) + 1) >> 1
    }
}

#[inline(always)]
pub(super) fn saturate16(a: i32) -> i16 {
    a.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// `a << shift`, stopping at the largest and smallest number.
fn saturating_shift(a: i32, shift: u32) -> i32 {
    let limit = |x: i64| x.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    limit(i64::from(a) << shift.min(31))
}

/// Shifts right, or left if `shift` is negative.
fn scale(a: i32, shift: i32) -> i32 {
    match shift {
        ..=0 => saturating_shift(a, shift.unsigned_abs()),
        1..=31 => a >> shift,
        _ => 0,
    }
}

/// How far a number can be shifted left before it changes its sign. 0 for the
/// numbers that cannot, and for 0.
fn headroom(a: i32) -> i32 {
    (a.unsigned_abs().leading_zeros() as i32 - 1).clamp(0, 30)
}

/// About `a / b * 2^q`. `b` is not 0.
pub(super) fn divide(a: i32, b: i32, q: i32) -> i32 {
    let (a_shift, b_shift) = (headroom(a), headroom(b));
    let mut rest = a << a_shift;
    let divisor = b << b_shift;
    // A first guess with 14 bits, then once more for what it left.
    let inverse = ((i32::MAX >> 2) / (divisor >> 16)) as i16;
    let mut result = mul16(rest, inverse);
    rest = rest.wrapping_sub(mul_high(divisor, result) << 3);
    result = result.wrapping_add(mul16(rest, inverse));
    scale(result, 29 + a_shift - b_shift - q)
}

/// About `2^q / b`. `b` is not 0.
pub(super) fn invert(b: i32, q: i32) -> i32 {
    let shift = headroom(b);
    let divisor = b << shift;
    let inverse = ((i32::MAX >> 2) / (divisor >> 16)) as i16;
    let error = (1i32 << 29).wrapping_sub(mul16(divisor, inverse)) << 3;
    let result = (i32::from(inverse) << 16).wrapping_add(mul32(error, i32::from(inverse)));
    scale(result, 61 - shift - q)
}

/// About the square root.
pub(super) fn square_root(a: i32) -> i32 {
    if a <= 0 {
        return 0;
    }
    let zeros = a.leading_zeros();
    // The seven bits after the leading one.
    let fraction = (a as u32).rotate_right((24 - zeros as i32).rem_euclid(32) as u32) & 0x7f;
    let start = if zeros & 1 == 1 { 32768 } else { 46214 };
    let root = start >> (zeros >> 1);
    root + mul16(root, (213 * fraction) as i16)
}

/// About `2^(a / 128)`.
pub(super) fn exp2(a: i32) -> i32 {
    if a < 0 {
        return 0;
    }
    let whole = 1i32 << (a >> 7).min(30);
    let fraction = a & 0x7f;
    let curve = fraction + mul16(fraction * (128 - fraction), -174);
    if a < 2048 {
        whole + ((whole * curve) >> 7)
    } else {
        whole.wrapping_add((whole >> 7).wrapping_mul(curve))
    }
}

/// The sum of squares, shifted right so far that two bits are left over, and
/// that shift.
pub(super) fn energy(samples: &[i16]) -> (i32, u32) {
    // The reference shifts as it goes along, by two bits each time the sum fills
    // up. Rounding differs a little from a single shift at the end, but only the
    // concealment of losses uses this.
    let sum: i64 = samples
        .iter()
        .map(|&x| i64::from(x) * i64::from(x))
        .sum();
    let mut shift = 0;
    while sum >> shift >= 1 << 30 {
        shift += 2;
    }
    ((sum >> shift) as i32, shift)
}

/// The next random number. They are part of the format: they decide the sign of
/// the excitation.
#[inline(always)]
pub(super) fn next_random(seed: i32) -> i32 {
    seed.wrapping_mul(196_314_165).wrapping_add(907_633_515)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// These are approximations, so their errors are part of the format. The
    /// expected numbers are those of the RFC's `silk/Inlines.h` and `log2lin.c`.
    #[test]
    fn approximations_match_the_reference() {
        for (a, expected) in [
            (-5, 0),
            (0, 0),
            (1, 1),
            (2, 1),
            (100, 9),
            (65535, 254),
            (1 << 20, 1024),
            (123_456_789, 11040),
            (i32::MAX, 46293),
        ] {
            assert_eq!(square_root(a), expected, "root of {a}");
        }
        for (a, b, q, expected) in [
            (1 << 16, 3, 16, 1_431_655_764),
            (123_456_789, 1 << 20, 16, 7_716_049),
            (-77777, 12345, 16, -412_896),
            (5, 1 << 29, 30, 9),
            (1 << 30, 3, 0, 357_913_941),
            (7, -9, 20, -815_560),
        ] {
            assert_eq!(divide(a, b, q), expected, "{a} / {b}");
        }
        for (b, q, expected) in [
            (65536, 47, i32::MAX - 1),
            (81920, 47, 1_717_986_918),
            (i32::MAX, 46, 32768),
            (1234, 30, 870_131),
        ] {
            assert_eq!(invert(b, q), expected, "1 / {b}");
        }
        for (a, expected) in [
            (-1, 0),
            (0, 1),
            (64, 1),
            (1000, 225),
            (2047, 65024),
            (2048, 65536),
            (3000, 11_337_728),
            (3967, 2_130_706_432),
        ] {
            assert_eq!(exp2(a), expected, "2 to the {a}/128");
        }
    }

    #[test]
    fn halves_round_up() {
        for (a, shift, expected) in [(3, 1, 2), (-3, 1, -1), (24, 4, 2), (23, 4, 1), (-24, 4, -1)] {
            assert_eq!(round_shift(a, shift), expected);
            assert_eq!(round_shift64(a.into(), shift), i64::from(expected));
        }
    }

    #[test]
    fn energies_leave_two_bits() {
        assert_eq!(energy(&[3, -4]), (25, 0));
        assert_eq!(energy(&[]), (0, 0));
        let (sum, shift) = energy(&[i16::MIN; 320]);
        assert_eq!((sum, shift), (320 << 20, 10));
    }
}
