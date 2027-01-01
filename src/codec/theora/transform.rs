//! The inverse transform (7.9.3), and adding its result to the prediction.
//!
//! The specification works with 32 bits, but drops all above 16 wherever they
//! could make a difference. So 16 bits that wrap around give the same.

/// The first transform goes along the rows, the second along the columns. Each
/// works on eight at once, so the first one wants rows and columns exchanged:
/// `[column][row]`.
pub type Block = [[i16; 8]; 8];

/// `x * factor >> 16`, for the factors of table 7.65. Those above 32767 have more
/// than 15 bits: 65536 is taken off them and `x` added again.
#[inline(always)]
fn times(x: i16, factor: i32) -> i16 {
    if factor > 32767 {
        x.wrapping_add(((i32::from(x) * (factor - 65536)) >> 16) as i16)
    } else {
        ((i32::from(x) * factor) >> 16) as i16
    }
}

const C1: i32 = 64277;
const C2: i32 = 60547;
const C3: i32 = 54491;
const C4: i32 = 46341;
const C5: i32 = 36410;
const C6: i32 = 25080;
const C7: i32 = 12785;

/// Section 7.9.3.1 for eight at once. Only the first `USED` inputs are not 0.
#[inline(always)]
fn pass<const USED: usize>(y: &Block) -> Block {
    let mut out = [[0; 8]; 8];
    for i in 0..8 {
        let y = |number: usize| if number < USED { y[number][i] } else { 0 };
        let even = times(y(0).wrapping_add(y(4)), C4);
        let odd = times(y(0).wrapping_sub(y(4)), C4);
        let a = times(y(2), C6).wrapping_sub(times(y(6), C2));
        let b = times(y(2), C2).wrapping_add(times(y(6), C6));
        let c = times(y(1), C7).wrapping_sub(times(y(7), C1));
        let d = times(y(5), C3).wrapping_sub(times(y(3), C5));
        let e = times(y(5), C5).wrapping_add(times(y(3), C3));
        let f = times(y(1), C1).wrapping_add(times(y(7), C7));
        let c_d = c.wrapping_add(d);
        let d = times(c.wrapping_sub(d), C4);
        let f_e = f.wrapping_add(e);
        let e = times(f.wrapping_sub(e), C4);
        let (t0, t3) = (even.wrapping_add(b), even.wrapping_sub(b));
        let (t1, t2) = (odd.wrapping_add(a), odd.wrapping_sub(a));
        let (t6, t5) = (e.wrapping_add(d), e.wrapping_sub(d));
        out[0][i] = t0.wrapping_add(f_e);
        out[1][i] = t1.wrapping_add(t6);
        out[2][i] = t2.wrapping_add(t5);
        out[3][i] = t3.wrapping_add(c_d);
        out[4][i] = t3.wrapping_sub(c_d);
        out[5][i] = t2.wrapping_sub(t5);
        out[6][i] = t1.wrapping_sub(t6);
        out[7][i] = t0.wrapping_sub(f_e);
    }
    out
}

/// Exchanges rows and columns, in three rounds of interleaving two rows each.
#[inline(always)]
pub fn turned(rows: &Block) -> Block {
    #[inline(always)]
    fn round(rows: &Block) -> Block {
        let mut out = [[0; 8]; 8];
        for pair in 0..4 {
            for i in 0..4 {
                out[2 * pair][2 * i] = rows[pair][i];
                out[2 * pair][2 * i + 1] = rows[pair + 4][i];
                out[2 * pair + 1][2 * i] = rows[pair][i + 4];
                out[2 * pair + 1][2 * i + 1] = rows[pair + 4][i + 4];
            }
        }
        out
    }
    round(&round(&round(rows)))
}

/// The differences to the prediction. Only the first `USED` rows and columns of
/// the coefficients are not 0.
///
/// The specification has 2048 where this has 2047, which is far beyond any
/// difference between two samples.
#[inline(always)]
pub fn inverse<const USED: usize>(coefficients: &Block) -> Block {
    let mut rows = pass::<USED>(&turned(&pass::<USED>(coefficients)));
    for value in rows.as_flattened_mut() {
        *value = value.saturating_add(8) >> 4;
    }
    rows
}

/// Adds differences to the eight lines from the start of `samples` on.
#[inline(always)]
pub fn add(samples: &mut [u8], stride: usize, differences: &Block) {
    let samples = &mut samples[..7 * stride + 8];
    for (line, differences) in differences.iter().enumerate() {
        for (sample, &difference) in samples[line * stride..][..8].iter_mut().zip(differences) {
            *sample = i16::from(*sample).saturating_add(difference).clamp(0, 255) as u8;
        }
    }
}

/// The same with one difference for all samples.
#[inline(always)]
pub fn add_one(samples: &mut [u8], stride: usize, difference: i16) {
    // As bytes, the part that is added and the part that is taken off.
    let up = difference.clamp(0, 255) as u8;
    let down = difference.saturating_neg().clamp(0, 255) as u8;
    let samples = &mut samples[..7 * stride + 8];
    for line in 0..8 {
        for sample in &mut samples[line * stride..][..8] {
            *sample = sample.saturating_add(up).saturating_sub(down);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avx2::{self, Kernel};

    /// The steps of section 7.9.3.1 as they are written.
    fn pass_of_the_specification(y: [i32; 8]) -> [i32; 8] {
        let cut = |x: i32| i32::from(x as i16);
        let [c3, c4, c6, c7] = [54491, 46341, 25080, 12785];
        let [s3, s6, s7] = [36410, 60547, 64277];
        let times = |factor: i32, x: i32| ((i64::from(factor) * i64::from(x)) >> 16) as i32;
        let mut t = [0; 8];
        t[0] = times(c4, cut(y[0] + y[4]));
        t[1] = times(c4, cut(y[0] - y[4]));
        t[2] = times(c6, y[2]) - times(s6, y[6]);
        t[3] = times(s6, y[2]) + times(c6, y[6]);
        t[4] = times(c7, y[1]) - times(s7, y[7]);
        t[5] = times(c3, y[5]) - times(s3, y[3]);
        t[6] = times(s3, y[5]) + times(c3, y[3]);
        t[7] = times(s7, y[1]) + times(c7, y[7]);
        let r = t[4] + t[5];
        t[5] = times(c4, cut(t[4] - t[5]));
        t[4] = r;
        let r = t[7] + t[6];
        t[6] = times(c4, cut(t[7] - t[6]));
        t[7] = r;
        (t[0], t[3]) = (t[0] + t[3], t[0] - t[3]);
        (t[1], t[2]) = (t[1] + t[2], t[1] - t[2]);
        (t[6], t[5]) = (t[6] + t[5], t[6] - t[5]);
        [
            t[0] + t[7],
            t[1] + t[6],
            t[2] + t[5],
            t[3] + t[4],
            t[3] - t[4],
            t[2] - t[5],
            t[1] - t[6],
            t[0] - t[7],
        ]
        .map(cut)
    }

    fn inverse_of_the_specification(coefficients: &Block) -> Block {
        let mut rows = [[0; 8]; 8];
        for (row, out) in rows.iter_mut().enumerate() {
            *out = pass_of_the_specification(std::array::from_fn(|column| coefficients[column][row].into()));
        }
        let mut out = [[0; 8]; 8];
        for column in 0..8 {
            let sums = pass_of_the_specification(std::array::from_fn(|row| rows[row][column]));
            for (row, sum) in sums.into_iter().enumerate() {
                out[row][column] = ((sum + 8) >> 4).min(2047) as i16;
            }
        }
        out
    }

    struct Inverse<'a>(&'a Block);

    impl Kernel for Inverse<'_> {
        type Output = Block;

        #[inline(always)]
        fn run(self) -> Block {
            inverse::<8>(self.0)
        }
    }

    /// Coefficients of every size, also those that overflow.
    #[test]
    fn the_transform_is_the_one_of_the_specification() {
        let mut state = 1u32;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for round in 0..3000 {
            let used = if round % 3 == 0 { 4 } else { 8 };
            let mut block = [[0; 8]; 8];
            for _ in 0..1 + random() % 20 {
                let (x, y) = (random() as usize % used, random() as usize % used);
                block[x][y] = (random() as i16) >> (random() % 16);
            }
            let expected = inverse_of_the_specification(&block);
            assert_eq!(inverse::<8>(&block), expected, "{block:?}");
            assert_eq!(avx2::run(Inverse(&block)), expected);
            if used == 4 {
                assert_eq!(inverse::<4>(&block), expected);
            }
        }
    }

    #[test]
    fn differences_are_added_within_the_range_of_samples() {
        for difference in [-32768, -300, -255, -7, 0, 9, 255, 256, 32767i16] {
            let before: [u8; 80] = std::array::from_fn(|i| (i * 53) as u8);
            let (mut one, mut all) = (before, before);
            add_one(&mut one, 10, difference);
            add(&mut all, 10, &[[difference; 8]; 8]);
            assert_eq!(one, all);
            for (i, (&before, &after)) in before.iter().zip(&one).enumerate() {
                let sum = (i32::from(before) + i32::from(difference)).clamp(0, 255);
                assert_eq!(i32::from(after), if i % 10 < 8 { sum } else { before.into() });
            }
        }
    }
}
