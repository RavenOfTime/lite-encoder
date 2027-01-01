//! What the range extension does to residual samples before they are added to
//! the prediction (8.6.5, 8.6.6).
//!
//! No number here gets out of hand, even in a damaged stream: a coefficient
//! that no transform changes is clipped to 23 bits and a residual sample has at
//! most 24, so the sum of a row or column of 32 has 29 at most.

use super::sample::Coefficient;

/// Residual differential pulse code modulation (8.6.5): each sample of a block
/// of `size` by `size` was coded as the difference from the one before, to its
/// left, or with `down` above it.
pub fn accumulate<C: Coefficient>(block: &mut [C], size: usize, down: bool) {
    if down {
        let mut sums = [0; 32];
        for row in block.chunks_exact_mut(size) {
            for (value, sum) in row.iter_mut().zip(&mut sums) {
                *sum += value.to_i32();
                *value = C::nearest(*sum);
            }
        }
    } else {
        for row in block.chunks_exact_mut(size) {
            let mut sum = 0;
            for value in row {
                sum += value.to_i32();
                *value = C::nearest(sum);
            }
        }
    }
}

/// Cross-component prediction (8.6.6): adds `scale` eighths of the residual
/// `luma` to that of a chroma block. `scale` is `ResScaleVal`, from -8 to 8.
pub fn add_luma<C: Coefficient>(block: &mut [C], luma: &[C], scale: i32, [luma_depth, chroma_depth]: [u32; 2]) {
    if luma_depth == chroma_depth {
        for (value, luma) in block.iter_mut().zip(luma) {
            *value = C::nearest(value.to_i32() + ((scale * luma.to_i32()) >> 3));
        }
    } else {
        for (value, luma) in block.iter_mut().zip(luma) {
            let luma = (i64::from(luma.to_i32()) << chroma_depth) >> luma_depth;
            // Up to 8 times as much for each bit chroma has more, so it is
            // clipped. No sample has that many bits.
            let more = ((i64::from(scale) * luma) >> 3).clamp(-1 << 28, 1 << 28);
            *value = C::nearest(value.to_i32() + more as i32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::noise::Noise;
    use super::*;

    #[test]
    fn differences_add_up_along_rows_and_columns() {
        let mut noise = Noise::new(5);
        for size in [4, 8, 16, 32] {
            let block: Vec<i16> = (0..size * size).map(|_| noise.between(-900, 900) as i16).collect();
            for down in [false, true] {
                // (8-322) and (8-323), sample by sample.
                let mut expected: Vec<i32> = block.iter().copied().map(i32::from).collect();
                for y in 0..size {
                    for x in 0..size {
                        if down && y > 0 {
                            expected[y * size + x] += expected[(y - 1) * size + x];
                        } else if !down && x > 0 {
                            expected[y * size + x] += expected[y * size + x - 1];
                        }
                    }
                }
                let mut short = block.clone();
                accumulate(&mut short, size, down);
                assert!(short.iter().zip(&expected).all(|(&a, &b)| i32::from(a) == b), "{size}, {down}");
                let mut long: Vec<i32> = block.iter().copied().map(i32::from).collect();
                accumulate(&mut long, size, down);
                assert_eq!(long, expected, "{size}, {down}");
            }
        }
    }

    #[test]
    fn a_sum_past_the_end_of_the_type_comes_back() {
        let mut block = [0i16; 16];
        block[..4].copy_from_slice(&[30000, 30000, -30000, -30000]);
        accumulate(&mut block, 4, false);
        assert_eq!(block[..4], [30000, 32767, 30000, 0]);
    }

    #[test]
    fn chroma_gets_its_share_of_luma() {
        let luma = [7, -7, 800, -1];
        let shares = |scale, depths| {
            let mut block = [1, 1, 1, 1];
            add_luma(&mut block, &luma, scale, depths);
            block
        };
        assert_eq!(shares(8, [8, 8]), [8, -6, 801, 0]);
        // Rounded down, not towards 0.
        assert_eq!(shares(1, [10, 10]), [1, 0, 101, 0]);
        assert_eq!(shares(-2, [8, 8]), [-1, 2, -199, 1]);
        // 4 bits more, 2 bits fewer.
        assert_eq!(shares(4, [8, 12]), [57, -55, 6401, -7]);
        assert_eq!(shares(4, [10, 8]), [1, 0, 101, 0]);
        let mut short = [1i16; 4];
        add_luma(&mut short, &luma.map(|value| value as i16), -8, [8, 12]);
        assert_eq!(short, [-111, 113, -12799, 17]);
    }
}
