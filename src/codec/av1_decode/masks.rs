//! Combining two predictions: the average and the weights by distance
//! (7.11.3.1, 7.11.3.15), and the masks from wedges (7.11.3.11), from the
//! difference of the predictions (7.11.3.12) and for an intra prediction
//! (7.11.3.13) with their blending (7.11.3.14, 7.11.3.10).

use std::sync::OnceLock;

use super::inter::BIAS;
use super::inter_info::Wedge;
use super::inter_tables::*;
use super::tables::*;

/// `MASK_MASTER_SIZE` (3).
const MASTER: usize = 64;
/// `MAX_SB_SIZE` (3).
const MAX_SB_SIZE: usize = 128;
/// `MAX_FRAME_DISTANCE` (3).
const MAX_FRAME_DISTANCE: u32 = 31;

/// `WedgeMasks` for one block size: 16 wedges with sign 0, then with sign 1.
type SizeMasks = Vec<u8>;

/// The wedge mask of a block in rows as wide as the block (7.11.3.11).
pub fn wedge_mask(size: usize, wedge: Wedge) -> &'static [u8] {
    static MASKS: OnceLock<Vec<SizeMasks>> = OnceLock::new();
    let masks = &MASKS.get_or_init(wedge_masks)[size];
    let (w4, h4) = block_size4(size);
    let area = w4 * h4 * 16;
    let number = usize::from(wedge.sign) * 16 + usize::from(wedge.index & 15);
    &masks[number * area..][..area]
}

/// `initialise_wedge_mask_table()` (7.11.3.11), by block size.
fn wedge_masks() -> Vec<SizeMasks> {
    let master = master_masks();
    let of_size = |size: usize| {
        if !HAS_WEDGES[size] {
            return Vec::new();
        }
        let (w4, h4) = block_size4(size);
        let (w, h) = (w4 * 4, h4 * 4);
        // block_shape(): tall, wide or square.
        let shape = if h > w { 0 } else { 1 + usize::from(h == w) };
        let mut masks = [Vec::new(), Vec::new()];
        for (direction, x, y) in WEDGE_CODEBOOK[shape] {
            let master = &master[usize::from(direction)];
            let left = MASTER / 2 - ((usize::from(x) * w) >> 3);
            let top = MASTER / 2 - ((usize::from(y) * h) >> 3);
            let sample = |row: usize, col: usize| master[top + row][left + col];
            // The mean along the top and the left side decides which half
            // sign 0 stands for.
            let sum: usize = (0..w).map(|col| usize::from(sample(0, col))).sum::<usize>()
                + (1..h).map(|row| usize::from(sample(row, 0))).sum::<usize>();
            let mean = (sum + (w + h - 1) / 2) / (w + h - 1);
            let flip = usize::from(mean < 32);
            for row in 0..h {
                for col in 0..w {
                    masks[flip].push(sample(row, col));
                    masks[1 - flip].push(64 - sample(row, col));
                }
            }
        }
        masks.concat()
    };
    (0..HAS_WEDGES.len()).map(of_size).collect()
}

/// `MasterMask` (7.11.3.11), by direction.
fn master_masks() -> Vec<[[u8; MASTER]; MASTER]> {
    let mut master = vec![[[0; MASTER]; MASTER]; 6];
    let mut set = |direction: u8, row: usize, col: usize, value: u8| {
        master[usize::from(direction)][row][col] = value;
    };
    let place = |j: usize, shift: i32| (j as i32 - shift).clamp(0, MASTER as i32 - 1) as usize;
    for i in 0..MASTER {
        // The edge moves by one sample every second row.
        let shift = (MASTER / 4) as i32 - (i as i32 + 1) / 2;
        let line =
            if i % 2 == 0 { &WEDGE_MASTER_OBLIQUE_EVEN } else { &WEDGE_MASTER_OBLIQUE_ODD };
        for j in 0..MASTER {
            let oblique = line[place(j, shift)];
            let upright = WEDGE_MASTER_VERTICAL[j];
            set(WEDGE_OBLIQUE63, i, j, oblique);
            set(WEDGE_OBLIQUE27, j, i, oblique);
            set(WEDGE_OBLIQUE117, i, MASTER - 1 - j, 64 - oblique);
            set(WEDGE_OBLIQUE153, MASTER - 1 - j, i, 64 - oblique);
            set(WEDGE_VERTICAL, i, j, upright);
            set(WEDGE_HORIZONTAL, j, i, upright);
        }
    }
    master
}

/// The difference weight mask process (7.11.3.12).
pub fn difference_mask(
    first: &[u16],
    second: &[u16],
    bit_depth: u8,
    inverse: bool,
    mask: &mut [u8],
) {
    // InterPostRound and the bits above 8.
    let shift = post_round(bit_depth) + u32::from(bit_depth) - 8;
    let round = (1 << shift) >> 1;
    for ((mask, &a), &b) in mask.iter_mut().zip(first).zip(second) {
        // Both have the same bias.
        let difference = (i32::from(a as i16) - i32::from(b as i16)).abs();
        let m = (38 + ((difference + round) >> shift) / 16).min(64) as u8;
        *mask = if inverse { 64 - m } else { m };
    }
}

/// The intra mode variant mask process (7.11.3.13) for `w` by `h` samples.
pub fn inter_intra_mask(mode: u8, (w, h): (usize, usize), mask: &mut [u8]) {
    let scale = MAX_SB_SIZE / w.max(h);
    for (i, row) in mask.chunks_exact_mut(w).take(h).enumerate() {
        for (j, mask) in row.iter_mut().enumerate() {
            *mask = match mode {
                V_PRED => II_WEIGHTS_1D[i * scale],
                H_PRED => II_WEIGHTS_1D[j * scale],
                SMOOTH_PRED => II_WEIGHTS_1D[i.min(j) * scale],
                _ => 32,
            };
        }
    }
}

/// The mask of a subsampled plane from that of luma, whose rows have `w`
/// entries (7.11.3.14).
pub fn subsample(luma: &[u8], w: usize, (_, sub_y): (usize, usize), mask: &mut [u8]) {
    let rows = mask.chunks_exact_mut(w / 2).zip(luma.chunks_exact(w << sub_y));
    for (out, rows) in rows {
        let (first, second) = rows.split_at(w);
        let first = first.as_chunks::<2>().0;
        if sub_y == 0 {
            for (out, [a, b]) in out.iter_mut().zip(first) {
                *out = (a + b + 1) >> 1;
            }
            continue;
        }
        let second = second.as_chunks::<2>().0;
        for ((out, a), b) in out.iter_mut().zip(first).zip(second) {
            // Four entries of up to 64.
            let sum = u16::from(a[0]) + u16::from(a[1]) + u16::from(b[0]) + u16::from(b[1]);
            *out = ((sum + 2) >> 2) as u8;
        }
    }
}

/// The distance weights process (7.11.3.15): `FwdWeight` and `BckWeight`
/// from the distances of both references to the current frame.
pub fn distance_weights(distances: [i32; 2]) -> [i32; 2] {
    // The other way round than in the block.
    let [d1, d0] = distances.map(|d| d.unsigned_abs().min(MAX_FRAME_DISTANCE) as i32);
    let order = usize::from(d0 <= d1);
    let row = if d0 == 0 || d1 == 0 {
        3
    } else {
        (0..3)
            .find(|&i| {
                let c0 = QUANT_DIST_WEIGHT[i][order];
                let c1 = QUANT_DIST_WEIGHT[i][1 - order];
                if order == 1 { d0 * c0 > d1 * c1 } else { d0 * c0 < d1 * c1 }
            })
            .unwrap_or(3)
    };
    [QUANT_DIST_LOOKUP[row][order], QUANT_DIST_LOOKUP[row][1 - order]]
}

/// `InterPostRound` (7.11.3.2) for two references.
fn post_round(bit_depth: u8) -> u32 {
    if bit_depth == 12 { 2 } else { 4 }
}

/// How two predictions are put together into the picture. Both are in rows
/// as wide as the block, in the form of [`super::inter::Rounding`].
#[derive(Clone, Copy)]
pub struct Blend {
    pub bit_depth: u8,
    /// Samples in a row of the block.
    pub w: usize,
    /// Samples from one row of the picture to the next.
    pub out_stride: usize,
}

impl Blend {
    /// `COMPOUND_AVERAGE` (7.11.3.1).
    pub fn average(self, first: &[u16], second: &[u16], out: &mut [u16]) {
        if self.bit_depth > 8 {
            self.weighted(first, second, 1, |_| ([1; 8], [1; 8]), out);
            return;
        }
        let rows = first.chunks_exact(self.w).zip(second.chunks_exact(self.w));
        for (out, (first, second)) in out.chunks_mut(self.out_stride).zip(rows) {
            for ((out, &a), &b) in out[..self.w].iter_mut().zip(first).zip(second) {
                *out = ((a as i16 + b as i16 + 16) >> 5).clamp(0, 255) as u16;
            }
        }
    }

    /// `COMPOUND_DISTANCE` (7.11.3.1).
    pub fn distance(self, first: &[u16], second: &[u16], weights: [i32; 2], out: &mut [u16]) {
        let [a, b] = weights.map(|w| [w as i16; 8]);
        self.weighted(first, second, 4, |_| (a, b), out);
    }

    /// The mask blend process (7.11.3.14) for two references.
    pub fn masked(self, first: &[u16], second: &[u16], mask: &[u8], out: &mut [u16]) {
        let weights = |at: usize| {
            let m: [i16; 8] = if let Some(mask) = mask[at..].first_chunk::<8>() {
                mask.map(i16::from)
            } else {
                std::array::from_fn(|i| mask.get(at + i).map_or(0, |&m| i16::from(m)))
            };
            (m, m.map(|m| 64 - m))
        };
        self.weighted(first, second, 6, weights, out);
    }

    /// Both predictions, multiplied with weights that together make
    /// `1 << bits`. `weights` gets the place in the block.
    #[inline(always)]
    fn weighted(
        self,
        first: &[u16],
        second: &[u16],
        bits: u32,
        weights: impl Fn(usize) -> ([i16; 8], [i16; 8]),
        out: &mut [u16],
    ) {
        let shift = bits + post_round(self.bit_depth);
        let bias = if self.bit_depth > 8 { BIAS << bits } else { 0 };
        let add = bias + (1 << (shift - 1));
        let max = ((1u32 << self.bit_depth) - 1) as i16;
        let rows = first.chunks_exact(self.w).zip(second.chunks_exact(self.w));
        for (y, (out, (first, second))) in
            out.chunks_mut(self.out_stride).zip(rows).enumerate()
        {
            let at = y * self.w;
            if self.w < 8 {
                // Blocks of 4 samples, which only chroma has.
                let mut a = [0; 8];
                let mut b = [0; 8];
                a[..self.w].copy_from_slice(first);
                b[..self.w].copy_from_slice(second);
                let mut all = [0; 8];
                weigh_two([&a, &b], &weights(at), (add, shift, max), &mut all);
                out[..self.w].copy_from_slice(&all[..self.w]);
                continue;
            }
            let pairs = first.as_chunks::<8>().0.iter().zip(second.as_chunks::<8>().0);
            let out = out[..self.w].as_chunks_mut::<8>().0;
            for (i, (out, (a, b))) in out.iter_mut().zip(pairs).enumerate() {
                weigh_two([a, b], &weights(at + i * 8), (add, shift, max), out);
            }
        }
    }
}

/// Eight samples of `( a * weight + b * weight + add ) >> shift`, clipped to
/// a sample. Not inlined, so that the compiler makes its vectors along the
/// eight.
#[inline(never)]
fn weigh_two(
    [a, b]: [&[u16; 8]; 2],
    weights: &([i16; 8], [i16; 8]),
    (add, shift, max): (i32, u32, i16),
    out: &mut [u16; 8],
) {
    let both: [i16; 16] =
        std::array::from_fn(|i| if i & 1 == 0 { a[i / 2] } else { b[i / 2] } as i16);
    let taps: [i16; 16] =
        std::array::from_fn(|i| if i & 1 == 0 { weights.0[i / 2] } else { weights.1[i / 2] });
    let sum: [i32; 8] = std::array::from_fn(|i| {
        i32::from(both[2 * i]) * i32::from(taps[2 * i])
            + i32::from(both[2 * i + 1]) * i32::from(taps[2 * i + 1])
    });
    for i in 0..8 {
        let value = ((sum[i] + add) >> shift).clamp(-32768, 32767) as i16;
        out[i] = value.clamp(0, max) as u16;
    }
}

/// `Round2( m * out + ( 64 - m ) * other, 6 )` for a row of samples of up to
/// 12 bits, `m` being the mask at each place (7.11.3.10, 7.11.3.14).
#[inline(always)]
pub fn blend_samples(out: &mut [u16], other: &[u16], mask: impl Fn(usize) -> u8) {
    for (i, (out, &other)) in out.iter_mut().zip(other).enumerate() {
        let m = u32::from(mask(i));
        *out = ((m * u32::from(*out) + (64 - m) * u32::from(other) + 32) >> 6) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wedges_of_every_direction_match_the_printed_process() {
        // The first, the fourth and the last row for 8x8 samples, worked out
        // from the pseudocode of 7.11.3.11 apart from this program.
        let expected: [(u8, [[u8; 8]; 3]); 6] = [
            // 27, 63, 117 and 153 degrees through the middle.
            (
                0,
                [
                    [64, 64, 64, 63, 63, 62, 60, 58],
                    [60, 58, 53, 46, 37, 27, 18, 11],
                    [6, 4, 2, 1, 1, 0, 0, 0],
                ],
            ),
            (
                1,
                [
                    [64, 64, 63, 60, 53, 37, 18, 6],
                    [63, 62, 58, 46, 27, 11, 4, 1],
                    [58, 46, 27, 11, 4, 1, 0, 0],
                ],
            ),
            (
                2,
                [
                    [58, 46, 27, 11, 4, 1, 0, 0],
                    [63, 60, 53, 37, 18, 6, 2, 1],
                    [64, 64, 63, 60, 53, 37, 18, 6],
                ],
            ),
            (
                3,
                [
                    [58, 60, 62, 63, 63, 64, 64, 64],
                    [11, 18, 27, 37, 46, 53, 58, 60],
                    [0, 0, 0, 1, 1, 2, 4, 6],
                ],
            ),
            // Horizontal in the upper part, vertical on the right.
            (4, [[57; 8], [7; 8], [0; 8]]),
            (7, [[64, 64, 64, 62, 57, 43, 21, 7]; 3]),
        ];
        for (index, rows) in expected {
            let mask = wedge_mask(BLOCK_8X8, Wedge { index, sign: false });
            let turned = wedge_mask(BLOCK_8X8, Wedge { index, sign: true });
            assert_eq!([0, 3, 7].map(|row| &mask[row * 8..][..8]), rows.each_ref(), "{index}");
            assert!(mask.iter().zip(turned).all(|(a, b)| a + b == 64), "{index}");
        }
        // Wide and tall blocks have other wedges with the same number.
        let row = |size: usize, row: usize| {
            let w = block_size4(size).0 * 4;
            &wedge_mask(size, Wedge { index: 4, sign: false })[row * w..][..w]
        };
        assert_eq!(row(BLOCK_8X16, 3), [21; 8]);
        assert_eq!(row(BLOCK_16X8, 0)[..8], [0, 2, 7, 21, 43, 57, 62, 64]);
    }

    #[test]
    fn difference_masks_grow_by_one_for_16_steps_of_8_bits() {
        // Predictions have 4 bits below a sample of 8 bits or of 10, and 2
        // below one of 12.
        for (bit_depth, one) in [(8, 16), (10, 64), (12, 64)] {
            let differences = [0, 16 * one - one / 2 - 1, 16 * one - one / 2, 100 * one, 500 * one];
            let first = differences.map(|d| (d - 8000) as i16 as u16);
            let second = [-8000i16 as u16; 5];
            let mut mask = [0; 5];
            difference_mask(&first, &second, bit_depth, false, &mut mask);
            assert_eq!(mask, [38, 38, 39, 44, 64], "{bit_depth} bits");
            difference_mask(&second, &first, bit_depth, true, &mut mask);
            assert_eq!(mask, [26, 26, 25, 20, 0], "{bit_depth} bits");
        }
    }

    #[test]
    fn distance_weights_give_the_nearer_frame_more() {
        // Forward and backward weight for a pair of distances.
        let cases = [
            ([-1, 1], [7, 9]),
            ([-2, 1], [5, 11]),
            ([-3, 1], [4, 12]),
            ([-4, 1], [3, 13]),
            ([-1, 2], [11, 5]),
            ([-1, 3], [12, 4]),
            ([-1, 4], [13, 3]),
            ([-3, 2], [5, 11]),
            ([-2, 3], [11, 5]),
            // One of them is the current frame's own time.
            ([0, 1], [13, 3]),
            ([-1, 0], [3, 13]),
            ([0, 0], [3, 13]),
            // More than 31 frames away counts as 31.
            ([-60, 9], [4, 12]),
        ];
        for (distances, weights) in cases {
            assert_eq!(distance_weights(distances), weights, "{distances:?}");
            // Which side of the frame a reference is on makes no difference.
            assert_eq!(distance_weights(distances.map(|d| -d)), weights, "{distances:?}");
        }
    }

    #[test]
    fn inter_intra_masks_fade_away_from_the_edge_of_the_intra_prediction() {
        let mask = |mode: u8, size: (usize, usize)| {
            let mut mask = vec![0; size.0 * size.1];
            inter_intra_mask(mode, size, &mut mask);
            mask
        };
        assert_eq!(mask(DC_PRED, (8, 8)), [32; 64]);
        // Every 16th of the 128 weights for 8 samples, every 8th for 16.
        let eight = [60, 34, 19, 11, 6, 4, 2, 1];
        let down = mask(V_PRED, (8, 8));
        assert!(down.as_chunks::<8>().0.iter().zip(eight).all(|(row, weight)| *row == [weight; 8]));
        let along = mask(H_PRED, (8, 8));
        assert!(along.as_chunks::<8>().0.iter().all(|row| *row == eight));
        let smooth = mask(SMOOTH_PRED, (8, 8));
        assert_eq!(smooth[3 * 8..4 * 8], [60, 34, 19, 11, 11, 11, 11, 11]);
        // The longer side sets the pace for both.
        let wide = mask(V_PRED, (16, 8));
        assert_eq!([0, 1, 2, 7].map(|row| wide[row * 16]), [60, 45, 34, 8]);
        let tall = mask(H_PRED, (4, 16));
        assert_eq!(tall[..4], [60, 45, 34, 26]);
    }
}
