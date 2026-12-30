//! Combining two predictions: the average and the weights by distance
//! (7.11.3.1, 7.11.3.15), and the masks from wedges (7.11.3.11), from the
//! difference of the predictions (7.11.3.12) and for an intra prediction
//! (7.11.3.13) with their blending (7.11.3.14, 7.11.3.10).

use std::sync::OnceLock;

use super::inter::BIAS;
use super::inter_info::Wedge;
use super::inter_tables::*;
use super::lanes::{row_by_row, spread};
use super::sample::{Depth, Sample};
use super::tables::*;
use crate::avx2::{self, Kernel};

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
    first: &[i16],
    second: &[i16],
    bit_depth: u8,
    inverse: bool,
    mask: &mut [u8],
) {
    // InterPostRound and the bits above 8.
    let shift = post_round(bit_depth) + u32::from(bit_depth) - 8;
    let round = (1 << shift) >> 1;
    for ((mask, &a), &b) in mask.iter_mut().zip(first).zip(second) {
        // Both have the same bias.
        let difference = (i32::from(a) - i32::from(b)).abs();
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
/// as wide as the block, in the form of [`super::filters::Rounding`].
#[derive(Clone, Copy)]
pub struct Blend<S> {
    pub depth: Depth<S>,
    /// Samples in a row of the block.
    pub w: usize,
    /// Samples from one row of the picture to the next.
    pub out_stride: usize,
}

impl<S: Sample> Blend<S> {
    /// `COMPOUND_AVERAGE` (7.11.3.1).
    pub fn average(self, first: &[i16], second: &[i16], out: &mut [S]) {
        let blend = self;
        match (self.depth.bits(), self.w) {
            (12, 16..) => avx2::run(Average::<S, 16, 3> { blend, first, second, out }),
            (12, 8..) => avx2::run(Average::<S, 8, 3> { blend, first, second, out }),
            (12, _) => avx2::run(Average::<S, 4, 3> { blend, first, second, out }),
            (_, 16..) => avx2::run(Average::<S, 16, 5> { blend, first, second, out }),
            (_, 8..) => avx2::run(Average::<S, 8, 5> { blend, first, second, out }),
            (_, _) => avx2::run(Average::<S, 4, 5> { blend, first, second, out }),
        }
    }

    /// `COMPOUND_DISTANCE` (7.11.3.1).
    pub fn distance(self, first: &[i16], second: &[i16], weights: [i32; 2], out: &mut [S]) {
        // Weights of 64 in all, as with a mask.
        self.weighted::<false>(first, second, &[4 * weights[0] as u8], out);
    }

    /// The mask blend process (7.11.3.14) for two references.
    pub fn masked(self, first: &[i16], second: &[i16], mask: &[u8], out: &mut [S]) {
        self.weighted::<true>(first, second, mask, out);
    }

    fn weighted<const MASK: bool>(
        self,
        first: &[i16],
        second: &[i16],
        weights: &[u8],
        out: &mut [S],
    ) {
        let blend = self;
        match self.w {
            16.. => avx2::run(Weighted::<S, 16, MASK> { blend, first, second, weights, out }),
            8.. => avx2::run(Weighted::<S, 8, MASK> { blend, first, second, weights, out }),
            _ => avx2::run(Weighted::<S, 4, MASK> { blend, first, second, weights, out }),
        }
    }
}

/// Rows of a block in the picture, 16 samples at once from `mixed`, which goes
/// through the whole block. Blocks are `L` samples wide, or a multiple of 16
/// with `L` 16.
#[inline(always)]
fn write<S: Sample, const L: usize>(
    blend: Blend<S>,
    out: &mut [S],
    mut mixed: impl Iterator<Item = [S; 16]>,
) {
    if L < 16 {
        // The rows of a prediction have nothing between them, so 16 samples
        // are several rows. The largest narrow block has 8 by 32.
        let mut samples = [[S::default(); 16]; 16];
        let mut count = 0;
        for (samples, mixed) in samples.iter_mut().zip(mixed) {
            row_by_row();
            *samples = mixed;
            count += 1;
        }
        let samples = samples[..count].as_flattened().as_chunks().0;
        spread::<S, L>(samples, out, blend.out_stride, L);
        return;
    }
    let mut rest = out;
    loop {
        let (row, more) = rest.split_at_mut(blend.w);
        for samples in row.as_chunks_mut().0 {
            row_by_row();
            let Some(mixed) = mixed.next() else { return };
            *samples = mixed;
        }
        rest = match more.get_mut(blend.out_stride - blend.w..) {
            Some(rest) if rest.len() >= blend.w => rest,
            _ => return,
        };
    }
}

/// Two predictions, 16 samples of each at once.
#[inline(always)]
fn both<'a>(
    first: &'a [i16],
    second: &'a [i16],
) -> impl Iterator<Item = (&'a [i16; 16], &'a [i16; 16])> {
    first.as_chunks().0.iter().zip(second.as_chunks().0)
}

/// The mean of two predictions.
struct Average<'a, S, const L: usize, const SHIFT: u32> {
    blend: Blend<S>,
    first: &'a [i16],
    second: &'a [i16],
    out: &'a mut [S],
}

impl<S: Sample, const L: usize, const SHIFT: u32> Kernel for Average<'_, S, L, SHIFT> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { blend, first, second, out } = self;
        let depth = blend.depth;
        // Twice the bias, which is a multiple of what the shift takes away. If
        // a sum is too large for an `i16`, or too small, then so is the sample
        // for its range, and the limits below give the same.
        let bias = if depth.bits() > 8 { ((2 * BIAS) >> SHIFT) as i16 } else { 0 };
        let mixed = both(first, second).map(|(a, b)| {
            let mut row = [S::default(); 16];
            for i in 0..16 {
                let sum = a[i].saturating_add(b[i]);
                let mean = (sum.saturating_add(1 << (SHIFT - 1)) >> SHIFT) + bias;
                row[i] = depth.clip(mean);
            }
            row
        });
        write::<S, L>(blend, out, mixed);
    }
}

/// The mean of two references in a block of `size`, which is 16 samples wide or
/// a multiple of 32: the same as [`Blend::average`] gives for predictions that
/// are copies of them.
pub fn mean<S: Sample>(
    (first, first_stride): (&[S], usize),
    (second, second_stride): (&[S], usize),
    size: (usize, usize),
    out: &mut [S],
    out_stride: usize,
) {
    let strides = [first_stride, second_stride, out_stride];
    if size.0 < 32 {
        avx2::run(Mean::<S, 16> { first, second, strides, size, out });
    } else {
        avx2::run(Mean::<S, 32> { first, second, strides, size, out });
    }
}

/// See [`mean`]. The width is a multiple of `L`.
struct Mean<'a, S, const L: usize> {
    first: &'a [S],
    second: &'a [S],
    /// From row to row in the references and in the result.
    strides: [usize; 3],
    size: (usize, usize),
    out: &'a mut [S],
}

impl<S: Sample, const L: usize> Kernel for Mean<'_, S, L> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { first, second, strides, size: (w, h), out } = self;
        debug_assert!(w.is_multiple_of(L));
        for y in 0..h {
            let first = first[y * strides[0]..][..w].as_chunks::<L>().0;
            let second = second[y * strides[1]..][..w].as_chunks::<L>().0;
            let out = out[y * strides[2]..][..w].as_chunks_mut::<L>().0;
            for ((out, first), second) in out.iter_mut().zip(first).zip(second) {
                row_by_row();
                let mut row = [S::default(); L];
                for i in 0..L {
                    row[i] = first[i].mean(second[i]);
                }
                *out = row;
            }
        }
    }
}

/// The sum of two predictions with weights.
struct Weighted<'a, S, const L: usize, const MASK: bool> {
    blend: Blend<S>,
    first: &'a [i16],
    second: &'a [i16],
    /// How much the first prediction counts, in 64ths: with `MASK` for each
    /// sample, otherwise once for all.
    weights: &'a [u8],
    out: &'a mut [S],
}

impl<S: Sample, const L: usize, const MASK: bool> Kernel for Weighted<'_, S, L, MASK> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { blend, first, second, weights, out } = self;
        let depth = blend.depth;
        let shift = 6 + post_round(depth.bits());
        let bias = if depth.bits() > 8 { BIAS << 6 } else { 0 };
        let add = bias + (1 << (shift - 1));
        let mix = |((a, b), m): ((&[i16; 16], &[i16; 16]), &[u8; 16])| {
            let mut row = [S::default(); 16];
            for i in 0..16 {
                let sum = i32::from(a[i]) * i32::from(m[i])
                    + i32::from(b[i]) * i32::from(64 - m[i]);
                // The limits are those of the type, which there is an
                // instruction for.
                let value = ((sum + add) >> shift).clamp(-0x8000, 0x7fff) as i16;
                row[i] = depth.clip(value);
            }
            row
        };
        if MASK {
            write::<S, L>(blend, out, both(first, second).zip(weights.as_chunks().0).map(mix));
        } else {
            let same = [weights[0]; 16];
            write::<S, L>(blend, out, both(first, second).zip(std::iter::repeat(&same)).map(mix));
        }
    }
}

/// `Round2( m * out + ( 64 - m ) * other, 6 )` for a row of samples of up to
/// 12 bits, `m` being the mask at each place (7.11.3.10, 7.11.3.14).
#[inline(always)]
pub fn blend_samples<S: Sample>(out: &mut [S], other: &[S], mask: impl Fn(usize) -> u8) {
    for (i, (out, &other)) in out.iter_mut().zip(other).enumerate() {
        let m = u32::from(mask(i));
        *out = S::from_u16(((m * out.to_u32() + (64 - m) * other.to_u32() + 32) >> 6) as u16);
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
            let first = differences.map(|d| (d - 8000) as i16);
            let second = [-8000; 5];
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

    #[test]
    fn two_predictions_come_together_as_printed() {
        check_blending::<u8>(&[8]);
        check_blending::<u16>(&[10, 12]);
    }

    fn check_blending<S: Sample>(bit_depths: &[u8]) {
        // Anything an `i16` can hold, the ends of its range often.
        let mut state = 5u32;
        let mut noise = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let value = (state >> 16) as i16;
            [value, i16::MAX, i16::MIN, value][(state >> 13) as usize & 3]
        };
        let first: Vec<i16> = (0..32 * 8).map(|_| noise()).collect();
        let second: Vec<i16> = (0..32 * 8).map(|_| noise()).collect();
        let mask: Vec<u8> = (0..32 * 8).map(|_| (noise() as u16 % 65) as u8).collect();
        for (&bit_depth, w) in bit_depths.iter().flat_map(|d| [4, 8, 16, 32].map(|w| (d, w))) {
            let area = w * 8;
            let blend = Blend { depth: Depth::<S>::new(bit_depth), w, out_stride: 40 };
            let bias = if bit_depth > 8 { BIAS } else { 0 };
            // `Clip1( Round2( ... ) )` of 7.11.3.1 and 7.11.3.14, for weights
            // of `1 << bits` in all.
            let expected = |at: usize, weights: [i32; 2], bits: u32| {
                let [a, b] = [&first, &second].map(|p| i32::from(p[at]) + bias);
                let shift = bits + post_round(bit_depth);
                let sum = a * weights[0] + b * weights[1];
                ((sum + (1 << (shift - 1))) >> shift).clamp(0, (1 << bit_depth) - 1) as u16
            };
            let (a, b) = (&first[..area], &second[..area]);
            let check = |out: &[S], weights: &dyn Fn(usize) -> [i32; 2], bits: u32| {
                for at in 0..area {
                    let place = at / w * 40 + at % w;
                    let expected = expected(at, weights(at), bits);
                    let sample = out[place].to_u16();
                    assert_eq!(sample, expected, "{bit_depth} bits, {w} wide, sample {at}");
                }
                assert!((0..8 * 40).all(|i| i % 40 < w || out[i] == S::from_u16(7)), "{w} wide");
            };
            let mut out = vec![S::from_u16(7); 8 * 40];
            blend.average(a, b, &mut out);
            check(&out, &|_| [1, 1], 1);
            blend.distance(a, b, [13, 3], &mut out);
            check(&out, &|_| [13, 3], 4);
            blend.masked(a, b, &mask[..area], &mut out);
            check(&out, &|at| [i32::from(mask[at]), 64 - i32::from(mask[at])], 6);
        }
    }

    #[test]
    fn means_of_references_are_those_of_their_copies() {
        check_means::<u8>(&[8]);
        check_means::<u16>(&[10, 12]);
    }

    fn check_means<S: Sample>(bit_depths: &[u8]) {
        for (&bit_depth, w) in bit_depths.iter().flat_map(|d| [16, 32, 64, 128].map(|w| (d, w))) {
            let most = (1u32 << bit_depth) - 1;
            // The largest and the smallest sample often.
            let mut state = 9u32;
            let mut samples = |count: usize| -> Vec<S> {
                let mut sample = || {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    let value = (state >> 14) & most;
                    S::from_u16([value, 0, most, value][(state >> 28) as usize & 3] as u16)
                };
                (0..count).map(|_| sample()).collect()
            };
            let (first, second) = (samples(130 * 6), samples(140 * 6));
            // A prediction without a filter (7.11.3.4): the sample times 128
            // twice, less what the two roundings take away.
            let bias = if bit_depth > 8 { BIAS } else { 0 };
            let copy = |samples: &[S], stride: usize| -> Vec<i16> {
                let rows = samples.chunks(stride).flat_map(|row| &row[..w]);
                let shift = post_round(bit_depth);
                rows.map(|s| ((i32::from(s.to_u16()) << shift) - bias) as i16).collect()
            };
            let blend = Blend { depth: Depth::<S>::new(bit_depth), w, out_stride: 136 };
            let mut expected = vec![S::from_u16(7); 136 * 6];
            blend.average(&copy(&first, 130), &copy(&second, 140), &mut expected);
            let mut out = vec![S::from_u16(7); 136 * 6];
            mean((&first, 130), (&second, 140), (w, 6), &mut out, 136);
            let [out, expected] = [out, expected].map(|p| p.iter().map(|s| s.to_u16()).collect());
            let (out, expected): (Vec<u16>, Vec<u16>) = (out, expected);
            assert_eq!(out, expected, "{bit_depth} bits, {w} wide");
        }
    }
}
