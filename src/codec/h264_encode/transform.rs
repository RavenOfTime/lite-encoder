//! Forward transform and quantising, and the way back, for many 4x4 blocks
//! at once.
//!
//! The coefficients of all blocks lie side by side: `[position][block]`, with
//! the position in raster order. Every step is then the same arithmetic on
//! whole rows, which the compiler turns into vector instructions. The inverse
//! is the decoder's (spec 8.5.12) in this layout, and the tests hold the two
//! together.

use super::cavlc::MAX_LEVEL;
use crate::avx2::{self, Kernel};

/// Coefficients or samples of `B` blocks, as `[raster position][block]`.
pub(super) type Blocks = [[i16; LANES]; 16];
/// Always as many as in a macroblock. Eight blocks with eight empty ones
/// beside them take less time than eight alone: the compiler unrolls the
/// shorter loops, and then does not find its way back to whole registers.
pub(super) const LANES: usize = 16;

/// Raster position of each step of the zigzag scan, spec table 8-2.
pub(super) const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The differences between a 16x16 block and its prediction. Block `b` is at
/// column `b % 4` and row `b / 4`.
#[inline(never)]
pub(super) fn residual_luma(source: &[u8; 256], prediction: &[u8; 256]) -> Blocks {
    let mut out = [[0i16; 16]; 16];
    for (r, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let place = |b: usize| (b / 4 * 4 + r) * 16 + b % 4 * 4;
        let fours = |samples: &[u8; 256]| std::array::from_fn::<_, LANES, _>(|b| four(samples, place(b)));
        take_apart(&fours(source), &fours(prediction), out);
    }
    out
}

/// The same for both 8x8 chroma blocks: blocks 0 to 3 are Cb, 4 to 7 Cr, and
/// the others are empty.
#[inline(never)]
pub(super) fn residual_chroma(source: &[[u8; 64]; 2], prediction: &[[u8; 64]; 2]) -> Blocks {
    let mut out = [[0i16; LANES]; 16];
    let [sources, predictions] = [source, prediction].map(|both| both.each_ref().map(|s| s.as_chunks::<8>().0));
    for (r, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (mut source, mut prediction) = ([0; 8], [0; 8]);
        for i in 0..4 {
            let (component, y) = (i / 2, i % 2 * 4 + r);
            let (from, by) = (&sources[component][y], &predictions[component][y]);
            (source[2 * i], source[2 * i + 1]) = (four(from, 0), four(from, 4));
            (prediction[2 * i], prediction[2 * i + 1]) = (four(by, 0), four(by, 4));
        }
        take_apart(&source, &prediction, out);
    }
    out
}

/// Four samples in a row as one number.
#[inline(always)]
pub(super) fn four<const N: usize>(samples: &[u8; N], at: usize) -> u32 {
    u32::from_le_bytes([samples[at], samples[at + 1], samples[at + 2], samples[at + 3]])
}

/// The differences between one row of each block and its prediction, by the
/// column in the block. Shifts and masks take the samples apart, which needs
/// no shuffling of vector lanes.
#[inline(always)]
pub(super) fn take_apart<const B: usize>(source: &[u32; B], prediction: &[u32; B], out: &mut [[i16; LANES]; 4]) {
    for (x, out) in out.iter_mut().enumerate() {
        for b in 0..B {
            let sample = |row: &[u32; B]| (row[b] >> (8 * x) & 0xff) as i16;
            out[b] = sample(source) - sample(prediction);
        }
    }
}

/// Takes four positions of `B` blocks from the side-by-side layout to rows of
/// samples: `out[row of blocks][column]`, where a row holds `W / 4` blocks.
#[inline(always)]
fn to_rows<const W: usize>(positions: &[[i16; LANES]; 4], out: &mut [[i16; W]]) {
    for (r, out) in out.iter_mut().enumerate() {
        for x in 0..W {
            out[x] = positions[x % 4][r * (W / 4) + x / 4];
        }
    }
}

/// Prediction and difference together, with clipping, spec 8.5.14.
#[inline(always)]
fn add_row<const W: usize>(prediction: &[u8; W], residual: &[i16; W], out: &mut [u8; W]) {
    for x in 0..W {
        out[x] = i16::from(prediction[x]).saturating_add(residual[x]).clamp(0, 255) as u8;
    }
}

/// Adds the differences of sixteen blocks to their prediction.
#[inline(never)]
pub(super) fn add_luma(prediction: &[u8; 256], residual: &Blocks, out: &mut [u8; 256]) {
    let (prediction, out) = (prediction.as_chunks::<16>().0, out.as_chunks_mut::<16>().0);
    for (y, positions) in residual.as_chunks::<4>().0.iter().enumerate() {
        let mut rows = [[0i16; 16]; 4];
        to_rows(positions, &mut rows);
        for (r, row) in rows.iter().enumerate() {
            add_row(&prediction[r * 4 + y], row, &mut out[r * 4 + y]);
        }
    }
}

/// The chroma counterpart of [`add_luma`].
#[inline(never)]
pub(super) fn add_chroma(prediction: &[[u8; 64]; 2], residual: &Blocks, out: &mut [[u8; 64]; 2]) {
    for (y, positions) in residual.as_chunks::<4>().0.iter().enumerate() {
        let mut rows = [[0i16; 8]; 4];
        to_rows(positions, &mut rows);
        for (r, row) in rows.iter().enumerate() {
            let (component, y) = (r / 2, r % 2 * 4 + y);
            let prediction = &prediction[component].as_chunks::<8>().0[y];
            add_row(prediction, row, &mut out[component].as_chunks_mut::<8>().0[y]);
        }
    }
}

/// One line of a transform, for many blocks side by side. A trait and no
/// function to pass on, because the compiler does not always inline those.
trait Line {
    /// Has to be `#[inline(always)]`.
    fn line(d: [&[i16; LANES]; 4]) -> [[i16; LANES]; 4];
}

/// Applies `Rows` to the four lines of every block, and then `Columns`.
#[inline(always)]
fn both_ways<Rows: Line, Columns: Line>(c: &mut Blocks) {
    let mut t = [[0; LANES]; 16];
    for (c, t) in c.as_chunks::<4>().0.iter().zip(t.as_chunks_mut::<4>().0) {
        *t = Rows::line(c.each_ref());
    }
    for x in 0..4 {
        let [a, b, e, d] = Columns::line([&t[x], &t[4 + x], &t[8 + x], &t[12 + x]]);
        c[x] = a;
        c[4 + x] = b;
        c[8 + x] = e;
        c[12 + x] = d;
    }
}

struct There;

impl Line for There {
    #[inline(always)]
    fn line(d: [&[i16; LANES]; 4]) -> [[i16; LANES]; 4] {
        let mut out = [[0; LANES]; 4];
        for b in 0..LANES {
            let (s0, s1) = (d[0][b] + d[3][b], d[1][b] + d[2][b]);
            let (s2, s3) = (d[1][b] - d[2][b], d[0][b] - d[3][b]);
            out[0][b] = s0 + s1;
            out[1][b] = 2 * s3 + s2;
            out[2][b] = s0 - s1;
            out[3][b] = s3 - 2 * s2;
        }
        out
    }
}

/// The way back. It adds `ROUND` and shifts by `SHIFT` at the end.
struct Back<const ROUND: i16, const SHIFT: i16>;

impl<const ROUND: i16, const SHIFT: i16> Line for Back<ROUND, SHIFT> {
    #[inline(always)]
    fn line(d: [&[i16; LANES]; 4]) -> [[i16; LANES]; 4] {
        let mut out = [[0; LANES]; 4];
        for b in 0..LANES {
            let (d0, d1, d2, d3) = (d[0][b].wrapping_add(ROUND), d[1][b], d[2][b], d[3][b]);
            let (e0, e1) = (d0.wrapping_add(d2), d0.wrapping_sub(d2));
            let e2 = (d1 >> 1).wrapping_sub(d3);
            let e3 = d1.wrapping_add(d3 >> 1);
            out[0][b] = e0.wrapping_add(e3) >> SHIFT;
            out[1][b] = e1.wrapping_add(e2) >> SHIFT;
            out[2][b] = e1.wrapping_sub(e2) >> SHIFT;
            out[3][b] = e0.wrapping_sub(e3) >> SHIFT;
        }
        out
    }
}

/// The 4x4 forward transform: rows, then columns, of
/// `1 1 1 1 / 2 1 -1 -2 / 1 -1 -1 1 / 1 -2 2 -1`. The matrix is the one whose
/// inverse is in spec 8.5.12.2. The largest result is 36 * 255, so 16 bits
/// hold everything.
#[inline(always)]
fn forward(c: &mut Blocks) {
    both_ways::<There, There>(c);
}

/// The 4x4 inverse transform, spec 8.5.12.2, with its final rounding shift.
/// The input must be [`legal`], which keeps every step inside 16 bits.
#[inline(always)]
fn inverse(c: &mut Blocks) {
    both_ways::<Back<0, 0>, Back<32, 6>>(c);
}

/// Whether every value that turns up while a decoder transforms these blocks
/// back fits 16 bits, which spec 8.5.12.2 demands of a stream.
///
/// Each of those values is a sum of coefficients with factors of at most 1,
/// so it is enough that the sizes of a block's coefficients add up to less.
/// Only a coarse quantizer on extreme samples ever breaks the rule, and then
/// refusing a few legal blocks too does no harm.
#[inline(always)]
fn legal(c: &Blocks) -> [bool; LANES] {
    let mut sums = [0u16; LANES];
    for row in c {
        for b in 0..LANES {
            sums[b] = sums[b].saturating_add(row[b].unsigned_abs());
        }
    }
    sums.map(|sum| sum <= (i16::MAX - 32) as u16)
}

/// `normAdjust4x4`, spec equation 8-315, for the corners, the centres and the
/// rest of a block.
const NORM: [[u32; 3]; 6] =
    [[10, 16, 13], [11, 18, 14], [13, 20, 16], [14, 23, 18], [16, 25, 20], [18, 29, 23]];

/// Which column of [`NORM`] a raster position uses.
const CLASS: [usize; 16] = [0, 2, 0, 2, 2, 1, 2, 1, 0, 2, 0, 2, 2, 1, 2, 1];

/// 2 to the power 17, divided by the norm and by what the two transforms
/// multiply a coefficient of this class by: 1, 25/16 or 5/4 as much as a
/// corner. These are the factors that turn a coefficient into a level.
const fn factor(norm: u32, class: usize) -> u32 {
    let (over, under) = [(1, 1), (16, 25), (4, 5)][class];
    let (a, b) = ((1 << 17) * over, norm * under);
    (2 * a + b) / (2 * b)
}

/// One level step is divided into this many parts where fractions matter.
pub(super) const ONE: i32 = 256;

/// How to quantise at one quantizer, for luma or for chroma.
#[derive(Debug, Clone)]
pub(super) struct Quantiser {
    /// `level = (|c| + rounding) * factor >> 15 + octave`, per raster position.
    factors: [u16; 16],
    /// Twice the factor, and the rounding, once for each block side by side.
    /// Making a vector of one number takes as long as all the rest.
    lanes: Box<[Lanes; 16]>,
    /// `qp / 6`: the step doubles with each.
    octave: u32,
    /// What a decoder multiplies a level by.
    scale: [i16; 16],
    /// The same rounding for blocks of DC values, in units of [`ONE`].
    dc_rounding: i32,
}

/// What quantising one position takes, sixteen times over.
#[derive(Debug, Clone, Copy)]
struct Lanes {
    /// Doubled, so that the shift down by 15 becomes the high half of a 16-bit
    /// product. The factor is at most 13107.
    factor: [u16; 16],
    rounding: [u16; 16],
    /// The bit for the position: its place in the scan.
    bit: [u16; 16],
}

impl Quantiser {
    /// `rounding` is what is added before rounding down, in units of [`ONE`]:
    /// 128 rounds to nearest, and less makes more levels zero.
    pub(super) fn new(qp: u8, rounding: i32) -> Self {
        let (octave, rest) = (u32::from(qp) / 6, usize::from(qp) % 6);
        let factors = CLASS.map(|class| factor(NORM[rest][class], class));
        let lanes = std::array::from_fn(|position| {
            let factor = factors[position];
            let rounding = ((rounding as u32) << (15 + octave)).div_ceil(factor * ONE as u32);
            let step = ZIGZAG.iter().position(|&at| at == position).expect("the scan has them all");
            Lanes { factor: [2 * factor as u16; 16], rounding: [rounding as u16; 16], bit: [1 << step; 16] }
        });
        Quantiser {
            factors: factors.map(|f| f as u16),
            lanes: Box::new(lanes),
            octave,
            scale: CLASS.map(|class| (NORM[rest][class] << octave) as i16),
            dc_rounding: rounding,
        }
    }

    /// Quantises blocks into `levels`, with sign, and returns for each block
    /// where the levels other than 0 are: one bit per position in scan order,
    /// from the position `first` on.
    #[inline(always)]
    fn quantise(
        &self,
        c: &Blocks,
        first: usize,
        levels: &mut Blocks,
    ) -> [u16; LANES] {
        let mut masks = [0u16; LANES];
        for ((row, out), lanes) in c.iter().zip(levels).zip(self.lanes.iter()) {
            // Copies, or the compiler takes the levels for something that could
            // change these.
            let Lanes { factor, rounding, bit } = *lanes;
            let row = *row;
            let mut found = [0u16; LANES];
            for b in 0..LANES {
                let size = row[b].unsigned_abs() + rounding[b];
                let level = ((u32::from(size) * u32::from(factor[b])) >> 16) as u16 >> (self.octave & 15);
                let sign = row[b] >> 15;
                out[b] = ((level as i16).min(MAX_LEVEL) ^ sign) - sign;
                found[b] = if level == 0 { 0 } else { bit[b] };
            }
            for b in 0..LANES {
                masks[b] |= found[b];
            }
        }
        masks.map(|mask| mask >> first << first)
    }

    /// A coefficient's size as an unrounded level, in units of [`ONE`].
    #[inline(always)]
    pub(super) fn exact(&self, coefficient: i16, position: usize) -> i32 {
        let product = i32::from(coefficient.unsigned_abs()) * i32::from(self.factors[position]);
        product >> (7 + self.octave)
    }

    /// The same for a DC value that went through a second transform, which
    /// makes everything twice as large.
    #[inline(always)]
    pub(super) fn exact_dc(&self, coefficient: i32) -> i32 {
        // At most 32640 * 13107, which fits.
        (coefficient.abs() * i32::from(self.factors[0])) >> (8 + self.octave)
    }

    /// Rounds an exact level the way this quantiser does.
    #[inline(always)]
    pub(super) fn round(&self, exact: i32) -> i16 {
        ((exact + self.dc_rounding) / ONE).min(i32::from(MAX_LEVEL)) as i16
    }

    /// The DC levels of an Intra_16x16 macroblock, in raster order, back to
    /// the DC coefficients of its blocks, spec 8.5.10.
    pub(super) fn restore_luma_dc(&self, levels: &[i16; 16]) -> [i16; 16] {
        // `scale` has the octave in it. Without the flat scaling list's 16,
        // the shift down by 6 is one by 2.
        let transformed = hadamard(levels);
        in_range(transformed, transformed.map(|v| (v * i32::from(self.scale[0]) + 2) >> 2))
    }

    /// The same for the four DC levels of a chroma component, spec 8.5.11.
    pub(super) fn restore_chroma_dc(&self, levels: [i16; 4]) -> [i16; 4] {
        let transformed = forward_chroma_dc(levels);
        in_range(transformed, transformed.map(|v| (v * i32::from(self.scale[0])) >> 1))
    }

    /// Levels back to coefficients, spec 8.5.12.1 with flat scaling lists,
    /// where every case is a plain product.
    #[inline(always)]
    fn restore(&self, levels: &Blocks, c: &mut Blocks) {
        for position in 0..16 {
            let scale = self.scale[position];
            for b in 0..LANES {
                c[position][b] = levels[position][b].wrapping_mul(scale);
            }
        }
    }
}

/// Transforms the blocks and quantises them, see [`Quantiser::quantise`].
pub(super) fn to_levels(
    c: &mut Blocks,
    q: &Quantiser,
    first: usize,
    levels: &mut Blocks,
) -> [u16; LANES] {
    avx2::run(ToLevels { c, q, first, levels })
}

struct ToLevels<'a> {
    c: &'a mut Blocks,
    q: &'a Quantiser,
    first: usize,
    levels: &'a mut Blocks,
}

impl Kernel for ToLevels<'_> {
    type Output = [u16; LANES];

    #[inline(always)]
    fn run(self) -> [u16; LANES] {
        forward(self.c);
        self.q.quantise(self.c, self.first, self.levels)
    }
}

/// The way back to differences, which takes the DC coefficients from somewhere
/// else if there are any. Returns which blocks are [`legal`]; what `c` has of
/// the others means nothing.
pub(super) fn from_levels(
    levels: &Blocks,
    dc: Option<&[i16; LANES]>,
    q: &Quantiser,
    c: &mut Blocks,
) -> [bool; LANES] {
    avx2::run(FromLevels { levels, dc, q, c })
}

struct FromLevels<'a> {
    levels: &'a Blocks,
    dc: Option<&'a [i16; LANES]>,
    q: &'a Quantiser,
    c: &'a mut Blocks,
}

impl Kernel for FromLevels<'_> {
    type Output = [bool; LANES];

    #[inline(always)]
    fn run(self) -> [bool; LANES] {
        self.q.restore(self.levels, self.c);
        if let Some(dc) = self.dc {
            self.c[0] = *dc;
        }
        let legal = legal(self.c);
        inverse(self.c);
        legal
    }
}

/// The 4x4 Hadamard transform, which is its own inverse but for a factor.
fn hadamard(values: &[i16; 16]) -> [i32; 16] {
    let mut c = values.map(i32::from);
    for (step, other) in [(1, 4), (4, 1)] {
        for line in 0..4 {
            let at = |k: usize| line * other + k * step;
            let [d0, d1, d2, d3] = [0, 1, 2, 3].map(|k| c[at(k)]);
            let (s0, s1, s2, s3) = (d0 + d3, d1 + d2, d1 - d2, d0 - d3);
            c[at(0)] = s0 + s1;
            c[at(1)] = s3 + s2;
            c[at(2)] = s0 - s1;
            c[at(3)] = s3 - s2;
        }
    }
    c
}

/// The transform of the sixteen DC coefficients of an Intra_16x16
/// macroblock, halved. The values are in raster order.
pub(super) fn forward_luma_dc(dc: &[i16; 16]) -> [i32; 16] {
    hadamard(dc).map(|v| (v + 1) >> 1)
}

/// The 2x2 transform of one chroma component's DC coefficients.
pub(super) fn forward_chroma_dc(dc: [i16; 4]) -> [i32; 4] {
    let [a, b, c, d] = dc.map(i32::from);
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
}

/// The DC values as the coefficients they have to be in a stream.
///
/// The standard forbids values that do not fit 16 bits, spec 8.5.10 and
/// 8.5.11, and decoders do different things with them. Such a value becomes
/// the largest one, which [`legal`] refuses.
fn in_range<const N: usize>(transformed: [i32; N], restored: [i32; N]) -> [i16; N] {
    let fits = |v: &i32| i16::try_from(*v).is_ok();
    if transformed.iter().chain(&restored).all(fits) {
        restored.map(|v| v as i16)
    } else {
        [i16::MAX; N]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::transform::{
        dequant_4x4, dequant_chroma_dc, dequant_luma_dc, inverse_4x4, FLAT_WEIGHT_SCALE_4X4,
    };

    struct Random(u32);
    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }
    }

    /// The transform as the matrix product it is defined by.
    #[test]
    fn forward_transform_is_the_matrix_product() {
        const M: [[i32; 4]; 4] = [[1, 1, 1, 1], [2, 1, -1, -2], [1, -1, -1, 1], [1, -2, 2, -1]];
        let mut random = Random(7);
        for round in 0..200 {
            let mut blocks: Blocks = [[0; 16]; 16];
            for value in blocks.as_flattened_mut() {
                *value = match round {
                    0 => 255,
                    1 => -255,
                    _ => random.below(511) as i16 - 255,
                };
            }
            // Block 3 gets the pattern with the largest result.
            for p in 0..16 {
                blocks[p][3] = 255 * (M[3][p / 4].signum() * M[3][p % 4].signum()) as i16;
            }
            let before = blocks;
            forward(&mut blocks);
            for b in 0..16 {
                for i in 0..4 {
                    for j in 0..4 {
                        let mut sum = 0;
                        for y in 0..4 {
                            for x in 0..4 {
                                sum += M[i][y] * i32::from(before[y * 4 + x][b]) * M[j][x];
                            }
                        }
                        assert_eq!(i32::from(blocks[i * 4 + j][b]), sum);
                    }
                }
            }
            assert_eq!(blocks[15][3], 36 * 255);
        }
    }

    #[test]
    fn factors_are_the_well_known_ones() {
        // The table every description of H.264 quantising prints for the
        // three classes at QP 0 to 5.
        let expected = [
            [13107, 5243, 8066],
            [11916, 4660, 7490],
            [10082, 4194, 6554],
            [9362, 3647, 5825],
            [8192, 3355, 5243],
            [7282, 2893, 4559],
        ];
        for (rest, row) in expected.iter().enumerate() {
            for (class, &value) in row.iter().enumerate() {
                assert!(factor(NORM[rest][class], class).abs_diff(value) <= 1);
            }
        }
    }

    /// Restoring and transforming back must be exactly what a decoder does.
    #[test]
    fn restore_and_inverse_match_the_decoder() {
        let mut random = Random(99);
        for qp in 0..52u8 {
            let q = Quantiser::new(qp, 128);
            for _ in 0..20 {
                let mut levels: Blocks = [[0; LANES]; 16];
                let limit = (6000 >> (qp / 6)) / 29 + 1;
                for value in levels.as_flattened_mut() {
                    *value = random.below(2 * limit + 1) as i16 - limit as i16;
                }
                let mut c = [[0; LANES]; 16];
                q.restore(&levels, &mut c);
                if legal(&c) != [true; LANES] {
                    continue;
                }
                inverse(&mut c);
                for b in 0..8 {
                    let mut block: [i16; 16] = std::array::from_fn(|p| levels[p][b]);
                    dequant_4x4(&mut block, qp, &FLAT_WEIGHT_SCALE_4X4, false);
                    inverse_4x4(&mut block);
                    let ours: [i16; 16] = std::array::from_fn(|p| c[p][b]);
                    assert_eq!(ours, block, "qp {qp}");
                }
            }
        }
    }

    /// With rounding to nearest, a coefficient comes back within half a step
    /// at every quantizer. One step is `2^(15 + qp / 6) / factor`.
    #[test]
    fn quantising_stays_within_half_a_step() {
        for qp in 0..52u8 {
            let q = Quantiser::new(qp, 128);
            for start in (-9180..=9180).step_by(16) {
                let c: Blocks = std::array::from_fn(|_| std::array::from_fn(|b| start + b as i16));
                let mut levels = [[0; 16]; 16];
                q.quantise(&c, 0, &mut levels);
                for p in 0..16 {
                    let step = 32768.0 * f64::from(1u32 << (qp / 6)) / f64::from(q.factors[p]);
                    for b in 0..16 {
                        if levels[p][b].abs() == MAX_LEVEL {
                            continue;
                        }
                        let error = f64::from(c[p][b]) - f64::from(levels[p][b]) * step;
                        // One more for the coefficient itself being whole.
                        assert!(error.abs() <= step / 2.0 + 1.0, "qp {qp} c {} level {}", c[p][b], levels[p][b]);
                        let exact = q.exact(c[p][b], p);
                        assert!((f64::from(exact) / 256.0 - f64::from(c[p][b]).abs() / step).abs() < 0.01);
                    }
                }
            }
        }
    }

    /// A whole block through both directions, at every quantizer: the error
    /// of a sample stays below what half a step in each coefficient can add
    /// up to, and is 0 at the finest quantizers on flat blocks.
    #[test]
    fn whole_blocks_survive_both_directions() {
        let mut random = Random(5);
        for qp in 0..52u8 {
            let q = Quantiser::new(qp, 128);
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            for _ in 0..50 {
                let mut c: Blocks = [[0; 16]; 16];
                for value in c.as_flattened_mut() {
                    *value = random.below(101) as i16 - 50;
                }
                let before = c;
                forward(&mut c);
                let mut levels = [[0; 16]; 16];
                q.quantise(&c, 0, &mut levels);
                q.restore(&levels, &mut c);
                assert_eq!(legal(&c), [true; 16]);
                inverse(&mut c);
                let mut squares = 0.0;
                for (a, b) in before.as_flattened().iter().zip(c.as_flattened()) {
                    squares += f64::from(a - b).powi(2);
                }
                // Half a step at most is a third of that on average.
                let mean = squares / 256.0;
                assert!(mean <= step * step / 4.0 + 1.0, "qp {qp}: {mean} with step {step}");
            }
        }
    }

    #[test]
    fn dc_blocks_come_back_within_half_a_step() {
        let mut random = Random(31);
        for qp in 0..52u8 {
            let q = Quantiser::new(qp, 128);
            for _ in 0..50 {
                // What a flat residual of up to 100 leaves in each block.
                let dc: [i16; 16] = std::array::from_fn(|_| 16 * (random.below(201) as i16 - 100));
                let level = |v: i32| q.round(q.exact_dc(v)) * v.signum() as i16;
                let levels = forward_luma_dc(&dc).map(level);
                let restored = q.restore_luma_dc(&levels);
                let mut theirs = levels;
                dequant_luma_dc(&mut theirs, qp, &FLAT_WEIGHT_SCALE_4X4);
                assert_eq!(restored, theirs, "luma at QP {qp}");
                // A decoder's DC coefficient is four times the forward one.
                let step = f64::from(q.scale[0]) / 4.0;
                let error: f64 =
                    (0..16).map(|i| (f64::from(restored[i]) / 4.0 - f64::from(dc[i])).powi(2)).sum();
                assert!(error / 16.0 <= step * step / 3.0 + 2.0, "qp {qp}: {error}");

                let first: [i16; 4] = dc[..4].try_into().unwrap();
                let levels = forward_chroma_dc(first).map(level);
                let restored = q.restore_chroma_dc(levels);
                let mut theirs = levels;
                dequant_chroma_dc(&mut theirs, qp, &FLAT_WEIGHT_SCALE_4X4);
                assert_eq!(restored, theirs, "chroma at QP {qp}");
                let error: f64 =
                    (0..4).map(|i| (f64::from(restored[i]) / 4.0 - f64::from(first[i])).powi(2)).sum();
                assert!(error / 4.0 <= step * step / 3.0 + 2.0, "qp {qp}: {error}");
            }
        }
    }

    #[test]
    fn residuals_go_to_their_blocks_and_back() {
        let mut random = Random(77);
        let source: [u8; 256] = std::array::from_fn(|_| random.below(256) as u8);
        let prediction: [u8; 256] = std::array::from_fn(|_| random.below(256) as u8);
        let r = residual_luma(&source, &prediction);
        // Column 6, row 9 is in the block at (1, 2), at (2, 1) inside it.
        assert_eq!(r[6][9], i16::from(source[9 * 16 + 6]) - i16::from(prediction[9 * 16 + 6]));
        let mut out = [0; 256];
        add_luma(&prediction, &r, &mut out);
        assert_eq!(out, source);

        let source: [[u8; 64]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| random.below(256) as u8));
        let prediction: [[u8; 64]; 2] =
            std::array::from_fn(|_| std::array::from_fn(|_| random.below(256) as u8));
        let r = residual_chroma(&source, &prediction);
        assert_eq!(r[7][6], i16::from(source[1][5 * 8 + 3]) - i16::from(prediction[1][5 * 8 + 3]));
        let mut out = [[0; 64]; 2];
        add_chroma(&prediction, &r, &mut out);
        assert_eq!(out, source);
        // Clipping at both ends.
        add_chroma(&prediction, &[[300; LANES]; 16], &mut out);
        assert_eq!(out, [[255; 64]; 2]);
        add_chroma(&prediction, &[[-300; LANES]; 16], &mut out);
        assert_eq!(out, [[0; 64]; 2]);
    }

    /// Values the standard has no room for must not turn into others.
    #[test]
    fn dc_values_beyond_16_bits_are_refused() {
        let refused = |dc: &[i16]| dc.iter().all(|&dc| dc == i16::MAX);
        // At QP 51 a level of 7 in all of the values is 7 * 16 * 3584 / 4.
        let coarse = Quantiser::new(51, 128);
        assert!(refused(&coarse.restore_luma_dc(&[7; 16])));
        assert!(!refused(&coarse.restore_luma_dc(&[1; 16])));
        assert!(refused(&coarse.restore_chroma_dc([5; 4])));
        assert!(!refused(&coarse.restore_chroma_dc([4; 4])));
        // At QP 0 the sum of the levels already is too large.
        assert!(refused(&Quantiser::new(0, 128).restore_luma_dc(&[MAX_LEVEL; 16])));
        let mut c: Blocks = [[0; 16]; 16];
        c[0] = coarse.restore_luma_dc(&[7; 16]);
        assert_eq!(legal(&c), [false; 16]);
    }
}
