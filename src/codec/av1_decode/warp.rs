//! Warped motion: the samples a block takes from its neighbours (7.10.4),
//! the model estimated from them (7.11.3.8), its split into two shears
//! (7.11.3.6, 7.11.3.7) and the prediction of 8x8 samples with it
//! (7.11.3.5).

use super::filters::Output;
use super::inter::Source;
use super::inter_tables::{DIV_LUT, WARPED_FILTERS};
use super::lanes::{interleave_halves, weighted_sum};
use super::mvpred::Mv;
use super::sample::Sample;
use super::tables::*;
use super::tile::{Block, TileDecoder};

/// `WARPEDMODEL_PREC_BITS`, `WARP_PARAM_REDUCE_BITS`,
/// `WARPEDMODEL_NONDIAGAFFINE_CLAMP` and `WARPEDMODEL_TRANS_CLAMP` (3).
const WARPEDMODEL_PREC_BITS: u32 = 16;
const WARP_PARAM_REDUCE_BITS: u32 = 6;
const WARPEDMODEL_NONDIAGAFFINE_CLAMP: i64 = 1 << 13;
const WARPEDMODEL_TRANS_CLAMP: i64 = 1 << 23;
/// `WARPEDDIFF_PREC_BITS` and `WARPEDPIXEL_PREC_SHIFTS` (3).
const WARPEDDIFF_PREC_BITS: u32 = 10;
const WARPEDPIXEL_PREC_SHIFTS: i32 = 64;
/// `DIV_LUT_BITS` and `DIV_LUT_PREC_BITS` (3).
const DIV_LUT_BITS: u32 = 8;
const DIV_LUT_PREC_BITS: u32 = 14;
/// `LEAST_SQUARES_SAMPLES_MAX` and `LS_MV_MAX` (3).
const LEAST_SQUARES_SAMPLES_MAX: usize = 8;
const LS_MV_MAX: i32 = 256;

/// `Round2Signed()` (4.7).
fn round2_signed(v: i64, shift: u32) -> i64 {
    if shift == 0 {
        return v;
    }
    ((v.abs() + (1 << (shift - 1))) >> shift) * v.signum()
}

/// `CandList` with `NumSamples` (7.10.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WarpSamples {
    pub count: usize,
    /// Row and column of the middle of a block, then of where it comes
    /// from, in eighths of a luma sample.
    pub list: [[i32; 4]; LEAST_SQUARES_SAMPLES_MAX],
    /// `NumSamplesScanned`.
    scanned: usize,
}

/// An affine model that the block warp process can use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Warp {
    /// `warpParams`.
    params: [i32; 6],
    /// `alpha`, `beta`, `gamma` and `delta`.
    shear: [i32; 4],
}

impl Warp {
    /// The setup shear process (7.11.3.6). `None` when `warpValid` is 0.
    pub fn new(params: [i32; 6]) -> Option<Warp> {
        let p = params.map(i64::from);
        if p[2] <= 0 {
            // No model that a stream can have; there is no divisor for 0.
            return None;
        }
        let clip = |v: i64| v.clamp(-32768, 32767);
        let one = 1 << WARPEDMODEL_PREC_BITS;
        let (shift, factor) = resolve_divisor(p[2]);
        let divide = |v: i64| round2_signed(v * factor, shift);
        let shear = [
            clip(p[2] - one),
            clip(p[3]),
            clip(divide(p[4] << WARPEDMODEL_PREC_BITS)),
            clip(p[5] - divide(p[3] * p[4]) - one),
        ]
        .map(|v| {
            (round2_signed(v, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS) as i32
        });
        let [alpha, beta, gamma, delta] = shear.map(i32::abs);
        let is_valid = 4 * alpha + 7 * beta < one as i32 && 4 * gamma + 4 * delta < one as i32;
        is_valid.then_some(Warp { params, shear })
    }
}

/// The resolve divisor process (7.11.3.7) for a divisor above 0: `divShift`
/// and `divFactor`.
fn resolve_divisor(d: i64) -> (u32, i64) {
    let n = d.ilog2();
    let e = d - (1 << n);
    let f = if n > DIV_LUT_BITS {
        round2_signed(e, n - DIV_LUT_BITS)
    } else {
        e << (DIV_LUT_BITS - n)
    };
    (n + DIV_LUT_PREC_BITS, i64::from(DIV_LUT[f as usize]))
}

/// The warp estimation process (7.11.3.8) for a block of `w4` by `h4` 4x4
/// blocks at (`row`, `col`) with the vector `mv`: `LocalWarpParams`, or
/// `None` when `LocalValid` is 0.
fn estimate(
    samples: &WarpSamples,
    (row, col): (usize, usize),
    (w4, h4): (usize, usize),
    mv: Mv,
) -> Option<[i32; 6]> {
    let mid_y = (row * 4 + h4 * 2) as i32 - 1;
    let mid_x = (col * 4 + w4 * 2) as i32 - 1;
    // A[ 0 ][ 0 ], A[ 0 ][ 1 ] and A[ 1 ][ 1 ].
    let mut a = [0i64; 3];
    let mut bx = [0i64; 2];
    let mut by = [0i64; 2];
    let product = |a: i32, b: i32| i64::from(((a * b) >> 2) + (a + b));
    for sample in &samples.list[..samples.count] {
        let sy = sample[0] - mid_y * 8;
        let sx = sample[1] - mid_x * 8;
        let dy = sample[2] - (mid_y * 8 + mv[0]);
        let dx = sample[3] - (mid_x * 8 + mv[1]);
        if (sx - dx).abs() < LS_MV_MAX && (sy - dy).abs() < LS_MV_MAX {
            a[0] += product(sx, sx) + 8;
            a[1] += product(sx, sy) + 4;
            a[2] += product(sy, sy) + 8;
            bx[0] += product(sx, dx) + 8;
            bx[1] += product(sy, dx) + 4;
            by[0] += product(sx, dy) + 4;
            by[1] += product(sy, dy) + 8;
        }
    }
    let det = a[0] * a[2] - a[1] * a[1];
    if det <= 0 {
        // It is never below 0: that would take samples no block can have.
        return None;
    }
    let (shift, mut factor) = resolve_divisor(det);
    let shift = match shift.checked_sub(WARPEDMODEL_PREC_BITS) {
        Some(shift) => shift,
        None => {
            factor <<= WARPEDMODEL_PREC_BITS - shift;
            0
        }
    };
    // The sums can take 47 bits and the factor 15.
    let divide = |v: i64, middle: i64| {
        let most = WARPEDMODEL_NONDIAGAFFINE_CLAMP - 1;
        let v = i128::from(v) * i128::from(factor);
        let round = if shift == 0 { 0 } else { 1 << (shift - 1) };
        let size = (v.abs() + round) >> shift;
        ((size * v.signum()) as i64).clamp(middle - most, middle + most)
    };
    let one = 1 << WARPEDMODEL_PREC_BITS;
    let p2 = divide(a[2] * bx[0] - a[1] * bx[1], one);
    let p3 = divide(-a[1] * bx[0] + a[0] * bx[1], 0);
    let p4 = divide(a[2] * by[0] - a[1] * by[1], 0);
    let p5 = divide(-a[1] * by[0] + a[0] * by[1], one);
    let (x, y) = (i64::from(mid_x), i64::from(mid_y));
    let eighth = 1 << (WARPEDMODEL_PREC_BITS - 3);
    let vx = i64::from(mv[1]) * eighth - (x * (p2 - one) + y * p3);
    let vy = i64::from(mv[0]) * eighth - (x * p4 + y * (p5 - one));
    let clip = |v: i64| v.clamp(-WARPEDMODEL_TRANS_CLAMP, WARPEDMODEL_TRANS_CLAMP - 1);
    Some([clip(vx), clip(vy), p2, p3, p4, p5].map(|v| v as i32))
}

/// The local warp of a block with `motion_mode` `LOCALWARP`, `None` when
/// `LocalValid` is 0 after both processes.
pub fn local_warp(b: &Block, samples: &WarpSamples) -> Option<Warp> {
    let params = estimate(samples, (b.row, b.col), (b.w4, b.h4), b.mvs[0])?;
    Warp::new(params)
}

impl TileDecoder<'_> {
    /// The find warp samples process (7.10.4).
    pub fn find_warp_samples(&mut self, b: &Block) {
        let (mut top_left, mut top_right) = (true, true);
        let mut samples = WarpSamples::default();
        if b.avail_up {
            let width = |col: usize| {
                1 << MI_WIDTH_LOG2[usize::from(self.frame.block(b.row - 1, col).size)]
            };
            let first = width(b.col);
            if b.w4 <= first {
                // Where the block above starts, to the left of this one.
                let offset = b.col & (first - 1);
                top_left &= offset == 0;
                top_right &= first - offset <= b.w4;
                self.add_warp_sample(b, -1, 0, &mut samples);
            } else {
                let mut i = 0;
                while i < b.w4.min(self.frame.mi_cols - b.col) {
                    self.add_warp_sample(b, -1, i as isize, &mut samples);
                    i += width(b.col + i).min(b.w4);
                }
            }
        }
        if b.avail_left {
            let height = |row: usize| {
                1 << MI_HEIGHT_LOG2[usize::from(self.frame.block(row, b.col - 1).size)]
            };
            let first = height(b.row);
            if b.h4 <= first {
                top_left &= b.row & (first - 1) == 0;
                self.add_warp_sample(b, 0, -1, &mut samples);
            } else {
                let mut i = 0;
                while i < b.h4.min(self.frame.mi_rows - b.row) {
                    self.add_warp_sample(b, i as isize, -1, &mut samples);
                    i += height(b.row + i).min(b.h4);
                }
            }
        }
        if top_left {
            self.add_warp_sample(b, -1, -1, &mut samples);
        }
        if top_right && b.w4.max(b.h4) <= 16 {
            self.add_warp_sample(b, -1, b.w4 as isize, &mut samples);
        }
        if samples.count == 0 && samples.scanned > 0 {
            // Only long differences: the first one has to do.
            samples.count = 1;
        }
        self.work.warp_samples = samples;
    }

    /// The add sample process (7.10.4.2).
    fn add_warp_sample(
        &self,
        b: &Block,
        delta_row: isize,
        delta_col: isize,
        samples: &mut WarpSamples,
    ) {
        let (row, col) = (b.row as isize + delta_row, b.col as isize + delta_col);
        if samples.scanned >= LEAST_SQUARES_SAMPLES_MAX || !self.is_inside(row, col) {
            return;
        }
        let (row, col) = (row as usize, col as usize);
        let Some(block) = self.frame.decoded_block(row, col) else { return };
        if block.ref_frame != [b.ref_frame[0], -1] {
            return;
        }
        let (w4, h4) = block_size4(usize::from(block.size));
        let mid_y = ((row & !(h4 - 1)) * 4 + h4 * 2) as i32 - 1;
        let mid_x = ((col & !(w4 - 1)) * 4 + w4 * 2) as i32 - 1;
        let mv = block.mvs[0].map(i32::from);
        let threshold = (b.w4.max(b.h4) as i32 * 4).clamp(16, 112);
        let is_close = (mv[0] - b.mvs[0][0]).abs() + (mv[1] - b.mvs[0][1]).abs() <= threshold;
        samples.scanned += 1;
        if !is_close && samples.scanned > 1 {
            return;
        }
        samples.list[samples.count] =
            [mid_y * 8, mid_x * 8, mid_y * 8 + mv[0], mid_x * 8 + mv[1]];
        samples.count += usize::from(is_close);
    }
}

/// The block warp process (7.11.3.5) for a whole block of `w` by `h` samples
/// at (`x`, `y`) of a plane, 8x8 samples at a time. Both sides are multiples
/// of 8.
pub fn predict<O: Output>(
    output: O,
    warp: &Warp,
    source: &Source<O::Sample>,
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    out: &mut [O::Value],
    out_stride: usize,
) {
    let [alpha, beta, gamma, delta] = warp.shear;
    let p = warp.params.map(i64::from);
    let (sx, sy) = source.sub;
    let first_shift = output.first_shift();
    let first_round = (1 << first_shift) >> 1;
    let filter = |position: i32| {
        // Round2() with the first of the three samples the table covers.
        let at = (position + (1 << (WARPEDDIFF_PREC_BITS - 1))) >> WARPEDDIFF_PREC_BITS;
        &WARPED_FILTERS[((at + WARPEDPIXEL_PREC_SHIFTS) as usize).min(WARPED_FILTERS.len() - 1)]
    };
    let mut edge = [O::Sample::default(); 15 * 16];
    // Rows of 8 values after the first filter, and the same as columns of
    // 16. The last row is never used.
    let mut rows = [0i16; 128];
    let mut columns = [0i16; 128];
    for (row8, lines) in out.chunks_mut(out_stride * 8).take(h / 8).enumerate() {
        for col8 in 0..w / 8 {
            let src_x = ((x + col8 * 8 + 4) << sx) as i64;
            let src_y = ((y + row8 * 8 + 4) << sy) as i64;
            let x4 = (p[2] * src_x + p[3] * src_y + p[0]) >> sx;
            let y4 = (p[4] * src_x + p[5] * src_y + p[1]) >> sy;
            let fraction = |v: i64| (v & 0xffff) as i32;
            // A model can point far away. Every place beyond the edges of
            // the picture is the same.
            let whole = |v: i64| (v >> WARPEDMODEL_PREC_BITS).clamp(-(1 << 20), 1 << 20) as i32;
            let (samples, stride) =
                source.area(whole(x4) - 7, whole(y4) - 7, 15, 15, &mut edge, 16);
            for (i, row) in rows.as_chunks_mut::<8>().0.iter_mut().take(15).enumerate() {
                let line: &[O::Sample; 15] = window(samples, i * stride);
                let line = line.map(O::Sample::to_i16);
                let start = fraction(x4) + beta * (i as i32 - 7) - alpha * 4;
                for (j, value) in row.iter_mut().enumerate() {
                    let sum = weighted_sum(window(&line, j), filter(start + alpha * j as i32));
                    *value = ((sum + first_round) >> first_shift) as i16;
                }
            }
            interleave_halves(&rows, &mut columns);
            interleave_halves(&columns, &mut rows);
            interleave_halves(&rows, &mut columns);
            interleave_halves(&columns, &mut rows);
            let columns: &[[i16; 16]; 8] = rows.as_chunks().0.first_chunk().expect("8 columns");
            for (i, line) in lines.chunks_mut(out_stride).enumerate() {
                let start = fraction(y4) + delta * (i as i32 - 4) - gamma * 4;
                let line = line[col8 * 8..][..8].iter_mut();
                for (j, (value, column)) in line.zip(columns).enumerate() {
                    let taps = filter(start + gamma * j as i32);
                    *value = output.finish(weighted_sum(window(column, i & 7), taps));
                }
            }
        }
    }
}

/// `N` entries of a slice from `at` on.
#[inline(always)]
fn window<T, const N: usize>(slice: &[T], at: usize) -> &[T; N] {
    slice[at..].first_chunk().expect("the area holds them")
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: i32 = 1 << WARPEDMODEL_PREC_BITS;

    #[test]
    fn a_model_is_split_into_two_shears_if_they_are_small() {
        let shear = |p2: i32, p3: i32, p4: i32, p5: i32| {
            Warp::new([5, -7, ONE + p2, p3, p4, ONE + p5]).map(|warp| warp.shear)
        };
        // All four become multiples of 64, and the last one loses the
        // product of the other two.
        assert_eq!(shear(0, 0, 0, 0), Some([0; 4]));
        assert_eq!(shear(1000, -500, 0, 95), Some([1024, -512, 0, 64]));
        assert_eq!(shear(0, 1000, 1000, 40), Some([0, 1024, 1024, 0]));
        assert_eq!(shear(0, 1000, 0, 40), Some([0, 1024, 0, 64]));
        // The third is divided by what the first one scales to.
        assert_eq!(shear(ONE, 0, 4096, 0), None);
        assert_eq!(shear(8191, 0, 4608, 0), Some([8192, 0, 4096, 0]));
        // 4 alpha + 7 beta and 4 gamma + 4 delta stay below 1 << 16.
        assert!(shear(16384 - 64, 0, 0, 0).is_some());
        assert!(shear(16384, 0, 0, 0).is_none());
        assert!(shear(-16384, 0, 0, 0).is_none());
        assert!(shear(0, 146 * 64, 0, 0).is_some());
        assert!(shear(0, 147 * 64, 0, 0).is_none());
        assert!(shear(0, 0, 8192, 8192 - 64).is_some());
        assert!(shear(0, 0, 8192, 8192).is_none());
        assert!(shear(0, 0, -8192, -8192).is_none());
        // There is no divisor for a model that turns the picture over.
        assert!(shear(-ONE, 0, 0, 0).is_none());
        assert!(shear(-2 * ONE, 0, 0, 0).is_none());
    }

    #[test]
    fn a_local_warp_follows_from_the_motion_of_the_neighbours() {
        // A block of 16x16 samples at (32, 32) that moves by (4, 8) eighths.
        // The expected models come from the formulas of 7.11.3.8, worked out
        // apart from this program.
        let model = |list: &[[i32; 4]]| {
            let mut samples = WarpSamples { count: list.len(), ..WarpSamples::default() };
            samples.list[..list.len()].copy_from_slice(list);
            estimate(&samples, (8, 8), (4, 4), [4, 8])
        };
        let samples = [[280, 312, 284, 320], [312, 280, 316, 290], [280, 280, 282, 286]];
        assert_eq!(model(&samples), Some([-7589, -96283, 64500, 2911, 1673, 67172]));
        // One that moves by 32 samples more doesn't count.
        let mut far = samples;
        far[0][2] = 584;
        assert_eq!(model(&far[..2]), Some([215881, 32807, 61038, 643, 0, 65535]));
        assert_eq!(model(&far[1..2]), model(&far[..2]));
        // Without any that counts there is no model.
        assert_eq!(model(&[[280, 312, 600, 320]]), None);
        assert_eq!(model(&[]), None);
        // A model of its own can be too much for the warp process.
        let b = Block { row: 8, col: 8, w4: 4, h4: 4, mvs: [[4, 8], [0; 2]], ..Block::default() };
        let with = |list: &[[i32; 4]]| {
            let mut samples = WarpSamples { count: list.len(), ..WarpSamples::default() };
            samples.list[..list.len()].copy_from_slice(list);
            local_warp(&b, &samples).map(|warp| warp.params)
        };
        assert_eq!(with(&samples), model(&samples));
        assert_eq!(with(&[]), None);
    }
}
