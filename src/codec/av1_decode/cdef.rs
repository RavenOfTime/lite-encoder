//! The constrained directional enhancement filter, CDEF (7.15).
//!
//! It works in place, by bands of eight luma rows: the samples a band is
//! made from, two more rows above and below included, are copied first, and
//! the next band takes the ones it shares with it from that copy. Planes of
//! half the width are in one copy together, a sample of U and one of V in
//! turn, so that the filter always works on eight samples in a row.

use std::ops::Range;

use super::frame::{Frame, Plane};
use super::header::FrameHeader;

/// `Div_Table` (7.15.2) for the lines of the diagonal directions, from the
/// outermost pair of lines to the middle one.
const DIAGONAL_WEIGHTS: [i32; 8] = [840, 420, 280, 210, 168, 140, 120, 105];
/// The same for the directions between a diagonal and an axis, whose five
/// middle lines are all complete.
const STEEP_WEIGHTS: [i32; 8] = [420, 210, 140, 105, 105, 105, 105, 105];
/// `Cdef_Uv_Dir` (7.15.1) for 4:2:2. The other formats keep the direction.
const CDEF_UV_DIR_422: [usize; 8] = [7, 0, 2, 4, 5, 6, 6, 6];
/// `Cdef_Pri_Taps` and `Cdef_Sec_Taps` (7.15.3).
const CDEF_PRI_TAPS: [[i16; 2]; 2] = [[4, 2], [3, 3]];
const CDEF_SEC_TAPS: [i16; 2] = [2, 1];
/// `Cdef_Directions` (7.15.3): rows and columns.
const CDEF_DIRECTIONS: [[(isize, isize); 2]; 8] = [
    [(-1, 1), (-2, 2)],
    [(0, 1), (-1, 2)],
    [(0, 1), (0, 2)],
    [(0, 1), (1, 2)],
    [(1, 1), (2, 2)],
    [(1, 0), (2, 1)],
    [(1, 0), (2, 0)],
    [(1, 0), (2, -1)],
];

/// How far the filter reaches.
const REACH: usize = 2;
/// Stands for a sample outside the picture (`CdefAvailable` 0). It is so far
/// from every sample that it has no weight, it is lower than all of them
/// when the highest is looked for, and higher as a `u16` for the lowest.
const OUTSIDE: i16 = i16::MIN;

/// The samples a band is made from: `REACH` rows and columns more than the
/// band on each side.
#[derive(Debug)]
pub struct Band {
    samples: Vec<i16>,
    stride: usize,
    /// From one sample to the next of the same plane: how many planes are in
    /// here.
    step: usize,
    /// The first row of the band that was loaded last.
    loaded: Option<usize>,
    /// A block with two more samples on each side, in rows of
    /// `WINDOW_STRIDE`. The array is so long that eight samples from any
    /// place that fits in a `u8` are inside it.
    window: [i16; WINDOW],
}

const WINDOW_STRIDE: usize = 16;
const WINDOW: usize = 256 + 8;

impl Default for Band {
    fn default() -> Self {
        Band { samples: Vec::new(), stride: 0, step: 1, loaded: None, window: [0; WINDOW] }
    }
}

impl Band {
    /// Takes the rows from `y` on, `h` and those around them, from one plane
    /// or from two, of which `width` columns and `height` rows count.
    fn load(&mut self, planes: &[Plane], y: usize, h: usize, (width, height): (usize, usize)) {
        self.step = planes.len();
        let border = REACH * self.step;
        // A few more, so that a window can take whole rows.
        let stride = width * self.step + 2 * border + WINDOW_STRIDE;
        self.stride = stride;
        self.samples.resize(stride * (h + 2 * REACH), OUTSIDE);
        let mut first = 0;
        if self.loaded.is_some_and(|loaded| loaded + h == y) {
            // The two rows above are filtered already.
            self.samples.copy_within(h * stride.., 0);
            first = 2 * REACH;
        }
        self.loaded = Some(y);
        for (i, to) in self.samples.chunks_exact_mut(stride).enumerate().skip(first) {
            // Row i is y + i - 2.
            let Some(row) = (y + i).checked_sub(REACH).filter(|row| *row < height) else {
                to.fill(OUTSIDE);
                continue;
            };
            to[..border].fill(OUTSIDE);
            to[border + width * self.step..].fill(OUTSIDE);
            let to = &mut to[border..];
            match planes {
                [plane] => {
                    for (to, &sample) in to.iter_mut().zip(&plane.row(row)[..width]) {
                        *to = sample as i16;
                    }
                }
                [u, v] => {
                    let both = u.row(row)[..width].iter().zip(v.row(row));
                    for (to, (&u, &v)) in to.as_chunks_mut().0.iter_mut().zip(both) {
                        *to = [u as i16, v as i16];
                    }
                }
                _ => {}
            }
        }
    }

    /// Fills the window for the block at column `x`.
    #[inline(always)]
    fn move_window(&mut self, x: usize) {
        let from = &self.samples[x * self.step..];
        let rows = self.window.as_chunks_mut::<WINDOW_STRIDE>().0;
        for (to, line) in rows.iter_mut().zip(from.chunks(self.stride)) {
            *to = *line.first_chunk().expect("rows are longer than they need to be");
        }
    }

    /// The place of the first sample of the block in the window.
    fn start(&self) -> u8 {
        (REACH * (WINDOW_STRIDE + self.step)) as u8
    }

    /// Eight samples of the window.
    #[inline(always)]
    fn at(&self, at: u8) -> &Lanes {
        self.window[usize::from(at)..].first_chunk().expect("any place has eight samples")
    }
}

/// The CDEF process (7.15) for the whole frame.
pub fn cdef(frame: &mut Frame, header: &FrameHeader, bit_depth: u8, bands: &mut [Band; 3]) {
    let used = 1 << header.cdef.bits;
    let has_strength = |set: &[(u8, u8); 8]| set[..used].iter().any(|s| *s != (0, 0));
    if !has_strength(&header.cdef.y) && !has_strength(&header.cdef.uv) {
        return;
    }
    for band in bands.iter_mut() {
        band.loaded = None;
    }
    let shift = u32::from(bit_depth - 8);
    let cols64 = frame.mi_cols.div_ceil(16);
    for row in (0..frame.mi_rows).step_by(2) {
        let mut is_loaded = false;
        for col in (0..frame.mi_cols).step_by(2) {
            let idx = frame.cdef_idx[row / 16 * cols64 + col / 16];
            let Ok(idx) = usize::try_from(idx) else { continue };
            let strengths = (header.cdef.y[idx], header.cdef.uv[idx]);
            if strengths == ((0, 0), (0, 0)) || is_skipped(frame, row, col) {
                continue;
            }
            if !is_loaded {
                is_loaded = true;
                for (planes, band) in groups(frame).into_iter().zip(bands.iter_mut()) {
                    let (sx, sy) = frame.subsampling(planes.start);
                    let limits = ((frame.mi_cols * 4) >> sx, (frame.mi_rows * 4) >> sy);
                    band.load(&frame.planes[planes], (row * 4) >> sy, 8 >> sy, limits);
                }
            }
            cdef_block(frame, header.cdef.damping, strengths, shift, (row, col), bands);
        }
    }
}

/// Which planes are filtered together, each group from a band of its own.
fn groups(frame: &Frame) -> [Range<usize>; 3] {
    match (frame.plane_count, frame.sub_x) {
        (1, _) => [0..1, 0..0, 0..0],
        (_, 1) => [0..1, 1..3, 0..0],
        _ => [0..1, 1..2, 2..3],
    }
}

/// Whether all four 4x4 blocks of an 8x8 block are skipped.
fn is_skipped(frame: &Frame, row: usize, col: usize) -> bool {
    [(0, 0), (1, 0), (0, 1), (1, 1)].iter().all(|(r, c)| frame.block(row + r, col + c).skip)
}

/// The CDEF block process (7.15.1). `strengths` are the primary and the
/// secondary one for luma, then those for chroma.
fn cdef_block(
    frame: &mut Frame,
    damping: u8,
    strengths: ((u8, u8), (u8, u8)),
    shift: u32,
    (row, col): (usize, usize),
    bands: &mut [Band; 3],
) {
    bands[0].move_window(col * 4);
    // Only a primary filter has a direction.
    let (direction, variance) = if strengths.0.0 != 0 || strengths.1.0 != 0 {
        find_direction(&bands[0], shift)
    } else {
        (0, 0)
    };
    // Whether the filters look past the edge of the picture.
    let is_at_edge =
        row == 0 || col == 0 || row + 2 >= frame.mi_rows || col + 2 >= frame.mi_cols;
    for (planes, band) in groups(frame).into_iter().zip(bands) {
        if planes.is_empty() {
            continue;
        }
        let is_luma = planes.start == 0;
        let (primary, secondary) = if is_luma { strengths.0 } else { strengths.1 };
        let mut primary = i16::from(primary) << shift;
        let secondary = i16::from(secondary) << shift;
        let mut damping = u32::from(damping) + shift;
        let mut dir = if primary == 0 { 0 } else { direction };
        let (sx, sy) = frame.subsampling(planes.start);
        let (x, y, h) = ((col * 4) >> sx, (row * 4) >> sy, 8 >> sy);
        if is_luma {
            // Stronger where the direction is clearer.
            let strength = match variance >> 6 {
                0 => 0,
                v => v.ilog2().min(12) as i16,
            };
            primary = if variance != 0 { (primary * (4 + strength) + 8) >> 4 } else { 0 };
        } else {
            damping -= 1;
            if primary != 0 && (sx, sy) == (1, 0) {
                dir = CDEF_UV_DIR_422[direction];
            }
        }
        if (primary, secondary) == (0, 0) {
            continue;
        }
        if !is_luma {
            band.move_window(x);
        }
        let filter = Filter { primary, secondary, damping, dir, shift };
        let mut filtered = [[0; 8]; 8];
        filter.run(band, is_at_edge, &mut filtered[..h]);
        match &mut frame.planes[planes] {
            [plane] => {
                for (i, row) in filtered[..h].iter().enumerate() {
                    plane.row_mut(y + i)[x..][..8].copy_from_slice(row);
                }
            }
            [u, v] => {
                for (i, row) in filtered[..h].iter().enumerate() {
                    let half = |from: usize| -> [u16; 4] {
                        std::array::from_fn(|k| row[2 * k + from])
                    };
                    u.row_mut(y + i)[x..][..4].copy_from_slice(&half(0));
                    v.row_mut(y + i)[x..][..4].copy_from_slice(&half(1));
                }
            }
            _ => {}
        }
    }
}

type Lanes = [i16; 8];

/// A row of up to eight samples or sums between zeros, so that the row can
/// be read moved to the right by up to eight places.
type Padded = [i16; 24];

/// The CDEF direction process (7.15.2) for a luma block: the direction and
/// its variance.
fn find_direction(luma: &Band, shift: u32) -> (usize, i32) {
    // The samples as 8 bits less 128, the sums of two next to each other in
    // a row, and of two in a column.
    let (mut rows, mut wide, mut high) = ([[0; 24]; 8], [[0; 24]; 8], [[0; 24]; 4]);
    load_rows(luma, shift, &mut rows);
    add_pairs(&rows, &mut wide, &mut high);
    let [down, across] = straight_costs(&rows);
    let [up_right, down_right] = diagonal_costs::<8, 14>(&rows, &DIAGONAL_WEIGHTS);
    let [flat_up, flat_down] = diagonal_costs::<8, 10>(&wide, &STEEP_WEIGHTS);
    let [steep_up, steep_down] = diagonal_costs::<4, 10>(&high, &STEEP_WEIGHTS);
    let cost =
        [up_right, flat_up, across, flat_down, down_right, steep_down, down, steep_up];
    let (mut best, mut direction) = (0, 0);
    for (i, &cost) in cost.iter().enumerate() {
        if cost > best {
            (best, direction) = (cost, i);
        }
    }
    (direction, (best - cost[(direction + 4) & 7]) >> 10)
}

// The four functions below are not inlined: only on their own do they
// become vector code.

#[inline(never)]
fn load_rows(luma: &Band, shift: u32, rows: &mut [Padded; 8]) {
    for (i, row) in rows.iter_mut().enumerate() {
        let samples: &Lanes = luma.at(luma.start() + (i * WINDOW_STRIDE) as u8);
        for k in 0..8 {
            row[8 + k] = (samples[k] >> (shift & 15)) - 128;
        }
    }
}

#[inline(never)]
fn add_pairs(rows: &[Padded; 8], wide: &mut [Padded; 8], high: &mut [Padded; 4]) {
    for (row, wide) in rows.iter().zip(wide) {
        for k in 0..4 {
            wide[8 + k] = row[8 + 2 * k] + row[8 + 2 * k + 1];
        }
    }
    for (i, high) in high.iter_mut().enumerate() {
        for k in 8..16 {
            high[k] = rows[2 * i][k] + rows[2 * i + 1][k];
        }
    }
}

/// `cost` for the lines down the columns and along the rows.
#[inline(never)]
fn straight_costs(rows: &[Padded; 8]) -> [i32; 2] {
    let (mut columns, mut across) = ([0i16; 8], 0);
    for row in rows {
        let row: &Lanes = row[8..].first_chunk().expect("a row");
        for (sum, sample) in columns.iter_mut().zip(row) {
            *sum += sample;
        }
        let sum: i32 = row.iter().map(|&sample| i32::from(sample)).sum();
        across += sum * sum;
    }
    let down: i32 = columns.iter().map(|&sum| i32::from(sum) * i32::from(sum)).sum();
    // Eight samples in each line.
    [down * 105, across * 105]
}

/// `cost` for two directions that mirror each other: every row lies one
/// line further than the one above it, or one line back. The two lines that
/// are as far from the first and from the last one, `LAST`, have the same
/// weight.
#[inline(never)]
fn diagonal_costs<const N: usize, const LAST: usize>(
    rows: &[Padded; N],
    weights: &[i32; 8],
) -> [i32; 2] {
    let mut lines = [[0i16; 16]; 2];
    for (i, row) in rows.iter().enumerate() {
        for (lines, by) in lines.iter_mut().zip([i, N - 1 - i]) {
            let moved: &[i16; 16] = row[8 - by..].first_chunk().expect("a row of 24");
            for (line, sample) in lines.iter_mut().zip(moved) {
                *line += sample;
            }
        }
    }
    let [ahead, back] = &lines;
    [weigh_lines::<LAST>(ahead, weights), weigh_lines::<LAST>(back, weights)]
}

/// The weighted squares of the lines for [`diagonal_costs`].
#[inline(never)]
fn weigh_lines<const LAST: usize>(lines: &[i16; 16], weights: &[i32; 8]) -> i32 {
    // A line from the eighth on is the partner of one before it.
    let partners: [i16; 8] =
        std::array::from_fn(|k| if LAST - k >= 8 { lines[LAST - k] } else { 0 });
    let mut cost = 0;
    for k in 0..8 {
        let (line, partner) = (i32::from(lines[k]), i32::from(partners[k]));
        cost += (line * line + partner * partner) * weights[k];
    }
    cost
}

/// The parameters of the CDEF filter process (7.15.3).
struct Filter {
    primary: i16,
    secondary: i16,
    damping: u32,
    dir: usize,
    /// `coeffShift`.
    shift: u32,
}

/// Which samples a filter compares with: at `offsets` in both directions, in
/// places of the window that wrap around, with the strength and the shift
/// for the damping of `constrain()`.
struct Side<const N: usize> {
    offsets: [u8; N],
    taps: [Lanes; N],
    strength: [u16; 8],
    shift: u32,
}

impl Filter {
    /// The CDEF filter process (7.15.3) for the first rows of the block in
    /// the window of `band`.
    fn run(&self, band: &Band, is_at_edge: bool, out: &mut [[u16; 8]]) {
        // dampingAdj of constrain().
        let adjusted = |strength: i16| match strength {
            0 => 0,
            s => self.damping.saturating_sub(s.ilog2()),
        };
        let offset = |turn: usize, k: usize| {
            let (dy, dx) = CDEF_DIRECTIONS[(self.dir + turn) & 7][k];
            (dy * WINDOW_STRIDE as isize + dx * band.step as isize) as u8
        };
        let primary = Side {
            offsets: [offset(0, 0), offset(0, 1)],
            taps: CDEF_PRI_TAPS[(self.primary >> self.shift & 1) as usize].map(|tap| [tap; 8]),
            strength: [self.primary as u16; 8],
            shift: adjusted(self.primary),
        };
        let [near, far] = CDEF_SEC_TAPS;
        let secondary = Side {
            offsets: [offset(6, 0), offset(2, 0), offset(6, 1), offset(2, 1)],
            taps: [[near; 8], [near; 8], [far; 8], [far; 8]],
            strength: [self.secondary as u16; 8],
            shift: adjusted(self.secondary),
        };
        let filter_row = match (self.primary != 0, self.secondary != 0, is_at_edge) {
            (true, false, _) => filter_row::<true, false, false>,
            (false, _, _) => filter_row::<false, true, false>,
            (true, true, false) => filter_row::<true, true, false>,
            (true, true, true) => filter_row::<true, true, true>,
        };
        for (row, out) in out.iter_mut().enumerate() {
            let middle = band.start() + (row * WINDOW_STRIDE) as u8;
            filter_row(band, middle, &primary, &secondary, out);
        }
    }
}

/// `constrain()` (7.15.3) for the differences between `p` and `x`: as much
/// of each as `strength` lets through.
#[inline(always)]
fn constrain(p: &Lanes, x: &Lanes, strength: &[u16; 8], shift: u32) -> Lanes {
    std::array::from_fn(|i| {
        let difference = p[i].wrapping_sub(x[i]);
        let size = difference.wrapping_abs() as u16;
        let limit = strength[i].saturating_sub(size >> (shift & 15)) as i16;
        difference.max(-limit).min(limit)
    })
}

/// What the filter adds up for eight samples.
struct Sums {
    sum: Lanes,
    max: Lanes,
    min: Lanes,
}

impl Sums {
    /// Takes in the two samples on opposite sides of each of `x`. With
    /// `LIMITS` the highest and the lowest are kept too.
    #[inline(always)]
    fn add<const LIMITS: bool, const EDGE: bool>(
        &mut self,
        x: &Lanes,
        [a, b]: [&Lanes; 2],
        taps: &Lanes,
        (strength, shift): (&[u16; 8], u32),
    ) {
        let near = constrain(a, x, strength, shift);
        let far = constrain(b, x, strength, shift);
        for i in 0..8 {
            self.sum[i] += taps[i] * (near[i] + far[i]);
        }
        if LIMITS {
            for i in 0..8 {
                self.max[i] = self.max[i].max(a[i]).max(b[i]);
            }
            for i in 0..8 {
                self.min[i] = if EDGE {
                    (self.min[i] as u16).min(a[i] as u16).min(b[i] as u16) as i16
                } else {
                    self.min[i].min(a[i]).min(b[i])
                };
            }
        }
    }
}

/// The filter itself for a row of eight samples, with the primary samples,
/// the secondary ones or both. `EDGE` says that some may be [`OUTSIDE`],
/// which only matters where the limits do. Not inlined: inside a loop over
/// rows the compiler makes vectors across the rows instead.
#[inline(never)]
fn filter_row<const PRIMARY: bool, const SECONDARY: bool, const EDGE: bool>(
    band: &Band,
    middle: u8,
    primary: &Side<2>,
    secondary: &Side<4>,
    out: &mut [u16; 8],
) {
    let x = band.at(middle);
    let mut sums = Sums { sum: [0; 8], max: *x, min: *x };
    macro_rules! add {
        ($side:expr, $k:literal) => {{
            let offset = $side.offsets[$k];
            let ends =
                [band.at(middle.wrapping_add(offset)), band.at(middle.wrapping_sub(offset))];
            let limits = (&$side.strength, $side.shift);
            if PRIMARY && SECONDARY {
                sums.add::<true, EDGE>(x, ends, &$side.taps[$k], limits);
            } else {
                sums.add::<false, EDGE>(x, ends, &$side.taps[$k], limits);
            }
        }};
    }
    if PRIMARY {
        add!(primary, 0);
        add!(primary, 1);
    }
    if SECONDARY {
        add!(secondary, 0);
        add!(secondary, 1);
        add!(secondary, 2);
        add!(secondary, 3);
    }
    let Sums { sum, max, min } = sums;
    *out = std::array::from_fn(|i| {
        let y = x[i] + ((8 + sum[i] + (sum[i] >> 15)) >> 4);
        // One set of samples alone weighs 12 / 16 at most, so the result
        // can't pass the farthest of them.
        (if PRIMARY && SECONDARY { y.max(min[i]).min(max[i]) } else { y }) as u16
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An 8x8 block, in the middle of others.
    fn plane(sample: impl Fn(usize, usize) -> u16) -> Plane {
        let mut plane = Plane::new(24, 24, (24, 24));
        for i in 0..8 {
            for j in 0..8 {
                plane.row_mut(8 + i)[8 + j] = sample(i, j);
            }
        }
        plane
    }

    /// The band from row `y` on with its window at column `x`.
    fn band(plane: &Plane, y: usize, x: usize) -> Band {
        let mut band = Band::default();
        band.load(std::slice::from_ref(plane), y, 8, (24, 24));
        band.move_window(x);
        band
    }

    /// The direction of the block in the middle.
    fn direction(plane: &Plane, shift: u32) -> (usize, i32) {
        find_direction(&band(plane, 8, 8), shift)
    }

    #[test]
    fn the_direction_is_the_one_along_which_samples_are_equal() {
        // The number of the line through a sample, for each direction.
        let lines: [fn(usize, usize) -> usize; 8] = [
            |i, j| i + j,
            |i, j| i + j / 2,
            |i, _| i,
            |i, j| 3 + i - j / 2,
            |i, j| 7 + i - j,
            |i, j| 3 + j - i / 2,
            |_, j| j,
            |i, j| j + i / 2,
        ];
        for (wanted, line) in lines.iter().enumerate() {
            let sample = |i, j| ((line(i, j) + 1).pow(2) * 37 % 251) as u16;
            let (found, variance) = direction(&plane(sample), 0);
            assert_eq!(found, wanted);
            // More bits only matter in the filter itself.
            let ten_bits = plane(|i, j| sample(i, j) << 2 | (i as u16 & 3));
            assert_eq!(direction(&ten_bits, 2), (wanted, variance));
        }
    }

    #[test]
    fn the_variance_of_a_clear_and_of_no_direction() {
        assert_eq!(direction(&plane(|_, _| 77), 0).1, 0);
        assert_eq!(direction(&plane(|_, _| 128), 0), (0, 0));
        // Rows of 16 above and below the middle: each sums to 128, so the
        // best direction has 8 * 128 * 128 * 105 and the one across it 0.
        let rows = plane(|i, _| if i % 2 == 0 { 144 } else { 112 });
        assert_eq!(direction(&rows, 0), (2, 13440));
    }

    #[test]
    fn a_lone_sample_is_pulled_towards_its_neighbours() {
        let mut plane = plane(|_, _| 100);
        plane.data.fill(100);
        plane.row_mut(12)[12] = 110;
        // A primary filter of strength 4 along rows, damping 3 + 2.
        let filter = Filter { primary: 4, secondary: 0, damping: 5, dir: 2, shift: 0 };
        let mut out = [[0; 8]; 8];
        filter.run(&band(&plane, 8, 8), false, &mut out);
        // Each difference of 10 counts 4 - (10 >> 3) = 3, with the weights
        // 4 and 2 on both sides: -36 / 16 is rounded to -2.
        assert_eq!(out[4], [100, 100, 100, 101, 108, 101, 100, 100]);
        assert_eq!(out[3], [100; 8]);
    }

    #[test]
    fn samples_outside_the_picture_do_not_count() {
        let mut plane = plane(|_, _| 100);
        plane.data.fill(100);
        plane.row_mut(1)[22] = 108;
        let mut band = band(&plane, 0, 16);
        let row = |i: usize| &band.samples[i * band.stride..][..28];
        assert_eq!(row(1), [OUTSIDE; 28]);
        assert_eq!(row(3)[..3], [OUTSIDE, OUTSIDE, 100]);
        assert_eq!(row(3)[23..], [100, 108, 100, OUTSIDE, OUTSIDE]);
        // Both filters in the corner, the primary one along rows.
        let filter = Filter { primary: 4, secondary: 4, damping: 5, dir: 2, shift: 0 };
        let mut out = [[0; 8]; 8];
        filter.run(&band, true, &mut out);
        assert_eq!((out[0][0], out[7]), (100, [100; 8]));
        // A difference of 8 counts 4 - (8 >> 3) = 3. The primary samples: 4
        // on both sides, 2 on the left only. The secondary ones: (1, 1),
        // (1, -1), (-1, 1) and (-1, -1) with 2, and those two away, of which
        // only (2, -2) is in the picture, with 1. -(30 + 24 + 3) / 16 is
        // rounded to -4.
        assert_eq!(out[1][6], 104);
        // The highest and the lowest sample leave the missing ones out.
        for sample in band.window.iter_mut().filter(|sample| **sample != OUTSIDE) {
            *sample = 0;
        }
        filter.run(&band, true, &mut out);
        assert_eq!(out, [[0; 8]; 8]);
    }

    #[test]
    fn a_band_keeps_the_rows_above_from_before_the_filter() {
        let mut plane = plane(|_, _| 0);
        for y in 0..24 {
            plane.row_mut(y).fill(y as u16);
        }
        let mut band = band(&plane, 0, 0);
        // The filter writes the first band.
        plane.data[..8 * 24].fill(77);
        band.load(std::slice::from_ref(&plane), 8, 8, (24, 24));
        let column: Vec<i16> = band.samples.chunks(band.stride).map(|row| row[2]).collect();
        assert_eq!(column, (6..18).collect::<Vec<i16>>());
        // Without the band before it, the rows come from the plane.
        band.loaded = None;
        band.load(std::slice::from_ref(&plane), 8, 8, (24, 24));
        assert_eq!(band.samples[2], 77);
    }

    #[test]
    fn two_planes_share_a_band() {
        let u = plane(|i, j| (10 * i + j) as u16);
        let v = plane(|i, j| (100 + 10 * i + j) as u16);
        let mut band = Band::default();
        band.load(&[u, v], 8, 4, (24, 24));
        band.move_window(8);
        assert_eq!(*band.at(band.start() + 16), [10, 110, 11, 111, 12, 112, 13, 113]);
        // The next sample of the same plane is two places further.
        assert_eq!(*band.at(band.start() + 16 + 2), [11, 111, 12, 112, 13, 113, 14, 114]);
    }
}
