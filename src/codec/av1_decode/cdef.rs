//! The constrained directional enhancement filter, CDEF (7.15).
//!
//! It works in place, by bands of eight luma rows: the samples a band is
//! made from, two more rows above and below included, are copied first, and
//! the next band takes the ones it shares with it from that copy. Planes of
//! half the width are in one copy together, a sample of U and one of V in
//! turn, so that the filter always works on eight samples in a row.

use std::hint::black_box;
use std::ops::Range;

use super::frame::{Frame, Plane};
use super::header::FrameHeader;
use super::lanes::transpose;
use crate::avx2::{self, Kernel};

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
/// from every sample that it has no weight. As an `i16` it is lower than all of
/// them, for when the highest is looked for, and as a `u16` higher, for the
/// lowest.
const OUTSIDE: u16 = 0x8000;

/// The samples a band is made from: `REACH` rows and columns more than the
/// band on each side.
#[derive(Debug)]
pub struct Band {
    samples: Vec<u16>,
    stride: usize,
    /// From one sample to the next of the same plane: how many planes are in
    /// here.
    step: usize,
    /// The first row of the band that was loaded last.
    loaded: Option<usize>,
    /// A block with two more samples on each side, in rows of
    /// `WINDOW_STRIDE`.
    window: Window,
    /// For the search for a direction.
    room: Room,
}

const WINDOW_STRIDE: usize = 16;

/// So long that eight samples from any place that fits in a `u8` and those in
/// the next row are inside it.
type Window = [i16; 256 + WINDOW_STRIDE + 8];

impl Default for Band {
    fn default() -> Self {
        Band {
            samples: Vec::new(),
            stride: 0,
            step: 1,
            loaded: None,
            window: [0; 280],
            room: Room::default(),
        }
    }
}

impl Band {
    /// Takes the rows from `y` on, `h` and those around them, from one plane
    /// or from two, of which `width` columns and `height` rows count. Rows
    /// that `planes` doesn't have any more or that are filtered there already
    /// are in `above`.
    fn load(
        &mut self,
        planes: &[Plane],
        above: &[Plane],
        y: usize,
        h: usize,
        (width, height): (usize, usize),
    ) {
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
            let is_above = above.first().is_some_and(|above| above.holds(row));
            match if is_above { above } else { planes } {
                [plane] => to[..width].copy_from_slice(&plane.row(row)[..width]),
                [u, v] => {
                    let both = u.row(row)[..width].iter().zip(v.row(row));
                    for (to, (&u, &v)) in to.as_chunks_mut().0.iter_mut().zip(both) {
                        *to = [u, v];
                    }
                }
                _ => {}
            }
        }
    }

    /// Fills the window for the block of `h` rows at column `x`.
    #[inline(always)]
    fn move_window(&mut self, x: usize, h: usize) {
        let rows = self.window.as_chunks_mut::<WINDOW_STRIDE>().0;
        for (i, to) in rows.iter_mut().enumerate().take(h + 2 * REACH) {
            let from: &[u16; WINDOW_STRIDE] = self.samples[i * self.stride + x * self.step..]
                .first_chunk()
                .expect("rows are longer than they need to be");
            *to = from.map(|sample| sample as i16);
        }
    }

    /// The place of the first sample of the block in the window.
    fn start(&self) -> u8 {
        (REACH * (WINDOW_STRIDE + self.step)) as u8
    }

}

/// The CDEF process (7.15) of one frame.
#[derive(Default)]
pub struct Cdef {
    bands: [Band; 3],
}

impl Cdef {
    /// Gets ready for a frame. Gives whether it uses CDEF at all.
    pub fn start(&mut self, header: &FrameHeader) -> bool {
        for band in &mut self.bands {
            band.loaded = None;
        }
        let used = 1 << header.cdef.bits;
        let has_strength = |set: &[(u8, u8); 8]| set[..used].iter().any(|s| *s != (0, 0));
        has_strength(&header.cdef.y) || has_strength(&header.cdef.uv)
    }

    /// Filters the rows `mi_rows` of 4x4 blocks, in pairs. `planes` holds two
    /// rows more below them, not filtered yet, and `above` the two rows above
    /// them from before CDEF.
    pub fn filter_rows(
        &mut self,
        frame: &Frame,
        header: &FrameHeader,
        bit_depth: u8,
        planes: &mut [Plane; 3],
        above: &[Plane; 3],
        mi_rows: Range<usize>,
    ) {
        let bands = &mut self.bands;
        let shift = u32::from(bit_depth - 8);
        let cols64 = frame.mi_cols.div_ceil(16);
        for row in mi_rows.step_by(2) {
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
                    for (group, band) in groups(frame).into_iter().zip(bands.iter_mut()) {
                        let (sx, sy) = frame.subsampling(group.start);
                        let limits = ((frame.mi_cols * 4) >> sx, (frame.mi_rows * 4) >> sy);
                        let (planes, above) = (&planes[group.clone()], &above[group]);
                        band.load(planes, above, (row * 4) >> sy, 8 >> sy, limits);
                    }
                }
                cdef_block(frame, header.cdef.damping, strengths, shift, (row, col), planes, bands);
            }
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
    frame: &Frame,
    damping: u8,
    strengths: ((u8, u8), (u8, u8)),
    shift: u32,
    (row, col): (usize, usize),
    all_planes: &mut [Plane; 3],
    bands: &mut [Band; 3],
) {
    // Only a primary filter has a direction.
    let (direction, variance) = if strengths.0.0 != 0 || strengths.1.0 != 0 {
        find_direction(&mut bands[0], col * 4, shift)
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
        band.move_window(x, h);
        let filter = Filter { primary, secondary, damping, dir, shift };
        let mut filtered = [[0; 8]; 8];
        filter.run(band, is_at_edge, &mut filtered[..h]);
        match &mut all_planes[planes] {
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

/// Samples of two rows, eight of each, or what is computed for them.
type Lanes = [i16; 16];

/// Eight samples of the window from a place on, and those below them.
#[inline(always)]
fn two_rows(window: &Window, at: u8) -> Lanes {
    let at = usize::from(at);
    let mut rows = [0; 16];
    rows[..8].copy_from_slice(&window[at..][..8]);
    rows[8..].copy_from_slice(&window[at + WINDOW_STRIDE..][..8]);
    rows
}

/// The CDEF direction process (7.15.2) for the luma block at column `x`: the
/// direction and its variance.
fn find_direction(luma: &mut Band, x: usize, shift: u32) -> (usize, i32) {
    let start = REACH * (luma.stride + luma.step) + x * luma.step;
    let samples = &luma.samples[start..];
    let cost = avx2::run(Costs { samples, stride: luma.stride, shift, room: &mut luma.room });
    let (mut best, mut direction) = (0, 0);
    for (i, &cost) in cost.iter().enumerate() {
        if cost > best {
            (best, direction) = (cost, i);
        }
    }
    (direction, ((best - cost[(direction + 4) & 7]) >> 10) as i32)
}

/// A row of eight samples between zeros, so that the row can be read moved to
/// the right by up to eight places.
type Padded = [i16; 24];

/// A block for `Costs`: its rows, and its columns.
#[derive(Debug, Default)]
struct Room {
    rows: [Padded; 8],
    columns: [Padded; 8],
}

/// `cost` for each direction, but for one thing: the process takes 128 from
/// every sample first. That lowers all eight costs by the same, so neither
/// the best one nor the difference of two depends on it.
struct Costs<'a> {
    /// From the first one of the block on.
    samples: &'a [u16],
    stride: usize,
    /// What makes samples of 8 bits.
    shift: u32,
    room: &'a mut Room,
}

/// `Div_Table` (7.15.2) for each line of each direction. There are 15 lines in
/// a diagonal direction, 11 in one between a diagonal and an axis and 8 along
/// an axis.
static WEIGHTS: [[u32; 16]; 8] = {
    const DIAGONAL: [u32; 16] =
        [840, 420, 280, 210, 168, 140, 120, 105, 120, 140, 168, 210, 280, 420, 840, 0];
    const BETWEEN: [u32; 16] =
        [420, 210, 140, 105, 105, 105, 105, 105, 140, 210, 420, 0, 0, 0, 0, 0];
    const STRAIGHT: [u32; 16] =
        [105, 105, 105, 105, 105, 105, 105, 105, 0, 0, 0, 0, 0, 0, 0, 0];
    [DIAGONAL, BETWEEN, STRAIGHT, BETWEEN, DIAGONAL, BETWEEN, STRAIGHT, BETWEEN]
};

impl Kernel for Costs<'_> {
    type Output = [u32; 8];

    /// `black_box` keeps three steps apart that the compiler would otherwise
    /// join. It then follows every sample on its own from the first step to
    /// the last, which takes three times as long.
    #[inline(always)]
    fn run(self) -> [u32; 8] {
        let mut block = [0u16; 64];
        for (i, to) in block.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            to.copy_from_slice(&self.samples[i * self.stride..][..8]);
        }
        for sample in &mut block {
            *sample >>= self.shift & 15;
        }
        let mut block = block.map(|sample| sample as i16);
        fill(&mut self.room.rows, &block);
        transpose(&mut block);
        fill(&mut self.room.columns, &block);

        // Every row is moved by some samples against the one above it, after
        // which the samples of a line are below each other.
        let Room { rows, columns } = &*black_box(self.room);
        let lines = [
            lines(rows, [0, 1, 2, 3, 4, 5, 6, 7]),
            lines(columns, [0, 0, 1, 1, 2, 2, 3, 3]),
            lines(columns, [0; 8]),
            lines(columns, [3, 3, 2, 2, 1, 1, 0, 0]),
            lines(rows, [7, 6, 5, 4, 3, 2, 1, 0]),
            lines(rows, [3, 3, 2, 2, 1, 1, 0, 0]),
            lines(rows, [0; 8]),
            lines(rows, [0, 0, 1, 1, 2, 2, 3, 3]),
        ];

        let mut costs = [0u32; 8];
        let lines = black_box(&lines).iter().zip(black_box(&WEIGHTS));
        for (cost, (lines, weights)) in costs.iter_mut().zip(lines) {
            // At most 64 * 255 * 255 * 840, which fits.
            let mut sum = 0u32;
            for k in 0..16 {
                let line = i32::from(lines[k]);
                sum = sum.wrapping_add((line * line) as u32 * weights[k]);
            }
            *cost = sum;
        }
        costs
    }
}

/// Puts the rows of a block between their zeros.
#[inline(always)]
fn fill(rows: &mut [Padded; 8], block: &[i16; 64]) {
    for (to, from) in rows.iter_mut().zip(block.as_chunks::<8>().0) {
        to[8..16].copy_from_slice(from);
    }
}

/// The sums of the columns after row `i` was moved to the right by `moves[i]`.
#[inline(always)]
fn lines(rows: &[Padded; 8], moves: [usize; 8]) -> [i16; 16] {
    let mut lines = [0i16; 16];
    for (row, by) in rows.iter().zip(moves) {
        let row: &[i16; 16] = row[8 - by..].first_chunk().expect("rows of 24");
        for k in 0..16 {
            // Eight samples of 8 bits never get near the limit. But such sums
            // can't be put in another order, which keeps vectors whole.
            lines[k] = lines[k].saturating_add(row[k]);
        }
    }
    lines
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
    taps: [i16; N],
    strength: u16,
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
            taps: CDEF_PRI_TAPS[(self.primary >> self.shift & 1) as usize],
            strength: self.primary as u16,
            shift: adjusted(self.primary),
        };
        let [near, far] = CDEF_SEC_TAPS;
        let secondary = Side {
            offsets: [offset(6, 0), offset(2, 0), offset(6, 1), offset(2, 1)],
            taps: [near, near, far, far],
            strength: self.secondary as u16,
            shift: adjusted(self.secondary),
        };
        let (window, start) = (&band.window, band.start());
        let out = out.as_flattened_mut().as_chunks_mut().0;
        let (primary, secondary) = (&primary, &secondary);
        match (self.primary != 0, self.secondary != 0, is_at_edge) {
            (true, false, _) => {
                avx2::run(Rows::<true, false, false> { window, start, primary, secondary, out });
            }
            (false, _, _) => {
                avx2::run(Rows::<false, true, false> { window, start, primary, secondary, out });
            }
            (true, true, false) => {
                avx2::run(Rows::<true, true, false> { window, start, primary, secondary, out });
            }
            (true, true, true) => {
                avx2::run(Rows::<true, true, true> { window, start, primary, secondary, out });
            }
        }
    }
}

/// `constrain()` (7.15.3) for the difference between `p` and `x`: as much of it
/// as `strength` lets through.
#[inline(always)]
fn constrain(p: i16, x: i16, strength: u16, shift: u32) -> i16 {
    let difference = p.wrapping_sub(x);
    let size = difference.wrapping_abs() as u16;
    let limit = strength.saturating_sub(size >> (shift & 15)) as i16;
    difference.max(-limit).min(limit)
}

/// What the filter adds up for the samples `x`.
struct Sums {
    x: Lanes,
    sum: Lanes,
    max: Lanes,
    min: Lanes,
}

impl Sums {
    /// Takes in the two samples `a` and `b` on opposite sides of each. With
    /// `LIMITS` the highest and the lowest are kept too.
    #[inline(always)]
    fn add<const LIMITS: bool, const EDGE: bool>(
        &mut self,
        [a, b]: [Lanes; 2],
        tap: i16,
        strength: u16,
        shift: u32,
    ) {
        // All in one loop, so long that the compiler makes vectors of it before
        // it could unroll it.
        for i in 0..16 {
            let near = constrain(a[i], self.x[i], strength, shift);
            let far = constrain(b[i], self.x[i], strength, shift);
            self.sum[i] += tap * (near + far);
            if LIMITS {
                self.max[i] = self.max[i].max(a[i]).max(b[i]);
                self.min[i] = if EDGE {
                    (self.min[i] as u16).min(a[i] as u16).min(b[i] as u16) as i16
                } else {
                    self.min[i].min(a[i]).min(b[i])
                };
            }
        }
    }
}

/// The filter itself, two rows of eight samples at a time, with the primary
/// samples, the secondary ones or both. `EDGE` says that some may be
/// [`OUTSIDE`], which only matters where the limits do.
struct Rows<'a, const PRIMARY: bool, const SECONDARY: bool, const EDGE: bool> {
    window: &'a Window,
    start: u8,
    primary: &'a Side<2>,
    secondary: &'a Side<4>,
    out: &'a mut [[u16; 16]],
}

impl<const PRIMARY: bool, const SECONDARY: bool, const EDGE: bool> Kernel
    for Rows<'_, PRIMARY, SECONDARY, EDGE>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { window, start, primary, secondary, out } = self;
        for (y, out) in out.iter_mut().enumerate() {
            let at = start + (y * 2 * WINDOW_STRIDE) as u8;
            let x = two_rows(window, at);
            let mut sums = Sums { x, sum: [0; 16], max: x, min: x };
            // Written out for each pair of samples: the compiler makes no
            // vectors of a loop over them.
            macro_rules! add {
                ($side:expr, $k:literal) => {{
                    let Side { offsets, taps, strength, shift } = $side;
                    let ends = [at.wrapping_add(offsets[$k]), at.wrapping_sub(offsets[$k])];
                    let ends = ends.map(|at| two_rows(window, at));
                    if PRIMARY && SECONDARY {
                        sums.add::<true, EDGE>(ends, taps[$k], *strength, *shift);
                    } else {
                        sums.add::<false, EDGE>(ends, taps[$k], *strength, *shift);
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
            let Sums { x, sum, max, min } = sums;
            for i in 0..16 {
                let y = x[i] + ((8 + sum[i] + (sum[i] >> 15)) >> 4);
                // One set of samples alone weighs 12 / 16 at most, so the
                // result can't pass the farthest of them.
                out[i] = (if PRIMARY && SECONDARY { y.max(min[i]).min(max[i]) } else { y }) as u16;
            }
        }
    }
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
        band.load(std::slice::from_ref(plane), &[], y, 8, (24, 24));
        band.move_window(x, 8);
        band
    }

    /// The direction of the block in the middle.
    fn direction(plane: &Plane, shift: u32) -> (usize, i32) {
        find_direction(&mut band(plane, 8, 8), 8, shift)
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
        for sample in band.window.iter_mut().filter(|sample| **sample != OUTSIDE as i16) {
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
        band.load(std::slice::from_ref(&plane), &[], 8, 8, (24, 24));
        let column = |band: &Band| -> Vec<u16> {
            band.samples.chunks(band.stride).map(|row| row[2]).collect()
        };
        let expected: Vec<u16> = (6..18).collect();
        assert_eq!(column(&band), expected);
        // Without the band before it, the rows come from those that were
        // kept, even if the plane has them.
        band.loaded = None;
        let kept = Plane { data: [[6; 24], [7; 24]].concat(), top: 6, ..plane.clone() };
        band.load(std::slice::from_ref(&plane), &[kept], 8, 8, (24, 24));
        assert_eq!(column(&band), expected);
    }

    #[test]
    fn two_planes_share_a_band() {
        let u = plane(|i, j| (10 * i + j) as u16);
        let v = plane(|i, j| (100 + 10 * i + j) as u16);
        let mut band = Band::default();
        band.load(&[u, v], &[], 8, 4, (24, 24));
        band.move_window(8, 4);
        let second_row = two_rows(&band.window, band.start() + 16);
        assert_eq!(second_row[..8], [10, 110, 11, 111, 12, 112, 13, 113]);
        // The next sample of the same plane is two places further.
        let next = two_rows(&band.window, band.start() + 16 + 2);
        assert_eq!(next[..8], [11, 111, 12, 112, 13, 113, 14, 114]);
    }
}
