//! The deblocking filter (7.14).

use std::ops::Range;

use super::frame::{BlockInfo, Frame, Plane};
use super::header::{FrameHeader, INTRA_FRAME, SEG_LVL_ALT_LF_Y_V};
use super::lanes::interleave_halves;
use super::sample::{Depth, Sample};
use super::tables::*;
use super::tile::Block;

/// `MAX_LOOP_FILTER` (3).
const MAX_LOOP_FILTER: i32 = 63;

/// The adaptive filter strength selection process (7.14.5) of a block, for
/// all four values of `i`: vertical and horizontal luma edges, U and V.
pub fn levels(header: &FrameHeader, b: &Block, delta_lf: &[i8; 4]) -> [u8; 4] {
    let filter = &header.loop_filter;
    // The deltas for the reference and, in inter blocks, for modeType.
    let reference = usize::from(b.ref_frame[0].unsigned_abs() & 7);
    let mut mode_delta = i32::from(filter.ref_deltas[reference]);
    if reference != INTRA_FRAME {
        let is_moving = !matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV);
        mode_delta += i32::from(filter.mode_deltas[usize::from(is_moving)]);
    }
    std::array::from_fn(|i| {
        let delta = delta_lf[if header.delta.lf_multi { i } else { 0 }];
        let mut level =
            (i32::from(delta) + i32::from(filter.level[i])).clamp(0, MAX_LOOP_FILTER);
        if let Some(data) = header.segmentation.feature(b.segment_id, SEG_LVL_ALT_LF_Y_V + i) {
            level = (level + data).clamp(0, MAX_LOOP_FILTER);
        }
        if filter.delta_enabled {
            let shift = level >> 5;
            level += mode_delta << shift;
        }
        level.clamp(0, MAX_LOOP_FILTER) as u8
    })
}

/// `limitBd`, `blimitBd` and `threshBd` (7.14.4, 7.14.6.2).
#[derive(Debug, Clone, Copy)]
struct Strength {
    limit: i16,
    blimit: i16,
    thresh: i16,
}

impl Strength {
    fn new(level: u8, sharpness: u8, bit_depth: u8) -> Strength {
        let (level, sharpness) = (i16::from(level), i16::from(sharpness));
        let shift = i16::from(sharpness > 0) + i16::from(sharpness > 4);
        let mut limit = level >> shift;
        if sharpness > 0 {
            limit = limit.min(9 - sharpness);
        }
        let limit = limit.max(1);
        let scale = bit_depth - 8;
        Strength {
            limit: limit << scale,
            blimit: (2 * (level + 2) + limit) << scale,
            thresh: (level >> 4) << scale,
        }
    }
}

/// The loop filter process (7.14.1) of one frame.
pub struct Deblocking {
    /// By level.
    strengths: [Strength; 64],
    bit_depth: u8,
    /// Whether each plane is filtered.
    planes: [bool; 3],
    /// The size of the picture in luma samples.
    size: (usize, usize),
}

impl Deblocking {
    /// `None` when the frame has no deblocking.
    pub fn new(header: &FrameHeader, bit_depth: u8) -> Option<Deblocking> {
        let filter = &header.loop_filter;
        if filter.level[0] == 0 && filter.level[1] == 0 {
            return None;
        }
        Some(Deblocking {
            strengths: std::array::from_fn(|level| {
                Strength::new(level as u8, filter.sharpness, bit_depth)
            }),
            bit_depth,
            planes: [true, filter.level[2] != 0, filter.level[3] != 0],
            size: (header.size.width as usize, header.size.height as usize),
        })
    }

    /// Filters the edges in the row of 64x64 blocks that starts with row
    /// `mi_row` of 4x4 blocks.
    ///
    /// The specification filters all vertical edges of the frame first and
    /// then all horizontal ones. No filter reaches across a row of 64x64 blocks
    /// but upwards from its first edge, so this can do one row after the other.
    /// `planes` has to hold 8 luma rows more above it.
    pub fn filter_row<S: Sample>(
        &self,
        frame: &Frame,
        planes: &mut [Plane<S>; 3],
        mi_row: usize,
    ) {
        for (i, plane) in planes.iter_mut().enumerate().take(frame.plane_count) {
            if !self.planes[i] {
                continue;
            }
            let (sx, sy) = frame.subsampling(i);
            // Edges that start outside the picture are left alone.
            let end = (self.size.0.div_ceil(4 << sx), self.size.1.div_ceil(4 << sy));
            let rows = mi_row >> sy..((mi_row + 16) >> sy).min(end.1);
            let mut edges = Edges {
                stride: plane.stride,
                top: plane.top,
                data: &mut plane.data,
                depth: Depth::new(self.bit_depth),
                strengths: &self.strengths,
            };
            vertical_edges(frame, i, rows.clone(), end.0, Queues::new(&mut edges));
            horizontal_edges(frame, i, rows, end.0, Queues::new(&mut edges));
        }
    }
}

/// Whether the filter leaves the edges between transform blocks inside a
/// block alone: `skip && is_inter` of 7.14.2.
fn has_only_block_edges(block: &BlockInfo) -> bool {
    block.skip && block.is_inter
}

/// The edge loop filter process (7.14.2) for the vertical edges of some rows
/// of 4x4 blocks. Each edge is decided for 4 lines at a time.
fn vertical_edges<S: Sample>(
    frame: &Frame,
    plane: usize,
    rows: Range<usize>,
    end: usize,
    mut queues: Queues<S, false>,
) {
    let (sx, sy) = frame.subsampling(plane);
    let cols = frame.mi_cols >> sx;
    let edges = &*queues.edges;
    let (stride, top) = (edges.stride, edges.top);
    let level_index = if plane == 0 { 0 } else { plane + 1 };
    for row in rows {
        let sizes = &frame.tx_sizes[plane][row * cols..][..end];
        let numbers = frame.block_numbers(row << sy | sy);
        // The size and the level to the left.
        let mut previous = None;
        let mut col = 0;
        while col < end {
            let tx_log2 = TX_WIDTH_LOG2[usize::from(sizes[col])];
            let block = &frame.blocks[numbers[col << sx | sx] as usize];
            let level = block.levels[level_index];
            if let Some((previous_log2, previous_level)) = previous {
                let block4 = (1usize << MI_WIDTH_LOG2[usize::from(block.size)] >> sx).max(1);
                let level = if level == 0 { previous_level } else { level };
                if level != 0 && (!has_only_block_edges(block) || col % block4 == 0) {
                    let at = (row * 4 - top) * stride + col * 4;
                    queues.push(plane, tx_log2.min(previous_log2), at, level);
                }
            }
            previous = Some((tx_log2, level));
            // On to the next transform block.
            let width = 1 << (tx_log2 - 2);
            col += width - (col & (width - 1));
        }
    }
    queues.finish(plane);
}

/// The same for the horizontal edges.
fn horizontal_edges<S: Sample>(
    frame: &Frame,
    plane: usize,
    rows: Range<usize>,
    end: usize,
    mut queues: Queues<S, true>,
) {
    let (sx, sy) = frame.subsampling(plane);
    let cols = frame.mi_cols >> sx;
    let edges = &*queues.edges;
    let (stride, top) = (edges.stride, edges.top);
    let level_index = plane + 1;
    for row in rows.start.max(1)..rows.end {
        let (above, sizes) = frame.tx_sizes[plane][(row - 1) * cols..].split_at(cols);
        let mi_row = row << sy | sy;
        let numbers = frame.block_numbers(mi_row);
        let numbers_above = frame.block_numbers(mi_row - (1 << sy));
        let mut col = 0;
        while col < end {
            let tx = usize::from(sizes[col]);
            let (tx_log2, width) = (TX_HEIGHT_LOG2[tx], 1 << (TX_WIDTH_LOG2[tx] - 2));
            let next = (col + width - (col & (width - 1))).min(end);
            let columns = col..next;
            col = next;
            if row & ((1 << (tx_log2 - 2)) - 1) != 0 {
                continue;
            }
            let block = &frame.blocks[numbers[columns.start << sx | sx] as usize];
            let block4 = (1usize << MI_HEIGHT_LOG2[usize::from(block.size)] >> sy).max(1);
            if has_only_block_edges(block) && row % block4 != 0 {
                continue;
            }
            let own_level = block.levels[level_index];
            for col in columns {
                let mut level = own_level;
                if level == 0 {
                    let block = &frame.blocks[numbers_above[col << sx | sx] as usize];
                    level = block.levels[level_index];
                    if level == 0 {
                        continue;
                    }
                }
                let previous_log2 = TX_HEIGHT_LOG2[usize::from(above[col])];
                let at = (row * 4 - top) * stride + col * 4;
                queues.push(plane, tx_log2.min(previous_log2), at, level);
            }
        }
    }
    queues.finish(plane);
}

/// The samples of a plane and what the filters need besides.
struct Edges<'a, S> {
    data: &'a mut [S],
    stride: usize,
    /// Which row of the plane `data` starts with.
    top: usize,
    depth: Depth<S>,
    strengths: &'a [Strength; 64],
}

/// Edges that wait until two of the same filter size are there: the filters
/// work on eight lines. No two edges of the same direction reach the same
/// samples, so their order doesn't matter.
struct Queues<'a, 'b, S, const HORIZONTAL: bool> {
    edges: &'a mut Edges<'b, S>,
    /// Where the first sample behind the edge is and the level, by filter
    /// size: 4, 8 (in chroma 6) and 16.
    waiting: [Option<(usize, u8)>; 3],
}

impl<'a, 'b, S: Sample, const HORIZONTAL: bool> Queues<'a, 'b, S, HORIZONTAL> {
    fn new(edges: &'a mut Edges<'b, S>) -> Self {
        Queues { edges, waiting: [None; 3] }
    }

    /// Takes four lines of an edge between transform blocks of which the
    /// smaller one has `1 << size_log2` samples across the edge.
    #[inline(always)]
    fn push(&mut self, plane: usize, size_log2: u8, at: usize, level: u8) {
        // The filter size process (7.14.3).
        let size = usize::from(size_log2 - 2).min(if plane == 0 { 2 } else { 1 });
        match self.waiting[size].take() {
            None => self.waiting[size] = Some((at, level)),
            Some(first) => self.edges.filter::<HORIZONTAL>(plane, size, [first, (at, level)]),
        }
    }

    /// Filters what still waits.
    fn finish(self, plane: usize) {
        for size in 0..3 {
            if let Some(last) = self.waiting[size] {
                // The same lines twice give the same result twice.
                self.edges.filter::<HORIZONTAL>(plane, size, [last; 2]);
            }
        }
    }
}

/// One sample of each of eight lines.
type Lanes = [i16; 8];

/// [`Strength`] for each of eight lines.
struct Limits {
    limit: Lanes,
    blimit: Lanes,
    thresh: Lanes,
}

impl<S: Sample> Edges<'_, S> {
    #[inline(always)]
    fn filter<const HORIZONTAL: bool>(
        &mut self,
        plane: usize,
        size: usize,
        edges: [(usize, u8); 2],
    ) {
        match (size, plane) {
            (0, _) => self.filter_lines::<HORIZONTAL, 4, 4, 32>(edges),
            (1, 0) => self.filter_lines::<HORIZONTAL, 8, 8, 64>(edges),
            (1, _) => self.filter_lines::<HORIZONTAL, 6, 8, 64>(edges),
            _ => self.filter_lines::<HORIZONTAL, 16, 16, 128>(edges),
        }
    }

    /// The sample filtering process (7.14.6) for two times four lines.
    /// `TAPS` is `filterLen`, `N` how many samples of a line are looked at,
    /// and `AREA` is `8 * N`.
    #[inline(never)]
    fn filter_lines<
        const HORIZONTAL: bool,
        const TAPS: usize,
        const N: usize,
        const AREA: usize,
    >(
        &mut self,
        edges: [(usize, u8); 2],
    ) {
        let stride = self.stride;
        let [first, second] = edges.map(|(_, level)| self.strengths[usize::from(level & 63)]);
        let both = |value: fn(&Strength) -> i16| {
            let (first, second) = (value(&first), value(&second));
            [first, first, first, first, second, second, second, second]
        };
        let limits = Limits {
            limit: both(|strength| strength.limit),
            blimit: both(|strength| strength.blimit),
            thresh: both(|strength| strength.thresh),
        };
        let across = if HORIZONTAL { stride } else { 1 };
        let at = edges.map(|(at, _)| at - N / 2 * across);
        let mut lines = [0; AREA];
        if HORIZONTAL {
            load_rows(self.data, at, stride, &mut lines);
        } else {
            load_columns::<S, N, AREA>(self.data, at, stride, &mut lines);
        }
        let max = self.depth.max();
        let changed = match TAPS {
            4 => filter_4(lines.first_chunk_mut().expect("4 samples"), &limits, max),
            6 => filter_6(lines.first_chunk_mut().expect("8 samples"), &limits, max),
            8 => filter_8(lines.first_chunk_mut().expect("8 samples"), &limits, max),
            _ => filter_16(lines.first_chunk_mut().expect("16 samples"), &limits, max),
        };
        if !changed {
            return;
        }
        if HORIZONTAL {
            store_rows(self.data, at, stride, &lines);
        } else {
            store_columns::<S, N, AREA>(self.data, at, stride, &mut lines);
        }
    }
}

/// Loads eight columns across a horizontal edge.
#[inline(always)]
fn load_rows<S: Sample, const AREA: usize>(
    data: &[S],
    at: [usize; 2],
    stride: usize,
    lines: &mut [i16; AREA],
) {
    if at[1] == at[0] + 4 {
        // Side by side, as most are.
        for (i, line) in lines.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let from: &[S; 8] = window(data, at[0] + i * stride);
            *line = from.map(S::to_i16);
        }
        return;
    }
    for (i, line) in lines.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        for (half, at) in line.as_chunks_mut::<4>().0.iter_mut().zip(at) {
            let from: &[S; 4] = window(data, at + i * stride);
            *half = from.map(S::to_i16);
        }
    }
}

/// The way back of [`load_rows`].
#[inline(always)]
fn store_rows<S: Sample, const AREA: usize>(
    data: &mut [S],
    at: [usize; 2],
    stride: usize,
    lines: &[i16; AREA],
) {
    if at[1] == at[0] + 4 {
        for (i, line) in lines.as_chunks::<8>().0.iter().enumerate() {
            *window_mut(data, at[0] + i * stride) = line.map(|s| S::from_u16(s as u16));
        }
        return;
    }
    for (i, line) in lines.as_chunks::<8>().0.iter().enumerate() {
        for (half, at) in line.as_chunks::<4>().0.iter().zip(at) {
            *window_mut(data, at + i * stride) = half.map(|s| S::from_u16(s as u16));
        }
    }
}

/// Loads eight rows across a vertical edge, `N` samples of each.
#[inline(always)]
fn load_columns<S: Sample, const N: usize, const AREA: usize>(
    data: &[S],
    at: [usize; 2],
    stride: usize,
    lines: &mut [i16; AREA],
) {
    let mut rows = [0; AREA];
    for (i, row) in rows.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        let from: &[S; N] = window(data, at[i / 4] + i % 4 * stride);
        *row = from.map(S::to_i16);
    }
    // The place of a sample is its row in three bits followed by its number
    // in the line. Each step moves the first bit to the end.
    interleave_halves(&rows, lines);
    interleave_halves(lines, &mut rows);
    interleave_halves(&rows, lines);
}

/// The way back of [`load_columns`].
#[inline(always)]
fn store_columns<S: Sample, const N: usize, const AREA: usize>(
    data: &mut [S],
    at: [usize; 2],
    stride: usize,
    lines: &mut [i16; AREA],
) {
    let mut rows = [0; AREA];
    interleave_halves(lines, &mut rows);
    interleave_halves(&rows, lines);
    if N >= 8 {
        interleave_halves(lines, &mut rows);
        if N == 16 {
            interleave_halves(&rows, lines);
        }
    }
    let rows = if N == 8 { &rows } else { &*lines };
    for (i, row) in rows.as_chunks::<N>().0.iter().enumerate() {
        *window_mut(data, at[i / 4] + i % 4 * stride) = row.map(|s| S::from_u16(s as u16));
    }
}

/// `N` samples from `at` on.
#[inline(always)]
fn window<S, const N: usize>(data: &[S], at: usize) -> &[S; N] {
    data[at..].first_chunk().expect("the edges are inside the plane")
}

#[inline(always)]
fn window_mut<S, const N: usize>(data: &mut [S], at: usize) -> &mut [S; N] {
    data[at..].first_chunk_mut().expect("the edges are inside the plane")
}

/// Eight values, by lane. The loop counts on purpose: the compiler makes
/// longer code of an iterator.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn lanes(value: impl Fn(usize) -> i16) -> Lanes {
    let mut out = [0; 8];
    for i in 0..8 {
        out[i] = value(i);
    }
    out
}

/// The larger ones of `most` and `| a - b |`.
#[inline(always)]
fn farther(most: &Lanes, a: &Lanes, b: &Lanes) -> Lanes {
    lanes(|i| most[i].max((a[i] - b[i]).abs()))
}

/// -1 where `value` is above `limit`, and 0 elsewhere.
#[inline(always)]
fn above(value: &Lanes, limit: &Lanes) -> Lanes {
    lanes(|i| -i16::from(value[i] > limit[i]))
}

/// Whether a mask is set in any lane.
#[inline(always)]
fn any(mask: &Lanes) -> bool {
    mask.iter().fold(0, |all, lane| all | lane) != 0
}

/// Lanes of `yes` where the mask is set and of `no` elsewhere.
#[inline(always)]
fn select(mask: &Lanes, yes: &Lanes, no: &Lanes) -> Lanes {
    lanes(|i| (yes[i] & mask[i]) | (no[i] & !mask[i]))
}

/// The masks of the filter mask process (7.14.6.2) for the four samples in
/// the middle: `hevMask`, and the lines that no filter changes, unless
/// samples farther away have larger differences than `most`.
#[inline(always)]
fn masks([p1, p0, q0, q1]: [&Lanes; 4], far: &Lanes, limits: &Limits) -> (Lanes, Lanes) {
    let near = farther(&farther(&[0; 8], p1, p0), q1, q0);
    let most = lanes(|i| near[i].max(far[i]));
    let step = lanes(|i| (p0[i] - q0[i]).abs() * 2 + ((p1[i] - q1[i]).abs() >> 1));
    let (sides, middle) = (above(&most, &limits.limit), above(&step, &limits.blimit));
    (above(&near, &limits.thresh), lanes(|i| sides[i] | middle[i]))
}

/// The narrow filter process (7.14.6.3) for p1, p0, q0 and q1, where
/// `is_off` isn't set. `max` is the largest sample.
#[inline(always)]
fn narrow(
    [p1, p0, q0, q1]: [&Lanes; 4],
    high_variance: &Lanes,
    is_off: &Lanes,
    max: i16,
) -> [Lanes; 4] {
    // The largest value of filter4_clamp().
    let top = max >> 1;
    let clamp = |v: i16| v.max(-top - 1).min(top);
    let filter = lanes(|i| {
        let base = clamp(p1[i] - q1[i]) & high_variance[i];
        clamp(base + 3 * (q0[i] - p0[i])) & !is_off[i]
    });
    let filter1 = lanes(|i| (filter[i] + 4).min(top) >> 3);
    let filter2 = lanes(|i| (filter[i] + 3).min(top) >> 3);
    let outer = lanes(|i| ((filter1[i] + 1) >> 1) & !high_variance[i]);
    let clip = |v: i16| v.max(0).min(max);
    [
        lanes(|i| clip(p1[i] + outer[i])),
        lanes(|i| clip(p0[i] + filter2[i])),
        lanes(|i| clip(q0[i] - filter1[i])),
        lanes(|i| clip(q1[i] - outer[i])),
    ]
}

/// The filters of 4 samples. Gives whether anything may have changed.
#[inline(never)]
fn filter_4(lines: &mut [i16; 32], limits: &Limits, max: i16) -> bool {
    let lines = lines.as_chunks_mut::<8>().0;
    let middle = [&lines[0], &lines[1], &lines[2], &lines[3]];
    let (high_variance, is_off) = masks(middle, &[0; 8], limits);
    if is_off == [-1; 8] {
        return false;
    }
    let filtered = narrow(middle, &high_variance, &is_off, max);
    lines.copy_from_slice(&filtered);
    true
}

/// Sums for the wide filter process (7.14.6.4): each of `2 * N` samples in
/// the middle of `SPAN` becomes the average of the `2 * N + 1` around it,
/// where the `2 * N2 + 1` in the middle count twice. Samples beyond the ends
/// are like the last ones.
#[inline(always)]
fn wide<const N: usize, const N2: usize, const SPAN: usize>(
    s: &[Lanes; SPAN],
    log2: u32,
) -> [Lanes; SPAN] {
    let at = |i: usize, delta: isize| -> &Lanes {
        &s[(i as isize + delta).clamp(0, SPAN as isize - 1) as usize]
    };
    let mut out = *s;
    // 16 samples of 12 bits fit in 16 bits without a sign.
    let mut sum = [1 << (log2 - 1); 8];
    let add = |sum: &mut [u16; 8], s: &Lanes| {
        for i in 0..8 {
            sum[i] = sum[i].wrapping_add(s[i] as u16);
        }
    };
    let subtract = |sum: &mut [u16; 8], s: &Lanes| {
        for i in 0..8 {
            sum[i] = sum[i].wrapping_sub(s[i] as u16);
        }
    };
    let (n, n2) = (N as isize, N2 as isize);
    for delta in -n..=n {
        add(&mut sum, at(1, delta));
    }
    for delta in -n2..=n2 {
        add(&mut sum, at(1, delta));
    }
    for (k, out) in out.iter_mut().enumerate().take(2 * N + 1).skip(1) {
        *out = lanes(|i| (sum[i] >> log2) as i16);
        add(&mut sum, at(k, n + 1));
        subtract(&mut sum, at(k, -n));
        add(&mut sum, at(k, n2 + 1));
        subtract(&mut sum, at(k, -n2));
    }
    out
}

/// The filters of up to 6 samples, which only chroma has. The first and the
/// last of the 8 are not looked at.
#[inline(never)]
fn filter_6(lines: &mut [i16; 64], limits: &Limits, max: i16) -> bool {
    let lines = lines.as_chunks_mut::<8>().0;
    let s: &mut [Lanes; 6] = lines[1..].first_chunk_mut().expect("there are 7");
    let middle = [&s[1], &s[2], &s[3], &s[4]];
    let far = farther(&farther(&[0; 8], &s[0], &s[1]), &s[5], &s[4]);
    let (high_variance, is_off) = masks(middle, &far, limits);
    if is_off == [-1; 8] {
        return false;
    }
    // Lines whose samples are all close to p0 and to q0.
    let mut most = farther(&farther(&[0; 8], &s[0], &s[2]), &s[5], &s[3]);
    most = farther(&farther(&most, &s[1], &s[2]), &s[4], &s[3]);
    let uneven = above(&most, &[(max + 1) >> 8; 8]);
    let is_flat = lanes(|i| !(uneven[i] | is_off[i]));
    let filtered = narrow(middle, &high_variance, &is_off, max);
    if any(&is_flat) {
        let smooth = wide::<2, 1, 6>(s, 3);
        for k in 1..5 {
            s[k] = select(&is_flat, &smooth[k], &filtered[k - 1]);
        }
    } else {
        s[1..5].copy_from_slice(&filtered);
    }
    true
}

/// The masks and the filters of up to 8 samples: gives where they count as
/// flat, or `None` when no line changes.
#[inline(always)]
fn up_to_8(s: &mut [Lanes; 8], limits: &Limits, max: i16) -> Option<Lanes> {
    let middle = [&s[2], &s[3], &s[4], &s[5]];
    let mut far = farther(&farther(&[0; 8], &s[0], &s[1]), &s[7], &s[6]);
    far = farther(&farther(&far, &s[1], &s[2]), &s[6], &s[5]);
    let (high_variance, is_off) = masks(middle, &far, limits);
    if is_off == [-1; 8] {
        return None;
    }
    let mut most = farther(&farther(&[0; 8], &s[0], &s[3]), &s[7], &s[4]);
    most = farther(&farther(&most, &s[1], &s[3]), &s[6], &s[4]);
    most = farther(&farther(&most, &s[2], &s[3]), &s[5], &s[4]);
    let uneven = above(&most, &[(max + 1) >> 8; 8]);
    let is_flat = lanes(|i| !(uneven[i] | is_off[i]));
    let filtered = narrow(middle, &high_variance, &is_off, max);
    if any(&is_flat) {
        let smooth = wide::<3, 0, 8>(s, 3);
        s[1] = select(&is_flat, &smooth[1], &s[1]);
        for k in 2..6 {
            s[k] = select(&is_flat, &smooth[k], &filtered[k - 2]);
        }
        s[6] = select(&is_flat, &smooth[6], &s[6]);
    } else {
        s[2..6].copy_from_slice(&filtered);
    }
    Some(is_flat)
}

#[inline(never)]
fn filter_8(lines: &mut [i16; 64], limits: &Limits, max: i16) -> bool {
    let s: &mut [Lanes; 8] = lines.as_chunks_mut::<8>().0.first_chunk_mut().expect("there are 8");
    up_to_8(s, limits, max).is_some()
}

/// The filters of up to 14 samples. The first and the last of the 16 are not
/// looked at.
#[inline(never)]
fn filter_16(lines: &mut [i16; 128], limits: &Limits, max: i16) -> bool {
    let s: &mut [Lanes; 14] = lines[8..].as_chunks_mut::<8>().0.first_chunk_mut().expect("15");
    let before = *s;
    let inner: &mut [Lanes; 8] = s[3..].first_chunk_mut().expect("there are 11");
    let Some(mut is_flat) = up_to_8(inner, limits, max) else { return false };
    if any(&is_flat) {
        let mut most = [0; 8];
        for k in 0..3 {
            most = farther(&farther(&most, &before[k], &before[6]), &before[13 - k], &before[7]);
        }
        let uneven = above(&most, &[(max + 1) >> 8; 8]);
        is_flat = lanes(|i| is_flat[i] & !uneven[i]);
        if any(&is_flat) {
            let smooth = wide::<6, 1, 14>(&before, 4);
            for k in 1..13 {
                s[k] = select(&is_flat, &smooth[k], &s[k]);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    #[test]
    fn levels_add_up_the_frame_the_block_and_the_segment() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = (*parts.header).clone();
        header.loop_filter.level = [10, 20, 30, 62];
        header.loop_filter.delta_enabled = false;
        header.delta.lf_multi = false;
        let block = |segment_id| Block { segment_id, ..Block::default() };
        // One delta for all four, within 0 to 63.
        assert_eq!(levels(&header, &block(0), &[5, 1, 1, 1]), [15, 25, 35, 63]);
        assert_eq!(levels(&header, &block(0), &[-15, 1, 1, 1]), [0, 5, 15, 47]);
        header.delta.lf_multi = true;
        assert_eq!(levels(&header, &block(0), &[5, -5, 1, -2]), [15, 15, 31, 60]);
        // A segment adds its own to one of them, after the first limit.
        header.segmentation.enabled = true;
        header.segmentation.features[3][SEG_LVL_ALT_LF_Y_V + 3] = Some(-10);
        assert_eq!(levels(&header, &block(3), &[5, -5, 1, 7]), [15, 15, 31, 53]);
        assert_eq!(levels(&header, &block(2), &[5, -5, 1, 7]), [15, 15, 31, 63]);
        // The delta of intra blocks counts twice from level 32 on.
        header.loop_filter.delta_enabled = true;
        header.loop_filter.ref_deltas[INTRA_FRAME] = 2;
        assert_eq!(levels(&header, &block(3), &[5, -5, 1, 7]), [17, 17, 33, 57]);
        assert_eq!(levels(&header, &block(2), &[5, -5, 2, 7]), [17, 17, 36, 63]);
    }

    #[test]
    fn levels_of_inter_blocks_follow_reference_and_motion() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = (*parts.header).clone();
        header.loop_filter.level = [10, 32, 10, 63];
        header.loop_filter.delta_enabled = true;
        header.loop_filter.ref_deltas = [1, 0, 0, 0, -1, 0, -1, -3];
        header.loop_filter.mode_deltas = [-2, 4];
        header.delta.lf_multi = false;
        let levels_of = |ref_frame, y_mode| {
            let b = Block { ref_frame, y_mode, ..Block::default() };
            levels(&header, &b, &[0; 4])
        };
        // An intra block has no delta for its mode, which is 0 here.
        assert_eq!(levels_of([0, -1], 0), [11, 34, 11, 63]);
        // The deltas of the first reference, and of standing or moving.
        assert_eq!(levels_of([1, -1], NEARESTMV), [14, 40, 14, 63]);
        assert_eq!(levels_of([1, 7], GLOBAL_GLOBALMV), [8, 28, 8, 59]);
        assert_eq!(levels_of([7, -1], GLOBALMV), [5, 22, 5, 53]);
        assert_eq!(levels_of([4, 7], NEW_NEWMV), [13, 38, 13, 63]);
    }

    #[test]
    fn strengths_follow_level_and_sharpness() {
        let of = |level, sharpness, bit_depth| {
            let s = Strength::new(level, sharpness, bit_depth);
            [s.limit, s.blimit, s.thresh]
        };
        assert_eq!(of(40, 0, 8), [40, 124, 2]);
        assert_eq!(of(40, 0, 10), [160, 496, 8]);
        // Halved, and at most 9 - 3; then a quarter, and at most 9 - 7.
        assert_eq!(of(40, 3, 8), [6, 90, 2]);
        assert_eq!(of(6, 3, 8), [3, 19, 0]);
        assert_eq!(of(40, 7, 8), [2, 86, 2]);
        assert_eq!(of(1, 7, 8), [1, 7, 0]);
    }
}
