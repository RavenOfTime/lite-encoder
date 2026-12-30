//! The deblocking filter (7.14).

use std::ops::Range;

use super::frame::{BlockInfo, Frame, Plane};
use super::header::{FrameHeader, INTRA_FRAME, SEG_LVL_ALT_LF_Y_V};
use super::lanes::{self, interleave, row_by_row};
use super::sample::{Depth, Sample};
use super::tables::*;
use super::tile::Block;
use crate::avx2::{self, Kernel};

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

/// `limitBd`, `blimitBd` and `threshBd` (7.14.4, 7.14.6.2) for the four lines
/// of an edge that are decided together.
#[derive(Debug, Clone, Copy)]
struct Strength {
    limit: [i16; 4],
    blimit: [i16; 4],
    thresh: [i16; 4],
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
            limit: [limit << scale; 4],
            blimit: [(2 * (level + 2) + limit) << scale; 4],
            thresh: [(level >> 4) << scale; 4],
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

/// Four lines of an edge: where the first sample behind it is, and the level.
type Edge = (usize, u8);

/// Edges that wait until four of the same filter size are there: the filters
/// work on 16 lines. No two edges of the same direction reach the same
/// samples, so their order doesn't matter.
struct Queues<'a, 'b, S, const HORIZONTAL: bool> {
    edges: &'a mut Edges<'b, S>,
    /// The edges and how many there are, by filter size: 4, 8 (in chroma 6)
    /// and 16.
    waiting: [([Edge; 4], usize); 3],
}

impl<'a, 'b, S: Sample, const HORIZONTAL: bool> Queues<'a, 'b, S, HORIZONTAL> {
    fn new(edges: &'a mut Edges<'b, S>) -> Self {
        Queues { edges, waiting: [([(0, 0); 4], 0); 3] }
    }

    /// Takes four lines of an edge between transform blocks of which the
    /// smaller one has `1 << size_log2` samples across the edge.
    #[inline(always)]
    fn push(&mut self, plane: usize, size_log2: u8, at: usize, level: u8) {
        // The filter size process (7.14.3).
        let size = usize::from(size_log2 - 2).min(if plane == 0 { 2 } else { 1 });
        let (waiting, count) = &mut self.waiting[size];
        waiting[*count & 3] = (at, level);
        *count += 1;
        if *count == waiting.len() {
            *count = 0;
            self.edges.filter::<HORIZONTAL>(plane, size, waiting);
        }
    }

    /// Filters what still waits.
    fn finish(mut self, plane: usize) {
        for (size, (waiting, count)) in self.waiting.iter_mut().enumerate() {
            if *count > 0 {
                // The same lines twice give the same result twice.
                let last = waiting[*count - 1];
                waiting[*count..].fill(last);
                self.edges.filter::<HORIZONTAL>(plane, size, waiting);
            }
        }
    }
}

impl<S: Sample> Edges<'_, S> {
    fn filter<const HORIZONTAL: bool>(&mut self, plane: usize, size: usize, edges: &[Edge; 4]) {
        let (data, stride) = (&mut *self.data, self.stride);
        let limits = &Limits::of(self.strengths, edges);
        let max = self.depth.max();
        let at = edges.map(|(at, _)| at);
        match (size, plane) {
            (0, _) => avx2::run(Filter::<S, HORIZONTAL, 4, 8, 128, 4, 64> {
                data,
                stride,
                at,
                limits,
                max,
            }),
            (1, 0) => avx2::run(Filter::<S, HORIZONTAL, 8, 8, 128, 8, 128> {
                data,
                stride,
                at,
                limits,
                max,
            }),
            (1, _) => avx2::run(Filter::<S, HORIZONTAL, 6, 8, 128, 4, 64> {
                data,
                stride,
                at,
                limits,
                max,
            }),
            _ => avx2::run(Filter::<S, HORIZONTAL, 16, 16, 256, 16, 256> {
                data,
                stride,
                at,
                limits,
                max,
            }),
        }
    }
}

/// One sample of each of 16 lines.
type Lanes = [i16; 16];

/// [`Strength`] for each of 16 lines.
struct Limits {
    limit: Lanes,
    blimit: Lanes,
    thresh: Lanes,
}

impl Limits {
    fn of(strengths: &[Strength; 64], edges: &[Edge; 4]) -> Limits {
        let mut limits = Limits { limit: [0; 16], blimit: [0; 16], thresh: [0; 16] };
        for (i, (_, level)) in edges.iter().enumerate() {
            let strength = &strengths[usize::from(level & 63)];
            limits.limit.as_chunks_mut().0[i] = strength.limit;
            limits.blimit.as_chunks_mut().0[i] = strength.blimit;
            limits.thresh.as_chunks_mut().0[i] = strength.thresh;
        }
        limits
    }
}

/// The sample filtering process (7.14.6) for four times four lines.
///
/// `TAPS` is `filterLen`. The filters have lines of `N` samples with the edge
/// in the middle. Of these they look at some and change fewer, which is all
/// that may be stored: another of the four edges can be 4 samples away. Rows
/// are stored on their own, and columns `M` together. `AREA` and `STORED` are
/// `16 * N` and `16 * M`.
struct Filter<
    'a,
    S,
    const HORIZONTAL: bool,
    const TAPS: usize,
    const N: usize,
    const AREA: usize,
    const M: usize,
    const STORED: usize,
> {
    data: &'a mut [S],
    stride: usize,
    /// Where the first sample behind each edge is.
    at: [usize; 4],
    limits: &'a Limits,
    /// The largest sample.
    max: i16,
}

impl<
        S: Sample,
        const HORIZONTAL: bool,
        const TAPS: usize,
        const N: usize,
        const AREA: usize,
        const M: usize,
        const STORED: usize,
    > Kernel for Filter<'_, S, HORIZONTAL, TAPS, N, AREA, M, STORED>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { data, stride, at, limits, max } = self;
        let mut lines = [[0; 16]; N];
        // How many samples a filter looks at and how many it changes, half
        // of them on each side.
        let (looked_at, changed) = match TAPS {
            4 => (2, 2),
            6 => (3, 2),
            8 => (4, 3),
            _ => (7, 6),
        };
        if HORIZONTAL {
            let at = at.map(|at| at - looked_at * stride);
            load_rows(data, at, stride, &mut lines[N / 2 - looked_at..N / 2 + looked_at]);
        } else {
            load_columns::<S, N, AREA>(data, at.map(|at| at - N / 2), stride, &mut lines);
        }
        let is_changed = match TAPS {
            4 => filter_4(lines.first_chunk_mut().expect("8 samples"), limits, max),
            6 => filter_6(lines.first_chunk_mut().expect("8 samples"), limits, max),
            8 => filter_8(lines.first_chunk_mut().expect("8 samples"), limits, max),
            _ => filter_16(lines.first_chunk_mut().expect("16 samples"), limits, max),
        };
        if !is_changed {
            return;
        }
        if HORIZONTAL {
            let at = at.map(|at| at - changed * stride);
            store_rows(data, at, stride, &lines[N / 2 - changed..N / 2 + changed]);
        } else {
            let lines = lines[(N - M) / 2..].first_chunk().expect("M is N or less");
            store_columns::<S, M, STORED>(data, at.map(|at| at - M / 2), stride, lines);
        }
    }
}

/// Loads 16 columns across a horizontal edge.
#[inline(always)]
fn load_rows<S: Sample>(data: &[S], at: [usize; 4], stride: usize, lines: &mut [Lanes]) {
    if are_side_by_side(at) {
        let from = lanes::lines::<S, 16>(&data[at[0]..], stride);
        for (line, from) in lines.iter_mut().zip(from) {
            row_by_row();
            *line = widen(from);
        }
        return;
    }
    let mut parts = [[[S::default(); 4]; 4]; 16];
    for (i, at) in at.into_iter().enumerate() {
        let from = lanes::lines::<S, 4>(&data[at..], stride);
        for (parts, from) in parts[..lines.len()].iter_mut().zip(from) {
            row_by_row();
            parts[i] = *from;
        }
    }
    for (line, parts) in lines.iter_mut().zip(&parts) {
        row_by_row();
        *line = widen(parts.as_flattened().first_chunk().expect("4 times 4 samples"));
    }
}

/// The way back of [`load_rows`].
#[inline(always)]
fn store_rows<S: Sample>(data: &mut [S], at: [usize; 4], stride: usize, lines: &[Lanes]) {
    if are_side_by_side(at) {
        for (to, line) in lanes::lines_mut::<S, 16>(&mut data[at[0]..], stride).zip(lines) {
            row_by_row();
            *to = narrow_down(line);
        }
        return;
    }
    let mut rows = [[S::default(); 16]; 16];
    for (row, line) in rows.iter_mut().zip(lines) {
        row_by_row();
        *row = narrow_down(line);
    }
    for (i, at) in at.into_iter().enumerate() {
        let to = lanes::lines_mut::<S, 4>(&mut data[at..], stride);
        for (to, row) in to.zip(&rows[..lines.len()]) {
            row_by_row();
            *to = row.as_chunks().0[i];
        }
    }
}

/// Whether four times four columns are 16 next to each other, as most are.
#[inline(always)]
fn are_side_by_side(at: [usize; 4]) -> bool {
    at[1] == at[0] + 4 && at[2] == at[0] + 8 && at[3] == at[0] + 12
}

/// Loads 16 rows across a vertical edge, `N` samples of each. `AREA` is
/// `16 * N`.
#[inline(always)]
fn load_columns<S: Sample, const N: usize, const AREA: usize>(
    data: &[S],
    at: [usize; 4],
    stride: usize,
    lines: &mut [Lanes; N],
) {
    let mut rows = [S::default(); AREA];
    for (rows, at) in rows.as_chunks_mut::<N>().0.as_chunks_mut::<4>().0.iter_mut().zip(at) {
        for (row, from) in rows.iter_mut().zip(lanes::lines::<S, N>(&data[at..], stride)) {
            row_by_row();
            *row = *from;
        }
    }
    // The place of a sample is its row in four bits followed by its number
    // in the line. Each step moves the first bit to the end.
    let mut other = rows;
    interleave(&rows, &mut other);
    interleave(&other, &mut rows);
    interleave(&rows, &mut other);
    interleave(&other, &mut rows);
    for (line, from) in lines.iter_mut().zip(rows.as_chunks::<16>().0) {
        row_by_row();
        *line = widen(from);
    }
}

/// The way back of [`load_columns`].
#[inline(always)]
fn store_columns<S: Sample, const N: usize, const AREA: usize>(
    data: &mut [S],
    at: [usize; 4],
    stride: usize,
    lines: &[Lanes; N],
) {
    let mut rows = [S::default(); AREA];
    for (row, line) in rows.as_chunks_mut::<16>().0.iter_mut().zip(lines) {
        row_by_row();
        *row = narrow_down(line);
    }
    let mut other = rows;
    interleave(&rows, &mut other);
    interleave(&other, &mut rows);
    if N >= 8 {
        interleave(&rows, &mut other);
        if N == 16 {
            interleave(&other, &mut rows);
        } else {
            rows = other;
        }
    }
    for (rows, at) in rows.as_chunks::<N>().0.as_chunks::<4>().0.iter().zip(at) {
        let to = lanes::lines_mut::<S, N>(&mut data[at..], stride);
        for (to, row) in to.zip(rows) {
            row_by_row();
            *to = *row;
        }
    }
}

#[inline(always)]
fn widen<S: Sample>(samples: &[S; 16]) -> Lanes {
    let mut lanes = [0; 16];
    for i in 0..16 {
        lanes[i] = samples[i].to_i16();
    }
    lanes
}

#[inline(always)]
fn narrow_down<S: Sample>(lanes: &Lanes) -> [S; 16] {
    let mut samples = [S::default(); 16];
    for i in 0..16 {
        samples[i] = S::from_u16(lanes[i] as u16);
    }
    samples
}

/// 16 values, by lane. The loop counts on purpose: the compiler makes
/// longer code of an iterator.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn by_lane(value: impl Fn(usize) -> i16) -> Lanes {
    row_by_row();
    let mut out = [0; 16];
    for i in 0..16 {
        out[i] = value(i);
    }
    out
}

/// The larger ones of `most` and `| a - b |`.
#[inline(always)]
fn farther(most: &Lanes, a: &Lanes, b: &Lanes) -> Lanes {
    let difference = by_lane(|i| a[i] - b[i]);
    let distance = by_lane(|i| difference[i].abs());
    by_lane(|i| most[i].max(distance[i]))
}

/// -1 where `value` is above `limit`, and 0 elsewhere.
#[inline(always)]
fn above(value: &Lanes, limit: &Lanes) -> Lanes {
    by_lane(|i| -i16::from(value[i] > limit[i]))
}

/// Whether a mask is set in any lane.
#[inline(always)]
fn any(mask: &Lanes) -> bool {
    mask.iter().fold(0, |all, lane| all | lane) != 0
}

/// Whether a mask is set in every lane.
#[inline(always)]
fn all(mask: &Lanes) -> bool {
    mask.iter().fold(-1, |all, lane| all & lane) == -1
}

/// Lanes of `yes` where the mask is set and of `no` elsewhere.
#[inline(always)]
fn select(mask: &Lanes, yes: &Lanes, no: &Lanes) -> Lanes {
    // Without a condition, which the compiler would look for in each lane.
    let other = by_lane(|i| yes[i] ^ no[i]);
    let change = by_lane(|i| other[i] & mask[i]);
    by_lane(|i| no[i] ^ change[i])
}

/// The masks of the filter mask process (7.14.6.2) for the four samples in
/// the middle: `hevMask`, and the lines that no filter changes, unless
/// samples farther away have larger differences than `most`.
#[inline(always)]
fn masks([p1, p0, q0, q1]: [&Lanes; 4], far: &Lanes, limits: &Limits) -> (Lanes, Lanes) {
    let near = farther(&farther(&[0; 16], p1, p0), q1, q0);
    let most = by_lane(|i| near[i].max(far[i]));
    let step = by_lane(|i| (p0[i] - q0[i]).abs() * 2 + ((p1[i] - q1[i]).abs() >> 1));
    let (sides, middle) = (above(&most, &limits.limit), above(&step, &limits.blimit));
    (above(&near, &limits.thresh), by_lane(|i| sides[i] | middle[i]))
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
    let filter = by_lane(|i| {
        let base = clamp(p1[i] - q1[i]) & high_variance[i];
        clamp(base + 3 * (q0[i] - p0[i])) & !is_off[i]
    });
    let filter1 = by_lane(|i| (filter[i] + 4).min(top) >> 3);
    let filter2 = by_lane(|i| (filter[i] + 3).min(top) >> 3);
    let outer = by_lane(|i| ((filter1[i] + 1) >> 1) & !high_variance[i]);
    let clip = |v: i16| v.max(0).min(max);
    [
        by_lane(|i| clip(p1[i] + outer[i])),
        by_lane(|i| clip(p0[i] + filter2[i])),
        by_lane(|i| clip(q0[i] - filter1[i])),
        by_lane(|i| clip(q1[i] - outer[i])),
    ]
}

/// The filters of 4 samples. Gives whether anything may have changed.
#[inline(always)]
fn filter_4(lines: &mut [Lanes; 8], limits: &Limits, max: i16) -> bool {
    let middle = [&lines[2], &lines[3], &lines[4], &lines[5]];
    let (high_variance, is_off) = masks(middle, &[0; 16], limits);
    if all(&is_off) {
        return false;
    }
    let filtered = narrow(middle, &high_variance, &is_off, max);
    lines[2..6].copy_from_slice(&filtered);
    true
}

/// Sums for the wide filter process (7.14.6.4): each of `2 * N` samples in
/// the middle of `SPAN` becomes the average of the `2 * N + 1` around it,
/// where the `2 * N2 + 1` in the middle count twice. Samples beyond the ends
/// are like the last ones.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn wide<const N: usize, const N2: usize, const SPAN: usize>(
    s: &[Lanes; SPAN],
    log2: u32,
) -> [Lanes; SPAN] {
    let at = |i: usize, delta: isize| -> &Lanes {
        &s[(i as isize + delta).clamp(0, SPAN as isize - 1) as usize]
    };
    let mut out = [[0; 16]; SPAN];
    // 16 samples of 12 bits fit in 16 bits without a sign.
    let mut sum = [1 << (log2 - 1); 16];
    let add = |sum: &mut [u16; 16], s: &Lanes| {
        for i in 0..16 {
            sum[i] = sum[i].wrapping_add(s[i] as u16);
        }
    };
    let subtract = |sum: &mut [u16; 16], s: &Lanes| {
        for i in 0..16 {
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
    for k in 1..=2 * N {
        row_by_row();
        out[k] = by_lane(|i| (sum[i] >> log2) as i16);
        add(&mut sum, at(k, n + 1));
        subtract(&mut sum, at(k, -n));
        add(&mut sum, at(k, n2 + 1));
        subtract(&mut sum, at(k, -n2));
    }
    out
}

/// The filters of up to 6 samples, which only chroma has. The first and the
/// last of the 8 are not looked at.
#[inline(always)]
fn filter_6(lines: &mut [Lanes; 8], limits: &Limits, max: i16) -> bool {
    let s: &mut [Lanes; 6] = lines[1..].first_chunk_mut().expect("there are 7");
    let middle = [&s[1], &s[2], &s[3], &s[4]];
    let far = farther(&farther(&[0; 16], &s[0], &s[1]), &s[5], &s[4]);
    let (high_variance, is_off) = masks(middle, &far, limits);
    if all(&is_off) {
        return false;
    }
    // Lines whose samples are all close to p0 and to q0.
    let mut most = farther(&farther(&[0; 16], &s[0], &s[2]), &s[5], &s[3]);
    most = farther(&farther(&most, &s[1], &s[2]), &s[4], &s[3]);
    let uneven = above(&most, &[(max + 1) >> 8; 16]);
    let is_flat = by_lane(|i| !(uneven[i] | is_off[i]));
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
/// flat and what becomes of the six in the middle, or `None` when no line
/// changes.
#[inline(always)]
fn up_to_8(s: &[Lanes; 8], limits: &Limits, max: i16) -> Option<(Lanes, [Lanes; 6])> {
    let middle = [&s[2], &s[3], &s[4], &s[5]];
    let mut far = farther(&farther(&[0; 16], &s[0], &s[1]), &s[7], &s[6]);
    far = farther(&farther(&far, &s[1], &s[2]), &s[6], &s[5]);
    let (high_variance, is_off) = masks(middle, &far, limits);
    if all(&is_off) {
        return None;
    }
    let mut most = farther(&farther(&[0; 16], &s[0], &s[3]), &s[7], &s[4]);
    most = farther(&farther(&most, &s[1], &s[3]), &s[6], &s[4]);
    most = farther(&farther(&most, &s[2], &s[3]), &s[5], &s[4]);
    let uneven = above(&most, &[(max + 1) >> 8; 16]);
    let is_flat = by_lane(|i| !(uneven[i] | is_off[i]));
    let [p1, p0, q0, q1] = narrow(middle, &high_variance, &is_off, max);
    let mut out = [s[1], p1, p0, q0, q1, s[6]];
    if any(&is_flat) {
        let smooth = wide::<3, 0, 8>(s, 3);
        for k in 0..6 {
            out[k] = select(&is_flat, &smooth[k + 1], &out[k]);
        }
    }
    Some((is_flat, out))
}

#[inline(always)]
fn filter_8(lines: &mut [Lanes; 8], limits: &Limits, max: i16) -> bool {
    let Some((_, filtered)) = up_to_8(lines, limits, max) else { return false };
    lines[1..7].copy_from_slice(&filtered);
    true
}

/// The filters of up to 14 samples. The first and the last of the 16 are not
/// looked at.
#[inline(always)]
fn filter_16(lines: &mut [Lanes; 16], limits: &Limits, max: i16) -> bool {
    let s: &mut [Lanes; 14] = lines[1..].first_chunk_mut().expect("there are 15");
    let inner: &[Lanes; 8] = s[3..].first_chunk().expect("there are 11");
    let Some((mut is_flat, filtered)) = up_to_8(inner, limits, max) else { return false };
    if any(&is_flat) {
        let mut most = [0; 16];
        for k in 0..3 {
            most = farther(&farther(&most, &s[k], &s[6]), &s[13 - k], &s[7]);
        }
        let uneven = above(&most, &[(max + 1) >> 8; 16]);
        is_flat = by_lane(|i| is_flat[i] & !uneven[i]);
        if any(&is_flat) {
            let smooth = wide::<6, 1, 14>(s, 4);
            s[4..10].copy_from_slice(&filtered);
            for k in 1..13 {
                s[k] = select(&is_flat, &smooth[k], &s[k]);
            }
            return true;
        }
    }
    s[4..10].copy_from_slice(&filtered);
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
            [s.limit[0], s.blimit[0], s.thresh[3]]
        };
        assert_eq!(of(40, 0, 8), [40, 124, 2]);
        assert_eq!(of(40, 0, 10), [160, 496, 8]);
        // Halved, and at most 9 - 3; then a quarter, and at most 9 - 7.
        assert_eq!(of(40, 3, 8), [6, 90, 2]);
        assert_eq!(of(6, 3, 8), [3, 19, 0]);
        assert_eq!(of(40, 7, 8), [2, 86, 2]);
        assert_eq!(of(1, 7, 8), [1, 7, 0]);
    }

    /// How often [`by_the_book`] came to each result: no filter, the narrow
    /// one with and without high variance, the wide ones.
    type Paths = [usize; 5];

    /// The sample filtering process as the specification has it (7.14.6), for
    /// one line: `at` is the first sample behind the edge, `across` the way to
    /// the next one.
    fn by_the_book(
        samples: &mut [i32],
        (at, across): (usize, usize),
        (plane, filter_size): (usize, usize),
        [limit, blimit, thresh]: [i32; 3],
        bits: u32,
    ) -> usize {
        let place = |i: i32| (at as i32 + i * across as i32) as usize;
        let q = |i: i32| samples[place(i)];
        let p = |i: i32| samples[place(-1 - i)];
        let high_variance = (p(1) - p(0)).abs() > thresh || (q(1) - q(0)).abs() > thresh;
        let filter_len = match (filter_size, plane) {
            (4, _) => 4,
            (_, 1..) => 6,
            _ => filter_size,
        };
        let mut is_off = (p(1) - p(0)).abs() > limit
            || (q(1) - q(0)).abs() > limit
            || (p(0) - q(0)).abs() * 2 + (p(1) - q(1)).abs() / 2 > blimit;
        if filter_len >= 6 {
            is_off |= (p(2) - p(1)).abs() > limit || (q(2) - q(1)).abs() > limit;
        }
        if filter_len >= 8 {
            is_off |= (p(3) - p(2)).abs() > limit || (q(3) - q(2)).abs() > limit;
        }
        if is_off {
            return 0;
        }
        let one = 1 << (bits - 8);
        let are_flat = |mut which: std::ops::RangeInclusive<i32>| {
            which.all(|i| (p(i) - p(0)).abs() <= one && (q(i) - q(0)).abs() <= one)
        };
        if filter_size == 4 || !are_flat(1..=if filter_len >= 8 { 3 } else { 2 }) {
            let half = 0x80 << (bits - 8);
            let clamp = |value: i32| value.clamp(-half, half - 1);
            let [ps1, ps0, qs0, qs1] = [p(1), p(0), q(0), q(1)].map(|sample| sample - half);
            let filter = if high_variance { clamp(ps1 - qs1) } else { 0 };
            let filter = clamp(filter + 3 * (qs0 - ps0));
            let filter1 = clamp(filter + 4) >> 3;
            let filter2 = clamp(filter + 3) >> 3;
            samples[place(0)] = clamp(qs0 - filter1) + half;
            samples[place(-1)] = clamp(ps0 + filter2) + half;
            if high_variance {
                return 1;
            }
            let filter = (filter1 + 1) >> 1;
            samples[place(1)] = clamp(qs1 - filter) + half;
            samples[place(-2)] = clamp(ps1 + filter) + half;
            return 2;
        }
        let log2_size = if filter_size == 8 || !are_flat(4..=6) { 3 } else { 4 };
        let (n, n2) = match (log2_size, plane) {
            (4, _) => (6, 1),
            (_, 0) => (3, 0),
            _ => (2, 1),
        };
        let filtered: Vec<i32> = (-n..n)
            .map(|i| {
                let taps = (-n..=n).map(|j: i32| {
                    let tap = if j.abs() <= n2 { 2 } else { 1 };
                    samples[place((i + j).clamp(-(n + 1), n))] * tap
                });
                (taps.sum::<i32>() + (1 << (log2_size - 1))) >> log2_size
            })
            .collect();
        for (i, value) in (-n..n).zip(filtered) {
            samples[place(i)] = value;
        }
        log2_size as usize
    }

    /// Filters some edges of a plane both ways: with one to four of a size, in
    /// one row and apart.
    fn compare<S: Sample, const HORIZONTAL: bool>(bits: u8, paths: &mut Paths) {
        const STRIDE: usize = 72;
        let max = (1i32 << bits) - 1;
        let mut state = 7u32;
        let mut random = |below: u32| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (state >> 8) % below
        };
        for round in 0..600 {
            let (plane, size) = [(0, 4), (0, 8), (1, 8), (0, 16)][round % 4];
            // Areas of 16x16 that are more or less flat, with steps between.
            let scale = 1 << (bits - 8);
            let middle = [0, 3, 100, 252, 255][random(5) as usize] * scale;
            let step = [1, 6, 60][random(3) as usize];
            let noise = [1, 2, 3, 12, 40][random(5) as usize];
            let bases: [i32; 16] =
                std::array::from_fn(|_| middle + (random(2 * step) as i32 - step as i32) * scale);
            let expected: Vec<i32> = (0..64 * STRIDE)
                .map(|i| {
                    let base = bases[i / STRIDE / 16 * 4 + (i % STRIDE / 16).min(3)];
                    (base + random(noise * scale as u32) as i32).clamp(0, max)
                })
                .collect();
            let mut data: Vec<S> = expected.iter().map(|&s| S::from_u16(s as u16)).collect();
            let mut expected = expected;
            let sharpness = random(8) as u8;
            let strengths =
                std::array::from_fn(|level| Strength::new(level as u8, sharpness, bits));
            let mut edges = Edges {
                data: &mut data,
                stride: STRIDE,
                top: 0,
                depth: Depth::new(bits),
                strengths: &strengths,
            };
            let mut queues = Queues::<S, HORIZONTAL>::new(&mut edges);
            let is_in_a_row = random(2) == 0;
            for i in 0..1 + random(8) as usize {
                // Along the edges, and across, where the next one of size 4
                // can be 4 samples away.
                let along = 4 * i;
                let across = if is_in_a_row { 32 } else { 16 + size.max(4) * (i % 2) };
                let at = if HORIZONTAL {
                    across * STRIDE + along
                } else {
                    along * STRIDE + across
                };
                let level = 1 + random(63) as u8;
                let edges = if size == 4 && !is_in_a_row { 2 } else { 1 };
                let next = 4 * if HORIZONTAL { STRIDE } else { 1 };
                for at in (0..edges).map(|k| at + k * next) {
                    queues.push(plane, size.ilog2() as u8, at, level);
                    let strength = &strengths[usize::from(level)];
                    let strength =
                        [strength.limit, strength.blimit, strength.thresh].map(|s| i32::from(s[0]));
                    for line in 0..4 {
                        let (along, across) = if HORIZONTAL { (1, STRIDE) } else { (STRIDE, 1) };
                        let line = (at + line * along, across);
                        let path =
                            by_the_book(&mut expected, line, (plane, size), strength, bits.into());
                        paths[path] += 1;
                    }
                }
            }
            queues.finish(plane);
            let found: Vec<i32> = data.iter().map(|s| s.to_i32()).collect();
            for (i, (found, expected)) in found.iter().zip(&expected).enumerate() {
                let (x, y) = (i % STRIDE, i / STRIDE);
                assert_eq!(found, expected, "{bits} bits, size {size}, plane {plane}: {x} {y}");
            }
        }
    }

    #[test]
    fn filters_do_what_the_specification_says() {
        let mut paths = [[0; 5]; 6];
        compare::<u8, false>(8, &mut paths[0]);
        compare::<u8, true>(8, &mut paths[1]);
        compare::<u16, false>(10, &mut paths[2]);
        compare::<u16, true>(10, &mut paths[3]);
        compare::<u16, false>(12, &mut paths[4]);
        compare::<u16, true>(12, &mut paths[5]);
        // Every filter has had its turn, and some lines had none.
        assert!(paths.as_flattened().iter().all(|&count| count > 100), "{paths:?}");
    }
}
