//! VP9 loop filter (spec 8.8): the level lookup with segment and
//! reference/mode deltas (8.8.1), the edge order and edge decisions of the
//! superblock loop filter (8.8.2), the filter size (8.8.3), the filter
//! strength (8.8.4) and the 4-, 8- and 16-wide sample filters (8.8.5).

use super::header::{FrameHeader, LoopFilter, Segmentation, SEG_LVL_ALT_L};
use super::mode_info::ModeMap;
use super::tables::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP};
use super::tile::{uv_tx_size, FrameBuffer};

const MAX_LOOP_FILTER: i32 = 63;

/// LvlLookup[ segment_id ][ ref ][ modeType ] (8.8.1).
pub fn level_lookup(loop_filter: &LoopFilter, segmentation: &Segmentation) -> [[[u8; 2]; 4]; 8] {
    let level = i32::from(loop_filter.level);
    let n_shift = level >> 5;
    let mut lookup = [[[0u8; 2]; 4]; 8];
    for (segment, seg_lookup) in lookup.iter_mut().enumerate() {
        let mut lvl_seg = level;
        if segmentation.feature_active(segment as u8, SEG_LVL_ALT_L) {
            let data = i32::from(segmentation.feature_data[segment][SEG_LVL_ALT_L]);
            lvl_seg = if segmentation.abs_or_delta_update { data } else { data + level };
            lvl_seg = lvl_seg.clamp(0, MAX_LOOP_FILTER);
        }
        // Without deltas every reference and mode gets the segment's level.
        for by_mode in seg_lookup.iter_mut() {
            *by_mode = [lvl_seg as u8; 2];
        }
        if loop_filter.delta_enabled {
            let intra_lvl = lvl_seg + (i32::from(loop_filter.ref_deltas[0]) << n_shift);
            seg_lookup[0][0] = intra_lvl.clamp(0, MAX_LOOP_FILTER) as u8;
            for (reference, by_mode) in seg_lookup.iter_mut().enumerate().skip(1) {
                for (mode, value) in by_mode.iter_mut().enumerate() {
                    let inter_lvl = lvl_seg
                        + (i32::from(loop_filter.ref_deltas[reference]) << n_shift)
                        + (i32::from(loop_filter.mode_deltas[mode]) << n_shift);
                    *value = inter_lvl.clamp(0, MAX_LOOP_FILTER) as u8;
                }
            }
        }
    }
    lookup
}

/// limit, blimit and thresh for a level (8.8.4).
#[derive(Clone, Copy)]
pub struct Strength {
    pub limit: u8,
    pub blimit: u8,
    pub thresh: u8,
}

pub fn strength(lvl: u8, sharpness: u8) -> Strength {
    let shift = if sharpness > 4 {
        2
    } else if sharpness > 0 {
        1
    } else {
        0
    };
    let limit = if sharpness > 0 {
        (lvl >> shift).clamp(1, 9 - sharpness)
    } else {
        (lvl >> shift).max(1)
    };
    Strength {
        limit,
        blimit: 2 * (lvl + 2) + limit,
        thresh: lvl >> 4,
    }
}

/// Applies the loop filter to the whole frame (8.8).
pub fn filter_frame(frame: &mut FrameBuffer, header: &FrameHeader, modes: &ModeMap) {
    let context = Context::new(header, modes);
    for row in (0..context.mi_rows).step_by(8) {
        for col in (0..context.mi_cols).step_by(8) {
            let squares = context.squares(row, col);
            for plane in 0..3 {
                context.superblock::<0>(frame, &squares, plane, row, col);
                context.superblock::<1>(frame, &squares, plane, row, col);
            }
        }
    }
}

/// What the loop filter has to know about one mode info position.
#[derive(Clone, Copy, Default)]
struct Square {
    /// The filter level (8.8.4), and 0 for no filter.
    level: u8,
    /// The transform sizes in luma and in chroma.
    tx_size: [u8; 2],
    /// Whether transform edges are filtered: without coefficients an inter
    /// block has none.
    transform_edges: bool,
    /// The width and the height of the block in 8x8 blocks, less 1.
    size: [u8; 2],
}

struct Context<'a> {
    mi_rows: usize,
    mi_cols: usize,
    modes: &'a ModeMap,
    lookup: [[[u8; 2]; 4]; 8],
    strengths: [Strength; 64],
}

impl<'a> Context<'a> {
    fn new(header: &FrameHeader, modes: &'a ModeMap) -> Self {
        Context {
            mi_rows: header.mi_rows() as usize,
            mi_cols: header.mi_cols() as usize,
            modes,
            lookup: level_lookup(&header.loop_filter, &header.segmentation),
            strengths: std::array::from_fn(|lvl| strength(lvl as u8, header.loop_filter.sharpness)),
        }
    }

    /// The positions of a superblock, row by row. Those outside the frame
    /// are never used.
    fn squares(&self, row: usize, col: usize) -> [Square; 64] {
        let mut squares = [Square::default(); 64];
        for (mi_row, line) in (row..self.mi_rows).zip(squares.as_chunks_mut::<8>().0) {
            for (mi_col, square) in (col..self.mi_cols).zip(line) {
                let info = self.modes.block(mi_row, mi_col);
                // Filter strength (8.8.4). Intra modes and ZEROMV have mode
                // type 0.
                let mode_type = usize::from(info.y_mode >= 10 && info.y_mode != 12);
                let size = usize::from(info.mi_size);
                *square = Square {
                    level: self.lookup[usize::from(info.segment_id)][usize::from(info.ref_frame[0])][mode_type],
                    tx_size: [info.tx_size, uv_tx_size(info)],
                    transform_edges: !(info.skip && info.is_inter()),
                    size: [NUM_8X8_BLOCKS_WIDE_LOOKUP[size] - 1, NUM_8X8_BLOCKS_HIGH_LOOKUP[size] - 1],
                };
            }
        }
        squares
    }

    /// One pass of the superblock loop filter process (8.8.2) on one plane:
    /// the vertical edges for `PASS` 0 and the horizontal ones for 1.
    ///
    /// The spec decides for each sample along an edge. All of its inputs
    /// are the same over 8 samples of the plane, which one mode info
    /// position covers (in chroma, the even ones), so this decides once for
    /// such a square: for the edge at its start, then for the one 4 samples
    /// in. The filters of a pass only reach along their own line, so the
    /// order from one line to the next does not matter, and all squares side
    /// by side along an edge are filtered together.
    ///
    /// With an odd number of mode info columns or rows, half of the last
    /// chroma square is off the screen. It is filtered too: those samples
    /// are in the buffer, and nothing reads them afterwards.
    fn superblock<const PASS: usize>(
        &self,
        frame: &mut FrameBuffer,
        squares: &[Square; 64],
        plane: usize,
        row: usize,
        col: usize,
    ) {
        let sub = usize::from(plane > 0);
        let stride = frame.strides[plane];
        let samples = &mut frame.planes[plane][..];
        // Where the squares are across the edges, and along them.
        let ((start, end), (along_start, along_end)) = if PASS == 0 {
            ((col, self.mi_cols), (row, self.mi_rows))
        } else {
            ((row, self.mi_rows), (col, self.mi_cols))
        };
        for at in (start..(start + 8).min(end)).step_by(1 << sub) {
            let mut first = Edges::new();
            let mut middle = Edges::new();
            for along in (along_start..(along_start + 8).min(along_end)).step_by(1 << sub) {
                let (mi_row, mi_col) = if PASS == 0 { (along, at) } else { (at, along) };
                let square = squares[(mi_row & 7) * 8 + (mi_col & 7)];
                if square.level == 0 {
                    continue;
                }
                let position = ((mi_row * 8) >> sub) * stride + ((mi_col * 8) >> sub);
                let tx_size = square.tx_size[sub];
                // In chroma a square belongs to a block of at least 16x16.
                let block_size = usize::from(square.size[PASS]) | sub;
                // The edge at the start, unless it is the frame's.
                if at > 0 {
                    // In units of 4 samples from the superblock's edge.
                    let edge = ((at - start) * 2) >> sub;
                    let is_block_edge = at & block_size == 0;
                    let is_tx_edge = edge % (1 << tx_size) == 0;
                    if is_block_edge || (is_tx_edge && square.transform_edges) {
                        // Filter size (8.8.3).
                        let is_32_edge = edge % 8 == 0;
                        let half_square = sub == 1 && at == end - 1;
                        let filter_size = if (tx_size == 0 && is_32_edge) || (tx_size >= 2 && half_square) {
                            1
                        } else {
                            tx_size.min(2)
                        };
                        first.push(position, square.level, filter_size);
                    }
                }
                // The edge in the middle is only ever one between 4x4
                // transform blocks. In chroma it starts the next mode info
                // position, which has to be on the screen. The last test is
                // the special case of isTxEdge for an odd MiCols.
                if tx_size == 0
                    && square.transform_edges
                    && at + sub < end
                    && !(PASS == 1 && sub == 1 && mi_col + 1 == self.mi_cols)
                {
                    middle.push(position + if PASS == 0 { 4 } else { 4 * stride }, square.level, 0);
                }
            }
            first.filter::<PASS>(samples, stride, &self.strengths);
            middle.filter::<PASS>(samples, stride, &self.strengths);
        }
    }
}

/// The squares of eight lines that are filtered at one edge of a superblock.
struct Edges {
    count: usize,
    positions: [usize; 8],
    levels: [u8; 8],
    /// Filter sizes (8.8.3): 0, 1 or 2 for 4, 8 or 16 samples.
    sizes: [u8; 8],
}

impl Edges {
    fn new() -> Self {
        Edges {
            count: 0,
            positions: [0; 8],
            levels: [0; 8],
            sizes: [0; 8],
        }
    }

    #[inline(always)]
    fn push(&mut self, position: usize, level: u8, size: u8) {
        let i = self.count & 7;
        self.positions[i] = position;
        self.levels[i] = level;
        self.sizes[i] = size;
        self.count = i + 1;
    }

    /// Filters the squares two at a time.
    #[inline(always)]
    fn filter<const PASS: usize>(&self, samples: &mut [u8], stride: usize, strengths: &[Strength; 64]) {
        for i in (0..self.count).step_by(2) {
            let pair = |values: &[u8; 8]| [values[i], values[i + 1]];
            let levels = pair(&self.levels).map(usize::from);
            let bytes = |value: fn(&Strength) -> u8| join(levels.map(|lvl| u64::from(value(&strengths[lvl & 63])) * ONES));
            let limits = Limits {
                limit: bytes(|strength| strength.limit),
                blimit: bytes(|strength| strength.blimit),
                thresh: bytes(|strength| strength.thresh),
            };
            let both = i + 1 < self.count;
            // Without a second square its lines are 0 with these sizes, and
            // no filter changes them.
            let sizes = [self.sizes[i], if both { self.sizes[i + 1] } else { 0 }];
            let at = Pair {
                first: self.positions[i],
                second: both.then_some(self.positions[i + 1]),
            };
            filter_edge::<PASS>(samples, at, stride, &limits, sizes);
        }
    }
}

/// Where two squares of eight lines are, or one.
#[derive(Clone, Copy)]
struct Pair {
    first: usize,
    second: Option<usize>,
}

impl Pair {
    fn back(self, distance: usize) -> Self {
        Pair {
            first: self.first - distance,
            second: self.second.map(|position| position - distance),
        }
    }
}

/// One sample for each of sixteen lines across an edge.
type Lines = [u8; 16];

/// Each byte of the number 1.
const ONES: u64 = 0x0101_0101_0101_0101;

/// Two groups of eight lines as sixteen.
#[inline(always)]
fn join(halves: [u64; 2]) -> Lines {
    // Written so that the compiler keeps the halves in vector registers.
    let mut lines = [0; 16];
    lines[..8].copy_from_slice(&halves[0].to_le_bytes());
    lines[8..].copy_from_slice(&halves[1].to_le_bytes());
    lines
}

#[inline(always)]
fn split(lines: &Lines) -> [u64; 2] {
    let (halves, _) = lines.as_chunks::<8>();
    [u64::from_le_bytes(halves[0]), u64::from_le_bytes(halves[1])]
}

/// `Strength` for each of sixteen lines.
struct Limits {
    limit: Lines,
    blimit: Lines,
    thresh: Lines,
}

/// Whether any line of a mask is set. Masks are 255 for yes and 0 for no.
#[inline(always)]
fn any(mask: &Lines) -> bool {
    u128::from_le_bytes(*mask) != 0
}

#[inline(always)]
fn select(mask: u8, yes: u8, no: u8) -> u8 {
    (yes & mask) | (no & !mask)
}

/// The sample filtering process (8.8.5) for the lines that cross the edge
/// at two squares: rows for a vertical edge (`PASS` 0), and columns for a
/// horizontal one (`PASS` 1). 8-bit only.
fn filter_edge<const PASS: usize>(samples: &mut [u8], at: Pair, stride: usize, limits: &Limits, sizes: [u8; 2]) {
    let across = if PASS == 0 { 1 } else { stride };
    // Samples p3 to p0, then q0 to q3.
    let inner = load::<PASS>(samples, at.back(4 * across), stride);
    let masks = masks(&inner, limits);
    if !any(&masks.filter) {
        return;
    }
    let mut lines = inner;
    narrow_filter(&mut lines, &masks);
    let mut wide = false;
    if sizes[0].max(sizes[1]) >= 1 {
        let mut flat = masks.flat;
        keep_sizes(&mut flat, sizes, 1);
        if any(&flat) {
            wide = true;
            wide_filter8(&inner, &mut lines, &flat);
            if sizes[0].max(sizes[1]) >= 2 {
                keep_sizes(&mut flat, sizes, 2);
                if any(&flat) {
                    // Samples p7 to p4, and q4 to q7.
                    let before = load::<PASS>(samples, at.back(8 * across), stride);
                    let after = load::<PASS>(samples, at, stride);
                    let mut all = [[0; 16]; 16];
                    all[..4].copy_from_slice(&before[..4]);
                    all[4..12].copy_from_slice(&inner);
                    all[12..].copy_from_slice(&after[4..]);
                    flat_mask2(&all, &mut flat);
                    if any(&flat) {
                        let mut filtered = all;
                        filtered[4..12].copy_from_slice(&lines);
                        wide_filter16(&all, &mut filtered, &flat);
                        let (halves, _) = filtered.as_chunks::<8>();
                        store::<PASS, 0>(samples, at.back(8 * across), stride, &halves[0]);
                        store::<PASS, 0>(samples, at, stride, &halves[1]);
                        return;
                    }
                }
            }
        }
    }
    // The narrow filter changes p1 to q1, and the wide one p2 to q2.
    if wide {
        store::<PASS, 1>(samples, at.back(4 * across), stride, &lines);
    } else {
        store::<PASS, 2>(samples, at.back(4 * across), stride, &lines);
    }
}

/// Clears the mask of a square whose filter size is below `size`.
#[inline(always)]
fn keep_sizes(mask: &mut Lines, sizes: [u8; 2], size: u8) {
    let [first, second] = split(mask);
    let keep = |square: u64, its: u8| if its >= size { square } else { 0 };
    *mask = join([keep(first, sizes[0]), keep(second, sizes[1])]);
}

/// Turns eight rows of eight bytes into eight columns, for two squares.
///
/// Not inlined on purpose: on its own the compiler works on both squares at
/// once in vector registers, and inlined it does not.
#[inline(never)]
fn transpose(m: &mut [[u64; 2]; 8]) {
    // Swaps the off-diagonal halves of 2x2 squares of 4-, then 2-, then
    // 1-byte pieces. Byte 0 is the lowest one.
    #[inline(always)]
    fn swap<const SHIFT: u32>(m: &mut [[u64; 2]; 8], a: usize, b: usize, mask: u64) {
        let (mut upper, mut lower) = (m[a], m[b]);
        for (upper, lower) in upper.iter_mut().zip(&mut lower) {
            let moved = ((*upper >> SHIFT) ^ *lower) & mask;
            *lower ^= moved;
            *upper ^= moved << SHIFT;
        }
        (m[a], m[b]) = (upper, lower);
    }
    for i in 0..4 {
        swap::<32>(m, i, i + 4, 0x0000_0000_ffff_ffff);
    }
    for i in [0, 1, 4, 5] {
        swap::<16>(m, i, i + 2, 0x0000_ffff_0000_ffff);
    }
    for i in [0, 2, 4, 6] {
        swap::<8>(m, i, i + 1, 0x00ff_00ff_00ff_00ff);
    }
}

/// `W` samples of row `i` of `area`.
#[inline(always)]
fn row<const W: usize>(area: &[u8], stride: usize, i: usize) -> &[u8; W] {
    area[i * stride..].first_chunk().expect("the area holds eight rows")
}

#[inline(always)]
fn row_mut<const W: usize>(area: &mut [u8], stride: usize, i: usize) -> &mut [u8; W] {
    area[i * stride..].first_chunk_mut().expect("the area holds eight rows")
}

/// Reads the 8x8 samples at each position of `at`: eight lines across the
/// edge for each, one sample of all of them after the other.
#[inline(always)]
fn load<const PASS: usize>(samples: &[u8], at: Pair, stride: usize) -> [Lines; 8] {
    let mut lines = [[0; 16]; 8];
    if PASS == 1 && at.second == Some(at.first + 8) {
        let area = &samples[at.first..][..7 * stride + 16];
        for (i, line) in lines.iter_mut().enumerate() {
            *line = *row(area, stride, i);
        }
        return lines;
    }
    let mut squares = [[0; 2]; 8];
    let area = &samples[at.first..][..7 * stride + 8];
    for (i, square) in squares.iter_mut().enumerate() {
        square[0] = u64::from_le_bytes(*row(area, stride, i));
    }
    if let Some(second) = at.second {
        let area = &samples[second..][..7 * stride + 8];
        for (i, square) in squares.iter_mut().enumerate() {
            square[1] = u64::from_le_bytes(*row(area, stride, i));
        }
    }
    if PASS == 0 {
        transpose(&mut squares);
    }
    for (line, &square) in lines.iter_mut().zip(&squares) {
        *line = join(square);
    }
    lines
}

/// Writes `lines` back to where `load` read them, or for a horizontal edge
/// only lines `FROM` to `7 - FROM`.
#[inline(always)]
fn store<const PASS: usize, const FROM: usize>(samples: &mut [u8], at: Pair, stride: usize, lines: &[Lines; 8]) {
    if PASS == 1 && at.second == Some(at.first + 8) {
        let area = &mut samples[at.first..][..7 * stride + 16];
        for (i, line) in lines[FROM..8 - FROM].iter().enumerate() {
            *row_mut(area, stride, FROM + i) = *line;
        }
        return;
    }
    let mut squares = [[0; 2]; 8];
    for (square, line) in squares.iter_mut().zip(lines) {
        *square = split(line);
    }
    if PASS == 0 {
        transpose(&mut squares);
    }
    let from = if PASS == 1 { FROM } else { 0 };
    let area = &mut samples[at.first..][..7 * stride + 8];
    for (i, square) in squares[from..8 - from].iter().enumerate() {
        *row_mut(area, stride, from + i) = square[0].to_le_bytes();
    }
    if let Some(second) = at.second {
        let area = &mut samples[second..][..7 * stride + 8];
        for (i, square) in squares[from..8 - from].iter().enumerate() {
            *row_mut(area, stride, from + i) = square[1].to_le_bytes();
        }
    }
}

/// The filter mask process (8.8.5.1), as 255 for yes and 0 for no.
struct Masks {
    /// Whether the line is filtered at all: the opposite of the spec's
    /// filterMask.
    filter: Lines,
    hev: Lines,
    /// flatMask, and only where `filter` is set.
    flat: Lines,
}

#[inline(always)]
fn yes(condition: bool) -> u8 {
    if condition { 255 } else { 0 }
}

#[inline(always)]
fn masks(lines: &[Lines; 8], limits: &Limits) -> Masks {
    let mut masks = Masks {
        filter: [0; 16],
        hev: [0; 16],
        flat: [0; 16],
    };
    let [p3, p2, p1, p0, q0, q1, q2, q3] = lines;
    for i in 0..16 {
        let step = |a: &Lines, b: &Lines| a[i].abs_diff(b[i]);
        let near = step(p1, p0).max(step(q1, q0));
        let steps = near.max(step(p3, p2)).max(step(p2, p1)).max(step(q2, q1)).max(step(q3, q2));
        // `blimit` is at most 193, so a sum that saturates is over it too.
        let edge = step(p0, q0).saturating_add(step(p0, q0)).saturating_add(step(p1, q1) / 2);
        let filter = yes(steps <= limits.limit[i]) & yes(edge <= limits.blimit[i]);
        let spread = near.max(step(p2, p0)).max(step(q2, q0)).max(step(p3, p0)).max(step(q3, q0));
        masks.filter[i] = filter;
        masks.hev[i] = yes(near > limits.thresh[i]);
        masks.flat[i] = yes(spread <= 1) & filter;
    }
    masks
}

/// Leaves the lines in `flat` where flatMask2 (8.8.5.1) is set too.
#[inline(always)]
fn flat_mask2(lines: &[Lines; 16], flat: &mut Lines) {
    let [p7, p6, p5, p4, _, _, _, p0, q0, _, _, _, q4, q5, q6, q7] = lines;
    for i in 0..16 {
        let step = |a: &Lines, b: &Lines| a[i].abs_diff(b[i]);
        let p = step(p4, p0).max(step(p5, p0)).max(step(p6, p0)).max(step(p7, p0));
        let q = step(q4, q0).max(step(q5, q0)).max(step(q6, q0)).max(step(q7, q0));
        flat[i] &= yes(p.max(q) <= 1);
    }
}

/// Narrow filter process (8.8.5.2), on the lines that are filtered. The
/// saturating operations on `i8` are the spec's filter4_clamp: three
/// saturating additions of the same value end where a single clamp of the
/// whole sum does.
#[inline(always)]
fn narrow_filter(lines: &mut [Lines; 8], masks: &Masks) {
    let [_, _, p1, p0, q0, q1, _, _] = lines;
    for i in 0..16 {
        let (filter_mask, hev) = (masks.filter[i] as i8, masks.hev[i] as i8);
        let signed = |sample: u8| (sample ^ 128) as i8;
        let unsigned = |value: i8| value as u8 ^ 128;
        let (ps1, ps0, qs0, qs1) = (signed(p1[i]), signed(p0[i]), signed(q0[i]), signed(q1[i]));
        let step = qs0.saturating_sub(ps0);
        let filter = ps1.saturating_sub(qs1) & hev;
        let filter = filter.saturating_add(step).saturating_add(step).saturating_add(step) & filter_mask;
        let filter1 = filter.saturating_add(4) >> 3;
        let filter2 = filter.saturating_add(3) >> 3;
        // With `filter` 0 both are 0, and so is the next one: a line that
        // is not filtered stays as it is.
        let outer = ((filter1 + 1) >> 1) & !hev;
        q0[i] = unsigned(qs0.saturating_sub(filter1));
        p0[i] = unsigned(ps0.saturating_add(filter2));
        q1[i] = unsigned(qs1.saturating_sub(outer));
        p1[i] = unsigned(ps1.saturating_add(outer));
    }
}

/// Wide filter process (8.8.5.3) with 8 taps, which changes p2 to q2, on
/// the lines set in `mask`.
#[inline(always)]
fn wide_filter8(original: &[Lines; 8], lines: &mut [Lines; 8], mask: &Lines) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = original;
    let [_, new_p2, new_p1, new_p0, new_q0, new_q1, new_q2, _] = lines;
    for i in 0..16 {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = [p3, p2, p1, p0, q0, q1, q2, q3].map(|line| u16::from(line[i]));
        // Seven samples around the current one, with p3 and q3 standing in
        // for those past them, and the current one once more.
        let set = |line: &mut Lines, sum: u16| line[i] = select(mask[i], ((sum + 4) >> 3) as u8, line[i]);
        let around_p2 = p3 * 3 + p2 + p1 + p0 + q0;
        let around_p1 = around_p2 - p3 + q1;
        let around_p0 = around_p1 - p3 + q2;
        let around_q0 = around_p0 - p3 + q3;
        let around_q1 = around_q0 - p2 + q3;
        let around_q2 = around_q1 - p1 + q3;
        set(new_p2, around_p2 + p2);
        set(new_p1, around_p1 + p1);
        set(new_p0, around_p0 + p0);
        set(new_q0, around_q0 + q0);
        set(new_q1, around_q1 + q1);
        set(new_q2, around_q2 + q2);
    }
}

/// Wide filter process (8.8.5.3) with 16 taps, which changes p6 to q6, on
/// the lines set in `mask`.
#[inline(always)]
fn wide_filter16(original: &[Lines; 16], lines: &mut [Lines; 16], mask: &Lines) {
    // The sum over the 15 samples around the current one, with p7 and q7
    // standing in for those past them.
    let mut sum = [0u16; 16];
    for i in 0..16 {
        sum[i] = u16::from(original[0][i]) * 7;
    }
    for line in &original[1..=8] {
        for i in 0..16 {
            sum[i] += u16::from(line[i]);
        }
    }
    for k in 1..15 {
        let (next, last) = (&original[(k + 8).min(15)], &original[k.saturating_sub(7)]);
        for i in 0..16 {
            let filtered = (sum[i] + u16::from(original[k][i]) + 8) >> 4;
            lines[k][i] = select(mask[i], filtered as u8, lines[k][i]);
            sum[i] = sum[i] + u16::from(next[i]) - u16::from(last[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::mode_info::{BlockInfo, BlockMvs};
    use super::super::tables::{MAX_TXSIZE_LOOKUP, SUBSIZE_LOOKUP};
    use super::*;

    const BLOCK_16X16: u8 = 6;

    // The process of the spec as it is written, one sample along the edge
    // at a time, to compare against.

    impl Context<'_> {
        /// The superblock loop filter process (8.8.2).
        fn spec_superblock(&self, frame: &mut FrameBuffer, plane: usize, pass: usize, row: usize, col: usize) {
            let (sub_x, sub_y) = if plane > 0 { (1usize, 1usize) } else { (0, 0) };
            let (sub, edge_len) = if pass == 0 { (sub_x, 64 >> sub_y) } else { (sub_y, 64 >> sub_x) };
            let stride = frame.strides[plane];
            let step = if pass == 0 { 1 } else { stride };
            let samples = &mut frame.planes[plane];
            for edge in 0..(16 >> sub) {
                for i in 0..edge_len {
                    let (x, y) = if pass == 0 {
                        (col * 8 + edge * (4 << sub_x), row * 8 + (i << sub_y))
                    } else {
                        (col * 8 + (i << sub_x), row * 8 + edge * (4 << sub_y))
                    };
                    // onScreen (step 13).
                    if x >= 8 * self.mi_cols
                        || y >= 8 * self.mi_rows
                        || (pass == 0 && x == 0)
                        || (pass == 1 && y == 0)
                    {
                        continue;
                    }
                    let loop_col = ((x >> 3) >> sub_x) << sub_x;
                    let loop_row = ((y >> 3) >> sub_y) << sub_y;
                    let info = self.modes.block(loop_row, loop_col);
                    let tx_size = if plane > 0 { uv_tx_size(info) } else { info.tx_size };
                    let sb_size = if sub == 0 { info.mi_size } else { info.mi_size.max(BLOCK_16X16) };
                    let is_intra = !info.is_inter();
                    let is_block_edge = if pass == 0 {
                        x % (8 * usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(sb_size)])) == 0
                    } else {
                        y % (8 * usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[usize::from(sb_size)])) == 0
                    };
                    let is_tx_edge = if pass == 1
                        && sub_x == 1
                        && self.mi_cols & 1 == 1
                        && edge & 1 == 1
                        && (x + 8) >= self.mi_cols * 8
                    {
                        false
                    } else {
                        edge % (1 << tx_size) == 0
                    };
                    let is_32_edge = edge % 8 == 0;
                    let apply = is_block_edge || (is_tx_edge && is_intra) || (is_tx_edge && !info.skip);
                    if !apply {
                        continue;
                    }
                    // Filter size (8.8.3).
                    let base_size = if tx_size == 0 && is_32_edge { 1 } else { tx_size.min(2) };
                    let filter_size = if (pass == 0 && sub_x == 1 && base_size == 2 && (x >> 3) == self.mi_cols - 1)
                        || (pass == 1 && sub_y == 1 && base_size == 2 && (y >> 3) == self.mi_rows - 1)
                    {
                        1
                    } else {
                        base_size
                    };
                    // Filter strength (8.8.4). Intra modes and ZEROMV have mode
                    // type 0.
                    let mode_type = usize::from(info.y_mode >= 10 && info.y_mode != 12);
                    let lvl = self.lookup[usize::from(info.segment_id)][usize::from(info.ref_frame[0])][mode_type];
                    if lvl == 0 {
                        continue;
                    }
                    let position = (y >> sub_y) * stride + (x >> sub_x);
                    sample_filter(samples, position, step, self.strengths[usize::from(lvl)], filter_size);
                }
            }
        }
    }

    fn abs(x: i32) -> i32 {
        x.abs()
    }

    /// The sample filtering process (8.8.5) at `position`, with `step` the
    /// distance from one sample to the next across the edge. 8-bit only.
    fn sample_filter(samples: &mut [u8], position: usize, step: usize, strength: Strength, filter_size: u8) {
        let at = |k: isize| -> usize { (position as isize + k * step as isize) as usize };
        let sample = |samples: &[u8], k: isize| -> i32 { i32::from(samples[at(k)]) };
        let q0 = sample(samples, 0);
        let q1 = sample(samples, 1);
        let q2 = sample(samples, 2);
        let q3 = sample(samples, 3);
        let p0 = sample(samples, -1);
        let p1 = sample(samples, -2);
        let p2 = sample(samples, -3);
        let p3 = sample(samples, -4);

        // Filter mask process (8.8.5.1).
        let hev_mask = abs(p1 - p0) > i32::from(strength.thresh) || abs(q1 - q0) > i32::from(strength.thresh);
        let limit = i32::from(strength.limit);
        let mask = abs(p3 - p2) > limit
            || abs(p2 - p1) > limit
            || abs(p1 - p0) > limit
            || abs(q1 - q0) > limit
            || abs(q2 - q1) > limit
            || abs(q3 - q2) > limit
            || abs(p0 - q0) * 2 + abs(p1 - q1) / 2 > i32::from(strength.blimit);
        if mask {
            return;
        }
        let flat_mask = filter_size >= 1
            && !(abs(p1 - p0) > 1
                || abs(q1 - q0) > 1
                || abs(p2 - p0) > 1
                || abs(q2 - q0) > 1
                || abs(p3 - p0) > 1
                || abs(q3 - q0) > 1);
        if filter_size == 0 || !flat_mask {
            narrow_filter(samples, position, step, hev_mask);
            return;
        }
        let flat_mask2 = filter_size >= 2 && {
            let mut flat = true;
            for k in 4..8 {
                if abs(sample(samples, -1 - k) - p0) > 1 || abs(sample(samples, k) - q0) > 1 {
                    flat = false;
                }
            }
            flat
        };
        if filter_size == 1 || !flat_mask2 {
            wide_filter(samples, position, step, 3);
        } else {
            wide_filter(samples, position, step, 4);
        }
    }

    fn filter4_clamp(value: i32) -> i32 {
        value.clamp(-128, 127)
    }

    /// Narrow filter process (8.8.5.2).
    fn narrow_filter(samples: &mut [u8], position: usize, step: usize, hev_mask: bool) {
        let q0i = position;
        let q1i = position + step;
        let p0i = position - step;
        let p1i = position - 2 * step;
        let ps1 = i32::from(samples[p1i]) - 128;
        let ps0 = i32::from(samples[p0i]) - 128;
        let qs0 = i32::from(samples[q0i]) - 128;
        let qs1 = i32::from(samples[q1i]) - 128;
        let mut filter = if hev_mask { filter4_clamp(ps1 - qs1) } else { 0 };
        filter = filter4_clamp(filter + 3 * (qs0 - ps0));
        let filter1 = filter4_clamp(filter + 4) >> 3;
        let filter2 = filter4_clamp(filter + 3) >> 3;
        samples[q0i] = (filter4_clamp(qs0 - filter1) + 128) as u8;
        samples[p0i] = (filter4_clamp(ps0 + filter2) + 128) as u8;
        if !hev_mask {
            let filter = (filter1 + 1) >> 1;
            samples[q1i] = (filter4_clamp(qs1 - filter) + 128) as u8;
            samples[p1i] = (filter4_clamp(ps1 + filter) + 128) as u8;
        }
    }

    /// Wide filter process (8.8.5.3) with `1 << log2_size` taps.
    fn wide_filter(samples: &mut [u8], position: usize, step: usize, log2_size: u32) {
        let n = (1isize << (log2_size - 1)) - 1;
        let at = |k: isize| -> usize { (position as isize + k * step as isize) as usize };
        let mut original = [0u32; 16];
        for k in -(n + 1)..=n {
            original[(k + 8) as usize] = u32::from(samples[at(k)]);
        }
        let mut filtered = [0u8; 16];
        for i in -n..n {
            let mut t = original[(i + 8) as usize];
            for j in -n..=n {
                let p = (i + j).clamp(-(n + 1), n);
                t += original[(p + 8) as usize];
            }
            filtered[(i + 8) as usize] = ((t + (1 << (log2_size - 1))) >> log2_size) as u8;
        }
        for i in -n..n {
            samples[at(i)] = filtered[(i + 8) as usize];
        }
    }

    struct Random(u32);

    impl Random {
        /// A number below `limit`.
        fn below(&mut self, limit: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) % limit
        }
    }

    /// Runs both passes on eight copies of a line, with the edge at sample 8.
    fn filter_line(line: &[u8], level: u8, filter_size: u8) -> Vec<u8> {
        let strengths = std::array::from_fn(|lvl| strength(lvl as u8, 0));
        let mut rows: Vec<u8> = line.repeat(8);
        let mut edges = Edges::new();
        edges.push(8, level, filter_size);
        edges.filter::<0>(&mut rows, 16, &strengths);
        let mut columns: Vec<u8> = line.iter().flat_map(|&sample| [sample; 8]).collect();
        let mut edges = Edges::new();
        edges.push(8 * 8, level, filter_size);
        edges.filter::<1>(&mut columns, 8, &strengths);
        let filtered = rows[..16].to_vec();
        assert_eq!(rows, filtered.repeat(8));
        let turned: Vec<u8> = filtered.iter().flat_map(|&sample| [sample; 8]).collect();
        assert_eq!(columns, turned);
        filtered
    }

    /// Three squares of eight lines along one edge, each with its own level
    /// and filter size, so that there is a pair and a single one.
    #[test]
    fn squares_along_an_edge_match_the_spec_process() {
        const LINES: usize = 24;
        let mut random = Random(0x1234_5678);
        // Lines whose filter changed nothing, or up to 1, 2, 3 or 7 samples
        // on one side.
        let mut reach_seen = [0u32; 8];
        for round in 0..3000 {
            let sharpness = random.below(8) as u8;
            let strengths: [Strength; 64] = std::array::from_fn(|lvl| strength(lvl as u8, sharpness));
            let squares: [(u8, u8); 3] = std::array::from_fn(|_| (random.below(64) as u8, random.below(3) as u8));
            // Different lines: two levels with some noise on them.
            let (step, noise) = (random.below(24), random.below(4));
            let mut rows = [0u8; LINES * 16];
            for row in rows.as_chunks_mut::<16>().0 {
                let level = random.below(230);
                for (k, sample) in row.iter_mut().enumerate() {
                    let noise = if random.below(6) == 0 { random.below(12) } else { random.below(noise + 1) };
                    *sample = (level + if k < 8 { 0 } else { step } + noise).min(255) as u8;
                }
            }
            // In every other round the squares of the horizontal edge have
            // a gap between them.
            let place = |line: usize| if round % 2 == 0 { line } else { line / 8 * 16 + line % 8 };
            const STRIDE: usize = 48;
            let mut columns = [0u8; 16 * STRIDE];
            for (i, &sample) in rows.iter().enumerate() {
                columns[(i % 16) * STRIDE + place(i / 16)] = sample;
            }
            let mut expected = rows;
            for line in 0..LINES {
                let (level, size) = squares[line / 8];
                sample_filter(&mut expected, line * 16 + 8, 1, strengths[usize::from(level)], size);
                let reach = (0..8).rev().find(|k| {
                    expected[line * 16 + 8 + k] != rows[line * 16 + 8 + k]
                        || expected[line * 16 + 7 - k] != rows[line * 16 + 7 - k]
                });
                reach_seen[reach.map_or(0, |k| k + 1)] += 1;
            }
            let mut vertical = Edges::new();
            let mut horizontal = Edges::new();
            for (square, &(level, size)) in squares.iter().enumerate() {
                vertical.push(square * 8 * 16 + 8, level, size);
                horizontal.push(8 * STRIDE + place(square * 8), level, size);
            }
            vertical.filter::<0>(&mut rows, 16, &strengths);
            assert_eq!(rows, expected, "round {round}");
            horizontal.filter::<1>(&mut columns, STRIDE, &strengths);
            let mut turned = [0u8; 16 * STRIDE];
            for (i, &sample) in expected.iter().enumerate() {
                turned[(i % 16) * STRIDE + place(i / 16)] = sample;
            }
            assert!(columns == turned, "round {round}");
        }
        for reach in [0, 1, 2, 3, 7] {
            assert!(reach_seen[reach] > 100, "{reach_seen:?}");
        }
    }

    /// Covers the square of `size` mode info positions at (`row`, `col`)
    /// with random blocks.
    fn random_blocks(modes: &mut ModeMap, random: &mut Random, row: usize, col: usize, size: usize) {
        if row >= modes.rows || col >= modes.cols {
            return;
        }
        let half = size / 2;
        let partition = random.below(4) as usize;
        if partition == 3 && size > 1 {
            for (r, c) in [(0, 0), (0, half), (half, 0), (half, half)] {
                random_blocks(modes, random, row + r, col + c, half);
            }
            return;
        }
        let square = 3 * (size.trailing_zeros() as usize + 1);
        let mi_size = SUBSIZE_LOOKUP[partition][square];
        let max_tx = u32::from(MAX_TXSIZE_LOOKUP[usize::from(mi_size)]);
        let halves = match partition {
            1 if size > 1 => vec![(0, 0), (half, 0)],
            2 if size > 1 => vec![(0, 0), (0, half)],
            _ => vec![(0, 0)],
        };
        for (r, c) in halves {
            if row + r >= modes.rows || col + c >= modes.cols {
                continue;
            }
            let ref_frame = random.below(4) as u8;
            let info = BlockInfo {
                mi_size,
                tx_size: random.below(max_tx + 1) as u8,
                skip: random.below(2) == 0,
                segment_id: random.below(8) as u8,
                y_mode: if ref_frame > 0 { 10 + random.below(4) as u8 } else { random.below(10) as u8 },
                ref_frame: [ref_frame, 0],
                ..BlockInfo::default()
            };
            modes.store(row + r, col + c, info, BlockMvs::default());
        }
    }

    #[test]
    fn frames_match_the_spec_process() {
        let mut random = Random(0x0bad_cafe);
        // Whole superblocks, odd and even numbers of 8x8 columns and rows,
        // and a frame of one block.
        for (width, height) in [(128, 128), (200, 136), (136, 200), (208, 80), (72, 72), (80, 72), (8, 8), (16, 24)] {
            let (rows, cols) = (height as usize / 8, width as usize / 8);
            let mut modes = ModeMap::new(rows, cols);
            for row in (0..rows).step_by(8) {
                for col in (0..cols).step_by(8) {
                    random_blocks(&mut modes, &mut random, row, col, 8);
                }
            }
            let mut frame = FrameBuffer::new(width, height);
            for plane in &mut frame.planes {
                for (i, sample) in plane.iter_mut().enumerate() {
                    let noise = if random.below(20) == 0 { random.below(10) } else { random.below(2) };
                    *sample = (100 + (i as u32 / 8 * 7) % 9 + noise) as u8;
                }
            }
            let loop_filter = LoopFilter {
                level: 30,
                sharpness: random.below(8) as u8,
                // ZEROMV takes the first delta, the other inter modes the
                // second.
                mode_deltas: [-9, 12],
                ..LoopFilter::default()
            };
            let mut lookup = level_lookup(&loop_filter, &Segmentation::default());
            for (segment, levels) in lookup.iter_mut().enumerate() {
                // One segment without a filter, and different levels for
                // the others.
                levels.iter_mut().flatten().for_each(|level| *level = (usize::from(*level) * segment / 5) as u8);
            }
            let context = Context {
                mi_rows: rows,
                mi_cols: cols,
                modes: &modes,
                lookup,
                strengths: std::array::from_fn(|lvl| strength(lvl as u8, loop_filter.sharpness)),
            };
            let before = frame.clone();
            let mut expected = frame.clone();
            for row in (0..rows).step_by(8) {
                for col in (0..cols).step_by(8) {
                    for plane in 0..3 {
                        context.spec_superblock(&mut expected, plane, 0, row, col);
                        context.spec_superblock(&mut expected, plane, 1, row, col);
                        let squares = context.squares(row, col);
                        context.superblock::<0>(&mut frame, &squares, plane, row, col);
                        context.superblock::<1>(&mut frame, &squares, plane, row, col);
                    }
                }
            }
            for plane in 0..3 {
                let sub = usize::from(plane > 0);
                let (wide, high) = ((cols * 8) >> sub, (rows * 8) >> sub);
                let stride = frame.strides[plane];
                let on_screen = |frame: &FrameBuffer| -> Vec<Vec<u8>> {
                    frame.planes[plane].chunks(stride).take(high).map(|row| row[..wide].to_vec()).collect()
                };
                assert!(on_screen(&frame) == on_screen(&expected), "{width}x{height} plane {plane}");
                // A plane of one or two squares may have nothing to filter.
                assert!(width < 64 || on_screen(&frame) != on_screen(&before));
            }
        }
    }

    #[test]
    fn level_with_segment_and_reference_deltas() {
        let mut loop_filter = LoopFilter {
            level: 40,
            ..LoopFilter::default()
        };
        let mut segmentation = Segmentation::default();
        // Default deltas: intra +1, last 0, golden and altref -1. Level 40
        // gives nShift 1.
        let lookup = level_lookup(&loop_filter, &segmentation);
        assert_eq!(lookup[0][0][0], 42);
        assert_eq!(lookup[0][1][0], 40);
        assert_eq!(lookup[0][2][1], 38);
        // Segment 3 with a delta of -30: 10, then intra +2.
        segmentation.enabled = true;
        segmentation.feature_enabled[3][SEG_LVL_ALT_L] = true;
        segmentation.feature_data[3][SEG_LVL_ALT_L] = -30;
        let lookup = level_lookup(&loop_filter, &segmentation);
        assert_eq!(lookup[3][0][0], 12);
        assert_eq!(lookup[2][0][0], 42);
        // Absolute segment values replace the level.
        segmentation.abs_or_delta_update = true;
        segmentation.feature_data[3][SEG_LVL_ALT_L] = 7;
        assert_eq!(level_lookup(&loop_filter, &segmentation)[3][0][0], 9);
        // Mode deltas apply to inter references, and results clip.
        loop_filter.mode_deltas = [0, 20];
        loop_filter.ref_deltas = [-63, 0, 0, 0];
        let lookup = level_lookup(&loop_filter, &segmentation);
        assert_eq!(lookup[0][1][1], 63);
        assert_eq!(lookup[0][0][0], 0);
        // Deltas off: one level for everything.
        loop_filter.delta_enabled = false;
        let lookup = level_lookup(&loop_filter, &segmentation);
        assert_eq!(lookup[0][0][0], 40);
        assert_eq!(lookup[3][0][0], 7);
    }

    #[test]
    fn sharpness_changes_the_limits() {
        let plain = strength(36, 0);
        assert_eq!((plain.limit, plain.blimit, plain.thresh), (36, 112, 2));
        // Sharpness 3: shift 1, limit Clip3(1, 6, 18) = 6.
        let sharp = strength(36, 3);
        assert_eq!((sharp.limit, sharp.blimit, sharp.thresh), (6, 82, 2));
        // Sharpness 7: shift 2, limit Clip3(1, 2, 9) = 2.
        let sharper = strength(36, 7);
        assert_eq!(sharper.limit, 2);
        assert_eq!(strength(1, 7).limit, 1);
    }

    fn step_samples() -> Vec<u8> {
        (0..16).map(|i| if i < 8 { 100 } else { 110 }).collect()
    }

    /// F[ i ] of the wide filter (8.8.5.3) on `step_samples`, with `n`
    /// taps each side, for sample index `k`.
    fn filtered_value(k: usize, n: isize, log2_size: u32) -> u8 {
        let original = step_samples();
        let i = k as isize - 8;
        let mut t = u32::from(original[k]);
        for j in -n..=n {
            let p = (i + j).clamp(-(n + 1), n);
            t += u32::from(original[(p + 8) as usize]);
        }
        ((t + (1 << (log2_size - 1))) >> log2_size) as u8
    }

    #[test]
    fn sixteen_wide_filter_smooths_a_flat_step() {
        // Each side is flat, so the 16-wide filter applies and changes
        // samples 1 to 14.
        let samples = filter_line(&step_samples(), 20, 2);
        let expected: Vec<u8> = (0..16)
            .map(|k| if (1..15).contains(&k) { filtered_value(k, 7, 4) } else { step_samples()[k] })
            .collect();
        assert_eq!(samples, expected);
        // By hand: sample 1 sums 100 + 7 * 100 (clamped taps) + 7 * 100 +
        // 110 = 1610, Round2(1610, 4) = 101.
        assert_eq!(samples[1], 101);
        // The 8-wide filter changes only samples 5 to 10.
        let samples8 = filter_line(&step_samples(), 20, 1);
        let expected8: Vec<u8> = (0..16)
            .map(|k| if (5..11).contains(&k) { filtered_value(k, 3, 3) } else { step_samples()[k] })
            .collect();
        assert_eq!(samples8, expected8);
        assert_ne!(samples, samples8);
    }

    #[test]
    fn narrow_filter_moves_the_edge_samples() {
        // A step of 10 with level 20: the 4-wide filter changes p1..q1.
        let line = [[50u8; 8], [60; 8]].concat();
        let samples = filter_line(&line, 20, 0);
        // filter = 3 * 10 = 30, filter1 = 34 >> 3 = 4, filter2 = 33 >> 3 = 4.
        assert_eq!(&samples[4..12], &[50, 50, 52, 54, 56, 58, 60, 60]);
    }
}
