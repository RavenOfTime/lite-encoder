//! VP9 loop filter (spec 8.8): the level lookup with segment and
//! reference/mode deltas (8.8.1), the edge order and edge decisions of the
//! superblock loop filter (8.8.2), the filter size (8.8.3), the filter
//! strength (8.8.4) and the 4-, 8- and 16-wide sample filters (8.8.5).

use std::ops::Range;

use super::header::{FrameHeader, LoopFilter, Segmentation, SEG_LVL_ALT_L};
use super::modes::ModeRow;
use super::parse::uv_tx_size;
use super::picture::ABOVE;
use super::tables::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP};
use crate::avx2::{self, Kernel};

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

/// `Strength` for each of 32 lines.
#[derive(Clone, Copy)]
struct Limits {
    limit: [u8; 32],
    blimit: [u8; 32],
    thresh: [u8; 32],
}

impl Limits {
    fn new(strength: Strength) -> Self {
        Limits { limit: [strength.limit; 32], blimit: [strength.blimit; 32], thresh: [strength.thresh; 32] }
    }
}

/// The loop filter of one picture.
pub struct FrameFilter {
    mi_rows: usize,
    mi_cols: usize,
    lookup: [[[u8; 2]; 4]; 8],
    /// By filter level.
    limits: Box<[Limits; 64]>,
}

impl FrameFilter {
    /// `None` for a picture that is not filtered.
    pub fn new(header: &FrameHeader) -> Option<Self> {
        let LoopFilter { level, sharpness, .. } = header.loop_filter;
        let lookup = level_lookup(&header.loop_filter, &header.segmentation);
        (level != 0).then(|| Self::with_levels(header.mi_rows() as usize, header.mi_cols() as usize, lookup, sharpness))
    }

    fn with_levels(mi_rows: usize, mi_cols: usize, lookup: [[[u8; 2]; 4]; 8], sharpness: u8) -> Self {
        let limits = Box::new(std::array::from_fn(|level| Limits::new(strength(level as u8, sharpness))));
        FrameFilter { mi_rows, mi_cols, lookup, limits }
    }

    /// Applies the loop filter to one row of superblocks (8.8), after the row
    /// above it. `planes` holds the row and the [`ABOVE`] lines before it, and
    /// `parts` its blocks from left to right.
    pub fn row<'m>(&self, planes: &mut [Vec<u8>; 3], strides: [usize; 3], parts: impl Iterator<Item = &'m ModeRow>) {
        for part in parts {
            // Four squares at a time only pay where a register holds a sample
            // of each of their 32 lines.
            if avx2::available() {
                avx2::run(PartFilter::<4> { filter: self, planes, strides, part });
            } else {
                PartFilter::<2> { filter: self, planes, strides, part }.run();
            }
        }
    }
}

/// The edges to filter in one superblock, for luma or chroma and for one pass:
/// the vertical edges in pass 0, the horizontal ones in pass 1.
///
/// The spec decides for each sample along an edge. All of its inputs are the
/// same over 8 samples of the plane, which one mode info position covers (in
/// chroma, one with an even row and column). So everything here is about
/// squares of 8x8 samples, and there is one bit for each of them: bit
/// `8 * across + along`, where `across` counts the squares across the edges of
/// the pass, and `along` those along them. So a byte is one edge.
#[derive(Clone, Copy, Default)]
struct EdgeMasks {
    /// The edges at the start of the squares, by filter size (8.8.3): 4, 8 or
    /// 16 samples.
    first: [u64; 3],
    /// The edges in the middle of the squares, all with 4 samples.
    middle: u64,
}

/// The squares at whose start a transform block can begin, by transform size.
const TX_EDGES: [u64; 4] = [!0, !0, 0x00ff_00ff_00ff_00ff, 0x0000_00ff_0000_00ff];

/// The first so many squares across the edges, each one along them.
const ACROSS: [u64; 9] = {
    let mut table = [0; 9];
    let mut i = 1;
    while i < 9 {
        table[i] = table[i - 1] << 8 | 1;
        i += 1;
    }
    table
};

impl EdgeMasks {
    /// Adds the edges of a block that covers the squares `across` and `along`,
    /// which may be none.
    ///
    /// Blocks and transform blocks lie at multiples of their own size, so it
    /// makes no difference whether edges are counted from the block or from the
    /// superblock.
    #[inline(always)]
    fn add(&mut self, across: Range<usize>, along: Range<usize>, tx_size: u8, transform_edges: bool) {
        let covered = (ACROSS[across.len()] * ((1 << along.len()) - 1)) << (8 * across.start + along.start);
        let block_edge = 0xff << (8 * across.start);
        let edges = covered & if transform_edges { TX_EDGES[usize::from(tx_size & 3)] } else { block_edge };
        match tx_size {
            0 => {
                // Every 32 samples even these get the wider filter (8.8.3).
                self.first[0] |= edges & !TX_EDGES[3];
                self.first[1] |= edges & TX_EDGES[3];
                self.middle |= if transform_edges { covered } else { 0 };
            }
            1 => self.first[1] |= edges,
            _ => self.first[2] |= edges,
        }
    }
}

/// What the filters need to know of the blocks in a superblock.
struct Superblock {
    /// The filter level (8.8.4) of each mode info position: a number for each
    /// row, whose lowest byte is the first position.
    levels: [u64; 8],
    /// For luma and chroma, and for each pass.
    edges: [[EdgeMasks; 2]; 2],
}

impl Superblock {
    /// The superblock at column `col`, whose blocks are those of `part` from
    /// `next` on. Moves `next` past them.
    #[inline(always)]
    fn new(filter: &FrameFilter, part: &ModeRow, col: usize, next: &mut usize) -> Self {
        let mut levels = [0; 8];
        let mut edges = [[EdgeMasks::default(); 2]; 2];
        // How much of it is inside the picture.
        let rows = (filter.mi_rows - part.row).min(8);
        let cols = (filter.mi_cols - col).min(8);
        let blocks = part.blocks[*next..].iter().zip(&part.places[*next..]);
        for (info, place) in blocks.take_while(|(_, place)| usize::from(place[1]) < col + 8) {
            *next += 1;
            // Filter strength (8.8.4). Intra modes and ZEROMV have mode type 0.
            let mode_type = usize::from(info.y_mode >= 10 && info.y_mode != 12);
            let level = filter.lookup[usize::from(info.segment_id)][usize::from(info.ref_frame[0])][mode_type];
            if level == 0 {
                continue;
            }
            let (row, col) = (usize::from(place[0] & 7), usize::from(place[1] & 7));
            let size = usize::from(info.mi_size);
            let high = row..(row + usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[size])).min(rows);
            let wide = col..(col + usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[size])).min(cols);
            let positions = (ACROSS[wide.len()] * 0xff) << (8 * col);
            for line in &mut levels[high.clone()] {
                *line = *line & !positions | positions & (u64::from(level) * ONES);
            }
            // Without coefficients an inter block has no transform edges.
            let transform_edges = !(info.skip && info.is_inter());
            edges[0][0].add(wide.clone(), high.clone(), info.tx_size, transform_edges);
            edges[0][1].add(high.clone(), wide.clone(), info.tx_size, transform_edges);
            // A chroma square belongs to the block with its first position.
            let half = |squares: Range<usize>| squares.start.div_ceil(2)..squares.end.div_ceil(2);
            let (high, wide, tx_size) = (half(high), half(wide), uv_tx_size(info));
            edges[1][0].add(wide.clone(), high.clone(), tx_size, transform_edges);
            edges[1][1].add(high, wide, tx_size, transform_edges);
        }
        // The edges of the picture are not filtered.
        for [vertical, horizontal] in &mut edges {
            for (masks, start) in [(vertical, col), (horizontal, part.row)] {
                if start == 0 {
                    masks.first = masks.first.map(|edges| edges & !0xff);
                }
            }
        }
        // With an odd number of columns or rows, half of the last chroma square
        // is off the screen. It is filtered too: those samples are in the
        // buffer, and nothing reads them afterwards. But then its first edge
        // never has the widest filter (8.8.3), and none in its middle is
        // filtered, since that is where the next position would start.
        let [vertical, horizontal] = &mut edges[1];
        for (masks, count) in [(&mut *vertical, cols), (&mut *horizontal, rows)] {
            if count % 2 == 1 {
                let last = 0xff << (8 * (count / 2));
                masks.first[1] |= masks.first[2] & last;
                masks.first[2] &= !last;
                masks.middle &= !last;
            }
        }
        // The horizontal ones there stop before the last odd column.
        if cols % 2 == 1 {
            horizontal.middle &= !(ACROSS[8] << (cols / 2));
        }
        Superblock { levels, edges }
    }

    /// The filter level of the square at (`across`, `along`) in a pass.
    #[inline(always)]
    fn level<const PASS: usize>(&self, across: usize, along: usize) -> usize {
        let (row, col) = if PASS == 0 { (along, across) } else { (across, along) };
        (self.levels[row & 7] >> (8 * (col & 7))) as usize & 63
    }
}

/// The filter for the part of a row in one tile column, on `SQUARES` squares at
/// a time.
struct PartFilter<'a, const SQUARES: usize> {
    filter: &'a FrameFilter,
    planes: &'a mut [Vec<u8>; 3],
    strides: [usize; 3],
    part: &'a ModeRow,
}

impl<const SQUARES: usize> Kernel for PartFilter<'_, SQUARES> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let mut next = 0;
        for col in self.part.cols().step_by(8) {
            let superblock = Superblock::new(self.filter, self.part, col, &mut next);
            for (plane, (samples, stride)) in self.planes.iter_mut().zip(self.strides).enumerate() {
                let sub = usize::from(plane > 0);
                let start = ABOVE * stride + ((col * 8) >> sub);
                self.filter.pass::<0, SQUARES>(samples, start, stride, &superblock, sub);
                self.filter.pass::<1, SQUARES>(samples, start, stride, &superblock, sub);
            }
        }
    }
}

impl FrameFilter {
    /// One pass of the superblock loop filter process (8.8.2) on one plane.
    /// `start` is the first sample of the superblock.
    ///
    /// The filters of a pass only reach along their own line, so the order from
    /// one line to the next does not matter, and squares along an edge are
    /// filtered together.
    #[inline(always)]
    fn pass<const PASS: usize, const SQUARES: usize>(
        &self,
        samples: &mut [u8],
        start: usize,
        stride: usize,
        superblock: &Superblock,
        sub: usize,
    ) {
        let masks = &superblock.edges[sub][PASS];
        let step = if PASS == 0 { 1 } else { stride };
        for across in 0..8 >> sub {
            let edge = |mask: u64| (mask >> (8 * across)) as usize & 0xff;
            let level = |along: usize| superblock.level::<PASS>(across << sub, along << sub);
            let start = start + 8 * across * step;
            self.edge::<PASS, SQUARES>(samples, start, stride, masks.first.map(edge), level);
            self.edge::<PASS, SQUARES>(samples, start + 4 * step, stride, [edge(masks.middle), 0, 0], level);
        }
    }

    /// Filters one edge. `sizes` has the squares with each filter size, and
    /// `level` tells their filter level.
    #[inline(always)]
    fn edge<const PASS: usize, const SQUARES: usize>(
        &self,
        samples: &mut [u8],
        start: usize,
        stride: usize,
        sizes: [usize; 3],
        level: impl Fn(usize) -> usize,
    ) {
        let mut left = sizes[0] | sizes[1] | sizes[2];
        while left != 0 {
            let mut group = Group { at: [start; SQUARES], active: 0, sizes: [0; 2], levels: [0; SQUARES] };
            // For horizontal edges the samples lie next to each other if the
            // squares do. For vertical ones it makes no difference, and if too
            // few squares are left the last one is there more than once. All of
            // them get the same samples then, so it can be written twice.
            let first = left.trailing_zeros() as usize;
            let mut along = first & !(SQUARES - 1);
            for i in 0..SQUARES {
                if PASS == 1 {
                    along = (first & !(SQUARES - 1)) + i;
                } else if left != 0 {
                    along = left.trailing_zeros() as usize;
                }
                let bit = if PASS == 1 { left >> along & 1 } else { 1 };
                left &= !(1 << along);
                group.active |= bit << i;
                group.sizes[0] |= ((sizes[1] | sizes[2]) >> along & bit) << i;
                group.sizes[1] |= (sizes[2] >> along & bit) << i;
                group.levels[i] = level(along) * bit;
                group.at[i] = start + 8 * along * if PASS == 0 { stride } else { 1 };
            }
            match SQUARES {
                2 => filter_edge::<PASS, SQUARES, 16>(samples, stride, &group, &self.limits),
                _ => filter_edge::<PASS, SQUARES, 32>(samples, stride, &group, &self.limits),
            }
        }
    }
}

/// Squares of eight lines that are filtered together.
struct Group<const SQUARES: usize> {
    /// Where their first lines cross the edge.
    at: [usize; SQUARES],
    /// Those that are filtered, one bit for each. For vertical edges all are.
    active: usize,
    /// Those whose filter size is at least 1, and at least 2.
    sizes: [usize; 2],
    levels: [usize; SQUARES],
}

/// One sample for each of the lines across an edge.
type Lines<const LANES: usize> = [u8; LANES];

/// Each byte of the number 1.
const ONES: u64 = 0x0101_0101_0101_0101;

/// 255 for each line of the squares whose bits are set.
static MASKS: [[u8; 32]; 16] = {
    let mut table = [[0; 32]; 16];
    let mut i = 0;
    while i < 16 * 32 {
        table[i / 32][i % 32] = if (i / 32) >> (i % 32 / 8) & 1 == 1 { 255 } else { 0 };
        i += 1;
    }
    table
};

#[inline(always)]
fn mask<const LANES: usize>(squares: usize) -> &'static Lines<LANES> {
    first(&MASKS[squares & 15])
}

/// The first of 32 lines.
#[inline(always)]
fn first<const LANES: usize>(lines: &[u8; 32]) -> &Lines<LANES> {
    lines.first_chunk().expect("at most 32 lines")
}

/// Groups of eight lines, one after the other.
#[inline(always)]
fn join<const SQUARES: usize, const LANES: usize>(squares: &[u64; SQUARES], lines: &mut Lines<LANES>) {
    // Written so that the compiler keeps the squares in vector registers.
    for (lines, square) in lines.as_chunks_mut::<8>().0.iter_mut().zip(squares) {
        *lines = square.to_le_bytes();
    }
}

/// Whether any line of a mask is set. Masks are 255 for yes and 0 for no.
#[inline(always)]
fn any<const LANES: usize>(mask: &Lines<LANES>) -> bool {
    mask.as_chunks::<16>().0.iter().fold(0, |any, half| any | u128::from_le_bytes(*half)) != 0
}

#[inline(always)]
fn select(mask: u8, yes: u8, no: u8) -> u8 {
    (yes & mask) | (no & !mask)
}

/// The sample filtering process (8.8.5) for the lines that cross the edge
/// in `group`: rows for a vertical edge (`PASS` 0), and columns for a
/// horizontal one (`PASS` 1). 8-bit only.
#[inline(always)]
fn filter_edge<const PASS: usize, const SQUARES: usize, const LANES: usize>(
    samples: &mut [u8],
    stride: usize,
    group: &Group<SQUARES>,
    limits: &[Limits; 64],
) {
    let across = if PASS == 0 { 1 } else { stride };
    // Samples p3 to p0, then q0 to q3.
    let mut inner = [[0; LANES]; 8];
    load::<PASS, SQUARES, LANES>(samples, group, 4 * across, stride, &mut inner);
    let squares = [group.active, group.sizes[0], group.sizes[1]].map(mask::<LANES>);
    let masks = if group.levels.iter().all(|&level| level == group.levels[0]) {
        let Limits { limit, blimit, thresh } = &limits[group.levels[0] & 63];
        masks::<LANES>(&inner, [first(limit), first(blimit), first(thresh)], squares)
    } else {
        let each = |pick: fn(&Limits) -> &[u8; 32]| {
            let squares = group.levels.map(|level| u64::from_le_bytes(*row(pick(&limits[level & 63]), 0, 0)));
            let mut lines = [0; LANES];
            join(&squares, &mut lines);
            lines
        };
        masks::<LANES>(&inner, [&each(|l| &l.limit), &each(|l| &l.blimit), &each(|l| &l.thresh)], squares)
    };
    if !any(&masks.filter) {
        return;
    }
    let mut lines = inner;
    narrow_filter(&mut lines, &masks.filter, &masks.hev);
    // The narrow filter changes p1 to q1, and the wide one p2 to q2.
    if !any(&masks.flat) {
        store::<PASS, 2, SQUARES, LANES>(samples, group, 4 * across, stride, &lines);
        return;
    }
    wide_filter8(&inner, &mut lines, &masks.flat);
    if any(&masks.flat16) {
        // Samples p7 to p4, and q4 to q7.
        let (mut before, mut after) = ([[0; LANES]; 8], [[0; LANES]; 8]);
        load::<PASS, SQUARES, LANES>(samples, group, 8 * across, stride, &mut before);
        load::<PASS, SQUARES, LANES>(samples, group, 0, stride, &mut after);
        let mut all = [[0; LANES]; 16];
        all[..4].copy_from_slice(&before[..4]);
        all[4..12].copy_from_slice(&inner);
        all[12..].copy_from_slice(&after[4..]);
        let flat = flat_mask2(&all, &masks.flat16);
        if any(&flat) {
            let mut filtered = all;
            filtered[4..12].copy_from_slice(&lines);
            wide_filter16(&all, &mut filtered, &flat);
            let (halves, _) = filtered.as_chunks::<8>();
            store::<PASS, 0, SQUARES, LANES>(samples, group, 8 * across, stride, &halves[0]);
            store::<PASS, 0, SQUARES, LANES>(samples, group, 0, stride, &halves[1]);
            return;
        }
    }
    store::<PASS, 1, SQUARES, LANES>(samples, group, 4 * across, stride, &lines);
}

/// Turns eight rows of eight bytes into eight columns, for each square.
///
/// One square after the other, all of its steps at once: only then does the
/// compiler do the same steps of all squares together. With the squares in the
/// inner loops it did half of them one by one, in twice the time.
#[inline(always)]
fn transpose<const SQUARES: usize>(rows: &[[u64; SQUARES]; 8]) -> [[u64; SQUARES]; 8] {
    // Swaps the off-diagonal halves of 2x2 squares of 4-, then 2-, then
    // 1-byte pieces. Byte 0 is the lowest one.
    #[inline(always)]
    fn swap<const SHIFT: u32>(m: &mut [u64; 8], a: usize, b: usize, mask: u64) {
        let moved = ((m[a] >> SHIFT) ^ m[b]) & mask;
        m[b] ^= moved;
        m[a] ^= moved << SHIFT;
    }
    let mut columns = [[0; SQUARES]; 8];
    for square in 0..SQUARES {
        let mut m = [0; 8];
        for i in 0..8 {
            m[i] = rows[i][square];
        }
        for i in 0..4 {
            swap::<32>(&mut m, i, i + 4, 0x0000_0000_ffff_ffff);
        }
        for i in [0, 1, 4, 5] {
            swap::<16>(&mut m, i, i + 2, 0x0000_ffff_0000_ffff);
        }
        for i in [0, 2, 4, 6] {
            swap::<8>(&mut m, i, i + 1, 0x00ff_00ff_00ff_00ff);
        }
        for i in 0..8 {
            columns[i][square] = m[i];
        }
    }
    columns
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

/// Reads the 8x8 samples of each square in `group`, from `back` samples before
/// the edge on: eight lines across the edge for each, one sample of all of them
/// after the other.
#[inline(always)]
fn load<const PASS: usize, const SQUARES: usize, const LANES: usize>(
    samples: &[u8],
    group: &Group<SQUARES>,
    back: usize,
    stride: usize,
    lines: &mut [Lines<LANES>; 8],
) {
    if PASS == 1 {
        let area = &samples[group.at[0] - back..][..7 * stride + LANES];
        for (i, line) in lines.iter_mut().enumerate() {
            *line = *row(area, stride, i);
        }
        return;
    }
    let mut squares = [[0; SQUARES]; 8];
    for (square, at) in group.at.iter().enumerate() {
        let area = &samples[at - back..][..7 * stride + 8];
        for (i, line) in squares.iter_mut().enumerate() {
            line[square] = u64::from_le_bytes(*row(area, stride, i));
        }
    }
    for (line, squares) in lines.iter_mut().zip(&transpose(&squares)) {
        join(squares, line);
    }
}

/// Writes `lines` back to where `load` read them, or for a horizontal edge
/// only lines `FROM` to `7 - FROM`.
#[inline(always)]
fn store<const PASS: usize, const FROM: usize, const SQUARES: usize, const LANES: usize>(
    samples: &mut [u8],
    group: &Group<SQUARES>,
    back: usize,
    stride: usize,
    lines: &[Lines<LANES>; 8],
) {
    if PASS == 1 {
        let area = &mut samples[group.at[0] - back..][..7 * stride + LANES];
        for (i, line) in lines[FROM..8 - FROM].iter().enumerate() {
            *row_mut(area, stride, FROM + i) = *line;
        }
        return;
    }
    let mut squares = [[0; SQUARES]; 8];
    for (squares, line) in squares.iter_mut().zip(lines) {
        for (square, lines) in squares.iter_mut().zip(line.as_chunks::<8>().0) {
            *square = u64::from_le_bytes(*lines);
        }
    }
    let squares = transpose(&squares);
    for (square, at) in group.at.iter().enumerate() {
        let area = &mut samples[at - back..][..7 * stride + 8];
        for (i, line) in squares.iter().enumerate() {
            *row_mut(area, stride, i) = line[square].to_le_bytes();
        }
    }
}

/// The filter mask process (8.8.5.1), as 255 for yes and 0 for no.
struct Masks<const LANES: usize> {
    /// Whether the line is filtered at all: the opposite of the spec's
    /// filterMask.
    filter: Lines<LANES>,
    hev: Lines<LANES>,
    /// Where the filter of 8 samples goes (8.8.5): lines that are filtered, with
    /// a filter size of at least 1 and flatMask set.
    flat: Lines<LANES>,
    /// Those of them with a filter size of 2.
    flat16: Lines<LANES>,
}

#[inline(always)]
fn yes(condition: bool) -> u8 {
    if condition { 255 } else { 0 }
}

/// `squares` are the masks of those that are filtered, and of those with a
/// filter size of at least 1 and of 2. They are applied in the same loop: in one
/// of its own, which would be short, the compiler moves single bytes around.
#[inline(always)]
fn masks<const LANES: usize>(
    lines: &[Lines<LANES>; 8],
    [limit, blimit, thresh]: [&Lines<LANES>; 3],
    [active, size1, size2]: [&Lines<LANES>; 3],
) -> Masks<LANES> {
    let mut masks = Masks { filter: [0; LANES], hev: [0; LANES], flat: [0; LANES], flat16: [0; LANES] };
    let [p3, p2, p1, p0, q0, q1, q2, q3] = lines;
    for i in 0..LANES {
        let step = |a: &Lines<LANES>, b: &Lines<LANES>| a[i].abs_diff(b[i]);
        let near = step(p1, p0).max(step(q1, q0));
        let steps = near.max(step(p3, p2)).max(step(p2, p1)).max(step(q2, q1)).max(step(q3, q2));
        // `blimit` is at most 193, so a sum that saturates is over it too.
        let edge = step(p0, q0).saturating_add(step(p0, q0)).saturating_add(step(p1, q1) / 2);
        let spread = near.max(step(p2, p0)).max(step(q2, q0)).max(step(p3, p0)).max(step(q3, q0));
        let filter = yes(steps <= limit[i]) & yes(edge <= blimit[i]) & active[i];
        let flat = yes(spread <= 1) & filter & size1[i];
        masks.filter[i] = filter;
        masks.hev[i] = yes(near > thresh[i]);
        masks.flat[i] = flat;
        masks.flat16[i] = flat & size2[i];
    }
    masks
}

/// The lines in `flat` where flatMask2 (8.8.5.1) is set too.
#[inline(always)]
fn flat_mask2<const LANES: usize>(lines: &[Lines<LANES>; 16], flat: &Lines<LANES>) -> Lines<LANES> {
    let mut flat2 = [0; LANES];
    let [p7, p6, p5, p4, _, _, _, p0, q0, _, _, _, q4, q5, q6, q7] = lines;
    for i in 0..LANES {
        let step = |a: &Lines<LANES>, b: &Lines<LANES>| a[i].abs_diff(b[i]);
        let p = step(p4, p0).max(step(p5, p0)).max(step(p6, p0)).max(step(p7, p0));
        let q = step(q4, q0).max(step(q5, q0)).max(step(q6, q0)).max(step(q7, q0));
        flat2[i] = yes(p.max(q) <= 1) & flat[i];
    }
    flat2
}

/// Narrow filter process (8.8.5.2), on the lines set in `filter`. The
/// saturating operations on `i8` are the spec's filter4_clamp: three
/// saturating additions of the same value end where a single clamp of the
/// whole sum does.
#[inline(always)]
fn narrow_filter<const LANES: usize>(lines: &mut [Lines<LANES>; 8], filter: &Lines<LANES>, hev: &Lines<LANES>) {
    let [_, _, p1, p0, q0, q1, _, _] = lines;
    for i in 0..LANES {
        let (filter_mask, hev) = (filter[i] as i8, hev[i] as i8);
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
fn wide_filter8<const LANES: usize>(
    original: &[Lines<LANES>; 8],
    lines: &mut [Lines<LANES>; 8],
    mask: &Lines<LANES>,
) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = original;
    let [_, new_p2, new_p1, new_p0, new_q0, new_q1, new_q2, _] = lines;
    for i in 0..LANES {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = [p3, p2, p1, p0, q0, q1, q2, q3].map(|line| u16::from(line[i]));
        // Seven samples around the current one, with p3 and q3 standing in
        // for those past them, and the current one once more.
        let set = |line: &mut Lines<LANES>, sum: u16| line[i] = select(mask[i], ((sum + 4) >> 3) as u8, line[i]);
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
fn wide_filter16<const LANES: usize>(
    original: &[Lines<LANES>; 16],
    lines: &mut [Lines<LANES>; 16],
    mask: &Lines<LANES>,
) {
    // The sum over the 15 samples around the current one, with p7 and q7
    // standing in for those past them.
    let mut sum = [0u16; LANES];
    for i in 0..LANES {
        sum[i] = u16::from(original[0][i]) * 7;
    }
    for line in &original[1..=8] {
        for i in 0..LANES {
            sum[i] += u16::from(line[i]);
        }
    }
    for k in 1..15 {
        let (next, last) = (&original[(k + 8).min(15)], &original[k.saturating_sub(7)]);
        for i in 0..LANES {
            let filtered = (sum[i] + u16::from(original[k][i]) + 8) >> 4;
            lines[k][i] = select(mask[i], filtered as u8, lines[k][i]);
            sum[i] = sum[i] + u16::from(next[i]) - u16::from(last[i]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::mode_info::{BlockInfo, BlockMvs};
    use super::super::picture::{Layout, ROW_SHIFT};
    use super::super::tables::{MAX_TXSIZE_LOOKUP, SUBSIZE_LOOKUP};
    use super::super::window::{FrameWriter, Window};
    use super::*;

    const BLOCK_16X16: u8 = 6;

    // The process of the spec as it is written, one sample along the edge
    // at a time, to compare against.

    /// The samples of a whole picture, without padding.
    #[derive(Clone)]
    struct Samples {
        planes: [Vec<u8>; 3],
        strides: [usize; 3],
    }

    /// The blocks of a picture: by row of superblocks, those of each tile
    /// column.
    type Modes = Vec<Vec<ModeRow>>;

    fn block_at(modes: &Modes, row: usize, col: usize) -> &BlockInfo {
        let part = modes[row / 8].iter().find(|part| part.cols().contains(&col));
        part.expect("a tile has the column").block(row, col)
    }

    impl FrameFilter {
        /// The superblock loop filter process (8.8.2).
        fn spec_superblock(&self, modes: &Modes, frame: &mut Samples, plane: usize, pass: usize, row: usize, col: usize) {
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
                    let info = block_at(modes, loop_row, loop_col);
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
                    let Limits { limit, blimit, thresh } = &self.limits[usize::from(lvl)];
                    let strength = Strength { limit: limit[0], blimit: blimit[0], thresh: thresh[0] };
                    sample_filter(samples, position, step, strength, filter_size);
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

    /// The squares of an edge with their levels and filter sizes, as `edge`
    /// takes them. `None` is one that is not filtered.
    fn filter_squares<const PASS: usize, const SQUARES: usize>(
        samples: &mut [u8],
        start: usize,
        stride: usize,
        sharpness: u8,
        squares: &[Option<(u8, u8)>],
    ) {
        let filter = FrameFilter::with_levels(8, 8, Default::default(), sharpness);
        let mut sizes = [0; 3];
        for (along, square) in squares.iter().enumerate() {
            if let Some((_, size)) = square {
                sizes[usize::from(*size)] |= 1 << along;
            }
        }
        let level = |along: usize| squares.get(along).copied().flatten().map_or(0, |(level, _)| usize::from(level));
        filter.edge::<PASS, SQUARES>(samples, start, stride, sizes, level);
    }

    /// Runs both passes on eight copies of a line, with the edge at sample 8.
    fn filter_line(line: &[u8], level: u8, filter_size: u8) -> Vec<u8> {
        let square = [Some((level, filter_size))];
        let mut rows: Vec<u8> = line.repeat(8);
        filter_squares::<0, 2>(&mut rows, 8, 16, 0, &square);
        // Two squares wide, as the filter takes them two at a time.
        let mut columns: Vec<u8> = line.iter().flat_map(|&sample| [sample; 16]).collect();
        filter_squares::<1, 2>(&mut columns, 8 * 16, 16, 0, &square);
        let filtered = rows[..16].to_vec();
        assert_eq!(rows, filtered.repeat(8));
        let turned: Vec<u8> =
            filtered.iter().zip(line).flat_map(|(&sample, &before)| [[sample; 8], [before; 8]].concat()).collect();
        assert_eq!(columns, turned);
        filtered
    }

    /// The eight squares of eight lines along one edge, each with its own level
    /// and filter size, and some of them not filtered.
    #[test]
    fn squares_along_an_edge_match_the_spec_process() {
        const LINES: usize = 64;
        let mut random = Random(0x1234_5678);
        // Lines whose filter changed nothing, or up to 1, 2, 3 or 7 samples
        // on one side.
        let mut reach_seen = [0u32; 8];
        for round in 0..1000 {
            let sharpness = random.below(8) as u8;
            let strengths: [Strength; 64] = std::array::from_fn(|lvl| strength(lvl as u8, sharpness));
            // Often the same level for all, as in most pictures.
            let (one_level, missing) = (random.below(64) as u8, random.below(4));
            let squares: [Option<(u8, u8)>; 8] = std::array::from_fn(|_| {
                let level = if round % 2 == 0 { one_level } else { random.below(64) as u8 };
                (random.below(4) >= missing).then(|| (level, random.below(3) as u8))
            });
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
            const STRIDE: usize = 80;
            let mut columns = [0u8; 16 * STRIDE];
            for (i, &sample) in rows.iter().enumerate() {
                columns[(i % 16) * STRIDE + i / 16] = sample;
            }
            let mut expected = rows;
            for line in 0..LINES {
                let Some((level, size)) = squares[line / 8] else { continue };
                sample_filter(&mut expected, line * 16 + 8, 1, strengths[usize::from(level)], size);
                let reach = (0..8).rev().find(|k| {
                    expected[line * 16 + 8 + k] != rows[line * 16 + 8 + k]
                        || expected[line * 16 + 7 - k] != rows[line * 16 + 7 - k]
                });
                reach_seen[reach.map_or(0, |k| k + 1)] += 1;
            }
            let mut turned = [0u8; 16 * STRIDE];
            for (i, &sample) in expected.iter().enumerate() {
                turned[(i % 16) * STRIDE + i / 16] = sample;
            }
            let before = (rows, columns);
            filter_squares::<0, 2>(&mut rows, 8, 16, sharpness, &squares);
            filter_squares::<1, 2>(&mut columns, 8 * STRIDE, STRIDE, sharpness, &squares);
            assert!(rows == expected && columns == turned, "two at a time, round {round}");
            (rows, columns) = before;
            filter_squares::<0, 4>(&mut rows, 8, 16, sharpness, &squares);
            filter_squares::<1, 4>(&mut columns, 8 * STRIDE, STRIDE, sharpness, &squares);
            assert!(rows == expected && columns == turned, "four at a time, round {round}");
        }
        for reach in [0, 1, 2, 3, 7] {
            assert!(reach_seen[reach] > 100, "{reach_seen:?}");
        }
    }

    /// Covers the square of `size` mode info positions at (`row`, `col`)
    /// with random blocks, as far as it is inside a picture of `within` rows
    /// and columns.
    fn random_blocks(
        modes: &mut ModeRow,
        random: &mut Random,
        within: (usize, usize),
        row: usize,
        col: usize,
        size: usize,
    ) {
        if row >= within.0 || col >= within.1 {
            return;
        }
        let half = size / 2;
        let partition = random.below(4) as usize;
        if partition == 3 && size > 1 {
            for (r, c) in [(0, 0), (0, half), (half, 0), (half, half)] {
                random_blocks(modes, random, within, row + r, col + c, half);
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
            if row + r >= within.0 || col + c >= within.1 {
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

    /// Pictures filtered row by row in the window, against the whole picture
    /// filtered at once.
    #[test]
    fn frames_match_the_spec_process() {
        let mut random = Random(0x0bad_cafe);
        // Whole superblocks, odd and even numbers of 8x8 columns and rows,
        // and a frame of one block.
        let sizes = [(128, 128), (200, 136), (136, 200), (208, 80), (72, 72), (80, 72), (8, 8), (16, 24), (136, 328)];
        for (width, height) in sizes {
            let (rows, cols) = (height as usize / 8, width as usize / 8);
            // Two tile columns where there is room for them.
            let tiles = if cols > 8 { vec![(0, 8), (8, cols)] } else { vec![(0, cols)] };
            let mut modes = Modes::new();
            for row in (0..rows).step_by(8) {
                let parts = tiles.iter().map(|&(start, end)| {
                    let mut part = ModeRow::default();
                    part.begin(row, start, (rows - row).min(8), end - start);
                    for col in (start..end).step_by(8) {
                        random_blocks(&mut part, &mut random, (rows, cols), row, col, 8);
                    }
                    part
                });
                modes.push(parts.collect());
            }
            let layout = Layout::new(width, height);
            let before = Samples {
                planes: std::array::from_fn(|plane| {
                    let (wide, high) = layout.plane_size(plane);
                    let sample = |i: usize| {
                        let noise = if random.below(20) == 0 { random.below(10) } else { random.below(2) };
                        (100 + (i as u32 / 8 * 7) % 9 + noise) as u8
                    };
                    (0..wide * high).map(sample).collect()
                }),
                strides: std::array::from_fn(|plane| layout.plane_size(plane).0),
            };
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
            let filter = FrameFilter::with_levels(rows, cols, lookup, loop_filter.sharpness);

            // The spec's way. An odd number of 8x8 columns or rows puts half of
            // the last chroma square off the screen, so it needs some room.
            let mut expected = Samples { planes: Default::default(), strides: layout.strides };
            for plane in 0..3 {
                let (wide, high) = layout.plane_size(plane);
                let stride = layout.strides[plane];
                expected.planes[plane] = vec![0; stride * (high + 64)];
                for y in 0..high {
                    expected.planes[plane][y * stride..][..wide].copy_from_slice(&before.planes[plane][y * wide..][..wide]);
                }
            }
            for row in (0..rows).step_by(8) {
                for col in (0..cols).step_by(8) {
                    for plane in 0..3 {
                        filter.spec_superblock(&modes, &mut expected, plane, 0, row, col);
                        filter.spec_superblock(&modes, &mut expected, plane, 1, row, col);
                    }
                }
            }

            // Our way.
            let mut window = Window::default();
            let mut writer = FrameWriter::new(layout);
            window.begin_picture(&layout, None);
            for (row, parts) in modes.iter().enumerate() {
                for (plane, shift) in ROW_SHIFT.into_iter().enumerate() {
                    let ((wide, high), stride) = (layout.plane_size(plane), layout.strides[plane]);
                    let first = row << shift;
                    // The line above is still the one from before the filter.
                    if row > 0 {
                        let line = &window.plane(plane)[(ABOVE - 1) * stride..][..wide];
                        assert_eq!(line, &before.planes[plane][(first - 1) * wide..][..wide], "plane {plane} row {row}");
                    }
                    for y in first..high.min(first + (1 << shift)) {
                        let line = &mut window.plane(plane)[(ABOVE + y - first) * stride..][..wide];
                        line.copy_from_slice(&before.planes[plane][y * wide..][..wide]);
                    }
                }
                window.filter(Some(&filter), parts.iter());
                writer.copy(&window);
                if row + 1 < modes.len() {
                    window.slide(&layout, None);
                }
            }
            let frame = writer.into_frame();
            for plane in 0..3 {
                let ((wide, high), stride) = (layout.plane_size(plane), layout.strides[plane]);
                let expected: Vec<u8> =
                    expected.planes[plane].chunks(stride).take(high).flat_map(|line| &line[..wide]).copied().collect();
                assert!(frame.planes[plane] == expected, "{width}x{height} plane {plane}");
                // A plane of one or two squares may have nothing to filter.
                assert!(width < 64 || expected != before.planes[plane]);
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
