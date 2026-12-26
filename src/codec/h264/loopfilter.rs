//! Deblocking of whole macroblock rows: the driver over [`super::deblock`]'s
//! primitives.
//!
//! The filter is *in loop*, which fixes when it may run. Reconstruction reads
//! unfiltered neighbours for intra prediction; motion compensation reads
//! filtered references. [`super::window`] says how a row can be filtered as
//! soon as it is reconstructed and still satisfy both.
//!
//! Edge order is not an implementation detail either. Macroblocks are filtered
//! in raster order, and within one macroblock every vertical edge is filtered
//! left to right before any horizontal edge is filtered top to bottom. Later
//! edges read samples earlier ones already modified, so any other order
//! produces different output — not merely a different rounding, but a
//! divergence that motion compensation then carries into every later picture.

use super::deblock::{
    boundary_strength, filter_chroma_edges, filter_luma_edge, Edge, EdgeBlock, EdgeKind, Thresholds,
};
use super::mb::chroma_qp;
use super::neighbour::MbAddr;
use super::slice::Deblocking;
use super::state::{MbInfo, MotionPieces, PictureState};
use super::window::Window;

/// What the filter needs from the slice a macroblock belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceFilter {
    /// A picture can mix slices that filter with slices that do not.
    pub control: Deblocking,
    /// `chroma_qp_index_offset` for Cb and Cr. Slices of one picture can use
    /// different picture parameter sets.
    pub chroma_qp_offset: [i32; 2],
}

/// Applies the in-loop deblocking filter to macroblock row `row`, which with
/// the row above it must be reconstructed and in the window.
///
/// `slices` is indexed by the slice id the decode loop used.
pub fn filter_row<const INTERLACED: bool>(
    window: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    slices: &[SliceFilter],
    row: usize,
) {
    let width = state.neighbours.width_mbs();
    // The thresholds inside a macroblock are mostly those of the one before.
    let mut last: Option<((SliceFilter, u8), [Thresholds; 3])> = None;
    for addr in row * width..(row + 1) * width {
        let Some(slice) = slice_filter(state, slices, addr) else {
            continue;
        };
        if !slice.control.enabled() {
            continue;
        }
        let qp = state.get(addr).qp;
        let own = match last {
            Some((key, thresholds)) if key == (slice, qp) => thresholds,
            _ => edge_thresholds([qp; 2], [slice.chroma_qp_offset; 2], slice.control),
        };
        last = Some(((slice, qp), own));
        filter_macroblock(window, state, slices, addr, slice, &own);
    }
}

/// The filter settings of the slice the macroblock at `addr` belongs to.
///
/// `None` for a macroblock no slice ever claimed, which happens when a picture
/// arrives with slices missing. Those samples are painted mid-grey by
/// [`Window::grey_unclaimed`] before the filter runs; leaving them unfiltered
/// is better than filtering them against a neighbour state that was never
/// written for this picture.
fn slice_filter<const INTERLACED: bool>(
    state: &PictureState<INTERLACED>,
    slices: &[SliceFilter],
    addr: MbAddr,
) -> Option<SliceFilter> {
    let slice = state.neighbours.slice_of(addr)?;
    slices.get(slice as usize).copied()
}

/// `own` holds the thresholds of every edge inside the macroblock.
fn filter_macroblock<const INTERLACED: bool>(
    window: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    slices: &[SliceFilter],
    addr: MbAddr,
    slice: SliceFilter,
    own: &[Thresholds; 3],
) {
    let SliceFilter {
        control,
        chroma_qp_offset,
    } = slice;
    let n = &state.neighbours;
    let cur = state.get(addr);
    let (mb_x, mb_y) = (n.mb_x(addr), n.mb_y(addr));

    // A macroblock edge is filtered only when the neighbour exists and was
    // claimed by a slice — an unclaimed hole has no usable MbInfo — and,
    // when `disable_deblocking_filter_idc` is 2, only when it belongs to this
    // same slice.
    let across = |neighbour: Option<MbAddr>| -> Option<MbAddr> {
        let neighbour = neighbour?;
        let ns = n.slice_of(neighbour)?;
        if control.crosses_slices() || Some(ns) == n.slice_of(addr) {
            Some(neighbour)
        } else {
            None
        }
    };
    let left = across((mb_x > 0).then(|| addr - 1));
    let above = across((mb_y > 0).then(|| addr - n.width_mbs()));

    let blocks = Blocks::new(cur);

    for (kind, outer) in [(EdgeKind::Vertical, left), (EdgeKind::Horizontal, above)] {
        if let Some(neighbour) = outer {
            let other = state.get(neighbour);
            let bs = outer_strengths::<INTERLACED>(&blocks, &Blocks::new(other), kind);
            // Each side's chroma quantiser comes from its own slice's
            // parameter set, spec 8.7.2.
            let other_offset = slice_filter(state, slices, neighbour)
                .map_or(chroma_qp_offset, |slice| slice.chroma_qp_offset);
            let t = if other.qp == cur.qp && other_offset == chroma_qp_offset {
                *own
            } else {
                edge_thresholds([cur.qp, other.qp], [chroma_qp_offset, other_offset], control)
            };
            filter_edge(window, kind, mb_x, mb_y, 0, bs, &t);
        }
        // Nothing inside can have a strength if it all moves as one piece and
        // has no coefficients.
        if blocks.motion == MotionPieces::Whole && blocks.coded == 0 && !cur.is_intra() {
            continue;
        }
        // With an 8x8 transform the odd edges do not exist for luma, and
        // chroma never has them.
        let step = if cur.transform_8x8 { 2 } else { 1 };
        for e in (step..4).step_by(step) {
            let bs = inner_strengths::<INTERLACED>(&blocks, kind, e);
            filter_edge(window, kind, mb_x, mb_y, e, bs, own);
        }
    }
}

/// Filters edge `e` of a macroblock in all three planes.
fn filter_edge<const INTERLACED: bool>(
    window: &mut Window<INTERLACED>,
    kind: EdgeKind,
    mb_x: usize,
    mb_y: usize,
    e: usize,
    bs: [u8; 4],
    t: &[Thresholds; 3],
) {
    if bs == [0; 4] {
        return;
    }
    // alpha or beta zero rejects every line; skip the edge walk entirely
    // rather than walking and rejecting per line.
    let filters = |t: &Thresholds| t.alpha > 0 && t.beta > 0;
    let (luma_y, chroma_y) = (window.line(0, mb_y * 16), window.line(1, mb_y * 8));
    let strides = window.strides;
    let [y_plane, u_plane, v_plane] = &mut window.planes;
    if filters(&t[0]) {
        let (x, y) = edge_origin(kind, mb_x * 16, luma_y, e * 4);
        let edge = Edge {
            kind,
            x,
            y,
            length: 16,
            bs: &bs,
        };
        filter_luma_edge(y_plane, strides[0], &edge, &t[0]);
    }
    // 4:2:0 chroma always uses the 4x4 transform, and its two edges line up
    // with luma edges 0 and 2.
    if e.is_multiple_of(2) && (filters(&t[1]) || filters(&t[2])) {
        let (x, y) = edge_origin(kind, mb_x * 8, chroma_y, e * 2);
        let edge = Edge {
            kind,
            x,
            y,
            length: 8,
            bs: &bs,
        };
        filter_chroma_edges([u_plane, v_plane], strides[1], &edge, [&t[1], &t[2]]);
    }
}

/// The luma, Cb and Cr thresholds of an edge between macroblocks with these
/// quantisers and chroma quantiser offsets.
fn edge_thresholds(qp: [u8; 2], offsets: [[i32; 2]; 2], control: Deblocking) -> [Thresholds; 3] {
    let at = |[p, q]: [u8; 2]| {
        Thresholds::new(average_qp(p, q), control.alpha_offset, control.beta_offset)
    };
    let chroma = |comp: usize| at([0, 1].map(|side| chroma_qp(qp[side], offsets[side][comp])));
    [at(qp), chroma(0), chroma(1)]
}

/// Spec 8.7.2.2: the filter works from the mean of the two quantisers, rounded
/// up, so a coarsely quantised neighbour widens the filter on both sides.
fn average_qp(p: u8, q: u8) -> i32 {
    (i32::from(p) + i32::from(q) + 1) >> 1
}

/// Sample origin of the `q` side of edge `e` within a macroblock.
fn edge_origin(kind: EdgeKind, mb_x: usize, mb_y: usize, offset: usize) -> (usize, usize) {
    match kind {
        EdgeKind::Vertical => (mb_x + offset, mb_y),
        EdgeKind::Horizontal => (mb_x, mb_y + offset),
    }
}

/// What the strengths of a macroblock's edges depend on.
struct Blocks<'a> {
    info: &'a MbInfo,
    /// Which 4x4 blocks have coefficients, one bit each in raster order.
    coded: u16,
    motion: MotionPieces,
}

impl<'a> Blocks<'a> {
    fn new(info: &'a MbInfo) -> Self {
        // The scan goes through each quarter in turn, so raster order swaps
        // the second pair of every eight blocks with the third.
        let scan = info.cbf_luma;
        let coded = scan & 0xc3c3 | (scan & 0x0c0c) << 2 | (scan & 0x3030) >> 2;
        debug_assert!([MotionPieces::Blocks, info.motion_pieces()].contains(&info.pieces));
        Self { info, coded, motion: info.pieces }
    }

    /// Whether the four blocks along edge line `line` (0 to 3) have
    /// coefficients, one bit each.
    fn coded_along(&self, kind: EdgeKind, line: usize) -> u16 {
        match kind {
            EdgeKind::Horizontal => self.coded >> (line * 4) & 0xf,
            EdgeKind::Vertical => {
                let column = self.coded >> line & 0x1111;
                (column | column >> 3 | column >> 6 | column >> 9) & 0xf
            }
        }
    }
}

/// The 4x4 block at row `y` and column `x` of a macroblock's blocks.
const BLOCK_AT: [[u8; 4]; 4] = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]];

/// The 4x4 block in place `group` along edge line `line` (0 to 3), counted
/// across the edge direction.
fn block_beside(kind: EdgeKind, line: usize, group: usize) -> u8 {
    match kind {
        EdgeKind::Vertical => BLOCK_AT[group][line],
        EdgeKind::Horizontal => BLOCK_AT[line][group],
    }
}

/// Strengths of inner edge `e`.
///
/// Strength is derived from luma block state even for the chroma edges, which
/// is why it is computed once per edge and shared: chroma has no coded block
/// pattern or motion of its own.
fn inner_strengths<const INTERLACED: bool>(cur: &Blocks, kind: EdgeKind, e: usize) -> [u8; 4] {
    if cur.info.is_intra() {
        return [3; 4];
    }
    let pieces = match cur.motion {
        // Both sides are the same piece.
        MotionPieces::Whole => 0,
        MotionPieces::Quarters if e != 2 => 0,
        MotionPieces::Quarters => 2,
        MotionPieces::Blocks => 4,
    };
    strengths::<INTERLACED>((cur, e - 1), (cur, e), kind, pieces)
}

/// Strengths of the edge between a macroblock and the one before it, `p`.
fn outer_strengths<const INTERLACED: bool>(
    cur: &Blocks,
    p: &Blocks,
    kind: EdgeKind,
) -> [u8; 4] {
    if cur.info.is_intra() || p.info.is_intra() {
        // The lines of a field lie too far apart for the strong filter to
        // reach across an edge between them.
        let gentle = INTERLACED && kind == EdgeKind::Horizontal && cur.info.field;
        return [if gentle { 3 } else { 4 }; 4];
    }
    let pieces = match (cur.motion, p.motion) {
        (MotionPieces::Whole, MotionPieces::Whole) => 1,
        (MotionPieces::Blocks, _) | (_, MotionPieces::Blocks) => 4,
        _ => 2,
    };
    strengths::<INTERLACED>((p, 3), (cur, 0), kind, pieces)
}

/// Strengths between two lines of inter blocks: 2 beside a block that has
/// coefficients, and otherwise what the motion on both sides gives. That is
/// compared once for each of `pieces` equal parts of the edge, or taken to be
/// the same if that is 0.
fn strengths<const INTERLACED: bool>(
    p: (&Blocks, usize),
    q: (&Blocks, usize),
    kind: EdgeKind,
    pieces: usize,
) -> [u8; 4] {
    let coded = p.0.coded_along(kind, p.1) | q.0.coded_along(kind, q.1);
    let coded = &CODED_STRENGTHS[usize::from(coded)];
    if pieces == 0 {
        return *coded;
    }
    // Groups of lines per piece, as a power of two.
    let shift = match pieces {
        1 => 2,
        2 => 1,
        _ => 0,
    };
    let mut parts = [0; 4];
    for (piece, part) in parts.iter_mut().enumerate().take(pieces) {
        let place = |line| block_beside(kind, line, piece << shift);
        let (a, b) = (place(p.1), place(q.1));
        // Blocks that move alike have no seam. That is the most common case.
        let alike = |list: usize| {
            p.0.info.mv[list][usize::from(a)] == q.0.info.mv[list][usize::from(b)]
                && p.0.info.ref_pic_of_block(list, a) == q.0.info.ref_pic_of_block(list, b)
        };
        if alike(0) && alike(1) {
            continue;
        }
        // `CODED_STRENGTHS` has the coefficients' part.
        let block = |info, blk| EdgeBlock { has_coeffs: false, ..edge_block::<INTERLACED>(info, blk) };
        // Whether it is a macroblock edge matters to intra blocks only.
        *part = boundary_strength(block(p.0.info, a), block(q.0.info, b), false);
    }
    let mut bs = match pieces {
        1 => [parts[0]; 4],
        2 => [parts[0], parts[0], parts[1], parts[1]],
        _ => parts,
    };
    for (strength, coded) in bs.iter_mut().zip(coded) {
        *strength = (*strength).max(*coded);
    }
    bs
}

/// Strength 2 for each group whose bit is set.
const CODED_STRENGTHS: [[u8; 4]; 16] = {
    let mut table = [[0; 4]; 16];
    let mut at = 0;
    while at < 64 {
        table[at / 4][at % 4] = 2 * ((at / 4) >> (at % 4) & 1) as u8;
        at += 1;
    }
    table
};

fn edge_block<const INTERLACED: bool>(info: &MbInfo, blk: u8) -> EdgeBlock {
    // Vectors are compared in samples of the frame, and a line of a field is
    // two of those.
    let lines = if INTERLACED && info.field { 2 } else { 1 };
    let mv = |list: usize| {
        let [x, y] = info.mv[list][usize::from(blk)].map(i32::from);
        (x, lines * y)
    };
    EdgeBlock {
        intra: info.is_intra(),
        has_coeffs: info.luma_cbf(blk),
        mv: [mv(0), mv(1)],
        ref_pic: [
            info.ref_pic_of_block(0, blk),
            info.ref_pic_of_block(1, blk),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::super::mb::{MbType, Partitioning};
    use super::super::neighbour::luma_4x4_index;
    use super::*;

    #[test]
    fn blocks_are_where_the_scan_puts_them() {
        for (y, row) in BLOCK_AT.iter().enumerate() {
            for (x, &block) in row.iter().enumerate() {
                assert_eq!(block, luma_4x4_index(x * 4, y * 4), "({x}, {y})");
            }
        }
    }

    /// Whatever pieces a macroblock moves in, the strengths must be those of
    /// comparing every pair of blocks.
    #[test]
    fn strengths_match_comparing_every_pair_of_blocks() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) % n
        };
        let whole = MbType::Inter(Partitioning::P16x16);
        let mut infos = vec![MbInfo::new(MbType::IntraNxN, 30), MbInfo::new(whole, 30)];
        for round in 0..300 {
            let mut info = MbInfo::new(whole, 30);
            // Few coefficients and close vectors, so that both decide.
            info.cbf_luma = (next(1 << 16) & next(1 << 16) & next(1 << 16)) as u16;
            let size = [16, 8, 4][round % 3];
            for list in 0..2 {
                for (x, y) in (0..256).step_by(size).map(|at| (at % 16, at / 16)) {
                    if y % size == 0 {
                        let mv = [next(6) as i16, next(6) as i16];
                        info.fill_motion(list, x, y, size, size, mv);
                    }
                }
                let refs = [next(4), next(4), next(4), next(4)].map(|index| index as i8 - 1);
                info.ref_idx[list] = if size == 16 { [refs[0]; 4] } else { refs };
                // Two indices can name the same picture.
                info.ref_pic[list] = info.ref_idx[list].map(|index| index.min(1));
            }
            info.pieces = info.motion_pieces();
            infos.push(info);
        }
        let slow = |p: (&MbInfo, usize), q: (&MbInfo, usize), kind, outer| -> [u8; 4] {
            std::array::from_fn(|group| {
                let block = |(info, line)| edge_block::<false>(info, block_beside(kind, line, group));
                boundary_strength(block(p), block(q), outer)
            })
        };
        let mut seen = [0; 3];
        for (before, info) in infos.iter().zip(&infos[1..]) {
            let (p, q) = (Blocks::new(before), Blocks::new(info));
            seen[q.motion as usize] += 1;
            for kind in [EdgeKind::Vertical, EdgeKind::Horizontal] {
                let want = slow((before, 3), (info, 0), kind, true);
                assert_eq!(outer_strengths::<false>(&q, &p, kind), want, "{kind:?} {before:?} {info:?}");
                for e in 1..4 {
                    let want = slow((before, e - 1), (before, e), kind, false);
                    assert_eq!(inner_strengths::<false>(&p, kind, e), want, "{kind:?} edge {e} {before:?}");
                }
            }
        }
        assert!(seen.iter().all(|&n| n > 50), "pieces seen: {seen:?}");
    }

    /// Lines of a field are twice as far apart. So the strong filter does not
    /// reach over the edge between two rows, and a vector that differs by half
    /// a line is off by a whole line of the frame.
    #[test]
    fn edges_between_field_macroblocks_are_filtered_more_gently() {
        use EdgeKind::{Horizontal, Vertical};
        for field in [false, true] {
            let mut intra = MbInfo::new(MbType::IntraNxN, 30);
            let mut still = MbInfo::new(MbType::Inter(Partitioning::P16x16), 30);
            (intra.field, still.field) = (field, field);
            let mut moved = still;
            moved.fill_motion(0, 0, 0, 16, 16, [0, 2]);
            let outer = |p: &MbInfo, q: &MbInfo, kind| {
                outer_strengths::<true>(&Blocks::new(q), &Blocks::new(p), kind)
            };
            let across_rows = if field { 3 } else { 4 };
            assert_eq!(outer(&still, &intra, Horizontal), [across_rows; 4], "{field}");
            assert_eq!(outer(&intra, &still, Horizontal), [across_rows; 4], "{field}");
            assert_eq!(outer(&still, &intra, Vertical), [4; 4], "{field}");
            for kind in [Horizontal, Vertical] {
                assert_eq!(outer(&still, &moved, kind), [u8::from(field); 4], "{field} {kind:?}");
            }
            // Sideways nothing changes.
            moved.fill_motion(0, 0, 0, 16, 16, [2, 0]);
            assert_eq!(outer(&still, &moved, Vertical), [0; 4], "{field}");
        }
    }

    /// One block that moves differently, or uses another picture, must not be
    /// taken for part of a larger piece.
    #[test]
    fn uneven_motion_is_not_one_piece() {
        let still = MbInfo::new(MbType::Inter(Partitioning::P16x16), 30);
        assert_eq!(still.motion_pieces(), MotionPieces::Whole);
        for block in 1..16 {
            for list in 0..2 {
                let mut moved = still;
                moved.mv[list][block] = [0, 4];
                assert_eq!(moved.motion_pieces(), MotionPieces::Blocks);
            }
        }
        for quarter in 0..4 {
            let mut other = still;
            other.ref_idx[0][quarter] = 1;
            assert_eq!(other.motion_pieces(), MotionPieces::Quarters);
            let mut other = still;
            other.mv[1][quarter * 4..][..4].fill([4, 0]);
            assert_eq!(other.motion_pieces(), MotionPieces::Quarters);
        }
    }

    /// Slices of one picture can use picture parameter sets with different
    /// chroma quantiser offsets. Between two of them, the filter averages the
    /// chroma quantiser each side gets with its own offset (8.7.2.2).
    #[test]
    fn each_side_of_an_edge_uses_its_own_chroma_offset() {
        const QP: u8 = 30;
        let control = Deblocking {
            disable_idc: 0,
            alpha_offset: 0,
            beta_offset: 0,
        };
        let offsets = [[0, 0], [12, 0]];
        let slices = offsets.map(|chroma_qp_offset| SliceFilter { control, chroma_qp_offset });
        // The largest step an edge between these quantisers still filters.
        let alpha = |p: i32, q: i32| {
            let average = average_qp(chroma_qp(QP, p), chroma_qp(QP, q));
            Thresholds::new(average, 0, 0).alpha
        };
        assert!(alpha(0, 0) < alpha(0, 12) && alpha(0, 12) < alpha(12, 12));
        // A step of 1 is lost in the filter's rounding.
        for step in 2..80u8 {
            let mut window = Window::whole(2, 1);
            let mut state = PictureState::new(2, 1);
            for (addr, sample) in [(0, 100), (1, 100 + step)] {
                state.put(addr, addr as u32, MbInfo::new(MbType::IntraNxN, QP));
                for plane in 0..3 {
                    let size = if plane == 0 { 16 } else { 8 };
                    for y in 0..size {
                        let at = window.at(plane, addr * size, y);
                        window.planes[plane][at..][..size].fill(sample);
                    }
                }
            }
            filter_row(&mut window, &state, &slices, 0);
            for (plane, limit) in [(1, alpha(0, 12)), (2, alpha(0, 0))] {
                let beside = window.planes[plane][window.at(plane, 7, 4)];
                let filtered = beside != 100;
                assert_eq!(filtered, i32::from(step) < limit, "step {step}, plane {plane}");
            }
        }
    }

    /// Neighbouring macroblocks with the same quantiser can belong to slices
    /// with other filter offsets or another chroma quantiser offset.
    #[test]
    fn edges_inside_a_macroblock_use_the_settings_of_its_own_slice() {
        const QP: u8 = 26;
        let filter = |alpha_offset, chroma| SliceFilter {
            control: Deblocking {
                disable_idc: 0,
                alpha_offset,
                beta_offset: 0,
            },
            chroma_qp_offset: [chroma; 2],
        };
        let slices = [filter(0, 0), filter(6, 0), filter(0, 6)];
        let limits = slices.map(|slice| {
            let alpha = |qp| Thresholds::new(i32::from(qp), slice.control.alpha_offset, 0).alpha;
            [alpha(QP), alpha(chroma_qp(QP, slice.chroma_qp_offset[0]))]
        });
        assert!(limits[0][0] < limits[1][0] && limits[0][1] < limits[2][1]);
        let order = [0, 1, 0, 2, 1, 2];
        // Steps the filter's rounding does not lose.
        for step in 4..40u8 {
            let mut window = Window::whole(order.len(), 1);
            let mut state = PictureState::new(order.len(), 1);
            for (addr, slice) in order.into_iter().enumerate() {
                state.put(addr, slice, MbInfo::new(MbType::IntraNxN, QP));
            }
            // The step is in the middle of each macroblock.
            for plane in 0..3 {
                let size = if plane == 0 { 16 } else { 8 };
                for y in 0..size {
                    let at = window.at(plane, 0, y);
                    for mb in window.planes[plane][at..][..order.len() * size].chunks_mut(size) {
                        mb[..size / 2].fill(100);
                        mb[size / 2..].fill(100 + step);
                    }
                }
            }
            filter_row(&mut window, &state, &slices, 0);
            for (addr, slice) in order.into_iter().enumerate() {
                for plane in 0..3 {
                    let size = if plane == 0 { 16 } else { 8 };
                    let beside = window.planes[plane][window.at(plane, addr * size + size / 2 - 1, 4)];
                    let limit = limits[slice as usize][plane.min(1)];
                    let filtered = beside != 100;
                    assert_eq!(filtered, i32::from(step) < limit, "{step} at {addr}, plane {plane}");
                }
            }
        }
    }
}
