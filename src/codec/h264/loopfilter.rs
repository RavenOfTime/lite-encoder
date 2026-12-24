//! Picture-level deblocking: the driver over [`super::deblock`]'s primitives.
//!
//! The filter is *in loop*, which fixes when it may run. Reconstruction reads
//! unfiltered neighbours for intra prediction, so nothing here may touch a
//! sample until the whole picture is reconstructed; motion compensation reads
//! filtered references, so every sample must be touched before the picture
//! enters the DPB. Between those two points is the only correct moment, and
//! [`super::picture_decode::PictureDecoder::finish`] is where it is.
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
use super::picture::Picture;
use super::slice::Deblocking;
use super::state::{MbInfo, PictureState};

/// Everything the filter needs that is not per-macroblock.
pub struct FilterParams<'a> {
    /// Deblocking control per slice, indexed by the slice id the decode loop
    /// used. A picture can mix slices that filter with slices that do not.
    pub slices: &'a [Deblocking],
    /// `chroma_qp_index_offset` for Cb and Cr.
    pub chroma_qp_offset: [i32; 2],
}

/// Applies the in-loop deblocking filter to a fully reconstructed picture.
pub fn filter_picture(picture: &mut Picture, state: &PictureState, params: &FilterParams<'_>) {
    for addr in 0..state.neighbours.len() {
        let Some(control) = slice_control(state, params, addr) else {
            continue;
        };
        if !control.enabled() {
            continue;
        }
        filter_macroblock(picture, state, params, addr, control);
    }
}

/// The deblocking control governing the macroblock at `addr`.
///
/// `None` for a macroblock no slice ever claimed, which happens when a picture
/// arrives with slices missing. Those samples are painted mid-grey by
/// [`super::picture::Picture::grey_uncovered`] before the filter runs; leaving
/// them unfiltered is better than filtering them against a neighbour state
/// that was never written for this picture.
fn slice_control(
    state: &PictureState,
    params: &FilterParams<'_>,
    addr: MbAddr,
) -> Option<Deblocking> {
    let slice = state.neighbours.slice_of(addr)?;
    params.slices.get(slice as usize).copied()
}

fn filter_macroblock(
    picture: &mut Picture,
    state: &PictureState,
    params: &FilterParams<'_>,
    addr: MbAddr,
    control: Deblocking,
) {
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

    let inside = inner_edges(cur);
    // The thresholds of every inner edge of the macroblock.
    let own = edge_thresholds(cur.qp, cur.qp, params, control);

    for (kind, outer) in [(EdgeKind::Vertical, left), (EdgeKind::Horizontal, above)] {
        if let Some(other) = outer {
            let other = state.get(other);
            let bs = outer_strengths(cur, other, kind);
            let t = if other.qp == cur.qp {
                own
            } else {
                edge_thresholds(cur.qp, other.qp, params, control)
            };
            filter_edge(picture, kind, mb_x, mb_y, 0, bs, &t);
        }
        // With an 8x8 transform the odd edges do not exist for luma, and
        // chroma never has them.
        let step = if cur.transform_8x8 { 2 } else { 1 };
        for e in (step..4).step_by(step) {
            let bs = match inside {
                Inner::Same(strength) => [strength; 4],
                Inner::Coded(coded) => coded_strengths(coded, kind, e),
                Inner::Varies => inner_strengths(cur, kind, e),
            };
            filter_edge(picture, kind, mb_x, mb_y, e, bs, &own);
        }
    }
}

/// Filters edge `e` of a macroblock in all three planes.
fn filter_edge(
    picture: &mut Picture,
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
    let [y_plane, u_plane, v_plane] = &mut picture.planes;
    if filters(&t[0]) {
        let (x, y) = edge_origin(kind, mb_x * 16, mb_y * 16, e * 4);
        let edge = Edge {
            kind,
            x,
            y,
            length: 16,
            bs: &bs,
        };
        filter_luma_edge(y_plane, picture.strides[0], &edge, &t[0]);
    }
    // 4:2:0 chroma always uses the 4x4 transform, and its two edges line up
    // with luma edges 0 and 2.
    if e.is_multiple_of(2) && (filters(&t[1]) || filters(&t[2])) {
        let (x, y) = edge_origin(kind, mb_x * 8, mb_y * 8, e * 2);
        let edge = Edge {
            kind,
            x,
            y,
            length: 8,
            bs: &bs,
        };
        filter_chroma_edges([u_plane, v_plane], picture.strides[1], &edge, [&t[1], &t[2]]);
    }
}

/// The luma, Cb and Cr thresholds of an edge between macroblocks quantised at
/// `p` and `q`.
fn edge_thresholds(
    p: u8,
    q: u8,
    params: &FilterParams<'_>,
    control: Deblocking,
) -> [Thresholds; 3] {
    let at = |p, q| Thresholds::new(average_qp(p, q), control.alpha_offset, control.beta_offset);
    let chroma = params
        .chroma_qp_offset
        .map(|offset| at(chroma_qp(p, offset), chroma_qp(q, offset)));
    [at(p, q), chroma[0], chroma[1]]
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

/// What decides the strengths of a macroblock's inner edges.
///
/// Most macroblocks move as one piece or are intra, and then the answer is
/// known without comparing any vectors.
#[derive(Clone, Copy)]
enum Inner {
    /// The same strength everywhere.
    Same(u8),
    /// One motion for the whole macroblock: only coefficients matter. One bit
    /// per 4x4 block in raster order.
    Coded(u16),
    /// Blocks have to be compared one by one.
    Varies,
}

fn inner_edges(cur: &MbInfo) -> Inner {
    if cur.is_intra() {
        return Inner::Same(3);
    }
    if !(cur.moves_as_one() && cur.ref_pic.iter().all(|list| *list == [list[0]; 4])) {
        return Inner::Varies;
    }
    if cur.cbf_luma == 0 {
        return Inner::Same(0);
    }
    let mut raster = 0;
    for (position, &blk) in BLOCK_AT.as_flattened().iter().enumerate() {
        raster |= (cur.cbf_luma >> blk & 1) << position;
    }
    Inner::Coded(raster)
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

/// Strengths of inner edge `e` when only the coefficients matter: 2 beside a
/// block that has some.
fn coded_strengths(raster: u16, kind: EdgeKind, e: usize) -> [u8; 4] {
    std::array::from_fn(|group| {
        let coded = |line: usize| match kind {
            EdgeKind::Vertical => raster >> (group * 4 + line) & 1,
            EdgeKind::Horizontal => raster >> (line * 4 + group) & 1,
        };
        2 * (coded(e - 1) | coded(e)) as u8
    })
}

/// Strengths of inner edge `e`, comparing the blocks on both sides.
///
/// Strength is derived from luma block state even for the chroma edges, which
/// is why it is computed once per edge and shared: chroma has no coded block
/// pattern or motion of its own.
fn inner_strengths(cur: &MbInfo, kind: EdgeKind, e: usize) -> [u8; 4] {
    std::array::from_fn(|group| {
        let p = edge_block(cur, block_beside(kind, e - 1, group));
        let q = edge_block(cur, block_beside(kind, e, group));
        boundary_strength(p, q, false)
    })
}

/// Strengths of the edge between a macroblock and the one before it, `p`.
fn outer_strengths(cur: &MbInfo, p: &MbInfo, kind: EdgeKind) -> [u8; 4] {
    if cur.is_intra() || p.is_intra() {
        return [4; 4];
    }
    std::array::from_fn(|group| {
        let p = edge_block(p, block_beside(kind, 3, group));
        let q = edge_block(cur, block_beside(kind, 0, group));
        boundary_strength(p, q, true)
    })
}

fn edge_block(info: &MbInfo, blk: u8) -> EdgeBlock {
    EdgeBlock {
        intra: info.is_intra(),
        has_coeffs: info.luma_cbf(blk),
        mv: [
            (
                i32::from(info.mv[0][blk as usize][0]),
                i32::from(info.mv[0][blk as usize][1]),
            ),
            (
                i32::from(info.mv[1][blk as usize][0]),
                i32::from(info.mv[1][blk as usize][1]),
            ),
        ],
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

    /// The shortcuts for whole macroblocks must give what comparing every
    /// pair of blocks gives.
    #[test]
    fn inner_strength_shortcuts_match_comparing_every_block() {
        let whole = MbType::Inter(Partitioning::P16x16);
        let mut infos = vec![MbInfo::new(MbType::IntraNxN, 30), MbInfo::new(whole, 30)];
        for coded in [0x0001, 0x8000, 0x0f00, 0x9021, 0xffff] {
            let mut info = MbInfo::new(whole, 30);
            info.cbf_luma = coded;
            info.fill_motion(0, 0, 0, 16, 16, [9, -7]);
            infos.push(info);
        }
        for info in &infos {
            let quick = inner_edges(info);
            for kind in [EdgeKind::Vertical, EdgeKind::Horizontal] {
                for e in 1..4 {
                    let got = match quick {
                        Inner::Same(strength) => [strength; 4],
                        Inner::Coded(coded) => coded_strengths(coded, kind, e),
                        Inner::Varies => panic!("{:?} has a shortcut", info.mb_type),
                    };
                    assert_eq!(got, inner_strengths(info, kind, e), "{kind:?} edge {e} {info:?}");
                }
            }
        }
    }

    /// One block that moves differently, or uses another picture, rules the
    /// shortcuts out.
    #[test]
    fn uneven_motion_takes_no_shortcut() {
        let mut moved = MbInfo::new(MbType::Inter(Partitioning::P16x16), 30);
        moved.mv[0][15] = [0, 4];
        assert!(matches!(inner_edges(&moved), Inner::Varies));
        assert_eq!(inner_strengths(&moved, EdgeKind::Vertical, 3), [0, 0, 0, 1]);

        let mut other = MbInfo::new(MbType::Inter(Partitioning::P16x16), 30);
        other.ref_pic[0][3] = 1;
        assert!(matches!(inner_edges(&other), Inner::Varies));
    }
}
