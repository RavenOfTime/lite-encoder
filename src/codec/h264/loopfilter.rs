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

use std::sync::Arc;

use super::deblock::{
    filter_chroma_edges, filter_luma_edge, Edge, EdgeKind, Thresholds,
};
use super::mb::chroma_qp;
use super::neighbour::MbAddr;
use super::slice::Deblocking;
use super::state::{MbInfo, MotionPieces, PictureState};
use super::two_edges::{self, Limits, Strengths};
use super::window::Window;

/// What the filter needs from the slice a macroblock belongs to.
#[derive(Debug, Clone)]
pub struct SliceFilter {
    /// A picture can mix slices that filter with slices that do not.
    pub(super) control: Deblocking,
    /// `chroma_qp_index_offset` for Cb and Cr. Slices of one picture can use
    /// different picture parameter sets.
    pub(super) chroma_qp_offset: [i32; 2],
    table: Arc<LimitTable>,
}

/// What [`SliceFilter`] works out once instead of for every edge.
#[derive(Debug)]
struct LimitTable {
    /// By the mean quantiser of both sides, for the strengths 1 and 2 and then
    /// for strength 3 alone.
    limits: [[Limits; 2]; 52],
    /// The Cb and Cr quantisers of a macroblock by its luma quantiser.
    chroma_qp: [[u8; 2]; 52],
}

impl SliceFilter {
    pub fn new(control: Deblocking, chroma_qp_offset: [i32; 2]) -> Self {
        let limits = |qp: usize| {
            let t = Thresholds::new(qp as i32, control.alpha_offset, control.beta_offset);
            [[1, 2], [3, 3]].map(|strengths| t.limits(strengths))
        };
        let table = LimitTable {
            limits: std::array::from_fn(limits),
            chroma_qp: std::array::from_fn(|qp| {
                chroma_qp_offset.map(|offset| chroma_qp(qp as u8, offset))
            }),
        };
        Self { control, chroma_qp_offset, table: Arc::new(table) }
    }

    /// The filters of the slices with these settings. Slices mostly share them,
    /// and then they share the tables.
    pub fn of_slices(slices: impl Iterator<Item = (Deblocking, [i32; 2])>) -> Vec<Self> {
        let mut filters: Vec<Self> = Vec::with_capacity(slices.size_hint().0);
        for (control, chroma_qp_offset) in slices {
            let filter = match filters.last() {
                Some(last) if last.has(control, chroma_qp_offset) => last.clone(),
                _ => Self::new(control, chroma_qp_offset),
            };
            filters.push(filter);
        }
        filters
    }

    fn has(&self, control: Deblocking, chroma_qp_offset: [i32; 2]) -> bool {
        self.control == control && self.chroma_qp_offset == chroma_qp_offset
    }

    /// The limits of an edge inside this slice or at its border. `before` has
    /// the quantiser of the macroblock before the edge and the filter of its
    /// slice, and `qp` is that of the one behind the edge.
    #[inline(always)]
    fn limits(&self, before: (u8, &Self), qp: u8, intra: bool) -> EdgeLimits<'_> {
        // Spec 8.7.2.2: the filter works from the mean of the two quantisers,
        // rounded up, so a coarsely quantised neighbour widens the filter on
        // both sides. For chroma each side's quantiser comes from its own
        // slice's parameter set.
        let of = |p: u8, q: u8| {
            let mean = usize::from((p + q + 1) >> 1);
            &self.table.limits[mean.min(51)][usize::from(intra)]
        };
        let (p, q) = (before.1.chroma_qp(before.0), self.chroma_qp(qp));
        let (cb, cr) = (of(p[0], q[0]), of(p[1], q[1]));
        EdgeLimits { luma: of(before.0, qp), chroma: cb.and_cr(cr) }
    }

    #[inline(always)]
    fn chroma_qp(&self, qp: u8) -> [u8; 2] {
        self.table.chroma_qp[usize::from(qp).min(51)]
    }
}

/// The limits of an edge in all planes.
#[derive(Clone, Copy)]
struct EdgeLimits<'a> {
    luma: &'a Limits,
    chroma: Limits,
}

/// Applies the in-loop deblocking filter to macroblock row `row`, which with
/// the row above it must be reconstructed and in the window. In a frame of
/// macroblock pairs that goes for the row of pairs that starts with `row`.
///
/// `slices` is indexed by the slice id the decode loop used.
pub fn filter_row<const INTERLACED: bool>(
    window: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    slices: &[SliceFilter],
    row: usize,
) {
    for_each_filtered(state, slices, row, |addr, slice| {
        if state.neighbours.in_pairs() {
            let mut edges = CommonEdges { window: &mut *window, state, slices, addr, slice };
            filter_in_pairs(&mut edges, state, addr, slice.control);
        } else {
            filter_macroblock(window, state, slices, addr, slice);
        }
    });
}

/// Calls `filter` with every macroblock of a row, or a row of pairs, that is
/// filtered at all, and with the settings of its slice.
#[inline(always)]
pub(super) fn for_each_filtered<'a, const INTERLACED: bool>(
    state: &PictureState<INTERLACED>,
    slices: &'a [SliceFilter],
    row: usize,
    mut filter: impl FnMut(MbAddr, &'a SliceFilter),
) {
    let width = state.neighbours.width_mbs();
    let in_pairs = state.neighbours.in_pairs();
    for at in 0..if in_pairs { 2 * width } else { width } {
        // Pair by pair, the upper macroblock of each first.
        let addr = row * width + if in_pairs { at / 2 + at % 2 * width } else { at };
        if let Some(slice) = slice_filter(state, slices, addr) {
            if slice.control.enabled() {
                filter(addr, slice);
            }
        }
    }
}

/// The filter settings of the slice the macroblock at `addr` belongs to.
///
/// `None` for a macroblock no slice ever claimed, which happens when a picture
/// arrives with slices missing. Those samples are painted mid-grey by
/// [`Window::grey_unclaimed`] before the filter runs; leaving them unfiltered
/// is better than filtering them against a neighbour state that was never
/// written for this picture.
#[inline(always)]
pub(super) fn slice_filter<'a, const INTERLACED: bool>(
    state: &PictureState<INTERLACED>,
    slices: &'a [SliceFilter],
    addr: MbAddr,
) -> Option<&'a SliceFilter> {
    let slice = state.neighbours.slice_of(addr)?;
    slices.get(slice as usize)
}

fn filter_macroblock<const INTERLACED: bool>(
    window: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    slices: &[SliceFilter],
    addr: MbAddr,
    slice: &SliceFilter,
) {
    let n = &state.neighbours;
    let (mb_x, mb_y) = (n.mb_x(addr), n.mb_y(addr));
    let across = |neighbour: Option<MbAddr>| {
        neighbour.filter(|&neighbour| crosses(state, slice.control, addr, neighbour))
    };
    let left = across((mb_x > 0).then(|| addr - 1));
    let above = across((mb_y > 0).then(|| addr - n.width_mbs()));

    let cur = state.get(addr);
    let blocks = Blocks::new(cur);
    let strengths = |kind, outer: Option<MbAddr>| {
        let mut strengths = inner_strengths::<INTERLACED>(&blocks, kind);
        if let Some(neighbour) = outer {
            let other = Blocks::new(state.get(neighbour));
            strengths.add(outer_strengths::<INTERLACED>(&blocks, &other, kind));
        }
        strengths
    };
    let edges = [
        (EdgeKind::Vertical, left, strengths(EdgeKind::Vertical, left)),
        (EdgeKind::Horizontal, above, strengths(EdgeKind::Horizontal, above)),
    ];
    if edges.iter().all(|(_, _, strengths)| strengths.are_zero()) {
        return;
    }

    let own = slice.limits((cur.qp, slice), cur.qp, cur.is_intra());
    let place = Place {
        luma: window.at(0, mb_x * 16, mb_y * 16),
        chroma: window.at(1, mb_x * 8, mb_y * 8),
        strides: [window.strides[0], window.strides[1]],
    };
    for (kind, outer, strengths) in edges {
        if strengths.are_zero() {
            continue;
        }
        let mut limits = [own; 2];
        if let Some(neighbour) = outer {
            let other = state.get(neighbour);
            let other_slice = slice_filter(state, slices, neighbour).unwrap_or(slice);
            let intra = cur.is_intra() || other.is_intra();
            limits[0] = slice.limits((other.qp, other_slice), cur.qp, intra);
        }
        filter_edges(&mut window.planes, &place, kind, strengths, &limits);
    }
}

/// Where the first sample of a macroblock is, and how far apart its lines are.
struct Place {
    luma: usize,
    /// The same in both chroma planes.
    chroma: usize,
    /// Of luma and of chroma.
    strides: [usize; 2],
}

/// The blocks that have an edge of a macroblock in [`two_edges`]' first or
/// second place: those in the columns, or the rows, with an even number.
const EVEN: [u16; 2] = [0x5555, 0x0f0f];

/// Filters all edges of one direction in all three planes. The first of
/// `limits` are for the edge to another macroblock and the second for the rest.
fn filter_edges(
    planes: &mut [Vec<u8>; 3],
    place: &Place,
    kind: EdgeKind,
    strengths: Strengths,
    limits: &[EdgeLimits; 2],
) {
    let [y, cb, cr] = planes.each_mut().map(Vec::as_mut_slice);
    let [outer, own] = limits;
    let even = EVEN[kind as usize];
    // Below a certain quantiser alpha is 0 and nothing is filtered.
    if outer.luma.alpha | own.luma.alpha != 0 {
        let limits = [outer.luma, own.luma];
        if strengths.only(!even).are_zero() {
            two_edges::filter_luma(y, place.luma, place.strides[0], kind, strengths, limits);
        } else {
            filter_one_by_one(y, place, kind, strengths, limits);
        }
    }
    // 4:2:0 chroma always uses the 4x4 transform, and its two edges line up
    // with luma edges 0 and 2.
    let strengths = strengths.only(even);
    if outer.chroma.alpha | own.chroma.alpha != 0 && !strengths.are_zero() {
        let limits = [&outer.chroma, &own.chroma];
        two_edges::filter_chroma([cb, cr], place.chroma, place.strides[1], kind, strengths, limits);
    }
}

/// Filters all four luma edges of one direction. Each reads what the one before
/// it wrote, so they cannot go in pairs.
fn filter_one_by_one(
    plane: &mut [u8],
    place: &Place,
    kind: EdgeKind,
    strengths: Strengths,
    [outer, own]: [&Limits; 2],
) {
    let stride = place.strides[0];
    // The next edge is four samples or lines on, and its blocks as many bits.
    let (step, bits) = match kind {
        EdgeKind::Vertical => (4, 1),
        EdgeKind::Horizontal => (4 * stride, 4),
    };
    for e in 0..4 {
        let strengths = strengths.only(blocks_behind(kind, e));
        if strengths.are_zero() {
            continue;
        }
        // Edges 1 and 3 are where 0 and 2 are for a macroblock that starts one
        // block on.
        let on = e % 2;
        let limits = [if e == 0 { outer } else { own }, own];
        let first = place.luma + on * step;
        two_edges::filter_luma(plane, first, stride, kind, strengths.moved_back(on * bits), limits);
    }
}

/// Whether the edge between the macroblock at `addr` and the one before it at
/// `neighbour` is filtered.
///
/// It is only when the neighbour was claimed by a slice — an unclaimed hole has
/// no usable MbInfo — and, when `disable_deblocking_filter_idc` is 2, only when
/// it belongs to the same slice.
#[inline(always)]
pub(super) fn crosses<const INTERLACED: bool>(
    state: &PictureState<INTERLACED>,
    control: Deblocking,
    addr: MbAddr,
    neighbour: MbAddr,
) -> bool {
    let slice = state.neighbours.slice_of(neighbour);
    slice.is_some()
        && (control.crosses_slices() || slice == state.neighbours.slice_of(addr))
}

/// Where a macroblock, or a part of its left edge, is.
#[derive(Clone, Copy)]
struct EdgePlace {
    x: usize,
    /// Its first line in the planes that are handed over with this.
    luma_y: usize,
    chroma_y: usize,
    /// How many luma samples long an edge is.
    length: usize,
}

/// Filters edge `e` in all three planes.
#[inline(always)]
fn filter_planes(
    planes: [&mut [u8]; 3],
    strides: [usize; 3],
    kind: EdgeKind,
    place: EdgePlace,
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
    let EdgePlace { x: mb_x, luma_y, chroma_y, length } = place;
    let [y_plane, u_plane, v_plane] = planes;
    if filters(&t[0]) {
        let (x, y) = edge_origin(kind, mb_x, luma_y, e * 4);
        let edge = Edge {
            kind,
            x,
            y,
            length,
            bs: &bs,
        };
        filter_luma_edge(y_plane, strides[0], &edge, &t[0]);
    }
    // 4:2:0 chroma always uses the 4x4 transform, and its two edges line up
    // with luma edges 0 and 2.
    if e.is_multiple_of(2) && (filters(&t[1]) || filters(&t[2])) {
        let (x, y) = edge_origin(kind, mb_x / 2, chroma_y, e * 2);
        let edge = Edge {
            kind,
            x,
            y,
            length: length / 2,
            bs: &bs,
        };
        filter_chroma_edges([u_plane, v_plane], strides[1], &edge, [&t[1], &t[2]]);
    }
}

/// Filters edges of one macroblock in all its planes.
pub(super) trait Edges {
    /// An edge to the macroblock at `neighbour`, or `length` luma samples of
    /// it. The macroblock has these lines, starting with line `first` of the
    /// picture.
    fn outer(
        &mut self,
        kind: EdgeKind,
        neighbour: MbAddr,
        place: (usize, Lines, usize),
        bs: [u8; 4],
    );

    /// All edges of one direction inside the macroblock.
    fn inner(&mut self, kind: EdgeKind, place: (usize, Lines), blocks: &Blocks);
}

/// The edges of a macroblock in a frame of pairs, in the common format.
struct CommonEdges<'a, const INTERLACED: bool> {
    window: &'a mut Window<INTERLACED>,
    state: &'a PictureState<INTERLACED>,
    slices: &'a [SliceFilter],
    addr: MbAddr,
    slice: &'a SliceFilter,
}

impl<const INTERLACED: bool> Edges for CommonEdges<'_, INTERLACED> {
    fn outer(
        &mut self,
        kind: EdgeKind,
        neighbour: MbAddr,
        (first, lines, length): (usize, Lines, usize),
        bs: [u8; 4],
    ) {
        let SliceFilter { control, chroma_qp_offset, .. } = *self.slice;
        let other = slice_filter(self.state, self.slices, neighbour);
        let other_offset = other.map_or(chroma_qp_offset, |slice| slice.chroma_qp_offset);
        let qp = [self.addr, neighbour].map(|addr| self.state.get(addr).qp);
        let t = edge_thresholds(qp, [chroma_qp_offset, other_offset], control);
        let mb_x = self.state.neighbours.mb_x(self.addr);
        filter_lines(self.window, kind, (mb_x, first, lines, length), 0, bs, &t);
    }

    fn inner(&mut self, kind: EdgeKind, (first, lines): (usize, Lines), blocks: &Blocks) {
        let strengths = inner_strengths::<INTERLACED>(blocks, kind);
        if strengths.are_zero() {
            return;
        }
        let (window, mb_x) = (&mut *self.window, self.state.neighbours.mb_x(self.addr));
        let strides = [window.strides[0], window.strides[1]];
        let at = |plane: usize, size: usize| window.at(plane, mb_x * size, first * size / 16);
        let place = match lines {
            Lines::Frame => Place { luma: at(0, 16), chroma: at(1, 8), strides },
            Lines::Field(parity) => Place {
                luma: at(0, 16) + parity * strides[0],
                chroma: at(1, 8) + parity * strides[1],
                strides: strides.map(|stride| 2 * stride),
            },
        };
        let cur = blocks.info;
        let own = self.slice.limits((cur.qp, self.slice), cur.qp, cur.is_intra());
        filter_edges(&mut window.planes, &place, kind, strengths, &[own; 2]);
    }
}

/// Filters a macroblock of a frame that is coded in macroblock pairs.
///
/// The edge to a pair of the other kind is not one edge but two. Beside a field
/// pair, a frame macroblock has lines of both fields in turn to its left, and
/// beside a frame pair, the lines of a field macroblock end at the left first at
/// the upper frame macroblock and then at the lower one. The upper of two frame
/// macroblocks has both fields above it, and each of them is filtered with
/// every other line of it.
pub(super) fn filter_in_pairs<const INTERLACED: bool>(
    edges: &mut impl Edges,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    control: Deblocking,
) {
    use EdgeKind::{Horizontal, Vertical};
    let n = &state.neighbours;
    let width = n.width_mbs();
    let cur = state.get(addr);
    let (pair, half) = n.pair_of(addr);
    let (mb_x, mb_y, pair_y) = (n.mb_x(addr), n.mb_y(addr), n.mb_y(pair));
    let blocks = Blocks::new(cur);
    let field = |parity: usize| Lines::Field(parity);
    // The lines the macroblock itself has.
    let (first, lines) = match cur.field {
        true => (16 * pair_y, field(half)),
        false => (16 * mb_y, Lines::Frame),
    };

    let left = (mb_x > 0).then(|| pair - 1);
    if let Some(left) = left.filter(|&left| crosses(state, control, addr, left)) {
        let mut filter = |neighbour, first, lines, length, bs| {
            edges.outer(Vertical, neighbour, (first, lines, length), bs);
        };
        if state.get(left).field == cur.field {
            let neighbour = left + half * width;
            let other = Blocks::new(state.get(neighbour));
            let bs = strengths_before::<INTERLACED>(&blocks, &other, Vertical);
            filter(neighbour, first, lines, 16, bs);
        } else {
            for part in 0..2 {
                let neighbour = left + part * width;
                let other = Blocks::new(state.get(neighbour));
                if cur.field {
                    let bs = strengths_beside(&other, &blocks, part);
                    filter(neighbour, first + 16 * part, lines, 8, bs);
                } else {
                    let bs = strengths_beside(&other, &blocks, half);
                    filter(neighbour, first, field(part), 8, bs);
                }
            }
        }
    }
    edges.inner(Vertical, (first, lines), &blocks);

    let above = if !cur.field && half == 1 {
        Some(pair)
    } else {
        // The lower macroblock of the pair above.
        (pair_y > 0).then(|| pair - width)
    };
    if let Some(above) = above.filter(|&above| crosses(state, control, addr, above)) {
        let mut filter = |neighbour, lines, bs| {
            edges.outer(Horizontal, neighbour, (first, lines, 16), bs);
        };
        match (cur.field, state.get(above).field) {
            (false, true) => {
                for parity in 0..2 {
                    let neighbour = above - width + parity * width;
                    let bs = strengths_below(&Blocks::new(state.get(neighbour)), &blocks);
                    filter(neighbour, field(parity), bs);
                }
            }
            (true, false) => {
                let bs = strengths_below(&Blocks::new(state.get(above)), &blocks);
                filter(above, lines, bs);
            }
            (is_field, _) => {
                let neighbour = if is_field { above - width + half * width } else { above };
                let other = Blocks::new(state.get(neighbour));
                filter(neighbour, lines, strengths_before::<INTERLACED>(&blocks, &other, Horizontal));
            }
        }
    }
    edges.inner(Horizontal, (first, lines), &blocks);
}

/// Which lines of a frame an edge or a macroblock has.
#[derive(Clone, Copy)]
pub(super) enum Lines {
    Frame,
    /// Every other one, those of the field with this parity.
    Field(usize),
}

/// Filters edge `e` of a macroblock in column `mb_x` that has these lines,
/// starting with line `first` of the picture, in all three planes.
fn filter_lines<const INTERLACED: bool>(
    window: &mut Window<INTERLACED>,
    kind: EdgeKind,
    (mb_x, first, lines, length): (usize, usize, Lines, usize),
    e: usize,
    bs: [u8; 4],
    t: &[Thresholds; 3],
) {
    let (luma_y, chroma_y) = (window.line(0, first), window.line(1, first / 2));
    let strides = window.strides;
    let mut planes = window.planes.each_mut().map(Vec::as_mut_slice);
    let x = mb_x * 16;
    match lines {
        Lines::Frame => {
            let place = EdgePlace { x, luma_y, chroma_y, length };
            filter_planes(planes, strides, kind, place, e, bs, t);
        }
        Lines::Field(parity) => {
            // The planes without the first line start with the other field.
            for (plane, stride) in planes.iter_mut().zip(strides) {
                *plane = &mut std::mem::take(plane)[parity * stride..];
            }
            let place = EdgePlace { x, luma_y: luma_y / 2, chroma_y: chroma_y / 2, length };
            filter_planes(planes, strides.map(|stride| 2 * stride), kind, place, e, bs, t);
        }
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
pub(super) struct Blocks<'a> {
    pub(super) info: &'a MbInfo,
    /// Which 4x4 blocks have coefficients, one bit each in raster order.
    coded: u16,
    motion: MotionPieces,
}

impl<'a> Blocks<'a> {
    pub(super) fn new(info: &'a MbInfo) -> Self {
        // The scan goes through each quarter in turn, so raster order swaps
        // the second pair of every eight blocks with the third.
        let scan = info.cbf_luma;
        let coded = scan & 0xc3c3 | (scan & 0x0c0c) << 2 | (scan & 0x3030) >> 2;
        debug_assert!([MotionPieces::Blocks, info.motion_pieces()].contains(&info.pieces));
        Self { info, coded, motion: info.pieces }
    }

    /// Whether this macroblock or `other` is intra coded.
    #[inline(always)]
    fn or_intra(&self, other: &Self) -> bool {
        self.info.is_intra() || other.info.is_intra()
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

/// Two blocks on both sides of an edge, and the bits in [`Strengths`] of the
/// piece of the edge they stand for.
type Pair = (u8, u8, u16);

/// The four pairs of blocks at every upright and every level edge.
const BLOCK_PAIRS: [[[Pair; 4]; 4]; 2] = {
    let mut pairs = [[[(0, 0, 0); 4]; 4]; 2];
    let mut at = 0;
    while at < 16 {
        let (e, group) = (at / 4, at % 4);
        pairs[0][e][group] =
            (BLOCK_AT[group][(e + 3) % 4], BLOCK_AT[group][e], 1 << (4 * group + e));
        pairs[1][e][group] =
            (BLOCK_AT[(e + 3) % 4][group], BLOCK_AT[e][group], 1 << (4 * e + group));
        at += 1;
    }
    pairs
};

/// The bits of the blocks behind edge `e` in [`Strengths`].
#[inline(always)]
fn blocks_behind(kind: EdgeKind, e: usize) -> u16 {
    match kind {
        EdgeKind::Vertical => 0x1111 << e,
        EdgeKind::Horizontal => 0x000f << (4 * e),
    }
}

/// Strengths of the edges inside a macroblock.
///
/// Strength is derived from luma block state even for the chroma edges, which
/// is why it is computed once per edge and shared: chroma has no coded block
/// pattern or motion of its own.
#[inline(always)]
fn inner_strengths<const INTERLACED: bool>(cur: &Blocks, kind: EdgeKind) -> Strengths {
    // With an 8x8 transform the odd edges do not exist for luma, and chroma
    // never has them.
    let edges = match cur.info.transform_8x8 {
        true => blocks_behind(kind, 2),
        false => !blocks_behind(kind, 0),
    };
    strengths_inside::<INTERLACED>(cur, kind, edges)
}

/// Strengths of those edges inside a macroblock that are before the blocks in
/// `edges`.
#[inline(always)]
fn strengths_inside<const INTERLACED: bool>(cur: &Blocks, kind: EdgeKind, edges: u16) -> Strengths {
    if cur.info.is_intra() {
        return Strengths { any: edges, coded: 0, strong: 0 };
    }
    let coded = match kind {
        EdgeKind::Vertical => cur.coded | cur.coded << 1,
        EdgeKind::Horizontal => cur.coded | cur.coded << 4,
    };
    let moved = match (cur.motion, kind) {
        // Both sides of every edge are the same piece.
        (MotionPieces::Whole, _) => 0,
        (MotionPieces::Quarters, EdgeKind::Vertical) => {
            moved_apart::<INTERLACED>(cur, cur, [(0, 4, 0x0044), (8, 12, 0x4400)])
        }
        (MotionPieces::Quarters, EdgeKind::Horizontal) => {
            moved_apart::<INTERLACED>(cur, cur, [(0, 8, 0x0300), (4, 12, 0x0c00)])
        }
        (MotionPieces::Blocks, _) => (1..4).fold(0, |moved, e| {
            moved | moved_apart::<INTERLACED>(cur, cur, BLOCK_PAIRS[kind as usize][e])
        }),
    };
    let any = coded | moved;
    Strengths { any: any & edges, coded: coded & edges, strong: 0 }
}

/// Strengths of the edge between a macroblock and the one before it, `p`.
#[inline(always)]
fn outer_strengths<const INTERLACED: bool>(
    cur: &Blocks,
    p: &Blocks,
    kind: EdgeKind,
) -> Strengths {
    let edge = blocks_behind(kind, 0);
    if cur.or_intra(p) {
        // The lines of a field lie too far apart for the strong filter to
        // reach across an edge between them.
        let gentle = INTERLACED && kind == EdgeKind::Horizontal && cur.info.field;
        return match gentle {
            true => Strengths { any: edge, coded: 0, strong: 0 },
            false => Strengths { any: 0, coded: 0, strong: edge },
        };
    }
    let moved = match (cur.motion, p.motion, kind) {
        (MotionPieces::Whole, MotionPieces::Whole, _) => {
            moved_apart::<INTERLACED>(p, cur, [(0, 0, edge)])
        }
        (MotionPieces::Blocks, ..) | (_, MotionPieces::Blocks, _) => {
            moved_apart::<INTERLACED>(p, cur, BLOCK_PAIRS[kind as usize][0])
        }
        (.., EdgeKind::Vertical) => {
            moved_apart::<INTERLACED>(p, cur, [(4, 0, 0x0011), (12, 8, 0x1100)])
        }
        (.., EdgeKind::Horizontal) => {
            moved_apart::<INTERLACED>(p, cur, [(8, 0, 0x0003), (12, 4, 0x000c)])
        }
    };
    let before = match kind {
        EdgeKind::Vertical => p.coded >> 3,
        EdgeKind::Horizontal => p.coded >> 12,
    };
    let coded = (cur.coded | before) & edge;
    Strengths { any: coded | moved, coded, strong: 0 }
}

/// The strengths of all three edges of a direction inside a macroblock as
/// numbers, as if they were all edges of transform blocks.
pub(super) fn strengths_within<const INTERLACED: bool>(cur: &Blocks, kind: EdgeKind) -> [[u8; 4]; 3] {
    if cur.info.is_intra() {
        return [[3; 4]; 3];
    }
    let strengths = strengths_inside::<INTERLACED>(cur, kind, !blocks_behind(kind, 0));
    [1, 2, 3].map(|e| strengths.along(kind, e))
}

/// [`outer_strengths`] as numbers, one for each quarter of the edge.
pub(super) fn strengths_before<const INTERLACED: bool>(cur: &Blocks, p: &Blocks, kind: EdgeKind) -> [u8; 4] {
    let strengths = outer_strengths::<INTERLACED>(cur, p, kind);
    match cur.or_intra(p) && strengths.strong == 0 {
        true => [3; 4],
        false => strengths.along(kind, 0),
    }
}

/// Strengths of the edge between two macroblocks one of which is a frame and
/// the other a field macroblock. `half` is 0 if the frame macroblock is the
/// upper one of its pair and 1 if it is the lower one.
///
/// They have eight lines in common. Those go down the whole frame macroblock,
/// but only half of the field macroblock. Their motion cannot be compared.
fn strengths_beside(left: &Blocks, cur: &Blocks, half: usize) -> [u8; 4] {
    if left.info.is_intra() || cur.info.is_intra() {
        return [4; 4];
    }
    let kind = EdgeKind::Vertical;
    let (before, after) = (left.coded_along(kind, 3), cur.coded_along(kind, 0));
    std::array::from_fn(|row| {
        let (of_frame, of_field) = (row, 2 * half + row / 2);
        let (p, q) = match cur.info.field {
            true => (of_frame, of_field),
            false => (of_field, of_frame),
        };
        1 + ((before >> p | after >> q) & 1) as u8
    })
}

/// Strengths of the edge between a macroblock and one above it, if one of them
/// is a frame and the other one a field macroblock.
fn strengths_below(above: &Blocks, below: &Blocks) -> [u8; 4] {
    if above.info.is_intra() || below.info.is_intra() {
        return [3; 4];
    }
    let kind = EdgeKind::Horizontal;
    let coded = above.coded_along(kind, 3) | below.coded_along(kind, 0);
    CODED_STRENGTHS[usize::from(coded)].map(|strength| strength.max(1))
}

/// The pieces of an edge where the blocks of `p` and `q` on both sides move
/// differently. That gives an edge without coefficients strength 1.
#[inline(always)]
fn moved_apart<const INTERLACED: bool>(p: &Blocks, q: &Blocks, pairs: impl IntoIterator<Item = Pair>) -> u16 {
    let mut apart = 0;
    for (a, b, piece) in pairs {
        if have_other_motion::<INTERLACED>(p.info, a.into(), q.info, b.into()) {
            apart |= piece;
        }
    }
    apart
}

/// Whether 4x4 blocks `a` and `b` of two inter macroblocks are predicted from
/// other pictures, or from places a whole sample or more apart. Spec 8.7.2.1.
/// [`super::deblock::boundary_strength`] says the same step by step.
#[inline(always)]
fn have_other_motion<const INTERLACED: bool>(p: &MbInfo, a: usize, q: &MbInfo, b: usize) -> bool {
    // Vectors are compared in samples of the frame, and a line of a field is
    // two of those.
    let far_down = if INTERLACED && p.field { 2 } else { 4 };
    let far = |of_p: usize, of_q: usize| {
        let ([px, py], [qx, qy]) = (p.mv[of_p][a], q.mv[of_q][b]);
        let (x, y) = (i32::from(px) - i32::from(qx), i32::from(py) - i32::from(qy));
        (x.abs() >= 4) | (y.abs() >= far_down)
    };
    let pictures = |info: &MbInfo, block: usize| [info.ref_pic[0][block / 4], info.ref_pic[1][block / 4]];
    let (of_p, of_q) = (pictures(p, a), pictures(q, b));
    if of_p == of_q {
        // The vectors of a list that is not used are zero.
        if !(far(0, 0) | far(1, 1)) {
            return false;
        }
        if of_p[0] != of_p[1] {
            return true;
        }
    } else if of_p != [of_q[1], of_q[0]] {
        return true;
    }
    // The lists carry no meaning here: the pictures are the same the other way
    // round.
    far(0, 1) | far(1, 0)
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

#[cfg(test)]
mod tests {
    use super::super::deblock::{boundary_strength, EdgeBlock};
    use super::super::mb::{MbType, Partitioning};
    use super::super::neighbour::luma_4x4_index;
    use super::super::state::NO_REF;
    use super::*;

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
            let size = [16, 8, 4][round % 3];
            let split = MbType::Inter(Partitioning::P8x8);
            let mut info = MbInfo::new(if size == 16 { whole } else { split }, 30);
            // Few coefficients and close vectors, so that both decide.
            info.cbf_luma = (next(1 << 16) & next(1 << 16) & next(1 << 16)) as u16;
            for list in 0..2 {
                let refs = [next(4), next(4), next(4), next(4)].map(|index| index as i8 - 1);
                info.ref_idx[list] = if size == 16 { [refs[0]; 4] } else { refs };
                for (x, y) in (0..256).step_by(size).map(|at| (at % 16, at / 16)) {
                    // The vectors of a list that is not used are zero.
                    let used = info.ref_idx[list][y / 8 * 2 + x / 8] != NO_REF;
                    if y % size == 0 && used {
                        let mv = [next(6) as i16, next(6) as i16];
                        info.fill_motion(list, x, y, size, size, mv);
                    }
                }
                // Two indices can name the same picture.
                info.ref_pic[list] = info.ref_idx[list].map(|index| index.min(1));
            }
            info.pieces = info.motion_pieces();
            infos.push(info);
        }
        let slow = |p: (&MbInfo, usize), q: (&MbInfo, usize), kind, outer| -> [u8; 4] {
            std::array::from_fn(|group| {
                let block = |(info, line): (&MbInfo, usize)| {
                    let blk = match kind {
                        EdgeKind::Vertical => BLOCK_AT[group][line],
                        EdgeKind::Horizontal => BLOCK_AT[line][group],
                    };
                    edge_block::<false>(info, blk)
                };
                boundary_strength(block(p), block(q), outer)
            })
        };
        let mut seen = [0; 3];
        for (before, info) in infos.iter().zip(&infos[1..]) {
            let (p, q) = (Blocks::new(before), Blocks::new(info));
            seen[q.motion as usize] += 1;
            for kind in [EdgeKind::Vertical, EdgeKind::Horizontal] {
                let want = slow((before, 3), (info, 0), kind, true);
                assert_eq!(strengths_before::<false>(&q, &p, kind), want, "{kind:?} {before:?} {info:?}");
                let inner = inner_strengths::<false>(&p, kind);
                assert!(inner.only(blocks_behind(kind, 0)).are_zero());
                for e in 1..4 {
                    let want = slow((before, e - 1), (before, e), kind, false);
                    let intra = before.is_intra();
                    let found = inner.along(kind, e).map(|strength| if intra { 3 * strength } else { strength });
                    assert_eq!(found, want, "{kind:?} edge {e} {before:?}");
                }
                // With an 8x8 transform the odd edges do not exist.
                let large = MbInfo { transform_8x8: true, ..*before };
                let large = inner_strengths::<false>(&Blocks::new(&large), kind);
                assert_eq!(large, inner.only(blocks_behind(kind, 2)));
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
                strengths_before::<true>(&Blocks::new(q), &Blocks::new(p), kind)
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
        let still = MbInfo::new(MbType::Inter(Partitioning::P8x8), 30);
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
        let slices = offsets.map(|chroma_qp_offset| SliceFilter::new(control, chroma_qp_offset));
        // The largest step an edge between these quantisers still filters.
        let alpha = |p: i32, q: i32| {
            let sum = i32::from(chroma_qp(QP, p)) + i32::from(chroma_qp(QP, q));
            Thresholds::new((sum + 1) / 2, 0, 0).alpha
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

    /// With an offset between their quantisers, luma can be too fine to be
    /// filtered where chroma is not, and the other way round.
    #[test]
    fn luma_and_chroma_are_filtered_without_each_other() {
        let control = Deblocking { disable_idc: 0, alpha_offset: 0, beta_offset: 0 };
        for (qp, offset, filtered) in [(12, 12, [false, true]), (24, -12, [true, false])] {
            let slices = [SliceFilter::new(control, [offset; 2])];
            let mut window = Window::whole(2, 1);
            let mut state = PictureState::new(2, 1);
            for addr in 0..2 {
                state.put(addr, 0, MbInfo::new(MbType::IntraNxN, qp));
            }
            // A small step in the middle of each macroblock and between them.
            for (plane, size) in [16, 8, 8].into_iter().enumerate() {
                for y in 0..size {
                    let at = window.at(plane, 0, y);
                    for (half, samples) in window.planes[plane][at..][..2 * size].chunks_mut(size / 2).enumerate() {
                        samples.fill(100 + 3 * (half % 2) as u8);
                    }
                }
            }
            filter_row(&mut window, &state, &slices, 0);
            for (plane, size) in [16, 8, 8].into_iter().enumerate() {
                for edge in [size / 2, size, size * 3 / 2] {
                    let sides = [edge - 1, edge].map(|x| window.planes[plane][window.at(plane, x, 4)]);
                    let changed = sides[0].abs_diff(sides[1]) != 3;
                    assert_eq!(changed, filtered[plane.min(1)], "qp {qp}, plane {plane}, edge {edge}");
                }
            }
        }
    }

    /// Neighbouring macroblocks with the same quantiser can belong to slices
    /// with other filter offsets or another chroma quantiser offset.
    #[test]
    fn edges_inside_a_macroblock_use_the_settings_of_its_own_slice() {
        const QP: u8 = 26;
        let filter = |alpha_offset, chroma| {
            SliceFilter::new(Deblocking { disable_idc: 0, alpha_offset, beta_offset: 0 }, [chroma; 2])
        };
        let slices = [filter(0, 0), filter(6, 0), filter(0, 6)];
        let limits = slices.each_ref().map(|slice| {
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

    /// Between a frame and a field macroblock, the strength at each line and
    /// column has to be that of the two blocks which meet there: 2 if one has
    /// coefficients and 1 if not, whatever their motion.
    #[test]
    fn strengths_between_frame_and_field_macroblocks_go_by_place() {
        let mut coded = 0x2545_f491_4f6c_dd1du64;
        for field in [false, true] {
            // The current pair is the lower right one of four.
            let mut state = PictureState::<true>::sliding_in_pairs(2, 4);
            state.grow();
            for (pair, field) in [(0, !field), (1, !field), (4, !field), (5, field)] {
                state.neighbours.begin_pair(pair, 0);
                state.neighbours.set_field(pair, field);
                for addr in [pair, pair + 2] {
                    coded = coded.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(99);
                    let mut info = MbInfo::new(MbType::Inter(Partitioning::P16x16), 30);
                    info.field = field;
                    info.cbf_luma = (coded >> 40) as u16 & (coded >> 20) as u16;
                    state.put(addr, 0, info);
                }
            }
            let strength = |addr, (x, y): (i32, i32), (dx, dy)| {
                let has_coefficients = |x, y| {
                    let at = state.neighbours.luma_location(addr, x, y).unwrap();
                    state.get(at.mb).cbf_luma >> luma_4x4_index(at.x, at.y) & 1 == 1
                };
                1 + u8::from(has_coefficients(x, y) | has_coefficients(x - dx, y - dy))
            };
            let blocks = |addr: MbAddr| Blocks::new(state.get(addr));
            let mut seen = [0; 3];
            for half in 0..2 {
                let addr = 5 + 2 * half;
                let cur = blocks(addr);
                for part in 0..2 {
                    let half_of_field = if field { part } else { half };
                    let bs = strengths_beside(&blocks(4 + 2 * part), &cur, half_of_field);
                    for line in 0..8 {
                        // Half of a field macroblock, or every other line.
                        let y = if field { 8 * part + line } else { 2 * line + part };
                        let want = strength(addr, (0, y as i32), (1, 0));
                        assert_eq!(bs[line / 2], want, "field {field}, {addr}, line {y}");
                        seen[usize::from(want)] += 1;
                    }
                }
                // A frame macroblock has both fields above it, one after the
                // other. Only the last line of each is next to it.
                let above = if field { vec![3] } else { vec![1, 3] };
                if field || half == 0 {
                    for other in above {
                        let bs = strengths_below(&blocks(other), &cur);
                        for x in 0..16 {
                            let of = |addr, x: usize, y| state.get(addr).cbf_luma >> luma_4x4_index(x, y) & 1;
                            let want = 1 + (of(other, x, 12) | of(addr, x, 0)) as u8;
                            assert_eq!(bs[x / 4], want, "field {field}, {other} and {addr}, {x}");
                        }
                    }
                }
            }
            assert!(seen[1] > 5 && seen[2] > 5, "{seen:?}");
            // Beside an intra macroblock: 4, but only 3 if one is above.
            let intra = MbInfo::new(MbType::IntraNxN, 30);
            assert_eq!(strengths_beside(&Blocks::new(&intra), &blocks(5), 0), [4; 4]);
            assert_eq!(strengths_beside(&blocks(4), &Blocks::new(&intra), 1), [4; 4]);
            assert_eq!(strengths_below(&Blocks::new(&intra), &blocks(5)), [3; 4]);
            assert_eq!(strengths_below(&blocks(3), &Blocks::new(&intra)), [3; 4]);
        }
    }

    /// Which lines change at the edge between two rows of pairs. A frame
    /// macroblock under field macroblocks is filtered once with every field
    /// above, so twice as many lines change there; a field macroblock reaches
    /// just as far with lines of its own field.
    #[test]
    fn the_edge_above_a_pair_is_filtered_by_field() {
        let changed = |above: bool, below: bool| {
            let mut state = PictureState::<true>::sliding_in_pairs(1, 4);
            let mut window = Window::<true>::sliding_in_pairs(1, 4);
            state.grow();
            window.grow();
            for (pair, field) in [(0, above), (2, below)] {
                state.neighbours.begin_pair(pair, 0);
                state.neighbours.set_field(pair, field);
                for addr in [pair, pair + 1] {
                    let mut info = MbInfo::new(MbType::Inter(Partitioning::P16x16), 40);
                    info.field = field;
                    info.pieces = info.motion_pieces();
                    // Only the edge between the pairs has anything to filter:
                    // on both sides of it they predict from other pictures.
                    info.ref_idx[0] = [0; 4];
                    info.ref_pic[0] = [pair as i8; 4];
                    state.put(addr, 0, info);
                }
            }
            for y in 0..64 {
                let at = window.at(0, 0, y);
                window.planes[0][at..][..16].fill(if y < 32 { 100 } else { 108 });
            }
            let control = Deblocking { disable_idc: 0, alpha_offset: 0, beta_offset: 0 };
            let slices = [SliceFilter::new(control, [0; 2])];
            filter_row(&mut window, &state, &slices, 2);
            (0..64usize)
                .filter(|&y| window.planes[0][window.at(0, 5, y)] != if y < 32 { 100 } else { 108 })
                .collect::<Vec<_>>()
        };
        // The normal filter changes two lines on either side.
        assert_eq!(changed(false, false), [30, 31, 32, 33]);
        // Both fields: 28 and 30, 29 and 31. Below, the second one goes over
        // the lines of its own field.
        assert_eq!(changed(true, false), [28, 29, 30, 31, 32, 33, 34, 35]);
        assert_eq!(changed(true, true), [28, 29, 30, 31, 32, 33, 34, 35]);
        // Field macroblocks take the lines of their field in the frame
        // macroblock above.
        assert_eq!(changed(false, true), [28, 29, 30, 31, 32, 33, 34, 35]);
    }
}
