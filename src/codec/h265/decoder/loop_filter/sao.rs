//! Sample adaptive offset (8.7.3).
//!
//! The process reads deblocked samples only, but its results go to the place
//! they were read from. So the samples of a coding tree block, and those
//! around it, are first copied, and the results worked out from the copy. By
//! then the row above and the column to the left of it are overwritten: their
//! deblocked samples are kept from before.
//!
//! The rows of a picture are done as they come out of the deblocking filter,
//! so a block may be done in two parts. The tests hold the clauses as they
//! are written, and compare.

use std::ops::Range;

use super::super::filter_map::{FilterMap, Sao, NEIGHBOURS};

/// `BitDepthY` and `BitDepthC`: 8 is all that is decoded so far.
const BIT_DEPTH: u32 = 8;

/// The largest coding tree block side.
const MAX_CTB: usize = 64;

/// The samples that are worked out together.
const LANES: usize = 16;

/// `hPos[0]` and `vPos[0]` by `SaoEoClass` (table 8-13). `hPos[1]` and
/// `vPos[1]` are the same with the other sign.
const FIRST_NEIGHBOUR: [(i32, i32); 4] = [(-1, 0), (0, -1), (-1, -1), (1, -1)];

/// The deblocked samples of a part of a coding tree block, which start at
/// row and column 1, and of the samples around it. Rows are long enough to
/// read whole groups of [`LANES`].
type Copied = [[u8; MAX_CTB + LANES]; MAX_CTB + 2];

/// One plane of a picture.
pub(super) struct Plane<'a> {
    pub samples: &'a mut [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    /// 0 for luma, 1 and 2 for Cb and Cr.
    pub component: usize,
}

/// A part of a coding tree block: some of its rows, and all of its samples
/// in them that are inside the picture.
struct Part {
    /// Its first sample in the plane.
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    /// [`readable`](super::super::filter_map::CtbFilter::readable) without what is outside the picture.
    readable: u8,
    /// Whether it has the first and the last row of the coding tree block.
    is_top: bool,
    is_bottom: bool,
}

/// The working memory for one plane.
pub(super) struct Offsetter {
    /// The deblocked samples of the row before the next one to be done.
    above: Vec<u8>,
    /// The same of the last row of those being done.
    next_above: Vec<u8>,
    /// The deblocked samples of the column before the next block, for each
    /// row being done.
    left: [u8; MAX_CTB],
    copied: Box<Copied>,
}

impl Default for Offsetter {
    fn default() -> Self {
        Offsetter {
            above: Vec::new(),
            next_above: Vec::new(),
            left: [0; MAX_CTB],
            copied: Box::new([[0; MAX_CTB + LANES]; MAX_CTB + 2]),
        }
    }
}

impl Offsetter {
    /// Does the samples of `rows`, all of them in one row of coding tree
    /// blocks. The rows before must have been done, the row after must be
    /// deblocked. `KEEP` is whether any block of the picture must stay as it
    /// is.
    pub(super) fn offset_rows<const KEEP: bool>(
        &mut self,
        plane: &mut Plane,
        map: &FilterMap,
        rows: Range<usize>,
    ) {
        if rows.is_empty() {
            return;
        }
        let last = (rows.end - 1) * plane.stride;
        self.next_above.clear();
        self.next_above.extend_from_slice(&plane.samples[last..last + plane.width]);

        let log2_ctb = map.log2_ctb - u32::from(plane.component != 0);
        let ctb_columns = plane.width.div_ceil(1 << log2_ctb);
        let ctb_row = rows.start >> log2_ctb;
        let ctbs = &map.ctbs[ctb_row * ctb_columns..][..ctb_columns];
        let (ctb_top, ctb_end) = (ctb_row << log2_ctb, ((ctb_row + 1) << log2_ctb).min(plane.height));
        for (column, ctb) in ctbs.iter().enumerate() {
            let sao = ctb.sao[plane.component];
            // The next block reads the last column of this one, which is
            // still what it was unless this one changes it.
            let next = ctbs.get(column + 1).map(|ctb| ctb.sao[plane.component]);
            let is_read = matches!(next, Some(Sao::Edge { .. }));
            if sao == Sao::Off && !is_read {
                continue;
            }
            let x = column << log2_ctb;
            let part = Part {
                x,
                y: rows.start,
                width: (plane.width - x).min(1 << log2_ctb),
                height: rows.len(),
                readable: ctb.readable & inside(plane, x, ctb_top, 1 << log2_ctb),
                is_top: rows.start == ctb_top,
                is_bottom: rows.end == ctb_end,
            };
            if KEEP || matches!(sao, Sao::Edge { .. }) {
                match part.width {
                    ..=16 => self.copy::<16>(plane, &part),
                    17..=32 => self.copy::<32>(plane, &part),
                    _ => self.copy::<MAX_CTB>(plane, &part),
                }
            }
            if is_read {
                let last = part.x + part.width - 1;
                for (left, row) in self.left.iter_mut().zip(part.rows(plane)) {
                    *left = row[last];
                }
            }
            match sao {
                Sao::Off => continue,
                Sao::Band { first, offsets } => {
                    for row in part.rows(plane) {
                        band(&mut row[part.x..][..part.width], first, offsets);
                    }
                }
                Sao::Edge { class, offsets } => {
                    let class = usize::from(class & 3);
                    match part.width {
                        ..=16 => self.edge::<16>(plane, &part, class, offsets),
                        17..=32 => self.edge::<32>(plane, &part, class, offsets),
                        _ => self.edge::<MAX_CTB>(plane, &part, class, offsets),
                    }
                }
            }
            if KEEP {
                self.put_back(plane, &part, map);
            }
        }
        std::mem::swap(&mut self.above, &mut self.next_above);
    }

    /// Copies the deblocked samples of a part and those around it, as far as
    /// they are inside the picture. `WIDTH` is as for [`Self::edge`].
    fn copy<const WIDTH: usize>(&mut self, plane: &Plane, part: &Part) {
        let (x, width) = (part.x, part.width);
        let before = usize::from(x > 0);
        let after = usize::from(x + width < plane.width);
        let all = x - before..x + width + after;
        let first = 1 - before;
        let copy = |to: &mut [u8; MAX_CTB + LANES], from: &[u8]| {
            // Nearly all blocks have the same size and samples on both sides.
            // A copy of a length that is known takes a few instructions, one
            // of any other length a call.
            if WIDTH == width && before + after == 2 {
                to[..WIDTH + 2].copy_from_slice(&from[x - 1..][..WIDTH + 2]);
            } else {
                to[first..][..all.len()].copy_from_slice(&from[all.clone()]);
            }
        };
        if part.y > 0 {
            copy(&mut self.copied[0], &self.above);
        }
        let below = usize::from(part.y + part.height < plane.height);
        let rows = plane.samples[part.y * plane.stride..].chunks(plane.stride);
        for (copied, row) in self.copied[1..].iter_mut().zip(rows).take(part.height + below) {
            copy(copied, row);
        }
        for (copied, left) in self.copied[1..].iter_mut().zip(&self.left).take(part.height * before) {
            copied[0] = *left;
        }
    }

    /// Edge offset, `SaoTypeIdx` 2, once the part is copied. `WIDTH` is a
    /// multiple of [`LANES`], and the part is that wide or less.
    fn edge<const WIDTH: usize>(&self, plane: &mut Plane, part: &Part, class: usize, offsets: [i8; 4]) {
        let (h, v) = FIRST_NEIGHBOUR[class];
        let offsets = EdgeOffsets::new(offsets);
        let inner_row = part.may_change(1.min(part.height - 1), h, v);
        for (y, row) in part.rows(plane).enumerate() {
            // Rows and columns of the copy start one before the part.
            let line = |v: i32, h: i32| -> &[u8; WIDTH] {
                let row = &self.copied[(y as i32 + 1 + v) as usize];
                row[(1 + h) as usize..].first_chunk().expect("the copy has whole groups")
            };
            let (one, here, other) = (line(v, h), line(0, 0), line(-v, -h));
            let row = &mut row[part.x..][..part.width];
            if let Some(row) = row.first_chunk_mut() {
                offsets.apply::<WIDTH>(one, here, other, row);
            } else {
                let mut whole = [0; WIDTH];
                offsets.apply::<WIDTH>(one, here, other, &mut whole);
                row.copy_from_slice(&whole[..part.width]);
            }

            // `edgeIdx` is 0, and nothing changes, where a neighbour must not
            // be read. In most blocks they all may.
            let is_inner = y > 0 && y + 1 < part.height;
            let may_change = if is_inner { inner_row } else { part.may_change(y, h, v) };
            if may_change != [true; 3] {
                let last = part.width - 1;
                if !may_change[1] && last > 1 {
                    row[1..last].copy_from_slice(&here[1..last]);
                }
                for (x, may_change) in [(0, may_change[0]), (last, may_change[2])] {
                    if !may_change {
                        row[x] = here[x];
                    }
                }
            }
        }
    }

    /// Puts back the samples of blocks that must stay as they are.
    fn put_back(&self, plane: &mut Plane, part: &Part, map: &FilterMap) {
        // Samples of this plane for each 8 of luma.
        let log2_block = if plane.component == 0 { 3 } else { 2 };
        for (y, row) in part.rows(plane).enumerate() {
            let blocks = &map.keep[((part.y + y) >> log2_block) * map.block_stride..];
            for x in 0..part.width {
                if blocks[(part.x + x) >> log2_block] {
                    row[part.x + x] = self.copied[y + 1][x + 1];
                }
            }
        }
    }
}

/// The neighbours of a coding tree block that are inside the picture, as bits
/// like those of [`readable`](super::super::filter_map::CtbFilter::readable).
fn inside(plane: &Plane, x: usize, y: usize, side: usize) -> u8 {
    let there = |at: usize, step: i8, end: usize| match step {
        -1 => at > 0,
        0 => true,
        _ => at + side < end,
    };
    let bits = NEIGHBOURS.iter().enumerate().map(|(bit, &(h, v))| {
        u8::from(there(x, h, plane.width) && there(y, v, plane.height)) << bit
    });
    bits.sum()
}

impl Part {
    /// The rows of the plane that the part is in, whole.
    fn rows<'a>(&self, plane: &'a mut Plane) -> impl Iterator<Item = &'a mut [u8]> {
        plane.samples[self.y * plane.stride..].chunks_mut(plane.stride).take(self.height)
    }

    /// Whether both neighbours of the first sample of row `y`, of those
    /// between the first and the last, and of the last may be read. The first
    /// neighbour is `h` columns and `v` rows away, the second as far on the
    /// other side.
    fn may_change(&self, y: usize, h: i32, v: i32) -> [bool; 3] {
        if self.readable == u8::MAX {
            return [true; 3];
        }
        let both = |x: usize| self.may_read(x, y, h, v) && self.may_read(x, y, -h, -v);
        let last = self.width - 1;
        [both(0), both(1.min(last)), both(last)]
    }

    /// Whether the sample `h` columns and `v` rows from the one at `(x, y)`
    /// may be read.
    fn may_read(&self, x: usize, y: usize, h: i32, v: i32) -> bool {
        let step = |at: usize, step: i32, first: bool, last: bool| match step {
            -1 if at == 0 && first => -1i8,
            1 if last => 1,
            _ => 0,
        };
        let h = step(x, h, true, x + 1 == self.width);
        let v = step(y, v, self.is_top, self.is_bottom && y + 1 == self.height);
        match NEIGHBOURS.iter().position(|&neighbour| neighbour == (h, v)) {
            Some(bit) => self.readable >> bit & 1 != 0,
            None => true,
        }
    }
}

/// All ones where `condition` holds, for choosing without a branch.
#[inline(always)]
fn mask(condition: bool) -> u8 {
    u8::from(condition).wrapping_neg()
}

/// Adds `up` and takes away `down`, one of which is 0, and clips the result
/// (8-413, 8-415).
#[inline(always)]
fn shift(sample: u8, up: u8, down: u8) -> u8 {
    // The type has no room above the largest sample.
    const { assert!(BIT_DEPTH == u8::BITS) };
    sample.saturating_add(up).saturating_sub(down)
}

/// The offsets of edge offset. `SaoOffsetVal[1]` and `[2]` are never negative
/// and `[3]` and `[4]` never positive: 7.4.9.3.2 sets their signs.
struct EdgeOffsets {
    up: [u8; 2],
    down: [u8; 2],
}

impl EdgeOffsets {
    fn new([a, b, c, d]: [i8; 4]) -> EdgeOffsets {
        EdgeOffsets {
            up: [a, b].map(|offset| offset.max(0).unsigned_abs()),
            down: [c, d].map(|offset| offset.min(0).unsigned_abs()),
        }
    }

    /// Puts into `out` the samples `here`, between their neighbours `one` and
    /// `other`, with the offset for their `edgeIdx` (8-411, 8-412) added.
    #[inline(always)]
    fn apply<const WIDTH: usize>(
        &self,
        one: &[u8; WIDTH],
        here: &[u8; WIDTH],
        other: &[u8; WIDTH],
        out: &mut [u8; WIDTH],
    ) {
        // `edgeIdx` after (8-412) is 1, 2, 3 and 4 for these.
        const TWO_ABOVE: u8 = 2;
        const ONE_ABOVE: u8 = 1;
        const ONE_BELOW: u8 = 1u8.wrapping_neg();
        const TWO_BELOW: u8 = 2u8.wrapping_neg();
        for i in 0..WIDTH {
            let here = here[i];
            // The two signs of (8-411) added up, with the other sign: how many
            // neighbours are above the sample, less how many are below it.
            let sign = |neighbour: u8| {
                let not_below = mask(here.max(neighbour) == here);
                let not_above = mask(here.min(neighbour) == here);
                not_below.wrapping_sub(not_above)
            };
            let above = sign(one[i]).wrapping_add(sign(other[i]));
            let up = (mask(above == TWO_ABOVE) & self.up[0]) | (mask(above == ONE_ABOVE) & self.up[1]);
            let down = (mask(above == ONE_BELOW) & self.down[0]) | (mask(above == TWO_BELOW) & self.down[1]);
            out[i] = shift(here, up, down);
        }
    }
}

/// Band offset of a row of samples, `SaoTypeIdx` 1.
fn band(row: &mut [u8], first: u8, offsets: [i8; 4]) {
    const BAND_SHIFT: u32 = BIT_DEPTH - 5;
    let up = offsets.map(|offset| offset.max(0).unsigned_abs());
    let down = offsets.map(|offset| offset.min(0).unsigned_abs());
    let apply = |samples: &[u8; LANES]| -> [u8; LANES] {
        let mut out = [0; LANES];
        for i in 0..LANES {
            // `bandTable` (8-414) from the other end: how many bands after
            // `sao_band_position` the sample is.
            let after = (samples[i] >> BAND_SHIFT).wrapping_sub(first) & 31;
            let is = [mask(after == 0), mask(after == 1), mask(after == 2), mask(after == 3)];
            let [up, down] = [&up, &down].map(|offsets| {
                (is[0] & offsets[0]) | (is[1] & offsets[1]) | (is[2] & offsets[2]) | (is[3] & offsets[3])
            });
            out[i] = shift(samples[i], up, down);
        }
        out
    };
    let (groups, rest) = row.as_chunks_mut::<LANES>();
    for group in groups {
        *group = apply(group);
    }
    if !rest.is_empty() {
        let mut group = [0; LANES];
        group[..rest.len()].copy_from_slice(rest);
        rest.copy_from_slice(&apply(&group)[..rest.len()]);
    }
}

/// Sample adaptive offset as the clauses have it.
#[cfg(test)]
pub(super) mod plain {
    use super::*;

    /// Table 8-13: `hPos` and `vPos` for each class.
    const H_POS: [[i32; 2]; 4] = [[-1, 1], [0, 0], [-1, 1], [1, -1]];
    const V_POS: [[i32; 2]; 4] = [[0, 0], [-1, 1], [-1, 1], [-1, 1]];

    /// 8.7.3.1 and 8.7.3.2.
    pub fn plain_sao(planes: &mut [Vec<u8>; 3], strides: [usize; 3], map: &FilterMap) {
        for component in 0..3 {
            let sub = if component == 0 { 1 } else { 2 };
            let size = (map.width / sub, map.height / sub);
            let rec_picture = planes[component].clone();
            for y in 0..size.1 {
                for x in 0..size.0 {
                    let i = y * strides[component] + x;
                    let offset = offset_of(&rec_picture, strides[component], size, map, component, (x, y));
                    planes[component][i] = (i32::from(rec_picture[i]) + offset).clamp(0, 255) as u8;
                }
            }
        }
    }

    /// `SaoOffsetVal[edgeIdx]` or `SaoOffsetVal[bandIdx]` of one sample.
    fn offset_of(
        rec_picture: &[u8],
        stride: usize,
        (width, height): (usize, usize),
        map: &FilterMap,
        component: usize,
        (x, y): (usize, usize),
    ) -> i32 {
        let sub = if component == 0 { 1 } else { 2 };
        let n_ctb_s = (1 << map.log2_ctb) / sub;
        let (rx, ry) = (x / n_ctb_s, y / n_ctb_s);
        let ctb = &map.ctbs[ry * width.div_ceil(n_ctb_s) + rx];
        if map.keep[y * sub / 8 * map.block_stride + x * sub / 8] {
            return 0;
        }
        let sample = |x: usize, y: usize| i32::from(rec_picture[y * stride + x]);
        match ctb.sao[component] {
            Sao::Off => 0,
            Sao::Edge { class, offsets } => {
                let mut edge_idx = 2;
                for k in 0..2 {
                    let x_nb = x as i32 + H_POS[usize::from(class)][k];
                    let y_nb = y as i32 + V_POS[usize::from(class)][k];
                    if !(0..width as i32).contains(&x_nb) || !(0..height as i32).contains(&y_nb) {
                        return 0;
                    }
                    let (x_nb, y_nb) = (x_nb as usize, y_nb as usize);
                    let step = ((x_nb / n_ctb_s) as i32 - rx as i32, (y_nb / n_ctb_s) as i32 - ry as i32);
                    let bit = NEIGHBOURS.iter().position(|&(h, v)| (i32::from(h), i32::from(v)) == step);
                    if bit.is_some_and(|bit| ctb.readable >> bit & 1 == 0) {
                        return 0;
                    }
                    edge_idx += (sample(x, y) - sample(x_nb, y_nb)).signum();
                }
                if edge_idx <= 2 {
                    edge_idx = if edge_idx == 2 { 0 } else { edge_idx + 1 };
                }
                if edge_idx == 0 { 0 } else { i32::from(offsets[edge_idx as usize - 1]) }
            }
            Sao::Band { first, offsets } => {
                let mut band_table = [0; 32];
                for k in 0..4 {
                    band_table[(k + usize::from(first)) & 31] = k + 1;
                }
                match band_table[(sample(x, y) >> (8 - 5)) as usize] {
                    0 => 0,
                    band_idx => i32::from(offsets[band_idx - 1]),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{super::noise::Noise, random};
    use super::plain::plain_sao;
    use super::*;

    /// Worked out by hand from the clauses.
    #[test]
    fn small_rows_by_hand() {
        let offsets = EdgeOffsets::new([4, 2, -1, -3]);
        let mut row = [0; LANES];
        row[..8].copy_from_slice(&[10, 5, 10, 10, 20, 20, 15, 18]);
        let mut before = [0; LANES];
        before[0] = 10;
        before[1..].copy_from_slice(&row[..15]);
        let mut after = [18; LANES];
        after[..7].copy_from_slice(&row[1..8]);
        // 10 between 10 and 5: a corner above, -1. 5 between 10 and 10: a
        // valley, +4. 10 between 5 and 10: -1. 10 between 10 and 20: +2. 20
        // between 10 and 20: -1. 20 between 20 and 15: -1. 15 between 20 and
        // 18: +4. 18 between 15 and 18: -1.
        let mut out = [0; LANES];
        offsets.apply(&before, &row, &after, &mut out);
        assert_eq!(out[..8], [9, 9, 9, 12, 19, 19, 19, 17]);

        // Bands of 8 samples: 30, 31, 0 and 1 are 240 to 255 and 0 to 15.
        let mut row = [239, 240, 247, 248, 255, 0, 7, 8, 15, 16];
        band(&mut row, 30, [1, 2, -3, -20]);
        assert_eq!(row, [239, 241, 248, 250, 255, 0, 4, 0, 0, 16]);
    }

    /// Whole pictures, the rows of each coding tree block in one, two or
    /// three parts.
    #[test]
    fn offsets_match_the_plain_ones() {
        let mut noise = Noise::new(1);
        let mut offsetter = Offsetter::default();
        for round in 0..400 {
            let map = random::map(&mut noise);
            let (mut planes, strides) = random::planes(&mut noise, &map, round);
            let mut expected = planes.clone();
            plain_sao(&mut expected, strides, &map);
            for component in 0..3 {
                let shift = usize::from(component > 0);
                let height = map.height >> shift;
                let mut plane = Plane {
                    samples: &mut planes[component],
                    stride: strides[component],
                    width: map.width >> shift,
                    height,
                    component,
                };
                let side = 1 << map.log2_ctb >> shift;
                for top in (0..height).step_by(side) {
                    let end = (top + side).min(height);
                    let mut cuts = [0; 2].map(|_| noise.between(top as i32, end as i32) as usize);
                    cuts.sort();
                    for rows in [top..cuts[0], cuts[0]..cuts[1], cuts[1]..end] {
                        if map.keep.contains(&true) {
                            offsetter.offset_rows::<true>(&mut plane, &map, rows);
                        } else {
                            offsetter.offset_rows::<false>(&mut plane, &map, rows);
                        }
                    }
                }
                let stride = strides[component];
                let wrong = planes[component].iter().zip(&expected[component]).position(|(a, b)| a != b);
                let at = wrong.map(|i| (i % stride, i / stride));
                let size = (map.width, map.height);
                assert_eq!(at, None, "round {round}, plane {component} of {size:?}, {}", map.log2_ctb);
            }
        }
    }
}
