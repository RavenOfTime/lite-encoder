//! Macroblock addressing and neighbour derivation (spec clause 6.4).
//!
//! This is the layer everything above it reads from. Macroblock type decode,
//! intra mode prediction, motion vector prediction, CABAC's `ctxIdxInc`, the
//! coded-block-pattern context and the deblocking filter's boundary strength
//! all ask the same two questions: *which block is to my left and above me*,
//! and *am I allowed to look at it*. Getting either wrong does not produce an
//! obviously broken picture, it produces a subtly wrong one, so the rules live
//! in one place with the spec's own coordinate conventions rather than being
//! open-coded five times.
//!
//! # Availability
//!
//! A neighbour is available only if it exists within the picture, belongs to
//! the same slice, and has already been decoded. Slices are independently
//! decodable by design — that is the whole point of them — so a macroblock at
//! the top of a slice has no neighbour above it even though one sits there in
//! the picture. Every accessor here returns `Option`, and `None` always means
//! "not available" in the spec's sense rather than "out of bounds".
//!
//! # Scope
//!
//! One slice group: flexible macroblock ordering would replace raster
//! neighbour arithmetic with a slice-group map. It is rejected at the
//! parameter-set stage; see [`super`].
//!
//! # Macroblock pairs
//!
//! A frame of interlaced video can be coded in pairs of macroblocks, one above
//! the other (MBAFF). Each pair is either two frame macroblocks, or two field
//! macroblocks that both cover all of its 32 lines, one the even and one the
//! odd lines. So the macroblock next to another can have twice as many or half
//! as many lines in the same place. Table 6-4 spells out what that means for
//! every combination, but all of it comes down to one rule: the neighbour is
//! whatever lies in that place of the frame. The place above a macroblock is
//! one of its own lines higher, which for a field macroblock is two lines of
//! the frame.

/// A macroblock address: its index in raster scan order across the picture.
///
/// In a frame of macroblock pairs, the top field's macroblock counts as the
/// upper one. The standard numbers those frames pair by pair, which is also
/// the order they are decoded in.
pub type MbAddr = usize;

/// A neighbouring block, wherever it turned out to live.
///
/// The point of the type is that `blk` is an index *within `mb`*, not within
/// the macroblock that asked. Callers reading a neighbour's intra mode or
/// motion vector need both halves, and pairing them here removes the
/// commonest way to get this wrong: indexing the neighbour's array with the
/// current macroblock's block index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRef {
    pub mb: MbAddr,
    pub blk: u8,
}

/// A neighbouring sample, in the coordinate system of the macroblock that
/// turned out to contain it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleRef {
    pub mb: MbAddr,
    /// Spec `xW`: 0..15 for luma, 0..7 for 4:2:0 chroma.
    pub x: usize,
    /// Spec `yW`.
    pub y: usize,
}

/// Which macroblocks of the current picture have been decoded, and by which
/// slice, so that neighbour availability can be answered.
#[derive(Debug, Clone)]
pub struct Neighbourhood<const INTERLACED: bool = false> {
    width: usize,
    height: usize,
    /// Slice each macroblock belongs to; `None` until it is decoded.
    ///
    /// Decoded-ness and slice membership are one field because availability
    /// needs both and they can never disagree: a macroblock acquires a slice
    /// exactly when decoding of it begins.
    slice: Vec<Option<u32>>,
    /// Column and row of every macroblock. Every neighbour query needs them,
    /// and a table is much cheaper than a division.
    position: Vec<(u16, u16)>,
    /// Whether the picture is coded in macroblock pairs.
    pairs: bool,
    /// Whether each macroblock is a field macroblock. Only used if `pairs`.
    field: Vec<bool>,
}

impl Neighbourhood {
    /// `width` and `height` are in macroblocks (spec `PicWidthInMbs` and
    /// `FrameHeightInMbs`).
    pub fn new(width: usize, height: usize) -> Self {
        Self::with_size(width, height)
    }
}

impl<const INTERLACED: bool> Neighbourhood<INTERLACED> {
    pub(super) fn with_size(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            slice: vec![None; width * height],
            position: (0..height)
                .flat_map(|y| (0..width).map(move |x| (x as u16, y as u16)))
                .collect(),
            pairs: false,
            field: Vec::new(),
        }
    }

    pub fn width_mbs(&self) -> usize {
        self.width
    }

    pub fn height_mbs(&self) -> usize {
        self.height
    }

    /// Spec `PicSizeInMbs`.
    pub fn len(&self) -> usize {
        self.slice.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slice.is_empty()
    }

    /// Forgets every macroblock, for the start of a new picture.
    ///
    /// Availability is per-picture: a decoder that carried this over would
    /// happily predict from the previous frame's macroblocks and produce a
    /// picture that is wrong in a way no single-frame test would catch.
    pub fn begin_picture(&mut self) {
        self.slice.fill(None);
    }

    /// Records that `addr` is being decoded as part of slice `slice_id`.
    ///
    /// Call this before decoding the macroblock, not after: the macroblock
    /// layer asks about its own neighbours while decoding, and those queries
    /// need the current macroblock's slice to compare against.
    pub fn begin_macroblock(&mut self, addr: MbAddr, slice_id: u32) {
        self.slice[addr] = Some(slice_id);
    }

    /// The slice a decoded macroblock belongs to, or `None` if it is not
    /// decoded.
    pub fn slice_of(&self, addr: MbAddr) -> Option<u32> {
        self.slice.get(addr).copied().flatten()
    }

    /// Spec 6.4.8: whether `addr` may be used when decoding `curr`.
    pub fn available(&self, addr: MbAddr, curr: MbAddr) -> bool {
        addr < self.len()
            && self.slice_of(addr).is_some()
            && self.slice_of(addr) == self.slice_of(curr)
    }

    /// The macroblock that was decoded just before `curr`, if it is in the same
    /// slice.
    pub fn before(&self, curr: MbAddr) -> Option<MbAddr> {
        let before = if self.in_pairs() {
            match self.pair_of(curr) {
                (top, 1) => top,
                // The end of the row of pairs above.
                (top, _) if self.mb_x(top) == 0 => top.checked_sub(1)?,
                (top, _) => top - 1 + self.width,
            }
        } else {
            curr.checked_sub(1)?
        };
        self.available(before, curr).then_some(before)
    }

    /// Column of `addr`, spec `mbAddrX % PicWidthInMbs`.
    pub fn mb_x(&self, addr: MbAddr) -> usize {
        usize::from(self.position[addr].0)
    }

    /// Row of `addr`.
    pub fn mb_y(&self, addr: MbAddr) -> usize {
        usize::from(self.position[addr].1)
    }

    /// Spec 6.4.1: the luma sample coordinates of a macroblock's top-left
    /// corner within the picture.
    pub fn origin(&self, addr: MbAddr) -> (usize, usize) {
        let (x, y) = self.position[addr];
        (usize::from(x) * 16, usize::from(y) * 16)
    }

    /// Spec 6.4.11.1 `mbAddrA`: the macroblock to the left.
    pub fn mb_a(&self, curr: MbAddr) -> Option<MbAddr> {
        if self.in_pairs() {
            return self.location_in_pairs(curr, -1, 0, 16).map(|at| at.mb);
        }
        // A macroblock in column zero has no left neighbour, and the raster
        // address that would be one is the last macroblock of the row above.
        (self.mb_x(curr) > 0)
            .then(|| curr - 1)
            .filter(|&n| self.available(n, curr))
    }

    /// Spec 6.4.11.1 `mbAddrB`: the macroblock above.
    pub fn mb_b(&self, curr: MbAddr) -> Option<MbAddr> {
        if self.in_pairs() {
            return self.location_in_pairs(curr, 0, -1, 16).map(|at| at.mb);
        }
        curr.checked_sub(self.width)
            .filter(|&n| self.available(n, curr))
    }

    /// Spec 6.4.11.1 `mbAddrC`: the macroblock above and to the right. Not for
    /// frames of macroblock pairs.
    pub fn mb_c(&self, curr: MbAddr) -> Option<MbAddr> {
        (self.mb_x(curr) + 1 < self.width)
            .then(|| curr.checked_sub(self.width - 1))
            .flatten()
            .filter(|&n| self.available(n, curr))
    }

    /// Spec 6.4.11.1 `mbAddrD`: the macroblock above and to the left. Not for
    /// frames of macroblock pairs.
    pub fn mb_d(&self, curr: MbAddr) -> Option<MbAddr> {
        (self.mb_x(curr) > 0)
            .then(|| curr.checked_sub(self.width + 1))
            .flatten()
            .filter(|&n| self.available(n, curr))
    }

    /// Spec 6.4.12, table 6-3: resolve a luma location that may fall outside
    /// the current macroblock.
    ///
    /// `x` and `y` are relative to the current macroblock's top-left luma
    /// sample and may be negative or past its edge; the result names whichever
    /// macroblock actually contains that sample, with the position rewritten
    /// into *its* coordinates.
    pub fn luma_location(&self, curr: MbAddr, x: i32, y: i32) -> Option<SampleRef> {
        self.location::<16>(curr, x, y)
    }

    /// Spec 6.4.12 for chroma. 4:2:0 only, so the macroblock is 8x8 chroma
    /// samples and the table is otherwise identical.
    pub fn chroma_location(&self, curr: MbAddr, x: i32, y: i32) -> Option<SampleRef> {
        self.location::<8>(curr, x, y)
    }

    #[inline(always)]
    fn location<const SIZE: usize>(&self, curr: MbAddr, x: i32, y: i32) -> Option<SampleRef> {
        let size = SIZE as i32;
        if self.in_pairs() {
            return self.location_in_pairs(curr, x, y, size);
        }
        let mb = match (x < 0, x >= size, y < 0, y >= size) {
            // Below the macroblock, or right of it on the same rows: those
            // samples are not yet decoded, whichever macroblock holds them.
            (_, _, _, true) | (_, true, false, false) => return None,
            (true, _, true, _) => self.mb_d(curr)?,
            (true, _, false, _) => self.mb_a(curr)?,
            (false, false, true, _) => self.mb_b(curr)?,
            (false, true, true, _) => self.mb_c(curr)?,
            _ => curr,
        };
        Some(SampleRef {
            mb,
            // Wraps a one-macroblock overshoot in either direction back into
            // range; the match above has already rejected anything further.
            x: (x + size) as usize % SIZE,
            y: (y + size) as usize % SIZE,
        })
    }

    /// Spec 6.4.11.4: the 4x4 luma block containing the sample at `(dx, dy)`
    /// relative to the top-left corner of block `blk`.
    ///
    /// The conventional offsets are A `(-1, 0)`, B `(0, -1)`, C `(4, -1)` and
    /// D `(-1, -1)`; [`Self::luma_4x4_a`] and friends spell those out.
    pub fn luma_4x4_neighbour(&self, curr: MbAddr, blk: u8, dx: i32, dy: i32) -> Option<BlockRef> {
        let (bx, by) = luma_4x4_origin(blk);
        let at = self.luma_location(curr, bx as i32 + dx, by as i32 + dy)?;
        let found = luma_4x4_index(at.x, at.y);
        self.decoded_before(at.mb, found, curr, blk)
    }

    /// Block A: the 4x4 luma block to the left.
    ///
    /// This one and the block above are asked for several times per block, so
    /// their places come from tables. Both are always earlier in decoding
    /// order.
    #[inline]
    pub fn luma_4x4_a(&self, curr: MbAddr, blk: u8) -> Option<BlockRef> {
        if self.in_pairs() {
            return self.luma_4x4_neighbour(curr, blk, -1, 0);
        }
        let mb = if IN_LEFT_COLUMN >> blk & 1 == 1 { self.mb_a(curr)? } else { curr };
        Some(BlockRef { mb, blk: LEFT_OF[usize::from(blk)] })
    }

    /// Block B: the 4x4 luma block above.
    #[inline]
    pub fn luma_4x4_b(&self, curr: MbAddr, blk: u8) -> Option<BlockRef> {
        if self.in_pairs() {
            return self.luma_4x4_neighbour(curr, blk, 0, -1);
        }
        let mb = if IN_TOP_ROW >> blk & 1 == 1 { self.mb_b(curr)? } else { curr };
        Some(BlockRef { mb, blk: ABOVE[usize::from(blk)] })
    }

    /// Block C: the 4x4 luma block above and to the right.
    ///
    /// Frequently unavailable even well inside a picture, because for half the
    /// block indices it names a block later in decoding order. Motion vector
    /// prediction has a documented substitution for that case (spec 8.4.1.3.2,
    /// replace C with D); it is the caller's, since only the caller knows
    /// whether the substitution applies.
    pub fn luma_4x4_c(&self, curr: MbAddr, blk: u8) -> Option<BlockRef> {
        self.luma_4x4_neighbour(curr, blk, 4, -1)
    }

    /// Block D: the 4x4 luma block above and to the left.
    pub fn luma_4x4_d(&self, curr: MbAddr, blk: u8) -> Option<BlockRef> {
        self.luma_4x4_neighbour(curr, blk, -1, -1)
    }

    /// Spec 6.4.11.7: a neighbouring 4x4 block of a *partition*.
    ///
    /// Motion vector prediction asks for the neighbours of a partition, which
    /// is not the same question as the neighbours of its top-left 4x4 block.
    /// A and B coincide either way, but C sits at `(x + width, y - 1)`: for a
    /// 16x16 partition that is the macroblock above and to the right, whereas
    /// [`Self::luma_4x4_c`] would name a block inside the macroblock directly
    /// above. Using the wrong one predicts from the wrong vector, which
    /// decodes to a wrong picture without any error to notice it by.
    ///
    /// `x` and `y` locate the partition within the current macroblock.
    pub fn luma_partition_neighbour(
        &self,
        curr: MbAddr,
        x: usize,
        y: usize,
        dx: i32,
        dy: i32,
    ) -> Option<BlockRef> {
        let at = self.luma_location(curr, x as i32 + dx, y as i32 + dy)?;
        let found = luma_4x4_index(at.x, at.y);
        self.decoded_before(at.mb, found, curr, luma_4x4_index(x, y))
    }

    /// Spec 6.4.11.2, for the 8x8 luma blocks the transform-size-8x8 path and
    /// the coded block pattern work in.
    pub fn luma_8x8_neighbour(&self, curr: MbAddr, blk: u8, dx: i32, dy: i32) -> Option<BlockRef> {
        let (bx, by) = luma_8x8_origin(blk);
        let at = self.luma_location(curr, bx as i32 + dx, by as i32 + dy)?;
        let found = luma_8x8_index(at.x, at.y);
        self.decoded_before(at.mb, found, curr, blk)
    }

    /// Spec 6.4.11.5, for the four 4x4 blocks of one 4:2:0 chroma component.
    pub fn chroma_4x4_neighbour(
        &self,
        curr: MbAddr,
        blk: u8,
        dx: i32,
        dy: i32,
    ) -> Option<BlockRef> {
        let (bx, by) = chroma_4x4_origin(blk);
        let at = self.chroma_location(curr, bx as i32 + dx, by as i32 + dy)?;
        let found = chroma_4x4_index(at.x, at.y);
        self.decoded_before(at.mb, found, curr, blk)
    }

    /// Rejects a block inside the current macroblock that has not been decoded
    /// yet.
    ///
    /// Block scan order *is* decoding order for all three scans here, so
    /// "later" is just a larger index. This only ever bites within the current
    /// macroblock: any other macroblock the location derivation returned has
    /// already been established as available, and therefore fully decoded.
    fn decoded_before(&self, mb: MbAddr, found: u8, curr: MbAddr, blk: u8) -> Option<BlockRef> {
        (mb != curr || found < blk).then_some(BlockRef { mb, blk: found })
    }
}

/// Frames of macroblock pairs. A pair is named by its upper macroblock.
impl<const INTERLACED: bool> Neighbourhood<INTERLACED> {
    /// For the frames of a sequence that are coded in macroblock pairs.
    pub(super) fn with_pairs(width: usize, height: usize) -> Self {
        let mut neighbourhood = Self::with_size(width, height);
        neighbourhood.pairs = true;
        neighbourhood.field = vec![false; width * height];
        neighbourhood
    }

    #[inline(always)]
    pub fn in_pairs(&self) -> bool {
        INTERLACED && self.pairs
    }

    /// The pair `addr` is in, and 0 for its upper or 1 for its lower
    /// macroblock.
    pub fn pair_of(&self, addr: MbAddr) -> (MbAddr, usize) {
        let half = self.mb_y(addr) % 2;
        (addr - half * self.width, half)
    }

    /// Records that `pair` is being decoded as part of slice `slice_id`. Until
    /// [`Self::set_field`] it is what 7.4.4 has it inferred to be.
    pub fn begin_pair(&mut self, pair: MbAddr, slice_id: u32) {
        for addr in [pair, pair + self.width] {
            self.slice[addr] = Some(slice_id);
        }
        let model = self.left_pair(pair).or_else(|| self.pair_above(pair, 0));
        self.set_field(pair, model.is_some_and(|model| self.field[model]));
    }

    pub fn set_field(&mut self, pair: MbAddr, field: bool) {
        for addr in [pair, pair + self.width] {
            self.field[addr] = field;
        }
    }

    /// Whether `addr` is a field macroblock of a frame.
    pub fn is_field(&self, addr: MbAddr) -> bool {
        self.in_pairs() && self.field[addr]
    }

    /// How many of the pairs to the left and above are field pairs.
    pub fn field_pairs_around(&self, pair: MbAddr) -> usize {
        [self.left_pair(pair), self.pair_above(pair, 0)]
            .into_iter()
            .flatten()
            .filter(|&other| self.field[other])
            .count()
    }

    /// `mbAddrA` of 6.4.10.
    fn left_pair(&self, pair: MbAddr) -> Option<MbAddr> {
        (self.mb_x(pair) > 0)
            .then(|| pair - 1)
            .filter(|&other| self.available(other, pair))
    }

    /// `mbAddrD`, `mbAddrB` and `mbAddrC` of 6.4.10 for column -1, 0 and 1.
    fn pair_above(&self, pair: MbAddr, column: i32) -> Option<MbAddr> {
        let x = self.mb_x(pair).checked_add_signed(column as isize)?;
        (x < self.width)
            .then(|| (pair + x).checked_sub(2 * self.width + self.mb_x(pair)))
            .flatten()
            .filter(|&other| self.available(other, pair))
    }

    /// Table 6-4, for macroblocks of `size` samples. `x` and `y` are less than
    /// one macroblock outside, and `y` is not above -1.
    fn location_in_pairs(&self, curr: MbAddr, x: i32, y: i32, size: i32) -> Option<SampleRef> {
        if y >= size {
            return None;
        }
        let (pair, half) = self.pair_of(curr);
        // Counted from the first line of the pair, in lines of the frame.
        let line = match self.field[curr] {
            true => 2 * y + half as i32,
            false => y + half as i32 * size,
        };
        let column = x.div_euclid(size);
        let (pair, line) = match (column, line >= 0) {
            (0, true) => (pair, line),
            (-1, true) => (self.left_pair(pair)?, line),
            (_, true) => return None,
            (_, false) => (self.pair_above(pair, column)?, line + 2 * size),
        };
        let (half, y) = match self.field[pair] {
            true => (line % 2, line / 2),
            false => (line / size, line % size),
        };
        Some(SampleRef {
            mb: pair + half as usize * self.width,
            x: x.rem_euclid(size) as usize,
            y: y as usize,
        })
    }
}

/// The 4x4 luma block to the left of each one and the one above it. For blocks
/// in the left column and top row, one bit each in `IN_LEFT_COLUMN` and
/// `IN_TOP_ROW`, that is a block of the neighbouring macroblock.
pub(super) const LEFT_OF: [u8; 16] = [5, 0, 7, 2, 1, 4, 3, 6, 13, 8, 15, 10, 9, 12, 11, 14];
pub(super) const ABOVE: [u8; 16] = [10, 11, 0, 1, 14, 15, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13];
const IN_LEFT_COLUMN: u16 = 1 << 0 | 1 << 2 | 1 << 8 | 1 << 10;
const IN_TOP_ROW: u16 = 1 << 0 | 1 << 1 | 1 << 4 | 1 << 5;

/// Spec 6.4.3: the luma sample offset of a 4x4 block within its macroblock.
///
/// The scan is not raster. Blocks are grouped into 8x8 quadrants taken in
/// raster order, and the four blocks inside each quadrant are then taken in
/// raster order themselves, so block 2 sits below block 0 rather than to the
/// right of block 1. Everything indexed by `luma4x4BlkIdx` — residual
/// coefficients, intra modes, motion vectors — follows this order, which is
/// why it gets a named function rather than being inlined.
pub fn luma_4x4_origin(blk: u8) -> (usize, usize) {
    let (quadrant, within) = (blk as usize / 4, blk as usize % 4);
    (
        (quadrant % 2) * 8 + (within % 2) * 4,
        (quadrant / 2) * 8 + (within / 2) * 4,
    )
}

/// Spec 6.4.13.1: the inverse of [`luma_4x4_origin`], for any sample within
/// the block rather than only its corner.
pub fn luma_4x4_index(x: usize, y: usize) -> u8 {
    (8 * (y / 8) + 4 * (x / 8) + 2 * ((y % 8) / 4) + (x % 8) / 4) as u8
}

/// Spec 6.4.5: the luma sample offset of an 8x8 block. Plain raster order.
pub fn luma_8x8_origin(blk: u8) -> (usize, usize) {
    ((blk as usize % 2) * 8, (blk as usize / 2) * 8)
}

/// Spec 6.4.13.2: the 8x8 block containing a luma sample.
pub fn luma_8x8_index(x: usize, y: usize) -> u8 {
    (2 * (y / 8) + x / 8) as u8
}

/// The chroma sample offset of a 4:2:0 chroma 4x4 block. Plain raster order.
pub fn chroma_4x4_origin(blk: u8) -> (usize, usize) {
    ((blk as usize % 2) * 4, (blk as usize / 2) * 4)
}

/// Spec 6.4.13.3: the chroma 4x4 block containing a chroma sample.
pub fn chroma_4x4_index(x: usize, y: usize) -> u8 {
    (2 * (y / 4) + x / 4) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4x3 picture with every macroblock decoded into slice 0, which is the
    /// uninteresting case the interesting ones are measured against.
    fn full() -> Neighbourhood {
        let mut n = Neighbourhood::new(4, 3);
        for addr in 0..n.len() {
            n.begin_macroblock(addr, 0);
        }
        n
    }

    /// The tables for the blocks to the left and above must agree with the
    /// general rule, at the edges of the picture and of a slice as well.
    #[test]
    fn left_and_above_tables_follow_the_general_rule() {
        let mut n = Neighbourhood::new(3, 3);
        n.begin_picture();
        for addr in 0..9 {
            n.begin_macroblock(addr, u32::from(addr >= 4));
        }
        for addr in 0..9 {
            for blk in 0..16 {
                assert_eq!(n.luma_4x4_a(addr, blk), n.luma_4x4_neighbour(addr, blk, -1, 0));
                assert_eq!(n.luma_4x4_b(addr, blk), n.luma_4x4_neighbour(addr, blk, 0, -1));
            }
        }
    }

    #[test]
    fn the_scan_order_of_4x4_luma_blocks_round_trips() {
        for blk in 0..16u8 {
            let (x, y) = luma_4x4_origin(blk);
            assert_eq!(luma_4x4_index(x, y), blk, "block {blk} at ({x}, {y})");
            // Any sample inside the block must map back to it, not just the
            // corner: the residual and deblocking paths both index by
            // arbitrary sample positions.
            for (dx, dy) in [(0, 0), (3, 0), (0, 3), (3, 3), (2, 1)] {
                assert_eq!(luma_4x4_index(x + dx, y + dy), blk);
            }
        }
    }

    /// The scan is quadrant-major, not raster. Spelling out the layout catches
    /// an implementation that is self-consistent but scanning the wrong way.
    #[test]
    fn the_4x4_luma_scan_is_grouped_into_8x8_quadrants() {
        let corners: Vec<(usize, usize)> = (0..16).map(luma_4x4_origin).collect();
        assert_eq!(corners[0], (0, 0));
        assert_eq!(corners[1], (4, 0));
        assert_eq!(corners[2], (0, 4));
        assert_eq!(corners[3], (4, 4));
        // Block 4 opens the top-right quadrant, not the second raster row.
        assert_eq!(corners[4], (8, 0));
        assert_eq!(corners[8], (0, 8));
        assert_eq!(corners[15], (12, 12));
    }

    #[test]
    fn the_8x8_and_chroma_scans_round_trip() {
        for blk in 0..4u8 {
            let (x, y) = luma_8x8_origin(blk);
            assert_eq!(luma_8x8_index(x, y), blk);
            assert_eq!(luma_8x8_index(x + 7, y + 7), blk);

            let (x, y) = chroma_4x4_origin(blk);
            assert_eq!(chroma_4x4_index(x, y), blk);
            assert_eq!(chroma_4x4_index(x + 3, y + 3), blk);
        }
    }

    #[test]
    fn an_interior_macroblock_has_all_four_neighbours() {
        let n = full();
        // Macroblock 5 is at column 1, row 1.
        assert_eq!(n.mb_a(5), Some(4));
        assert_eq!(n.mb_b(5), Some(1));
        assert_eq!(n.mb_c(5), Some(2));
        assert_eq!(n.mb_d(5), Some(0));
    }

    #[test]
    fn the_left_edge_has_no_left_or_above_left_neighbour() {
        let n = full();
        // Macroblock 4 opens row 1; macroblock 3 sits to its left in raster
        // address order but is in the previous row of the picture.
        assert_eq!(n.mb_a(4), None);
        assert_eq!(n.mb_d(4), None);
        assert_eq!(n.mb_b(4), Some(0));
        assert_eq!(n.mb_c(4), Some(1));
    }

    #[test]
    fn the_right_edge_has_no_above_right_neighbour() {
        let n = full();
        // Macroblock 7 ends row 1; macroblock 4 is not above-right of it.
        assert_eq!(n.mb_c(7), None);
        assert_eq!(n.mb_b(7), Some(3));
        assert_eq!(n.mb_a(7), Some(6));
    }

    #[test]
    fn the_first_macroblock_of_a_picture_has_no_neighbours() {
        let mut n = Neighbourhood::new(4, 3);
        n.begin_macroblock(0, 0);
        assert_eq!(
            (n.mb_a(0), n.mb_b(0), n.mb_c(0), n.mb_d(0)),
            (None, None, None, None)
        );
    }

    #[test]
    fn undecoded_macroblocks_are_unavailable() {
        let mut n = Neighbourhood::new(4, 3);
        // Decode the first row and the first macroblock of the second.
        for addr in 0..=4 {
            n.begin_macroblock(addr, 0);
        }
        n.begin_macroblock(5, 0);
        assert_eq!(n.mb_a(5), Some(4));
        // Macroblock 6 exists in the picture but has not been reached.
        assert_eq!(n.mb_a(7), None);
    }

    /// Slices are independently decodable, so a neighbour in another slice is
    /// as unavailable as one outside the picture.
    #[test]
    fn neighbours_in_another_slice_are_unavailable() {
        let mut n = Neighbourhood::new(4, 3);
        for addr in 0..4 {
            n.begin_macroblock(addr, 0);
        }
        for addr in 4..8 {
            n.begin_macroblock(addr, 1);
        }
        // Within slice 1, the left neighbour is fine.
        assert_eq!(n.mb_a(5), Some(4));
        // Above is in slice 0, so it is not.
        assert_eq!(n.mb_b(5), None);
        assert_eq!(n.mb_c(5), None);
        assert_eq!(n.mb_d(5), None);
    }

    #[test]
    fn a_new_picture_forgets_every_macroblock() {
        let mut n = full();
        n.begin_picture();
        n.begin_macroblock(5, 0);
        assert_eq!((n.mb_a(5), n.mb_b(5)), (None, None));
    }

    #[test]
    fn a_location_inside_the_macroblock_stays_there() {
        let n = full();
        assert_eq!(
            n.luma_location(5, 7, 9),
            Some(SampleRef { mb: 5, x: 7, y: 9 })
        );
    }

    /// Table 6-3 in full, for a macroblock that has every neighbour, so that
    /// the coordinate rewriting is checked rather than just the addresses.
    #[test]
    fn locations_outside_the_macroblock_land_in_the_right_neighbour() {
        let n = full();
        assert_eq!(
            n.luma_location(5, -1, 3),
            Some(SampleRef { mb: 4, x: 15, y: 3 })
        );
        assert_eq!(
            n.luma_location(5, 3, -1),
            Some(SampleRef { mb: 1, x: 3, y: 15 })
        );
        assert_eq!(
            n.luma_location(5, 16, -1),
            Some(SampleRef { mb: 2, x: 0, y: 15 })
        );
        assert_eq!(
            n.luma_location(5, -1, -1),
            Some(SampleRef {
                mb: 0,
                x: 15,
                y: 15
            })
        );
    }

    /// Samples below the macroblock, or to its right on the same rows, belong
    /// to macroblocks that have not been decoded yet.
    #[test]
    fn locations_below_or_right_of_the_macroblock_are_unavailable() {
        let n = full();
        assert_eq!(n.luma_location(5, 3, 16), None);
        assert_eq!(n.luma_location(5, 16, 3), None);
        assert_eq!(n.luma_location(5, 16, 16), None);
        assert_eq!(n.luma_location(5, -1, 16), None);
    }

    #[test]
    fn chroma_locations_use_the_8x8_macroblock_size() {
        let n = full();
        assert_eq!(
            n.chroma_location(5, -1, 2),
            Some(SampleRef { mb: 4, x: 7, y: 2 })
        );
        assert_eq!(
            n.chroma_location(5, 2, -1),
            Some(SampleRef { mb: 1, x: 2, y: 7 })
        );
        // 8 is outside a chroma macroblock even though it is inside a luma one.
        assert_eq!(n.chroma_location(5, 8, 2), None);
        assert_eq!(
            n.chroma_location(5, 7, 7),
            Some(SampleRef { mb: 5, x: 7, y: 7 })
        );
    }

    #[test]
    fn interior_4x4_blocks_neighbour_each_other_within_the_macroblock() {
        let n = full();
        // Block 3 is at (4, 4): its left is block 2 and its above is block 1.
        assert_eq!(n.luma_4x4_a(5, 3), Some(BlockRef { mb: 5, blk: 2 }));
        assert_eq!(n.luma_4x4_b(5, 3), Some(BlockRef { mb: 5, blk: 1 }));
        assert_eq!(n.luma_4x4_d(5, 3), Some(BlockRef { mb: 5, blk: 0 }));
    }

    /// The rule that makes block C awkward: for block 3 it names block 4,
    /// which the quadrant-major scan has not reached yet.
    #[test]
    fn a_block_later_in_scan_order_is_not_available_as_a_neighbour() {
        let n = full();
        assert_eq!(n.luma_4x4_c(5, 3), None);
        // Block 5 sits at the top of the macroblock, so its C crosses into the
        // above-right macroblock instead and is perfectly available.
        assert_eq!(n.luma_4x4_c(5, 5), Some(BlockRef { mb: 2, blk: 10 }));
    }

    #[test]
    fn blocks_on_the_macroblock_edge_neighbour_the_adjacent_macroblock() {
        let n = full();
        // Block 0 is at the top-left corner, so all four of its neighbours
        // are in other macroblocks, at the far edge of each.
        assert_eq!(n.luma_4x4_a(5, 0), Some(BlockRef { mb: 4, blk: 5 }));
        assert_eq!(n.luma_4x4_b(5, 0), Some(BlockRef { mb: 1, blk: 10 }));
        assert_eq!(n.luma_4x4_d(5, 0), Some(BlockRef { mb: 0, blk: 15 }));
        assert_eq!(n.luma_4x4_c(5, 0), Some(BlockRef { mb: 1, blk: 11 }));
    }

    #[test]
    fn block_neighbours_inherit_macroblock_unavailability() {
        let mut n = Neighbourhood::new(4, 3);
        n.begin_macroblock(0, 0);
        // Nothing to the left of or above macroblock 0, so its edge blocks
        // have no neighbours outside it.
        assert_eq!(n.luma_4x4_a(0, 0), None);
        assert_eq!(n.luma_4x4_b(0, 0), None);
        assert_eq!(n.chroma_4x4_neighbour(0, 0, -1, 0), None);
        // But its interior blocks still do.
        assert_eq!(n.luma_4x4_a(0, 1), Some(BlockRef { mb: 0, blk: 0 }));
    }

    #[test]
    fn eight_by_eight_and_chroma_blocks_cross_macroblocks_the_same_way() {
        let n = full();
        assert_eq!(
            n.luma_8x8_neighbour(5, 0, -1, 0),
            Some(BlockRef { mb: 4, blk: 1 })
        );
        assert_eq!(
            n.luma_8x8_neighbour(5, 0, 0, -1),
            Some(BlockRef { mb: 1, blk: 2 })
        );
        assert_eq!(
            n.luma_8x8_neighbour(5, 2, -1, 0),
            Some(BlockRef { mb: 4, blk: 3 })
        );
        // 8x8 block 1 is in the top row, so its above-right crosses into the
        // macroblock above-right rather than staying inside this one.
        assert_eq!(
            n.luma_8x8_neighbour(5, 1, 8, -1),
            Some(BlockRef { mb: 2, blk: 2 })
        );
        // Block 3's above-right is off the right edge of the macroblock, on a
        // row that has already been decoded, and so is unavailable.
        assert_eq!(n.luma_8x8_neighbour(5, 3, 8, -1), None);

        assert_eq!(
            n.chroma_4x4_neighbour(5, 0, -1, 0),
            Some(BlockRef { mb: 4, blk: 1 })
        );
        assert_eq!(
            n.chroma_4x4_neighbour(5, 0, 0, -1),
            Some(BlockRef { mb: 1, blk: 2 })
        );
        assert_eq!(
            n.chroma_4x4_neighbour(5, 3, -1, 0),
            Some(BlockRef { mb: 5, blk: 2 })
        );
    }

    #[test]
    fn macroblock_origins_tile_the_picture() {
        let n = full();
        assert_eq!(n.origin(0), (0, 0));
        assert_eq!(n.origin(3), (48, 0));
        assert_eq!(n.origin(4), (0, 16));
        assert_eq!(n.origin(11), (48, 32));
    }

    /// Which macroblock of table 6-4 a place is in: a pair by its column and
    /// whether it is above, and the half of it; and `yM`.
    type Entry = ((i32, bool), usize, i32);

    /// Table 6-4 line by line, for a macroblock of `max_h` lines. `is_frame`
    /// tells `mbAddrXFrameFlag` of a pair.
    fn table_6_4(
        (x, y): (i32, i32),
        max_h: i32,
        curr_is_frame: bool,
        curr_is_top: bool,
        is_frame: impl Fn((i32, bool)) -> bool,
    ) -> Option<Entry> {
        const A: (i32, bool) = (-1, false);
        const CURR: (i32, bool) = (0, false);
        if y >= max_h || (x >= max_h && y >= 0) {
            return None;
        }
        if y < 0 {
            // `mbAddrD`, `mbAddrB` or `mbAddrC`.
            let above = (x.div_euclid(max_h), true);
            return Some(match (curr_is_frame, curr_is_top) {
                (true, true) => (above, 1, y),
                (true, false) if x < 0 => match is_frame(A) {
                    true => (A, 0, y),
                    // The top left sample's line is 15 of the pair.
                    false => (A, 1, (y + max_h) >> 1),
                },
                (true, false) if x < max_h => (CURR, 0, y),
                (true, false) => return None,
                (false, true) => match is_frame(above) {
                    true => (above, 1, 2 * y),
                    false => (above, 0, y),
                },
                (false, false) => (above, 1, y),
            });
        }
        if x >= 0 {
            return Some((CURR, usize::from(!curr_is_top), y));
        }
        let odd = (y % 2) as usize;
        Some(match (curr_is_frame, curr_is_top, is_frame(A)) {
            (true, true, true) => (A, 0, y),
            (true, true, false) => (A, odd, y >> 1),
            (true, false, true) => (A, 1, y),
            (true, false, false) => (A, odd, (y + max_h) >> 1),
            (false, true, true) if y < max_h / 2 => (A, 0, y << 1),
            (false, true, true) => (A, 1, (y << 1) - max_h),
            (false, true, false) => (A, 0, y),
            (false, false, true) if y < max_h / 2 => (A, 0, (y << 1) + 1),
            (false, false, true) => (A, 1, (y << 1) + 1 - max_h),
            (false, false, false) => (A, 1, y),
        })
    }

    /// Three columns of pairs in two rows, all in one slice, decoded up to and
    /// including the middle one of the second row. The pairs set in `fields`
    /// are field macroblocks.
    fn pairs(fields: u32) -> Neighbourhood<true> {
        let mut n = Neighbourhood::with_pairs(3, 4);
        for (at, pair) in [0, 1, 2, 6, 7].into_iter().enumerate() {
            n.begin_pair(pair, 0);
            n.set_field(pair, fields >> at & 1 == 1);
        }
        n
    }

    /// The rule by which places in pairs are found gives what table 6-4 says,
    /// for luma and chroma, every place around both macroblocks, and every
    /// combination of frame and field pairs.
    #[test]
    fn neighbours_in_pairs_are_those_of_table_6_4() {
        for fields in 0..32 {
            let n = pairs(fields);
            for (half, max_h) in [(0, 16), (1, 16), (0, 8), (1, 8)] {
                let curr = 7 + 3 * half;
                for (x, y) in (-1..=max_h).flat_map(|y| (-1..=max_h).map(move |x| (x, y))) {
                    let pair_at = |(column, above): (i32, bool)| {
                        (if above { 1 } else { 7 } as usize).strict_add_signed(column as isize)
                    };
                    let is_frame = |pair| !n.field[pair_at(pair)];
                    let is_frame_mb = !n.field[curr];
                    let entry = table_6_4((x, y), max_h, is_frame_mb, half == 0, is_frame);
                    let want = entry.map(|(pair, half, line)| SampleRef {
                        mb: pair_at(pair) + 3 * half,
                        x: x.rem_euclid(max_h) as usize,
                        y: line.rem_euclid(max_h) as usize,
                    });
                    let got = match max_h {
                        16 => n.luma_location(curr, x, y),
                        _ => n.chroma_location(curr, x, y),
                    };
                    assert_eq!(got, want, "fields {fields:05b}, half {half}, ({x}, {y})");
                }
            }
        }
    }

    /// 7.4.4: a pair that does not say what it is takes after the one to its
    /// left, or else the one above, of the same slice.
    #[test]
    fn a_pair_is_inferred_from_the_left_and_then_from_above() {
        let mut n = Neighbourhood::<true>::with_pairs(3, 4);
        let mut begin = |pair, slice, says: Option<bool>| {
            n.begin_pair(pair, slice);
            let inferred = (n.is_field(pair), n.field_pairs_around(pair));
            if let Some(field) = says {
                n.set_field(pair, field);
            }
            assert_eq!(n.is_field(pair), n.is_field(pair + 3));
            inferred
        };
        assert_eq!(begin(0, 0, Some(true)), (false, 0), "nothing around");
        assert_eq!(begin(1, 0, None), (true, 1));
        assert_eq!(begin(2, 0, Some(false)), (true, 1));
        assert_eq!(begin(6, 0, Some(false)), (true, 1), "only one above");
        assert_eq!(begin(7, 0, None), (false, 1), "the left one goes first");
        assert_eq!(begin(8, 1, None), (false, 0), "another slice does not count");
    }

    /// The quantiser and the context of its difference go from macroblock to
    /// macroblock in decoding order, which is pair by pair.
    #[test]
    fn the_macroblock_before_is_the_one_decoded_before() {
        let n = pairs(0);
        let before = [0, 3, 1, 4, 2, 5, 6, 9, 7, 10].map(|addr| n.before(addr));
        let order = [0, 3, 1, 4, 2, 5, 6, 9, 7].map(Some);
        assert_eq!(before[0], None);
        assert_eq!(before[1..], order);
        let mut n = full();
        n.begin_macroblock(5, 1);
        assert_eq!([4, 5, 6].map(|addr| n.before(addr)), [Some(3), None, None]);
        assert_eq!(n.before(8), Some(7));
    }
}
