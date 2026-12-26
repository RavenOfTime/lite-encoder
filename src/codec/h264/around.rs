//! The macroblocks around the one being decoded.
//!
//! Nearly every syntax element is read with a context that depends on the
//! macroblocks to the left and above, and motion vectors are predicted from
//! theirs. Which macroblocks those are, and whether they may be used, is the
//! same for all of it, so [`Around`] works it out once per macroblock.
//!
//! In frames of macroblock pairs it depends on the line that asks which
//! macroblock lies beside it. There every question goes to
//! [`Neighbourhood`](super::neighbour::Neighbourhood), which has the rules for
//! that.

use super::inter::Neighbour;
use super::neighbour::{luma_4x4_index, BlockRef, MbAddr, ABOVE, LEFT_OF};
use super::state::{MbInfo, PictureState, NO_REF};

/// A macroblock that is about to be decoded, and the neighbours it may use.
#[derive(Debug, Clone, Copy)]
pub struct Around<'a, const INTERLACED: bool = false> {
    pub state: &'a PictureState<INTERLACED>,
    pub addr: MbAddr,
    /// Spec `mbAddrA` and `mbAddrB`.
    left: Option<&'a MbInfo>,
    above: Option<&'a MbInfo>,
    /// Spec `mbAddrC` and `mbAddrD`. Not set in frames of macroblock pairs.
    above_right: Option<&'a MbInfo>,
    above_left: Option<&'a MbInfo>,
}

/// A 4x4 block: its macroblock and its index in there.
type Block<'a> = (&'a MbInfo, u8);

impl<'a, const INTERLACED: bool> Around<'a, INTERLACED> {
    /// Call after `addr` was put on the map of slices.
    #[inline(always)]
    pub fn new(state: &'a PictureState<INTERLACED>, addr: MbAddr) -> Self {
        let neighbours = &state.neighbours;
        let found = |mb: Option<MbAddr>| mb.map(|mb| state.get(mb));
        let pairs = neighbours.in_pairs();
        Self {
            state,
            addr,
            left: found(neighbours.mb_a(addr)),
            above: found(neighbours.mb_b(addr)),
            above_right: if pairs { None } else { found(neighbours.mb_c(addr)) },
            above_left: if pairs { None } else { found(neighbours.mb_d(addr)) },
        }
    }

    /// The macroblock to the left.
    #[inline(always)]
    pub fn left(&self) -> Option<&'a MbInfo> {
        self.left
    }

    /// The macroblock above.
    #[inline(always)]
    pub fn above(&self) -> Option<&'a MbInfo> {
        self.above
    }

    /// The macroblock behind a reference, which is `cur` if it is the one being
    /// decoded: that one is not in `state` yet.
    fn block<'b>(&self, cur: &'b MbInfo, found: Option<BlockRef>) -> Option<Block<'b>>
    where
        'a: 'b,
    {
        let BlockRef { mb, blk } = found?;
        Some((if mb == self.addr { cur } else { self.state.get(mb) }, blk))
    }

    /// The 4x4 luma block to the left of block `blk` of `cur`.
    #[inline(always)]
    pub fn luma_left<'b>(&self, cur: &'b MbInfo, blk: u8) -> Option<Block<'b>>
    where
        'a: 'b,
    {
        if self.state.neighbours.in_pairs() {
            return self.block(cur, self.state.neighbours.luma_4x4_a(self.addr, blk));
        }
        // Blocks 0, 2, 8 and 10 are in the left column.
        let mb = if blk & 0b0101 == 0 { self.left? } else { cur };
        Some((mb, LEFT_OF[usize::from(blk & 15)]))
    }

    /// The 4x4 luma block above block `blk` of `cur`.
    #[inline(always)]
    pub fn luma_above<'b>(&self, cur: &'b MbInfo, blk: u8) -> Option<Block<'b>>
    where
        'a: 'b,
    {
        if self.state.neighbours.in_pairs() {
            return self.block(cur, self.state.neighbours.luma_4x4_b(self.addr, blk));
        }
        // Blocks 0, 1, 4 and 5 are in the top row.
        let mb = if blk & 0b1010 == 0 { self.above? } else { cur };
        Some((mb, ABOVE[usize::from(blk & 15)]))
    }

    /// The 4x4 chroma block to the left of block `blk`, of the same plane.
    #[inline(always)]
    pub fn chroma_left<'b>(&self, cur: &'b MbInfo, blk: u8) -> Option<Block<'b>>
    where
        'a: 'b,
    {
        if self.state.neighbours.in_pairs() {
            let found = self.state.neighbours.chroma_4x4_neighbour(self.addr, blk, -1, 0);
            return self.block(cur, found);
        }
        let mb = if blk & 1 == 0 { self.left? } else { cur };
        Some((mb, blk ^ 1))
    }

    /// The 4x4 chroma block above block `blk`, of the same plane.
    #[inline(always)]
    pub fn chroma_above<'b>(&self, cur: &'b MbInfo, blk: u8) -> Option<Block<'b>>
    where
        'a: 'b,
    {
        if self.state.neighbours.in_pairs() {
            let found = self.state.neighbours.chroma_4x4_neighbour(self.addr, blk, 0, -1);
            return self.block(cur, found);
        }
        let mb = if blk & 2 == 0 { self.above? } else { cur };
        Some((mb, blk ^ 2))
    }

    /// Neighbours A, B and C of the partition of `cur` that is `width` samples
    /// wide and has its top left corner at `(x, y)`, in the form vector
    /// prediction wants.
    ///
    /// C falls back to D when it is unavailable, which spec 8.4.1.3.2 requires
    /// and which happens for every partition along the right edge of a picture
    /// as well as for any partition whose above-right block is not yet decoded.
    pub fn partition(
        &self,
        cur: &MbInfo,
        list: usize,
        (x, y): (usize, usize),
        width: usize,
    ) -> [Neighbour; 3] {
        // The block in the partition's top left corner has the same A and B.
        let first = luma_4x4_index(x, y);
        let neighbours = &self.state.neighbours;
        if neighbours.in_pairs() {
            let at = |dx, dy| neighbours.luma_partition_neighbour(self.addr, x, y, dx, dy);
            return [
                neighbours.luma_4x4_a(self.addr, first),
                neighbours.luma_4x4_b(self.addr, first),
                at(width as i32, -1).or_else(|| at(-1, -1)),
            ]
            .map(|found| self.state.motion(found, self.addr, cur, list));
        }
        let right = x + width;
        let above_right = match (right < 16, y > 0) {
            (true, false) => self.above.map(|mb| (mb, luma_4x4_index(right, 12))),
            (false, false) => self.above_right.map(|mb| (mb, luma_4x4_index(0, 12))),
            // A block of this macroblock counts if it comes first.
            (true, true) => {
                let found = luma_4x4_index(right, y - 4);
                (found < first).then_some((cur, found))
            }
            (false, true) => None,
        };
        let above_left = || match (x > 0, y > 0) {
            (true, true) => Some((cur, luma_4x4_index(x - 4, y - 4))),
            (true, false) => self.above.map(|mb| (mb, luma_4x4_index(x - 4, 12))),
            (false, true) => self.left.map(|mb| (mb, luma_4x4_index(12, y - 4))),
            (false, false) => self.above_left.map(|mb| (mb, luma_4x4_index(12, 12))),
        };
        [
            motion(self.luma_left(cur, first), list),
            motion(self.luma_above(cur, first), list),
            motion(above_right.or_else(above_left), list),
        ]
    }
}

/// The motion of a neighbouring block, like [`PictureState::motion`]. An intra
/// block has no reference index either.
#[inline(always)]
fn motion(block: Option<Block<'_>>, list: usize) -> Neighbour {
    let Some((mb, blk)) = block else {
        return Neighbour::UNAVAILABLE;
    };
    let ref_idx = mb.ref_idx_of_block(list, blk);
    if ref_idx == NO_REF {
        return Neighbour::INTRA;
    }
    let [x, y] = mb.mv[list][usize::from(blk)];
    Neighbour::moving((x.into(), y.into()), ref_idx)
}

#[cfg(test)]
mod tests {
    use super::super::mb::{MbType, Partitioning};
    use super::super::neighbour::{chroma_4x4_origin, luma_4x4_origin};
    use super::*;

    /// A macroblock whose blocks all move differently, some without a
    /// reference.
    fn moving(name: i16) -> MbInfo {
        let mut mb = MbInfo::new(MbType::Inter(Partitioning::P8x8), 26);
        for list in 0..2 {
            for blk in 0..16 {
                mb.mv[list][blk] = [name * 100 + blk as i16, name * 100 + list as i16];
            }
            mb.ref_idx[list] = [0, 1, 2, 3].map(|q| ((name + q + list as i16) % 4 - 1) as i8);
        }
        mb
    }

    /// Every macroblock of a small picture in which some are missing or belong
    /// to another slice, with a check that gets the state and its address.
    fn everywhere(check: impl Fn(&PictureState, MbAddr, &MbInfo)) {
        for pattern in 0..32u32 {
            for addr in 0..12 {
                let mut state = PictureState::new(4, 3);
                for before in 0..addr {
                    // The four neighbours and the ones around them.
                    let slice = pattern >> (before % 5) & 1;
                    state.put(before, slice, moving(before as i16));
                }
                state.begin_macroblock(addr, 1);
                check(&state, addr, &moving(50));
            }
        }
    }

    #[test]
    fn partitions_have_the_neighbours_of_the_standard() {
        let shapes = [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];
        everywhere(|state, addr, cur| {
            let around = Around::new(state, addr);
            for (width, height) in shapes {
                for y in (0..16).step_by(height) {
                    for x in (0..16).step_by(width) {
                        let at = |dx, dy| {
                            state.neighbours.luma_partition_neighbour(addr, x, y, dx, dy)
                        };
                        let [a, b, c, d] =
                            [at(-1, 0), at(0, -1), at(width as i32, -1), at(-1, -1)];
                        for list in 0..2 {
                            let expected =
                                [a, b, c.or(d)].map(|at| state.motion(at, addr, cur, list));
                            assert_eq!(
                                around.partition(cur, list, (x, y), width),
                                expected,
                                "{addr}: {width}x{height} at ({x}, {y}), list {list}"
                            );
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn blocks_to_the_left_and_above_are_those_of_the_standard() {
        everywhere(|state, addr, cur| {
            let around = Around::new(state, addr);
            let neighbours = &state.neighbours;
            let same = |found: Option<Block<'_>>, expected: Option<BlockRef>| {
                let expected = around.block(cur, expected);
                assert_eq!(found.map(|(_, blk)| blk), expected.map(|(_, blk)| blk));
                assert!(match (found, expected) {
                    (Some((found, _)), Some((expected, _))) => std::ptr::eq(found, expected),
                    (found, expected) => found.is_none() && expected.is_none(),
                });
            };
            for blk in 0..16 {
                let (x, y) = luma_4x4_origin(blk);
                let at = |dx, dy| neighbours.luma_partition_neighbour(addr, x, y, dx, dy);
                same(around.luma_left(cur, blk), at(-1, 0));
                same(around.luma_above(cur, blk), at(0, -1));
            }
            for blk in 0..4 {
                assert_eq!(chroma_4x4_origin(blk), (usize::from(blk % 2) * 4, usize::from(blk / 2) * 4));
                same(around.chroma_left(cur, blk), neighbours.chroma_4x4_neighbour(addr, blk, -1, 0));
                same(around.chroma_above(cur, blk), neighbours.chroma_4x4_neighbour(addr, blk, 0, -1));
            }
            assert_eq!(around.left().is_some(), neighbours.mb_a(addr).is_some());
            assert_eq!(around.above().is_some(), neighbours.mb_b(addr).is_some());
        });
    }
}
