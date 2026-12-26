//! VP9 motion vector prediction (spec 6.5): the candidate scan over the
//! neighbours and the previous frame, the mode context, the rounding and
//! clamping of the best candidates, and the candidates of the parts of a
//! block smaller than 8x8. The rule for using the previous frame's motion
//! vectors (7.2.6) is here too.

use super::header::FrameHeader;
use super::mode_info::{BlockInfo, BlockMvs, Mv};
use super::modes::ModeRow;
use super::tables::*;

/// MV_BORDER (section 3): how far past the frame edge a candidate may point,
/// in 1/8 samples.
const MV_BORDER: i32 = 128;
/// (BORDERINPIXELS - INTERP_EXTEND) << 3, the same limit for the final
/// predictions (6.5.12).
const BEST_MV_BORDER: i32 = (160 - 4) << 3;
/// COMPANDED_MVREF_THRESH (section 3).
const COMPANDED_MVREF_THRESH: i32 = 8;

/// What has to be known of the last decoded frame before its motion vectors
/// may be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LastFrame {
    pub width: u32,
    pub height: u32,
    pub shown: bool,
    pub intra_only: bool,
}

/// UsePrevFrameMvs (7.2.6). An intra frame leaves no motion vectors, so
/// whether it is excluded here makes no difference to the result.
pub fn use_prev_frame_mvs(header: &FrameHeader, last: &LastFrame) -> bool {
    header.width == last.width
        && header.height == last.height
        && last.shown
        && !last.intra_only
        && !header.error_resilient_mode
        && !header.frame_is_intra()
}

/// use_mv_hp( deltaMv ) (6.5.13): only short vectors have 1/8 sample
/// precision.
pub fn use_mv_hp(mv: Mv) -> bool {
    (i32::from(mv.row).abs() >> 3) < COMPANDED_MVREF_THRESH && (i32::from(mv.col).abs() >> 3) < COMPANDED_MVREF_THRESH
}

/// The block whose motion vectors are predicted, and where its candidates
/// come from.
pub struct MvSearch<'a> {
    /// The blocks of the block's own row of superblocks, and of the one above
    /// it. No candidate is further up.
    pub here: &'a ModeRow,
    pub above: Option<&'a ModeRow>,
    /// The previous frame's blocks around the same place, when
    /// UsePrevFrameMvs is 1.
    pub prev: Option<&'a ModeRow>,
    pub sign_bias: [bool; 4],
    pub mi_row: usize,
    pub mi_col: usize,
    pub mi_size: u8,
    pub mi_col_start: usize,
    pub mi_col_end: usize,
    pub mi_rows: usize,
    pub mi_cols: usize,
}

/// A block that may give a candidate.
type Candidate<'a> = (&'a BlockInfo, &'a BlockMvs);

/// RefListMv and RefMvCount, filled until `wanted` vectors are found.
struct RefList {
    mvs: [Mv; 2],
    count: usize,
    wanted: usize,
}

impl RefList {
    fn new(wanted: usize) -> Self {
        RefList {
            mvs: [Mv::default(); 2],
            count: 0,
            wanted,
        }
    }

    /// add_mv_ref_list( ) (6.5.6). Returns true once the list is full: the
    /// rest of the scan cannot change it.
    fn add(&mut self, mv: Mv) -> bool {
        if self.count < 2 && (self.count == 0 || mv != self.mvs[0]) {
            self.mvs[self.count] = mv;
            self.count += 1;
        }
        self.count >= self.wanted
    }
}

impl<'a> MvSearch<'a> {
    /// The block at candidate position `offset` (row, column), if
    /// is_inside( ) (6.5.2) allows it.
    #[inline(always)]
    fn candidate(&self, offset: [i8; 2]) -> Option<Candidate<'a>> {
        let row = self.mi_row.checked_add_signed(isize::from(offset[0]))?;
        let col = self.mi_col.checked_add_signed(isize::from(offset[1]))?;
        if row >= self.mi_rows || col < self.mi_col_start || col >= self.mi_col_end {
            return None;
        }
        let map = if row >= self.here.row { self.here } else { self.above? };
        Some(block_at(map, row, col))
    }

    /// ModeContext (6.5.1): how the first two neighbours were coded.
    pub fn mode_context(&self) -> usize {
        let counter: u8 = MV_REF_BLOCKS[usize::from(self.mi_size)][..2]
            .iter()
            .filter_map(|&offset| self.candidate(offset))
            .map(|(info, _)| MODE_2_COUNTER[usize::from(info.y_mode)])
            .sum();
        usize::from(COUNTER_TO_CONTEXT[usize::from(counter)])
    }

    /// find_mv_refs( refFrame, block ) (6.5.1) without its mode context.
    /// `block` is the 4x4 block asked for inside a block smaller than 8x8.
    /// Stops at `wanted` (1 or 2) vectors: the ones found so far are the
    /// same as those of a full scan.
    pub fn find_mv_refs(&self, ref_frame: u8, block: Option<usize>, wanted: usize) -> [Mv; 2] {
        let mut list = RefList::new(wanted);
        self.scan(ref_frame, block, &mut list);
        list.mvs.map(|mv| self.clamp(mv, MV_BORDER))
    }

    fn scan(&self, ref_frame: u8, block: Option<usize>, list: &mut RefList) {
        let search = &MV_REF_BLOCKS[usize::from(self.mi_size)];
        // The two nearest neighbours, by 4x4 block where asked for.
        for &offset in &search[..2] {
            let Some((info, mvs)) = self.candidate(offset) else {
                continue;
            };
            // get_sub_block_mv( ) (6.5.11)
            let sub_block = match block {
                Some(block) => usize::from(IDX_N_COLUMN_TO_SUBBLOCK[block][usize::from(offset[1] == 0)]),
                None => 3,
            };
            if let Some(j) = info.ref_frame.iter().position(|&frame| frame == ref_frame) {
                if list.add(mvs[sub_block][j]) {
                    return;
                }
            }
        }
        // if_same_ref_frame_add_mv( ) (6.5.7) for the others, then for the
        // same place in the previous frame.
        let same_ref = |(info, mvs): Candidate, list: &mut RefList| {
            match info.ref_frame.iter().position(|&frame| frame == ref_frame) {
                Some(j) => list.add(mvs[3][j]),
                None => false,
            }
        };
        for &offset in &search[2..] {
            if let Some(candidate) = self.candidate(offset) {
                if same_ref(candidate, list) {
                    return;
                }
            }
        }
        let prev = self.prev.map(|prev| block_at(prev, self.mi_row, self.mi_col));
        if let Some(prev) = prev {
            if same_ref(prev, list) {
                return;
            }
        }
        // Then the vectors to other references, in the same order.
        for &offset in search {
            if let Some(candidate) = self.candidate(offset) {
                if self.different_ref(candidate, ref_frame, list) {
                    return;
                }
            }
        }
        if let Some(prev) = prev {
            self.different_ref(prev, ref_frame, list);
        }
    }

    /// if_diff_ref_frame_add_mv( ) (6.5.8) with scale_mv( ) (6.5.9): the
    /// vectors to other references than `ref_frame`, turned around when the
    /// two references lie on opposite sides. Returns whether the list is
    /// full.
    fn different_ref(&self, (info, mvs): Candidate, ref_frame: u8, list: &mut RefList) -> bool {
        let refs = info.ref_frame;
        let mvs = mvs[3];
        let scaled = |j: usize| {
            if self.sign_bias[usize::from(refs[j])] != self.sign_bias[usize::from(ref_frame)] {
                mvs[j].negated()
            } else {
                mvs[j]
            }
        };
        if refs[0] > INTRA_FRAME && refs[0] != ref_frame && list.add(scaled(0)) {
            return true;
        }
        // The two vectors are compared as stored, before any is turned.
        refs[1] > INTRA_FRAME && refs[1] != ref_frame && mvs[0] != mvs[1] && list.add(scaled(1))
    }

    /// clamp_mv_row( ) and clamp_mv_col( ) (6.5.4, 6.5.5).
    fn clamp(&self, mv: Mv, border: i32) -> Mv {
        let high = i32::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[usize::from(self.mi_size)]);
        let wide = i32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(self.mi_size)]);
        // Distances in 1/8 samples: 64 for each 8x8 block.
        let limit = |value: i16, position: usize, size: i32, total: usize| {
            let to_start = -(position as i32 * 64);
            let to_end = (total as i32 - size - position as i32) * 64;
            i32::from(value).clamp(to_start - border, to_end + border) as i16
        };
        Mv {
            row: limit(mv.row, self.mi_row, high, self.mi_rows),
            col: limit(mv.col, self.mi_col, wide, self.mi_cols),
        }
    }

    /// find_best_ref_mvs( ) (6.5.12): NearestMv and NearMv of the whole
    /// block. The first is also BestMv.
    pub fn best_ref_mvs(&self, ref_frame: u8, allow_high_precision_mv: bool, wanted: usize) -> [Mv; 2] {
        self.find_mv_refs(ref_frame, None, wanted).map(|mv| {
            let mv = if allow_high_precision_mv && use_mv_hp(mv) {
                mv
            } else {
                // Odd values step towards zero.
                let even = |value: i16| if value & 1 == 1 { value - value.signum() } else { value };
                Mv {
                    row: even(mv.row),
                    col: even(mv.col),
                }
            };
            self.clamp(mv, BEST_MV_BORDER)
        })
    }

    /// append_sub8x8_mvs( block, refList ) (6.5.14): NearestMv and NearMv of
    /// one 4x4 block. `done` holds BlockMvs of the 4x4 blocks before it.
    pub fn sub8x8_mvs(&self, ref_frame: u8, block: usize, done: [Mv; 4]) -> [Mv; 2] {
        let list = self.find_mv_refs(ref_frame, Some(block), 2);
        // The candidates in order: the first is the nearest, and the first
        // of the others that differs from it is the near one.
        let (nearest, others): (Mv, [Mv; 4]) = match block {
            0 => return list,
            1 | 2 => (done[0], [list[0], list[1], done[0], done[0]]),
            _ => (done[2], [done[1], done[0], list[0], list[1]]),
        };
        let near = others.into_iter().find(|&mv| mv != nearest).unwrap_or_default();
        [nearest, near]
    }
}

#[inline(always)]
fn block_at(map: &ModeRow, row: usize, col: usize) -> Candidate<'_> {
    let at = map.index(row, col);
    (&map.blocks[at], &map.mvs[at])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(row: i16, col: i16) -> Mv {
        Mv { row, col }
    }

    /// A row of superblocks of 8x8 positions from (`row`, 0) on, covered by an
    /// intra block.
    fn superblock(row: usize) -> ModeRow {
        let mut map = ModeRow::default();
        map.begin(row, 0, 8, 8);
        let info = BlockInfo { mi_size: BLOCK_64X64, ..BlockInfo::default() };
        map.store(row, 0, info, BlockMvs::default());
        map
    }

    /// Stores an 8x8 block at (`row`, `col`).
    fn put(map: &mut ModeRow, row: usize, col: usize, y_mode: u8, ref_frame: [u8; 2], mvs: [Mv; 2]) {
        let info = BlockInfo {
            mi_size: BLOCK_8X8,
            y_mode,
            ref_frame,
            ..BlockInfo::default()
        };
        map.store(row, col, info, [mvs; 4]);
    }

    /// The search for an 8x8 block at (4, 4) of an 8x8 block frame.
    fn search<'a>(map: &'a ModeRow, prev: Option<&'a ModeRow>) -> MvSearch<'a> {
        MvSearch {
            here: map,
            above: None,
            prev,
            sign_bias: [false, false, false, true],
            mi_row: 4,
            mi_col: 4,
            mi_size: BLOCK_8X8,
            mi_col_start: 0,
            mi_col_end: 8,
            mi_rows: 8,
            mi_cols: 8,
        }
    }

    const LAST: [u8; 2] = [LAST_FRAME, 0];
    const GOLDEN: [u8; 2] = [GOLDEN_FRAME, 0];
    const ALTREF: [u8; 2] = [ALTREF_FRAME, 0];

    /// The candidate positions of an 8x8 block at (4, 4), in scan order.
    const POSITIONS: [(usize, usize); 8] = [(3, 4), (4, 3), (3, 3), (2, 4), (4, 2), (2, 3), (3, 2), (2, 2)];

    #[test]
    fn candidates_come_in_scan_order_and_stop_at_two() {
        // Every neighbour uses LAST_FRAME with a vector of its own.
        let mut map = superblock(0);
        for (i, &(row, col)) in POSITIONS.iter().enumerate() {
            put(&mut map, row, col, NEWMV, LAST, [mv(i as i16 + 1, 0), Mv::default()]);
        }
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 2), [mv(1, 0), mv(2, 0)]);
        // One wanted vector is the same first one.
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 1)[0], mv(1, 0));
        // Taking the neighbours away one by one moves the list along.
        for (i, &(row, col)) in POSITIONS.iter().enumerate().take(6) {
            put(&mut map, row, col, 0, [0, 0], [Mv::default(); 2]);
            let expected = [mv(i as i16 + 2, 0), mv(i as i16 + 3, 0)];
            assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 2), expected, "without {i}");
        }
        // Only the last one is left, then none.
        put(&mut map, 3, 2, 0, [0, 0], [Mv::default(); 2]);
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 2), [mv(8, 0), mv(0, 0)]);
        put(&mut map, 2, 2, 0, [0, 0], [Mv::default(); 2]);
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 2), [mv(0, 0), mv(0, 0)]);
    }

    #[test]
    fn equal_candidates_count_once() {
        let mut map = superblock(0);
        for (i, &(row, col)) in POSITIONS.iter().enumerate() {
            put(&mut map, row, col, NEWMV, LAST, [mv(if i < 5 { 7 } else { i as i16 }, 0), Mv::default()]);
        }
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 2), [mv(7, 0), mv(5, 0)]);
    }

    #[test]
    fn other_references_come_after_the_same_one_and_the_previous_frame() {
        let mut map = superblock(0);
        // The nearest neighbour uses another reference, one further on the
        // same reference, second in its list.
        put(&mut map, 3, 4, NEWMV, GOLDEN, [mv(10, 20), Mv::default()]);
        put(&mut map, 2, 3, NEWMV, [GOLDEN_FRAME, LAST_FRAME], [mv(30, 0), mv(40, 0)]);
        let mut prev = superblock(0);
        put(&mut prev, 4, 4, NEWMV, LAST, [mv(50, 0), Mv::default()]);
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 2), [mv(40, 0), mv(10, 20)]);
        assert_eq!(search(&map, Some(&prev)).find_mv_refs(LAST_FRAME, None, 2), [mv(40, 0), mv(50, 0)]);
        // The previous frame's vector to another reference is the last
        // resort.
        let mut prev = superblock(0);
        put(&mut prev, 4, 4, NEWMV, GOLDEN, [mv(60, 0), Mv::default()]);
        assert_eq!(search(&map, Some(&prev)).find_mv_refs(LAST_FRAME, None, 2), [mv(40, 0), mv(10, 20)]);
        let empty = superblock(0);
        assert_eq!(search(&empty, Some(&prev)).find_mv_refs(LAST_FRAME, None, 2), [mv(60, 0), mv(0, 0)]);
    }

    #[test]
    fn vectors_to_the_other_side_are_negated() {
        // ALTREF_FRAME has the opposite sign bias of the other two.
        let mut map = superblock(0);
        put(&mut map, 3, 4, NEWMV, ALTREF, [mv(10, -20), Mv::default()]);
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 1)[0], mv(-10, 20));
        assert_eq!(search(&map, None).find_mv_refs(ALTREF_FRAME, None, 1)[0], mv(10, -20));
        put(&mut map, 3, 4, NEWMV, GOLDEN, [mv(10, -20), Mv::default()]);
        assert_eq!(search(&map, None).find_mv_refs(LAST_FRAME, None, 1)[0], mv(10, -20));
        assert_eq!(search(&map, None).find_mv_refs(ALTREF_FRAME, None, 1)[0], mv(-10, 20));
        // Both vectors of a compound block, compared before any is turned:
        // equal ones give a single candidate even though the signs differ.
        put(&mut map, 3, 4, NEWMV, [LAST_FRAME, ALTREF_FRAME], [mv(10, 0), mv(10, 0)]);
        assert_eq!(search(&map, None).find_mv_refs(GOLDEN_FRAME, None, 2), [mv(10, 0), mv(0, 0)]);
        put(&mut map, 3, 4, NEWMV, [LAST_FRAME, ALTREF_FRAME], [mv(10, 0), mv(12, 0)]);
        assert_eq!(search(&map, None).find_mv_refs(GOLDEN_FRAME, None, 2), [mv(10, 0), mv(-12, 0)]);
        // The previous frame's vector is turned by this frame's biases.
        let empty = superblock(0);
        let mut prev = superblock(0);
        put(&mut prev, 4, 4, NEWMV, ALTREF, [mv(9, 9), Mv::default()]);
        assert_eq!(search(&empty, Some(&prev)).find_mv_refs(LAST_FRAME, None, 1)[0], mv(-9, -9));
    }

    #[test]
    fn neighbours_outside_the_tile_are_not_used() {
        let mut map = superblock(0);
        for (i, &(row, col)) in POSITIONS.iter().enumerate() {
            put(&mut map, row, col, NEWMV, LAST, [mv(i as i16 + 1, 0), Mv::default()]);
        }
        // The tile starts at the block: only the two above are left.
        let tile = MvSearch {
            mi_col_start: 4,
            ..search(&map, None)
        };
        assert_eq!(tile.find_mv_refs(LAST_FRAME, None, 2), [mv(1, 0), mv(4, 0)]);
        // At the top of the frame there is nothing above.
        let top = MvSearch {
            mi_row: 0,
            ..search(&map, None)
        };
        assert_eq!(top.find_mv_refs(LAST_FRAME, None, 2), [mv(0, 0), mv(0, 0)]);
    }

    /// A block on the first line of a row of superblocks: its candidates are
    /// in two rows.
    #[test]
    fn candidates_come_from_the_row_above_too() {
        let (mut above, mut here) = (superblock(0), superblock(8));
        for (i, &(row, col)) in POSITIONS.iter().enumerate() {
            let map = if row < 4 { &mut above } else { &mut here };
            put(map, row + 4, col, NEWMV, LAST, [mv(i as i16 + 1, 0), Mv::default()]);
        }
        let search = |above| MvSearch {
            above,
            mi_row: 8,
            mi_rows: 16,
            ..search(&here, None)
        };
        assert_eq!(search(Some(&above)).find_mv_refs(LAST_FRAME, None, 2), [mv(1, 0), mv(2, 0)]);
        // Without it only the two to the left are there.
        assert_eq!(search(None).find_mv_refs(LAST_FRAME, None, 2), [mv(2, 0), mv(5, 0)]);
    }

    #[test]
    fn mode_context_counts_the_two_nearest_neighbours() {
        let mut map = superblock(0);
        let mut context = |above: u8, left: u8| {
            put(&mut map, 3, 4, above, LAST, [Mv::default(); 2]);
            put(&mut map, 4, 3, left, LAST, [Mv::default(); 2]);
            search(&map, None).mode_context()
        };
        // BOTH_PREDICTED 2, NEW_PLUS_NON_INTRA 3, BOTH_NEW 4,
        // ZERO_PLUS_PREDICTED 1, BOTH_ZERO 0, INTRA_PLUS_NON_INTRA 5,
        // BOTH_INTRA 6.
        assert_eq!(context(NEARESTMV, NEARMV), 2);
        assert_eq!(context(NEWMV, NEARMV), 3);
        assert_eq!(context(NEWMV, NEWMV), 4);
        assert_eq!(context(NEARMV, ZEROMV), 1);
        assert_eq!(context(NEWMV, ZEROMV), 3);
        assert_eq!(context(ZEROMV, ZEROMV), 0);
        assert_eq!(context(3, NEARESTMV), 5);
        assert_eq!(context(ZEROMV, 9), 5);
        assert_eq!(context(0, 1), 6);
    }

    #[test]
    fn best_vectors_lose_the_eighth_unless_short() {
        let mut map = superblock(0);
        put(&mut map, 3, 4, NEWMV, LAST, [mv(-13, 63), Mv::default()]);
        put(&mut map, 4, 3, NEWMV, LAST, [mv(-13, 65), Mv::default()]);
        // 63 is under 8 whole samples, 65 is not. Odd values step to zero.
        let best = search(&map, None).best_ref_mvs(LAST_FRAME, true, 2);
        assert_eq!(best, [mv(-13, 63), mv(-12, 64)]);
        let best = search(&map, None).best_ref_mvs(LAST_FRAME, false, 2);
        assert_eq!(best, [mv(-12, 62), mv(-12, 64)]);
    }

    #[test]
    fn candidates_are_clamped_to_the_frame() {
        let mut map = superblock(0);
        put(&mut map, 3, 4, NEWMV, LAST, [mv(-3000, 3000), Mv::default()]);
        // Up: 4 blocks of 64 and 128 more. Right: 3 blocks to the edge.
        let list = search(&map, None).find_mv_refs(LAST_FRAME, None, 1);
        assert_eq!(list[0], mv(-256 - 128, 192 + 128));
    }

    #[test]
    fn candidates_inside_a_split_block() {
        // The neighbours are split too, with a vector for each 4x4 block.
        let split = |base: i16| std::array::from_fn(|i| [mv(base + i as i16, 0), Mv::default()]);
        let info = BlockInfo {
            mi_size: BLOCK_4X4,
            y_mode: NEWMV,
            ref_frame: LAST,
            ..BlockInfo::default()
        };
        let mut map = superblock(0);
        map.store(3, 4, info, split(10));
        map.store(4, 3, info, split(20));
        let split_search = MvSearch {
            mi_size: BLOCK_4X4,
            ..search(&map, None)
        };
        // Block 0 sees block 2 of the one above, and block 1 of the left.
        assert_eq!(split_search.sub8x8_mvs(LAST_FRAME, 0, [Mv::default(); 4]), [mv(12, 0), mv(21, 0)]);
        // Block 1 starts with block 0's vector, then block 3 above.
        let done = [mv(1, 1), Mv::default(), Mv::default(), Mv::default()];
        assert_eq!(split_search.sub8x8_mvs(LAST_FRAME, 1, done), [mv(1, 1), mv(13, 0)]);
        // Equal vectors are passed over: here the first of the scan.
        let done = [mv(13, 0), Mv::default(), Mv::default(), Mv::default()];
        assert_eq!(split_search.sub8x8_mvs(LAST_FRAME, 1, done), [mv(13, 0), mv(21, 0)]);
        // Block 3 takes block 2, then block 1, then block 0, then the scan.
        let done = [mv(1, 1), mv(2, 2), mv(3, 3), Mv::default()];
        assert_eq!(split_search.sub8x8_mvs(LAST_FRAME, 3, done), [mv(3, 3), mv(2, 2)]);
        let done = [mv(1, 1), mv(3, 3), mv(3, 3), Mv::default()];
        assert_eq!(split_search.sub8x8_mvs(LAST_FRAME, 3, done), [mv(3, 3), mv(1, 1)]);
        let done = [mv(3, 3); 4];
        assert_eq!(split_search.sub8x8_mvs(LAST_FRAME, 3, done), [mv(3, 3), mv(13, 0)]);
    }

    /// An inter frame header of 176x144.
    fn inter_header() -> FrameHeader {
        // A key frame header, changed into an inter frame.
        let data = [0x82, 0x49, 0x83, 0x42, 0x00, 0x0a, 0xf0, 0x08, 0xf0, 0, 0, 0, 0, 0x01, 0, 0];
        let state = crate::codec::vp9::header::HeaderState::default();
        match crate::codec::vp9::header::parse_uncompressed_header(&data, &state, &[None; 8]) {
            Ok(crate::codec::vp9::header::HeaderOutcome::Frame(mut header)) => {
                header.key_frame = false;
                (header.width, header.height) = (176, 144);
                *header
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn previous_vectors_need_every_condition() {
        let header = inter_header();
        assert!(!header.error_resilient_mode && !header.frame_is_intra());
        let last = LastFrame {
            width: 176,
            height: 144,
            shown: true,
            intra_only: false,
        };
        assert!(use_prev_frame_mvs(&header, &last));
        assert!(!use_prev_frame_mvs(&header, &LastFrame { width: 168, ..last }));
        assert!(!use_prev_frame_mvs(&header, &LastFrame { height: 152, ..last }));
        assert!(!use_prev_frame_mvs(&header, &LastFrame { shown: false, ..last }));
        assert!(!use_prev_frame_mvs(&header, &LastFrame { intra_only: true, ..last }));
        let mut resilient = header.clone();
        resilient.error_resilient_mode = true;
        assert!(!use_prev_frame_mvs(&resilient, &last));
        let mut intra = header;
        intra.intra_only = true;
        assert!(!use_prev_frame_mvs(&intra, &last));
    }
}
