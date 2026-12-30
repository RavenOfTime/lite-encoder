//! What is said of a superblock, in the order of the standard (6.4.3 on).
//!
//! It is not written at once, but put down as symbols: the place of a
//! probability (see [`super::places`]) and the bit that is coded with it. The
//! probabilities come later, when the whole picture is decided.

use super::levels::scan;
use super::places::{self, coef_context, Uses};
use super::prices::token;
use crate::codec::vp9::header::{CompoundRefs, CompressedHeader, FrameHeader, ReferenceMode, TX_MODE_SELECT};
use crate::codec::vp9::intra::DC_PRED;
use crate::codec::vp9::mode_info::{BlockInfo, Mv, Neighbours};
use crate::codec::vp9::modes::ModeRow;
use crate::codec::vp9::mvpred::use_mv_hp;
use crate::codec::vp9::parse::uv_tx_size;
use crate::codec::vp9::probs::Counts;
use crate::codec::vp9::tables::*;

/// What a block's contexts know of the blocks above and to the left of it, for
/// one superblock.
#[derive(Clone, Copy, Default)]
pub(super) struct Around {
    /// For each plane, whether a row or column of 4x4 blocks ends with
    /// coefficients. Always 0 outside the picture.
    pub(super) above: [[u8; 16]; 3],
    pub(super) left: [[u8; 16]; 3],
    /// How small the blocks are, see [`Around::partition_context`].
    pub(super) partition_above: [u8; 8],
    pub(super) partition_left: [u8; 8],
}

impl Around {
    /// The context of the partition of a square of `1 << log2` positions.
    #[inline(always)]
    pub(super) fn partition_context(&self, row: usize, col: usize, log2: usize) -> usize {
        // Blocks begin at multiples of their size, so the first position tells
        // as much as all of them together.
        let small = |sizes: &[u8]| usize::from(sizes.iter().fold(0, |all, &size| all | size) >> (3 - log2) & 1);
        let along = |at: usize| (at & 7)..(at & 7) + (1 << log2);
        log2 * 4 + small(&self.partition_left[along(row)]) * 2 + small(&self.partition_above[along(col)])
    }

    /// Remembers a block, or the two or four that share a square of `positions`.
    pub(super) fn partitioned(&mut self, row: usize, col: usize, positions: usize, size: u8) {
        let size = usize::from(size);
        self.partition_above[col & 7..][..positions].fill(15 >> B_WIDTH_LOG2_LOOKUP[size]);
        self.partition_left[row & 7..][..positions].fill(15 >> B_HEIGHT_LOG2_LOOKUP[size]);
    }

    /// The first context of a transform block at column `x` and row `y`, in 4x4
    /// blocks from the start of the superblock.
    #[inline(always)]
    pub(super) fn coefficients(&self, plane: usize, x: usize, y: usize, step: usize) -> usize {
        let any = |line: &[u8]| usize::from(line.iter().any(|&nonzero| nonzero != 0));
        any(&self.above[plane][x..x + step]) + any(&self.left[plane][y..y + step])
    }

    /// Remembers whether it has any. `room` is how many 4x4 blocks there are up
    /// to the edges of the picture, to the right and down.
    #[inline(always)]
    pub(super) fn coded(&mut self, plane: usize, x: usize, y: usize, step: usize, any: bool, room: (usize, usize)) {
        for (line, at, room) in [(&mut self.above, x, room.0), (&mut self.left, y, room.1)] {
            for (i, out) in line[plane][at..at + step].iter_mut().enumerate() {
                *out = u8::from(any && i < room);
            }
        }
    }

    /// A block without any.
    pub(super) fn skipped(&mut self, info: &BlockInfo, row: usize, col: usize) {
        for plane in 0..3 {
            let sub = usize::from(plane > 0);
            let (wide, high) = size_in_plane(info.mi_size, plane);
            self.above[plane][((col & 7) * 2) >> sub..][..wide].fill(0);
            self.left[plane][((row & 7) * 2) >> sub..][..high].fill(0);
        }
    }
}

/// The width and the height of a block in 4x4 blocks of a plane.
#[inline(always)]
pub(super) fn size_in_plane(size: u8, plane: usize) -> (usize, usize) {
    let size = usize::from(size.max(BLOCK_8X8));
    let sub = u32::from(plane > 0);
    let wide = NUM_4X4_BLOCKS_WIDE_LOOKUP[size] >> sub;
    let high = NUM_4X4_BLOCKS_HIGH_LOOKUP[size] >> sub;
    (wide.into(), high.into())
}

/// The type of the transform of a luma block that is predicted with this mode,
/// or of any other block.
#[inline(always)]
pub(super) fn transform_type(plane: usize, tx_size: u8, info: &BlockInfo, index: usize) -> u8 {
    if plane > 0 || tx_size == 3 || info.is_inter() {
        DCT_DCT
    } else {
        MODE2TXFM_MAP[usize::from(info.luma_mode(index))]
    }
}

/// What there is to say of an inter block apart from its [`BlockInfo`].
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Note {
    /// The context of its mode.
    pub(super) context: u8,
    /// The modes of the four 4x4 blocks.
    pub(super) modes: [u8; 4],
    /// The vectors that new ones are told from.
    pub(super) best: [Mv; 2],
}

/// The coefficients of the blocks of a superblock, and the notes, in coding
/// order.
#[derive(Default, Clone)]
pub(super) struct Parts {
    /// How many levels each transform block has. Those outside the picture and
    /// in skipped blocks are left out.
    pub(super) ends: Vec<u16>,
    pub(super) levels: Vec<i16>,
    pub(super) notes: Vec<Note>,
}

impl Parts {
    pub(super) fn clear(&mut self) {
        self.ends.clear();
        self.levels.clear();
        self.notes.clear();
    }
}

/// What the decoder counts without a bit that says it.
#[derive(Clone, Default)]
pub(super) struct Unsaid {
    partition: [[u32; 4]; 16],
    /// Vectors without an eighth: for rows and columns, whether they are
    /// shorter than two samples.
    eighths: [[u32; 2]; 2],
}

impl Unsaid {
    pub(super) fn add(&mut self, other: &Unsaid) {
        for (to, from) in self.partition.as_flattened_mut().iter_mut().zip(other.partition.as_flattened()) {
            *to += from;
        }
        for (to, from) in self.eighths.as_flattened_mut().iter_mut().zip(other.eighths.as_flattened()) {
            *to += from;
        }
    }
}

/// What holds for a whole picture.
pub(super) struct Rules {
    pub(super) header: FrameHeader,
    pub(super) says: CompressedHeader,
    pub(super) compound: CompoundRefs,
    pub(super) mi_rows: usize,
    pub(super) mi_cols: usize,
}

/// Puts down a superblock.
pub(super) struct Scribe<'a> {
    pub(super) rules: &'a Rules,
    pub(super) tape: &'a mut Vec<u16>,
    pub(super) unsaid: &'a mut Unsaid,
    pub(super) around: &'a mut Around,
    /// The blocks of this row of superblocks and of the one above.
    pub(super) here: &'a ModeRow,
    pub(super) above: Option<&'a ModeRow>,
    /// What is still to be used of the superblock's parts.
    pub(super) ends: &'a [u16],
    pub(super) levels: &'a [i16],
    pub(super) notes: &'a [Note],
}

/// The blocks above and to the left of a position. `first_col` is where the
/// tile begins.
#[inline(always)]
pub(super) fn neighbours(here: &ModeRow, above: Option<&ModeRow>, row: usize, col: usize) -> Neighbours {
    Neighbours {
        above: if row > here.row { Some(*here.block(row - 1, col)) } else { above.map(|map| *map.block(row - 1, col)) },
        left: (col > here.col).then(|| *here.block(row, col - 1)),
    }
}

impl Scribe<'_> {
    #[inline(always)]
    fn say(&mut self, place: usize, value: bool) {
        self.tape.push((place << 1) as u16 | u16::from(value));
    }

    /// A value from a tree whose first probability is at `place`.
    fn tree(&mut self, tree: &[i8], place: usize, value: u8) {
        // From the leaf up to the root, and then the other way round.
        let mut path = [0u8; 16];
        let mut length = 0;
        let mut at = tree.iter().position(|&next| next <= 0 && next.unsigned_abs() == value).unwrap_or(0);
        loop {
            path[length] = at as u8;
            length += 1;
            if at < 2 {
                break;
            }
            at = tree.iter().position(|&next| next > 0 && next as usize == at & !1).unwrap_or(0);
        }
        for &at in path[..length].iter().rev() {
            self.say(place + usize::from(at >> 1), at & 1 == 1);
        }
    }

    /// The partition of a square of `1 << log2` positions, and all that is in
    /// it.
    pub(super) fn square(&mut self, row: usize, col: usize, log2: usize) {
        let (mi_rows, mi_cols) = (self.rules.mi_rows, self.rules.mi_cols);
        if row >= mi_rows || col >= mi_cols {
            return;
        }
        let half = 1 << log2 >> 1;
        let (has_rows, has_cols) = (row + half < mi_rows, col + half < mi_cols);
        let size = self.here.block(row, col).mi_size;
        let wide = usize::from(NUM_4X4_BLOCKS_WIDE_LOOKUP[usize::from(size)]);
        let high = usize::from(NUM_4X4_BLOCKS_HIGH_LOOKUP[usize::from(size)]);
        let partition = match (wide == 2 << log2, high == 2 << log2) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let context = self.around.partition_context(row, col, log2);
        let intra = self.rules.header.frame_is_intra();
        let place = context * 3 + if intra { places::KF_PARTITION } else { places::PARTITION };
        match (has_rows, has_cols) {
            (true, true) => self.tree(&PARTITION_TREE, place, partition),
            (false, true) => self.say(place + 1, partition == 3),
            (true, false) => self.say(place + 2, partition == 3),
            (false, false) => {}
        }
        self.unsaid.partition[context][usize::from(partition)] += 1;
        if partition == 3 && log2 > 0 {
            for (row, col) in [(row, col), (row, col + half), (row + half, col), (row + half, col + half)] {
                self.square(row, col, log2 - 1);
            }
            return;
        }
        self.block(row, col);
        if log2 > 0 {
            if partition == 1 && has_rows {
                self.block(row + half, col);
            } else if partition == 2 && has_cols {
                self.block(row, col + half);
            }
        }
        self.around.partitioned(row, col, 1 << log2, size);
    }

    fn block(&mut self, row: usize, col: usize) {
        let info = *self.here.block(row, col);
        let header = &self.rules.header;
        let near = neighbours(self.here, self.above, row, col);
        if header.segmentation.enabled && header.segmentation.update_map {
            self.tree(&SEGMENT_TREE, places::SEGMENT_TREE, info.segment_id);
        }
        self.say(places::SKIP + near.skip_ctx(), info.skip);
        let intra = header.frame_is_intra();
        if !intra {
            self.say(places::IS_INTER + near.is_inter_ctx(), info.is_inter());
        }
        let largest = MAX_TXSIZE_LOOKUP[usize::from(info.mi_size)];
        let chosen = self.rules.says.tx_mode == TX_MODE_SELECT && info.mi_size >= BLOCK_8X8;
        if chosen && !(info.skip && info.is_inter()) {
            let tree: &[i8] = match largest {
                3 => &TX_SIZE_32_TREE,
                2 => &TX_SIZE_16_TREE,
                _ => &TX_SIZE_8_TREE,
            };
            let context = near.tx_size_ctx(largest);
            self.tree(tree, places::TX + (usize::from(largest) * 2 + context) * 3, info.tx_size);
        }
        if intra {
            self.key_modes(&info, &near);
        } else if info.is_inter() {
            self.inter_modes(&info, &near, row, col);
        } else {
            self.intra_modes(&info);
        }
        if !intra {
            // Every block has one, so that they are easy to match.
            self.notes = &self.notes[1..];
        }
        if info.skip {
            self.around.skipped(&info, row, col);
        } else {
            self.residual(&info, row, col);
        }
    }

    /// Calls `f` for each of the four 4x4 blocks that say something of their
    /// own, or once for a larger block.
    fn sub_blocks(size: u8, mut f: impl FnMut(usize)) {
        if size >= BLOCK_8X8 {
            return f(3);
        }
        for y in (0..2).step_by(NUM_4X4_BLOCKS_HIGH_LOOKUP[usize::from(size)].into()) {
            for x in (0..2).step_by(NUM_4X4_BLOCKS_WIDE_LOOKUP[usize::from(size)].into()) {
                f(2 * y + x);
            }
        }
    }

    fn key_modes(&mut self, info: &BlockInfo, near: &Neighbours) {
        let modes_of = |block: Option<BlockInfo>| block.map_or([DC_PRED; 4], |block| block.sub_modes);
        let (above, left) = (modes_of(near.above), modes_of(near.left));
        let modes = info.sub_modes;
        Self::sub_blocks(info.mi_size, |i| {
            let (above, left) = if info.mi_size >= BLOCK_8X8 {
                (above[2], left[1])
            } else {
                (if i > 1 { modes[i - 2] } else { above[2 + i] }, if i % 2 == 1 { modes[i - 1] } else { left[i + 1] })
            };
            let place = places::KF_Y_MODE + (usize::from(above) * 10 + usize::from(left)) * 9;
            self.tree(&INTRA_MODE_TREE, place, modes[i]);
        });
        self.tree(&INTRA_MODE_TREE, places::KF_UV_MODE + usize::from(info.y_mode) * 9, info.uv_mode);
    }

    /// An intra block in a picture with others.
    fn intra_modes(&mut self, info: &BlockInfo) {
        let group = if info.mi_size < BLOCK_8X8 { 0 } else { SIZE_GROUP_LOOKUP[usize::from(info.mi_size)] };
        Self::sub_blocks(info.mi_size, |i| {
            self.tree(&INTRA_MODE_TREE, places::Y_MODE + usize::from(group) * 9, info.sub_modes[i]);
        });
        self.tree(&INTRA_MODE_TREE, places::UV_MODE + usize::from(info.y_mode) * 9, info.uv_mode);
    }

    fn inter_modes(&mut self, info: &BlockInfo, near: &Neighbours, row: usize, col: usize) {
        self.references(info, near);
        let note = self.notes[0];
        let place = places::INTER_MODE + usize::from(note.context) * 3;
        if info.mi_size >= BLOCK_8X8 {
            self.tree(&INTER_MODE_TREE, place, info.y_mode - NEARESTMV);
        }
        if self.rules.header.interpolation_filter == SWITCHABLE {
            let context = near.interp_filter_ctx();
            self.tree(&INTERP_FILTER_TREE, places::INTERP_FILTER + context * 2, info.interp_filter);
        }
        let mvs = self.here.mvs[self.here.index(row, col)];
        let lists = 1 + usize::from(info.ref_frame[1] > INTRA_FRAME);
        Self::sub_blocks(info.mi_size, |i| {
            let mode = if info.mi_size >= BLOCK_8X8 {
                info.y_mode
            } else {
                self.tree(&INTER_MODE_TREE, place, note.modes[i] - NEARESTMV);
                note.modes[i]
            };
            if mode == NEWMV {
                for (mv, best) in mvs[i].iter().zip(note.best).take(lists) {
                    self.vector(*mv, best);
                }
            }
        });
    }

    fn references(&mut self, info: &BlockInfo, near: &Neighbours) {
        let Rules { says, compound, header, .. } = self.rules;
        let is_compound = info.ref_frame[1] > INTRA_FRAME;
        if says.reference_mode == ReferenceMode::Select {
            self.say(places::COMP_MODE + near.comp_mode_ctx(compound.fixed), is_compound);
        }
        if is_compound {
            let var = 1 - usize::from(header.ref_frame_sign_bias[usize::from(compound.fixed)]);
            let context = near.comp_ref_ctx(compound, var);
            self.say(places::COMP_REF + context, info.ref_frame[var] == compound.var[1]);
            return;
        }
        let last = info.ref_frame[0] == LAST_FRAME;
        self.say(places::SINGLE_REF + near.single_ref_p1_ctx() * 2, !last);
        if !last {
            self.say(places::SINGLE_REF + near.single_ref_p2_ctx() * 2 + 1, info.ref_frame[0] == ALTREF_FRAME);
        }
    }

    /// A new vector, told by how far it is from the predicted one (6.4.19).
    fn vector(&mut self, mv: Mv, best: Mv) {
        let high_precision = self.rules.header.allow_high_precision_mv && use_mv_hp(best);
        let apart = [i32::from(mv.row) - i32::from(best.row), i32::from(mv.col) - i32::from(best.col)];
        let joint = u8::from(apart[0] != 0) * 2 + u8::from(apart[1] != 0);
        self.tree(&MV_JOINT_TREE, places::MV_JOINT, joint);
        for (comp, apart) in apart.into_iter().enumerate().filter(|(_, apart)| *apart != 0) {
            self.say(places::MV_SIGN + comp, apart < 0);
            let rest = apart.unsigned_abs() as usize - 1;
            let (whole, quarters, eighth) = (rest >> 3, (rest >> 1 & 3) as u8, rest & 1 == 1);
            debug_assert!(high_precision || eighth, "{mv:?} from {best:?}");
            // Class 0 is for up to 1 whole sample, and the others begin at
            // powers of 2.
            let class = whole.max(1).ilog2() as usize;
            self.tree(&MV_CLASS_TREE, places::MV_CLASS + comp * 10, class as u8);
            if class == 0 {
                self.say(places::MV_CLASS0_BIT + comp, whole == 1);
                self.tree(&MV_FR_TREE, places::MV_CLASS0_FR + (comp * 2 + whole) * 3, quarters);
            } else {
                for i in 0..class {
                    self.say(places::MV_BITS + comp * 10 + i, whole >> i & 1 == 1);
                }
                self.tree(&MV_FR_TREE, places::MV_FR + comp * 3, quarters);
            }
            if high_precision {
                self.say(comp + if class == 0 { places::MV_CLASS0_HP } else { places::MV_HP }, eighth);
            } else {
                self.unsaid.eighths[comp][usize::from(class > 0)] += 1;
            }
        }
    }

    fn residual(&mut self, info: &BlockInfo, row: usize, col: usize) {
        let inter = info.is_inter();
        for plane in 0..3 {
            let sub = usize::from(plane > 0);
            let tx_size = if plane == 0 { info.tx_size } else { uv_tx_size(info) };
            let step = 1 << tx_size;
            let (wide, high) = size_in_plane(info.mi_size, plane);
            let (left, top) = (((col & 7) * 2) >> sub, ((row & 7) * 2) >> sub);
            let max_x = ((self.rules.mi_cols - (col & !7)) * 2) >> sub;
            let max_y = ((self.rules.mi_rows - (row & !7)) * 2) >> sub;
            for y in (0..high).step_by(step) {
                for x in (0..wide).step_by(step) {
                    let (x4, y4) = (left + x, top + y);
                    let mut any = false;
                    if x4 < max_x && y4 < max_y {
                        let context = self.around.coefficients(plane, x4, y4, step);
                        let tx_type = transform_type(plane, tx_size, info, 2 * y + x);
                        any = self.tokens(tx_size, tx_type, sub, inter.into(), context);
                    }
                    let room = (max_x.saturating_sub(x4), max_y.saturating_sub(y4));
                    self.around.coded(plane, x4, y4, step, any, room);
                }
            }
        }
    }

    /// The levels of a transform block (6.4.24). Returns whether there are any.
    fn tokens(&mut self, tx_size: u8, tx_type: u8, chroma: usize, inter: usize, mut context: usize) -> bool {
        let (&end, ends) = self.ends.split_first().expect("one for each transform block");
        self.ends = ends;
        let (levels, rest) = self.levels.split_at(end.into());
        self.levels = rest;
        let steps = &scan(tx_size, tx_type).steps;
        let group = coef_context(tx_size.into(), chroma, inter, 0, 0);
        let place_at = |band: u8, context: usize| places::COEF + (group + usize::from(band) * 6 + context) * places::COEF_NODES;
        let mut sizes = [0u8; 1024];
        let mut after_zero = false;
        for (i, (&level, step)) in levels.iter().zip(steps).enumerate() {
            if i > 0 {
                let [a, b] = step.around.map(|place| usize::from(sizes[usize::from(place) & 1023]));
                context = (1 + a + b) >> 1;
            }
            let place = place_at(step.band, context);
            if !after_zero {
                self.say(place, true);
            }
            after_zero = level == 0;
            self.say(place + 1, level != 0);
            if level == 0 {
                continue;
            }
            let size = u32::from(level.unsigned_abs());
            let token = token(size);
            sizes[usize::from(step.place) & 1023] = ENERGY_CLASS[token];
            self.say(place + 2, token > 1);
            if token > 1 {
                self.large(place + 3, token, size);
            }
            self.say(places::EVEN, level < 0);
        }
        if let Some(step) = steps.get(levels.len()) {
            if !levels.is_empty() {
                let [a, b] = step.around.map(|place| usize::from(sizes[usize::from(place) & 1023]));
                context = (1 + a + b) >> 1;
            }
            self.say(place_at(step.band, context), false);
        }
        end > 0
    }

    /// The rest of a token above 1 (9.3.1), and the bits after it.
    fn large(&mut self, place: usize, token: usize, size: u32) {
        self.say(place, token > 4);
        match token {
            2..=4 => {
                self.say(place + 1, token > 2);
                if token > 2 {
                    self.say(place + 2, token > 3);
                }
            }
            5 | 6 => {
                self.say(place + 3, false);
                self.say(place + 4, token == 6);
            }
            _ => {
                self.say(place + 3, true);
                self.say(place + 5, token > 8);
                self.say(place + if token > 8 { 7 } else { 6 }, token.is_multiple_of(2));
            }
        }
        let [category, count, base] = EXTRA_BITS[token].map(usize::from);
        let extra = size as usize - base;
        for i in 0..count {
            self.say(places::EXTRA_BITS + category * 14 + i, extra >> (count - 1 - i) & 1 == 1);
        }
    }
}

/// What the decoder has counted in a picture (9.3.4).
pub(super) fn counts(uses: &Uses, unsaid: &Unsaid) -> Box<Counts> {
    fn leaves(uses: &Uses, tree: &[i8], place: usize, out: &mut [u32]) {
        for (at, &next) in tree.iter().enumerate() {
            if next <= 0 {
                out[usize::from(next.unsigned_abs())] = uses.get(place + at / 2)[at % 2];
            }
        }
    }
    let mut counts = Counts::new();
    let tokens = counts.token.as_flattened_mut().as_flattened_mut().as_flattened_mut().as_flattened_mut();
    let more = counts.more_coefs.as_flattened_mut().as_flattened_mut().as_flattened_mut().as_flattened_mut();
    for (i, (token, more)) in tokens.iter_mut().zip(more).enumerate() {
        let place = places::COEF + i * places::COEF_NODES;
        *more = uses.get(place);
        *token = [uses.get(place + 1)[0], uses.get(place + 2)[0], uses.get(place + 2)[1]];
    }
    for (i, out) in counts.y_mode.iter_mut().enumerate() {
        leaves(uses, &INTRA_MODE_TREE, places::Y_MODE + i * 9, out);
    }
    for (i, out) in counts.uv_mode.iter_mut().enumerate() {
        leaves(uses, &INTRA_MODE_TREE, places::UV_MODE + i * 9, out);
    }
    counts.partition = unsaid.partition;
    for (i, out) in counts.interp_filter.iter_mut().enumerate() {
        leaves(uses, &INTERP_FILTER_TREE, places::INTERP_FILTER + i * 2, out);
    }
    for (i, out) in counts.inter_mode.iter_mut().enumerate() {
        leaves(uses, &INTER_MODE_TREE, places::INTER_MODE + i * 3, out);
    }
    for (max, tree) in [&TX_SIZE_8_TREE[..], &TX_SIZE_16_TREE, &TX_SIZE_32_TREE].into_iter().enumerate() {
        for (context, out) in counts.tx[max + 1].iter_mut().enumerate() {
            leaves(uses, tree, places::TX + ((max + 1) * 2 + context) * 3, out);
        }
    }
    let pairs = |place: usize, out: &mut [[u32; 2]]| {
        for (i, out) in out.iter_mut().enumerate() {
            *out = uses.get(place + i);
        }
    };
    pairs(places::IS_INTER, &mut counts.is_inter);
    pairs(places::COMP_MODE, &mut counts.comp_mode);
    pairs(places::SINGLE_REF, counts.single_ref.as_flattened_mut());
    pairs(places::COMP_REF, &mut counts.comp_ref);
    pairs(places::SKIP, &mut counts.skip);
    leaves(uses, &MV_JOINT_TREE, places::MV_JOINT, &mut counts.mv_joint);
    for (comp, out) in counts.mv.iter_mut().enumerate() {
        out.sign = uses.get(places::MV_SIGN + comp);
        leaves(uses, &MV_CLASS_TREE, places::MV_CLASS + comp * 10, &mut out.class);
        out.class0_bit = uses.get(places::MV_CLASS0_BIT + comp);
        pairs(places::MV_BITS + comp * 10, &mut out.bits);
        for (i, out) in out.class0_fr.iter_mut().enumerate() {
            leaves(uses, &MV_FR_TREE, places::MV_CLASS0_FR + (comp * 2 + i) * 3, out);
        }
        leaves(uses, &MV_FR_TREE, places::MV_FR + comp * 3, &mut out.fr);
        out.class0_hp = uses.get(places::MV_CLASS0_HP + comp);
        out.hp = uses.get(places::MV_HP + comp);
        // Eighths that are not coded count as ones.
        out.class0_hp[1] += unsaid.eighths[comp][0];
        out.hp[1] += unsaid.eighths[comp][1];
    }
    counts
}
