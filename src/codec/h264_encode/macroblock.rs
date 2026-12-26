//! What is remembered about each macroblock, what its neighbours mean for
//! the next one, and how a macroblock is written, spec 7.3.5.

use super::arith::BIT;
use super::bits::{se_length, ue_length, Counter, Sink};
use super::cabac::exp_golomb_length;
use super::cavlc::{pattern_code, write_block, TokenTable};
use super::intra::DC_4X4;
use super::planes::Mv;
use super::residual::{ChromaCoded, LumaCoded};
use crate::codec::h264::inter::{predict_mv, predict_skip_mv, Neighbour, Partition};

/// The order in which the sixteen 4x4 blocks are coded, as raster positions,
/// spec figure 6-10: 8x8 by 8x8.
pub(super) const BLOCK_ORDER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// How an inter macroblock is split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Whole,
    /// Two halves of 16x8.
    Rows,
    /// Two halves of 8x16.
    Columns,
    /// Four 8x8 blocks, which may be split again.
    Quarters([Split; 4]),
}

impl Shape {
    /// Which 8x8 blocks its parts start with, in coding order.
    pub(super) fn first_quarters(self) -> &'static [usize] {
        match self {
            Shape::Whole => &[0],
            Shape::Rows => &[0, 2],
            Shape::Columns => &[0, 1],
            Shape::Quarters(_) => &[0, 1, 2, 3],
        }
    }
}

/// How an 8x8 block is split. The numbers are `sub_mb_type`, spec table 7-17.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Split {
    Whole = 0,
    /// Two halves of 8x4.
    Rows = 1,
    /// Two halves of 4x8.
    Columns = 2,
    Quarters = 3,
}

impl Split {
    /// Width and height of one part, in 4x4 blocks.
    pub(super) fn part(self) -> (usize, usize) {
        match self {
            Split::Whole => (2, 2),
            Split::Rows => (2, 1),
            Split::Columns => (1, 2),
            Split::Quarters => (1, 1),
        }
    }

    /// How many vectors it takes.
    pub(super) fn vectors(self) -> usize {
        let (width, height) = self.part();
        4 / (width * height)
    }

    /// Where its parts start inside the 8x8 block, in 4x4 blocks and in
    /// coding order.
    pub(super) fn places(self) -> impl Iterator<Item = (usize, usize)> {
        let (width, height) = self.part();
        (0..2).step_by(height).flat_map(move |y| (0..2).step_by(width).map(move |x| (x, y)))
    }
}

/// What kind of macroblock was coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Skip,
    /// Moves like a skipped macroblock of a B picture, but has coefficients:
    /// `B_Direct_16x16`.
    Direct,
    Inter(Shape),
    Intra4x4,
    Intra8x8,
    /// With its prediction mode.
    Intra16x16(u8),
    /// Raw samples.
    Pcm,
}

impl Kind {
    pub(super) fn is_intra(self) -> bool {
        matches!(self, Kind::Intra4x4 | Kind::Intra8x8 | Kind::Intra16x16(_) | Kind::Pcm)
    }

    /// Whether it is an inter macroblock that can have either transform: none
    /// of its parts may be smaller than 8x8.
    pub(super) fn may_choose_transform(self) -> bool {
        match self {
            Kind::Inter(Shape::Quarters(splits)) => splits == [Split::Whole; 4],
            Kind::Inter(_) | Kind::Direct => true,
            _ => false,
        }
    }
}

/// What a picture may be predicted from, spec table 7-6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PictureType {
    /// Itself.
    I,
    /// One list of reference pictures.
    P,
    /// Two lists, and the mean of a picture from each.
    B,
}

impl PictureType {
    pub(super) fn is_inter(self) -> bool {
        self != PictureType::I
    }

    /// How many types of inter macroblocks come before the intra ones, spec
    /// tables 7-13 and 7-14.
    pub(super) fn inter_types(self) -> u32 {
        match self {
            PictureType::I => 0,
            PictureType::P => 5,
            PictureType::B => 23,
        }
    }
}

/// Which lists of reference pictures a part comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Side {
    First,
    Second,
    Both,
}

impl Side {
    pub(super) const ALL: [Side; 3] = [Side::First, Side::Second, Side::Both];

    pub(super) fn has(self, list: usize) -> bool {
        self == Side::Both || self as usize == list
    }
}

/// What all macroblocks of a slice have in common, as far as their syntax
/// depends on it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Manner {
    pub(super) picture: PictureType,
    /// Whether macroblocks may use the 8x8 transform.
    pub(super) wide_allowed: bool,
    /// How many reference pictures each list has.
    pub(super) references: [u8; 2],
}

/// The most reference pictures a list may have here.
pub(super) const MOST_REFERENCES: usize = 4;

/// Where the parts of a macroblock come from, by one list of reference
/// pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Moves {
    /// By 8x8 block: the picture's place in the list, or [`Self::NOWHERE`].
    pub(super) references: [i8; 4],
    /// By 4x4 block, in raster order. Zero where there is no picture.
    pub(super) vectors: [Mv; 16],
}

impl Moves {
    const NOWHERE: i8 = -1;
    pub(super) const NONE: Moves = Moves { references: [Self::NOWHERE; 4], vectors: [Mv::ZERO; 16] };

    pub(super) fn whole(reference: i8, mv: Mv) -> Self {
        Moves { references: [reference; 4], vectors: [mv; 16] }
    }

    /// The picture and the vector of a 4x4 block, if it uses this list.
    #[inline(always)]
    pub(super) fn of(&self, block: usize) -> Option<(i8, Mv)> {
        let reference = self.references[block / 8 * 2 + block % 4 / 2];
        (reference >= 0).then(|| (reference, self.vectors[block]))
    }

    /// Whether all is one part, given that no quarter is split.
    #[inline]
    pub(super) fn is_uniform(&self) -> bool {
        let first = self.of(0);
        [2, 8, 10].into_iter().all(|block| self.of(block) == first)
    }

    /// Notes one part, given in 4x4 blocks.
    pub(super) fn set(&mut self, (x, y): (usize, usize), (width, height): (usize, usize), to: (i8, Mv)) {
        for row in &mut self.vectors.as_chunks_mut::<4>().0[y..y + height] {
            row[x..x + width].fill(to.1);
        }
        for quarter in 0..4 {
            let (qx, qy) = (quarter % 2 * 2, quarter / 2 * 2);
            if (qx < x + width && x < qx + 2) && (qy < y + height && y < qy + 2) {
                self.references[quarter] = to.0;
            }
        }
    }
}

/// What later macroblocks, the deblocking filter and the next picture need
/// to know about a coded macroblock. Blocks are in raster order.
#[derive(Debug, Clone, Copy)]
pub(super) struct Record {
    pub(super) kind: Kind,
    /// Coefficients per 4x4 block: 16 of luma, 4 of Cb, 4 of Cr.
    ///
    /// With CABAC only whether there are any counts, and all four blocks of
    /// an 8x8 transform with coefficients have them.
    pub(super) counts: [u8; 24],
    /// One bit per 4x4 luma block whose transform block has coefficients.
    pub(super) filled: u16,
    /// The coded block pattern: luma in the low four bits, chroma above.
    pub(super) pattern: u8,
    /// Which blocks of DC values are coded: luma, Cb, Cr.
    pub(super) dc: u8,
    /// Whether the luma went through the 8x8 transform.
    pub(super) wide: bool,
    /// The luma quantizer, which a macroblock without coefficients takes over
    /// from the one before.
    pub(super) qp: u8,
    /// Modes of Intra_4x4 and Intra_8x8; DC for any other kind, spec 8.3.1.1.
    pub(super) modes: [u8; 16],
    pub(super) chroma_mode: u8,
    /// By both lists.
    pub(super) moves: [Moves; 2],
    /// See [`Header::direct`].
    pub(super) direct: u8,
    /// How far the vectors in the right column and in the lowest row were
    /// from the predicted ones, up to a limit, by list. Only CABAC wants to
    /// know.
    pub(super) differences_right: [[[u8; 2]; 4]; 2],
    pub(super) differences_below: [[[u8; 2]; 4]; 2],
}

impl Record {
    pub(super) const EMPTY: Record = Record {
        kind: Kind::Skip,
        counts: [0; 24],
        filled: 0,
        pattern: 0,
        dc: 0,
        wide: false,
        qp: 0,
        modes: [DC_4X4; 16],
        chroma_mode: 0,
        moves: [Moves::NONE; 2],
        direct: 0,
        differences_right: [[[0; 2]; 4]; 2],
        differences_below: [[[0; 2]; 4]; 2],
    };

    /// One 4x4 block as a neighbour in vector prediction for a list.
    fn neighbour(&self, list: usize, block: usize) -> Neighbour {
        self.moves[list].of(block).map_or(Neighbour::INTRA, moving)
    }
}

/// A neighbour that comes from this picture with this vector.
fn moving((reference, mv): (i8, Mv)) -> Neighbour {
    Neighbour::moving((i32::from(mv.x), i32::from(mv.y)), reference)
}

/// The macroblocks around the current one. There is one slice, so only the
/// picture's edge hides any.
#[derive(Clone, Copy)]
pub(super) struct Around<'a> {
    pub(super) left: Option<&'a Record>,
    pub(super) above: Option<&'a Record>,
    pub(super) above_right: Option<&'a Record>,
    pub(super) above_left: Option<&'a Record>,
}

impl<'a> Around<'a> {
    /// `record` finds the macroblock at a column and a row.
    pub(super) fn new(record: impl Fn(usize, usize) -> &'a Record, width: usize, x: usize, y: usize) -> Self {
        Around {
            left: (x > 0).then(|| record(x - 1, y)),
            above: (y > 0).then(|| record(x, y - 1)),
            above_right: (y > 0 && x + 1 < width).then(|| record(x + 1, y - 1)),
            above_left: (y > 0 && x > 0).then(|| record(x - 1, y - 1)),
        }
    }

    /// The most probable Intra_4x4 mode of the block at column `x` and row
    /// `y`, spec 8.3.1.1. `modes` are those chosen in this macroblock so far.
    pub(super) fn likely_mode(&self, modes: &[u8; 16], x: usize, y: usize) -> u8 {
        let left = match x {
            0 => self.left.map(|mb| mb.modes[y * 4 + 3]),
            _ => Some(modes[y * 4 + x - 1]),
        };
        let above = match y {
            0 => self.above.map(|mb| mb.modes[12 + x]),
            _ => Some(modes[y * 4 + x - 4]),
        };
        // A block that does not exist makes the answer DC, whatever the
        // other one says.
        match (left, above) {
            (Some(left), Some(above)) => left.min(above),
            _ => DC_4X4,
        }
    }
}

/// Coefficient counts of the blocks around and inside the macroblock. From
/// them follow `nC` for CAVLC, spec 9.2.1, and the contexts of
/// `coded_block_flag` for CABAC, spec 9.3.3.1.1.9.
#[derive(Debug, Clone, Copy)]
pub(super) struct Counts {
    /// `[row + 1][column + 1]`, so that the first ones are the neighbours'.
    luma: [[u8; 5]; 5],
    chroma: [[[u8; 3]; 3]; 2],
    /// The blocks of DC values to the left and above, as in [`Record`].
    dc: [Option<u8>; 2],
}

/// Marks a block that does not exist.
const MISSING: u8 = 255;

impl Counts {
    pub(super) fn new(around: &Around<'_>) -> Self {
        let dc = [around.left, around.above].map(|mb| mb.map(|mb| mb.dc));
        let mut counts = Counts { luma: [[0; 5]; 5], chroma: [[[0; 3]; 3]; 2], dc };
        let of = |mb: Option<&Record>, block: usize| mb.map_or(MISSING, |mb| mb.counts[block]);
        for i in 0..4 {
            counts.luma[0][i + 1] = of(around.above, 12 + i);
            counts.luma[i + 1][0] = of(around.left, i * 4 + 3);
        }
        for component in 0..2 {
            let first = 16 + component * 4;
            for i in 0..2 {
                counts.chroma[component][0][i + 1] = of(around.above, first + 2 + i);
                counts.chroma[component][i + 1][0] = of(around.left, first + i * 2 + 1);
            }
        }
        counts
    }

    #[inline(always)]
    fn table(left: u8, above: u8) -> TokenTable {
        TokenTable::for_count(match (left, above) {
            (MISSING, MISSING) => 0,
            (MISSING, count) | (count, MISSING) => count,
            _ => (left + above + 1) >> 1,
        })
    }

    /// What two neighbours add to the context of `coded_block_flag`. A
    /// missing one counts as coded when this macroblock is intra.
    #[inline(always)]
    fn increment(left: u8, above: u8, intra: bool) -> usize {
        let coded = |count: u8| usize::from(if count == MISSING { intra } else { count != 0 });
        coded(left) + 2 * coded(above)
    }

    #[inline(always)]
    pub(super) fn luma_increment(&self, block: usize, intra: bool) -> usize {
        let (x, y) = (block % 4, block / 4);
        Self::increment(self.luma[y + 1][x], self.luma[y][x + 1], intra)
    }

    #[inline(always)]
    pub(super) fn chroma_increment(&self, component: usize, block: usize, intra: bool) -> usize {
        let (x, y) = (block % 2, block / 2);
        let counts = &self.chroma[component];
        Self::increment(counts[y + 1][x], counts[y][x + 1], intra)
    }

    /// The same for DC values: 0 for luma, 1 for Cb and 2 for Cr.
    #[inline(always)]
    pub(super) fn dc_increment(&self, which: usize, intra: bool) -> usize {
        let [left, above] = self.dc.map(|dc| dc.map_or(MISSING, |dc| dc >> which & 1));
        Self::increment(left, above, intra)
    }

    /// The code table for a luma block, by raster position.
    #[inline(always)]
    pub(super) fn luma_table(&self, block: usize) -> TokenTable {
        let (x, y) = (block % 4, block / 4);
        Self::table(self.luma[y + 1][x], self.luma[y][x + 1])
    }

    #[inline(always)]
    pub(super) fn set_luma(&mut self, block: usize, count: u8) {
        self.luma[block / 4 + 1][block % 4 + 1] = count;
    }

    /// The code table for a chroma AC block.
    #[inline(always)]
    pub(super) fn chroma_table(&self, component: usize, block: usize) -> TokenTable {
        let (x, y) = (block % 2, block / 2);
        let counts = &self.chroma[component];
        Self::table(counts[y + 1][x], counts[y][x + 1])
    }

    #[inline(always)]
    pub(super) fn set_chroma(&mut self, component: usize, block: usize, count: u8) {
        self.chroma[component][block / 2 + 1][block % 2 + 1] = count;
    }
}

/// Vectors of one list around and inside the macroblock, for predicting the
/// next one, spec 8.4.1.3.
#[derive(Clone, Copy)]
pub(super) struct Motion {
    /// `[row + 1][column + 1]` of 4x4 blocks. Blocks of this macroblock that
    /// are not coded yet count as missing, and so does everything to its
    /// right below the row above.
    cells: [[Neighbour; 6]; 5],
}

impl Motion {
    pub(super) fn new(around: &Around<'_>, list: usize) -> Self {
        let mut cells = [[Neighbour::UNAVAILABLE; 6]; 5];
        let of = |mb: Option<&Record>, block: usize| {
            mb.map_or(Neighbour::UNAVAILABLE, |mb| mb.neighbour(list, block))
        };
        cells[0][0] = of(around.above_left, 15);
        cells[0][5] = of(around.above_right, 12);
        for i in 0..4 {
            cells[0][i + 1] = of(around.above, 12 + i);
            cells[i + 1][0] = of(around.left, i * 4 + 3);
        }
        Motion { cells }
    }

    /// Forgets the vectors inside the macroblock.
    pub(super) fn clear(&mut self) {
        for row in &mut self.cells[1..] {
            row[1..5].fill(Neighbour::UNAVAILABLE);
        }
    }

    /// Forgets the vectors of the 8x8 block that starts at this 4x4 block.
    pub(super) fn forget_quarter(&mut self, x: usize, y: usize) {
        for row in &mut self.cells[y + 1..y + 3] {
            row[x + 1..x + 3].fill(Neighbour::UNAVAILABLE);
        }
    }

    /// The left, upper and upper right neighbours of a part `width` blocks
    /// wide. The upper left one stands in for a missing upper right one.
    fn neighbours(&self, x: usize, y: usize, width: usize) -> [Neighbour; 3] {
        let right = self.cells[y][x + 1 + width];
        let c = if right.available { right } else { self.cells[y][x] };
        [self.cells[y + 1][x], self.cells[y][x + 1], c]
    }

    /// The predicted vector to a reference picture for a part at this block,
    /// `width` blocks wide.
    pub(super) fn predict(
        &self,
        (x, y): (usize, usize),
        width: usize,
        reference: i8,
        partition: Partition,
    ) -> Mv {
        let [a, b, c] = self.neighbours(x, y, width);
        let (x, y) = predict_mv(a, b, c, reference, partition);
        Mv::new(x, y)
    }

    /// The vector a skipped macroblock gets, spec 8.4.1.1.
    pub(super) fn skip_vector(&self, around: &Around<'_>) -> Mv {
        let [a, b, c] = self.neighbours(0, 0, 4);
        let (x, y) = predict_skip_mv(a, b, c, around.left.is_some(), around.above.is_some());
        Mv::new(x, y)
    }

    /// The neighbours' own vectors, as places to start a search from.
    pub(super) fn nearby(&self, x: usize, y: usize, width: usize) -> impl Iterator<Item = Mv> {
        let moving = |n: &Neighbour| n.ref_idx >= 0;
        self.neighbours(x, y, width).into_iter().filter(moving).map(|n| Mv::new(n.mv.0, n.mv.1))
    }

    /// Notes where a part comes from, in 4x4 blocks: nowhere if it doesn't use
    /// the list.
    pub(super) fn set(&mut self, (x, y): (usize, usize), (width, height): (usize, usize), to: Option<(i8, Mv)>) {
        for row in &mut self.cells[y + 1..y + 1 + height] {
            row[x + 1..x + 1 + width].fill(to.map_or(Neighbour::INTRA, moving));
        }
    }

    /// The nearest picture that a neighbour of the whole macroblock comes
    /// from, and the vector predicted for it.
    fn nearest(&self) -> Option<(i8, Mv)> {
        let around = self.neighbours(0, 0, 4);
        let reference = around.iter().map(|n| n.ref_idx).filter(|&reference| reference >= 0).min()?;
        Some((reference, self.predict((0, 0), 4, reference, Partition::Other)))
    }
}

/// How a macroblock of a B picture moves that doesn't say it, spec 8.4.1.2.2,
/// by what both lists have around it. `still` are the quarters that hardly
/// moved in the picture shown next, see [`Cells::still`](super::cells::Cells::still).
pub(super) fn direct_moves(motion: &[Motion; 2], still: [bool; 4]) -> [Moves; 2] {
    let nearest = motion.each_ref().map(Motion::nearest);
    if nearest == [None; 2] {
        return [Moves::whole(0, Mv::ZERO); 2];
    }
    nearest.map(|nearest| {
        let Some((reference, mv)) = nearest else { return Moves::NONE };
        let mut moves = Moves::whole(reference, mv);
        for quarter in (0..4).filter(|&quarter| reference == 0 && still[quarter]) {
            moves.set((quarter % 2 * 2, quarter / 2 * 2), (2, 2), (0, Mv::ZERO));
        }
        moves
    })
}

/// Everything a macroblock header says besides the coefficients.
#[derive(Debug, Clone)]
pub(super) struct Header {
    pub(super) kind: Kind,
    /// As in [`Moves`], by list.
    pub(super) references: [[i8; 4]; 2],
    /// Differences from the predicted vectors, by list and in coding order.
    pub(super) differences: [[Mv; 16]; 2],
    pub(super) vectors: [usize; 2],
    /// One bit for each quarter that says nothing about how it moves, see
    /// [`direct_moves`]. All of a skipped macroblock.
    pub(super) direct: u8,
    /// For each 4x4 or 8x8 block in coding order, the code of its mode.
    pub(super) mode_codes: [ModeCode; 16],
    pub(super) chroma_mode: u8,
    /// `transform_size_8x8_flag`.
    pub(super) wide: bool,
    /// By how much the quantizer differs from that of the macroblock before.
    pub(super) qp_delta: i32,
}

/// How an Intra_4x4 mode is written, spec 7.3.5.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ModeCode {
    /// It is the most probable one: a single bit.
    Likely,
    /// One of the eight others.
    Other(u8),
}

impl ModeCode {
    pub(super) fn new(mode: u8, likely: u8) -> Self {
        match mode.cmp(&likely) {
            std::cmp::Ordering::Equal => ModeCode::Likely,
            std::cmp::Ordering::Less => ModeCode::Other(mode),
            std::cmp::Ordering::Greater => ModeCode::Other(mode - 1),
        }
    }
}

impl Header {
    pub(super) fn new(kind: Kind) -> Self {
        Header {
            kind,
            references: [Moves::NONE.references; 2],
            differences: [[Mv::ZERO; 16]; 2],
            vectors: [0; 2],
            direct: if matches!(kind, Kind::Direct | Kind::Skip) { 0b1111 } else { 0 },
            mode_codes: [ModeCode::Likely; 16],
            chroma_mode: 0,
            wide: kind == Kind::Intra8x8,
            qp_delta: 0,
        }
    }

    pub(super) fn push_difference(&mut self, list: usize, mv: Mv, predicted: Mv) {
        let difference = Mv { x: mv.x - predicted.x, y: mv.y - predicted.y };
        self.differences[list][self.vectors[list]] = difference;
        self.vectors[list] += 1;
    }

    /// Where a part comes from that starts in this quarter.
    fn side(&self, quarter: usize) -> Side {
        match self.references.map(|list| list[quarter] >= 0) {
            [true, true] => Side::Both,
            [false, true] => Side::Second,
            _ => Side::First,
        }
    }

    /// Whether the part that starts in this quarter says where in the list it
    /// comes from.
    pub(super) fn says(&self, list: usize, quarter: usize) -> bool {
        self.direct >> quarter & 1 == 0 && self.side(quarter).has(list)
    }

    /// `mb_type` of an inter macroblock in a B picture, spec table 7-14.
    pub(super) fn b_type(&self) -> u32 {
        let halves = |second: usize| b_halves([self.side(0), self.side(second)]);
        match self.kind {
            Kind::Inter(Shape::Whole) => 1 + self.side(0) as u32,
            Kind::Inter(Shape::Rows) => halves(2),
            Kind::Inter(Shape::Columns) => halves(1) + 1,
            Kind::Inter(Shape::Quarters(_)) => B_QUARTERS,
            _ => 0,
        }
    }

    /// `sub_mb_type` in a B picture, spec table 7-18.
    pub(super) fn b_quarter_type(&self, quarter: usize) -> u32 {
        match self.direct >> quarter & 1 {
            1 => 0,
            _ => 1 + self.side(quarter) as u32,
        }
    }

    /// The places in a list that are written down, one for each part that uses
    /// the list. None are if it has only one picture.
    pub(super) fn written_references(&self, list: usize, manner: &Manner) -> impl Iterator<Item = (usize, u32)> + '_ {
        let first: &[usize] = match self.kind {
            _ if manner.references[list] < 2 => &[],
            Kind::Inter(shape) => shape.first_quarters(),
            _ => &[],
        };
        let says = first.iter().filter(move |&&quarter| self.says(list, quarter));
        says.filter_map(move |&quarter| Some((quarter, self.references[list][quarter].try_into().ok()?)))
    }

    /// `mb_type` of an intra macroblock in an I picture, spec table 7-11.
    /// That of Intra_16x16 also holds the coded block pattern.
    pub(super) fn intra_type(&self, pattern: u8) -> u32 {
        match self.kind {
            Kind::Intra16x16(mode) => {
                let luma = if pattern & 15 != 0 { 12 } else { 0 };
                1 + u32::from(mode) + 4 * u32::from(pattern >> 4) + luma
            }
            _ => 0,
        }
    }

    /// Writes everything up to the coefficients with CAVLC, spec 7.3.5.
    /// `pattern` is the coded block pattern. Not for skipped macroblocks, which
    /// have none of it, nor for raw ones.
    pub(super) fn write<S: Sink>(&self, sink: &mut S, manner: &Manner, pattern: u8) {
        let wide_allowed = manner.wide_allowed;
        let between = manner.picture == PictureType::B;
        // Quarters that all come from the first picture have a type without
        // places in the list.
        let nearest = matches!(self.kind, Kind::Inter(Shape::Quarters(_)))
            && !between
            && self.references[0] == [0; 4]
            && manner.references[0] > 1;
        let mb_type = match self.kind {
            Kind::Direct | Kind::Inter(_) if between => self.b_type(),
            Kind::Inter(Shape::Whole) => 0,
            Kind::Inter(Shape::Rows) => 1,
            Kind::Inter(Shape::Columns) => 2,
            Kind::Inter(Shape::Quarters(_)) => 3 + u32::from(nearest),
            _ => self.intra_type(pattern) + manner.picture.inter_types(),
        };
        sink.ue(mb_type);
        if let Kind::Inter(Shape::Quarters(splits)) = self.kind {
            for (quarter, split) in splits.into_iter().enumerate() {
                sink.ue(if between { self.b_quarter_type(quarter) } else { split as u32 });
            }
        }
        let modes = match self.kind {
            Kind::Intra4x4 => 16,
            Kind::Intra8x8 => 4,
            _ => 0,
        };
        if modes > 0 {
            if wide_allowed {
                sink.put(u32::from(self.wide), 1);
            }
            for &code in &self.mode_codes[..modes] {
                match code {
                    ModeCode::Likely => sink.put(1, 1),
                    ModeCode::Other(mode) => sink.put(u32::from(mode), 4),
                }
            }
        }
        for list in (0..2).filter(|_| !nearest) {
            for (_, reference) in self.written_references(list, manner) {
                write_reference(sink, manner.references[list], reference);
            }
        }
        for (differences, &count) in self.differences.iter().zip(&self.vectors) {
            for difference in &differences[..count] {
                sink.se(i32::from(difference.x));
                sink.se(i32::from(difference.y));
            }
        }
        if self.kind.is_intra() {
            sink.ue(u32::from(self.chroma_mode));
        }
        let whole = matches!(self.kind, Kind::Intra16x16(_));
        if !whole {
            sink.ue(pattern_code(pattern, self.kind.is_intra()));
            if wide_allowed && pattern & 15 != 0 && self.kind.may_choose_transform() {
                sink.put(u32::from(self.wide), 1);
            }
        }
        if whole || pattern != 0 {
            sink.quantizer(self.qp_delta);
        }
    }
}

/// `mb_type` of four quarters in a B picture.
pub(super) const B_QUARTERS: u32 = 22;

/// `mb_type` of two rows in a B picture, by the sides they come from. That of
/// two columns is one more.
pub(super) fn b_halves([first, second]: [Side; 2]) -> u32 {
    const TYPES: [[u32; 3]; 3] = [[4, 8, 12], [10, 6, 14], [16, 18, 20]];
    TYPES[first as usize][second as usize]
}

/// `ref_idx_l0` and `ref_idx_l1` with CAVLC, spec 9.1.2: one bit is enough to
/// choose between two pictures.
fn write_reference<S: Sink>(sink: &mut S, count: u8, reference: u32) {
    match count {
        2 => sink.put(1 - reference, 1),
        _ => sink.ue(reference),
    }
}

/// From this size on, CABAC writes differences of vectors with an Exp-Golomb
/// code at the end, spec 9.3.2.3.
pub(super) const LONG_VECTOR: u32 = 9;

/// What the open choices of a macroblock's header cost at the moment, in
/// parts of [`BIT`].
#[derive(Debug, Clone)]
pub(super) struct ChoicePrices {
    /// One part, two rows, two columns and quarters.
    pub(super) shapes: [u32; 4],
    /// By `sub_mb_type`.
    pub(super) splits: [u32; 4],
    /// The same in a B picture: by [`Header::b_type`], and by
    /// [`Header::b_quarter_type`].
    pub(super) b_types: [u32; B_TYPES],
    pub(super) b_quarters: [u32; 4],
    /// A block's intra mode being the most probable one, or one of the
    /// others by its code.
    pub(super) likely_mode: u32,
    pub(super) other_modes: [u32; 8],
    pub(super) chroma_modes: [u32; 4],
    /// The 4x4 and the 8x8 transform.
    pub(super) transforms: [u32; 2],
    /// By list, and so are the places in it.
    pub(super) vectors: [VectorPrices; 2],
    pub(super) references: [[u32; MOST_REFERENCES]; 2],
}

/// How many inter types a B picture has.
pub(super) const B_TYPES: usize = 23;

impl ChoicePrices {
    /// With CAVLC every choice has the same price everywhere.
    pub(super) const CAVLC: ChoicePrices = ChoicePrices {
        shapes: [BIT, 3 * BIT, 3 * BIT, 5 * BIT],
        splits: [BIT, 3 * BIT, 3 * BIT, 5 * BIT],
        likely_mode: BIT,
        other_modes: [4 * BIT; 8],
        chroma_modes: [BIT, 3 * BIT, 3 * BIT, 5 * BIT],
        b_types: [0; B_TYPES],
        b_quarters: [BIT, 3 * BIT, 3 * BIT, 5 * BIT],
        transforms: [BIT; 2],
        vectors: [VectorPrices::CAVLC; 2],
        references: [[0; MOST_REFERENCES]; 2],
    };

    /// With CAVLC, for lists of so many pictures.
    pub(super) fn cavlc(references: [u8; 2]) -> Self {
        let price = |count: u8, reference: usize| {
            let mut counter = Counter(0);
            if count > 1 {
                write_reference(&mut counter, count, reference as u32 % u32::from(count));
            }
            counter.0 * BIT
        };
        ChoicePrices {
            b_types: std::array::from_fn(|i| BIT * ue_length(i as u32)),
            references: references.map(|count| std::array::from_fn(|i| price(count, i))),
            ..Self::CAVLC
        }
    }

    pub(super) fn mode(&self, code: ModeCode) -> u32 {
        match code {
            ModeCode::Likely => self.likely_mode,
            ModeCode::Other(mode) => self.other_modes[usize::from(mode & 7)],
        }
    }

    /// The price of the cheapest mode.
    pub(super) fn least_mode(&self) -> u32 {
        self.other_modes.into_iter().fold(self.likely_mode, u32::min)
    }
}

/// What a difference of vectors costs, in parts of [`BIT`].
#[derive(Debug, Clone, Copy)]
pub(super) struct VectorPrices {
    /// With CABAC, the decisions with contexts, for the horizontal and the
    /// vertical part, by its size up to [`LONG_VECTOR`].
    short: Option<[[u32; LONG_VECTOR as usize + 1]; 2]>,
}

impl VectorPrices {
    pub(super) const CAVLC: VectorPrices = VectorPrices { short: None };

    pub(super) fn new(short: [[u32; LONG_VECTOR as usize + 1]; 2]) -> Self {
        VectorPrices { short: Some(short) }
    }

    /// With CABAC, the sign and what a large difference needs beyond its
    /// first decisions.
    pub(super) const fn ends(size: u32) -> u32 {
        BIT * match size {
            0 => 0,
            1..LONG_VECTOR => 1,
            _ => 1 + exp_golomb_length(size - LONG_VECTOR, 3),
        }
    }

    #[inline(always)]
    pub(super) fn of(&self, x: i32, y: i32) -> u32 {
        let Some([across, down]) = &self.short else {
            return BIT * (se_length(x) + se_length(y));
        };
        /// [`VectorPrices::ends`] of the usual sizes.
        const ENDS: [u16; 256] = {
            let mut ends = [0; 256];
            let mut size = 0;
            while size < 256 {
                ends[size] = VectorPrices::ends(size as u32) as u16;
                size += 1;
            }
            ends
        };
        let part = |short: &[u32; LONG_VECTOR as usize + 1], size: u32| {
            let ends = match ENDS.get(size as usize) {
                Some(&ends) => ends.into(),
                None => Self::ends(size),
            };
            short[size.min(LONG_VECTOR) as usize] + ends
        };
        part(across, x.unsigned_abs()) + part(down, y.unsigned_abs())
    }
}

/// Writes the coefficients of a macroblock, spec 7.3.5.3.
pub(super) fn write_residual<S: Sink>(
    sink: &mut S,
    counts: &Counts,
    luma: &LumaCoded,
    chroma: &ChromaCoded,
) {
    let mut counts = *counts;
    // Intra_16x16 macroblocks code their DC values apart, and always.
    let first = usize::from(luma.dc.is_some());
    if let Some(dc) = &luma.dc {
        write_block(sink, dc, counts.luma_table(0));
    }
    for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
        if luma.pattern >> (i / 4) & 1 == 1 {
            let count = write_block(sink, &luma.levels[block][first..], counts.luma_table(block));
            counts.set_luma(block, count);
        }
    }
    if chroma.pattern > 0 {
        for dc in &chroma.dc {
            write_block(sink, dc, TokenTable::CHROMA_DC);
        }
    }
    if chroma.pattern > 1 {
        for component in 0..2 {
            for block in 0..4 {
                let levels = &chroma.levels[component * 4 + block][1..];
                let count = write_block(sink, levels, counts.chroma_table(component, block));
                counts.set_chroma(component, block, count);
            }
        }
    }
}

/// `mb_type` of a raw macroblock in an I picture, spec table 7-11.
pub(super) const PCM_TYPE: u32 = 25;

/// Most bits a raw macroblock takes: its type, up to 7 bits to a byte
/// boundary, and the samples.
pub(super) const PCM_BITS: u32 = 9 + 7 + 384 * 8;

/// The most bits a macroblock may take, spec A.3.1. A raw one always fits.
pub(super) const MOST_BITS: u32 = 3200;

#[cfg(test)]
mod tests {
    use super::super::bits::BitWriter;
    use super::*;

    fn record(kind: Kind, mv: Mv, count: u8, mode: u8) -> Record {
        Record { kind, counts: [count; 24], modes: [mode; 16], moves: [Moves::whole(0, mv), Moves::NONE], ..Record::EMPTY }
    }

    const NOTHING: Around<'_> =
        Around { left: None, above: None, above_right: None, above_left: None };

    #[test]
    fn counts_average_the_blocks_that_exist() {
        let whole = Kind::Inter(Shape::Whole);
        let (left, above) = (record(whole, Mv::ZERO, 3, 2), record(whole, Mv::ZERO, 6, 2));
        let table = TokenTable::for_count;
        let mut counts = Counts::new(&NOTHING);
        assert_eq!(counts.luma_table(0), table(0));
        counts.set_luma(0, 9);
        assert_eq!(counts.luma_table(1), table(9));
        assert_eq!(counts.luma_table(4), table(9));
        assert_eq!(counts.luma_table(5), table(0));

        let around = Around { left: Some(&left), above: Some(&above), ..NOTHING };
        let mut counts = Counts::new(&around);
        assert_eq!(counts.luma_table(0), table(5));
        counts.set_luma(0, 1);
        assert_eq!(counts.luma_table(1), table(4));
        assert_eq!(counts.luma_table(4), table(2));
        assert_eq!(counts.chroma_table(1, 0), table(5));
        counts.set_chroma(1, 0, 15);
        assert_eq!(counts.chroma_table(1, 3), table(0));
        assert_eq!(counts.chroma_table(1, 2), table(9));
        assert_eq!(counts.chroma_table(0, 1), table(3));
        let counts = Counts::new(&Around { left: Some(&left), ..NOTHING });
        assert_eq!(counts.luma_table(0), table(3));
    }

    #[test]
    fn modes_are_predicted_from_both_sides() {
        let intra = record(Kind::Intra4x4, Mv::ZERO, 0, 1);
        let inter = record(Kind::Inter(Shape::Whole), Mv::ZERO, 0, DC_4X4);
        let modes = [7; 16];
        let around = Around { left: Some(&intra), ..NOTHING };
        // A missing block makes it DC, although 1 would be smaller.
        assert_eq!(around.likely_mode(&modes, 0, 0), DC_4X4);
        assert_eq!(around.likely_mode(&modes, 0, 1), 1);
        assert_eq!(around.likely_mode(&modes, 2, 2), 7);
        // An inter macroblock exists and counts as DC: the other side can
        // still win.
        let around = Around { left: Some(&inter), above: Some(&intra), ..NOTHING };
        assert_eq!(around.likely_mode(&modes, 0, 0), 1);
        let around = Around { left: Some(&inter), above: None, ..NOTHING };
        assert_eq!(around.likely_mode(&modes, 0, 1), 2);
        assert_eq!(ModeCode::new(4, 4), ModeCode::Likely);
        assert_eq!(ModeCode::new(3, 4), ModeCode::Other(3));
        assert_eq!(ModeCode::new(8, 4), ModeCode::Other(7));
    }

    #[test]
    fn vectors_are_predicted_from_the_right_neighbours() {
        let whole = Kind::Inter(Shape::Whole);
        let at = |x, y| record(whole, Mv::new(x, y), 0, 2);
        let (left, above, right, corner) = (at(4, 40), at(8, 20), at(12, 30), at(100, 100));
        let around = Around {
            left: Some(&left),
            above: Some(&above),
            above_right: Some(&right),
            above_left: Some(&corner),
        };
        let mut motion = Motion::new(&around, 0);
        assert_eq!(motion.predict((0, 0), 4, 0, Partition::Other), Mv::new(8, 30));
        assert_eq!(motion.skip_vector(&around), Mv::new(8, 30));
        assert_eq!(motion.predict((0, 0), 4, 0, Partition::Top16x8), Mv::new(8, 20));
        assert_eq!(motion.predict((0, 0), 2, 0, Partition::Left8x16), Mv::new(4, 40));
        motion.set((0, 0), (2, 4), Some((0, Mv::new(1, 1))));
        assert_eq!(motion.predict((2, 0), 2, 0, Partition::Right8x16), Mv::new(12, 30));
        motion.clear();
        // The lower half has nothing at its upper right, so the block to the
        // left of the one above stands in.
        motion.set((0, 0), (4, 2), Some((0, Mv::new(1, 1))));
        assert_eq!(motion.predict((0, 2), 4, 0, Partition::Other), Mv::new(4, 40));
        assert_eq!(motion.predict((0, 2), 4, 0, Partition::Bottom16x8), Mv::new(4, 40));
        // Without an upper right macroblock, the upper left one is used.
        let around = Around { above_right: None, ..around };
        assert_eq!(Motion::new(&around, 0)
            .predict((0, 0), 4, 0, Partition::Other), Mv::new(8, 40));
        // Only a left neighbour: its vector, not a median with zeros.
        let around = Around { left: Some(&left), ..NOTHING };
        let motion = Motion::new(&around, 0);
        assert_eq!(motion.predict((0, 0), 4, 0, Partition::Other), Mv::new(4, 40));
        assert_eq!(motion.skip_vector(&around), Mv::ZERO);
    }

    #[test]
    fn a_still_neighbour_stops_a_skipped_macroblock() {
        let whole = Kind::Inter(Shape::Whole);
        let (still, moving) = (record(whole, Mv::ZERO, 0, 2), record(whole, Mv::new(8, 8), 0, 2));
        let around = Around {
            left: Some(&still),
            above: Some(&moving),
            above_right: Some(&moving),
            above_left: Some(&moving),
        };
        let motion = Motion::new(&around, 0);
        assert_eq!(motion.predict((0, 0), 4, 0, Partition::Other), Mv::new(8, 8));
        assert_eq!(motion.skip_vector(&around), Mv::ZERO);
    }

    /// Spec 8.4.1.2.2.
    #[test]
    fn direct_macroblocks_move_like_what_is_around_them() {
        let whole = Kind::Inter(Shape::Whole);
        let from = |lists: [Option<(i8, Mv)>; 2]| Record {
            moves: lists.map(|list| list.map_or(Moves::NONE, |(reference, mv)| Moves::whole(reference, mv))),
            ..record(whole, Mv::ZERO, 0, 2)
        };
        let direct = |around: &Around<'_>, still| {
            direct_moves(&[Motion::new(around, 0), Motion::new(around, 1)], still)
        };
        // Nothing around, or nothing that moves: both first pictures, as they are.
        let still = [Moves::whole(0, Mv::ZERO); 2];
        assert_eq!(direct(&NOTHING, [false; 4]), still);
        let intra = Around { left: Some(&Record { kind: Kind::Pcm, ..from([None; 2]) }), ..NOTHING };
        assert_eq!(direct(&intra, [false; 4]), still);

        // The nearest picture of each list, and only the vectors from there.
        let around = Around {
            left: Some(&from([Some((1, Mv::new(4, 4))), None])),
            above: Some(&from([Some((2, Mv::new(50, 50))), None])),
            above_right: Some(&from([Some((1, Mv::new(8, 12))), None])),
            above_left: Some(&from([Some((0, Mv::new(1, 1))), Some((0, Mv::new(9, 9)))])),
        };
        let median = Moves::whole(1, Mv::new(8, 12));
        assert_eq!(direct(&around, [true; 4]), [median, Moves::NONE]);
        let around = Around { left: Some(&from([None, Some((0, Mv::new(-7, 3)))])), ..around };
        let first = Moves::whole(1, Mv::new(8, 12));
        assert_eq!(direct(&around, [false; 4]), [first, Moves::whole(0, Mv::new(-7, 3))]);
        // Where the next picture stands still, so does this one, if it is from
        // the first picture.
        let [far, near] = direct(&around, [false, true, true, false]);
        assert_eq!(far, first);
        let at = |x: usize, y: usize| near.vectors[y * 4 + x];
        assert_eq!([at(0, 0), at(1, 1), at(2, 2), at(3, 3)], [Mv::new(-7, 3); 4]);
        assert_eq!([at(2, 0), at(3, 1), at(0, 2), at(1, 3)], [Mv::ZERO; 4]);
        assert_eq!(near.references, [0; 4]);
    }

    /// Spec tables 7-14 and 7-18.
    #[test]
    fn types_of_b_pictures_are_numbered_as_in_the_tables() {
        use Side::{Both, First, Second};
        let header = |shape, sides: [Side; 4]| {
            let mut header = Header::new(Kind::Inter(shape));
            for (quarter, side) in sides.into_iter().enumerate() {
                for list in (0..2).filter(|&list| side.has(list)) {
                    header.references[list][quarter] = 0;
                }
            }
            header
        };
        let whole = Side::ALL.map(|side| header(Shape::Whole, [side; 4]).b_type());
        assert_eq!(whole, [1, 2, 3]);
        let table = [
            ([First, First], 4), ([Second, Second], 6), ([First, Second], 8), ([Second, First], 10),
            ([First, Both], 12), ([Second, Both], 14), ([Both, First], 16), ([Both, Second], 18),
            ([Both, Both], 20),
        ];
        for ([a, b], mb_type) in table {
            assert_eq!(header(Shape::Rows, [a, a, b, b]).b_type(), mb_type);
            assert_eq!(header(Shape::Columns, [a, b, a, b]).b_type(), mb_type + 1);
        }
        assert_eq!(Header::new(Kind::Direct).b_type(), 0);
        let mut quarters = header(Shape::Quarters([Split::Whole; 4]), [Second, First, Both, First]);
        quarters.direct = 0b1000;
        assert_eq!(quarters.b_type(), B_QUARTERS);
        assert_eq!([0, 1, 2, 3].map(|quarter| quarters.b_quarter_type(quarter)), [2, 1, 3, 0]);

        // Type 22 is 9 bits, the quarters 3, 3, 5 and 1. One of two pictures is
        // a bit for each of the two that use the first list, and then there
        // are two vectors from each list. The pattern is 0.
        (0..2).for_each(|_| quarters.push_difference(0, Mv::ZERO, Mv::ZERO));
        (0..2).for_each(|_| quarters.push_difference(1, Mv::ZERO, Mv::ZERO));
        let manner = Manner { picture: PictureType::B, wide_allowed: false, references: [2, 1] };
        let mut counter = Counter::default();
        quarters.write(&mut counter, &manner, 0);
        assert_eq!(counter.0, 9 + 12 + 2 + 8 + 1);
    }

    #[test]
    fn types_and_patterns_are_numbered_as_in_the_tables() {
        let manner = |inter, references| Manner {
            picture: if inter { PictureType::P } else { PictureType::I },
            wide_allowed: false,
            references: [references, 0],
        };
        let bits = |header: &Header, inter, pattern| {
            let mut counter = Counter::default();
            header.write(&mut counter, &manner(inter, 1), pattern);
            counter.0
        };
        // mb_type 0, two vector parts of 0, pattern code 0.
        let mut header = Header::new(Kind::Inter(Shape::Whole));
        header.push_difference(0, Mv::new(3, 3), Mv::new(3, 3));
        assert_eq!(bits(&header, true, 0), 4);
        // Pattern 15 has code number 11, and mb_qp_delta follows.
        assert_eq!(bits(&header, true, 15), 3 + 7 + 1);
        // Type 1 + 2, chroma mode 0, mb_qp_delta: no pattern of its own.
        let header = Header::new(Kind::Intra16x16(2));
        assert_eq!(bits(&header, false, 0), 5 + 1 + 1);
        // Type 5 + 1 + 2 + 8 + 12.
        assert_eq!(bits(&header, true, 0x2f), 9 + 1 + 1);
        // One of two pictures is one bit, and one of three a code: 1 or 010.
        let mut far = Header::new(Kind::Inter(Shape::Whole));
        far.push_difference(0, Mv::ZERO, Mv::ZERO);
        for (reference, places) in [(0, [0, 1, 1]), (1, [0, 1, 3])] {
            far.references[0] = [reference; 4];
            for (count, place) in (1..).zip(places) {
                let mut counter = Counter::default();
                far.write(&mut counter, &manner(true, count), 0);
                assert_eq!(counter.0, 4 + place, "{reference} of {count}");
                let price = ChoicePrices::cavlc([count, 1]).references[0][reference as usize];
                assert!(price == place * BIT || count == 1);
            }
        }
        // Quarters that are all from the first picture don't have to say so.
        let mut quarters = Header::new(Kind::Inter(Shape::Quarters([Split::Whole; 4])));
        (0..4).for_each(|_| quarters.push_difference(0, Mv::ZERO, Mv::ZERO));
        for (reference, expected) in [(0, 5 + 4 + 8 + 1), (1, 5 + 4 + 4 + 8 + 1)] {
            quarters.references[0] = [reference, 0, 0, 0];
            let mut counter = Counter::default();
            quarters.write(&mut counter, &manner(true, 2), 0);
            assert_eq!(counter.0, expected);
        }
        let mut w = BitWriter::default();
        header.write(&mut w, &manner(true, 1), 0x2f);
        assert_eq!(w.finish()[..2], [0b0000_1110, 0b1111_0000]);
    }
}
