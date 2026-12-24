//! What is remembered about each macroblock, what its neighbours mean for
//! the next one, and how a macroblock is written, spec 7.3.5.

use super::bits::{BitWriter, Sink};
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
    Inter(Shape),
    Intra4x4,
    /// With its prediction mode.
    Intra16x16(u8),
    /// Raw samples.
    Pcm,
}

impl Kind {
    pub(super) fn is_intra(self) -> bool {
        matches!(self, Kind::Intra4x4 | Kind::Intra16x16(_) | Kind::Pcm)
    }
}

/// What later macroblocks, the deblocking filter and the next picture need
/// to know about a coded macroblock. Blocks are in raster order.
#[derive(Debug, Clone, Copy)]
pub(super) struct Record {
    pub(super) kind: Kind,
    /// Coefficients per 4x4 block: 16 of luma, 4 of Cb, 4 of Cr.
    pub(super) counts: [u8; 24],
    /// Intra_4x4 modes; DC for any other kind, spec 8.3.1.1.
    pub(super) modes: [u8; 16],
    /// Zero for intra macroblocks.
    pub(super) motion: [Mv; 16],
}

impl Record {
    pub(super) const EMPTY: Record =
        Record { kind: Kind::Skip, counts: [0; 24], modes: [DC_4X4; 16], motion: [Mv::ZERO; 16] };

    /// One 4x4 block as a neighbour in vector prediction.
    fn neighbour(&self, block: usize) -> Neighbour {
        if self.kind.is_intra() {
            return Neighbour::INTRA;
        }
        moving(self.motion[block])
    }
}

/// A neighbour with this vector. There is one reference picture, so its index
/// is always 0.
fn moving(mv: Mv) -> Neighbour {
    Neighbour::moving((i32::from(mv.x), i32::from(mv.y)), 0)
}

/// The macroblocks around the current one. There is one slice, so only the
/// picture's edge hides any.
#[derive(Clone, Copy)]
pub(super) struct Around {
    pub(super) left: Option<Record>,
    pub(super) above: Option<Record>,
    pub(super) above_right: Option<Record>,
    pub(super) above_left: Option<Record>,
}

impl Around {
    pub(super) fn new(records: &[Record], width: usize, x: usize, y: usize) -> Self {
        let address = y * width + x;
        Around {
            left: (x > 0).then(|| records[address - 1]),
            above: (y > 0).then(|| records[address - width]),
            above_right: (y > 0 && x + 1 < width).then(|| records[address - width + 1]),
            above_left: (y > 0 && x > 0).then(|| records[address - width - 1]),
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

/// Coefficient counts of the blocks around and inside the macroblock, from
/// which `nC` follows, spec 9.2.1.
#[derive(Debug, Clone, Copy)]
pub(super) struct Counts {
    /// `[row + 1][column + 1]`, so that the first ones are the neighbours'.
    luma: [[u8; 5]; 5],
    chroma: [[[u8; 3]; 3]; 2],
}

/// Marks a block that does not exist.
const MISSING: u8 = 255;

impl Counts {
    pub(super) fn new(around: &Around) -> Self {
        let mut counts = Counts { luma: [[0; 5]; 5], chroma: [[[0; 3]; 3]; 2] };
        let of = |mb: &Option<Record>, block: usize| mb.as_ref().map_or(MISSING, |mb| mb.counts[block]);
        for i in 0..4 {
            counts.luma[0][i + 1] = of(&around.above, 12 + i);
            counts.luma[i + 1][0] = of(&around.left, i * 4 + 3);
        }
        for component in 0..2 {
            let first = 16 + component * 4;
            for i in 0..2 {
                counts.chroma[component][0][i + 1] = of(&around.above, first + 2 + i);
                counts.chroma[component][i + 1][0] = of(&around.left, first + i * 2 + 1);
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

/// Vectors around and inside the macroblock, for predicting the next one,
/// spec 8.4.1.3.
#[derive(Clone, Copy)]
pub(super) struct Motion {
    /// `[row + 1][column + 1]` of 4x4 blocks. Blocks of this macroblock that
    /// are not coded yet count as missing, and so does everything to its
    /// right below the row above.
    cells: [[Neighbour; 6]; 5],
}

impl Motion {
    pub(super) fn new(around: &Around) -> Self {
        let mut cells = [[Neighbour::UNAVAILABLE; 6]; 5];
        let of = |mb: &Option<Record>, block: usize| {
            mb.as_ref().map_or(Neighbour::UNAVAILABLE, |mb| mb.neighbour(block))
        };
        cells[0][0] = of(&around.above_left, 15);
        cells[0][5] = of(&around.above_right, 12);
        for i in 0..4 {
            cells[0][i + 1] = of(&around.above, 12 + i);
            cells[i + 1][0] = of(&around.left, i * 4 + 3);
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

    /// The predicted vector of a part at this block, `width` blocks wide.
    pub(super) fn predict(&self, x: usize, y: usize, width: usize, partition: Partition) -> Mv {
        let [a, b, c] = self.neighbours(x, y, width);
        let (x, y) = predict_mv(a, b, c, 0, partition);
        Mv::new(x, y)
    }

    /// The vector a skipped macroblock gets, spec 8.4.1.1.
    pub(super) fn skip_vector(&self, around: &Around) -> Mv {
        let [a, b, c] = self.neighbours(0, 0, 4);
        let (x, y) = predict_skip_mv(a, b, c, around.left.is_some(), around.above.is_some());
        Mv::new(x, y)
    }

    /// The neighbours' own vectors, as places to start a search from.
    pub(super) fn nearby(&self, x: usize, y: usize, width: usize) -> impl Iterator<Item = Mv> {
        let moving = |n: &Neighbour| n.ref_idx == 0;
        self.neighbours(x, y, width).into_iter().filter(moving).map(|n| Mv::new(n.mv.0, n.mv.1))
    }

    /// Notes the vector of a part, in 4x4 blocks.
    pub(super) fn set(&mut self, (x, y): (usize, usize), (width, height): (usize, usize), mv: Mv) {
        for row in &mut self.cells[y + 1..y + 1 + height] {
            row[x + 1..x + 1 + width].fill(moving(mv));
        }
    }
}

/// Everything a macroblock header says besides the coefficients.
#[derive(Debug, Clone)]
pub(super) struct Header {
    pub(super) kind: Kind,
    /// Differences from the predicted vectors, in coding order.
    pub(super) differences: [Mv; 16],
    pub(super) vectors: usize,
    /// For each 4x4 block in coding order, the code of its Intra_4x4 mode.
    pub(super) mode_codes: [ModeCode; 16],
    pub(super) chroma_mode: u8,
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
            differences: [Mv::ZERO; 16],
            vectors: 0,
            mode_codes: [ModeCode::Likely; 16],
            chroma_mode: 0,
        }
    }

    pub(super) fn push_difference(&mut self, mv: Mv, predicted: Mv) {
        self.differences[self.vectors] = Mv { x: mv.x - predicted.x, y: mv.y - predicted.y };
        self.vectors += 1;
    }

    /// Writes everything up to the coefficients, spec 7.3.5. `pattern` is the
    /// coded block pattern. Not for skipped macroblocks, which have none of
    /// it, nor for raw ones.
    pub(super) fn write<S: Sink>(&self, sink: &mut S, inter_picture: bool, pattern: u8) {
        // In a P picture the intra types come after the five inter ones.
        let intra = if inter_picture { 5 } else { 0 };
        let mb_type = match self.kind {
            Kind::Inter(Shape::Whole) => 0,
            Kind::Inter(Shape::Rows) => 1,
            Kind::Inter(Shape::Columns) => 2,
            Kind::Inter(Shape::Quarters(_)) => 3,
            Kind::Intra4x4 => intra,
            // Spec table 7-11: the type also holds the whole pattern.
            Kind::Intra16x16(mode) => {
                let luma = if pattern & 15 != 0 { 12 } else { 0 };
                intra + 1 + u32::from(mode) + 4 * u32::from(pattern >> 4) + luma
            }
            Kind::Skip | Kind::Pcm => unreachable!("neither has a header"),
        };
        sink.ue(mb_type);
        if let Kind::Inter(Shape::Quarters(splits)) = self.kind {
            for split in splits {
                sink.ue(split as u32);
            }
        }
        if self.kind == Kind::Intra4x4 {
            for code in self.mode_codes {
                match code {
                    ModeCode::Likely => sink.put(1, 1),
                    ModeCode::Other(mode) => sink.put(u32::from(mode), 4),
                }
            }
        }
        for difference in &self.differences[..self.vectors] {
            sink.se(i32::from(difference.x));
            sink.se(i32::from(difference.y));
        }
        if self.kind.is_intra() {
            sink.ue(u32::from(self.chroma_mode));
        }
        let whole = matches!(self.kind, Kind::Intra16x16(_));
        if !whole {
            sink.ue(pattern_code(pattern, self.kind.is_intra()));
        }
        if whole || pattern != 0 {
            sink.se(0); // mb_qp_delta
        }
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
const PCM_TYPE: u32 = 25;

/// Most bits a raw macroblock takes: its type, up to 7 bits to a byte
/// boundary, and the samples.
pub(super) const PCM_BITS: u32 = 9 + 7 + 384 * 8;

/// The most bits a macroblock may take, spec A.3.1. A raw one always fits.
pub(super) const MOST_BITS: u32 = 3200;

/// Writes a macroblock as raw samples, spec 7.3.5.
pub(super) fn write_pcm(
    w: &mut BitWriter,
    inter_picture: bool,
    luma: &[u8; 256],
    chroma: &[[u8; 64]; 2],
) {
    w.ue(PCM_TYPE + if inter_picture { 5 } else { 0 });
    w.align();
    w.raw(luma);
    w.raw(chroma.as_flattened());
}

#[cfg(test)]
mod tests {
    use super::super::bits::Counter;
    use super::*;

    fn record(kind: Kind, mv: Mv, count: u8, mode: u8) -> Record {
        Record { kind, counts: [count; 24], modes: [mode; 16], motion: [mv; 16] }
    }

    const NOTHING: Around =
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

        let around = Around { left: Some(left), above: Some(above), ..NOTHING };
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
        let counts = Counts::new(&Around { left: Some(left), ..NOTHING });
        assert_eq!(counts.luma_table(0), table(3));
    }

    #[test]
    fn modes_are_predicted_from_both_sides() {
        let intra = record(Kind::Intra4x4, Mv::ZERO, 0, 1);
        let inter = record(Kind::Inter(Shape::Whole), Mv::ZERO, 0, DC_4X4);
        let modes = [7; 16];
        let around = Around { left: Some(intra), ..NOTHING };
        // A missing block makes it DC, although 1 would be smaller.
        assert_eq!(around.likely_mode(&modes, 0, 0), DC_4X4);
        assert_eq!(around.likely_mode(&modes, 0, 1), 1);
        assert_eq!(around.likely_mode(&modes, 2, 2), 7);
        // An inter macroblock exists and counts as DC: the other side can
        // still win.
        let around = Around { left: Some(inter), above: Some(intra), ..NOTHING };
        assert_eq!(around.likely_mode(&modes, 0, 0), 1);
        let around = Around { left: Some(inter), above: None, ..NOTHING };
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
            left: Some(left),
            above: Some(above),
            above_right: Some(right),
            above_left: Some(corner),
        };
        let mut motion = Motion::new(&around);
        assert_eq!(motion.predict(0, 0, 4, Partition::Other), Mv::new(8, 30));
        assert_eq!(motion.skip_vector(&around), Mv::new(8, 30));
        assert_eq!(motion.predict(0, 0, 4, Partition::Top16x8), Mv::new(8, 20));
        assert_eq!(motion.predict(0, 0, 2, Partition::Left8x16), Mv::new(4, 40));
        motion.set((0, 0), (2, 4), Mv::new(1, 1));
        assert_eq!(motion.predict(2, 0, 2, Partition::Right8x16), Mv::new(12, 30));
        motion.clear();
        // The lower half has nothing at its upper right, so the block to the
        // left of the one above stands in.
        motion.set((0, 0), (4, 2), Mv::new(1, 1));
        assert_eq!(motion.predict(0, 2, 4, Partition::Other), Mv::new(4, 40));
        assert_eq!(motion.predict(0, 2, 4, Partition::Bottom16x8), Mv::new(4, 40));
        // Without an upper right macroblock, the upper left one is used.
        let around = Around { above_right: None, ..around };
        assert_eq!(Motion::new(&around).predict(0, 0, 4, Partition::Other), Mv::new(8, 40));
        // Only a left neighbour: its vector, not a median with zeros.
        let around = Around { left: Some(left), ..NOTHING };
        let motion = Motion::new(&around);
        assert_eq!(motion.predict(0, 0, 4, Partition::Other), Mv::new(4, 40));
        assert_eq!(motion.skip_vector(&around), Mv::ZERO);
    }

    #[test]
    fn a_still_neighbour_stops_a_skipped_macroblock() {
        let whole = Kind::Inter(Shape::Whole);
        let (still, moving) = (record(whole, Mv::ZERO, 0, 2), record(whole, Mv::new(8, 8), 0, 2));
        let around = Around {
            left: Some(still),
            above: Some(moving),
            above_right: Some(moving),
            above_left: Some(moving),
        };
        let motion = Motion::new(&around);
        assert_eq!(motion.predict(0, 0, 4, Partition::Other), Mv::new(8, 8));
        assert_eq!(motion.skip_vector(&around), Mv::ZERO);
    }

    #[test]
    fn types_and_patterns_are_numbered_as_in_the_tables() {
        let bits = |header: &Header, inter, pattern| {
            let mut counter = Counter::default();
            header.write(&mut counter, inter, pattern);
            counter.0
        };
        // mb_type 0, two vector parts of 0, pattern code 0.
        let mut header = Header::new(Kind::Inter(Shape::Whole));
        header.push_difference(Mv::new(3, 3), Mv::new(3, 3));
        assert_eq!(bits(&header, true, 0), 4);
        // Pattern 15 has code number 11, and mb_qp_delta follows.
        assert_eq!(bits(&header, true, 15), 3 + 7 + 1);
        // Type 1 + 2, chroma mode 0, mb_qp_delta: no pattern of its own.
        let header = Header::new(Kind::Intra16x16(2));
        assert_eq!(bits(&header, false, 0), 5 + 1 + 1);
        // Type 5 + 1 + 2 + 8 + 12.
        assert_eq!(bits(&header, true, 0x2f), 9 + 1 + 1);
        let mut w = BitWriter::default();
        header.write(&mut w, true, 0x2f);
        assert_eq!(w.finish()[..2], [0b0000_1110, 0b1111_0000]);
    }
}
