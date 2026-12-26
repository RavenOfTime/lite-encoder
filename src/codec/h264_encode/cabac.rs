//! A macroblock as CABAC decisions: which context each one uses, spec 9.3.3,
//! and how values become decisions, spec 9.3.2. The writing side of the
//! decoder's `h264::cabac`.
//!
//! Everything here goes to a [`Bins`], which writes the decisions or adds up
//! what they cost.

use super::arith::{Bins, Contexts, Tally, BIT};
use super::macroblock::{
    Around, ChoicePrices, Counts, Header, Kind, Manner, ModeCode, PictureType, Record, Shape, Split,
    VectorPrices, BLOCK_ORDER, B_TYPES, LONG_VECTOR, PCM_TYPE,
};
use super::planes::Mv;
use super::residual::{ChromaCoded, LumaCoded};

/// First contexts of the syntax elements, spec table 9-34.
const SKIP_P: usize = 11;
const SKIP_B: usize = 24;
const TYPE_I: usize = 3;
const TYPE_P: usize = 14;
const TYPE_B: usize = 27;
/// The intra types inside P and B pictures.
const TYPE_I_IN_P: usize = 17;
const TYPE_I_IN_B: usize = 32;
const SUB_TYPE_P: usize = 21;
const SUB_TYPE_B: usize = 36;
const VECTOR: [usize; 2] = [40, 47];
const REFERENCE: usize = 54;
const QP_DELTA: usize = 60;
const CHROMA_MODE: usize = 64;
const LIKELY_MODE: usize = 68;
const OTHER_MODE: usize = 69;
const PATTERN_LUMA: usize = 73;
const PATTERN_CHROMA: usize = 77;
const WIDE_TRANSFORM: usize = 399;

/// The kinds of coefficient blocks, spec table 9-42 (`ctxBlockCat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Block {
    /// The DC values of an Intra_16x16 macroblock.
    LumaDc,
    /// The rest of its blocks.
    LumaAc,
    Luma,
    ChromaDc,
    ChromaAc,
    Luma8x8,
}

/// Where the contexts of one kind of block start.
struct Places {
    /// `coded_block_flag`, which 8x8 blocks do without.
    flag: usize,
    significant: usize,
    last: usize,
    level: usize,
    /// Contexts for how far a level goes beyond 1, less one.
    most_large: usize,
}

impl Block {
    /// Spec tables 9-34 and 9-40, for frame macroblocks.
    const fn places(self) -> Places {
        const OFFSETS: [(usize, usize); 5] = [(0, 0), (15, 10), (29, 20), (44, 30), (47, 39)];
        if let Block::Luma8x8 = self {
            return Places { flag: 0, significant: 402, last: 417, level: 426, most_large: 4 };
        }
        let (position, level) = OFFSETS[self as usize];
        Places {
            flag: 85 + 4 * self as usize,
            significant: 105 + position,
            last: 166 + position,
            level: 227 + level,
            most_large: if let Block::ChromaDc = self { 3 } else { 4 },
        }
    }

    /// Whether what a block of this kind costs depends on a context that is
    /// not the same in both sets.
    fn changes_with(self, a: &Contexts, b: &Contexts) -> bool {
        // How many contexts there are for either flag of a position.
        let (significant, last) = match self {
            Block::LumaDc | Block::Luma => (15, 15),
            Block::LumaAc | Block::ChromaAc => (14, 14),
            Block::ChromaDc => (3, 3),
            Block::Luma8x8 => (15, 9),
        };
        let places = self.places();
        a.differ(b, places.significant, significant)
            || a.differ(b, places.last, last)
            || a.differ(b, places.level, 5 + places.most_large + 1)
            || !matches!(self, Block::Luma8x8) && a.differ(b, places.flag, 4)
    }

    /// The contexts of `significant_coeff_flag` and
    /// `last_significant_coeff_flag` at a position, spec 9.3.3.1.3.
    #[inline(always)]
    fn position(self, i: usize) -> (usize, usize) {
        match self {
            Block::Luma8x8 => (SIGNIFICANT_8X8[i & 63].into(), LAST_8X8[i & 63].into()),
            Block::ChromaDc => (i.min(2), i.min(2)),
            _ => (i, i),
        }
    }
}

/// Spec table 9-43, for frame macroblocks. The last position has no flag.
const SIGNIFICANT_8X8: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, //
    4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8, 7, //
    7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, //
    12, 13, 11, 6, 9, 14, 10, 9, 11, 12, 13, 11, 14, 10, 12, 0,
];
const LAST_8X8: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, //
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, //
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, //
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 0,
];

/// How the levels coded so far in a block choose the contexts of the next
/// one, spec 9.3.3.1.3. Levels go from the last position to the first.
///
/// 0 to 3 count levels of 1 as long as there were no others; 4 to 7 stand for
/// one to four larger levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Seen(u8);

impl Seen {
    pub(super) const ALL: usize = 8;

    #[inline(always)]
    pub(super) fn index(self) -> usize {
        usize::from(self.0 & 7)
    }

    #[inline(always)]
    pub(super) fn from_index(i: usize) -> Self {
        Seen(i as u8 & 7)
    }

    /// After one more level of this size.
    #[inline(always)]
    pub(super) fn then(self, size: u32) -> Self {
        const NEXT: [[u8; 2]; 8] = [[1, 4], [2, 4], [3, 4], [3, 4], [4, 5], [5, 6], [6, 7], [7, 7]];
        Seen(NEXT[self.index()][usize::from(size > 1)])
    }

    /// The contexts of the first decision and of all others, counted from the
    /// block's first level context.
    #[inline(always)]
    fn contexts(self, most_large: usize) -> (usize, usize) {
        const FIRST: [u8; 8] = [1, 2, 3, 4, 0, 0, 0, 0];
        const OTHER: [u8; 8] = [0, 0, 0, 0, 1, 2, 3, 4];
        (FIRST[self.index()].into(), 5 + usize::from(OTHER[self.index()]).min(most_large))
    }
}

/// From this size on, levels go on with an Exp-Golomb code.
const LONG_LEVEL: u32 = 15;

/// Exp-Golomb code of order `k`, spec 9.3.2.3, in decisions that are as
/// likely one way as the other.
#[inline]
fn exp_golomb<B: Bins>(bins: &mut B, mut value: u32, mut k: u32) {
    let mut ones = 0;
    while value >= 1 << k {
        value -= 1 << k;
        k += 1;
        ones += 1;
    }
    bins.even((1 << (ones + 1)) - 2, ones + 1);
    bins.even(value, k);
}

/// Bits [`exp_golomb`] takes.
pub(super) const fn exp_golomb_length(value: u32, k: u32) -> u32 {
    let ones = ((value >> k) + 1).ilog2();
    2 * ones + 1 + k
}

/// What the macroblocks to the left and above say about the contexts of a
/// macroblock's header, spec 9.3.3.1.1.
#[derive(Debug, Clone)]
pub(super) struct Hints {
    /// How much to add to the first context of an element: 1 for the left
    /// neighbour and 1 or 2 for the upper one.
    skip: usize,
    kind: usize,
    /// The same for the type in a B picture.
    b_kind: usize,
    wide: usize,
    chroma_mode: usize,
    /// Whether the macroblock before in coding order changed the quantizer.
    delta: usize,
    /// Coded block patterns to the left and above. A missing macroblock
    /// counts as having all luma and no chroma.
    patterns: [u8; 2],
    /// Sizes of the vector differences in the 4x4 blocks to the left and
    /// above, as [`Record`] holds them, by list.
    vectors: [[[[u8; 2]; 4]; 2]; 2],
    /// Whether the 8x8 blocks to the left and above come from another picture
    /// than the first in the list, by list.
    far: [[[bool; 2]; 2]; 2],
}

/// A size of vector differences that no other one can bring below the
/// greatest threshold, 32.
const LARGE_DIFFERENCE: u16 = 64;

/// The size of a vector difference as neighbours remember it.
fn remembered(difference: Mv) -> [u8; 2] {
    [difference.x, difference.y].map(|part| part.unsigned_abs().min(LARGE_DIFFERENCE) as u8)
}

impl Hints {
    pub(super) fn new(around: &Around<'_>, quantizer_changed: bool) -> Self {
        let both = |holds: &dyn Fn(&Record) -> bool, upper: usize| {
            let is = |mb: Option<&Record>| usize::from(mb.is_some_and(holds));
            is(around.left) + upper * is(around.above)
        };
        let pattern = |mb: Option<&Record>| mb.map_or(0x0f, |mb| mb.pattern);
        let far = |mb: Option<&Record>, list: usize, quarters: [usize; 2]| {
            quarters.map(|i| {
                mb.is_some_and(|mb| mb.moves[list].references[i] > 0 && mb.direct >> i & 1 == 0)
            })
        };
        Hints {
            skip: both(&|mb| mb.kind != Kind::Skip, 1),
            kind: both(&|mb| !matches!(mb.kind, Kind::Intra4x4 | Kind::Intra8x8), 1),
            b_kind: both(&|mb| !matches!(mb.kind, Kind::Skip | Kind::Direct), 1),
            wide: both(&|mb| mb.wide, 1),
            chroma_mode: both(&|mb| mb.chroma_mode != 0, 1),
            delta: usize::from(quantizer_changed),
            patterns: [pattern(around.left), pattern(around.above)],
            vectors: [0, 1].map(|list| {
                [
                    around.left.map_or([[0; 2]; 4], |mb| mb.differences_right[list]),
                    around.above.map_or([[0; 2]; 4], |mb| mb.differences_below[list]),
                ]
            }),
            far: [0, 1].map(|list| [far(around.left, list, [1, 3]), far(around.above, list, [2, 3])]),
        }
    }

    /// The context of one luma bit of the coded block pattern, of which
    /// `pattern` holds the bits before it. A neighbour without coefficients
    /// counts.
    fn luma_pattern(&self, pattern: u8, block: usize) -> usize {
        let empty = |pattern: u8, block: usize| usize::from(pattern >> block & 1 == 0);
        let left = if block % 2 == 1 { empty(pattern, block - 1) } else { empty(self.patterns[0], block + 1) };
        let above = if block > 1 { empty(pattern, block - 2) } else { empty(self.patterns[1], block + 2) };
        PATTERN_LUMA + left + 2 * above
    }

    /// The context of the first (`large` false) or second chroma decision.
    fn chroma_pattern(&self, large: bool) -> usize {
        let [left, above] = self.patterns.map(|p| match large {
            false => usize::from(p >> 4 != 0),
            true => usize::from(p >> 4 == 2),
        });
        PATTERN_CHROMA + left + 2 * above + if large { 4 } else { 0 }
    }

    /// What the neighbours of the whole macroblock make of the first context
    /// of each part of a vector difference.
    fn vector_increments(&self, list: usize) -> [usize; 2] {
        let [left, above] = self.vectors[list];
        [0, 1].map(|part| vector_increment(left[0][part], above[0][part]))
    }
}

/// Spec 9.3.3.1.1.7: how large the differences of both neighbours are.
fn vector_increment(left: u8, above: u8) -> usize {
    match u16::from(left) + u16::from(above) {
        0..3 => 0,
        3..=32 => 1,
        _ => 2,
    }
}

/// `mb_skip_flag`, which every macroblock of a P or B picture has.
#[inline]
pub(super) fn write_skip<B: Bins>(bins: &mut B, picture: PictureType, hints: &Hints, skipped: bool) {
    let first = if picture == PictureType::B { SKIP_B } else { SKIP_P };
    bins.bin(first + hints.skip, u32::from(skipped));
}

/// An intra `mb_type`, spec table 9-36: 0 for prediction by blocks, 25 for
/// raw samples and between them Intra_16x16 with its mode and pattern. P and B
/// pictures say before it that it is not an inter type.
fn write_intra_type<B: Bins>(bins: &mut B, hints: &Hints, picture: PictureType, mb_type: u32) {
    // They have fewer contexts for them, some used twice.
    let few = |first: usize| (first, [1, 2, 2, 3, 3].map(|i| first + i));
    let (first, [luma, chroma, large, high, low]) = match picture {
        PictureType::I => (TYPE_I + hints.kind, [3, 4, 5, 6, 7].map(|i| TYPE_I + i)),
        PictureType::P => {
            bins.bin(TYPE_P, 1);
            few(TYPE_I_IN_P)
        }
        PictureType::B => {
            write_b_type(bins, hints, B_TYPES);
            few(TYPE_I_IN_B)
        }
    };
    bins.bin(first, u32::from(mb_type != 0));
    if mb_type == 0 {
        return;
    }
    let raw = mb_type == PCM_TYPE;
    bins.end(u32::from(raw));
    if raw {
        return;
    }
    let number = mb_type - 1;
    let (mode, chroma_pattern) = (number % 4, number / 4 % 3);
    bins.bin(luma, u32::from(number >= 12));
    bins.bin(chroma, u32::from(chroma_pattern != 0));
    if chroma_pattern != 0 {
        bins.bin(large, u32::from(chroma_pattern == 2));
    }
    bins.bin(high, mode >> 1);
    bins.bin(low, mode & 1);
}

/// One part of a vector difference, spec 9.3.2.3.
#[inline]
fn write_difference<B: Bins>(bins: &mut B, part: usize, increment: usize, value: i32) {
    let size = value.unsigned_abs();
    let first = VECTOR[part];
    bins.bin(first + increment, u32::from(size > 0));
    if size == 0 {
        return;
    }
    for i in 1..LONG_VECTOR.min(size + 1) {
        bins.bin(first + 2 + i.min(4) as usize, u32::from(size > i));
    }
    if size >= LONG_VECTOR {
        exp_golomb(bins, size - LONG_VECTOR, 3);
    }
    bins.even(u32::from(value < 0), 1);
}

/// The places in a list that a macroblock says, spec 9.3.2.1 and
/// 9.3.3.1.1.6.
fn write_references<B: Bins>(bins: &mut B, hints: &Hints, header: &Header, manner: &Manner, list: usize) {
    let [left, above] = hints.far[list];
    let far = |quarter: usize| header.references[list][quarter] > 0 && header.says(list, quarter);
    for (quarter, reference) in header.written_references(list, manner) {
        let left = if quarter % 2 == 1 { far(quarter - 1) } else { left[quarter / 2] };
        let above = if quarter > 1 { far(quarter - 2) } else { above[quarter % 2] };
        write_reference(bins, usize::from(left) + 2 * usize::from(above), reference);
    }
}

/// As many ones as its number, and a zero.
fn write_reference<B: Bins>(bins: &mut B, increment: usize, reference: u32) {
    for i in 0..=reference {
        let context = match i {
            0 => increment,
            1 => 4,
            _ => 5,
        };
        bins.bin(REFERENCE + context, u32::from(i < reference));
    }
}

/// Vector differences around and inside a macroblock: `[row + 1][column + 1]`
/// of 4x4 blocks.
struct Differences([[[u8; 2]; 5]; 5]);

impl Differences {
    fn new(hints: &Hints, list: usize) -> Self {
        let mut cells = [[[0; 2]; 5]; 5];
        for i in 0..4 {
            cells[i + 1][0] = hints.vectors[list][0][i];
            cells[0][i + 1] = hints.vectors[list][1][i];
        }
        Differences(cells)
    }

    fn set(&mut self, (x, y): (usize, usize), (width, height): (usize, usize), size: [u8; 2]) {
        for row in &mut self.0[y + 1..y + 1 + height] {
            row[x + 1..x + 1 + width].fill(size);
        }
    }
}

/// Calls `with` for each part of an inter macroblock in coding order: where
/// it starts and its size, in 4x4 blocks.
fn for_each_part(shape: Shape, mut with: impl FnMut((usize, usize), (usize, usize))) {
    match shape {
        Shape::Whole => with((0, 0), (4, 4)),
        Shape::Rows => [0, 2].into_iter().for_each(|y| with((0, y), (4, 2))),
        Shape::Columns => [0, 2].into_iter().for_each(|x| with((x, 0), (2, 4))),
        Shape::Quarters(splits) => {
            for (i, split) in splits.into_iter().enumerate() {
                for (x, y) in split.places() {
                    with((i % 2 * 2 + x, i / 2 * 2 + y), split.part());
                }
            }
        }
    }
}

/// The sizes of a macroblock's vector differences in its right column and in
/// its lowest row, for the macroblocks after it.
pub(super) fn outer_differences(header: &Header, list: usize) -> [[[u8; 2]; 4]; 2] {
    let (mut right, mut below) = ([[0; 2]; 4], [[0; 2]; 4]);
    if let Kind::Inter(shape) = header.kind {
        let mut differences = header.differences[list].into_iter();
        for_each_part(shape, |(x, y), (width, height)| {
            if !header.says(list, y / 2 * 2 + x / 2) {
                return;
            }
            let size = remembered(differences.next().unwrap_or(Mv::ZERO));
            if x + width == 4 {
                right[y..y + height].fill(size);
            }
            if y + height == 4 {
                below[x..x + width].fill(size);
            }
        });
    }
    [right, below]
}

/// `rem_intra4x4_pred_mode` and what says whether there is one.
#[inline]
fn write_mode<B: Bins>(bins: &mut B, code: ModeCode) {
    match code {
        ModeCode::Likely => bins.bin(LIKELY_MODE, 1),
        ModeCode::Other(mode) => {
            bins.bin(LIKELY_MODE, 0);
            for i in 0..3 {
                bins.bin(OTHER_MODE, u32::from(mode) >> i & 1);
            }
        }
    }
}

/// `coded_block_pattern`, spec 9.3.2.6.
fn write_pattern<B: Bins>(bins: &mut B, hints: &Hints, pattern: u8) {
    for block in 0..4 {
        // Only the bits before this one are looked at.
        bins.bin(hints.luma_pattern(pattern, block), u32::from(pattern >> block & 1));
    }
    let chroma = pattern >> 4;
    bins.bin(hints.chroma_pattern(false), u32::from(chroma != 0));
    if chroma != 0 {
        bins.bin(hints.chroma_pattern(true), u32::from(chroma == 2));
    }
}

/// The decisions of `mb_qp_delta`: how many there are says which it is, spec
/// table 9-3, and all but the last are a 1. `increment` is 1 when the
/// macroblock before changed the quantizer too.
pub(super) fn for_quantizer(increment: usize, delta: i32, mut bin: impl FnMut(usize, u32)) {
    let number = if delta > 0 { 2 * delta as u32 - 1 } else { 2 * delta.unsigned_abs() };
    for i in 0..=number {
        let context = match i {
            0 => increment,
            1 => 2,
            _ => 3,
        };
        bin(QP_DELTA + context, u32::from(i < number));
    }
}

/// Everything of a macroblock up to its coefficients, spec 7.3.5, but for
/// `mb_skip_flag`. Not for skipped and raw macroblocks.
pub(super) fn write_header<B: Bins>(
    bins: &mut B,
    hints: &Hints,
    header: &Header,
    manner: &Manner,
    pattern: u8,
) {
    let (between, wide_allowed) = (manner.picture == PictureType::B, manner.wide_allowed);
    let mut whole = false;
    match header.kind {
        Kind::Direct => write_b_type(bins, hints, 0),
        Kind::Inter(shape) => {
            match between {
                true => write_b_type(bins, hints, header.b_type() as usize),
                false => write_shape(bins, shape),
            }
            if let Shape::Quarters(splits) = shape {
                for (quarter, split) in splits.into_iter().enumerate() {
                    match between {
                        true => write_b_quarter(bins, header.b_quarter_type(quarter) as usize),
                        false => write_split(bins, split),
                    }
                }
            }
            let lists = if between { 0..2 } else { 0..1 };
            for list in lists.clone() {
                write_references(bins, hints, header, manner, list);
            }
            for list in lists {
                write_differences(bins, hints, header, shape, list);
            }
        }
        kind => {
            whole = matches!(kind, Kind::Intra16x16(_));
            write_intra_type(bins, hints, manner.picture, header.intra_type(pattern));
            let codes = match kind {
                Kind::Intra4x4 => 16,
                Kind::Intra8x8 => 4,
                _ => 0,
            };
            if codes > 0 && wide_allowed {
                bins.bin(WIDE_TRANSFORM + hints.wide, u32::from(header.wide));
            }
            for &code in &header.mode_codes[..codes] {
                write_mode(bins, code);
            }
            write_chroma_mode(bins, hints, header.chroma_mode);
        }
    }
    if !whole {
        write_pattern(bins, hints, pattern);
        if header.kind.may_choose_transform() && pattern & 15 != 0 && wide_allowed {
            bins.bin(WIDE_TRANSFORM + hints.wide, u32::from(header.wide));
        }
    }
    if whole || pattern != 0 {
        bins.quantizer(hints.delta, header.qp_delta);
    }
}

/// The vector differences of one list.
fn write_differences<B: Bins>(bins: &mut B, hints: &Hints, header: &Header, shape: Shape, list: usize) {
    let mut around = Differences::new(hints, list);
    let mut differences = header.differences[list].into_iter();
    for_each_part(shape, |(x, y), size| {
        if !header.says(list, y / 2 * 2 + x / 2) {
            return;
        }
        let difference = differences.next().unwrap_or(Mv::ZERO);
        let (left, above) = (around.0[y + 1][x], around.0[y][x + 1]);
        for (part, value) in [difference.x, difference.y].into_iter().enumerate() {
            let increment = vector_increment(left[part], above[part]);
            write_difference(bins, part, increment, value.into());
        }
        around.set((x, y), size, remembered(difference));
    });
}

/// Writes the last `length` bits of `code`, the first three in contexts of
/// their own; which one the third gets depends on the second, spec 9.3.3.1.2.
#[inline]
fn write_code<B: Bins>(bins: &mut B, contexts: [usize; 5], (code, length): (u32, u32)) {
    let [first, second, third, third_after_0, others] = contexts;
    for i in 0..length {
        let context = match i {
            0 => first,
            1 => second,
            2 if code >> (length - 2) & 1 == 1 => third,
            2 => third_after_0,
            _ => others,
        };
        bins.bin(context, code >> (length - 1 - i) & 1);
    }
}

/// The inter `mb_type`s of a B picture and, with [`B_TYPES`], what comes
/// before an intra one, spec table 9-37 (b).
fn write_b_type<B: Bins>(bins: &mut B, hints: &Hints, mb_type: usize) {
    const CODES: [(u32, u32); B_TYPES + 1] = [
        (0b0, 1),
        (0b100, 3),
        (0b101, 3),
        (0b11_0000, 6),
        (0b11_0001, 6),
        (0b11_0010, 6),
        (0b11_0011, 6),
        (0b11_0100, 6),
        (0b11_0101, 6),
        (0b11_0110, 6),
        (0b11_0111, 6),
        (0b11_1110, 6),
        (0b111_0000, 7),
        (0b111_0001, 7),
        (0b111_0010, 7),
        (0b111_0011, 7),
        (0b111_0100, 7),
        (0b111_0101, 7),
        (0b111_0110, 7),
        (0b111_0111, 7),
        (0b111_1000, 7),
        (0b111_1001, 7),
        (0b11_1111, 6),
        (0b11_1101, 6),
    ];
    let contexts = [hints.b_kind, 3, 4, 5, 5].map(|i| TYPE_B + i);
    write_code(bins, contexts, CODES[mb_type]);
}

/// `sub_mb_type` in a B picture, spec table 9-38.
fn write_b_quarter<B: Bins>(bins: &mut B, sub_mb_type: usize) {
    const CODES: [(u32, u32); 4] = [(0b0, 1), (0b100, 3), (0b101, 3), (0b1_1000, 5)];
    write_code(bins, [0, 1, 2, 3, 3].map(|i| SUB_TYPE_B + i), CODES[sub_mb_type]);
}

/// The inter `mb_type`s of a P picture, spec table 9-37 (b).
fn write_shape<B: Bins>(bins: &mut B, shape: Shape) {
    let (halves, last) = match shape {
        Shape::Whole => (0, 0),
        Shape::Rows => (1, 1),
        Shape::Columns => (1, 0),
        Shape::Quarters(_) => (0, 1),
    };
    bins.bin(TYPE_P, 0);
    bins.bin(TYPE_P + 1, halves);
    bins.bin(TYPE_P + 2 + halves as usize, last);
}

/// `sub_mb_type` in a P picture, spec table 9-38.
fn write_split<B: Bins>(bins: &mut B, split: Split) {
    bins.bin(SUB_TYPE_P, u32::from(split == Split::Whole));
    if split != Split::Whole {
        bins.bin(SUB_TYPE_P + 1, u32::from(split != Split::Rows));
        if split != Split::Rows {
            bins.bin(SUB_TYPE_P + 2, u32::from(split == Split::Columns));
        }
    }
}

/// `intra_chroma_pred_mode`: as many ones as its number, and a zero unless
/// it is the last.
fn write_chroma_mode<B: Bins>(bins: &mut B, hints: &Hints, mode: u8) {
    for i in 0..(mode + 1).min(3) {
        let context = if i == 0 { hints.chroma_mode } else { 3 };
        bins.bin(CHROMA_MODE + context, u32::from(i < mode));
    }
}

/// The type of a macroblock of raw samples. [`super::arith::ArithmeticWriter::raw`]
/// takes them after it.
pub(super) fn write_raw_type<B: Bins>(bins: &mut B, hints: &Hints, picture: PictureType) {
    write_intra_type(bins, hints, picture, PCM_TYPE);
}

/// One block of coefficients, spec 7.3.5.3.3. `levels` covers exactly the
/// positions the block can code. `increment` is what the neighbours add to
/// the context of `coded_block_flag`.
#[inline]
fn write_block<B: Bins>(bins: &mut B, block: Block, levels: &[i16], increment: usize) {
    let places = block.places();
    let last = levels.iter().rposition(|&level| level != 0);
    if block != Block::Luma8x8 {
        bins.bin(places.flag + increment, u32::from(last.is_some()));
    }
    let Some(last) = last else { return };
    for (i, &level) in levels[..=last].iter().enumerate() {
        // The last position of all needs no flags: it is the only one left.
        if i + 1 == levels.len() {
            break;
        }
        let (significant, final_one) = block.position(i);
        bins.bin(places.significant + significant, u32::from(level != 0));
        if level != 0 {
            bins.bin(places.last + final_one, u32::from(i == last));
        }
    }
    let mut seen = Seen::default();
    for &level in levels[..=last].iter().rev().filter(|&&level| level != 0) {
        let size = u32::from(level.unsigned_abs());
        let (first, other) = seen.contexts(places.most_large);
        bins.bin(places.level + first, u32::from(size > 1));
        if size > 1 {
            for _ in 2..size.min(LONG_LEVEL) {
                bins.bin(places.level + other, 1);
            }
            if size < LONG_LEVEL {
                bins.bin(places.level + other, 0);
            } else {
                exp_golomb(bins, size - LONG_LEVEL, 0);
            }
        }
        bins.even(u32::from(level < 0), 1);
        seen = seen.then(size);
    }
}

/// The coefficients of a macroblock, spec 7.3.5.3.
pub(super) fn write_residual<B: Bins>(
    bins: &mut B,
    counts: &Counts,
    luma: &LumaCoded,
    chroma: &ChromaCoded,
    intra: bool,
) {
    let mut counts = *counts;
    let (kind, first) = match &luma.dc {
        Some(dc) => {
            write_block(bins, Block::LumaDc, dc, counts.dc_increment(0, intra));
            (Block::LumaAc, 1)
        }
        None => (Block::Luma, 0),
    };
    for (group, blocks) in BLOCK_ORDER.as_chunks::<4>().0.iter().enumerate() {
        if luma.pattern >> group & 1 == 0 {
            continue;
        }
        if luma.wide {
            write_block(bins, Block::Luma8x8, &luma.wide_levels[group], 0);
            continue;
        }
        for &b in blocks {
            write_block(bins, kind, &luma.levels[b][first..], counts.luma_increment(b, intra));
            counts.set_luma(b, luma.counts[b]);
        }
    }
    if chroma.pattern > 0 {
        for (component, dc) in chroma.dc.iter().enumerate() {
            let increment = counts.dc_increment(1 + component, intra);
            write_block(bins, Block::ChromaDc, dc, increment);
        }
    }
    if chroma.pattern > 1 {
        for b in 0..8 {
            let increment = counts.chroma_increment(b / 4, b % 4, intra);
            write_block(bins, Block::ChromaAc, &chroma.levels[b][1..], increment);
            counts.set_chroma(b / 4, b % 4, chroma.counts[b]);
        }
    }
}

/// What the levels and positions of one kind of block cost, as the contexts
/// stand. All prices are in parts of [`BIT`].
///
/// A block's price is that of saying "nothing here" at every position before
/// the last one, corrected where that is wrong. So a choice about one level
/// changes only a few terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BlockPrices<const N: usize> {
    /// The last coefficient being here, with "nothing" at all positions
    /// before.
    pub(super) last: [u32; N],
    /// Another coefficient being here instead of nothing.
    pub(super) more: [i32; N],
    /// By what was [`Seen`]: a level of 1, one that is larger, and every step
    /// beyond 2. With the sign.
    one: [u32; Seen::ALL],
    larger: [u32; Seen::ALL],
    step: [u32; Seen::ALL],
    /// What ends a level before it becomes long.
    stop: [u32; Seen::ALL],
    /// `coded_block_flag` being 0 and 1, by its context.
    flags: [[u32; 2]; 4],
}

impl<const N: usize> BlockPrices<N> {
    const NONE: Self = BlockPrices {
        last: [0; N],
        more: [0; N],
        one: [0; Seen::ALL],
        larger: [0; Seen::ALL],
        step: [0; Seen::ALL],
        stop: [0; Seen::ALL],
        flags: [[0; 2]; 4],
    };

    /// For blocks that code the positions from `first` on, of which there are
    /// `count`.
    fn update(&mut self, tally: &Tally, block: Block, first: usize, count: usize) {
        let places = block.places();
        let prices = self;
        let mut nothing = 0;
        for i in 0..count {
            let at = (i + first) % N;
            if i + 1 == count {
                prices.last[at] = nothing;
                break;
            }
            let (significant, last) = block.position(i);
            let (significant, last) = (places.significant + significant, places.last + last);
            let (absent, present) = (tally.of(significant, 0), tally.of(significant, 1));
            prices.last[at] = nothing + present + tally.of(last, 1);
            prices.more[at] = (present + tally.of(last, 0)) as i32 - absent as i32;
            nothing += absent;
        }
        for i in 0..Seen::ALL {
            let (first, other) = Seen::from_index(i).contexts(places.most_large);
            let (first, other) = (places.level + first, places.level + other);
            prices.one[i] = BIT + tally.of(first, 0);
            prices.larger[i] = BIT + tally.of(first, 1);
            prices.step[i] = tally.of(other, 1);
            prices.stop[i] = tally.of(other, 0);
        }
        if block != Block::Luma8x8 {
            prices.flags = std::array::from_fn(|i| [0, 1].map(|flag| tally.of(places.flag + i, flag)));
        }
    }

    /// A level of this size, which is not 0.
    #[inline(always)]
    pub(super) fn level(&self, seen: Seen, size: u32) -> u32 {
        let i = seen.index();
        match size {
            1 => self.one[i],
            2..LONG_LEVEL => self.larger[i] + (size - 2) * self.step[i] + self.stop[i],
            _ => {
                let code = exp_golomb_length(size - LONG_LEVEL, 0);
                self.larger[i] + (LONG_LEVEL - 2) * self.step[i] + code * BIT
            }
        }
    }

    /// `coded_block_flag` being 0 and 1 in this context.
    #[inline(always)]
    pub(super) fn flag(&self, increment: usize) -> [u32; 2] {
        self.flags[increment & 3]
    }

    /// A whole block but for its flag. Bit `i` of `mask` is set where
    /// `levels[i]` is not 0; there is at least one.
    #[inline]
    pub(super) fn count(&self, levels: &[i16; N], mask: u64) -> u32 {
        let mut rest = mask;
        let mut seen = Seen::default();
        let mut price = 0i32;
        while rest != 0 {
            let at = 63 - rest.leading_zeros();
            rest ^= 1 << at;
            let at = at as usize % N;
            let size = u32::from(levels[at].unsigned_abs());
            price += self.level(seen, size) as i32 + self.more[at];
            seen = seen.then(size);
        }
        let last = (63 - mask.leading_zeros()) as usize % N;
        (price - self.more[last] + self.last[last] as i32) as u32
    }
}

/// What a macroblock's blocks cost as the contexts stand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Prices {
    /// The contexts they are for.
    contexts: Contexts,
    pub(super) luma_dc: BlockPrices<16>,
    pub(super) luma_ac: BlockPrices<16>,
    pub(super) luma: BlockPrices<16>,
    pub(super) chroma_dc: BlockPrices<16>,
    pub(super) chroma_ac: BlockPrices<16>,
    pub(super) luma_8x8: BlockPrices<64>,
}

impl Prices {
    pub(super) fn new(contexts: &Contexts) -> Self {
        let mut prices = Prices {
            contexts: contexts.clone(),
            luma_dc: BlockPrices::NONE,
            luma_ac: BlockPrices::NONE,
            luma: BlockPrices::NONE,
            chroma_dc: BlockPrices::NONE,
            chroma_ac: BlockPrices::NONE,
            luma_8x8: BlockPrices::NONE,
        };
        prices.work_out(contexts, |_| true);
        prices
    }

    /// Works those out again that depend on contexts that changed. One
    /// macroblock seldom has blocks of every kind.
    pub(super) fn update(&mut self, contexts: &Contexts) {
        let before = std::mem::replace(&mut self.contexts, contexts.clone());
        self.work_out(contexts, |block| block.changes_with(&before, contexts));
    }

    #[inline(always)]
    fn work_out(&mut self, contexts: &Contexts, is_wanted: impl Fn(Block) -> bool) {
        let tally = Tally::new(contexts);
        for (prices, block, first, count) in [
            (&mut self.luma_dc, Block::LumaDc, 0, 16),
            (&mut self.luma_ac, Block::LumaAc, 1, 15),
            (&mut self.luma, Block::Luma, 0, 16),
            (&mut self.chroma_dc, Block::ChromaDc, 0, 4),
            (&mut self.chroma_ac, Block::ChromaAc, 1, 15),
        ] {
            if is_wanted(block) {
                prices.update(&tally, block, first, count);
            }
        }
        if is_wanted(Block::Luma8x8) {
            self.luma_8x8.update(&tally, Block::Luma8x8, 0, 64);
        }
    }
}

/// What the open choices of a macroblock's header cost as the contexts stand.
pub(super) fn choice_prices(contexts: &Contexts, hints: &Hints, manner: &Manner) -> ChoicePrices {
    let price = |write: &dyn Fn(&mut Tally)| {
        let mut tally = Tally::new(contexts);
        write(&mut tally);
        tally.price
    };
    // Without what `VectorPrices` adds for the sign and the rest.
    let vectors = |list: usize| {
        let increments = hints.vector_increments(list);
        VectorPrices::new(std::array::from_fn(|part| {
            std::array::from_fn(|size| {
                price(&|tally| write_difference(tally, part, increments[part], size as i32))
                    - VectorPrices::ends(size as u32)
            })
        }))
    };
    let references = |list: usize| {
        let [left, above] = hints.far[list].map(|far| usize::from(far[0]));
        let count = manner.references[list];
        std::array::from_fn(|i| match i < count.into() && count > 1 {
            true => price(&|tally| write_reference(tally, left + 2 * above, i as u32)),
            false => 0,
        })
    };
    let mut prices = ChoicePrices {
        shapes: [Shape::Whole, Shape::Rows, Shape::Columns, Shape::Quarters([Split::Whole; 4])]
            .map(|shape| price(&|tally| write_shape(tally, shape))),
        splits: [Split::Whole, Split::Rows, Split::Columns, Split::Quarters]
            .map(|split| price(&|tally| write_split(tally, split))),
        likely_mode: price(&|tally| write_mode(tally, ModeCode::Likely)),
        other_modes: std::array::from_fn(|i| {
            price(&|tally| write_mode(tally, ModeCode::Other(i as u8)))
        }),
        chroma_modes: std::array::from_fn(|i| {
            price(&|tally| write_chroma_mode(tally, hints, i as u8))
        }),
        transforms: [0, 1].map(|flag| price(&|tally| tally.bin(WIDE_TRANSFORM + hints.wide, flag))),
        vectors: [vectors(0), VectorPrices::CAVLC],
        references: [references(0), references(1)],
        ..ChoicePrices::CAVLC
    };
    if manner.picture == PictureType::B {
        prices.b_types = std::array::from_fn(|i| price(&|tally| write_b_type(tally, hints, i)));
        prices.b_quarters = std::array::from_fn(|i| price(&|tally| write_b_quarter(tally, i)));
        prices.vectors[1] = vectors(1);
    }
    prices
}

#[cfg(test)]
mod tests {
    use super::super::macroblock::{Moves, PictureType};
    use super::*;

    /// Writes decisions down with their contexts.
    #[derive(Debug, Default)]
    struct Log(Vec<(usize, u32)>);

    /// What an end and a decision without context are noted as. 276 is the
    /// number the standard gives the former.
    const END: usize = 276;
    const EVEN: usize = 9999;

    impl Bins for Log {
        fn bin(&mut self, context: usize, value: u32) {
            self.0.push((context, value));
        }

        fn even(&mut self, value: u32, count: u32) {
            self.0.extend((0..count).rev().map(|i| (EVEN, value >> i & 1)));
        }

        fn end(&mut self, value: u32) {
            self.0.push((END, value));
        }
    }

    fn log(write: impl FnOnce(&mut Log)) -> Vec<(usize, u32)> {
        let mut log = Log::default();
        write(&mut log);
        log.0
    }

    fn hints(left: Option<Record>, above: Option<Record>) -> Hints {
        Hints::new(&Around { left: left.as_ref(), above: above.as_ref(), above_right: None, above_left: None }, false)
    }

    fn of(kind: Kind) -> Record {
        Record { kind, ..Record::EMPTY }
    }

    const MOVING: Kind = Kind::Inter(Shape::Whole);

    fn manner(picture: PictureType, wide_allowed: bool) -> Manner {
        Manner { picture, wide_allowed, references: [1, 1] }
    }

    /// Working out only what changed must give what working out everything
    /// does, whichever contexts a macroblock used.
    #[test]
    fn prices_follow_their_contexts() {
        let mut contexts = Contexts::new(super::super::arith::Start::Intra, 30);
        let mut prices = Prices::new(&contexts);
        for context in (85..277).chain(402..436) {
            for value in [0, 1] {
                contexts.learn(context, value);
                prices.update(&contexts);
                assert!(prices == Prices::new(&contexts), "context {context}");
            }
        }
    }

    /// Spec 9.3.3.1.1.1: neighbours that are there and not skipped count.
    #[test]
    fn skipping_looks_at_both_neighbours() {
        let context = |left: Option<Kind>, above: Option<Kind>| {
            let hints = hints(left.map(of), above.map(of));
            log(|log| write_skip(log, PictureType::P, &hints, true))
        };
        assert_eq!(context(None, None), [(11, 1)]);
        assert_eq!(context(Some(Kind::Skip), Some(Kind::Skip)), [(11, 1)]);
        assert_eq!(context(Some(MOVING), Some(Kind::Skip)), [(12, 1)]);
        assert_eq!(context(Some(Kind::Skip), Some(MOVING)), [(12, 1)]);
        assert_eq!(context(Some(Kind::Pcm), Some(Kind::Intra4x4)), [(13, 1)]);
        // With 24 to 26 in a B picture, where a direct one is not skipped.
        let near = hints(Some(of(Kind::Direct)), Some(of(Kind::Skip)));
        assert_eq!(log(|log| write_skip(log, PictureType::B, &near, false)), [(25, 0)]);
    }

    /// Spec tables 9-36, 9-37 and 9-38.
    #[test]
    fn types_are_the_strings_of_the_tables() {
        let near = hints(Some(of(Kind::Intra16x16(0))), Some(of(Kind::Intra4x4)));
        let typed = |picture, mb_type| log(|log| write_intra_type(log, &near, picture, mb_type));
        let intra = |mb_type| typed(PictureType::I, mb_type);
        let inter = |mb_type| typed(PictureType::P, mb_type)[1..].to_vec();
        assert_eq!(intra(0), [(4, 0)]);
        assert_eq!(intra(25), [(4, 1), (END, 1)]);
        // I_16x16_1_0_0 and I_16x16_2_2_1.
        let plain = [(4, 1), (END, 0), (6, 0), (7, 0), (9, 0), (10, 1)];
        assert_eq!(intra(2), plain);
        let full = [(4, 1), (END, 0), (6, 1), (7, 1), (8, 1), (9, 1), (10, 0)];
        assert_eq!(intra(23), full);
        assert_eq!(inter(0), [(17, 0)]);
        assert_eq!(inter(2), [(17, 1), (END, 0), (18, 0), (19, 0), (20, 0), (20, 1)]);
        let full = [(17, 1), (END, 0), (18, 1), (19, 1), (19, 1), (20, 1), (20, 0)];
        assert_eq!(inter(23), full);

        let shape = |shape| log(|log| write_shape(log, shape));
        assert_eq!(shape(Shape::Whole), [(14, 0), (15, 0), (16, 0)]);
        assert_eq!(shape(Shape::Rows), [(14, 0), (15, 1), (17, 1)]);
        assert_eq!(shape(Shape::Columns), [(14, 0), (15, 1), (17, 0)]);
        assert_eq!(shape(Shape::Quarters([Split::Whole; 4])), [(14, 0), (15, 0), (16, 1)]);
        let split = |split| log(|log| write_split(log, split));
        assert_eq!(split(Split::Whole), [(21, 1)]);
        assert_eq!(split(Split::Rows), [(21, 0), (22, 0)]);
        assert_eq!(split(Split::Columns), [(21, 0), (22, 1), (23, 1)]);
        assert_eq!(split(Split::Quarters), [(21, 0), (22, 1), (23, 0)]);
    }

    /// The same tables for B pictures, and spec 9.3.3.1.1.3: neighbours count
    /// that say how they move, or that are intra.
    #[test]
    fn types_of_b_pictures_are_the_strings_of_the_tables() {
        let of_type = |left: Kind, above: Kind, mb_type| {
            log(|log| write_b_type(log, &hints(Some(of(left)), Some(of(above))), mb_type))
        };
        assert_eq!(of_type(Kind::Skip, Kind::Direct, 0), [(27, 0)]);
        assert_eq!(of_type(MOVING, Kind::Direct, 0), [(28, 0)]);
        assert_eq!(of_type(MOVING, Kind::Pcm, 0), [(29, 0)]);
        let alone = |mb_type| of_type(Kind::Skip, Kind::Skip, mb_type);
        assert_eq!(alone(1), [(27, 1), (30, 0), (32, 0)]);
        assert_eq!(alone(2), [(27, 1), (30, 0), (32, 1)]);
        let long = |mb_type| {
            let bins = alone(mb_type);
            let contexts: Vec<_> = bins.iter().map(|&(context, _)| context).collect();
            assert_eq!(contexts, [27, 30, 31, 32, 32, 32, 32][..bins.len()]);
            bins.iter().map(|(_, bin)| bin.to_string()).collect::<String>()
        };
        let strings = ["110000", "110001", "110010", "110011", "110100", "110101", "110110",
            "110111", "111110", "1110000", "1110001", "1110010", "1110011", "1110100", "1110101",
            "1110110", "1110111", "1111000", "1111001", "111111", "111101"];
        for (mb_type, string) in (3..).zip(strings) {
            assert_eq!(long(mb_type), string, "{mb_type}");
        }
        let quarter = |sub_mb_type| log(|log| write_b_quarter(log, sub_mb_type));
        assert_eq!(quarter(0), [(36, 0)]);
        assert_eq!(quarter(1), [(36, 1), (37, 0), (39, 0)]);
        assert_eq!(quarter(2), [(36, 1), (37, 0), (39, 1)]);
        assert_eq!(quarter(3), [(36, 1), (37, 1), (38, 0), (39, 0), (39, 0)]);
        // An intra one comes after the last of them, with contexts from 32 on.
        let near = hints(None, None);
        let intra = log(|log| write_intra_type(log, &near, PictureType::B, 2));
        assert_eq!(intra[6..], [(32, 1), (END, 0), (33, 0), (34, 0), (35, 0), (35, 1)]);
        assert_eq!(intra[..6], alone(B_TYPES));
    }

    /// Spec 9.3.2.3 and 9.3.3.1.1.7.
    #[test]
    fn vector_differences_use_the_sum_of_their_neighbours() {
        let first = |left: u8, above: u8| {
            let mut near = [of(MOVING); 2];
            near[0].differences_right[0][0] = [left, 0];
            near[1].differences_below[0][0] = [above, 0];
            let hints = hints(Some(near[0]), Some(near[1]));
            hints.vector_increments(0)
        };
        for ((left, above), increment) in
            [((0, 2), 0), ((1, 2), 1), ((3, 0), 1), ((16, 16), 1), ((16, 17), 2), ((64, 64), 2)]
        {
            assert_eq!(first(left, above), [increment, 0], "{left} and {above}");
        }
        let write = |part, value| log(|log| write_difference(log, part, 2, value));
        assert_eq!(write(0, 0), [(42, 0)]);
        assert_eq!(write(1, -1), [(49, 1), (50, 0), (EVEN, 1)]);
        assert_eq!(write(0, 3), [(42, 1), (43, 1), (44, 1), (45, 0), (EVEN, 0)]);
        let ones = [(42, 1), (43, 1), (44, 1), (45, 1), (46, 1), (46, 1), (46, 1), (46, 1)];
        assert_eq!(write(0, 8), [&ones[..], &[(46, 0), (EVEN, 0)]].concat());
        // 9 and 21 go on with codes of order 3: 0 000 and 10 0100.
        let long = [&ones[..], &[(46, 1)]].concat();
        let rest = |bits: &[u32]| bits.iter().map(|&bit| (EVEN, bit)).collect::<Vec<_>>();
        assert_eq!(write(0, 9), [&long[..], &rest(&[0, 0, 0, 0, 0])].concat());
        assert_eq!(write(0, -21), [&long[..], &rest(&[1, 0, 0, 1, 0, 0, 1])].concat());
    }

    /// Spec 9.3.2.1 and 9.3.3.1.1.6: neighbours count that come from another
    /// picture than the first.
    #[test]
    fn places_in_the_list_look_at_their_neighbours() {
        let from = |references: [i8; 4]| {
            Some(Record { moves: [Moves { references, ..Moves::NONE }, Moves::NONE], ..of(MOVING) })
        };
        let write = |shape: Shape, references: [i8; 4], count: u8| {
            let near = hints(from([0, 1, 1, 0]), from([1, 1, 0, 3]));
            let mut header = Header::new(Kind::Inter(shape));
            header.references[0] = references;
            let manner = Manner { references: [count, 0], ..manner(PictureType::P, false) };
            log(|log| write_references(log, &near, &header, &manner, 0))
        };
        // Block 1 of the left one, and block 2 of the upper one.
        assert_eq!(write(Shape::Whole, [0; 4], 2), [(55, 0)]);
        assert_eq!(write(Shape::Whole, [3; 4], 4), [(55, 1), (58, 1), (59, 1), (59, 0)]);
        assert_eq!(write(Shape::Whole, [0; 4], 1), []);
        assert_eq!(write(Shape::Rows, [1, 1, 0, 0], 2), [(55, 1), (58, 0), (56, 0)]);
        assert_eq!(write(Shape::Columns, [0, 1, 0, 1], 2), [(55, 0), (56, 1), (58, 0)]);
        let quarters = write(Shape::Quarters([Split::Whole; 4]), [1, 0, 0, 1], 2);
        assert_eq!(quarters, [(55, 1), (58, 0), (57, 0), (56, 0), (54, 1), (58, 0)]);
    }

    /// What a direct macroblock or quarter takes from its neighbours doesn't
    /// count, wherever it is from.
    #[test]
    fn direct_quarters_have_no_place_in_the_list() {
        let far = Moves { references: [1; 4], ..Moves::NONE };
        let near = |direct| {
            Some(Record { moves: [far, Moves::NONE], direct, ..of(MOVING) })
        };
        let mut header = Header::new(Kind::Inter(Shape::Quarters([Split::Whole; 4])));
        header.references[0] = [1, 1, 0, 1];
        header.direct = 0b0010;
        let manner = Manner { references: [2, 1], ..manner(PictureType::B, false) };
        let write = |hints: &Hints| log(|log| write_references(log, hints, &header, &manner, 0));
        // The fourth has a direct one above it.
        let quarters = [(58, 0), (55, 0), (54, 1), (58, 0)];
        let first = |context| [&[(context, 1)][..], &quarters].concat();
        assert_eq!(write(&hints(near(0), near(0))), [(57, 1), (58, 0), (57, 0), (54, 1), (58, 0)]);
        assert_eq!(write(&hints(near(0b0010), near(0b0100)))[..2], first(54)[..2]);
        assert_eq!(write(&hints(near(0b0010), near(0b1000)))[..2], first(56)[..2]);
    }

    /// Later parts of a macroblock see the differences of earlier ones, and
    /// the macroblocks after it those at its edges.
    #[test]
    fn differences_inside_a_macroblock_count_for_the_next_part() {
        let mut header = Header::new(Kind::Inter(Shape::Columns));
        header.push_difference(0, Mv::new(-20, 0), Mv::ZERO);
        header.push_difference(0, Mv::new(0, 100), Mv::ZERO);
        let around = hints(None, None);
        let bins = log(|log| write_header(log, &around, &header, &manner(PictureType::P, false), 0));
        let firsts: Vec<_> = bins.iter().filter(|(context, _)| (40..43).contains(context)).collect();
        assert_eq!(firsts, [&(40, 1), &(41, 0)]);
        let [right, below] = outer_differences(&header, 0);
        assert_eq!(right, [[0, 64]; 4]);
        assert_eq!(below, [[20, 0], [20, 0], [0, 64], [0, 64]]);
    }

    /// Spec 9.3.3.1.1.4: for luma an empty neighbour counts, for chroma one
    /// that is not empty.
    #[test]
    fn patterns_look_at_the_blocks_next_to_them() {
        let near = |pattern| Some(Record { pattern, ..of(MOVING) });
        let write = |hints: &Hints, pattern| log(|log| write_pattern(log, hints, pattern));
        let alone = hints(None, None);
        assert_eq!(write(&alone, 0), [(73, 0), (74, 0), (75, 0), (76, 0), (77, 0)]);
        assert_eq!(write(&alone, 0x1f)[4..], [(77, 1), (81, 0)]);
        // Only block 1 of the left one and block 2 of the upper one.
        let both = hints(near(0x22), near(0x14));
        assert_eq!(write(&both, 0x2f), [(73, 1), (75, 1), (74, 1), (73, 1), (80, 1), (82, 1)]);
    }

    /// Spec table 9-3 and 9.3.3.1.1.5.
    #[test]
    fn quantizer_changes_alternate_in_sign() {
        let mut near = hints(None, None);
        let write = |hints: &Hints, delta| log(|log| log.quantizer(hints.delta, delta));
        assert_eq!(write(&near, 0), [(60, 0)]);
        near.delta = 1;
        assert_eq!(write(&near, 1), [(61, 1), (62, 0)]);
        assert_eq!(write(&near, -1), [(61, 1), (62, 1), (63, 0)]);
        assert_eq!(write(&near, 2), [(61, 1), (62, 1), (63, 1), (63, 0)]);
        assert_eq!(write(&near, -26).len(), 53);
    }

    /// Spec 9.3.3.1.1.8 to 9.3.3.1.1.10.
    #[test]
    fn modes_and_transforms_have_their_contexts() {
        let mode = |code| log(|log| write_mode(log, code));
        assert_eq!(mode(ModeCode::Likely), [(68, 1)]);
        assert_eq!(mode(ModeCode::Other(6)), [(68, 0), (69, 0), (69, 1), (69, 1)]);
        let wide = Record { wide: true, chroma_mode: 2, ..of(Kind::Intra8x8) };
        let near = hints(Some(wide), Some(wide));
        let chroma = |mode| log(|log| write_chroma_mode(log, &near, mode));
        assert_eq!(chroma(0), [(66, 0)]);
        assert_eq!(chroma(2), [(66, 1), (67, 1), (67, 0)]);
        assert_eq!(chroma(3), [(66, 1), (67, 1), (67, 1)]);
        // With one set of modes for each 8x8 block, and the flag before them.
        let header = Header::new(Kind::Intra8x8);
        let bins = log(|log| write_header(log, &near, &header, &manner(PictureType::I, true), 0));
        assert_eq!(bins[..6], [(3, 0), (401, 1), (68, 1), (68, 1), (68, 1), (68, 1)]);
        // In an inter macroblock it comes after the pattern, if that has luma.
        let mut header = Header::new(MOVING);
        header.push_difference(0, Mv::ZERO, Mv::ZERO);
        header.wide = true;
        let bins = |pattern| log(|log| write_header(log, &near, &header, &manner(PictureType::P, true), pattern));
        assert_eq!(bins(1)[bins(1).len() - 3..], [(77, 0), (401, 1), (60, 0)]);
        assert!(bins(16).iter().all(|&(context, _)| context != 401));
    }

    /// Spec 9.3.3.1.3.
    #[test]
    fn levels_go_backwards_and_remember_the_ones_before() {
        let mut levels = [0; 16];
        levels[..7].copy_from_slice(&[17, 6, -2, -1, 0, -1, 1]);
        let bins = log(|log| write_block(log, Block::Luma, &levels, 3));
        // Block kind 2 starts at 93, 134, 195 and 247.
        let mut expected = vec![(96, 1)];
        for i in 0..7 {
            expected.push((134 + i, u32::from(i != 4)));
            if i != 4 {
                expected.push((195 + i, u32::from(i == 6)));
            }
        }
        expected.extend([(248, 0), (EVEN, 0), (249, 0), (EVEN, 1), (250, 0), (EVEN, 1)]);
        expected.extend([(251, 1), (252, 0), (EVEN, 1)]);
        expected.extend([(247, 1), (253, 1), (253, 1), (253, 1), (253, 1), (253, 0), (EVEN, 0)]);
        // 16 beyond the first is 14 ones and the code of 2, which is 101.
        expected.push((247, 1));
        expected.extend([(254, 1); 13]);
        expected.extend([(EVEN, 1), (EVEN, 0), (EVEN, 1), (EVEN, 0)]);
        assert_eq!(bins, expected);
        assert_eq!(log(|log| write_block(log, Block::Luma, &[0; 16], 1)), [(94, 0)]);
    }

    /// 8x8 blocks have no flag of their own, share contexts between positions,
    /// and need no flags for the very last one.
    #[test]
    fn large_blocks_use_contexts_of_their_own() {
        let mut levels = [0; 64];
        (levels[0], levels[63]) = (1, 1);
        let bins = log(|log| write_block(log, Block::Luma8x8, &levels, 0));
        assert_eq!(bins[..4], [(402, 1), (417, 0), (403, 0), (404, 0)]);
        assert_eq!(bins[62..], [(412, 0), (414, 0), (427, 0), (EVEN, 0), (428, 0), (EVEN, 0)]);
        assert_eq!(bins.len(), 1 + 63 + 4);
        assert!(log(|log| write_block(log, Block::Luma8x8, &[0; 64], 0)).is_empty());
    }

    /// Prices of whole blocks are those of their decisions.
    #[test]
    fn block_prices_add_up() {
        let contexts = Contexts::new(super::super::arith::Start::Inter(1), 29);
        let prices = Prices::new(&contexts);
        let mut random = 1u32;
        for round in 0..3000 {
            let mut levels = [0i16; 64];
            let mut mask = 0u64;
            let (block, first, count) = [
                (Block::Luma, 0, 16),
                (Block::ChromaAc, 1, 15),
                (Block::ChromaDc, 0, 4),
                (Block::Luma8x8, 0, 64),
            ][round % 4];
            for (i, level) in levels.iter_mut().enumerate().skip(first).take(count) {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if random >> 30 == 0 {
                    *level = (random >> 10 & 7) as i16 * if round % 50 < 5 { 40 } else { 1 } - 3;
                }
                mask |= u64::from(*level != 0) << i;
            }
            if mask == 0 {
                continue;
            }
            let mut tally = Tally::new(&contexts);
            write_block(&mut tally, block, &levels[first..first + count], 2);
            let small = levels.first_chunk().expect("sixteen");
            let price = match block {
                Block::Luma => prices.luma.flag(2)[1] + prices.luma.count(small, mask),
                Block::ChromaAc => prices.chroma_ac.flag(2)[1] + prices.chroma_ac.count(small, mask),
                Block::ChromaDc => prices.chroma_dc.flag(2)[1] + prices.chroma_dc.count(small, mask),
                _ => prices.luma_8x8.count(&levels, mask),
            };
            assert_eq!(price, tally.price, "{block:?} {levels:?}");
        }
    }
}
