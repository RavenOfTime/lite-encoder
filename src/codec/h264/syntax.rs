//! CABAC decoding of the macroblock layer, spec 7.3.5 and 9.3.3.1.1.
//!
//! Every syntax element here is coded against its neighbours. That is what
//! makes CABAC worth its complexity — a motion vector difference in a static
//! scene costs a fraction of a bit because the contexts have learned that its
//! neighbours were zero — and it is also what makes this the most delicate
//! part of the decoder. A context index that is off by one does not fail; it
//! decodes a different, entirely plausible value, and the picture drifts.
//!
//! So the derivations in 9.3.3.1.1 are written out one per syntax element,
//! each next to the element it serves, rather than being folded together into
//! something shorter. The context index numbers are the spec's own
//! `ctxIdxOffset` values, quoted rather than computed, because they are an
//! arbitrary allocation and there is nothing to derive them from.
//!
//! # Scope
//!
//! I, P and B slices, frame coded. `P_8x8ref0` never appears: the spec gives
//! it no CABAC binarisation, so a stream containing one is not a stream this
//! path can be asked to decode.

use super::around::Around;
use super::cabac::{ArithDecoder, ContextState};
use super::mb::{self, BSubMbType, MbType, SliceKind, SubMbType};
use super::residual::BlockCat;
use super::state::MbInfo;

/// What the context derivations need besides the bitstream.
///
/// `cur` is the macroblock being decoded, which is not yet in the picture's
/// state and which several derivations must read: a motion vector difference is coded
/// against the partition to its left, and for the right-hand partitions of a
/// macroblock that partition is one this same macroblock has just decoded.
pub struct MbContext<'a, const INTERLACED: bool = false> {
    pub around: &'a Around<'a, INTERLACED>,
    pub cur: &'a MbInfo,
    /// `constrained_intra_pred_flag` from the picture parameter set.
    pub constrained_intra: bool,
}

/// `mb_skip_flag`, spec 9.3.3.1.1.1. Contexts 11..13 for P slices.
///
/// The context is how many of the two neighbours were *not* skipped, so a
/// macroblock surrounded by skips costs almost nothing to skip itself. In
/// surveillance footage that is most of the picture.
#[inline(always)]
pub fn decode_mb_skip_flag<const INTERLACED: bool>(d: &mut ArithDecoder<'_>, cx: &mut ContextState, c: &MbContext<'_, INTERLACED>) -> bool {
    let inc = not_skipped_neighbours(c);
    d.decode_decision(&mut cx[11 + inc]) == 1
}

/// `mb_skip_flag` in a B slice, spec 9.3.3.1.1.1: contexts 24..26.
#[inline(always)]
pub fn decode_b_mb_skip_flag<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
) -> bool {
    let inc = not_skipped_neighbours(c);
    b_mb_skip_flag_bins(|ctx| u32::from(d.decode_decision(&mut cx[ctx])), inc)
}

fn not_skipped_neighbours<const INTERLACED: bool>(c: &MbContext<'_, INTERLACED>) -> usize {
    let not_skipped = |mb: Option<&MbInfo>| usize::from(mb.is_some_and(|m| !m.is_skipped()));
    not_skipped(c.around.left()) + not_skipped(c.around.above())
}

/// `mb_field_decoding_flag`, spec 9.3.3.1.1.2: contexts 70..72, by how many of
/// the macroblock pairs to the left and above are field pairs.
pub fn decode_mb_field_decoding_flag(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    field_pairs_around: usize,
) -> bool {
    d.decode_decision(&mut cx[70 + field_pairs_around]) == 1
}

/// The B-slice skip tree over a bin source.
#[inline(always)]
fn b_mb_skip_flag_bins<F: FnMut(usize) -> u32>(mut bin: F, inc: usize) -> bool {
    bin(24 + inc) == 1
}

/// One bin of a syntax element whose bins can come from either decoding
/// process: `DecodeTerminate` for `ctxIdx` 276 (9.3.3.2.4), `DecodeDecision`
/// for every other one.
fn decode_bin(d: &mut ArithDecoder<'_>, cx: &mut ContextState, ctx: usize) -> u32 {
    if ctx == TERMINATE {
        u32::from(d.decode_terminate())
    } else {
        u32::from(d.decode_decision(&mut cx[ctx]))
    }
}

/// `mb_type` in an I or P slice: the bin strings of 9.3.2.5 with the contexts
/// of tables 9-39 and 9-41.
#[inline(always)]
pub fn decode_mb_type<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
    slice: SliceKind,
) -> Option<MbType> {
    let mut bin = |ctx: usize| decode_bin(d, cx, ctx);
    let value = match slice {
        SliceKind::I => {
            let first = 3 + i_mb_type_neighbours(c);
            intra_mb_type_bins(&mut bin, first, &IntraMbTypeCtx::I_SLICE)
        }
        SliceKind::P => p_mb_type_bins(&mut bin),
    };
    mb::mb_type(slice, value)
}

/// `ctxIdxInc` for the first bin of `mb_type` in an I slice: 9.3.3.1.1.3 counts
/// the neighbours that are available and are not `I_NxN`.
fn i_mb_type_neighbours<const INTERLACED: bool>(c: &MbContext<'_, INTERLACED>) -> usize {
    let counts = |mb: Option<&MbInfo>| usize::from(mb.is_some_and(|m| !m.is_intra_nxn()));
    counts(c.around.left()) + counts(c.around.above())
}

/// `ctxIdx` of the bin that tells `I_PCM` from `I_16x16`, table 9-39. It has no
/// adapting context: 9.3.3.2.4 decodes it with `DecodeTerminate`.
const TERMINATE: usize = 276;

/// Table 9-36: the bin strings of the intra macroblock types, returning the
/// row's value.
///
/// An I slice codes `mb_type` with it, and P and B slices the part behind
/// their prefix (9.3.2.5). `first` is the context of bin 0, `ctx` holds those
/// of bins 2 to 6.
fn intra_mb_type_bins<F: FnMut(usize) -> u32>(
    bin: &mut F,
    first: usize,
    ctx: &IntraMbTypeCtx,
) -> u32 {
    const I_NXN: u32 = 0;
    const I_16X16_0_0_0: u32 = 1;
    const I_PCM: u32 = 25;

    if bin(first) == 0 {
        return I_NXN;
    }
    if bin(TERMINATE) == 1 {
        return I_PCM;
    }
    // The rest of a row spells the three numbers of the name
    // `I_16x16_<mode>_<chroma>_<luma>`, last one first: one bin for luma, then
    // 0, 1 0 or 1 1 for a chroma of 0, 1 or 2, then two bins for the mode.
    let luma = bin(ctx.luma);
    let chroma = if bin(ctx.chroma_first) == 0 {
        0
    } else {
        1 + bin(ctx.chroma_second)
    };
    let mode = 2 * bin(ctx.mode_first) + bin(ctx.mode_second);
    I_16X16_0_0_0 + mode + 4 * chroma + 12 * luma
}

/// Table 9-37, P slice: the prefix at `ctxIdxOffset` 14, and for an intra
/// macroblock the suffix at 17.
fn p_mb_type_bins<F: FnMut(usize) -> u32>(bin: &mut F) -> u32 {
    const PREFIX: usize = 14;
    const SUFFIX: usize = 17;
    /// The value of the row for each b1 and b2, when b0 is 0.
    const VALUE: [[u32; 2]; 2] = [[0, 3], [2, 1]];
    const FIRST_INTRA: u32 = 5;

    if bin(PREFIX) == 1 {
        return FIRST_INTRA
            + intra_mb_type_bins(bin, SUFFIX, &IntraMbTypeCtx::suffix(SUFFIX));
    }
    let b1 = bin(PREFIX + 1);
    // Table 9-41: (b1 != 1) ? 2 : 3.
    let b2 = bin(PREFIX + if b1 != 1 { 2 } else { 3 });
    VALUE[b1 as usize][b2 as usize]
}

/// `mb_type` in a B slice, spec 9.3.3.1.1.3 and table 9-37.
///
/// Returns `None` only if the decoded value falls outside the type table.
pub fn decode_b_mb_type<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
) -> Option<MbType> {
    let value = decode_b_mb_type_value(d, cx, b_mb_type_neighbours(c));
    mb::b_mb_type(value)
}

/// Number of neighbours raising the first bin of the B `mb_type` tree.
///
/// Spec 9.3.3.1.1.3 counts neighbours that are available and are neither
/// `B_Skip` nor `B_Direct_16x16`.
fn b_mb_type_neighbours<const INTERLACED: bool>(c: &MbContext<'_, INTERLACED>) -> usize {
    let counts = |mb: Option<&MbInfo>| {
        usize::from(mb.is_some_and(|m| {
            !matches!(m.mb_type, MbType::BSkip | MbType::BDirect16x16)
        }))
    };
    counts(c.around.left()) + counts(c.around.above())
}

fn decode_b_mb_type_value(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    neighbours: usize,
) -> u32 {
    b_mb_type_bins(&mut |ctx| decode_bin(d, cx, ctx), neighbours)
}

/// Table 9-37, B slice: the prefix at `ctxIdxOffset` 27, and for an intra
/// macroblock the suffix at 32. Returns the value of the row.
fn b_mb_type_bins<F: FnMut(usize) -> u32>(bin: &mut F, neighbours: usize) -> u32 {
    const PREFIX: usize = 27;
    const SUFFIX: usize = 32;
    const FIRST_INTRA: u32 = 23;

    /// What the rows with b0 and b1 equal to 1 say for one b2 b3 b4 b5.
    #[derive(Clone, Copy)]
    enum Row {
        /// The bin string ends here.
        Value(u32),
        /// One bin follows. Zero is this value, one the next.
        OneMore(u32),
        /// The prefix of the intra macroblock types.
        Intra,
    }
    use Row::{Intra, OneMore, Value};
    /// Indexed by b2 b3 b4 b5, read as a number with b2 at the top.
    const ROWS: [Row; 16] = [
        Value(3),    // 1 1 0 0 0 0
        Value(4),    // 1 1 0 0 0 1
        Value(5),    // 1 1 0 0 1 0
        Value(6),    // 1 1 0 0 1 1
        Value(7),    // 1 1 0 1 0 0
        Value(8),    // 1 1 0 1 0 1
        Value(9),    // 1 1 0 1 1 0
        Value(10),   // 1 1 0 1 1 1
        OneMore(12), // 1 1 1 0 0 0 and 0 or 1
        OneMore(14), // 1 1 1 0 0 1 and 0 or 1
        OneMore(16), // 1 1 1 0 1 0 and 0 or 1
        OneMore(18), // 1 1 1 0 1 1 and 0 or 1
        OneMore(20), // 1 1 1 1 0 0 and 0 or 1
        Intra,       // 1 1 1 1 0 1
        Value(11),   // 1 1 1 1 1 0
        Value(22),   // 1 1 1 1 1 1
    ];

    if bin(PREFIX + neighbours) == 0 {
        return 0;
    }
    let b1 = bin(PREFIX + 3);
    // Table 9-41: (b1 != 0) ? 4 : 5.
    let b2 = bin(PREFIX + if b1 != 0 { 4 } else { 5 });
    if b1 == 0 {
        return 1 + b2;
    }
    let mut row = b2;
    for _ in 3..=5 {
        row = 2 * row + bin(PREFIX + 5);
    }
    match ROWS[row as usize & 15] {
        Value(value) => value,
        OneMore(value) => value + bin(PREFIX + 5),
        Intra => {
            FIRST_INTRA + intra_mb_type_bins(bin, SUFFIX, &IntraMbTypeCtx::suffix(SUFFIX))
        }
    }
}

/// Context indices for the `I_16x16` part of the intra `mb_type` tree, from
/// tables 9-39 and 9-41.
///
/// Whether a mode bin is bin 4, 5 or 6 depends on b3, and so does its context.
/// Table 9-41 undoes exactly that, so each part of the row has one context of
/// its own whatever b3 was. The I-slice bank
/// gives the two chroma bins separate contexts, unlike the P and B suffixes
/// whose bins share one index above their base. Writing the indices out
/// rather than deriving them from a base is deliberate — the arithmetic that
/// works for one bank silently reads the wrong context in the other, and a
/// wrong context does not fail, it just decodes a different macroblock type
/// and desynchronises a few macroblocks later.
struct IntraMbTypeCtx {
    /// `CodedBlockPatternLuma != 0`.
    luma: usize,
    /// `CodedBlockPatternChroma != 0`.
    chroma_first: usize,
    /// `CodedBlockPatternChroma == 2`.
    chroma_second: usize,
    mode_first: usize,
    mode_second: usize,
}

impl IntraMbTypeCtx {
    /// `ctxIdxOffset` 3, with increments 3, 4, 5, 6 and 7.
    const I_SLICE: Self = Self {
        luma: 6,
        chroma_first: 7,
        chroma_second: 8,
        mode_first: 9,
        mode_second: 10,
    };

    /// `ctxIdxOffset` 17 of a P slice and 32 of a B slice, with increments 1,
    /// 2, 2, 3 and 3.
    const fn suffix(offset: usize) -> Self {
        Self {
            luma: offset + 1,
            chroma_first: offset + 2,
            chroma_second: offset + 2,
            mode_first: offset + 3,
            mode_second: offset + 3,
        }
    }
}

/// `sub_mb_type` for a P slice, spec table 9-38. Contexts 21..23.
pub fn decode_sub_mb_type(d: &mut ArithDecoder<'_>, cx: &mut ContextState) -> Option<SubMbType> {
    mb::sub_mb_type(p_sub_mb_type_bins(|ctx| decode_bin(d, cx, ctx)))
}

/// Table 9-38, P slice, at `ctxIdxOffset` 21: each bin has its own context.
fn p_sub_mb_type_bins<F: FnMut(usize) -> u32>(mut bin: F) -> u32 {
    if bin(21) == 1 {
        return 0;
    }
    if bin(22) == 0 {
        return 1;
    }
    3 - bin(23)
}

/// `sub_mb_type` for a B slice, spec table 9-38 and 7-18. Contexts 36..39.
pub fn decode_b_sub_mb_type(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
) -> Option<BSubMbType> {
    let mut bin = |ctx: usize| u32::from(d.decode_decision(&mut cx[ctx]));
    let value = b_sub_mb_type_bins(&mut bin);
    mb::b_sub_mb_type(value)
}

/// Table 9-38, B slice, at `ctxIdxOffset` 36.
fn b_sub_mb_type_bins<F: FnMut(usize) -> u32>(mut bin: F) -> u32 {
    if bin(36) == 0 {
        return 0;
    }
    let b1 = bin(37);
    // Table 9-41: (b1 != 0) ? 2 : 3. Every later bin has increment 3.
    let b2 = bin(if b1 != 0 { 38 } else { 39 });
    let (first, more_bins) = if b1 == 0 {
        (1 + b2, 0)
    } else if b2 == 0 {
        (3, 2)
    } else if bin(39) == 0 {
        (7, 2)
    } else {
        (11, 1)
    };
    // Within each group of rows the last bins count up from its first value.
    let mut above = 0;
    for _ in 0..more_bins {
        above = 2 * above + bin(39);
    }
    first + above
}

/// `transform_size_8x8_flag`, spec 9.3.3.1.1.10. Contexts 399..401.
#[inline(always)]
pub fn decode_transform_size_8x8<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
) -> bool {
    let uses_8x8 = |mb: Option<&MbInfo>| usize::from(mb.is_some_and(|m| m.transform_8x8));
    let inc = uses_8x8(c.around.left()) + uses_8x8(c.around.above());
    d.decode_decision(&mut cx[399 + inc]) == 1
}

/// `intra_chroma_pred_mode`, spec 9.3.3.1.1.8. Contexts 64..67.
#[inline(always)]
pub fn decode_intra_chroma_pred_mode<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
) -> u8 {
    // An inter or I_PCM neighbour contributes nothing, and so does one that
    // chose mode 0; both are stored as mode 0, so one test covers them.
    let non_dc = |mb: Option<&MbInfo>| {
        usize::from(
            mb.is_some_and(|m| m.is_intra() && m.mb_type != MbType::IPcm && m.chroma_mode != 0),
        )
    };
    let inc = non_dc(c.around.left()) + non_dc(c.around.above());
    if d.decode_decision(&mut cx[64 + inc]) == 0 {
        return 0;
    }
    // The remaining three modes are a truncated unary tail sharing one
    // context.
    for mode in 1..3 {
        if d.decode_decision(&mut cx[67]) == 0 {
            return mode;
        }
    }
    3
}

/// `prev_intra4x4_pred_mode_flag` and `rem_intra4x4_pred_mode` together,
/// spec 9.3.3.1.1 and 8.3.1.1. Contexts 68 and 69.
///
/// Returns the block's actual prediction mode. Coding it as "the same as
/// predicted" in one bin is why intra prediction is cheap on flat and
/// directional content: neighbouring blocks usually share a direction.
pub fn decode_intra_pred_mode(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    predicted: u8,
) -> u8 {
    if d.decode_decision(&mut cx[68]) == 1 {
        return predicted;
    }
    // Three fixed-length bins share context 69. The CABAC binarisation emits
    // the least-significant bit first (table 9-34), unlike the usual
    // most-significant-bit-first fixed-length syntax.
    let mut mode = 0;
    for bit in 0..3 {
        mode |= d.decode_decision(&mut cx[69]) << bit;
    }
    // The coded value skips over the predicted mode, so anything at or above
    // it shifts up by one. That is what makes eight modes fit in three bins.
    mode + u8::from(mode >= predicted)
}

/// Which 8x8 luma blocks of a neighbour have coefficients.
///
/// The context counts neighbouring blocks that are *empty*, so a macroblock in
/// a flat region codes its empty pattern cheaply. A missing neighbour is not
/// evidence of emptiness, and I_PCM has every coefficient by definition.
#[inline(always)]
fn coded_8x8(mb: Option<&MbInfo>) -> u8 {
    match mb {
        Some(info) if info.mb_type != MbType::IPcm => info.cbp_luma,
        _ => 0xf,
    }
}

/// In a frame of macroblock pairs, the blocks to the left can be in other
/// places than side by side. This is the pattern a neighbour that lies side by
/// side would have: bit 1 for the upper block, and bit 3 for the lower one.
fn coded_to_the_left<const INTERLACED: bool>(c: &MbContext<'_, INTERLACED>) -> u8 {
    [0u8, 2].into_iter().fold(0, |left, blk| {
        let &Around { state, addr, .. } = c.around;
        let beside = state.neighbours.luma_8x8_neighbour(addr, blk, -1, 0);
        let coded = beside.is_none_or(|at| coded_8x8(Some(state.at(at))) >> at.blk & 1 == 1);
        left | u8::from(coded) << (blk + 1)
    })
}

/// `coded_block_pattern`, spec 9.3.3.1.1.4. Contexts 73..76 and 77..84.
///
/// Returns `(CodedBlockPatternLuma, CodedBlockPatternChroma)`. The second is
/// not coded, and 0, unless `has_chroma` says that there are chroma planes that
/// are smaller than luma.
#[inline(always)]
pub fn decode_coded_block_pattern<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
    has_chroma: bool,
) -> (u8, u8) {
    let above = coded_8x8(c.around.above());
    let left = match c.around.state.neighbours.in_pairs() {
        true => coded_to_the_left(c),
        false => coded_8x8(c.around.left()),
    };
    let mut luma = 0u8;
    for blk in 0..4u8 {
        // Blocks 0 and 1 are above 2 and 3. Inside the macroblock, the blocks
        // decoded so far count, which is why `luma` is read back as it is
        // built.
        let to_the_left = if blk & 1 == 0 { left >> (blk + 1) } else { luma >> (blk - 1) };
        let on_top = if blk < 2 { above >> (blk + 2) } else { luma >> (blk - 2) };
        let inc = usize::from(!to_the_left & 1) + 2 * usize::from(!on_top & 1);
        luma |= d.decode_decision(&mut cx[73 + inc]) << blk;
    }

    if !has_chroma {
        return (luma, 0);
    }

    // Chroma is two bins: "any coefficients at all", then "AC as well as DC".
    // A raw neighbour counts as having chroma coefficients in both bins.
    let chroma_of = |mb: Option<&MbInfo>| {
        mb.map_or(0, |m| {
            if m.mb_type == MbType::IPcm {
                2
            } else {
                m.cbp_chroma
            }
        })
    };
    let (a, b) = (chroma_of(c.around.left()), chroma_of(c.around.above()));
    let inc = usize::from(a > 0) + 2 * usize::from(b > 0);
    if d.decode_decision(&mut cx[77 + inc]) == 0 {
        return (luma, 0);
    }
    let inc = 4 + usize::from(a == 2) + 2 * usize::from(b == 2);
    (luma, 1 + d.decode_decision(&mut cx[77 + inc]))
}

/// `mb_qp_delta`, spec 9.3.2.7 and 9.3.3.1.1.5. Contexts 60..63.
///
/// `previous_was_nonzero` is the `ctxIdxInc` of the first bin: whether the
/// macroblock before this one in the slice had an `mb_qp_delta` other than 0.
/// `below_zero` is how far the quantiser can go below 0, `QpBdOffsetY`.
pub fn decode_mb_qp_delta(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    previous_was_nonzero: bool,
    below_zero: u8,
) -> i32 {
    let first = 60 + usize::from(previous_was_nonzero);
    mb_qp_delta_bins(|ctx| decode_bin(d, cx, ctx), first, below_zero)
}

/// The U binarization (9.3.2.1) of the value table 9-3 maps `mb_qp_delta` to.
/// `first` is the context of bin 0.
fn mb_qp_delta_bins<F: FnMut(usize) -> u32>(bin: F, first: usize, below_zero: u8) -> i32 {
    // 7.4.5 allows -26 to 25 for 8-bit video, and -26 is mapped to 52.
    let largest = 52 + u32::from(below_zero);
    signed_from_mapped(unary_bins(bin, largest, [first, 62, 63]))
}

/// The U binarization, 9.3.2.1: as many ones as the value says, then a zero.
///
/// `ctx` holds the contexts of bin 0, bin 1 and all later ones. `largest` is
/// the largest value the syntax element can have. Its zero is in the stream
/// too, unlike with TU. A damaged stream can go on with ones, and gets
/// `largest + 1`.
fn unary_bins<F: FnMut(usize) -> u32>(mut bin: F, largest: u32, ctx: [usize; 3]) -> u32 {
    let mut value = 0;
    while value <= largest && bin(ctx[value.min(2) as usize]) == 1 {
        value += 1;
    }
    value
}

/// Table 9-3: 0, 1, 2, 3, 4 stand for 0, 1, -1, 2, -2, and so on.
fn signed_from_mapped(mapped: u32) -> i32 {
    let magnitude = mapped.div_ceil(2) as i32;
    if mapped % 2 == 1 {
        magnitude
    } else {
        -magnitude
    }
}

/// `ref_idx`, spec 9.3.3.1.1.6. Contexts 54..59 for either list.
#[inline(always)]
pub fn decode_ref_idx<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
    list: usize,
    blk: u8,
) -> u8 {
    ref_idx_bins(|ctx| decode_bin(d, cx, ctx), 54 + ref_idx_ctx_inc(c, list, blk))
}

/// The U binarization (9.3.2.1) of `ref_idx`. `first` is the context of bin 0.
fn ref_idx_bins<F: FnMut(usize) -> u32>(bin: F, first: usize) -> u8 {
    /// The largest `num_ref_idx_active_minus1` (7.4.3). A damaged stream gets
    /// an index that no list has.
    const LARGEST: u32 = 31;
    unary_bins(bin, LARGEST, [first, 58, 59]) as u8
}

/// `ctxIdxInc` for `ref_idx`, spec 9.3.3.1.1.6.
///
/// A neighbour that already points away from the nearest reference makes
/// this partition more likely to as well. A block predicted with direct
/// has no `ref_idx` in the stream, so it does not count even when its
/// derived index is above 0.
fn ref_idx_ctx_inc<const INTERLACED: bool>(c: &MbContext<'_, INTERLACED>, list: usize, blk: u8) -> usize {
    // An intra macroblock has no reference index, which is a negative number.
    let refers_away = |block: Option<(&MbInfo, u8)>| {
        usize::from(block.is_some_and(|(info, blk)| {
            // The first two references of a field macroblock are the fields of
            // the first one of a frame macroblock.
            let nearest = i8::from(INTERLACED && info.field && !c.cur.field);
            !info.is_direct(blk) && info.ref_idx_of_block(list, blk) > nearest
        }))
    };
    refers_away(c.around.luma_left(c.cur, blk)) + 2 * refers_away(c.around.luma_above(c.cur, blk))
}

/// `mvd`, spec 9.3.2.3 and 9.3.3.1.1.7. Contexts 40..46 for the horizontal
/// component and 47..53 for the vertical one.
#[inline(always)]
pub fn decode_mvd<const INTERLACED: bool>(
    d: &mut ArithDecoder<'_>,
    cx: &mut ContextState,
    c: &MbContext<'_, INTERLACED>,
    list: usize,
    blk: u8,
) -> [i32; 2] {
    let [across, down] = mvd_ctx_incs(c, list, blk);
    [mvd_component(d, cx, 40, across), mvd_component(d, cx, 47, down)]
}

/// One component of `mvd`, whose contexts start at `offset`. `first` is the
/// `ctxIdxInc` of the first bin.
fn mvd_component(d: &mut ArithDecoder<'_>, cx: &mut ContextState, offset: usize, first: usize) -> i32 {
    /// Table 9-34: UEG3 with `signedValFlag` 1 and `uCoff` 9.
    const U_COFF: u32 = 9;
    const K: u32 = 3;
    /// Table 9-39: `ctxIdxInc` of bins 1 to 8.
    const INC: [u8; 8] = [3, 4, 5, 6, 6, 6, 6, 6];

    if d.decode_decision(&mut cx[offset + first]) == 0 {
        return 0;
    }
    let mut magnitude = 1 + d.decode_truncated_unary(U_COFF - 1, cx, |bin| {
        offset + usize::from(INC[bin as usize & 7])
    });
    if magnitude == U_COFF {
        magnitude += d.decode_exp_golomb_bypass(K);
    }
    let magnitude = magnitude as i32;
    // All ones for a negative difference: flips the bits and adds one.
    let sign = -i32::from(d.decode_bypass());
    (magnitude ^ sign) - sign
}

/// `ctxIdxInc` for the first bin of each component of `mvd`, spec
/// 9.3.3.1.1.7: how large the coded differences of the blocks to the left and
/// above are together.
///
/// Every block with nothing coded for this list and component holds a
/// difference of 0 (see [`MbInfo::mvd`]), which covers intra and skipped
/// macroblocks, direct blocks and the list a block does not use.
fn mvd_ctx_incs<const INTERLACED: bool>(c: &MbContext<'_, INTERLACED>, list: usize, blk: u8) -> [usize; 2] {
    let magnitudes = |block: Option<(&MbInfo, u8)>| {
        block.map_or([0; 2], |(info, blk)| {
            let [across, down] =
                info.mvd[list][usize::from(blk)].map(|difference| u32::from(difference.unsigned_abs()));
            // In lines of the current macroblock.
            let down = match (c.cur.field, info.field) {
                (true, false) if INTERLACED => down / 2,
                (false, true) if INTERLACED => down * 2,
                _ => down,
            };
            [across, down]
        })
    };
    let left = magnitudes(c.around.luma_left(c.cur, blk));
    let above = magnitudes(c.around.luma_above(c.cur, blk));
    [0, 1].map(|component| {
        let sum = left[component] + above[component];
        // 0 up to 2, 1 up to 32, and 2 from there on.
        usize::from(sum > 2) + usize::from(sum > 32)
    })
}

/// Which neighbouring block a `coded_block_flag` context looks at.
///
/// The categories index different scans over different planes, so the
/// neighbour lookup differs per category even though the context derivation
/// that consumes it does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbfBlock {
    /// The `I_16x16` luma DC block, whose neighbours are the neighbouring
    /// macroblocks' DC blocks.
    LumaDc,
    /// A 4x4 luma block, by index.
    Luma(u8),
    /// A chroma component's DC block.
    ChromaDc(usize),
    /// A 4x4 chroma AC block of a component.
    ChromaAc(usize, u8),
}

/// `ctxIdxInc` for `coded_block_flag`, spec 9.3.3.1.1.9.
///
/// The rule is not simply "did the neighbour have coefficients". An
/// unavailable neighbour counts as *coded* when the current macroblock is
/// intra and as uncoded when it is inter, because an intra macroblock at a
/// picture edge is far more likely to carry residual than an inter one that
/// simply had nothing to correct.
#[inline(always)]
pub fn coded_block_flag_ctx_inc<const INTERLACED: bool>(c: &MbContext<'_, INTERLACED>, block: CbfBlock) -> usize {
    // A DC block's neighbour is the neighbouring macroblock's DC block.
    let whole = |mb: Option<_>| mb.map(|mb| (mb, 0));
    let (left, above) = match block {
        CbfBlock::LumaDc | CbfBlock::ChromaDc(_) => {
            (whole(c.around.left()), whole(c.around.above()))
        }
        CbfBlock::Luma(blk) => (c.around.luma_left(c.cur, blk), c.around.luma_above(c.cur, blk)),
        CbfBlock::ChromaAc(_, blk) => {
            (c.around.chroma_left(c.cur, blk), c.around.chroma_above(c.cur, blk))
        }
    };
    flag_ctx_inc(c.cur, [left, above], |info, blk| match block {
        CbfBlock::LumaDc => info.cbf_luma_dc,
        CbfBlock::Luma(_) => info.luma_cbf(blk),
        CbfBlock::ChromaDc(comp) => info.cbf_chroma_dc[comp],
        CbfBlock::ChromaAc(comp, _) => info.chroma_cbf(comp, blk),
    })
}

/// The same for any block of macroblock `cur` with these neighbours to the left
/// and above, by what `coded` says of each.
#[inline(always)]
pub(super) fn flag_ctx_inc(
    cur: &MbInfo,
    [left, above]: [Option<(&MbInfo, u8)>; 2],
    coded: impl Fn(&MbInfo, u8) -> bool,
) -> usize {
    let coded = |neighbour: Option<(&MbInfo, u8)>| {
        let Some((info, blk)) = neighbour else {
            // Unavailable: intra macroblocks assume a coded neighbour, inter
            // ones assume an empty one.
            return cur.is_intra();
        };
        // I_PCM is every coefficient at once, so it always counts as coded. A
        // skipped macroblock has none of the flags set.
        info.mb_type == MbType::IPcm || coded(info, blk)
    };
    usize::from(coded(left)) + 2 * usize::from(coded(above))
}

/// The block category a `coded_block_flag` lookup belongs to.
pub fn cbf_category(block: CbfBlock, intra_16x16: bool) -> BlockCat {
    match block {
        CbfBlock::LumaDc => BlockCat::Intra16x16Dc,
        CbfBlock::Luma(_) if intra_16x16 => BlockCat::Intra16x16Ac,
        CbfBlock::Luma(_) => BlockCat::Luma4x4,
        CbfBlock::ChromaDc(_) => BlockCat::ChromaDc,
        CbfBlock::ChromaAc(..) => BlockCat::ChromaAc,
    }
}

#[cfg(test)]
mod tests {
    use super::super::intra::Intra16x16Mode;
    use super::super::mb::Partitioning;
    use super::super::neighbour::MbAddr;
    use super::super::state::PictureState;
    use super::*;

    /// Builds a picture with `mbs` decoded, and macroblock 5 — the one every
    /// test decodes — opened but not yet written. That order matters:
    /// availability compares slices, so the macroblock being decoded has to
    /// be on the map before its own neighbour queries answer anything.
    fn state_with(mbs: &[(MbAddr, MbInfo)]) -> PictureState {
        let mut state = PictureState::new(4, 3);
        for &(addr, info) in mbs {
            state.put(addr, 0, info);
        }
        state.begin_macroblock(5, 0);
        state
    }

    fn context<'a>(state: &'a PictureState, cur: &'a MbInfo, addr: MbAddr) -> MbContext<'a> {
        MbContext { around: around(state, addr), cur, constrained_intra: false }
    }

    /// Lives as long as the test, which saves every one of them a variable.
    fn around<const INTERLACED: bool>(
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
    ) -> &Around<'_, INTERLACED> {
        Box::leak(Box::new(Around::new(state, addr)))
    }

    fn mvd_ctx_inc<const INTERLACED: bool>(
        c: &MbContext<'_, INTERLACED>,
        list: usize,
        blk: u8,
        component: usize,
    ) -> usize {
        mvd_ctx_incs(c, list, blk)[component]
    }

    fn inter(mv: [i16; 2]) -> MbInfo {
        let mut mb = MbInfo::new(MbType::Inter(Partitioning::P16x16), 26);
        mb.fill_motion(0, 0, 0, 16, 16, mv);
        mb
    }

    fn intra_16x16() -> MbInfo {
        MbInfo::new(
            MbType::Intra16x16 {
                mode: Intra16x16Mode::Dc,
                cbp_luma: 15,
                cbp_chroma: 0,
            },
            26,
        )
    }

    // -- Context derivations ----------------------------------------------
    //
    // These are checked directly rather than through a decode, because the
    // context index is the part that is easy to get wrong and impossible to
    // see afterwards: a wrong index still decodes a plausible value.

    /// An unavailable neighbour counts as coded for an intra macroblock and
    /// uncoded for an inter one. The asymmetry is deliberate in the spec and
    /// is the derivation's least obvious clause.
    #[test]
    fn an_unavailable_neighbour_depends_on_the_current_macroblocks_type() {
        let state = state_with(&[]);

        let intra = intra_16x16();
        // Macroblock 5 has neighbours in the picture, but none are decoded.
        let c = context(&state, &intra, 5);
        assert_eq!(coded_block_flag_ctx_inc(&c, CbfBlock::Luma(0)), 3);

        let p = inter([0, 0]);
        let c = context(&state, &p, 5);
        assert_eq!(coded_block_flag_ctx_inc(&c, CbfBlock::Luma(0)), 0);
    }

    #[test]
    fn a_coded_neighbour_raises_the_block_flag_context() {
        let mut left = intra_16x16();
        // Block 5 of the left macroblock is the one to the left of block 0.
        left.set_luma_cbf(5, true);
        let state = state_with(&[(4, left), (1, intra_16x16())]);

        let cur = intra_16x16();
        let c = context(&state, &cur, 5);
        // Left coded, above not: increment 1.
        assert_eq!(coded_block_flag_ctx_inc(&c, CbfBlock::Luma(0)), 1);

        let mut above = intra_16x16();
        above.set_luma_cbf(10, true);
        let state = state_with(&[(4, left), (1, above)]);
        let c = context(&state, &cur, 5);
        assert_eq!(coded_block_flag_ctx_inc(&c, CbfBlock::Luma(0)), 3);
    }

    /// I_PCM has every coefficient by definition, and skip has none.
    #[test]
    fn pcm_and_skip_neighbours_are_treated_as_full_and_empty() {
        let pcm = MbInfo::new(MbType::IPcm, 26);
        let state = state_with(&[(4, pcm), (1, MbInfo::skipped())]);
        let cur = intra_16x16();
        let c = context(&state, &cur, 5);
        assert_eq!(coded_block_flag_ctx_inc(&c, CbfBlock::Luma(0)), 1);
    }

    /// The motion vector difference context reads the neighbours' coded
    /// differences, not their vectors: uniform fast motion stays cheap.
    #[test]
    fn the_vector_difference_context_ignores_large_but_agreeing_motion() {
        let mut left = inter([200, 200]);
        left.fill_mvd(0, 0, 0, 16, 16, [0, 0]);
        let mut above = inter([200, 200]);
        above.fill_mvd(0, 0, 0, 16, 16, [0, 0]);
        let state = state_with(&[(4, left), (1, above)]);

        let cur = inter([0, 0]);
        let c = context(&state, &cur, 5);
        // Both neighbours coded a zero difference, so the smallest context.
        assert_eq!(mvd_ctx_inc(&c, 0, 0, 0), 0);

        let mut left = inter([0, 0]);
        left.fill_mvd(0, 0, 0, 16, 16, [40, 0]);
        let state = state_with(&[(4, left), (1, above)]);
        let c = context(&state, &cur, 5);
        assert_eq!(mvd_ctx_inc(&c, 0, 0, 0), 2);
    }

    /// A direct neighbour has no reference index in the stream, so it does
    /// not raise the context even when its derived index is above zero.
    /// That includes blocks of the macroblock being decoded.
    #[test]
    fn a_direct_neighbour_does_not_raise_the_reference_index_context() {
        let mut left = MbInfo::new(
            MbType::InterB {
                shape: Partitioning::P8x8,
                lists: [super::super::mb::Lists::L0, super::super::mb::Lists::L0],
            },
            26,
        );
        left.ref_idx[0] = [1, 1, 1, 1];
        left.direct = 0b0010;
        let state = state_with(&[(4, left)]);
        let cur = inter([0, 0]);
        let c = context(&state, &cur, 5);
        // Block 0's left neighbour is block 5 of macroblock 4, whose direct
        // bit is set for quadrant 1.
        assert_eq!(ref_idx_ctx_inc(&c, 0, 0), 0);

        let mut left = MbInfo::new(inter([0, 0]).mb_type, 26);
        left.ref_idx[0] = [1, 1, 1, 1];
        let state = state_with(&[(4, left)]);
        let c = context(&state, &cur, 5);
        assert_eq!(ref_idx_ctx_inc(&c, 0, 0), 1);

        // A block of the macroblock being decoded is read from `cur`.
        let state = state_with(&[]);
        let mut cur = MbInfo::new(
            MbType::InterB8x8,
            26,
        );
        cur.ref_idx[0] = [1, 1, 1, 1];
        cur.direct = 0b0001;
        let c = context(&state, &cur, 5);
        // Block 4's left neighbour is block 3 of the same macroblock.
        assert_eq!(ref_idx_ctx_inc(&c, 0, 4), 0);
    }

    #[test]
    fn the_vector_difference_thresholds_are_three_and_thirty_three() {
        for (sum, expected) in [(2, 0), (3, 1), (32, 1), (33, 2)] {
            let mut left = inter([0, 0]);
            left.fill_mvd(0, 0, 0, 16, 16, [sum, 0]);
            let state = state_with(&[(4, left)]);
            let cur = inter([0, 0]);
            let c = context(&state, &cur, 5);
            assert_eq!(mvd_ctx_inc(&c, 0, 0, 0), expected, "sum {sum}");
        }
    }

    #[test]
    fn an_intra_neighbour_contributes_no_vector_difference() {
        // The contexts are read from the differences alone, without a look at
        // the type. That is right as long as every macroblock starts without
        // any, also when the one decoded before it had some.
        let cur = inter([0, 0]);
        for ty in [MbType::IntraNxN, MbType::IPcm, MbType::PSkip, MbType::BSkip, intra_16x16().mb_type] {
            let left = MbInfo::new(ty, 26);
            assert_eq!(left.mvd, [[[0, 0]; 16]; 2], "{ty:?}");
            let state = state_with(&[(4, left)]);
            let c = context(&state, &cur, 5);
            for list in 0..2 {
                assert_eq!(mvd_ctx_inc(&c, list, 0, 0), 0, "{ty:?}");
            }
        }
    }

    /// The block category depends on whether the macroblock is I_16x16,
    /// because its 4x4 blocks carry AC coefficients only.
    #[test]
    fn the_block_category_splits_ac_from_full_blocks() {
        assert_eq!(
            cbf_category(CbfBlock::Luma(3), true),
            BlockCat::Intra16x16Ac
        );
        assert_eq!(cbf_category(CbfBlock::Luma(3), false), BlockCat::Luma4x4);
        assert_eq!(cbf_category(CbfBlock::LumaDc, true), BlockCat::Intra16x16Dc);
        assert_eq!(
            cbf_category(CbfBlock::ChromaDc(0), false),
            BlockCat::ChromaDc
        );
        assert_eq!(
            cbf_category(CbfBlock::ChromaAc(1, 2), false),
            BlockCat::ChromaAc
        );
    }

    // -- Decoding ---------------------------------------------------------

    /// Every context index the module can reach must be inside the bank. A
    /// decode with garbage input walks a wide spread of the trees, so this
    /// exercises indices that a well-formed stream might not reach for hours.
    #[test]
    fn decoding_garbage_stays_within_the_context_bank_and_terminates() {
        let state = state_with(&[(4, inter([0, 0])), (1, intra_16x16())]);
        let cur = inter([0, 0]);

        for fill in [0x00u8, 0x55, 0xaa, 0xff] {
            let data = [fill; 8];
            let mut d = ArithDecoder::new(&data).expect("init");
            let mut cx = ContextState::new(super::super::cabac::ContextVariant::Intra, 26);
            let c = context(&state, &cur, 5);

            decode_mb_skip_flag(&mut d, &mut cx, &c);
            decode_mb_type(&mut d, &mut cx, &c, SliceKind::P);
            decode_sub_mb_type(&mut d, &mut cx);
            decode_transform_size_8x8(&mut d, &mut cx, &c);
            let chroma = decode_intra_chroma_pred_mode(&mut d, &mut cx, &c);
            assert!(chroma <= 3);
            let mode = decode_intra_pred_mode(&mut d, &mut cx, 4);
            assert!(mode < 9, "intra mode {mode} is out of range");
            let (luma, chroma) = decode_coded_block_pattern(&mut d, &mut cx, &c, true);
            assert!(luma <= 15 && chroma <= 2);
            let delta = decode_mb_qp_delta(&mut d, &mut cx, false, 0);
            assert!(delta.abs() <= 52, "quantiser delta {delta} is out of range");
            assert!(decode_ref_idx(&mut d, &mut cx, &c, 0, 0) <= 32);
            let [mvd, _] = decode_mvd(&mut d, &mut cx, &c, 0, 0);
            assert!(mvd.abs() < 1 << 24, "vector difference {mvd} ran away");
        }
    }

    fn b_mb_type_bins_result(bins: &[u32], neighbours: usize) -> (u32, Vec<usize>) {
        let mut asked = Vec::new();
        let mut index = 0;
        let mut bin = |ctx: usize| {
            asked.push(ctx);
            let bit = bins[index];
            index += 1;
            bit
        };
        let value = b_mb_type_bins(&mut bin, neighbours);
        (value, asked)
    }

    #[test]
    fn b_mb_type_tree_values_and_contexts() {
        assert_eq!(
            b_mb_type_bins_result(&[0], 2),
            (0, vec![29]),
            "direct prediction"
        );
        assert_eq!(
            b_mb_type_bins_result(&[1, 0, 0], 1),
            (1, vec![28, 30, 32]),
            "L0 16x16"
        );
        assert_eq!(
            b_mb_type_bins_result(&[1, 0, 1], 0),
            (2, vec![27, 30, 32]),
            "L1 16x16"
        );
        assert_eq!(
            b_mb_type_bins_result(&[1, 1, 0, 0, 0, 0], 0),
            (3, vec![27, 30, 31, 32, 32, 32]),
            "both 16x16"
        );
        assert_eq!(
            b_mb_type_bins_result(&[1, 1, 1, 1, 1, 0], 0),
            (11, vec![27, 30, 31, 32, 32, 32]),
            "L1_L0_16x8"
        );
        assert_eq!(
            b_mb_type_bins_result(&[1, 1, 1, 1, 1, 1], 0),
            (22, vec![27, 30, 31, 32, 32, 32]),
            "B_8x8"
        );
        assert_eq!(
            b_mb_type_bins_result(&[1, 1, 1, 0, 0, 0, 0], 0),
            (12, vec![27, 30, 31, 32, 32, 32, 32]),
            "L0_Bi_16x8"
        );
        assert_eq!(
            b_mb_type_bins_result(&[1, 1, 1, 1, 0, 0, 1], 0),
            (21, vec![27, 30, 31, 32, 32, 32, 32]),
            "Bi_Bi_8x16"
        );
    }

    #[test]
    fn b_mb_type_intra_suffix_uses_contexts_32_to_35_and_terminates() {
        // v == 13 enters the intra tree, whose first bin is context 32.
        let (value, asked) = b_mb_type_bins_result(
            &[1, 1, 1, 1, 0, 1, 0],
            0,
        );
        assert_eq!(value, 23, "I_NxN");
        assert_eq!(
            asked,
            vec![27, 30, 31, 32, 32, 32, 32]
        );

        // Mode bits 00 after the terminate and luma/chroma bins give I_16x16
        // value 1, so table value 24.
        let (value, asked) = b_mb_type_bins_result(
            &[1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0],
            0,
        );
        assert_eq!(value, 24, "I_16x16 value 1");
        assert_eq!(
            asked,
            vec![27, 30, 31, 32, 32, 32, 32, TERMINATE, 33, 34, 35, 35]
        );

        // Terminate set selects I_PCM, table value 23 + 25.
        let (value, asked) =
            b_mb_type_bins_result(&[1, 1, 1, 1, 0, 1, 1, 1], 0);
        assert_eq!(value, 48, "I_PCM");
        assert_eq!(
            asked,
            vec![27, 30, 31, 32, 32, 32, 32, TERMINATE]
        );
    }

    /// `ctxIdx` of one bin of `mb_type` or `sub_mb_type`, straight from table
    /// 9-39, with the entries table 9-41 decides. `first` is the increment of
    /// bin 0.
    fn table_9_39(offset: usize, first: usize, bins: &[u8], bin_idx: usize) -> usize {
        let b = |k: usize| bins[k];
        let inc = match (offset, bin_idx) {
            (3 | 27, 0) => first,
            (14 | 17 | 21 | 32 | 36, 0) => 0,
            (3 | 17 | 32, 1) => return 276,
            (3, 2) => 3,
            (3, 3) => 4,
            (3, 4) => if b(3) != 0 { 5 } else { 6 },
            (3, 5) => if b(3) != 0 { 6 } else { 7 },
            (3, _) => 7,
            (14, 1) => 1,
            (14, 2) => if b(1) != 1 { 2 } else { 3 },
            (17 | 32, 2) => 1,
            (17 | 32, 3) => 2,
            (17 | 32, 4) => if b(3) != 0 { 2 } else { 3 },
            (17 | 32, _) => 3,
            (21, k) => k,
            (27, 1) => 3,
            (27, 2) => if b(1) != 0 { 4 } else { 5 },
            (27, _) => 5,
            (36, 1) => 1,
            (36, 2) => if b(1) != 0 { 2 } else { 3 },
            (36, _) => 3,
            _ => unreachable!("offset {offset} bin {bin_idx}"),
        };
        offset + inc
    }

    /// Feeds one row of a table to a tree. The tree must ask for exactly the
    /// bins of the row, each with the context of table 9-39.
    ///
    /// `parts` are the prefix and suffix of the bin string with their
    /// `ctxIdxOffset`.
    fn check_row(
        parts: &[(usize, &str)],
        first: usize,
        value: u32,
        tree: impl Fn(&mut dyn FnMut(usize) -> u32) -> u32,
    ) {
        let mut row = Vec::new();
        for &(offset, bins) in parts {
            let bins: Vec<u8> = bins.bytes().map(|b| b - b'0').collect();
            for (k, &bin) in bins.iter().enumerate() {
                row.push((table_9_39(offset, first, &bins, k), u32::from(bin)));
            }
        }
        let mut asked = 0;
        let got = tree(&mut |ctx| {
            let (expected, bin) = row[asked];
            assert_eq!(ctx, expected, "context of bin {asked} of {parts:?}");
            asked += 1;
            bin
        });
        assert_eq!(asked, row.len(), "{parts:?} was not read to its end");
        assert_eq!(got, value, "value of {parts:?}");
    }

    /// Table 9-36, one string per `mb_type` from 0.
    const TABLE_9_36: [&str; 26] = [
        "0", "100000", "100001", "100010", "100011", "1001000", "1001001", "1001010", "1001011",
        "1001100", "1001101", "1001110", "1001111", "101000", "101001", "101010", "101011",
        "1011000", "1011001", "1011010", "1011011", "1011100", "1011101", "1011110", "1011111",
        "11",
    ];

    #[test]
    fn the_i_slice_types_match_table_9_36() {
        for (value, bins) in (0..).zip(TABLE_9_36) {
            for first in 0..=2 {
                check_row(&[(3, bins)], first, value, |mut bin| {
                    intra_mb_type_bins(&mut bin, 3 + first, &IntraMbTypeCtx::I_SLICE)
                });
            }
        }
    }

    #[test]
    fn the_p_slice_types_match_table_9_37() {
        for (value, bins) in [(0, "000"), (1, "011"), (2, "010"), (3, "001")] {
            check_row(&[(14, bins)], 0, value, |mut bin| p_mb_type_bins(&mut bin));
        }
        for (value, suffix) in (5..).zip(TABLE_9_36) {
            check_row(&[(14, "1"), (17, suffix)], 0, value, |mut bin| {
                p_mb_type_bins(&mut bin)
            });
        }
    }

    #[test]
    fn the_b_slice_types_match_table_9_37() {
        const ROWS: [&str; 23] = [
            "0", "100", "101", "110000", "110001", "110010", "110011", "110100", "110101",
            "110110", "110111", "111110", "1110000", "1110001", "1110010", "1110011", "1110100",
            "1110101", "1110110", "1110111", "1111000", "1111001", "111111",
        ];
        for first in 0..=2 {
            for (value, bins) in (0..).zip(ROWS) {
                check_row(&[(27, bins)], first, value, |mut bin| {
                    b_mb_type_bins(&mut bin, first)
                });
            }
            for (value, suffix) in (23..).zip(TABLE_9_36) {
                check_row(&[(27, "111101"), (32, suffix)], first, value, |mut bin| {
                    b_mb_type_bins(&mut bin, first)
                });
            }
        }
    }

    #[test]
    fn the_sub_macroblock_types_match_table_9_38() {
        for (value, bins) in (0..).zip(["1", "00", "011", "010"]) {
            check_row(&[(21, bins)], 0, value, |bin| p_sub_mb_type_bins(bin));
        }
        const B_ROWS: [&str; 13] = [
            "0", "100", "101", "11000", "11001", "11010", "11011", "111000", "111001", "111010",
            "111011", "11110", "11111",
        ];
        for (value, bins) in (0..).zip(B_ROWS) {
            check_row(&[(36, bins)], 0, value, |bin| b_sub_mb_type_bins(bin));
        }
    }

    /// Every `mb_qp_delta` and `ref_idx` there is, as a U bin string. The zero
    /// that ends it belongs to the largest value too.
    #[test]
    fn unary_values_end_with_a_zero_bin() {
        /// Feeds that many ones and a zero to a tree, and returns its value.
        fn check<T>(
            ones: usize,
            first: usize,
            later: [usize; 2],
            tree: impl Fn(&mut dyn FnMut(usize) -> u32) -> T,
        ) -> T {
            let mut asked = Vec::new();
            let value = tree(&mut |ctx| {
                asked.push(ctx);
                u32::from(asked.len() <= ones)
            });
            let mut expected = vec![first];
            expected.extend((1..=ones).map(|bin| later[usize::from(bin > 1)]));
            assert_eq!(asked, expected, "contexts for {ones} ones");
            value
        }

        let in_table_9_3_order = (0..=52).filter(|&mapped| mapped != 51);
        let mut seen = Vec::new();
        for mapped in in_table_9_3_order {
            for first in [60, 61] {
                let delta = check(mapped, first, [62, 63], |bin| mb_qp_delta_bins(bin, first, 0));
                assert_eq!(delta.unsigned_abs() as usize, mapped.div_ceil(2));
                assert_eq!(delta > 0, mapped % 2 == 1);
                seen.push(delta);
            }
        }
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen, (-26..=25).collect::<Vec<_>>());

        for index in 0..=31 {
            for first in 54..=57 {
                let got = check(index, first, [58, 59], |bin| ref_idx_bins(bin, first));
                assert_eq!(usize::from(got), index);
            }
        }
        // A stream of ones ends as well, at a value that is refused later.
        assert_eq!(ref_idx_bins(|_| 1, 54), 32);
        assert!(mb_qp_delta_bins(|_| 1, 60, 0).abs() <= 27);
    }

    /// 9.3.3.1.1.3 for `ctxIdxOffset` 3: `I_NxN` and missing neighbours do not
    /// count, the other intra types do.
    #[test]
    fn i_nxn_neighbours_do_not_raise_the_i_slice_type_context() {
        let cur = intra_16x16();
        let nxn = MbInfo::new(MbType::IntraNxN, 26);
        let pcm = MbInfo::new(MbType::IPcm, 26);
        for (left, above, expected) in [
            (None, None, 0),
            (Some(nxn), Some(nxn), 0),
            (Some(pcm), Some(nxn), 1),
            (Some(nxn), Some(intra_16x16()), 1),
            (Some(intra_16x16()), Some(pcm), 2),
        ] {
            let mbs: Vec<_> = [(4, left), (1, above)]
                .into_iter()
                .filter_map(|(addr, mb)| Some((addr, mb?)))
                .collect();
            let state = state_with(&mbs);
            assert_eq!(i_mb_type_neighbours(&context(&state, &cur, 5)), expected);
        }
    }

    fn b_sub_mb_type_bins_result(bins: &[u32]) -> (u32, Vec<usize>) {
        let mut asked = Vec::new();
        let mut index = 0;
        let mut bin = |ctx: usize| {
            asked.push(ctx);
            let bit = bins[index];
            index += 1;
            bit
        };
        let value = b_sub_mb_type_bins(&mut bin);
        (value, asked)
    }

    #[test]
    fn b_sub_mb_type_tree_values_and_contexts() {
        assert_eq!(b_sub_mb_type_bins_result(&[0]), (0, vec![36]));
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 0, 0]),
            (1, vec![36, 37, 39])
        );
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 0, 1]),
            (2, vec![36, 37, 39])
        );
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 1, 0, 0, 0]),
            (3, vec![36, 37, 38, 39, 39])
        );
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 1, 0, 1, 1]),
            (6, vec![36, 37, 38, 39, 39])
        );
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 1, 1, 0, 0, 0]),
            (7, vec![36, 37, 38, 39, 39, 39])
        );
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 1, 1, 0, 1, 1]),
            (10, vec![36, 37, 38, 39, 39, 39])
        );
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 1, 1, 1, 0]),
            (11, vec![36, 37, 38, 39, 39])
        );
        assert_eq!(
            b_sub_mb_type_bins_result(&[1, 1, 1, 1, 1]),
            (12, vec![36, 37, 38, 39, 39])
        );
    }

    /// The prediction-mode escape skips over the predicted value, so all
    /// eight modes stay reachable and none is coded twice.
    #[test]
    fn the_intra_mode_escape_skips_the_predicted_mode() {
        // Drive the escape path with a stream that codes mode bits directly.
        // What matters is the mapping, so check it across every predicted
        // mode by construction rather than by decoding.
        for predicted in 0..9u8 {
            let decoded: Vec<u8> = (0..8u8).map(|m| m + u8::from(m >= predicted)).collect();
            assert!(
                !decoded.contains(&predicted),
                "predicted {predicted} was reachable"
            );
            assert_eq!(
                decoded
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                8
            );
            assert!(decoded.iter().all(|&m| m < 9));
        }
    }

    /// The quantiser delta binarisation alternates sign as it lengthens, so
    /// small corrections in either direction are short.
    #[test]
    fn the_quantiser_delta_binarisation_alternates_sign() {
        assert_eq!(signed_from_mapped(0), 0);
        assert_eq!(signed_from_mapped(1), 1);
        assert_eq!(signed_from_mapped(2), -1);
        assert_eq!(signed_from_mapped(3), 2);
        assert_eq!(signed_from_mapped(4), -2);
    }

    /// Two pairs side by side, the left one of another kind than the right one,
    /// which is being decoded.
    fn beside(field: bool, left: [MbInfo; 2]) -> PictureState<true> {
        let mut state = PictureState::sliding_in_pairs(2, 2);
        for (pair, field) in [(0, !field), (1, field)] {
            state.neighbours.begin_pair(pair, 0);
            state.neighbours.set_field(pair, field);
        }
        for (addr, mut info) in [0, 2].into_iter().zip(left) {
            info.field = !field;
            state.put(addr, 0, info);
        }
        state
    }

    fn in_pair<'a>(state: &'a PictureState<true>, cur: &'a MbInfo, addr: MbAddr) -> MbContext<'a, true> {
        MbContext { around: around(state, addr), cur, constrained_intra: false }
    }

    /// The contexts of `mvd` and `ref_idx` beside a macroblock of the other
    /// kind, 9.3.3.1.1.6 and 9.3.3.1.1.7: differences in the lines of the
    /// current one, and the first two fields count as the nearest reference.
    #[test]
    fn contexts_convert_between_frame_and_field_macroblocks() {
        let contexts = |field: bool, mvd: [i16; 2], ref_idx: i8| {
            let mut left = inter([0, 0]);
            left.fill_mvd(0, 0, 0, 16, 16, mvd);
            left.ref_idx[0] = [ref_idx; 4];
            let state = beside(field, [left, left]);
            let mut cur = inter([0, 0]);
            cur.field = field;
            let c = in_pair(&state, &cur, 1);
            [mvd_ctx_inc(&c, 0, 0, 0), mvd_ctx_inc(&c, 0, 0, 1), ref_idx_ctx_inc(&c, 0, 0)]
        };
        // A field macroblock beside frame macroblocks: half the height.
        assert_eq!(contexts(true, [3, 5], 1), [1, 0, 1]);
        assert_eq!(contexts(true, [2, -6], 0), [0, 1, 0]);
        assert_eq!(contexts(true, [33, 66], 0), [2, 2, 0]);
        assert_eq!(contexts(true, [33, 65], 0), [2, 1, 0]);
        // A frame macroblock beside field macroblocks: twice the height.
        assert_eq!(contexts(false, [2, 2], 1), [0, 1, 0]);
        assert_eq!(contexts(false, [16, -17], 2), [1, 2, 1]);
        assert_eq!(contexts(false, [1, 1], 0), [0, 0, 0]);
    }

    /// The 8x8 blocks to the left are found by table 6-4: beside frame
    /// macroblocks, the halves of a field macroblock have two different ones,
    /// and beside field macroblocks, both halves of a frame macroblock meet the
    /// same half of one.
    #[test]
    fn coded_blocks_to_the_left_of_a_pair_are_found_by_place() {
        let with_cbp = |cbp_luma| MbInfo { cbp_luma, ..intra_16x16() };
        // Right halves of the upper one: only the upper block is coded.
        let of = |field, addr, upper: u8, lower: u8| {
            let state = beside(field, [with_cbp(upper), with_cbp(lower)]);
            let mut cur = inter([0, 0]);
            cur.field = field;
            coded_to_the_left(&in_pair(&state, &cur, addr))
        };
        // Lines 0 and 16 of the frame, or 1 and 17: the upper block of both.
        for addr in [1, 3] {
            assert_eq!(of(true, addr, 0b0010, 0), 0b0010);
            assert_eq!(of(true, addr, 0b1000, 0b1000), 0);
            assert_eq!(of(true, addr, 0, 0b0010), 0b1000);
        }
        // Line 0 and 8 are both in the upper block of the top field, lines 16
        // and 24 in its lower one.
        assert_eq!([of(false, 1, 0b0010, 0), of(false, 3, 0b0010, 0)], [0b1010, 0]);
        assert_eq!([of(false, 1, 0b1000, 0), of(false, 3, 0b1000, 0)], [0, 0b1010]);
        assert_eq!([of(false, 1, 0, 0b1111), of(false, 3, 0, 0b1111)], [0, 0]);
    }
}
