//! CABAC residual block decoding, spec 9.3.2.3 and 9.3.3.1.3.
//!
//! A residual block is not coded as a list of coefficients. It is coded as a
//! *significance map* — which positions are non-zero, and where the last one
//! is — followed by the levels of those positions in reverse scan order. Two
//! properties of real video make that cheap: most coefficients are zero, and
//! most non-zero ones are ±1. The reverse ordering exists so the level
//! contexts can adapt on the small high-frequency coefficients before
//! reaching the large low-frequency ones, which is where the coding gain is.
//!
//! # Field macroblocks
//!
//! The lines of a field are twice as far apart as those of a frame, so its
//! blocks have more detail from line to line than along a line. Field
//! macroblocks have a scan order of their own for that, which goes down
//! faster, and contexts of their own for the significance map.

use super::cabac::{ArithDecoder, ContextState};
use super::quarter::{Quarter, Scale};

/// Zig-zag scan for a 4x4 block, spec table 8-13.
///
/// Maps scan position to raster position within the block. Coefficients are
/// coded in this order because it runs from low to high frequency, which is
/// what makes the trailing run of zeroes long enough to be worth signalling
/// with a single "last" flag.
pub const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Zig-zag scan for an 8x8 block, spec table 8-14.
pub const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Field scan for a 4x4 block, spec table 8-13.
pub const FIELD_SCAN_4X4: [usize; 16] = [0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// Field scan for an 8x8 block, spec table 8-14.
pub const FIELD_SCAN_8X8: [usize; 64] = [
    0, 8, 16, 1, 9, 24, 32, 17, 2, 25, 40, 48, 56, 33, 10, 3, 18, 41, 49, 57, 26, 11, 4, 19, 34, 42,
    50, 58, 27, 12, 5, 20, 35, 43, 51, 59, 28, 13, 6, 21, 36, 44, 52, 60, 29, 14, 22, 37, 45, 53,
    61, 30, 7, 15, 38, 46, 54, 62, 23, 31, 39, 47, 55, 63,
];

/// Spec `ctxBlockCat`, table 9-42: which kind of block is being decoded.
///
/// The category is not cosmetic. It selects a different bank of contexts for
/// every syntax element in the block, because the coefficient statistics of,
/// say, a chroma DC block and an 8x8 luma block have nothing in common.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockCat {
    /// The 16 DC coefficients of an `I_16x16` macroblock, gathered from its
    /// sixteen 4x4 blocks and transformed again.
    Intra16x16Dc = 0,
    /// The 15 AC coefficients of one 4x4 block of an `I_16x16` macroblock;
    /// position 0 is missing because it went into the DC block.
    Intra16x16Ac = 1,
    /// A full 4x4 luma block.
    Luma4x4 = 2,
    /// The 4 chroma DC coefficients of one component, 4:2:0.
    ChromaDc = 3,
    /// The 15 AC coefficients of one 4x4 chroma block.
    ChromaAc = 4,
    /// A full 8x8 luma block, under `transform_size_8x8_flag`.
    Luma8x8 = 5,
    /// The 8 chroma DC coefficients of one component, 4:2:2. The standard gives
    /// it the number and the contexts of [`Self::ChromaDc`].
    TallChromaDc = 6,
}

impl BlockCat {
    /// Spec `maxNumCoeff`: how many coefficient positions the block has.
    pub fn max_coeffs(self) -> usize {
        match self {
            BlockCat::Intra16x16Dc | BlockCat::Luma4x4 => 16,
            BlockCat::Intra16x16Ac | BlockCat::ChromaAc => 15,
            BlockCat::ChromaDc => 4,
            BlockCat::TallChromaDc => 8,
            BlockCat::Luma8x8 => 64,
        }
    }

    /// Whether the block's coefficients start at position 1 of its 4x4 block
    /// rather than position 0.
    ///
    /// True for the two AC categories, whose DC coefficient is coded
    /// elsewhere. Callers scattering coefficients back into raster order need
    /// this offset or they will write the whole block one position too early.
    pub fn is_ac(self) -> bool {
        matches!(self, BlockCat::Intra16x16Ac | BlockCat::ChromaAc)
    }

    /// Whether `coded_block_flag` is coded for this category.
    ///
    /// False for 8x8 luma in 4:2:0: the coded block pattern already says
    /// whether the block has coefficients, so the flag would be redundant.
    pub fn has_coded_block_flag(self) -> bool {
        self != BlockCat::Luma8x8
    }

    /// Base `ctxIdx` for `coded_block_flag`, spec table 9-11 plus the
    /// per-category offsets of table 9-42.
    fn coded_block_flag_base(self) -> usize {
        85 + 4 * self.bank()
    }

    /// The number of the category in the standard.
    #[inline(always)]
    fn bank(self) -> usize {
        match self {
            BlockCat::TallChromaDc => BlockCat::ChromaDc as usize,
            _ => self as usize,
        }
    }

    /// Base `ctxIdx` for `significant_coeff_flag`, in a field or frame
    /// macroblock.
    fn significant_base(self, field: bool) -> usize {
        match (self, field) {
            (BlockCat::Luma8x8, false) => 402,
            (BlockCat::Luma8x8, true) => 436,
            (_, false) => 105 + CAT_4X4_OFFSETS[self.bank()],
            (_, true) => 277 + CAT_4X4_OFFSETS[self.bank()],
        }
    }

    /// Likewise for `last_significant_coeff_flag`.
    fn last_significant_base(self, field: bool) -> usize {
        match (self, field) {
            (BlockCat::Luma8x8, false) => 417,
            (BlockCat::Luma8x8, true) => 451,
            (_, false) => 166 + CAT_4X4_OFFSETS[self.bank()],
            (_, true) => 338 + CAT_4X4_OFFSETS[self.bank()],
        }
    }

    /// Base `ctxIdx` for `coeff_abs_level_minus1`.
    fn level_base(self) -> usize {
        match self {
            BlockCat::Luma8x8 => 426,
            _ => 227 + LEVEL_CAT_OFFSETS[self.bank()],
        }
    }
}

/// `ctxIdxBlockCatOffset` for the significance flags of the 4x4 categories.
/// The gaps are the categories' coefficient counts, less the one position
/// that never needs a flag.
const CAT_4X4_OFFSETS: [usize; 5] = [0, 15, 29, 44, 47];

/// `ctxIdxBlockCatOffset` for `coeff_abs_level_minus1`.
const LEVEL_CAT_OFFSETS: [usize; 5] = [0, 10, 20, 30, 39];

/// Spec table 9-43: `ctxIdxInc` for `significant_coeff_flag` in a frame-coded
/// 8x8 block.
///
/// The 4x4 categories use the scan position directly, but an 8x8 block has 63
/// of them and only 15 contexts, so positions are grouped by how likely a
/// coefficient there is to be non-zero. The grouping is not monotonic in scan
/// order, which is why it is a table and not arithmetic.
const SIG_8X8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];

/// As [`SIG_8X8`], for a field-coded block.
const SIG_8X8_FIELD: [u8; 63] = [
    0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 7, 8, 4, 5, 6, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8,
    11, 12, 11, 9, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 13, 13, 9, 9, 10, 10, 8, 13, 13, 9, 9,
    10, 10, 14, 14, 14, 14, 14,
];

/// Spec table 9-43: `ctxIdxInc` for `last_significant_coeff_flag` in an 8x8
/// block, frame or field. Coarser than [`SIG_8X8`]: nine contexts, and this
/// one *is* monotonic, since how likely a position is to be the last non-zero
/// coefficient depends only on how far into the scan it is.
const LAST_8X8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// Decodes `coded_block_flag`, spec 9.3.3.1.1.9.
///
/// `ctx_inc` is `condTermFlagA + 2 * condTermFlagB`, derived from whether the
/// left and above blocks had coefficients. That derivation needs macroblock
/// state this module does not have, so the caller computes it; see
/// [`super::neighbour`].
pub fn decode_coded_block_flag(
    d: &mut ArithDecoder<'_>,
    contexts: &mut ContextState,
    cat: BlockCat,
    ctx_inc: usize,
) -> bool {
    debug_assert!(
        cat.has_coded_block_flag(),
        "{cat:?} has no coded_block_flag"
    );
    debug_assert!(ctx_inc < 4);
    d.decode_decision(&mut contexts[cat.coded_block_flag_base() + ctx_inc]) == 1
}

/// Decodes one residual block's coefficients into `out`, in scan order.
///
/// `out` must be `cat.max_coeffs()` long and is fully overwritten, so the
/// caller need not zero it. The values are levels, not dequantised
/// coefficients, and they are in *scan* order: [`ZIGZAG_4X4`] and
/// [`ZIGZAG_8X8`] map them back to raster positions.
///
/// Assumes `coded_block_flag` has already said the block has coefficients.
/// Calling it for an empty block would decode another block's bins.
pub fn decode_coefficients(
    d: &mut ArithDecoder<'_>,
    contexts: &mut ContextState,
    cat: BlockCat,
    out: &mut [i16],
) {
    decode_all::<false>(d, contexts, cat, out);
}

/// As [`decode_coefficients`], for a block of a field macroblock. The scan
/// order is then that of [`FIELD_SCAN_4X4`] and [`FIELD_SCAN_8X8`].
pub fn decode_field_coefficients(
    d: &mut ArithDecoder<'_>,
    contexts: &mut ContextState,
    cat: BlockCat,
    out: &mut [i16],
) {
    decode_all::<true>(d, contexts, cat, out);
}

#[inline(always)]
fn decode_all<const FIELD: bool>(
    d: &mut ArithDecoder<'_>,
    contexts: &mut ContextState,
    cat: BlockCat,
    out: &mut [i16],
) {
    debug_assert_eq!(out.len(), cat.max_coeffs());
    out.fill(0);
    let put = |position: usize, level| out[position] = level as i16;
    // One copy of the loops per way of picking contexts, so the choice is not
    // made again for every coefficient.
    match cat {
        BlockCat::Luma8x8 => decode_block::<FIELD>(d, contexts, BlockCat::Luma8x8, put),
        BlockCat::ChromaDc => decode_block::<FIELD>(d, contexts, BlockCat::ChromaDc, put),
        _ => decode_block::<FIELD>(d, contexts, cat, put),
    };
}

/// Decodes the coefficients of a 4x4 or 8x8 block of a field or frame
/// macroblock into the block of `quarter` that starts at `first`, as `scale`
/// says. The block has to be all zeroes before.
///
/// Returns the last position of the scan that has one: 0 if there is nothing
/// but a DC coefficient.
pub fn decode_scaled<const N: usize>(
    d: &mut ArithDecoder<'_>,
    contexts: &mut ContextState,
    cat: BlockCat,
    field: bool,
    scale: &Scale<'_, N>,
    first: usize,
    quarter: &mut Quarter,
) -> usize {
    // With this known the loops are for one kind of block only.
    let cat = if N == 64 { BlockCat::Luma8x8 } else { cat };
    debug_assert!(N == 64 || cat != BlockCat::Luma8x8);
    let skipped = usize::from(cat.is_ac());
    let put = |position, level| scale.put(quarter, first, skipped + position, level as i16);
    skipped
        + if field {
            decode_block::<true>(d, contexts, cat, put)
        } else {
            decode_block::<false>(d, contexts, cat, put)
        }
}

/// Decodes the levels of a block and hands them to `put`, each with its
/// position in the scan. Returns the last of those positions.
#[inline(always)]
pub(super) fn decode_block<const FIELD: bool>(
    d: &mut ArithDecoder<'_>,
    contexts: &mut ContextState,
    cat: BlockCat,
    put: impl FnMut(usize, i32),
) -> usize {
    d.locally(|d| decode_levels::<FIELD>(d, contexts, cat, put))
}

#[inline(always)]
fn decode_levels<const FIELD: bool>(
    d: &mut ArithDecoder<'_>,
    contexts: &mut ContextState,
    cat: BlockCat,
    mut put: impl FnMut(usize, i32),
) -> usize {
    let max = cat.max_coeffs();

    // Pass one: the significance map, as the list of non-zero positions.
    //
    // Neither pass checks for the end of the data: a damaged slice makes them
    // read zeroes for at most one block, and the macroblock layer looks at
    // [`ArithDecoder::overran`] after every macroblock.
    let mut positions = [0u8; 64];
    let mut count = 0usize;
    let sig_base = cat.significant_base(FIELD);
    let last_base = cat.last_significant_base(FIELD);
    let mut ended = false;
    // Go through `sig_inc` and `last_inc`, the same lookups the context
    // tests check, so the tests cannot pass on a copy that never runs.
    for i in 0..max - 1 {
        if d.decode_decision(&mut contexts[sig_base + sig_inc(cat, FIELD, i)]) == 1 {
            positions[count & 63] = i as u8;
            count += 1;
            if d.decode_decision(&mut contexts[last_base + last_inc(cat, i)]) == 1 {
                ended = true;
                break;
            }
        }
    }
    // Falling out of the loop without a "last" flag means the final position
    // is non-zero by inference: had it been zero, the previous coefficient
    // would have been signalled as last.
    if !ended {
        positions[count & 63] = (max - 1) as u8;
        count += 1;
    }

    // Pass two: levels, in reverse scan order.
    //
    // The two counters are what makes this adaptive. Contexts are chosen by
    // how many ±1 levels and how many larger levels have been seen *so far in
    // this block*, so a block that opens with a run of ones stays cheap and
    // one that opens with a large level immediately switches to the contexts
    // that expect more.
    let mut num_eq1 = 0u32;
    let mut num_gt1 = 0u32;
    let base = cat.level_base();
    // Spec 9.3.3.1.3: chroma DC has one context fewer in this bank.
    let most_gt1 = 4 - u32::from(matches!(cat, BlockCat::ChromaDc | BlockCat::TallChromaDc));
    for &pos in positions[..count].iter().rev() {
        let first_inc = if num_gt1 != 0 { 0 } else { 4.min(1 + num_eq1) };

        // Truncated unary: the first bin uses first_inc, every later bin the
        // other context. Most levels are 0 or 1.
        let magnitude = if d.decode_decision(&mut contexts[base + first_inc as usize]) == 0 {
            num_eq1 += 1;
            1
        } else {
            let rest = &mut contexts[base + 5 + most_gt1.min(num_gt1) as usize];
            num_gt1 += 1;
            let mut value = 1u32;
            while value < 14 && d.decode_decision(rest) == 1 {
                value += 1;
            }
            if value == 14 {
                // The prefix saturated, so an Exp-Golomb suffix carries the
                // rest.
                value += d.decode_exp_golomb_bypass(0);
            }
            value as i32 + 1
        };
        // All ones for a negative level: flips the bits and adds one.
        let sign = -i32::from(d.decode_bypass());
        let level = (magnitude ^ sign) - sign;
        // Whatever the input, the binarisation bounds a level. In 8-bit video
        // one past 16 bits is not allowed (8.5.12.1), so nothing valid is cut
        // off where it is stored in as many.
        debug_assert!(level.abs() < 1 << 26, "{cat:?} decoded level {level}");
        put(usize::from(pos), level);
    }
    usize::from(positions[(count - 1) & 63])
}

/// `ctxIdxInc` for `significant_coeff_flag` at scan position `i`.
#[inline(always)]
fn sig_inc(cat: BlockCat, field: bool, i: usize) -> usize {
    match cat {
        BlockCat::Luma8x8 if field => SIG_8X8_FIELD[i] as usize,
        BlockCat::Luma8x8 => SIG_8X8[i] as usize,
        // 4:2:0 chroma DC has four coefficients and three contexts, so the
        // last two share. Spec writes this as Min(i / NumC8x8, 2), and
        // NumC8x8 is 1 for 4:2:0 and 2 for 4:2:2.
        BlockCat::ChromaDc => i.min(2),
        BlockCat::TallChromaDc => (i / 2).min(2),
        _ => i,
    }
}

/// `ctxIdxInc` for `last_significant_coeff_flag` at scan position `i`.
#[inline(always)]
fn last_inc(cat: BlockCat, i: usize) -> usize {
    match cat {
        BlockCat::Luma8x8 => LAST_8X8[i] as usize,
        BlockCat::ChromaDc => i.min(2),
        BlockCat::TallChromaDc => (i / 2).min(2),
        _ => i,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CATS: [BlockCat; 6] = [
        BlockCat::Intra16x16Dc,
        BlockCat::Intra16x16Ac,
        BlockCat::Luma4x4,
        BlockCat::ChromaDc,
        BlockCat::ChromaAc,
        BlockCat::Luma8x8,
    ];

    /// A scan order is a permutation. Anything else silently drops or
    /// duplicates coefficients, which is the kind of bug that produces a
    /// picture that looks almost right.
    #[test]
    fn the_scan_orders_are_permutations() {
        let mut seen = [false; 16];
        for &pos in &ZIGZAG_4X4 {
            assert!(!seen[pos], "position {pos} appears twice");
            seen[pos] = true;
        }
        assert!(seen.iter().all(|&s| s));

        let mut seen = [false; 64];
        for &pos in &ZIGZAG_8X8 {
            assert!(!seen[pos], "position {pos} appears twice");
            seen[pos] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    /// The scan must run low to high frequency, or the trailing-zero
    /// assumption the significance map is built on does not hold. Frequency
    /// here is the sum of the row and column indices.
    #[test]
    fn the_scan_orders_run_from_low_to_high_frequency() {
        for (scan, side) in [(&ZIGZAG_4X4[..], 4), (&ZIGZAG_8X8[..], 8)] {
            assert_eq!(scan[0], 0, "the scan must open at DC");
            assert_eq!(*scan.last().unwrap(), side * side - 1);
            // Adjacent scan positions never jump more than one diagonal.
            for pair in scan.windows(2) {
                let diagonal = |p: usize| p / side + p % side;
                let step = diagonal(pair[1]) as i32 - diagonal(pair[0]) as i32;
                assert!(step.abs() <= 1, "{:?} is not a zig-zag step", pair);
            }
        }
    }

    #[test]
    fn every_category_has_a_coefficient_count_matching_its_shape() {
        assert_eq!(BlockCat::Intra16x16Dc.max_coeffs(), 16);
        assert_eq!(BlockCat::Luma4x4.max_coeffs(), 16);
        assert_eq!(BlockCat::Luma8x8.max_coeffs(), 64);
        assert_eq!(BlockCat::ChromaDc.max_coeffs(), 4);
        // The AC categories are one short, because their DC went elsewhere.
        assert_eq!(BlockCat::Intra16x16Ac.max_coeffs(), 15);
        assert_eq!(BlockCat::ChromaAc.max_coeffs(), 15);
        for cat in CATS {
            assert_eq!(cat.is_ac(), cat.max_coeffs() == 15);
        }
    }

    #[test]
    fn only_the_eight_by_eight_category_omits_the_coded_block_flag() {
        for cat in CATS {
            assert_eq!(cat.has_coded_block_flag(), cat != BlockCat::Luma8x8);
        }
    }

    /// Every context index any category can produce must land inside the 460
    /// contexts the engine allocates. An index off the end of a bank reads
    /// another syntax element's adapted state, which decodes into plausible
    /// garbage rather than failing.
    #[test]
    fn every_context_index_stays_within_the_context_bank() {
        use super::super::cabac::NUM_CONTEXTS;

        for cat in CATS {
            let max = cat.max_coeffs();
            if cat.has_coded_block_flag() {
                for inc in 0..4 {
                    assert!(cat.coded_block_flag_base() + inc < NUM_CONTEXTS);
                }
            }
            for (i, field) in (0..max - 1).flat_map(|i| [(i, false), (i, true)]) {
                assert!(
                    cat.significant_base(field) + sig_inc(cat, field, i) < NUM_CONTEXTS,
                    "{cat:?} significance at {i}"
                );
                assert!(
                    cat.last_significant_base(field) + last_inc(cat, i) < NUM_CONTEXTS,
                    "{cat:?} last-significance at {i}"
                );
            }
            // The level bank spans ten contexts: one of five for the first
            // bin, one of five for the rest.
            for inc in 0..10 {
                assert!(cat.level_base() + inc < NUM_CONTEXTS, "{cat:?} level {inc}");
            }
        }
    }

    /// The banks must not overlap either, or two syntax elements adapt the
    /// same state and neither converges.
    #[test]
    fn the_context_banks_of_different_categories_are_disjoint() {
        let mut used: Vec<(usize, String)> = Vec::new();
        for (cat, field) in CATS.into_iter().flat_map(|cat| [(cat, false), (cat, true)]) {
            for i in 0..cat.max_coeffs() - 1 {
                used.push((
                    cat.significant_base(field) + sig_inc(cat, field, i),
                    format!("{cat:?} significance, field: {field}"),
                ));
                used.push((
                    cat.last_significant_base(field) + last_inc(cat, i),
                    format!("{cat:?} last-significance, field: {field}"),
                ));
            }
        }
        used.sort();
        used.dedup();
        // Any index claimed by two different elements is a collision.
        for pair in used.windows(2) {
            assert_ne!(
                pair[0].0, pair[1].0,
                "{} and {} share a context",
                pair[0].1, pair[1].1
            );
        }
    }

    /// Table 9-43 is transcribed, so check the properties the spec gives it
    /// rather than re-listing the values.
    #[test]
    fn the_eight_by_eight_significance_tables_have_the_right_shape() {
        for table in [&SIG_8X8, &SIG_8X8_FIELD] {
            assert_eq!(*table.iter().max().unwrap(), 14);
            assert_eq!(table[0], 0);
            // Fifteen contexts, all of them used.
            let used: std::collections::BTreeSet<_> = table.iter().collect();
            assert_eq!(used.len(), 15);
        }
        // The one for fields at the places where it turns.
        for (at, inc) in [(8, 5), (13, 8), (16, 6), (44, 8), (45, 13), (57, 10), (58, 14)] {
            assert_eq!(SIG_8X8_FIELD[at], inc, "position {at}");
        }

        // The last-significance table is monotonic and uses nine contexts.
        assert!(LAST_8X8.windows(2).all(|w| w[1] >= w[0]));
        assert_eq!(*LAST_8X8.iter().max().unwrap(), 8);
        let used: std::collections::BTreeSet<_> = LAST_8X8.iter().collect();
        assert_eq!(used.len(), 9);
    }

    /// Chroma DC has four coefficients but only three contexts, and the 4x4
    /// categories index by scan position directly.
    #[test]
    fn context_increments_saturate_only_for_chroma_dc() {
        assert_eq!(
            (0..3)
                .map(|i| sig_inc(BlockCat::ChromaDc, false, i))
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        for i in 0..15 {
            assert_eq!(sig_inc(BlockCat::Luma4x4, i % 2 == 1, i), i);
            assert_eq!(last_inc(BlockCat::Intra16x16Ac, i), i);
        }
    }

    /// The scans of field blocks go down the columns rather than along
    /// diagonals. Checked against figure 8-9 at a few places, and for having
    /// every position once.
    #[test]
    fn field_scans_go_down_first_and_cover_the_block() {
        assert_eq!(FIELD_SCAN_4X4[..6], [0, 4, 1, 8, 12, 5]);
        assert_eq!(FIELD_SCAN_8X8[..9], [0, 8, 16, 1, 9, 24, 32, 17, 2]);
        assert_eq!(FIELD_SCAN_8X8[58..], [23, 31, 39, 47, 55, 63]);
        let mut small = FIELD_SCAN_4X4;
        small.sort_unstable();
        assert!(small.iter().copied().eq(0..16));
        let mut large = FIELD_SCAN_8X8;
        large.sort_unstable();
        assert!(large.iter().copied().eq(0..64));
        // Within a column every scan goes down.
        for (width, scan) in [(4, &FIELD_SCAN_4X4[..]), (8, &FIELD_SCAN_8X8[..])] {
            for column in 0..width {
                let rows: Vec<_> = scan.iter().filter(|&&at| at % width == column).collect();
                assert!(rows.is_sorted(), "column {column} of {width}");
            }
        }
    }

    /// Garbage input must terminate and stay inside the block, not spin or
    /// index past `out`. A damaged stream is a normal event on an RTSP feed,
    /// so this is a real path rather than a hypothetical one.
    #[test]
    fn garbage_input_terminates_within_the_block() {
        for cat in CATS {
            for fill in [0x00u8, 0x55, 0xff] {
                let data = [fill; 4];
                let mut d = ArithDecoder::new(&data).expect("init");
                let mut contexts =
                    ContextState::new(super::super::cabac::ContextVariant::Intra, 26);
                let mut out = vec![0; cat.max_coeffs()];
                decode_coefficients(&mut d, &mut contexts, cat, &mut out);
                // Levels are bounded by the binarisation, not by the input: a
                // wild value would mean the Exp-Golomb escape ran away. The
                // decoder asserts that itself, before it stores 16 bits.
                assert!(out.iter().any(|&level| level != 0), "{cat:?} decoded nothing");
            }
        }
    }
}
