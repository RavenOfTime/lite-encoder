//! Coding blocks as decisions for CABAC, spec 7.3.8.4 to 7.3.8.10 with the
//! binarizations of 9.3.3 and the contexts of table 9-46.

use super::bins::{at, Bins};
use super::block::{Block, Coded, Levels, Part, Parts, Residue, Type};
use super::levels::{self, Kind};
use super::plane::Mv;
use super::scan::Scan;

/// What the blocks of a slice may be, from the parameter sets and the slice
/// header.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rules {
    pub(super) log2_tree: u32,
    /// Whether the slice has inter blocks.
    pub(super) predicted: bool,
    /// How many pictures are in each list.
    pub(super) references: [u8; 2],
    pub(super) merge_candidates: u8,
    pub(super) uneven_parts: bool,
    pub(super) splits_transforms: bool,
    pub(super) second_as_predicted: bool,
    /// Whether there may be corrections from SAO.
    pub(super) offsets: bool,
}

/// What a block's syntax depends on besides itself.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Around {
    /// How many of the blocks to the left and above are skipped.
    pub(super) skipped: usize,
    /// `candModeList` for each luma mode, spec 8.4.2.
    pub(super) likely: [[u8; 3]; 4],
}

/// `split_cu_flag`: `deeper` of the blocks to the left and above are split
/// further than this one so far.
#[inline(always)]
pub(super) fn write_split<B: Bins>(bins: &mut B, deeper: usize, split: bool) {
    bins.bin(at::SPLIT_CU + deeper, split.into());
}

/// `coding_unit`, spec 7.3.8.5. `delta` is what the quantizer differs from the
/// one that would be taken anyway. It is written with the first levels, and is
/// then `None`.
pub(super) fn write_block<B: Bins>(
    bins: &mut B,
    rules: &Rules,
    block: &Block,
    around: &Around,
    levels: &Levels,
    delta: &mut Option<i32>,
) {
    write_head(bins, rules, block, around, levels);
    if block.kind == Type::Skip || block.raw {
        return;
    }
    let mut coded = true;
    if block.kind == Type::Inter {
        coded = !block.residue.is_empty();
        // A block that is merged as a whole and has no levels is a skipped one.
        let must = block.cut == Parts::Whole && matches!(block.parts[0].coded, Coded::Merged(_));
        debug_assert!(coded || !must);
        if !must {
            bins.bin(at::ROOT_CBF, coded.into());
        }
    }
    if coded {
        write_tree(bins, rules, block, levels, delta);
    }
}

/// All before the levels, or raw samples in place of all that would follow.
fn write_head<B: Bins>(bins: &mut B, rules: &Rules, block: &Block, around: &Around, levels: &Levels) {
    if rules.predicted {
        let skipped = block.kind == Type::Skip;
        bins.bin(at::SKIP + around.skipped, skipped.into());
        if skipped {
            if let Coded::Merged(candidate) = block.parts[0].coded {
                write_candidate(bins, rules, candidate);
            }
            return;
        }
        bins.bin(at::PRED_MODE, (block.kind == Type::Intra).into());
    }
    if block.kind == Type::Intra {
        if block.log2_size == 3 {
            bins.bin(at::PART_MODE, (block.cut == Parts::Whole).into());
            if block.cut == Parts::Whole {
                let samples = || [(0, 3), (1, 2), (2, 2)].map(|(component, size)| levels.of(component, block.place(), size));
                bins.raw(block.raw.then(samples));
            }
        }
        if !block.raw {
            write_modes(bins, block, around);
        }
    } else {
        write_cut(bins, rules, block);
        let (areas, count) = block.cut.areas(0, 0, block.size());
        let depth = rules.log2_tree - u32::from(block.log2_size);
        for (part, area) in block.parts.iter().zip(&areas[..count]) {
            write_part(bins, rules, part, depth as usize, area.width + area.height == 12);
        }
    }
}

/// How an intra block is predicted.
fn write_modes<B: Bins>(bins: &mut B, block: &Block, around: &Around) {
    let count = if block.cut == Parts::Quarters { 4 } else { 1 };
    let modes = || block.luma_modes[..count].iter().zip(&around.likely);
    for (mode, likely) in modes() {
        bins.bin(at::LIKELY_MODE, likely.contains(mode).into());
    }
    for (&mode, likely) in modes() {
        match likely.iter().position(|&other| other == mode) {
            Some(0) => bins.even(0, 1),
            Some(place) => bins.even(1 + place as u32, 2),
            None => {
                let below = likely.iter().filter(|&&other| other < mode).count();
                bins.even(u32::from(mode) - below as u32, 5);
            }
        }
    }
    write_chroma_choice(bins, block.chroma_choice);
}

/// What the luma mode of a block takes by itself.
pub(super) fn write_luma_mode<B: Bins>(bins: &mut B, mode: u8, likely: &[u8; 3]) {
    let place = likely.iter().position(|&other| other == mode);
    bins.bin(at::LIKELY_MODE, place.is_some().into());
    bins.even(0, match place {
        Some(0) => 1,
        Some(_) => 2,
        None => 5,
    });
}

/// `intra_chroma_pred_mode`.
pub(super) fn write_chroma_choice<B: Bins>(bins: &mut B, choice: u8) {
    bins.bin(at::CHROMA_MODE, (choice != 4).into());
    if choice != 4 {
        bins.even(choice.into(), 2);
    }
}

/// `part_mode` of an inter block, spec table 9-43.
fn write_cut<B: Bins>(bins: &mut B, rules: &Rules, block: &Block) {
    let cut = block.cut;
    bins.bin(at::PART_MODE, (cut == Parts::Whole).into());
    if cut == Parts::Whole {
        return;
    }
    let rows = matches!(cut, Parts::Rows | Parts::Upper | Parts::Lower);
    bins.bin(at::PART_MODE + 1, rows.into());
    if block.log2_size > 3 && rules.uneven_parts {
        let even = matches!(cut, Parts::Rows | Parts::Columns);
        bins.bin(at::PART_MODE + 3, even.into());
        if !even {
            bins.even(matches!(cut, Parts::Lower | Parts::Right).into(), 1);
        }
    }
}

/// `merge_idx`.
fn write_candidate<B: Bins>(bins: &mut B, rules: &Rules, candidate: u8) {
    let most = u32::from(rules.merge_candidates) - 1;
    if most > 0 {
        let candidate = u32::from(candidate);
        bins.bin(at::MERGE_IDX, (candidate > 0).into());
        if candidate > 0 {
            // As many ones as it is larger, and a 0 unless none is left.
            let ones = candidate - 1;
            let end = u32::from(candidate < most);
            bins.even(((1 << ones) - 1) << end, ones + end);
        }
    }
}

/// `prediction_unit`, spec 7.3.8.6. `small` blocks, of 8x4 or 4x8 samples, come
/// from only one picture.
pub(super) fn write_part<B: Bins>(bins: &mut B, rules: &Rules, part: &Part, depth: usize, small: bool) {
    match part.coded {
        Coded::Merged(candidate) => {
            bins.bin(at::MERGE_FLAG, 1);
            write_candidate(bins, rules, candidate);
        }
        Coded::Given { guesses, differences } => {
            bins.bin(at::MERGE_FLAG, 0);
            let motion = &part.motion;
            let double = motion.is_double();
            debug_assert!(!(small && double));
            if !small {
                bins.bin(at::INTER_PRED_IDC + depth, double.into());
            }
            if !double {
                bins.bin(at::INTER_PRED_IDC + 4, (motion.pictures[0] < 0).into());
            }
            for list in 0..2 {
                if motion.pictures[list] < 0 {
                    continue;
                }
                write_picture(bins, motion.pictures[list] as u32, rules.references[list]);
                if !(list == 1 && double && rules.second_as_predicted) {
                    write_difference(bins, differences[list]);
                }
                bins.bin(at::MVP_FLAG, guesses[list].into());
            }
        }
    }
}

/// `ref_idx_l0` or `ref_idx_l1`.
#[inline]
fn write_picture<B: Bins>(bins: &mut B, picture: u32, count: u8) {
    let most = u32::from(count) - 1;
    for i in 0..most.min(picture + 1) {
        let more = u32::from(picture > i);
        if i < 2 {
            bins.bin(at::REF_IDX + i as usize, more);
        } else {
            bins.even(more, 1);
        }
    }
}

/// `mvd_coding`, spec 7.3.8.9.
#[inline]
pub(super) fn write_difference<B: Bins>(bins: &mut B, difference: Mv) {
    let sides = [difference.x, difference.y];
    let sizes = sides.map(|side| u32::from(side.unsigned_abs()));
    for size in sizes {
        bins.bin(at::MVD_GREATER0, (size > 0).into());
    }
    for size in sizes {
        if size > 0 {
            bins.bin(at::MVD_GREATER1, (size > 1).into());
        }
    }
    for (side, size) in sides.into_iter().zip(sizes) {
        if size > 1 {
            write_exp_golomb(bins, size - 2, 1);
        }
        if size > 0 {
            bins.even((side < 0).into(), 1);
        }
    }
}

/// Spec 9.3.3.5: as many ones as the range is doubled, a zero, and the place
/// in the range.
fn write_exp_golomb<B: Bins>(bins: &mut B, value: u32, k: u32) {
    let doubled = ((value >> k) + 1).ilog2();
    bins.even((1 << (doubled + 1)) - 2, doubled + 1);
    bins.even(value - (((1 << doubled) - 1) << k), k + doubled);
}

/// `cu_qp_delta_abs` and `cu_qp_delta_sign_flag`.
fn write_delta<B: Bins>(bins: &mut B, delta: i32) {
    let size = delta.unsigned_abs();
    bins.bin(at::QP_DELTA, (size > 0).into());
    for i in 1..size.min(4) + 1 {
        bins.bin(at::QP_DELTA + 1, (size > i).into());
    }
    if size >= 5 {
        write_exp_golomb(bins, size - 5, 0);
    }
    if size > 0 {
        bins.even((delta < 0).into(), 1);
    }
}

/// Whether the transform tree of a block is split without saying so.
pub(super) fn must_split(rules: &Rules, block: &Block) -> bool {
    match block.kind {
        Type::Intra => block.log2_size == 6 || block.cut == Parts::Quarters,
        _ => block.log2_size == 6 || !rules.splits_transforms && block.cut != Parts::Whole,
    }
}

/// `split_transform_flag` and the flags of the chroma blocks, for a block with
/// levels: what it costs to have a transform tree at all.
pub(super) fn write_tree_head<B: Bins>(bins: &mut B, rules: &Rules, block: &Block) {
    let Residue { split, used } = block.residue;
    let log2_size = u32::from(block.log2_size);
    if must_split(rules, block) {
        debug_assert!(split);
    } else if block.kind != Type::Intra && rules.splits_transforms {
        bins.bin(at::SPLIT_TRANSFORM + 5 - log2_size as usize, split.into());
    } else {
        debug_assert!(!split);
    }
    for used in &used[1..] {
        bins.bin(at::CBF_CHROMA, (*used != 0).into());
    }
}

/// `transform_tree`, spec 7.3.8.8, which here has at most two levels.
fn write_tree<B: Bins>(bins: &mut B, rules: &Rules, block: &Block, levels: &Levels, delta: &mut Option<i32>) {
    write_tree_head(bins, rules, block);
    let Residue { split, used } = block.residue;
    let log2_size = u32::from(block.log2_size);
    let (x, y) = block.place();
    if !split {
        if block.kind == Type::Intra || used[1] | used[2] != 0 {
            bins.bin(at::CBF_LUMA + 1, used[0].into());
        } else {
            debug_assert!(used[0] != 0);
        }
        let (luma_scan, chroma_scan) = scans(block, 0);
        if used != [0; 3] {
            if let Some(delta) = delta.take() {
                write_delta(bins, delta);
            }
        }
        if used[0] != 0 {
            let kind = Kind { log2_size, luma: true, scan: luma_scan };
            levels::write(bins, levels.of(0, (x, y), log2_size), kind);
        }
        write_chroma(bins, used, 0, (x, y), log2_size - 1, chroma_scan, levels);
        return;
    }

    let log2_size = log2_size - 1;
    let size = 1usize << log2_size;
    for i in 0..4 {
        let place = (x + (i & 1) * size, y + (i >> 1) * size);
        let mine = used.map(|used| used >> i & 1 != 0);
        let mut chroma = used[1] | used[2] != 0;
        if log2_size > 2 {
            for component in 1..3 {
                if used[component] != 0 {
                    bins.bin(at::CBF_CHROMA + 1, mine[component].into());
                }
            }
            chroma = mine[1] || mine[2];
        }
        bins.bin(at::CBF_LUMA, mine[0].into());
        if mine[0] || chroma {
            if let Some(delta) = delta.take() {
                write_delta(bins, delta);
            }
        }
        let (luma_scan, chroma_scan) = scans(block, i);
        if mine[0] {
            let kind = Kind { log2_size, luma: true, scan: luma_scan };
            levels::write(bins, levels.of(0, place, log2_size), kind);
        }
        if log2_size > 2 {
            write_chroma(bins, used, i, place, log2_size - 1, chroma_scan, levels);
        } else if i == 3 {
            // Four blocks of luma share the smallest one of chroma.
            write_chroma(bins, used, 0, (x, y), 2, chroma_scan, levels);
        }
    }
}

/// The blocks of both chroma components, number `i` of the coding block.
fn write_chroma<B: Bins>(
    bins: &mut B,
    used: [u8; 3],
    i: usize,
    place: (usize, usize),
    log2_size: u32,
    scan: Scan,
    levels: &Levels,
) {
    for (component, used) in used.into_iter().enumerate().skip(1) {
        if used >> i & 1 != 0 {
            let kind = Kind { log2_size, luma: false, scan };
            levels::write(bins, levels.of(component, place, log2_size), kind);
        }
    }
}

/// The orders in which the levels of transform block `i` are coded, in luma and
/// in chroma.
pub(super) fn scans(block: &Block, i: usize) -> (Scan, Scan) {
    if block.kind != Type::Intra {
        return (Scan::Diagonal, Scan::Diagonal);
    }
    let split = u32::from(block.residue.split);
    let mode = block.luma_modes[if block.cut == Parts::Quarters { i } else { 0 }];
    let log2_size = u32::from(block.log2_size);
    // Chroma of a block of 8x8 samples stays in one piece.
    let chroma_size = (log2_size - split).max(3);
    (Scan::after(mode, log2_size - split, true), Scan::after(block.chroma_mode, chroma_size, false))
}

/// The flags and levels of both chroma components.
pub(super) fn write_chroma_only<B: Bins>(bins: &mut B, block: &Block, levels: &Levels) {
    let Residue { split, used } = block.residue;
    let (x, y) = block.place();
    // Chroma of a block of 8x8 samples stays in one piece.
    let split = split && block.log2_size > 3;
    let log2_size = u32::from(block.log2_size) - u32::from(split);
    let size = 1 << log2_size;
    let (_, scan) = scans(block, 0);
    for used in &used[1..] {
        bins.bin(at::CBF_CHROMA, (*used != 0).into());
        for i in (0..4).filter(|_| split && *used != 0) {
            bins.bin(at::CBF_CHROMA + 1, (used >> i & 1).into());
        }
    }
    for i in 0..if split { 4 } else { 1 } {
        write_chroma(bins, used, i, (x + i % 2 * size, y + i / 2 * size), log2_size - 1, scan, levels);
    }
}
