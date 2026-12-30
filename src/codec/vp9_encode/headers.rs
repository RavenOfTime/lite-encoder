//! Writing frame headers: the uncompressed one (spec 6.2), and the compressed
//! one with the probabilities that are worth changing (6.3).

use std::sync::LazyLock;

use super::bits::{BitWriter, BoolWriter};
use super::places::{self, Uses};
use crate::codec::vp9::header::{
    compound_allowed, inv_remap_prob, CompressedHeader, FrameHeader, ReferenceMode, ALLOW_32X32, TX_MODE_SELECT,
};
use crate::codec::vp9::parse::pareto_probs;
use crate::codec::vp9::probs::ProbContext;
use crate::codec::vp9::tables::{
    LITERAL_TO_TYPE, SEGMENTATION_FEATURE_BITS, SEGMENTATION_FEATURE_SIGNED, SWITCHABLE, TX_MODE_TO_BIGGEST_TX_SIZE,
};

/// Prices count in this many parts of a bit.
pub(super) const BIT: u32 = 256;

/// What it costs to say something that is so likely, in parts of 256; the
/// place 0 stands for a certainty that never is one.
pub(super) fn costs() -> &'static [u16; 257] {
    static COSTS: LazyLock<[u16; 257]> = LazyLock::new(|| {
        std::array::from_fn(|p| (-(p.max(1) as f64 / 256.0).log2() * f64::from(BIT)).round() as u16)
    });
    &COSTS
}

/// What it costs to say `value` when `false` is so likely.
#[inline(always)]
pub(super) fn cost(value: bool, probability: u8) -> u32 {
    let likely = usize::from(probability);
    costs()[if value { 256 - likely } else { likely }].into()
}

/// The smallest and the largest number of tile columns as powers of two, for a
/// picture of so many columns of superblocks (6.2.14).
pub(super) fn tile_column_limits(sb_cols: usize) -> (u8, u8) {
    let least = (0..).find(|&log2| 64 << log2 >= sb_cols).unwrap_or(0);
    let most = (1..).find(|&log2| sb_cols >> log2 < 4).unwrap_or(1) - 1;
    (least, most.max(least))
}

/// The uncompressed header. The reference pictures of `header` all have its
/// size.
pub(super) fn uncompressed(header: &FrameHeader) -> Vec<u8> {
    let mut w = BitWriter::default();
    // frame_marker, profile 0, show_existing_frame.
    w.put(2, 2);
    w.put(0, 3);
    w.flag(!header.key_frame);
    w.flag(header.show_frame);
    w.flag(header.error_resilient_mode);
    let sync_code = |w: &mut BitWriter| w.put(0x49_8342, 24);
    let size = |w: &mut BitWriter| {
        w.put(header.width - 1, 16);
        w.put(header.height - 1, 16);
    };
    let render_size = |w: &mut BitWriter| {
        let differs = (header.render_width, header.render_height) != (header.width, header.height);
        w.flag(differs);
        if differs {
            w.put(header.render_width - 1, 16);
            w.put(header.render_height - 1, 16);
        }
    };
    if header.key_frame {
        sync_code(&mut w);
        w.put(header.color_space.into(), 3);
        w.flag(header.color_range);
        size(&mut w);
        render_size(&mut w);
    } else {
        if !header.show_frame {
            w.flag(header.intra_only);
        }
        if !header.error_resilient_mode {
            w.put(header.reset_frame_context.into(), 2);
        }
        if header.intra_only {
            sync_code(&mut w);
        }
        w.put(header.refresh_frame_flags.into(), 8);
        if header.intra_only {
            size(&mut w);
            render_size(&mut w);
        } else {
            for (i, &slot) in header.ref_frame_idx.iter().enumerate() {
                w.put(slot.into(), 3);
                w.flag(header.ref_frame_sign_bias[1 + i]);
            }
            // As large as the first of them.
            w.flag(true);
            render_size(&mut w);
            w.flag(header.allow_high_precision_mv);
            w.flag(header.interpolation_filter == SWITCHABLE);
            if let Some(code) = LITERAL_TO_TYPE.iter().position(|&filter| filter == header.interpolation_filter) {
                w.put(code as u32, 2);
            }
        }
    }
    if !header.error_resilient_mode {
        w.flag(header.refresh_frame_context);
        w.flag(header.frame_parallel_decoding_mode);
    }
    w.put(header.coded_frame_context_idx.into(), 2);

    // loop_filter_params( ).
    let filter = &header.loop_filter;
    w.put(filter.level.into(), 6);
    w.put(filter.sharpness.into(), 3);
    w.flag(filter.delta_enabled);
    if filter.delta_enabled {
        w.flag(filter.delta_update);
        if filter.delta_update {
            for &delta in filter.ref_deltas.iter().chain(&filter.mode_deltas) {
                w.flag(true);
                w.signed(delta.into(), 6);
            }
        }
    }

    // quantization_params( ).
    w.put(header.base_q_idx.into(), 8);
    for delta in [header.delta_q_y_dc, header.delta_q_uv_dc, header.delta_q_uv_ac] {
        w.flag(delta != 0);
        if delta != 0 {
            w.signed(delta.into(), 4);
        }
    }

    // segmentation_params( ).
    let segmentation = &header.segmentation;
    w.flag(segmentation.enabled);
    if segmentation.enabled {
        w.flag(segmentation.update_map);
        if segmentation.update_map {
            let probability = |w: &mut BitWriter, value: u8| {
                w.flag(value != 255);
                if value != 255 {
                    w.put(value.into(), 8);
                }
            };
            segmentation.tree_probs.iter().for_each(|&value| probability(&mut w, value));
            w.flag(segmentation.temporal_update);
            if segmentation.temporal_update {
                segmentation.pred_probs.iter().for_each(|&value| probability(&mut w, value));
            }
        }
        w.flag(segmentation.update_data);
        if segmentation.update_data {
            w.flag(segmentation.abs_or_delta_update);
            for (enabled, data) in segmentation.feature_enabled.iter().zip(&segmentation.feature_data) {
                for feature in 0..4 {
                    w.flag(enabled[feature]);
                    if enabled[feature] {
                        let value = i32::from(data[feature]);
                        w.put(value.unsigned_abs(), SEGMENTATION_FEATURE_BITS[feature].into());
                        if SEGMENTATION_FEATURE_SIGNED[feature] {
                            w.flag(value < 0);
                        }
                    }
                }
            }
        }
    }

    // tile_info( ).
    let (least, most) = tile_column_limits(header.sb64_cols() as usize);
    for _ in least..header.tile_cols_log2 {
        w.flag(true);
    }
    if header.tile_cols_log2 < most {
        w.flag(false);
    }
    w.flag(header.tile_rows_log2 > 0);
    if header.tile_rows_log2 > 0 {
        w.flag(header.tile_rows_log2 > 1);
    }
    w.put(header.header_size_in_bytes.into(), 16);
    w.finish()
}

/// Puts frames of which only the last one is shown into one packet (annex B).
pub(super) fn packet(mut frames: Vec<Vec<u8>>) -> Vec<u8> {
    for frame in &mut frames {
        // The last byte of a frame must not look like the end of a superframe,
        // even if more follows: some take packets apart before they decode them.
        if frame.last().is_some_and(|last| last & 0xe0 == 0xc0) {
            frame.push(0);
        }
    }
    if frames.len() == 1 {
        return frames.remove(0);
    }
    let largest = frames.iter().map(Vec::len).max().unwrap_or(0);
    let bytes = (usize::BITS - largest.leading_zeros()).div_ceil(8).max(1) as usize;
    let marker = 0xc0 | (bytes as u8 - 1) << 3 | (frames.len() as u8 - 1);
    let mut data = frames.concat();
    data.push(marker);
    for frame in &frames {
        data.extend_from_slice(&frame.len().to_le_bytes()[..bytes]);
    }
    data.push(marker);
    data
}

/// A frame that only shows what is in a slot of the decoder.
pub(super) fn show_existing(slot: u8) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.put(2, 2);
    w.put(0, 2);
    w.flag(true);
    w.put(slot.into(), 3);
    w.finish()
}

/// For each probability from 1 on the number that turns it into each other one
/// (6.3.5). There is none for the one it already is.
fn remaps() -> &'static [[u8; 256]; 256] {
    static REMAPS: LazyLock<Box<[[u8; 256]; 256]>> = LazyLock::new(|| {
        let mut all = Box::new([[u8::MAX; 256]; 256]);
        for from in 1..=255u8 {
            // Backwards, so that the shorter code stays if two do the same.
            for delta in (0..254u8).rev() {
                all[usize::from(from)][usize::from(inv_remap_prob(delta.into(), from))] = delta;
            }
        }
        all
    });
    &REMAPS
}

/// How many bits encode_term_subexp takes for this number (6.3.4).
fn delta_bits(delta: u8) -> u32 {
    match delta {
        0..16 => 5,
        16..32 => 6,
        32..64 => 8,
        64..129 => 10,
        _ => 11,
    }
}

fn put_delta(w: &mut BoolWriter, delta: u8) {
    let delta = u32::from(delta);
    match delta {
        0..16 => w.literal(delta, 5),
        16..32 => w.literal(0b10 << 4 | (delta - 16), 6),
        32..64 => w.literal(0b110 << 5 | (delta - 32), 8),
        64..129 => w.literal(0b111 << 7 | (delta - 64), 10),
        _ => w.literal(0b111 << 8 | (delta + 1), 11),
    }
}

/// The probability of the bit that says whether a probability changes.
const CHANGES: u8 = 252;

/// What decisions cost that were made so often each way.
fn total(uses: [u32; 2], probability: u8) -> u64 {
    u64::from(uses[0]) * u64::from(cost(false, probability)) + u64::from(uses[1]) * u64::from(cost(true, probability))
}

/// The probability that such decisions cost least with, if it did not cost
/// anything to say so.
fn ideal(uses: [u32; 2]) -> u8 {
    let all = u64::from(uses[0]) + u64::from(uses[1]);
    ((u64::from(uses[0]) * 256 + all / 2) / all.max(1)).clamp(1, 255) as u8
}

/// The best probability instead of `old`, and what it saves with everything
/// counted in. `price` is what all decisions cost that depend on it.
fn better(old: u8, uses: [u32; 2], price: impl Fn(u8) -> u64) -> Option<(u8, u64)> {
    if uses == [0; 2] {
        return None;
    }
    let ideal = ideal(uses);
    let stays = price(old) + u64::from(cost(false, CHANGES));
    let remaps = &remaps()[usize::from(old)];
    let candidates = (old.min(ideal)..=old.max(ideal)).filter(|&new| new != old && remaps[usize::from(new)] != u8::MAX);
    let with = |new: u8| {
        price(new) + u64::from(cost(true, CHANGES) + delta_bits(remaps[usize::from(new)]) * BIT)
    };
    let (least, new) = candidates.map(|new| (with(new), new)).min()?;
    (least < stays).then(|| (new, stays - least))
}

/// Writes the header while it changes probabilities.
struct Updater<'a> {
    w: BoolWriter,
    uses: &'a Uses,
}

impl Updater<'_> {
    fn say(&mut self, probability: &mut u8, new: Option<u8>) {
        self.w.put(new.is_some(), CHANGES);
        if let Some(new) = new {
            put_delta(&mut self.w, remaps()[usize::from(*probability)][usize::from(new)]);
            *probability = new;
        }
    }

    /// Probabilities whose places follow each other.
    fn row(&mut self, probabilities: &mut [u8], place: usize) {
        for (i, probability) in probabilities.iter_mut().enumerate() {
            let uses = self.uses.get(place + i);
            let new = better(*probability, uses, |p| total(uses, p)).map(|(new, _)| new);
            self.say(probability, new);
        }
    }

    /// The same for motion vectors, which have a code of their own (6.3.17).
    fn vectors(&mut self, probabilities: &mut [u8], place: usize) {
        for (i, probability) in probabilities.iter_mut().enumerate() {
            let uses = self.uses.get(place + i);
            let new = ideal(uses) | 1;
            let stays = total(uses, *probability) + u64::from(cost(false, CHANGES));
            let changes = uses != [0; 2]
                && total(uses, new) + u64::from(cost(true, CHANGES) + 7 * BIT) < stays
                && new != *probability;
            self.w.put(changes, CHANGES);
            if changes {
                self.w.literal(u32::from(new >> 1), 7);
                *probability = new;
            }
        }
    }

    /// The coefficients of one transform size.
    fn coefficients(&mut self, contexts: &mut [[u8; 3]], first: usize) {
        let pareto = pareto_probs();
        let mut news = Vec::with_capacity(contexts.len());
        let mut saved = 0;
        for (i, probabilities) in contexts.iter().enumerate() {
            // The first band has three contexts only.
            if i % 36 >= 3 && i % 36 < 6 {
                news.push([None; 3]);
                continue;
            }
            let place = places::COEF + (first + i) * places::COEF_NODES;
            let tails: [[u32; 2]; 8] = std::array::from_fn(|node| self.uses.get(place + 3 + node));
            news.push(std::array::from_fn(|node| {
                let uses = self.uses.get(place + node);
                let price = |p: u8| {
                    let mut sum = total(uses, p);
                    if node == 2 {
                        let tails = tails.iter().zip(&pareto[usize::from(p)]);
                        sum += tails.map(|(&uses, &p)| total(uses, p)).sum::<u64>();
                    }
                    sum
                };
                let found = better(probabilities[node], uses, price);
                saved += found.map_or(0, |(_, saved)| saved);
                found.map(|(new, _)| new)
            }));
        }
        // Saying nothing about any saves these bits as well.
        let silence = u64::from(cost(false, CHANGES)) * (contexts.len() as u64 / 36 * 33 * 3);
        let pays = saved > silence;
        self.w.literal(pays.into(), 1);
        if !pays {
            return;
        }
        for (i, (probabilities, news)) in contexts.iter_mut().zip(news).enumerate() {
            if i % 36 >= 3 && i % 36 < 6 {
                continue;
            }
            for (probability, new) in probabilities.iter_mut().zip(news) {
                self.say(probability, new);
            }
        }
    }
}

/// The compressed header. `probs` are the probabilities that the frame begins
/// with, and become those that it is written with.
pub(super) fn compressed(
    header: &FrameHeader,
    says: CompressedHeader,
    probs: &mut ProbContext,
    uses: &Uses,
) -> Vec<u8> {
    let mut to = Updater { w: BoolWriter::new(), uses };
    let CompressedHeader { tx_mode, reference_mode } = says;
    if !header.lossless {
        to.w.literal(tx_mode.min(ALLOW_32X32).into(), 2);
        if tx_mode >= ALLOW_32X32 {
            to.w.literal((tx_mode == TX_MODE_SELECT).into(), 1);
        }
    }
    if tx_mode == TX_MODE_SELECT {
        for max_tx in 1..4 {
            for (ctx, probs) in probs.tx[max_tx].iter_mut().enumerate() {
                to.row(&mut probs[..max_tx], places::TX + (max_tx * 2 + ctx) * 3);
            }
        }
    }
    let largest = usize::from(TX_MODE_TO_BIGGEST_TX_SIZE[usize::from(tx_mode)]);
    for (tx_size, contexts) in probs.coef.iter_mut().enumerate().take(largest + 1) {
        let contexts = contexts.as_flattened_mut().as_flattened_mut().as_flattened_mut();
        to.coefficients(contexts, tx_size * places::COEF_CONTEXTS / 4);
    }
    to.row(&mut probs.skip, places::SKIP);
    if !header.frame_is_intra() {
        to.row(probs.inter_mode.as_flattened_mut(), places::INTER_MODE);
        if header.interpolation_filter == SWITCHABLE {
            to.row(probs.interp_filter.as_flattened_mut(), places::INTERP_FILTER);
        }
        to.row(&mut probs.is_inter, places::IS_INTER);
        if compound_allowed(header.ref_frame_sign_bias) {
            to.w.literal((reference_mode != ReferenceMode::Single).into(), 1);
            if reference_mode != ReferenceMode::Single {
                to.w.literal((reference_mode == ReferenceMode::Select).into(), 1);
            }
        }
        if reference_mode == ReferenceMode::Select {
            to.row(&mut probs.comp_mode, places::COMP_MODE);
        }
        if reference_mode != ReferenceMode::Compound {
            to.row(probs.single_ref.as_flattened_mut(), places::SINGLE_REF);
        }
        if reference_mode != ReferenceMode::Single {
            to.row(&mut probs.comp_ref, places::COMP_REF);
        }
        to.row(probs.y_mode.as_flattened_mut(), places::Y_MODE);
        to.row(probs.partition.as_flattened_mut(), places::PARTITION);
        to.vectors(&mut probs.mv_joint, places::MV_JOINT);
        for comp in 0..2 {
            to.vectors(&mut probs.mv_sign[comp..=comp], places::MV_SIGN + comp);
            to.vectors(&mut probs.mv_class[comp], places::MV_CLASS + comp * 10);
            to.vectors(&mut probs.mv_class0_bit[comp..=comp], places::MV_CLASS0_BIT + comp);
            to.vectors(&mut probs.mv_bits[comp], places::MV_BITS + comp * 10);
        }
        for comp in 0..2 {
            to.vectors(probs.mv_class0_fr[comp].as_flattened_mut(), places::MV_CLASS0_FR + comp * 6);
            to.vectors(&mut probs.mv_fr[comp], places::MV_FR + comp * 3);
        }
        if header.allow_high_precision_mv {
            for comp in 0..2 {
                to.vectors(&mut probs.mv_class0_hp[comp..=comp], places::MV_CLASS0_HP + comp);
                to.vectors(&mut probs.mv_hp[comp..=comp], places::MV_HP + comp);
            }
        }
    }
    to.w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vp9::header::{
        parse_compressed_header, parse_uncompressed_header, HeaderOutcome, HeaderState, LoopFilter, Segmentation,
    };

    fn header() -> FrameHeader {
        FrameHeader {
            profile: 0,
            key_frame: true,
            show_frame: true,
            error_resilient_mode: false,
            intra_only: false,
            reset_frame_context: 0,
            bit_depth: 8,
            color_space: 2,
            color_range: false,
            subsampling_x: true,
            subsampling_y: true,
            refresh_frame_flags: 0xff,
            ref_frame_idx: [0; 3],
            ref_frame_sign_bias: [false; 4],
            allow_high_precision_mv: false,
            interpolation_filter: 0,
            width: 1919,
            height: 1081,
            render_width: 1919,
            render_height: 1081,
            refresh_frame_context: true,
            frame_parallel_decoding_mode: false,
            frame_context_idx: 0,
            coded_frame_context_idx: 0,
            loop_filter: LoopFilter { level: 33, sharpness: 2, ..LoopFilter::default() },
            base_q_idx: 97,
            delta_q_y_dc: 0,
            delta_q_uv_dc: -3,
            delta_q_uv_ac: 0,
            lossless: false,
            segmentation: Segmentation::default(),
            tile_cols_log2: 1,
            tile_rows_log2: 0,
            header_size_in_bytes: 321,
            uncompressed_size: 0,
        }
    }

    fn read(mut header: FrameHeader) {
        let bytes = uncompressed(&header);
        header.uncompressed_size = bytes.len();
        let slots = [Some((header.width, header.height)); 8];
        let Ok(HeaderOutcome::Frame(got)) = parse_uncompressed_header(&bytes, &HeaderState::default(), &slots) else {
            panic!("not a frame");
        };
        assert_eq!(format!("{got:?}"), format!("{header:?}"));
    }

    #[test]
    fn the_decoder_reads_the_same_header() {
        read(header());
        let mut segmentation = Segmentation {
            enabled: true,
            update_map: true,
            tree_probs: [9, 255, 3, 4, 5, 6, 7],
            pred_probs: [255; 3],
            update_data: true,
            ..Segmentation::default()
        };
        segmentation.feature_enabled[3][0] = true;
        segmentation.feature_data[3][0] = -45;
        read(FrameHeader { segmentation, tile_cols_log2: 2, tile_rows_log2: 1, ..header() });
        for interpolation_filter in 0..=4 {
            read(FrameHeader {
                key_frame: false,
                show_frame: interpolation_filter % 2 == 0,
                refresh_frame_flags: 0b0100_0010,
                ref_frame_idx: [3, 7, 1],
                ref_frame_sign_bias: [false, false, true, true],
                allow_high_precision_mv: true,
                interpolation_filter,
                // What a decoder takes when nothing is said.
                color_space: 1,
                frame_context_idx: 2,
                coded_frame_context_idx: 2,
                tile_cols_log2: 0,
                ..header()
            });
        }
    }

    #[test]
    fn tile_columns_stay_within_what_the_width_allows() {
        assert_eq!(tile_column_limits(1), (0, 0));
        assert_eq!(tile_column_limits(8), (0, 1));
        assert_eq!(tile_column_limits(30), (0, 2));
        assert_eq!(tile_column_limits(65), (1, 4));
    }

    #[test]
    fn every_probability_can_become_any_other() {
        for from in 1..=255 {
            let missing: Vec<u8> = (1..=255).filter(|&to| remaps()[from][usize::from(to)] == u8::MAX).collect();
            assert!(missing.is_empty() || missing == [from as u8], "{from}: {missing:?}");
        }
    }

    /// Frequent decisions change their probabilities, and the decoder ends up
    /// with the same ones.
    #[test]
    fn changed_probabilities_arrive() {
        let mut uses = Uses::new();
        let mut state = 5u32;
        for place in 0..places::KF_PARTITION {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            for _ in 0..state >> 25 {
                uses.count(place, 0);
            }
            for _ in 0..state >> 17 & 127 {
                uses.count(place, 1);
            }
        }
        let modes = [ReferenceMode::Single, ReferenceMode::Compound, ReferenceMode::Select];
        for (key_frame, reference_mode) in [(true, modes[0]), (false, modes[0]), (false, modes[1]), (false, modes[2])] {
            for tx_mode in 0..=4 {
                let header = FrameHeader {
                    key_frame,
                    ref_frame_sign_bias: [false, false, false, true],
                    allow_high_precision_mv: true,
                    interpolation_filter: SWITCHABLE,
                    ..header()
                };
                let says = CompressedHeader { tx_mode, reference_mode };
                let (mut ours, mut theirs) = (ProbContext::default(), ProbContext::default());
                let bytes = compressed(&header, says, &mut ours, &uses);
                assert_ne!(ours, theirs);
                assert_eq!(parse_compressed_header(&bytes, &header, &mut theirs).ok(), Some(says));
                assert!(ours == theirs, "{key_frame} {says:?}");
            }
        }
    }
}
