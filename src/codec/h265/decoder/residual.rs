//! The levels of a transform block, parsed and scaled.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.8.11 and 7.4.9.11
//! (`residual_coding()`), 9.3.3.11 (`coeff_abs_level_remaining`) and
//! 9.3.4.2.3 to 9.3.4.2.7 (context increments).
//!
//! Each level is scaled (8.6.3) as soon as it is known, so a block is gone
//! through once, and only where it has coefficients.

use super::contexts::{Contexts, Extended};
use super::sample::Coefficient;
use super::scaling::Scaling;
use super::scan::{DIAGONAL, SCAN_1X1, SCAN_2X2, SCAN_4X4, SCAN_8X8};
use crate::codec::h264::cabac::{ArithDecoder, Context};

/// One transform block with coefficients.
pub struct CodedBlock<'a> {
    pub log2_size: u32,
    /// `cIdx` is 0.
    pub luma: bool,
    /// `scanIdx`.
    pub scan_idx: usize,
    pub scaling: Scaling<'a>,
    /// `sign_data_hiding_enabled_flag`, in a coding unit where
    /// `signHidden` may be 1.
    pub hide_signs: bool,
}

/// How the range extension codes the block, in pictures that use its tools.
pub struct Extension<'a> {
    pub state: &'a mut Extended,
    /// Every `sig_coeff_flag` has the same context:
    /// `transform_skip_context_enabled_flag`, in a block without a transform.
    pub one_context: bool,
    /// `sbType`, with `persistent_rice_adaptation_enabled_flag`.
    pub statistics: Option<usize>,
    /// `cabac_bypass_alignment_enabled_flag`.
    pub align: bool,
    /// `log2TransformRange`, with `extended_precision_processing_flag`.
    pub range: Option<u32>,
}

/// The largest Rice parameter. No coefficient of 22 bits needs as much, but
/// damaged data can raise it on and on.
const MAX_RICE: u32 = 24;

/// `ctxInc` of `sig_coeff_flag` in a 4x4 block, by `scanIdx` and place in
/// the scan: table 9-50.
static SIG_CTX_4X4: [[u8; 16]; 3] = {
    // The table ends at 14; a coefficient at 15 can only be the last one,
    // which has no flag.
    const CTX_IDX_MAP: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];
    let mut out = [[0; 16]; 3];
    let mut i = 0;
    while i < 48 {
        let [x, y] = SCAN_4X4[i / 16].at[i % 16];
        out[i / 16][i % 16] = CTX_IDX_MAP[(y as usize) << 2 | x as usize];
        i += 1;
    }
    out
};

/// `sigCtx` in a sub-block of a larger block before it is modified for the
/// block (equations 9-45 to 9-48), by `prevCsbf`, `scanIdx` and place in
/// the scan.
static SIG_CTX_BY_NEIGHBOURS: [[[u8; 16]; 3]; 4] = {
    let mut out = [[[0; 16]; 3]; 4];
    let mut i = 0;
    while i < 4 * 48 {
        let (prev_csbf, scan_idx, n) = (i / 48, i / 16 % 3, i % 16);
        let [x, y] = SCAN_4X4[scan_idx].at[n];
        out[prev_csbf][scan_idx][n] = match (prev_csbf, x, y) {
            (0, 0, 0) | (1, _, 0) | (2, 0, _) | (3, _, _) => 2,
            (0, _, _) if x + y < 3 => 1,
            (1, _, 1) | (2, 1, _) => 1,
            _ => 0,
        };
        i += 1;
    }
    out
};

/// `last_sig_coeff_x_prefix` or `last_sig_coeff_y_prefix`: truncated unary
/// (9.3.3.2) with the contexts of 9.3.4.2.3.
#[inline]
fn last_prefix(
    cabac: &mut ArithDecoder,
    contexts: &mut [Context; 18],
    log2_size: u32,
    luma: bool,
) -> u32 {
    let (offset, shift) = if luma {
        (3 * (log2_size - 2) + ((log2_size - 1) >> 2), (log2_size + 1) >> 2)
    } else {
        (15, log2_size - 2)
    };
    let c_max = 2 * log2_size - 1;
    let mut prefix = 0;
    while prefix < c_max
        && cabac.decode_decision(&mut contexts[((prefix >> shift) + offset) as usize]) != 0
    {
        prefix += 1;
    }
    prefix
}

/// `LastSignificantCoeffX` or `LastSignificantCoeffY` from its prefix, and
/// the suffix when there is one (equations 7-74 to 7-77).
#[inline]
fn last_position(cabac: &mut ArithDecoder, prefix: u32) -> usize {
    if prefix <= 3 {
        return prefix as usize;
    }
    let bits = (prefix >> 1) - 1;
    (((2 + (prefix & 1)) << bits) + cabac.decode_fixed_bypass(bits as usize)) as usize
}

/// `coeff_abs_level_remaining` (9.3.3.11). A damaged stream can give a
/// value of up to 27 bits.
#[inline]
fn level_remaining(cabac: &mut ArithDecoder, rice: u32) -> u32 {
    let mut prefix = 0;
    while prefix < 4 && cabac.decode_bypass() != 0 {
        prefix += 1;
    }
    if prefix < 4 {
        (prefix << rice) + cabac.decode_fixed_bypass(rice as usize)
    } else {
        (4 << rice) + cabac.decode_exp_golomb_bypass(rice + 1)
    }
}

/// The same with `extended_precision_processing_flag`: the second part is a
/// limited code (9.3.3.4), for coefficients of up to `range` bits.
fn limited_level_remaining(cabac: &mut ArithDecoder, rice: u32, range: u32) -> u32 {
    let mut prefix = 0;
    while prefix < 4 && cabac.decode_bypass() != 0 {
        prefix += 1;
    }
    if prefix < 4 {
        return (prefix << rice) + cabac.decode_fixed_bypass(rice as usize);
    }
    let rice_param = rice + 1;
    let longest = 28 - range;
    let mut extension = 0;
    while extension < longest && cabac.decode_bypass() != 0 {
        extension += 1;
    }
    let length = if extension == longest { range } else { extension + rice_param };
    let value = (4u64 << rice)
        + (((1 << extension) - 1) << rice_param)
        + u64::from(cabac.decode_fixed_bypass(length as usize));
    // More is damaged.
    value.min(1 << 26) as u32
}

/// Parses `residual_coding()` from `last_sig_coeff_x_prefix` on, and puts
/// the scaled coefficients into `coefficients`, row by row, which has to
/// hold zeros. Returns how many columns and rows of it hold them all.
pub fn residual_coding<C: Coefficient>(
    cabac: &mut ArithDecoder,
    contexts: &mut Contexts,
    block: &CodedBlock,
    coefficients: &mut [C],
) -> (usize, usize) {
    coding(cabac, contexts, block, None, coefficients)
}

/// The same in a picture that uses tools of the range extension.
pub fn extended_residual_coding<C: Coefficient>(
    cabac: &mut ArithDecoder,
    contexts: &mut Contexts,
    block: &CodedBlock,
    extension: Extension,
    coefficients: &mut [C],
) -> (usize, usize) {
    coding(cabac, contexts, block, Some(extension), coefficients)
}

/// Both of them. It is made part of each, so that the first has nothing left of
/// what the second does besides.
#[inline(always)]
fn coding<C: Coefficient>(
    cabac: &mut ArithDecoder,
    contexts: &mut Contexts,
    block: &CodedBlock,
    mut extension: Option<Extension>,
    coefficients: &mut [C],
) -> (usize, usize) {
    let CodedBlock { log2_size, luma, scan_idx, .. } = *block;
    let x_prefix = last_prefix(cabac, &mut contexts.last_sig_coeff_x_prefix, log2_size, luma);
    let y_prefix = last_prefix(cabac, &mut contexts.last_sig_coeff_y_prefix, log2_size, luma);
    let mut last_x = last_position(cabac, x_prefix);
    let mut last_y = last_position(cabac, y_prefix);
    if scan_idx == super::scan::VERTICAL {
        // The vertical scan codes the two the other way round (7.4.9.11).
        std::mem::swap(&mut last_x, &mut last_y);
    }

    let scan = &SCAN_4X4[scan_idx];
    let (sub_blocks, sub_block_position): (&[[u8; 2]], &[u8]) = match log2_size {
        2 => (&SCAN_1X1.at, &SCAN_1X1.position),
        3 => (&SCAN_2X2[scan_idx].at, &SCAN_2X2[scan_idx].position),
        4 => (&SCAN_4X4[scan_idx].at, &SCAN_4X4[scan_idx].position),
        _ => (&SCAN_8X8.at, &SCAN_8X8.position),
    };
    let last_sub_block =
        usize::from(sub_block_position[((last_y >> 2) << (log2_size - 2)) + (last_x >> 2)]);
    let last_scan_pos = usize::from(scan.position[(last_y & 3) * 4 + (last_x & 3)]);

    // `ctxInc` of the flags, apart from what depends on the sub-block.
    let csbf_contexts = if luma { 0 } else { 2 };
    let (sig_contexts, greater1_contexts, greater2_contexts) =
        if luma { (0, 0, 0) } else { (27, 16, 4) };
    let sig_offset = match (luma, log2_size) {
        (_, 2) => 0,
        (true, 3) => if scan_idx == DIAGONAL { 9 } else { 15 },
        (true, _) => 21,
        (false, 3) => 9,
        (false, _) => 12,
    };

    // `coded_sub_block_flag` as one bit per column, for each row of
    // sub-blocks and one more below.
    let mut coded_rows = [0u32; 9];
    // The state of `greater1Ctx` after the last flag of the sub-block
    // before: `lastGreater1Ctx`.
    let mut greater1_ctx = 1usize;
    let (mut columns, mut rows) = (0, 0);

    for i in (0..=last_sub_block).rev() {
        let [xs, ys] = sub_blocks[i].map(usize::from);
        let right = coded_rows[ys] >> (xs + 1) & 1;
        let below = coded_rows[ys + 1] >> xs & 1;

        // The scan positions with a coefficient, highest first.
        let mut places = [0u8; 16];
        let mut count = 0;
        let mut infer_dc = false;
        // Flags are coded for the positions below this one.
        let mut end = 16;
        if i == last_sub_block {
            places[0] = last_scan_pos as u8;
            count = 1;
            end = last_scan_pos;
        } else if i > 0 {
            let ctx = csbf_contexts + (right | below) as usize;
            if cabac.decode_decision(&mut contexts.coded_sub_block_flag[ctx]) == 0 {
                continue;
            }
            infer_dc = true;
        }
        coded_rows[ys] |= 1 << xs;

        let one_context = match &mut extension {
            Some(Extension { state, one_context: true, .. }) => {
                Some(&mut state.contexts.sig_coeff_flag[usize::from(!luma)])
            }
            _ => None,
        };
        if let Some(context) = one_context {
            for n in (0..end).rev() {
                let inferred = n == 0 && infer_dc && count == 0;
                if inferred || cabac.decode_decision(context) != 0 {
                    places[count] = n as u8;
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
        } else if end > 0 {
            let (offset, ctx_inc) = if log2_size == 2 {
                (sig_contexts, &SIG_CTX_4X4[scan_idx])
            } else {
                let later = if luma && i > 0 { 3 } else { 0 };
                let prev_csbf = (right | below << 1) as usize;
                (sig_contexts + sig_offset + later, &SIG_CTX_BY_NEIGHBOURS[prev_csbf][scan_idx])
            };
            let sig_coeff_flag = &mut contexts.sig_coeff_flag;
            for n in (1..end).rev() {
                let ctx = offset + usize::from(ctx_inc[n]);
                // Written whether there is a coefficient or not, and only
                // counted if there is: nobody can predict which.
                places[count & 15] = n as u8;
                count += usize::from(cabac.decode_decision(&mut sig_coeff_flag[ctx]));
            }
            // The first position, which is not coded when the sub-block is
            // known to have a coefficient and no other has shown up.
            let coded = if infer_dc && count == 0 {
                1
            } else {
                let ctx = if i == 0 { sig_contexts } else { offset + usize::from(ctx_inc[0]) };
                usize::from(cabac.decode_decision(&mut sig_coeff_flag[ctx]))
            };
            places[count & 15] = 0;
            count += coded;
            if count == 0 {
                continue;
            }
        }
        let places = &places[..count];

        // `baseLevel` of each coefficient.
        let mut levels = [1u32; 16];
        let ctx_set = if luma && i > 0 { 2 } else { 0 } + usize::from(greater1_ctx == 0);
        greater1_ctx = 1;
        // `lastGreater1ScanPos`, as an index into `places`.
        let mut first_greater1 = usize::MAX;
        for (k, level) in levels[..count.min(8)].iter_mut().enumerate() {
            let ctx = greater1_contexts + ctx_set * 4 + greater1_ctx.min(3);
            let context = &mut contexts.coeff_abs_level_greater1_flag[ctx];
            if cabac.decode_decision(context) != 0 {
                *level = 2;
                greater1_ctx = 0;
                first_greater1 = first_greater1.min(k);
            } else if greater1_ctx > 0 {
                greater1_ctx += 1;
            }
        }
        if let Some(level) = levels.get_mut(first_greater1) {
            let context =
                &mut contexts.coeff_abs_level_greater2_flag[greater2_contexts + ctx_set];
            *level += u32::from(cabac.decode_decision(context));
        }

        if let Some(Extension { align: true, .. }) = extension {
            // `escapeDataPresent`: whether any level goes on below.
            let goes_on = |(k, &level): (usize, &u32)| level == if k == first_greater1 { 3 } else { 2 };
            if count > 8 || levels[..count].iter().enumerate().any(goes_on) {
                cabac.align_bypass();
            }
        }

        let sign_hidden = block.hide_signs && places[0] - places[count - 1] > 3;
        let sign_count = count - usize::from(sign_hidden);
        // The first sign in the top bit.
        let mut signs = (cabac.decode_fixed_bypass(sign_count) << 16) << (16 - sign_count);

        let mut rice = 0;
        // `StatCoeff` where it counts, until the first level that goes on has
        // changed it.
        let mut statistics = None;
        let mut most_rice = 4;
        let mut range = None;
        if let Some(extension) = &mut extension {
            range = extension.range;
            if let Some(sb_type) = extension.statistics {
                let count = &mut extension.state.stat_coeff[sb_type];
                rice = u32::from(*count / 4);
                most_rice = MAX_RICE;
                statistics = Some(count);
            }
        }
        let mut sum_abs_level = 0;
        for (k, &n) in places.iter().enumerate() {
            let mut level = levels[k];
            let most = if k >= 8 {
                1
            } else if k == first_greater1 {
                3
            } else {
                2
            };
            if level == most {
                let remaining = match range {
                    Some(range) => limited_level_remaining(cabac, rice, range),
                    None => level_remaining(cabac, rice),
                };
                level += remaining;
                if let Some(count) = statistics.take() {
                    // (9-23), where `rice` is still what it started as.
                    if remaining >= 3 << rice {
                        *count = (*count + 1).min(4 * MAX_RICE as u8);
                    } else if 2 * remaining < 1 << rice && *count > 0 {
                        *count -= 1;
                    }
                }
                if level > 3 << rice {
                    rice = (rice + 1).min(most_rice);
                }
            }
            sum_abs_level += level;
            // A hidden sign is left at 0 here, and the parity of the sum
            // says what it is.
            let mut negative = signs >> 31;
            signs <<= 1;
            if sign_hidden && k == count - 1 {
                negative = sum_abs_level & 1;
            }
            let level = if negative != 0 { -(level as i32) } else { level as i32 };

            let [xp, yp] = scan.at[usize::from(n)].map(usize::from);
            let (x, y) = (xs * 4 + xp, ys * 4 + yp);
            let at = (y << log2_size) + x;
            coefficients[at] = block.scaling.apply(level, at);
            columns = columns.max(x + 1);
            rows = rows.max(y + 1);
        }
    }
    (columns, rows)
}

#[cfg(test)]
mod tests {
    use super::super::noise::Noise;
    use super::super::slice_writer::{some_levels, write_residual, CabacWriter, Coding};
    use super::*;

    /// Many blocks in a row with the same contexts, written coefficient by
    /// coefficient as the clauses have it, come back as they were.
    #[test]
    fn blocks_come_back_as_they_were_written() {
        for round in 0..150 {
            blocks_come_back::<i16>(round, &mut |_, _| Coding::default(), 15);
        }
    }

    /// The same with any mix of what the range extension does to the code of
    /// a block.
    #[test]
    fn extended_blocks_come_back_as_they_were_written() {
        for round in 0..150 {
            let mut noise = Noise::new(1000 + round);
            let mut flag = || noise.between(0, 1) == 1;
            let (persistent, align, limited) = (flag(), flag(), flag());
            let range = noise.between(15, 22) as u32;
            let mut some = |noise: &mut Noise, c_idx: usize| {
                let no_transform = noise.between(0, 1) == 1;
                Coding {
                    one_context: no_transform && noise.between(0, 1) == 1,
                    sb_type: persistent.then_some(2 * usize::from(c_idx == 0) + usize::from(no_transform)),
                    align,
                    range: limited.then_some(range),
                    ..Coding::default()
                }
            };
            if limited {
                blocks_come_back::<i32>(round, &mut some, range);
            } else {
                blocks_come_back::<i16>(round, &mut some, 15);
            }
        }
    }

    /// `more` gives the rest of how a block of a component is coded.
    fn blocks_come_back<C: Coefficient>(
        round: u64,
        more: &mut dyn FnMut(&mut Noise, usize) -> Coding,
        range: u32,
    ) {
        let mut noise = Noise::new(20 + round);
        let (init_type, qp) = (noise.between(0, 2) as usize, noise.between(0, 51));
        let start = (Contexts::new(init_type, qp), Extended::new(init_type, qp));
        let mut writer = CabacWriter::new();
        let (mut contexts, mut extended) = start.clone();
        let mut blocks = Vec::new();
        for _ in 0..20 {
            let log2_size = noise.between(2, 5) as usize;
            let c_idx = noise.between(0, 2) as usize;
            let coding = Coding {
                log2_size,
                c_idx,
                scan_idx: if log2_size < 4 { noise.between(0, 2) as usize } else { DIAGONAL },
                hide_signs: noise.between(0, 1) == 1,
                ..more(&mut noise, c_idx)
            };
            let mut levels = some_levels(&mut noise, log2_size, (1 << range) - 1);
            write_residual(&mut writer, &mut contexts, &mut extended, &mut levels, &coding);
            blocks.push((coding, levels));
        }
        writer.terminate(true);
        let data = writer.bytes();

        let mut cabac = ArithDecoder::new(&data).unwrap();
        let (mut contexts, mut extended) = start;
        for (i, (coding, levels)) in blocks.iter().enumerate() {
            let block = CodedBlock {
                log2_size: coding.log2_size as u32,
                luma: coding.c_idx == 0,
                scan_idx: coding.scan_idx,
                scaling: Scaling::BYPASS,
                hide_signs: coding.hide_signs,
            };
            let what = format!("round {round}, block {i}: {coding:?}");
            // Any block can be read with the extension, but it takes one to read
            // what has it.
            let plain = !coding.one_context && coding.sb_type.is_none() && !coding.align && coding.range.is_none();
            let mut found = vec![C::default(); levels.len()];
            let extent = if plain && i % 2 == 0 {
                residual_coding(&mut cabac, &mut contexts, &block, &mut found)
            } else {
                let extension = Extension {
                    state: &mut extended,
                    one_context: coding.one_context,
                    statistics: coding.sb_type,
                    align: coding.align,
                    range: coding.range,
                };
                extended_residual_coding(&mut cabac, &mut contexts, &block, extension, &mut found)
            };
            assert!(levels.iter().zip(&found).all(|(&a, &b)| a == b.to_i32()), "{what}");
            let filled = |k: &usize| levels[*k] != 0;
            let size = 1 << coding.log2_size;
            let columns = (0..levels.len()).filter(filled).map(|k| k % size + 1).max();
            let rows = (0..levels.len()).filter(filled).map(|k| k / size + 1).max();
            assert_eq!((Some(extent.0), Some(extent.1)), (columns, rows), "{what}");
        }
        assert_eq!(cabac.decode_terminate(), 1);
        assert_eq!(cabac.bits_read().div_ceil(8), data.len());
    }
}
