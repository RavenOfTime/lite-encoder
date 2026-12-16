//! Slice-header parsing and slice-data hand-off.
//!
//! `h264-reader` intentionally exposes a syntax reader, not its bit cursor.
//! CABAC starts after one-bits that pad the slice header to a byte boundary,
//! while CAVLC starts at the straight bit after the header, so a decoder
//! needs that cursor. `CountingBits` supplies it while still letting
//! `h264-reader` own every slice-header grammar detail.

use h264_reader::nal::pps::{PicParameterSet, PicScalingMatrix};
use h264_reader::nal::slice::{
    DecRefPicMarking, MemoryManagementControlOperation, ModificationOfPicNums, NumRefIdxActive,
    PicOrderCountLsb, PredWeightTable, RefPicListModifications, SliceFamily, SliceHeader,
    SliceHeaderError,
};
use h264_reader::nal::sps::{
    FrameMbsFlags, PicOrderCntType, ScalingList, SeqParameterSet, SeqScalingMatrix,
};
use h264_reader::nal::{Nal, NalHeader, RefNal, UnitType};
use h264_reader::rbsp::{self, BitRead, BitReaderError, Numeric, Primitive};
use h264_reader::Context;

use crate::Error;

use super::inter::{Weight, WeightTable};
use super::output::{output_delay, OutputDelay};
use super::picture::{Cropping, MmcoOp, RefListMod, RefMarking};
use super::poc::{OrderInfo, PocSyntax};
use super::recon::{ScalingListSyntax, ScalingLists};

/// Header details consumed by the macroblock layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceInfo {
    pub first_mb: usize,
    pub frame_num: u16,
    pub kind: SliceKind,
    pub idr: bool,
    /// NAL header `nal_ref_idc`. Zero marks a disposable picture that must
    /// be displayed but must not enter the decoded picture buffer.
    pub nal_ref_idc: u8,
    pub slice_qp: u8,
    /// `cabac_init_idc` for P slices. I slices always use table 0.
    pub cabac_init_idc: u8,
    pub picture: PictureConfig,
    pub constrained_intra: bool,
    pub chroma_qp_offset: [i32; 2],
    pub transform_8x8_enabled: bool,
    /// `direct_spatial_mv_pred_flag` in a B slice: true for spatial direct,
    /// false for temporal.
    pub direct_spatial: bool,
    /// `direct_8x8_inference_flag` from the SPS.
    pub direct_8x8_inference: bool,
    /// `weighted_bipred_idc` from the PPS.
    pub weighted_bipred_idc: u8,
    pub deblocking: Deblocking,
    /// How many entries reference list 0 has. `ref_idx_l0` is only coded when
    /// there is more than one to choose between, so getting this wrong
    /// desynchronises CABAC at the first inter macroblock.
    pub num_ref_idx_l0: usize,
    /// How many entries reference list 1 has for a B slice; zero for P and I
    /// slices.
    pub num_ref_idx_l1: usize,
    /// Whether the slice's entropy coding uses CABAC; false is CAVLC.
    pub cabac: bool,
}

/// Per-slice control of the in-loop deblocking filter, from spec 7.4.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Deblocking {
    /// 0 filters every edge, 1 disables the filter, 2 leaves slice
    /// boundaries unfiltered.
    pub disable_idc: u8,
    /// `slice_alpha_c0_offset_div2 * 2`, already doubled into the units
    /// [`super::deblock::Thresholds`] wants.
    pub alpha_offset: i32,
    /// `slice_beta_offset_div2 * 2`.
    pub beta_offset: i32,
}

impl Deblocking {
    /// Whether any edge in this slice is filtered at all.
    pub fn enabled(&self) -> bool {
        self.disable_idc != 1
    }

    /// Whether edges against a *different* slice are filtered.
    pub fn crosses_slices(&self) -> bool {
        self.disable_idc != 1 && self.disable_idc != 2
    }
}

/// SPS/PPS values fixed for every macroblock of this picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureConfig {
    pub width_mbs: usize,
    pub height_mbs: usize,
    pub max_refs: usize,
    pub max_frame_num: u32,
    pub crop: Cropping,
    pub delay: OutputDelay,
    /// `gaps_in_frame_num_value_allowed_flag` from the SPS.
    pub gaps_allowed: bool,
}

/// Slice families this decoder accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceKind {
    P,
    B,
    I,
}

/// A parsed slice. For CABAC, `data` begins at the arithmetic-decoder input.
#[derive(Debug)]
pub struct Slice {
    pub info: SliceInfo,
    /// Where this picture belongs in display order.
    pub order: OrderInfo,
    /// Dequantisation weights resolved from this slice's SPS/PPS.
    ///
    /// Carried beside the header rather than inside [`SliceInfo`] so the
    /// header stays `Copy` while still updating when a new PPS arrives with
    /// the same picture size.
    pub scaling: ScalingLists,
    /// Short-term `ref_pic_list_modification` commands per list. Empty when
    /// the slice uses the default order for that list.
    pub list_mods: [Vec<RefListMod>; 2],
    /// Explicit weighted prediction for this slice, by `ref_idx_l0`.
    /// `None` when the slice sent no weight table.
    pub weights: Option<WeightTable>,
    /// How this picture updates the DPB after decode (spec 8.2.5). Disposable
    /// NALs (`nal_ref_idc == 0`) carry [`RefMarking::None`].
    pub marking: RefMarking,
    /// RBSP bytes holding CABAC data. `bit_offset` identifies its first bit.
    pub data: Vec<u8>,
    pub bit_offset: u8,
}

/// Parses one complete VCL NAL and locates its slice data.
///
/// The returned payload excludes NAL header, emulation-prevention bytes,
/// slice header, and for CABAC `cabac_alignment_one_bit` padding. That syntax
/// element is a one-bit repeated until the next byte boundary (not one
/// followed by zeroes). CAVLC has no alignment: its data begins at the bit
/// straight after the header.
pub fn parse(ctx: &Context, nal: &[u8]) -> Result<Slice, Error> {
    let header = nal_header(nal)?;
    let idr = header.nal_unit_type() == UnitType::SliceLayerWithoutPartitioningIdr;
    if !matches!(
        header.nal_unit_type(),
        UnitType::SliceLayerWithoutPartitioningNonIdr | UnitType::SliceLayerWithoutPartitioningIdr
    ) {
        return Err(decode("not a VCL slice NAL"));
    }

    let rbsp = rbsp::decode_nal(nal).map_err(Error::Io)?;
    let mut bits = CountingBits::new(rbsp::BitReader::new(&rbsp[..]));
    let (header_data, sps, pps) =
        SliceHeader::from_bits(ctx, &mut bits, header).map_err(slice_header_error)?;
    if !matches!(sps.frame_mbs_flags, FrameMbsFlags::Frames) {
        return Err(decode("interlaced pictures are outside decoder scope"));
    }
    if sps.chroma_info.separate_colour_plane_flag
        || sps.chroma_info.bit_depth_luma_minus8 != 0
        || sps.chroma_info.bit_depth_chroma_minus8 != 0
    {
        return Err(decode("only 8-bit 4:2:0 pictures are supported"));
    }

    let kind = match header_data.slice_type.family {
        SliceFamily::P => SliceKind::P,
        SliceFamily::B => SliceKind::B,
        SliceFamily::I => SliceKind::I,
        SliceFamily::SP | SliceFamily::SI => {
            return Err(decode("SP/SI slices are outside decoder scope"))
        }
    };
    let order = order_info(&header_data, sps, header)?;
    let weights = weight_table(header_data.pred_weight_table.as_ref())?;
    if header_data.redundant_pic_cnt.is_some_and(|count| count > 0) {
        return Err(decode("redundant coded pictures are unsupported"));
    }
    // The slice header may override the PPS default; when it does not, the
    // PPS value stands.
    let num_ref_idx_l0 = match header_data.num_ref_idx_active {
        Some(NumRefIdxActive::P {
            num_ref_idx_l0_active_minus1,
        })
        | Some(NumRefIdxActive::B {
            num_ref_idx_l0_active_minus1,
            ..
        }) => num_ref_idx_l0_active_minus1,
        None => pps.num_ref_idx_l0_default_active_minus1,
    } as usize
        + 1;
    let num_ref_idx_l1 = match kind {
        SliceKind::B => {
            (match header_data.num_ref_idx_active {
                Some(NumRefIdxActive::B {
                    num_ref_idx_l1_active_minus1,
                    ..
                }) => num_ref_idx_l1_active_minus1,
                _ => pps.num_ref_idx_l1_default_active_minus1,
            }) as usize
                + 1
        }
        SliceKind::P | SliceKind::I => 0,
    };
    let list_mods = short_term_list_mods(
        &header_data.ref_pic_list_modification,
        [num_ref_idx_l0, num_ref_idx_l1],
    )?;
    let marking = ref_marking(&header_data.dec_ref_pic_marking)?;
    let slice_qp = (26 + pps.pic_init_qp_minus26 + header_data.slice_qp_delta)
        .try_into()
        .map_err(|_| decode("slice quantiser outside 0..=51"))?;
    let cabac_init_idc = header_data.cabac_init_idc.unwrap_or(0);
    if cabac_init_idc > 2 {
        return Err(decode("cabac_init_idc outside 0..=2"));
    }
    let deblocking = Deblocking {
        disable_idc: header_data.disable_deblocking_filter_idc,
        alpha_offset: bits.alpha_offset_div2 * 2,
        beta_offset: bits.beta_offset_div2 * 2,
    };
    let header_end = bits.bits_read();
    let data_start = if pps.entropy_coding_mode_flag {
        skip_cabac_alignment(&rbsp, header_end)?
    } else {
        header_end
    };
    let crop = sps
        .frame_cropping
        .as_ref()
        .map_or(Cropping::default(), |crop| {
            Cropping::from_sps_offsets(
                crop.left_offset,
                crop.right_offset,
                crop.top_offset,
                crop.bottom_offset,
            )
        });
    let second_chroma_offset = pps
        .extension
        .as_ref()
        .map_or(pps.chroma_qp_index_offset, |extra| {
            extra.second_chroma_qp_index_offset
        });

    Ok(Slice {
        order,
        info: SliceInfo {
            first_mb: header_data.first_mb_in_slice as usize,
            frame_num: header_data.frame_num,
            kind,
            idr,
            nal_ref_idc: header.nal_ref_idc(),
            slice_qp,
            cabac_init_idc: cabac_init_idc as u8,
            picture: PictureConfig {
                width_mbs: sps.pic_width_in_mbs() as usize,
                height_mbs: sps.pic_height_in_map_units() as usize,
                max_refs: sps.max_num_ref_frames as usize,
                max_frame_num: 1 << sps.log2_max_frame_num(),
                crop,
                delay: output_delay(sps),
                gaps_allowed: sps.gaps_in_frame_num_value_allowed_flag,
            },
            constrained_intra: pps.constrained_intra_pred_flag,
            chroma_qp_offset: [pps.chroma_qp_index_offset, second_chroma_offset],
            transform_8x8_enabled: pps
                .extension
                .as_ref()
                .is_some_and(|extra| extra.transform_8x8_mode_flag),
            direct_spatial: header_data.direct_spatial_mv_pred_flag.unwrap_or(false),
            direct_8x8_inference: sps.direct_8x8_inference_flag,
            weighted_bipred_idc: pps.weighted_bipred_idc,
            deblocking,
            num_ref_idx_l0,
            num_ref_idx_l1,
            cabac: pps.entropy_coding_mode_flag,
        },
        scaling: scaling_lists(sps, pps),
        list_mods,
        weights,
        marking,
        data: rbsp[data_start / 8..].to_vec(),
        bit_offset: (data_start % 8) as u8,
    })
}

/// Reads a slice header to work out its picture order.
///
/// Used when copying raw H.264, where the stream may contain B slices,
/// CAVLC or anything else this decoder refuses. Unescaping is lazy, so the
/// slice data after the header is never touched.
pub fn parse_order(ctx: &Context, nal: &[u8]) -> Result<OrderInfo, Error> {
    let header = nal_header(nal)?;
    if !matches!(
        header.nal_unit_type(),
        UnitType::SliceLayerWithoutPartitioningNonIdr
            | UnitType::SliceLayerWithoutPartitioningIdr
    ) {
        return Err(decode("not a VCL slice NAL"));
    }
    let mut bits = RefNal::new(nal, &[], true).rbsp_bits();
    let (header_data, sps, _) =
        SliceHeader::from_bits(ctx, &mut bits, header).map_err(slice_header_error)?;
    if !matches!(sps.frame_mbs_flags, FrameMbsFlags::Frames) {
        return Err(decode("interlaced pictures are outside decoder scope"));
    }
    order_info(&header_data, sps, header)
}

/// Turns the parsed picture-order syntax into what this module needs.
fn order_info(
    header: &SliceHeader,
    sps: &SeqParameterSet,
    nal: NalHeader,
) -> Result<OrderInfo, Error> {
    let idr = matches!(
        nal.nal_unit_type(),
        UnitType::SliceLayerWithoutPartitioningIdr
    );
    let resets = matches!(
        &header.dec_ref_pic_marking,
        Some(DecRefPicMarking::Adaptive(ops))
            if ops
                .iter()
                .any(|op| matches!(op, MemoryManagementControlOperation::AllRefPicturesUnused))
    );
    let syntax = match (&sps.pic_order_cnt, &header.pic_order_cnt_lsb) {
        (
            PicOrderCntType::TypeZero {
                log2_max_pic_order_cnt_lsb_minus4,
            },
            Some(PicOrderCountLsb::Frame(lsb)),
        ) => PocSyntax::Type0 {
            max_lsb: 1 << (u32::from(*log2_max_pic_order_cnt_lsb_minus4) + 4),
            lsb: *lsb,
            delta_bottom: 0,
        },
        (
            PicOrderCntType::TypeZero {
                log2_max_pic_order_cnt_lsb_minus4,
            },
            Some(PicOrderCountLsb::FieldsAbsolute {
                pic_order_cnt_lsb,
                delta_pic_order_cnt_bottom,
            }),
        ) => PocSyntax::Type0 {
            max_lsb: 1 << (u32::from(*log2_max_pic_order_cnt_lsb_minus4) + 4),
            lsb: *pic_order_cnt_lsb,
            delta_bottom: *delta_pic_order_cnt_bottom,
        },
        (
            PicOrderCntType::TypeOne {
                offset_for_non_ref_pic,
                offset_for_top_to_bottom_field,
                offsets_for_ref_frame,
                ..
            },
            Some(PicOrderCountLsb::FieldsDelta(delta)),
        ) => PocSyntax::Type1 {
            offset_for_non_ref_pic: *offset_for_non_ref_pic,
            offset_for_top_to_bottom: *offset_for_top_to_bottom_field,
            offsets_for_ref_frame: offsets_for_ref_frame.clone(),
            delta: *delta,
        },
        (PicOrderCntType::TypeTwo, None) => PocSyntax::Type2,
        _ => {
            return Err(decode(
                "slice header and SPS disagree about picture order count type",
            ))
        }
    };
    Ok(OrderInfo {
        idr,
        reference: nal.nal_ref_idc() != 0,
        frame_num: header.frame_num,
        max_frame_num: 1 << sps.log2_max_frame_num(),
        resets,
        syntax,
    })
}

/// Converts the dependency's slice-header error, spelling out the one case
/// that comes from explicit B-slice weights.
fn slice_header_error(error: SliceHeaderError) -> Error {
    match error {
        SliceHeaderError::UnsupportedSyntax("B frame") => {
            decode("B slices with explicit weights are not supported")
        }
        other => decode(format!("invalid slice header: {other:?}")),
    }
}

/// Resolves SPS/PPS scaling matrices into the WeightScale tables reconstruction
/// indexes. Flat when neither set carries a matrix — the camera case.
fn scaling_lists(sps: &SeqParameterSet, pps: &PicParameterSet) -> ScalingLists {
    let sps_syntax = sps
        .chroma_info
        .scaling_matrix
        .as_ref()
        .map(seq_scaling_syntax);
    let pps_syntax = pps
        .extension
        .as_ref()
        .and_then(|extra| extra.pic_scaling_matrix.as_ref())
        .map(pic_scaling_syntax);
    ScalingLists::from_syntax(
        sps_syntax.as_ref().map(|(a, b)| (a, b)),
        pps_syntax.as_ref().map(|(a, b)| (a, b.as_ref())),
    )
}

fn seq_scaling_syntax(
    matrix: &SeqScalingMatrix,
) -> ([ScalingListSyntax<16>; 6], [ScalingListSyntax<64>; 2]) {
    (
        take_six_4x4(&matrix.scaling_list4x4),
        take_two_8x8(&matrix.scaling_list8x8),
    )
}

fn pic_scaling_syntax(
    matrix: &PicScalingMatrix,
) -> (
    [ScalingListSyntax<16>; 6],
    Option<[ScalingListSyntax<64>; 2]>,
) {
    (
        take_six_4x4(&matrix.scaling_list4x4),
        matrix
            .scaling_list8x8
            .as_ref()
            .map(|lists| take_two_8x8(lists)),
    )
}

fn take_six_4x4(lists: &[ScalingList<16>]) -> [ScalingListSyntax<16>; 6] {
    let mut out = [ScalingListSyntax::NotPresent; 6];
    for (dst, src) in out.iter_mut().zip(lists.iter()) {
        *dst = convert_list(src);
    }
    out
}

fn take_two_8x8(lists: &[ScalingList<64>]) -> [ScalingListSyntax<64>; 2] {
    let mut out = [ScalingListSyntax::NotPresent; 2];
    for (dst, src) in out.iter_mut().zip(lists.iter()) {
        *dst = convert_list(src);
    }
    out
}

fn convert_list<const N: usize>(list: &ScalingList<N>) -> ScalingListSyntax<N> {
    match list {
        ScalingList::NotPresent => ScalingListSyntax::NotPresent,
        ScalingList::UseDefault => ScalingListSyntax::UseDefault,
        ScalingList::List(values) => {
            let mut scan = [0u8; N];
            for (dst, src) in scan.iter_mut().zip(values.iter()) {
                *dst = src.get();
            }
            ScalingListSyntax::Scan(scan)
        }
    }
}

/// Consumes the CABAC header-alignment bits from spec 7.3.4.
///
/// The grammar repeats `cabac_alignment_one_bit` while the cursor is not
/// byte-aligned. A 29-bit header therefore has `111` at bits 29..31 and CABAC
/// itself starts at bit 32. This check turns a malformed boundary into a clear
/// parse error instead of allowing the arithmetic decoder to desynchronise.
fn skip_cabac_alignment(rbsp: &[u8], header_end: usize) -> Result<usize, Error> {
    let padding = (8 - header_end % 8) % 8;
    if header_end + padding > rbsp.len() * 8 {
        return Err(decode("truncated CABAC alignment"));
    }
    for bit_pos in header_end..header_end + padding {
        let byte = rbsp[bit_pos / 8];
        if (byte >> (7 - bit_pos % 8)) & 1 == 0 {
            return Err(decode("invalid CABAC alignment bit"));
        }
    }
    Ok(header_end + padding)
}

/// Collects short-term modifications for both lists; rejects long-term
/// reordering and command counts that overrun either list.
fn short_term_list_mods(
    mods: &Option<RefPicListModifications>,
    num_active: [usize; 2],
) -> Result<[Vec<RefListMod>; 2], Error> {
    let (commands_l0, commands_l1): (
        &[ModificationOfPicNums],
        &[ModificationOfPicNums],
    ) = match mods {
        Some(RefPicListModifications::P {
            ref_pic_list_modification_l0,
        }) => (ref_pic_list_modification_l0.as_slice(), &[]),
        Some(RefPicListModifications::B {
            ref_pic_list_modification_l0,
            ref_pic_list_modification_l1,
        }) => (
            ref_pic_list_modification_l0.as_slice(),
            ref_pic_list_modification_l1.as_slice(),
        ),
        Some(RefPicListModifications::I) | None => (&[], &[]),
    };
    Ok([
        short_term_list(commands_l0, num_active[0])?,
        short_term_list(commands_l1, num_active[1])?,
    ])
}

fn short_term_list(
    commands: &[ModificationOfPicNums],
    num_active: usize,
) -> Result<Vec<RefListMod>, Error> {
    // Spec 7.4.3.1: the number of reordering commands may not exceed
    // num_ref_idx_active_minus1 + 1 for the list, because 8.2.4.3.1 places
    // command i at index i of a list that is only that long. The bound is a
    // conformance requirement, so a corrupt or hostile stream can break it;
    // reject the slice here rather than let the reorder run off the end of
    // the list.
    if commands.len() > num_active {
        return Err(decode(format!(
            "ref_pic_list_modification carries {} commands for {num_active} active reference indices",
            commands.len()
        )));
    }
    let mut out = Vec::with_capacity(commands.len());
    for command in commands {
        match command {
            ModificationOfPicNums::Subtract(v) => out.push(RefListMod::Subtract(*v)),
            ModificationOfPicNums::Add(v) => out.push(RefListMod::Add(*v)),
            ModificationOfPicNums::LongTermRef(_) => {
                return Err(decode(
                    "long-term ref_pic_list_modification is outside decoder scope",
                ))
            }
        }
    }
    Ok(out)
}

/// Converts the slice's explicit weight table and range-checks the stream
/// values, which a hostile bitstream could otherwise use to overflow the
/// weighting multiply. Spec 7.4.3.2.
fn weight_table(table: Option<&PredWeightTable>) -> Result<Option<WeightTable>, Error> {
    let Some(table) = table else {
        return Ok(None);
    };
    let luma_denom = table.luma_log2_weight_denom;
    if luma_denom > 7 {
        return Err(decode(format!(
            "luma_log2_weight_denom {luma_denom} is outside 0..=7"
        )));
    }
    if let Some(chroma_denom) = table.chroma_log2_weight_denom {
        if chroma_denom > 7 {
            return Err(decode(format!(
                "chroma_log2_weight_denom {chroma_denom} is outside 0..=7"
            )));
        }
    }
    let luma = table
        .luma_weights
        .iter()
        .map(|entry| {
            entry
                .as_ref()
                .map(|w| -> Result<Weight, Error> {
                    Ok(Weight {
                        log2_denom: luma_denom as u8,
                        weight: checked_weight_component(w.weight)?,
                        offset: checked_weight_component(w.offset)?,
                    })
                })
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let chroma = table
        .chroma_weights
        .iter()
        .map(|weights| -> Result<Option<[Weight; 2]>, Error> {
            // An empty inner list means the slice sent no chroma weight.
            if weights.is_empty() {
                return Ok(None);
            }
            if weights.len() != 2 {
                return Err(decode(format!(
                    "chroma weight entry carries {} components, expected 2",
                    weights.len()
                )));
            }
            let denom = table.chroma_log2_weight_denom.ok_or_else(|| {
                decode("chroma weights sent without chroma_log2_weight_denom")
            })?;
            let mut out = [Weight {
                log2_denom: denom as u8,
                weight: 0,
                offset: 0,
            }; 2];
            for (dst, src) in out.iter_mut().zip(weights.iter()) {
                *dst = Weight {
                    log2_denom: denom as u8,
                    weight: checked_weight_component(src.weight)?,
                    offset: checked_weight_component(src.offset)?,
                };
            }
            Ok(Some(out))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(WeightTable { luma, chroma }))
}

/// Rejects weights and offsets outside the spec's -128..=127 range.
fn checked_weight_component(value: i32) -> Result<i32, Error> {
    if !(-128..=127).contains(&value) {
        return Err(decode(format!(
            "prediction weight or offset {value} is outside -128..=127"
        )));
    }
    Ok(value)
}

/// Maps `dec_ref_pic_marking` into the short-term ops this decoder supports.
fn ref_marking(marking: &Option<DecRefPicMarking>) -> Result<RefMarking, Error> {
    Ok(match marking {
        None => RefMarking::None,
        Some(DecRefPicMarking::SlidingWindow) => RefMarking::SlidingWindow,
        Some(DecRefPicMarking::Idr {
            long_term_reference_flag,
            ..
        }) => {
            if *long_term_reference_flag {
                return Err(decode(
                    "IDR long_term_reference_flag is outside decoder scope",
                ));
            }
            // `no_output_of_prior_pics_flag` is not acted on: the output
            // queue releases any held pictures in display order at the start
            // of the new sequence.
            RefMarking::Idr
        }
        Some(DecRefPicMarking::Adaptive(ops)) => {
            let mut out = Vec::with_capacity(ops.len());
            for op in ops {
                match op {
                    MemoryManagementControlOperation::ShortTermUnusedForRef {
                        difference_of_pic_nums_minus1,
                    } => out.push(MmcoOp::ShortTermUnused {
                        difference_of_pic_nums_minus1: *difference_of_pic_nums_minus1,
                    }),
                    MemoryManagementControlOperation::AllRefPicturesUnused => {
                        out.push(MmcoOp::AllUnused)
                    }
                    MemoryManagementControlOperation::LongTermUnusedForRef { .. }
                    | MemoryManagementControlOperation::ShortTermUsedForLongTerm { .. }
                    | MemoryManagementControlOperation::MaxUsedLongTermFrameRef { .. }
                    | MemoryManagementControlOperation::CurrentUsedForLongTerm { .. } => {
                        return Err(decode(
                            "long-term dec_ref_pic_marking is outside decoder scope",
                        ))
                    }
                }
            }
            RefMarking::Adaptive(out)
        }
    })
}

fn nal_header(nal: &[u8]) -> Result<NalHeader, Error> {
    let Some(&first) = nal.first() else {
        return Err(decode("empty NAL"));
    };
    NalHeader::new(first).map_err(|e| decode(format!("invalid NAL header: {e:?}")))
}

fn decode(message: impl Into<String>) -> Error {
    Error::Decode(message.into())
}

/// `BitRead` decorator which records exactly how much slice-header grammar
/// consumed. Exp-Golomb is expanded here because the dependency's convenience
/// method does not report its encoded width.
///
/// It also captures the two deblocking offsets. `h264-reader` parses those
/// elements — it has to, to reach the end of the header — but range-checks
/// and discards them rather than exposing them on [`SliceHeader`]. Reading
/// them out of the syntax-element name as they go past is the only way to
/// recover them without re-parsing the whole header, because they are
/// variable-length and preceded by variable-length reference-list and
/// reference-marking syntax.
struct CountingBits<R> {
    inner: R,
    bits: usize,
    alpha_offset_div2: i32,
    beta_offset_div2: i32,
}

impl<R> CountingBits<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            bits: 0,
            alpha_offset_div2: 0,
            beta_offset_div2: 0,
        }
    }

    fn bits_read(&self) -> usize {
        self.bits
    }
}

impl<R: BitRead> BitRead for CountingBits<R> {
    fn read_ue(&mut self, name: &'static str) -> Result<u32, BitReaderError> {
        let mut zeros = 0u32;
        while !self.read_bool(name)? {
            zeros += 1;
            if zeros > 31 {
                return Err(BitReaderError::ExpGolombTooLarge(name));
            }
        }
        if zeros == 0 {
            Ok(0)
        } else {
            Ok((1 << zeros) - 1 + self.read::<u32>(zeros, name)?)
        }
    }

    fn read_se(&mut self, name: &'static str) -> Result<i32, BitReaderError> {
        let value = self.read_ue(name)?;
        let sign = ((value & 1) as i32 * 2) - 1;
        let value = ((value >> 1) as i32 + (value & 1) as i32) * sign;
        match name {
            "slice_alpha_c0_offset_div2" => self.alpha_offset_div2 = value,
            "slice_beta_offset_div2" => self.beta_offset_div2 = value,
            _ => {}
        }
        Ok(value)
    }

    fn read_bool(&mut self, name: &'static str) -> Result<bool, BitReaderError> {
        let value = self.inner.read_bool(name)?;
        self.bits += 1;
        Ok(value)
    }

    fn read<U: Numeric>(
        &mut self,
        bit_count: u32,
        name: &'static str,
    ) -> Result<U, BitReaderError> {
        let value = self.inner.read(bit_count, name)?;
        self.bits += bit_count as usize;
        Ok(value)
    }

    fn read_to<V: Primitive>(&mut self, name: &'static str) -> Result<V, BitReaderError> {
        let value = self.inner.read_to(name)?;
        self.bits += std::mem::size_of::<V>() * 8;
        Ok(value)
    }

    fn skip(&mut self, bit_count: u32, name: &'static str) -> Result<(), BitReaderError> {
        self.inner.skip(bit_count, name)?;
        self.bits += bit_count as usize;
        Ok(())
    }

    fn has_more_rbsp_data(&mut self, name: &'static str) -> Result<bool, BitReaderError> {
        self.inner.has_more_rbsp_data(name)
    }

    fn finish_rbsp(self) -> Result<(), BitReaderError> {
        self.inner.finish_rbsp()
    }

    fn finish_sei_payload(self) -> Result<(), BitReaderError> {
        self.inner.finish_sei_payload()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use h264_reader::nal::pps::PicParameterSet;
    use h264_reader::nal::slice::PredWeight;
    use h264_reader::nal::sps::SeqParameterSet;
    use h264_reader::nal::{Nal, RefNal};

    const CAMERA_FIXTURE: &[u8] =
        include_bytes!("../../../tests/fixtures/tapo-1080p-cabac-8x8.h264");

    #[test]
    fn counts_all_exp_golomb_bits_not_only_its_value() {
        // ue(5) is `00110`: two leading zeroes, one, then two suffix bits.
        let mut bits = CountingBits::new(rbsp::BitReader::new(&[0b0011_0000][..]));
        assert_eq!(bits.read_ue("test").unwrap(), 5);
        assert_eq!(bits.bits_read(), 5);
    }

    #[test]
    fn cabac_alignment_uses_one_bits_to_reach_the_next_byte() {
        // A header ending at bit 29 is followed by three
        // `cabac_alignment_one_bit`s, so CABAC begins at bit 32.
        assert_eq!(
            skip_cabac_alignment(&[0, 0, 0, 0b0011_1111], 29).unwrap(),
            32
        );
        assert!(skip_cabac_alignment(&[0, 0, 0, 0b0011_1011], 29).is_err());
    }

    #[test]
    fn camera_style_ref_pic_list_modification_is_parsed() {
        // Hand-built non-IDR P slice against the camera fixture's SPS/PPS.
        // Header sets `ref_pic_list_modification_flag_l0` and one Subtract(0)
        // command — the same spelling the Tapo stream uses.
        let sps_bytes = super::super::annexb::nal_units(CAMERA_FIXTURE)
            .find(|nal| nal.first().is_some_and(|h| h & 0x1f == 7))
            .expect("fixture SPS");
        let pps_bytes = super::super::annexb::nal_units(CAMERA_FIXTURE)
            .find(|nal| nal.first().is_some_and(|h| h & 0x1f == 8))
            .expect("fixture PPS");
        let mut ctx = Context::default();
        let sps =
            SeqParameterSet::from_bits(RefNal::new(sps_bytes, &[], true).rbsp_bits()).expect("SPS");
        ctx.put_seq_param_set(sps);
        let pps = PicParameterSet::from_bits(&ctx, RefNal::new(pps_bytes, &[], true).rbsp_bits())
            .expect("PPS");
        ctx.put_pic_param_set(pps);

        let nal = [0x21, 0xe2, 0x27, 0x23, 0x5f, 0xff];
        let slice = parse(&ctx, &nal).expect("parse");
        assert_eq!(slice.list_mods, [vec![RefListMod::Subtract(0)], vec![]]);
        assert_eq!(slice.marking, RefMarking::SlidingWindow);
    }

    #[test]
    fn camera_fixture_p_slices_use_adaptive_mmco() {
        let mut frontend = super::super::decoder::Frontend::new();
        let mut saw_adaptive = false;
        for access_unit in super::super::annexb::access_units(CAMERA_FIXTURE) {
            let slices = frontend.parse_access_unit(access_unit).expect("parse");
            for slice in slices {
                if matches!(slice.marking, RefMarking::Adaptive(_)) {
                    assert_eq!(
                        slice.marking,
                        RefMarking::Adaptive(vec![MmcoOp::ShortTermUnused {
                            difference_of_pic_nums_minus1: 0,
                        }])
                    );
                    saw_adaptive = true;
                }
            }
        }
        assert!(saw_adaptive, "fixture P slices should carry MMCO-1");
    }

    #[test]
    fn long_term_mmco_is_rejected() {
        use h264_reader::nal::slice::MemoryManagementControlOperation;
        let marking = Some(DecRefPicMarking::Adaptive(vec![
            MemoryManagementControlOperation::CurrentUsedForLongTerm {
                long_term_frame_idx: 0,
            },
        ]));
        let err = ref_marking(&marking).unwrap_err();
        assert!(err.to_string().contains("long-term"));
    }

    #[test]
    fn long_term_ref_pic_list_modification_is_rejected() {
        let modified = Some(RefPicListModifications::P {
            ref_pic_list_modification_l0: vec![ModificationOfPicNums::LongTermRef(0)],
        });
        let err = short_term_list_mods(&modified, [1, 0]).unwrap_err();
        assert!(err.to_string().contains("long-term"));
    }

    #[test]
    fn ref_pic_list_modification_longer_than_list0_is_rejected() {
        let modified = Some(RefPicListModifications::P {
            ref_pic_list_modification_l0: vec![
                ModificationOfPicNums::Subtract(0),
                ModificationOfPicNums::Subtract(0),
            ],
        });
        let err = short_term_list_mods(&modified, [1, 0]).unwrap_err();
        assert!(
            err.to_string()
                .contains("carries 2 commands for 1 active reference indices"),
            "{err}"
        );
        // The same commands are legal once list 0 is long enough to hold them.
        assert_eq!(short_term_list_mods(&modified, [2, 0]).unwrap()[0].len(), 2);
    }

    fn pred_weight(weight: i32, offset: i32) -> PredWeight {
        PredWeight { weight, offset }
    }

    #[test]
    fn prediction_weight_table_converts_to_per_reference_weights() {
        let table = PredWeightTable {
            luma_log2_weight_denom: 3,
            chroma_log2_weight_denom: Some(4),
            luma_weights: vec![
                Some(pred_weight(7, -3)),
                None,
                Some(pred_weight(-2, 5)),
            ],
            chroma_weights: vec![
                vec![pred_weight(6, 1), pred_weight(5, -2)],
                vec![],
                vec![pred_weight(4, -1), pred_weight(3, 2)],
            ],
        };
        let converted = weight_table(Some(&table))
            .expect("valid table")
            .expect("table present");
        assert_eq!(
            converted.luma(0),
            Some(Weight {
                log2_denom: 3,
                weight: 7,
                offset: -3,
            })
        );
        assert_eq!(converted.luma(1), None);
        assert_eq!(converted.chroma(0, 0).unwrap().weight, 6);
        assert_eq!(converted.chroma(0, 1).unwrap().offset, -2);
        assert_eq!(converted.chroma(1, 0), None);
        assert_eq!(converted.chroma(2, 0).unwrap().log2_denom, 4);
        assert_eq!(converted.chroma(-1, 0), None);
        assert_eq!(converted.luma(3), None);
    }

    #[test]
    fn prediction_weight_table_rejects_out_of_range_values() {
        let base = |luma_denom, chroma_denom, luma, chroma| PredWeightTable {
            luma_log2_weight_denom: luma_denom,
            chroma_log2_weight_denom: chroma_denom,
            luma_weights: luma,
            chroma_weights: chroma,
        };
        let err = weight_table(Some(&base(8, Some(0), vec![], vec![]))).unwrap_err();
        assert!(err.to_string().contains("0..=7"), "{err}");

        let err = weight_table(Some(&base(0, Some(8), vec![], vec![]))).unwrap_err();
        assert!(err.to_string().contains("0..=7"), "{err}");

        let err = weight_table(Some(&base(
            0,
            Some(0),
            vec![Some(pred_weight(128, 0))],
            vec![],
        )))
        .unwrap_err();
        assert!(err.to_string().contains("-128..=127"), "{err}");

        let err = weight_table(Some(&base(
            0,
            Some(0),
            vec![Some(pred_weight(0, -129))],
            vec![],
        )))
        .unwrap_err();
        assert!(err.to_string().contains("-128..=127"), "{err}");

        assert!(weight_table(None).unwrap().is_none());
    }
}
