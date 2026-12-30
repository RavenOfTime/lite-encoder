//! Slices as the macroblock layer gets them: header, scaling lists and the
//! place where the coded data starts.
//!
//! CABAC starts after one-bits that pad the slice header to a byte boundary,
//! while CAVLC starts at the straight bit after the header, so a decoder has
//! to know how long the header was. `h264-reader`'s bit reader does not say;
//! `CountingBits` counts along.

use h264_reader::nal::pps::{PicParameterSet, PicScalingMatrix};
use h264_reader::nal::sps::{
    ChromaFormat, FrameMbsFlags, ScalingList, SeqParamSetId, SeqParameterSet, SeqScalingMatrix,
};
use h264_reader::nal::{Nal, NalHeader, RefNal, UnitType};
use h264_reader::rbsp::{self, BitRead, BitReaderError, Numeric, Primitive};
use h264_reader::Context;

use crate::Error;

use super::dpb::{MmcoOp, RefListMod, RefMarking};
use super::format::{Chroma, SampleFormat};
use super::header::SliceHeader;
use super::inter::WeightTable;
use super::output::{output_delay, OutputDelay};
use super::picture::{Cropping, Structure};
use super::poc::OrderInfo;
use super::recon::{ScalingListSyntax, ScalingLists};

/// Header details consumed by the macroblock layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceInfo {
    /// The address of its first macroblock, as [`super::neighbour`] numbers
    /// them.
    pub first_mb: usize,
    /// Which plane this is of, if they are coded apart: 0 for luma, 1 for Cb
    /// and 2 for Cr.
    pub colour_plane: usize,
    pub frame_num: u16,
    /// Whether its picture is a frame or a field.
    pub structure: Structure,
    pub kind: SliceKind,
    pub idr: bool,
    /// NAL header `nal_ref_idc`. Zero marks a disposable picture that must
    /// be displayed but must not enter the decoded picture buffer.
    pub nal_ref_idc: u8,
    /// The luma quantiser of the slice, counted from the finest one there is:
    /// see [`SampleFormat::qp_offset`].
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

impl SliceInfo {
    /// Whether its picture is a frame that is coded in macroblock pairs.
    pub fn is_in_pairs(&self) -> bool {
        self.picture.pairs && self.structure == Structure::Frame
    }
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
    pub format: SampleFormat,
    pub width_mbs: usize,
    /// Of the frame, also when it is coded as two fields.
    pub height_mbs: usize,
    /// Whether a frame may be coded as two fields.
    pub interlaced: bool,
    /// Whether a frame that is not coded as two fields is coded in macroblock
    /// pairs (MBAFF).
    pub pairs: bool,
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
    /// The sequence parameter set it uses.
    pub sps_id: SeqParamSetId,
    /// Where this picture belongs in display order.
    pub order: OrderInfo,
    /// Dequantisation weights resolved from this slice's SPS/PPS.
    ///
    /// Carried beside the header rather than inside [`SliceInfo`] so the
    /// header stays `Copy` while still updating when a new PPS arrives with
    /// the same picture size.
    pub scaling: ScalingLists,
    /// `ref_pic_list_modification` commands per list. Empty when the slice
    /// uses the default order for that list.
    pub list_mods: [Vec<RefListMod>; 2],
    /// Explicit weights for the entries of each list. `None` when the slice
    /// sent no weight table.
    pub weights: Option<[WeightTable; 2]>,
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
    let (slice, sps, pps) = SliceHeader::read(ctx, &mut bits, header)?;
    if slice.switching {
        return Err(decode("SP/SI slices are outside decoder scope"));
    }
    let interlaced = !matches!(sps.frame_mbs_flags, FrameMbsFlags::Frames);
    let format = sample_format(sps)?;
    let order = order_info(&slice, sps, header);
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
                format,
                crop.left_offset,
                crop.right_offset,
                crop.top_offset,
                crop.bottom_offset,
                interlaced,
            )
        });
    let second_chroma_offset = pps
        .extension
        .as_ref()
        .map_or(pps.chroma_qp_index_offset, |extra| {
            extra.second_chroma_qp_index_offset
        });

    let width_mbs = sps.pic_width_in_mbs() as usize;
    let pairs = has_pairs(sps);
    let first_mb = if pairs && slice.structure == Structure::Frame {
        // The header counts pairs, 7.4.3. Every full row of them is two rows.
        slice.first_mb + slice.first_mb / width_mbs * width_mbs
    } else {
        slice.first_mb
    };

    Ok(Slice {
        order,
        sps_id: pps.seq_parameter_set_id,
        info: SliceInfo {
            first_mb,
            colour_plane: slice.colour_plane,
            frame_num: slice.frame_num,
            structure: slice.structure,
            kind: slice.kind,
            idr,
            nal_ref_idc: header.nal_ref_idc(),
            slice_qp: slice.slice_qp,
            cabac_init_idc: slice.cabac_init_idc,
            picture: PictureConfig {
                format,
                width_mbs,
                height_mbs: frame_height_mbs(sps) as usize,
                interlaced,
                pairs,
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
            direct_spatial: slice.direct_spatial,
            direct_8x8_inference: sps.direct_8x8_inference_flag,
            weighted_bipred_idc: pps.weighted_bipred_idc,
            deblocking: slice.deblocking,
            num_ref_idx_l0: slice.num_ref_idx[0],
            num_ref_idx_l1: slice.num_ref_idx[1],
            cabac: pps.entropy_coding_mode_flag,
        },
        scaling: scaling_lists(sps, pps),
        list_mods: slice.list_mods,
        weights: slice.weights,
        marking: slice.marking,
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
    let (slice, sps, _) = SliceHeader::read(ctx, &mut bits, header)?;
    Ok(order_info(&slice, sps, header))
}

/// What the slice header and its NAL say about the picture's place in order.
fn order_info(slice: &SliceHeader, sps: &SeqParameterSet, nal: NalHeader) -> OrderInfo {
    OrderInfo {
        idr: nal.nal_unit_type() == UnitType::SliceLayerWithoutPartitioningIdr,
        reference: nal.nal_ref_idc() != 0,
        frame_num: slice.frame_num,
        max_frame_num: 1 << sps.log2_max_frame_num(),
        structure: slice.structure,
        resets: matches!(&slice.marking, RefMarking::Adaptive(ops) if ops.contains(&MmcoOp::AllUnused)),
        syntax: slice.order.clone(),
    }
}

/// `FrameHeightInMbs`. An interlaced sequence gives the height of its fields.
pub fn frame_height_mbs(sps: &SeqParameterSet) -> u32 {
    match sps.frame_mbs_flags {
        FrameMbsFlags::Frames => sps.pic_height_in_map_units(),
        FrameMbsFlags::Fields { .. } => 2 * sps.pic_height_in_map_units(),
    }
}

/// Whether the frames of a sequence choose between field and frame coding for
/// every pair of macroblocks (MBAFF).
/// What the samples of a sequence are.
pub fn sample_format(sps: &SeqParameterSet) -> Result<SampleFormat, Error> {
    let info = &sps.chroma_info;
    let chroma = match info.chroma_format {
        ChromaFormat::Monochrome => Chroma::Absent,
        ChromaFormat::YUV420 => Chroma::Quarter,
        ChromaFormat::YUV422 => Chroma::Half,
        ChromaFormat::YUV444 => Chroma::Full,
        ChromaFormat::Invalid(other) => return Err(decode(format!("chroma_format_idc {other}"))),
    };
    let luma = info.bit_depth_luma_minus8 + 8;
    // Where there is no other chroma, what is said about it does not matter.
    let depths = match chroma == Chroma::Absent || info.separate_colour_plane_flag {
        true => [luma; 2],
        false => [luma, info.bit_depth_chroma_minus8 + 8],
    };
    if let Some(bits) = depths.into_iter().find(|bits| !(8..=14).contains(bits)) {
        return Err(decode(format!("samples of {bits} bits")));
    }
    let matrix = sps
        .vui_parameters
        .as_ref()
        .and_then(|vui| vui.video_signal_type.as_ref())
        .and_then(|signal| signal.colour_description.as_ref())
        .map(|colours| colours.matrix_coefficients);
    Ok(SampleFormat {
        chroma,
        depths,
        lossless: info.qpprime_y_zero_transform_bypass_flag,
        separate: info.separate_colour_plane_flag,
        rgb: matrix == Some(0) && chroma == Chroma::Full,
    })
}

fn has_pairs(sps: &SeqParameterSet) -> bool {
    matches!(
        sps.frame_mbs_flags,
        FrameMbsFlags::Fields { mb_adaptive_frame_field_flag: true }
    )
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
) -> ([ScalingListSyntax<16>; 6], [ScalingListSyntax<64>; 6]) {
    (
        take_six_4x4(&matrix.scaling_list4x4),
        take_six_8x8(&matrix.scaling_list8x8),
    )
}

fn pic_scaling_syntax(
    matrix: &PicScalingMatrix,
) -> (
    [ScalingListSyntax<16>; 6],
    Option<[ScalingListSyntax<64>; 6]>,
) {
    (
        take_six_4x4(&matrix.scaling_list4x4),
        matrix
            .scaling_list8x8
            .as_ref()
            .map(|lists| take_six_8x8(lists)),
    )
}

fn take_six_4x4(lists: &[ScalingList<16>]) -> [ScalingListSyntax<16>; 6] {
    let mut out = [ScalingListSyntax::NotPresent; 6];
    for (dst, src) in out.iter_mut().zip(lists.iter()) {
        *dst = convert_list(src);
    }
    out
}

fn take_six_8x8(lists: &[ScalingList<64>]) -> [ScalingListSyntax<64>; 6] {
    let mut out = [ScalingListSyntax::NotPresent; 6];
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
struct CountingBits<R> {
    inner: R,
    bits: usize,
}

impl<R> CountingBits<R> {
    fn new(inner: R) -> Self {
        Self { inner, bits: 0 }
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
        Ok(((value >> 1) as i32 + (value & 1) as i32) * sign)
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
}
