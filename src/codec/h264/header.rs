//! The slice header, spec 7.3.3 and 7.4.3.
//!
//! `h264-reader` has a parser for it too, but that one stops at the weights of
//! a B slice and drops the deblocking offsets. The parameter sets the header
//! refers to come from `h264-reader`, and so do the bit reader and its errors.

use h264_reader::nal::pps::{PicParamSetId, PicParameterSet};
use h264_reader::nal::sps::{ChromaFormat, FrameMbsFlags, PicOrderCntType, SeqParameterSet};
use h264_reader::nal::{NalHeader, UnitType};
use h264_reader::rbsp::{BitRead, BitReaderError};
use h264_reader::Context;

use super::dpb::{MmcoOp, RefListMod, RefMarking};
use super::inter::{Weight, WeightTable};
use super::picture::Structure;
use super::poc::PocSyntax;
use super::slice::{Deblocking, SliceKind};
use crate::Error;

/// What a slice header says, with the defaults of its parameter sets filled in.
#[derive(Debug)]
pub struct SliceHeader {
    pub first_mb: usize,
    /// Which plane this is of, if they are coded apart.
    pub colour_plane: usize,
    pub kind: SliceKind,
    /// An SP or SI slice, of which `kind` only tells which lists it has.
    pub switching: bool,
    pub frame_num: u16,
    /// `field_pic_flag` and `bottom_field_flag`.
    pub structure: Structure,
    pub order: PocSyntax,
    /// True for spatial direct prediction, false for temporal.
    pub direct_spatial: bool,
    /// Entries of reference lists 0 and 1; 0 for a list the slice has not got.
    pub num_ref_idx: [usize; 2],
    /// Changes to the default order of each list.
    pub list_mods: [Vec<RefListMod>; 2],
    /// Explicit weights for lists 0 and 1. `None` if the slice sent none.
    pub weights: Option<[WeightTable; 2]>,
    pub marking: RefMarking,
    pub cabac_init_idc: u8,
    pub slice_qp: u8,
    pub deblocking: Deblocking,
}

impl SliceHeader {
    /// Reads the header of the slice `nal` starts, `bits` being what comes
    /// after the NAL header.
    pub fn read<'a>(
        ctx: &'a Context,
        bits: &mut impl BitRead,
        nal: NalHeader,
    ) -> Result<(Self, &'a SeqParameterSet, &'a PicParameterSet), Error> {
        let idr = nal.nal_unit_type() == UnitType::SliceLayerWithoutPartitioningIdr;
        let first_mb = ue(bits, "first_mb_in_slice")? as usize;
        let slice_type = ue(bits, "slice_type")?;
        // 5 to 9 are 0 to 4, and promise that the other slices are the same.
        let (kind, switching) = match slice_type {
            0 | 5 => (SliceKind::P, false),
            1 | 6 => (SliceKind::B, false),
            2 | 7 => (SliceKind::I, false),
            3 | 8 => (SliceKind::P, true),
            4 | 9 => (SliceKind::I, true),
            _ => return Err(invalid(format!("slice_type {slice_type}"))),
        };
        let pps_id = ue(bits, "pic_parameter_set_id")?;
        let pps = PicParamSetId::from_u32(pps_id)
            .ok()
            .and_then(|id| ctx.pps_by_id(id))
            .ok_or_else(|| invalid(format!("no picture parameter set {pps_id}")))?;
        let sps = ctx.sps_by_id(pps.seq_parameter_set_id).ok_or_else(|| {
            invalid(format!("no sequence parameter set {:?}", pps.seq_parameter_set_id))
        })?;
        let separate_planes = sps.chroma_info.separate_colour_plane_flag;
        let colour_plane: u8 = match separate_planes {
            true => bits.read(2, "colour_plane_id").map_err(unreadable)?,
            false => 0,
        };
        if colour_plane > 2 {
            return Err(invalid(format!("colour_plane_id {colour_plane}")));
        }
        let frame_num = bits
            .read(u32::from(sps.log2_max_frame_num()), "frame_num")
            .map_err(unreadable)?;
        let interlaced = matches!(sps.frame_mbs_flags, FrameMbsFlags::Fields { .. });
        let structure = if !interlaced || !flag(bits, "field_pic_flag")? {
            Structure::Frame
        } else if flag(bits, "bottom_field_flag")? {
            Structure::Bottom
        } else {
            Structure::Top
        };
        if idr {
            ue(bits, "idr_pic_id")?;
        }
        let order = read_order(bits, sps, pps, structure)?;
        if pps.redundant_pic_cnt_present_flag && ue(bits, "redundant_pic_cnt")? > 0 {
            return Err(decode("redundant coded pictures are unsupported"));
        }
        let direct_spatial = kind == SliceKind::B && flag(bits, "direct_spatial_mv_pred_flag")?;
        let num_ref_idx = read_list_lengths(bits, kind, pps)?;
        let mut list_mods = [Vec::new(), Vec::new()];
        for (mods, active) in list_mods.iter_mut().zip(num_ref_idx) {
            if active > 0 {
                *mods = read_list_mods(bits, active)?;
            }
        }
        let has_weights = match kind {
            SliceKind::P => pps.weighted_pred_flag,
            SliceKind::B => pps.weighted_bipred_idc == 1,
            SliceKind::I => false,
        };
        let has_chroma =
            sps.chroma_info.chroma_format != ChromaFormat::Monochrome && !separate_planes;
        let weights = has_weights
            .then(|| read_weights(bits, num_ref_idx, has_chroma))
            .transpose()?;
        let marking = if nal.nal_ref_idc() == 0 {
            RefMarking::None
        } else {
            read_marking(bits, idr)?
        };
        let cabac_init_idc = if pps.entropy_coding_mode_flag && kind != SliceKind::I {
            ue(bits, "cabac_init_idc")?
        } else {
            0
        };
        if cabac_init_idc > 2 {
            return Err(decode("cabac_init_idc outside 0..=2"));
        }
        let slice_qp = i64::from(se(bits, "slice_qp_delta")?) + 26 + i64::from(pps.pic_init_qp_minus26);
        let below_zero = 6 * i64::from(sps.chroma_info.bit_depth_luma_minus8);
        if !(-below_zero..=51).contains(&slice_qp) {
            return Err(decode(format!("slice quantiser outside {}..=51", -below_zero)));
        }
        if switching {
            if kind == SliceKind::P {
                flag(bits, "sp_for_switch_flag")?;
            }
            se(bits, "slice_qs_delta")?;
        }
        let deblocking = if pps.deblocking_filter_control_present_flag {
            read_deblocking(bits)?
        } else {
            Deblocking::default()
        };
        if !bits.has_more_rbsp_data("slice_header").map_err(unreadable)? {
            return Err(invalid("there is nothing after it"));
        }
        let header = Self {
            first_mb,
            colour_plane: colour_plane.into(),
            kind,
            switching,
            frame_num,
            structure,
            order,
            direct_spatial,
            num_ref_idx,
            list_mods,
            weights,
            marking,
            cabac_init_idc: cabac_init_idc as u8,
            slice_qp: (slice_qp + below_zero) as u8,
            deblocking,
        };
        Ok((header, sps, pps))
    }
}

fn read_order(
    bits: &mut impl BitRead,
    sps: &SeqParameterSet,
    pps: &PicParameterSet,
    structure: Structure,
) -> Result<PocSyntax, Error> {
    // A field has only its own count, so there is nothing to say about the
    // distance to the other one.
    let both_fields =
        pps.bottom_field_pic_order_in_frame_present_flag && structure == Structure::Frame;
    Ok(match &sps.pic_order_cnt {
        PicOrderCntType::TypeZero { log2_max_pic_order_cnt_lsb_minus4 } => {
            let log2_max_lsb = u32::from(*log2_max_pic_order_cnt_lsb_minus4) + 4;
            PocSyntax::Type0 {
                max_lsb: 1 << log2_max_lsb,
                lsb: bits.read(log2_max_lsb, "pic_order_cnt_lsb").map_err(unreadable)?,
                delta_bottom: if both_fields {
                    se(bits, "delta_pic_order_cnt_bottom")?
                } else {
                    0
                },
            }
        }
        PicOrderCntType::TypeOne {
            delta_pic_order_always_zero_flag,
            offset_for_non_ref_pic,
            offset_for_top_to_bottom_field,
            offsets_for_ref_frame,
        } => {
            let mut delta = [0; 2];
            if !delta_pic_order_always_zero_flag {
                delta[0] = se(bits, "delta_pic_order_cnt[0]")?;
                if both_fields {
                    delta[1] = se(bits, "delta_pic_order_cnt[1]")?;
                }
            }
            PocSyntax::Type1 {
                offset_for_non_ref_pic: *offset_for_non_ref_pic,
                offset_for_top_to_bottom: *offset_for_top_to_bottom_field,
                offsets_for_ref_frame: offsets_for_ref_frame.clone(),
                delta,
            }
        }
        PicOrderCntType::TypeTwo => PocSyntax::Type2,
    })
}

/// How many entries each reference list has. `ref_idx` is only coded when there
/// is more than one to choose between, so getting this wrong desynchronises the
/// entropy decoder at the first inter macroblock.
fn read_list_lengths(
    bits: &mut impl BitRead,
    kind: SliceKind,
    pps: &PicParameterSet,
) -> Result<[usize; 2], Error> {
    let lists = match kind {
        SliceKind::I => 0,
        SliceKind::P => 1,
        SliceKind::B => 2,
    };
    let mut less_one = [
        pps.num_ref_idx_l0_default_active_minus1,
        pps.num_ref_idx_l1_default_active_minus1,
    ];
    if lists > 0 && flag(bits, "num_ref_idx_active_override_flag")? {
        for less_one in &mut less_one[..lists] {
            *less_one = ue(bits, "num_ref_idx_active_minus1")?;
        }
    }
    let mut lengths = [0; 2];
    for (length, less_one) in lengths[..lists].iter_mut().zip(less_one) {
        if less_one > 31 {
            return Err(invalid(format!("a reference list of {less_one} + 1 entries")));
        }
        *length = less_one as usize + 1;
    }
    Ok(lengths)
}

/// `ref_pic_list_modification()` for a list with `active` entries.
fn read_list_mods(bits: &mut impl BitRead, active: usize) -> Result<Vec<RefListMod>, Error> {
    let mut mods = Vec::new();
    if !flag(bits, "ref_pic_list_modification_flag")? {
        return Ok(mods);
    }
    loop {
        let command = match ue(bits, "modification_of_pic_nums_idc")? {
            0 => RefListMod::Subtract(ue(bits, "abs_diff_pic_num_minus1")?),
            1 => RefListMod::Add(ue(bits, "abs_diff_pic_num_minus1")?),
            2 => RefListMod::LongTerm(ue(bits, "long_term_pic_num")?),
            3 => return Ok(mods),
            other => return Err(invalid(format!("modification_of_pic_nums_idc {other}"))),
        };
        mods.push(command);
        // Spec 7.4.3.1: no more commands than the list has entries, because
        // command i sets entry i. A corrupt or hostile stream can break that.
        if mods.len() > active {
            return Err(decode(format!(
                "ref_pic_list_modification carries more than {active} commands, one for each active reference index"
            )));
        }
    }
}

/// `pred_weight_table()`, spec 7.4.3.2.
///
/// The values are range-checked, because the multiplication relies on it.
fn read_weights(
    bits: &mut impl BitRead,
    lengths: [usize; 2],
    has_chroma: bool,
) -> Result<[WeightTable; 2], Error> {
    let mut denominator = |name: &'static str| match ue(bits, name)? {
        denominator @ 0..=7 => Ok(denominator as u8),
        other => Err(decode(format!("{name} {other} is outside 0..=7"))),
    };
    let luma_denom = denominator("luma_log2_weight_denom")?;
    let chroma_denom = match has_chroma {
        true => denominator("chroma_log2_weight_denom")?,
        false => 0,
    };
    let mut tables = [WeightTable::default(), WeightTable::default()];
    for (table, length) in tables.iter_mut().zip(lengths) {
        for _ in 0..length {
            table.luma.push(match flag(bits, "luma_weight_flag")? {
                true => Some(read_weight(bits, luma_denom)?),
                false => None,
            });
            table.chroma.push(match has_chroma && flag(bits, "chroma_weight_flag")? {
                true => Some([
                    read_weight(bits, chroma_denom)?,
                    read_weight(bits, chroma_denom)?,
                ]),
                false => None,
            });
        }
    }
    Ok(tables)
}

fn read_weight(bits: &mut impl BitRead, log2_denom: u8) -> Result<Weight, Error> {
    let mut component = || match se(bits, "prediction weight or offset")? {
        value @ -128..=127 => Ok(value),
        value => Err(decode(format!(
            "prediction weight or offset {value} is outside -128..=127"
        ))),
    };
    Ok(Weight {
        log2_denom,
        weight: component()?,
        offset: component()?,
    })
}

/// `dec_ref_pic_marking()`.
fn read_marking(bits: &mut impl BitRead, idr: bool) -> Result<RefMarking, Error> {
    if idr {
        // Not acted on: the output queue releases any held pictures in display
        // order at the start of the new sequence.
        flag(bits, "no_output_of_prior_pics_flag")?;
        return Ok(RefMarking::Idr {
            long_term: flag(bits, "long_term_reference_flag")?,
        });
    }
    if !flag(bits, "adaptive_ref_pic_marking_mode_flag")? {
        return Ok(RefMarking::SlidingWindow);
    }
    let mut ops = Vec::new();
    loop {
        ops.push(match ue(bits, "memory_management_control_operation")? {
            0 => return Ok(RefMarking::Adaptive(ops)),
            1 => MmcoOp::ShortTermUnused {
                difference_of_pic_nums_minus1: ue(bits, "difference_of_pic_nums_minus1")?,
            },
            2 => MmcoOp::LongTermUnused {
                long_term_pic_num: ue(bits, "long_term_pic_num")?,
            },
            3 => MmcoOp::ShortTermToLongTerm {
                difference_of_pic_nums_minus1: ue(bits, "difference_of_pic_nums_minus1")?,
                long_term_frame_idx: ue(bits, "long_term_frame_idx")?,
            },
            4 => MmcoOp::LongTermLimit {
                max_long_term_frame_idx_plus1: ue(bits, "max_long_term_frame_idx_plus1")?,
            },
            5 => MmcoOp::AllUnused,
            6 => MmcoOp::CurrentToLongTerm {
                long_term_frame_idx: ue(bits, "long_term_frame_idx")?,
            },
            other => {
                return Err(invalid(format!("memory_management_control_operation {other}")))
            }
        });
    }
}

fn read_deblocking(bits: &mut impl BitRead) -> Result<Deblocking, Error> {
    let disable_idc = ue(bits, "disable_deblocking_filter_idc")?;
    if disable_idc > 2 {
        return Err(invalid(format!("disable_deblocking_filter_idc {disable_idc}")));
    }
    let mut offsets = [0; 2];
    if disable_idc != 1 {
        for offset in &mut offsets {
            let half = se(bits, "deblocking offset")?;
            if !(-6..=6).contains(&half) {
                return Err(invalid(format!("a deblocking offset of {half}")));
            }
            *offset = half * 2;
        }
    }
    Ok(Deblocking {
        disable_idc: disable_idc as u8,
        alpha_offset: offsets[0],
        beta_offset: offsets[1],
    })
}

fn ue(bits: &mut impl BitRead, name: &'static str) -> Result<u32, Error> {
    bits.read_ue(name).map_err(unreadable)
}

fn se(bits: &mut impl BitRead, name: &'static str) -> Result<i32, Error> {
    bits.read_se(name).map_err(unreadable)
}

fn flag(bits: &mut impl BitRead, name: &'static str) -> Result<bool, Error> {
    bits.read_bool(name).map_err(unreadable)
}

fn unreadable(error: BitReaderError) -> Error {
    invalid(format!("{error:?}"))
}

fn invalid(what: impl std::fmt::Display) -> Error {
    decode(format!("invalid slice header: {what}"))
}

fn decode(message: impl Into<String>) -> Error {
    Error::Decode(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::annexb::nal_units;
    use h264_reader::nal::{Nal, RefNal};
    use h264_reader::rbsp::BitReader;

    const CAMERA_FIXTURE: &[u8] =
        include_bytes!("../../../tests/fixtures/tapo-1080p-cabac-8x8.h264");

    /// The camera's parameter sets after `change`, which has 4 bits of
    /// `frame_num`, order count type 2 and CABAC.
    fn context(change: impl Fn(&mut SeqParameterSet, &mut PicParameterSet)) -> Context {
        let nal = |kind: u8| {
            nal_units(CAMERA_FIXTURE)
                .find(|nal| nal.first().is_some_and(|header| header & 0x1f == kind))
                .map(|nal| RefNal::new(nal, &[], true))
                .expect("a parameter set")
        };
        let mut sps = SeqParameterSet::from_bits(nal(7).rbsp_bits()).unwrap();
        let mut context = Context::default();
        context.put_seq_param_set(sps.clone());
        let mut pps = PicParameterSet::from_bits(&context, nal(8).rbsp_bits()).unwrap();
        sps.log2_max_frame_num_minus4 = 0;
        sps.pic_order_cnt = PicOrderCntType::TypeTwo;
        pps.num_ref_idx_l0_default_active_minus1 = 0;
        pps.num_ref_idx_l1_default_active_minus1 = 0;
        pps.pic_init_qp_minus26 = 0;
        change(&mut sps, &mut pps);
        context.put_seq_param_set(sps);
        context.put_pic_param_set(pps);
        context
    }

    /// Reads a header written as words: `u` and bits, `e` and the value of an
    /// unsigned Exp-Golomb code, `s` and that of a signed one.
    fn read(context: &Context, nal: u8, words: &str) -> Result<SliceHeader, Error> {
        let code = |value: i64| {
            let digits = format!("{:b}", value + 1);
            "0".repeat(digits.len() - 1) + &digits
        };
        let mut bits = String::new();
        for word in words.split_whitespace() {
            let (kind, value) = word.split_at(1);
            let number = value.parse::<i64>();
            bits += &match kind {
                "u" => value.to_string(),
                "e" => code(number.unwrap()),
                _ => code(number.map(|n| if n > 0 { 2 * n - 1 } else { -2 * n }).unwrap()),
            };
        }
        // Some slice data, and the stop bit.
        bits += "0101";
        let bytes: Vec<u8> = bits
            .into_bytes()
            .chunks(8)
            .map(|byte| byte.iter().fold(0, |sum, bit| sum * 2 + (bit - b'0')) << (8 - byte.len()))
            .collect();
        let mut reader = BitReader::new(&bytes[..]);
        SliceHeader::read(context, &mut reader, NalHeader::new(nal).unwrap()).map(|read| read.0)
    }

    const REFERENCE: u8 = 0x41;
    const DISPOSABLE: u8 = 0x01;
    const IDR: u8 = 0x65;

    fn message(result: Result<SliceHeader, Error>) -> String {
        result.map(|_| ()).unwrap_err().to_string()
    }

    #[test]
    fn a_p_slice_header_is_read_to_its_end() {
        let context = context(|_, _| ());
        let header = read(
            &context,
            REFERENCE,
            // The list has 3 entries; no changes; sliding window.
            "e7 e5 e0 u0101  u1 e2  u0  u0  e1 s-3 e0 s-2 s6",
        )
        .unwrap();
        assert_eq!((header.first_mb, header.kind, header.frame_num), (7, SliceKind::P, 5));
        assert_eq!(header.structure, Structure::Frame);
        assert_eq!(header.num_ref_idx, [3, 0]);
        assert_eq!(header.marking, RefMarking::SlidingWindow);
        assert_eq!((header.cabac_init_idc, header.slice_qp), (1, 23));
        let deblocking = Deblocking { disable_idc: 0, alpha_offset: -4, beta_offset: 12 };
        assert_eq!(header.deblocking, deblocking);
        assert!(header.weights.is_none() && !header.switching);
    }

    #[test]
    fn every_marking_operation_is_read() {
        let context = context(|_, _| ());
        let marking = |nal, words: &str| {
            read(&context, nal, &format!("e0 e7 e0 u0000 {words} s0 e1")).map(|read| read.marking)
        };
        assert_eq!(
            marking(REFERENCE, "u1 e1 e9 e2 e8 e3 e7 e6 e4 e5 e5 e6 e4 e0").unwrap(),
            RefMarking::Adaptive(vec![
                MmcoOp::ShortTermUnused { difference_of_pic_nums_minus1: 9 },
                MmcoOp::LongTermUnused { long_term_pic_num: 8 },
                MmcoOp::ShortTermToLongTerm {
                    difference_of_pic_nums_minus1: 7,
                    long_term_frame_idx: 6
                },
                MmcoOp::LongTermLimit { max_long_term_frame_idx_plus1: 5 },
                MmcoOp::AllUnused,
                MmcoOp::CurrentToLongTerm { long_term_frame_idx: 4 },
            ])
        );
        assert_eq!(marking(DISPOSABLE, "").unwrap(), RefMarking::None);
        assert_eq!(marking(IDR, "e3 u01").unwrap(), RefMarking::Idr { long_term: true });
        assert_eq!(marking(IDR, "e3 u10").unwrap(), RefMarking::Idr { long_term: false });
        assert!(marking(REFERENCE, "u1 e7").is_err());
    }

    #[test]
    fn list_modifications_are_read_up_to_the_length_of_the_list() {
        let context = context(|_, _| ());
        let mods = |lengths: &str, mods: &str| {
            let words = format!("e0 e6 e0 u0000 u1  u1 {lengths} {mods} e0 s0 e1");
            read(&context, DISPOSABLE, &words)
        };
        let both = mods("e2 e0", "u1 e0 e4 e1 e5 e2 e6 e3  u1 e2 e0 e3").unwrap();
        assert_eq!(both.num_ref_idx, [3, 1]);
        assert_eq!(both.list_mods, [
            vec![RefListMod::Subtract(4), RefListMod::Add(5), RefListMod::LongTerm(6)],
            vec![RefListMod::LongTerm(0)],
        ]);
        let long = message(mods("e1 e0", "u1 e0 e0 e0 e0 e0 e0 e3  u0"));
        assert!(long.contains("carries more than 2 commands"), "{long}");
        let unknown = message(mods("e1 e0", "u1 e4 e0 e3  u0"));
        assert!(unknown.contains("modification_of_pic_nums_idc 4"), "{unknown}");
        assert!(message(mods("e32 e0", "u0 u0")).contains("32 + 1 entries"));
    }

    #[test]
    fn a_b_slice_has_weights_for_both_lists() {
        let weighted = context(|_, pps| pps.weighted_bipred_idc = 1);
        let weights = |context: &Context, words: &str| {
            let words = format!("e0 e6 e0 u0000 u1  u1 e1 e0  u0 u0  {words} e0 s0 e1");
            read(context, DISPOSABLE, &words)
        };
        let [first, second] =
            weights(&weighted, "e3 e4  u1 s7 s-3 u0  u0 u1 s6 s1 s5 s-2  u1 s-128 s127 u0")
                .unwrap()
                .weights
                .unwrap();
        let luma = |weight, offset| Some(Weight { log2_denom: 3, weight, offset });
        let chroma = |weight, offset| Weight { log2_denom: 4, weight, offset };
        assert_eq!(first.luma, [luma(7, -3), None]);
        assert_eq!(first.chroma, [None, Some([chroma(6, 1), chroma(5, -2)])]);
        assert_eq!(second.luma, [luma(-128, 127)]);
        assert_eq!(second.chroma, [None]);

        for (words, problem) in [
            ("e8 e0", "luma_log2_weight_denom 8 is outside 0..=7"),
            ("e0 e8", "chroma_log2_weight_denom 8 is outside 0..=7"),
            ("e0 e0 u1 s128 s0", "128 is outside -128..=127"),
            ("e0 e0 u1 s0 s-129", "-129 is outside -128..=127"),
        ] {
            let got = message(weights(&weighted, words));
            assert!(got.contains(problem), "{got}");
        }
        // Implicit weights are not sent.
        let implicit = context(|_, pps| pps.weighted_bipred_idc = 2);
        assert!(weights(&implicit, "").unwrap().weights.is_none());
    }

    /// Headers of slices this decoder refuses are still read right, because
    /// copying a stream takes their order.
    #[test]
    fn other_slices_and_formats_are_read_too() {
        let grey = context(|sps, pps| {
            sps.chroma_info.chroma_format = ChromaFormat::Monochrome;
            pps.weighted_pred_flag = true;
        });
        let words = "e0 e5 e0 u0000 u0 u0  e2 u1 s1 s1  e2 s0 e1";
        let header = read(&grey, DISPOSABLE, words).unwrap();
        assert_eq!(header.cabac_init_idc, 2);
        assert_eq!(header.weights.unwrap()[0].chroma, [None]);
        let context = context(|_, _| ());
        let sp = read(&context, DISPOSABLE, "e0 e3 e0 u0000 u0 u0 e2 s1 u1 s4 e1").unwrap();
        assert!(sp.switching && sp.kind == SliceKind::P && sp.deblocking.disable_idc == 1);
        let si = read(&context, DISPOSABLE, "e0 e4 e0 u0000 s1 s4 e1").unwrap();
        assert!(si.switching && si.kind == SliceKind::I && si.deblocking.disable_idc == 1);
        assert!(read(&context, DISPOSABLE, "e0 e10 e0").is_err());
        assert!(message(read(&context, DISPOSABLE, "e0 e2 e9")).contains("parameter set 9"));
    }

    #[test]
    fn a_field_says_which_one_it_is_and_has_one_order_count() {
        let context = context(|sps, pps| {
            sps.frame_mbs_flags = FrameMbsFlags::Fields { mb_adaptive_frame_field_flag: false };
            sps.pic_order_cnt = PicOrderCntType::TypeZero { log2_max_pic_order_cnt_lsb_minus4: 0 };
            pps.bottom_field_pic_order_in_frame_present_flag = true;
        });
        let order = |field: &str| {
            let words = format!("e0 e7 e0 u0000 {field} s0 e1");
            let header = read(&context, DISPOSABLE, &words).unwrap();
            let PocSyntax::Type0 { max_lsb: 16, lsb, delta_bottom } = header.order else {
                panic!("{:?}", header.order);
            };
            (header.structure, lsb, delta_bottom)
        };
        assert_eq!(order("u0 u1001 s-1"), (Structure::Frame, 9, -1));
        assert_eq!(order("u10 u1001"), (Structure::Top, 9, 0));
        assert_eq!(order("u11 u1001"), (Structure::Bottom, 9, 0));
    }
}
