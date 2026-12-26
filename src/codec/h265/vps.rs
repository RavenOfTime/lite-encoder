//! The video parameter set.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.2.1 (syntax) and 7.4.3.1
//! (semantics). The extension for more than one layer (annex F) is skipped:
//! only the base layer is decoded here.

use super::bits::{Bits, Field};
use super::hrd::{parse_hrd_parameters, HrdParameters};
use super::nal::NalHeader;
use super::params::{parse_nal_header, MAX_DPB_SIZE, MAX_SUB_LAYERS};
use super::profile_tier_level::{parse_profile_tier_level, ProfileTierLevel};
use crate::Error;

#[derive(Debug, Clone, Default)]
pub struct Vps {
    pub nal_unit_header: NalHeader,
    pub vps_video_parameter_set_id: u8,
    pub vps_base_layer_internal_flag: u8,
    pub vps_base_layer_available_flag: u8,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: u8,
    pub profile_tier_level: ProfileTierLevel,
    pub vps_sub_layer_ordering_info_present_flag: u8,
    pub vps_max_dec_pic_buffering_minus1: [u32; MAX_SUB_LAYERS],
    pub vps_max_num_reorder_pics: [u32; MAX_SUB_LAYERS],
    pub vps_max_latency_increase_plus1: [u32; MAX_SUB_LAYERS],
    pub vps_max_layer_id: u8,
    pub vps_num_layer_sets_minus1: u16,
    /// `layer_id_included_flag[i][j]`. Layer set 0 is not coded: it is the
    /// base layer alone.
    pub layer_id_included_flag: Vec<Vec<u8>>,
    pub vps_timing_info_present_flag: u8,
    pub vps_num_units_in_tick: u32,
    pub vps_time_scale: u32,
    pub vps_poc_proportional_to_timing_flag: u8,
    pub vps_num_ticks_poc_diff_one_minus1: u32,
    pub vps_num_hrd_parameters: u16,
    pub hrd_layer_set_idx: Vec<u16>,
    pub cprms_present_flag: Vec<u8>,
    pub hrd_parameters: Vec<HrdParameters>,
    pub vps_extension_flag: u8,
}

/// The names under which a VPS or an SPS gives the needs of its sub-layers.
pub(super) struct SubLayerOrderingNames {
    pub max_dec_pic_buffering_minus1: &'static str,
    pub max_num_reorder_pics: &'static str,
    pub max_latency_increase_plus1: &'static str,
}

/// What it says, for every sub-layer.
#[derive(Default)]
pub(super) struct SubLayerOrdering {
    pub max_dec_pic_buffering_minus1: [u32; MAX_SUB_LAYERS],
    pub max_num_reorder_pics: [u32; MAX_SUB_LAYERS],
    pub max_latency_increase_plus1: [u32; MAX_SUB_LAYERS],
}

/// The loop over sub-layers that a VPS and an SPS share. When
/// `info_present` is false only the highest sub-layer is coded, and those
/// below it are the same.
pub(super) fn parse_sub_layer_ordering(
    bits: &mut Bits,
    names: &SubLayerOrderingNames,
    info_present: bool,
    max_sub_layers_minus1: u8,
) -> Result<SubLayerOrdering, Error> {
    let highest = usize::from(max_sub_layers_minus1);
    let first = if info_present { 0 } else { highest };
    let mut out = SubLayerOrdering::default();
    for i in first..=highest {
        let pictures =
            bits.ue_in(names.max_dec_pic_buffering_minus1, &[i], 0..=MAX_DPB_SIZE - 1)?;
        out.max_dec_pic_buffering_minus1[i] = pictures;
        out.max_num_reorder_pics[i] = bits.ue_in(names.max_num_reorder_pics, &[i], 0..=pictures)?;
        out.max_latency_increase_plus1[i] = bits.ue_subs(names.max_latency_increase_plus1, &[i])?;
    }
    for values in [
        &mut out.max_dec_pic_buffering_minus1,
        &mut out.max_num_reorder_pics,
        &mut out.max_latency_increase_plus1,
    ] {
        let coded = values[first];
        values[..first].fill(coded);
    }
    Ok(out)
}

/// `video_parameter_set_rbsp()` (7.3.2.1), with its NAL unit header.
pub fn parse_vps(nal: &[u8], trace: bool) -> Result<(Vps, Vec<Field>), Error> {
    let mut bits = Bits::new(nal, trace);
    let bits = &mut bits;
    let mut vps = Vps { nal_unit_header: parse_nal_header(bits, Some(32))?, ..Vps::default() };
    vps.vps_video_parameter_set_id = bits.u(4, "vps_video_parameter_set_id")? as u8;
    vps.vps_base_layer_internal_flag = bits.flag("vps_base_layer_internal_flag")?;
    vps.vps_base_layer_available_flag = bits.flag("vps_base_layer_available_flag")?;
    vps.vps_max_layers_minus1 = bits.u(6, "vps_max_layers_minus1")? as u8;
    vps.vps_max_sub_layers_minus1 =
        bits.u_in(3, "vps_max_sub_layers_minus1", &[], 0..=MAX_SUB_LAYERS as u32 - 1)? as u8;
    vps.vps_temporal_id_nesting_flag = bits.flag("vps_temporal_id_nesting_flag")?;
    bits.u(16, "vps_reserved_0xffff_16bits")?;
    vps.profile_tier_level = parse_profile_tier_level(bits, true, vps.vps_max_sub_layers_minus1)?;

    vps.vps_sub_layer_ordering_info_present_flag =
        bits.flag("vps_sub_layer_ordering_info_present_flag")?;
    let ordering = parse_sub_layer_ordering(
        bits,
        &SubLayerOrderingNames {
            max_dec_pic_buffering_minus1: "vps_max_dec_pic_buffering_minus1",
            max_num_reorder_pics: "vps_max_num_reorder_pics",
            max_latency_increase_plus1: "vps_max_latency_increase_plus1",
        },
        vps.vps_sub_layer_ordering_info_present_flag != 0,
        vps.vps_max_sub_layers_minus1,
    )?;
    vps.vps_max_dec_pic_buffering_minus1 = ordering.max_dec_pic_buffering_minus1;
    vps.vps_max_num_reorder_pics = ordering.max_num_reorder_pics;
    vps.vps_max_latency_increase_plus1 = ordering.max_latency_increase_plus1;

    vps.vps_max_layer_id = bits.u_in(6, "vps_max_layer_id", &[], 0..=62)? as u8;
    vps.vps_num_layer_sets_minus1 =
        bits.ue_in("vps_num_layer_sets_minus1", &[], 0..=1023)? as u16;
    let layers = usize::from(vps.vps_max_layer_id) + 1;
    vps.layer_id_included_flag.push((0..layers).map(|j| u8::from(j == 0)).collect());
    for i in 1..=usize::from(vps.vps_num_layer_sets_minus1) {
        let set: Result<Vec<u8>, Error> =
            (0..layers).map(|j| bits.flag_subs("layer_id_included_flag", &[i, j])).collect();
        vps.layer_id_included_flag.push(set?);
    }

    vps.vps_timing_info_present_flag = bits.flag("vps_timing_info_present_flag")?;
    if vps.vps_timing_info_present_flag != 0 {
        parse_timing(bits, &mut vps)?;
    }

    vps.vps_extension_flag = bits.flag("vps_extension_flag")?;
    if vps.vps_extension_flag != 0 {
        bits.extension_data()?;
    }
    bits.rbsp_trailing_bits()?;
    Ok((vps, bits.take_trace()))
}

/// The elements under `if( vps_timing_info_present_flag )`.
fn parse_timing(bits: &mut Bits, vps: &mut Vps) -> Result<(), Error> {
    vps.vps_num_units_in_tick = bits.u(32, "vps_num_units_in_tick")?;
    vps.vps_time_scale = bits.u(32, "vps_time_scale")?;
    vps.vps_poc_proportional_to_timing_flag = bits.flag("vps_poc_proportional_to_timing_flag")?;
    if vps.vps_poc_proportional_to_timing_flag != 0 {
        vps.vps_num_ticks_poc_diff_one_minus1 = bits.ue("vps_num_ticks_poc_diff_one_minus1")?;
    }
    let last_set = u32::from(vps.vps_num_layer_sets_minus1);
    vps.vps_num_hrd_parameters =
        bits.ue_in("vps_num_hrd_parameters", &[], 0..=last_set + 1)? as u16;
    // Layer set 0 is the base layer, which has no HRD parameters here when
    // something outside the bitstream supplies it.
    let first_set = if vps.vps_base_layer_internal_flag != 0 { 0 } else { 1 };
    for i in 0..usize::from(vps.vps_num_hrd_parameters) {
        let set = bits.ue_subs("hrd_layer_set_idx", &[i])?;
        if !(first_set..=last_set).contains(&set) {
            return Err(Error::Demux(format!(
                "H.265 hrd_layer_set_idx[{i}] is {set}, allowed are {first_set} to {last_set}"
            )));
        }
        vps.hrd_layer_set_idx.push(set as u16);
        let common_present = match i {
            0 => 1,
            _ => bits.flag_subs("cprms_present_flag", &[i])?,
        };
        vps.cprms_present_flag.push(common_present);
        let common = vps.hrd_parameters.last().filter(|_| common_present == 0);
        let hrd = parse_hrd_parameters(bits, common, vps.vps_max_sub_layers_minus1)?;
        vps.hrd_parameters.push(hrd);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    /// A VPS up to `vps_max_layer_id`, for `sub_layers`, Main profile.
    fn start(sub_layers: u32) -> BitWriter {
        let mut w = BitWriter::new();
        w.u(4, 3).bit(1).bit(1).u(6, 0).u(3, sub_layers - 1).bit(1).u(16, 0xffff);
        w.u(8, 1).u(32, 0x6000_0000).u(32, 0x9000_0000).u(16, 0).u(8, 93);
        if sub_layers > 1 {
            w.u(16, 0);
        }
        w
    }

    #[test]
    fn a_vps_with_layer_sets_and_hrd_parameters() {
        let mut w = start(3);
        w.bit(1).ue(1).ue(0).ue(5).ue(2).ue(1).ue(6).ue(4).ue(2).ue(7);
        w.u(6, 2).ue(2).u(3, 0b101).u(3, 0b110);
        w.bit(1).u(32, 1001).u(32, 24000).bit(1).ue(8);
        w.ue(2);
        // Set 0, no HRD kinds, then three sub-layers of a fixed rate.
        w.ue(0).u(2, 0);
        for i in 0..3 {
            w.bit(1).ue(i).ue(0);
        }
        // Set 2, common part not repeated.
        w.ue(2).bit(0);
        for i in 0..3 {
            w.bit(1).ue(i + 3).ue(0);
        }
        w.bit(1).u(5, 0b10110).trailing();
        let (vps, fields) = parse_vps(&w.nal(32), true).unwrap();
        assert_eq!(vps.vps_video_parameter_set_id, 3);
        assert_eq!(vps.vps_max_dec_pic_buffering_minus1[..4], [1, 2, 4, 0]);
        assert_eq!(vps.vps_max_num_reorder_pics[..3], [0, 1, 2]);
        assert_eq!(vps.vps_max_latency_increase_plus1[..3], [5, 6, 7]);
        let sets = [vec![1, 0, 0], vec![1, 0, 1], vec![1, 1, 0]];
        assert_eq!(vps.layer_id_included_flag, sets);
        assert_eq!((vps.vps_num_units_in_tick, vps.vps_time_scale), (1001, 24000));
        assert_eq!(vps.vps_num_ticks_poc_diff_one_minus1, 8);
        assert_eq!((&vps.hrd_layer_set_idx[..], &vps.cprms_present_flag[..]), (&[0, 2][..], &[1, 0][..]));
        assert_eq!(vps.hrd_parameters[1].elemental_duration_in_tc_minus1[..3], [3, 4, 5]);
        assert_eq!(fields.iter().filter(|f| f.name == "extension_data").count(), 5);
        assert_eq!(fields.iter().rfind(|f| f.value == 1).unwrap().name, "rbsp_stop_one_bit");
    }

    #[test]
    fn one_set_of_values_counts_for_all_sub_layers() {
        let mut w = start(4);
        w.bit(0).ue(4).ue(2).ue(9).u(6, 0).ue(0).bit(0).bit(0).trailing();
        let (vps, _) = parse_vps(&w.nal(32), false).unwrap();
        assert_eq!(vps.vps_max_dec_pic_buffering_minus1, [4, 4, 4, 4, 0, 0, 0]);
        assert_eq!(vps.vps_max_num_reorder_pics, [2, 2, 2, 2, 0, 0, 0]);
        assert_eq!(vps.vps_max_latency_increase_plus1, [9, 9, 9, 9, 0, 0, 0]);
    }

    #[test]
    fn values_out_of_range_are_refused() {
        let with = |edit: &dyn Fn(&mut BitWriter)| {
            let mut w = start(1);
            edit(&mut w);
            parse_vps(&w.trailing().nal(32), false).map(|_| ())
        };
        let end = |w: &mut BitWriter| {
            w.ue(0).u(6, 0).ue(0).bit(0).bit(0);
        };
        assert!(with(&|w| { w.bit(1).ue(15).ue(15); end(w) }).is_ok());
        // More than 16 pictures, or more to reorder than there are.
        assert!(with(&|w| { w.bit(1).ue(16).ue(0); end(w) }).is_err());
        assert!(with(&|w| { w.bit(1).ue(2).ue(3); end(w) }).is_err());
        // HRD parameters for a layer set that is not there.
        assert!(with(&|w| {
            w.bit(1).ue(0).ue(0).ue(0).u(6, 0).ue(0).bit(1).u(32, 1).u(32, 25).bit(0);
            w.ue(1).ue(1).u(2, 0).bit(1).ue(0).ue(0).bit(0);
        })
        .is_err());
        // 1024 layer sets, but not one more.
        assert!(with(&|w| {
            w.bit(1).ue(0).ue(0).ue(0).u(6, 0).ue(1024);
            (0..1100).for_each(|_| { w.bit(0); });
        })
        .is_err());
    }
}
