//! `hrd_parameters()`: the bit rates and buffer sizes a stream was made for.
//!
//! Written from ITU-T H.265 (09/2023), clauses E.2.2 and E.2.3 (syntax) and
//! E.3.2 and E.3.3 (semantics). No decoding process here uses the values;
//! they are read because more syntax elements follow them.

use super::bits::Bits;
use super::params::MAX_SUB_LAYERS;
use crate::Error;

/// `sub_layer_hrd_parameters()`: one value for each of the `CpbCnt`
/// delivery schedules.
#[derive(Debug, Clone, Default)]
pub struct SubLayerHrdParameters {
    pub bit_rate_value_minus1: Vec<u32>,
    pub cpb_size_value_minus1: Vec<u32>,
    pub cpb_size_du_value_minus1: Vec<u32>,
    pub bit_rate_du_value_minus1: Vec<u32>,
    pub cbr_flag: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct HrdParameters {
    pub nal_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters_present_flag: u8,
    pub sub_pic_hrd_params_present_flag: u8,
    pub tick_divisor_minus2: u8,
    pub du_cpb_removal_delay_increment_length_minus1: u8,
    pub sub_pic_cpb_params_in_pic_timing_sei_flag: u8,
    pub dpb_output_delay_du_length_minus1: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub cpb_size_du_scale: u8,
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub au_cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub fixed_pic_rate_general_flag: [u8; MAX_SUB_LAYERS],
    pub fixed_pic_rate_within_cvs_flag: [u8; MAX_SUB_LAYERS],
    pub elemental_duration_in_tc_minus1: [u16; MAX_SUB_LAYERS],
    pub low_delay_hrd_flag: [u8; MAX_SUB_LAYERS],
    pub cpb_cnt_minus1: [u8; MAX_SUB_LAYERS],
    /// One entry per sub-layer, or none when the flag above is 0.
    pub nal_sub_layer_hrd_parameters: Vec<SubLayerHrdParameters>,
    pub vcl_sub_layer_hrd_parameters: Vec<SubLayerHrdParameters>,
}

impl Default for HrdParameters {
    /// The values of E.3.2 for syntax elements that are not present.
    fn default() -> Self {
        HrdParameters {
            nal_hrd_parameters_present_flag: 0,
            vcl_hrd_parameters_present_flag: 0,
            sub_pic_hrd_params_present_flag: 0,
            tick_divisor_minus2: 0,
            du_cpb_removal_delay_increment_length_minus1: 0,
            sub_pic_cpb_params_in_pic_timing_sei_flag: 0,
            dpb_output_delay_du_length_minus1: 0,
            bit_rate_scale: 0,
            cpb_size_scale: 0,
            cpb_size_du_scale: 0,
            initial_cpb_removal_delay_length_minus1: 23,
            au_cpb_removal_delay_length_minus1: 23,
            dpb_output_delay_length_minus1: 23,
            fixed_pic_rate_general_flag: [0; MAX_SUB_LAYERS],
            fixed_pic_rate_within_cvs_flag: [0; MAX_SUB_LAYERS],
            elemental_duration_in_tc_minus1: [0; MAX_SUB_LAYERS],
            low_delay_hrd_flag: [0; MAX_SUB_LAYERS],
            cpb_cnt_minus1: [0; MAX_SUB_LAYERS],
            nal_sub_layer_hrd_parameters: Vec::new(),
            vcl_sub_layer_hrd_parameters: Vec::new(),
        }
    }
}

/// `hrd_parameters(commonInfPresentFlag, maxNumSubLayersMinus1)` (E.2.2).
///
/// `common` is `None` when `commonInfPresentFlag` is 1. When it is 0 the
/// elements all sub-layers share are not coded, and are those of the
/// `hrd_parameters()` before this one, given here.
pub fn parse_hrd_parameters(
    bits: &mut Bits,
    common: Option<&HrdParameters>,
    max_num_sub_layers_minus1: u8,
) -> Result<HrdParameters, Error> {
    let mut hrd = match common {
        Some(before) => HrdParameters {
            fixed_pic_rate_general_flag: [0; MAX_SUB_LAYERS],
            fixed_pic_rate_within_cvs_flag: [0; MAX_SUB_LAYERS],
            elemental_duration_in_tc_minus1: [0; MAX_SUB_LAYERS],
            low_delay_hrd_flag: [0; MAX_SUB_LAYERS],
            cpb_cnt_minus1: [0; MAX_SUB_LAYERS],
            nal_sub_layer_hrd_parameters: Vec::new(),
            vcl_sub_layer_hrd_parameters: Vec::new(),
            ..*before
        },
        None => parse_common(bits)?,
    };
    let sub_pic = hrd.sub_pic_hrd_params_present_flag != 0;
    for i in 0..=usize::from(max_num_sub_layers_minus1) {
        let general = bits.flag_subs("fixed_pic_rate_general_flag", &[i])?;
        hrd.fixed_pic_rate_general_flag[i] = general;
        // Inferred to be 1 when the rate is fixed in general.
        hrd.fixed_pic_rate_within_cvs_flag[i] = match general {
            0 => bits.flag_subs("fixed_pic_rate_within_cvs_flag", &[i])?,
            _ => 1,
        };
        if hrd.fixed_pic_rate_within_cvs_flag[i] != 0 {
            hrd.elemental_duration_in_tc_minus1[i] =
                bits.ue_in("elemental_duration_in_tc_minus1", &[i], 0..=2047)? as u16;
        } else {
            hrd.low_delay_hrd_flag[i] = bits.flag_subs("low_delay_hrd_flag", &[i])?;
        }
        if hrd.low_delay_hrd_flag[i] == 0 {
            hrd.cpb_cnt_minus1[i] = bits.ue_in("cpb_cnt_minus1", &[i], 0..=31)? as u8;
        }
        let cpb_cnt = usize::from(hrd.cpb_cnt_minus1[i]) + 1;
        if hrd.nal_hrd_parameters_present_flag != 0 {
            hrd.nal_sub_layer_hrd_parameters.push(parse_sub_layer(bits, cpb_cnt, sub_pic)?);
        }
        if hrd.vcl_hrd_parameters_present_flag != 0 {
            hrd.vcl_sub_layer_hrd_parameters.push(parse_sub_layer(bits, cpb_cnt, sub_pic)?);
        }
    }
    Ok(hrd)
}

/// The elements under `if( commonInfPresentFlag )`.
fn parse_common(bits: &mut Bits) -> Result<HrdParameters, Error> {
    let mut hrd = HrdParameters {
        nal_hrd_parameters_present_flag: bits.flag("nal_hrd_parameters_present_flag")?,
        vcl_hrd_parameters_present_flag: bits.flag("vcl_hrd_parameters_present_flag")?,
        ..HrdParameters::default()
    };
    if hrd.nal_hrd_parameters_present_flag == 0 && hrd.vcl_hrd_parameters_present_flag == 0 {
        return Ok(hrd);
    }
    let mut u = |width: usize, name: &str| bits.u(width, name).map(|value| value as u8);
    hrd.sub_pic_hrd_params_present_flag = u(1, "sub_pic_hrd_params_present_flag")?;
    let sub_pic = hrd.sub_pic_hrd_params_present_flag != 0;
    if sub_pic {
        hrd.tick_divisor_minus2 = u(8, "tick_divisor_minus2")?;
        hrd.du_cpb_removal_delay_increment_length_minus1 =
            u(5, "du_cpb_removal_delay_increment_length_minus1")?;
        hrd.sub_pic_cpb_params_in_pic_timing_sei_flag =
            u(1, "sub_pic_cpb_params_in_pic_timing_sei_flag")?;
        hrd.dpb_output_delay_du_length_minus1 = u(5, "dpb_output_delay_du_length_minus1")?;
    }
    hrd.bit_rate_scale = u(4, "bit_rate_scale")?;
    hrd.cpb_size_scale = u(4, "cpb_size_scale")?;
    if sub_pic {
        hrd.cpb_size_du_scale = u(4, "cpb_size_du_scale")?;
    }
    hrd.initial_cpb_removal_delay_length_minus1 =
        u(5, "initial_cpb_removal_delay_length_minus1")?;
    hrd.au_cpb_removal_delay_length_minus1 = u(5, "au_cpb_removal_delay_length_minus1")?;
    hrd.dpb_output_delay_length_minus1 = u(5, "dpb_output_delay_length_minus1")?;
    Ok(hrd)
}

/// `sub_layer_hrd_parameters()` (E.2.3).
fn parse_sub_layer(
    bits: &mut Bits,
    cpb_cnt: usize,
    sub_pic_hrd_params_present: bool,
) -> Result<SubLayerHrdParameters, Error> {
    let mut hrd = SubLayerHrdParameters::default();
    for i in 0..cpb_cnt {
        hrd.bit_rate_value_minus1.push(bits.ue_subs("bit_rate_value_minus1", &[i])?);
        hrd.cpb_size_value_minus1.push(bits.ue_subs("cpb_size_value_minus1", &[i])?);
        if sub_pic_hrd_params_present {
            hrd.cpb_size_du_value_minus1.push(bits.ue_subs("cpb_size_du_value_minus1", &[i])?);
            hrd.bit_rate_du_value_minus1.push(bits.ue_subs("bit_rate_du_value_minus1", &[i])?);
        }
        hrd.cbr_flag.push(bits.flag_subs("cbr_flag", &[i])?);
    }
    Ok(hrd)
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    #[test]
    fn the_common_part_carries_over_and_the_rest_does_not() {
        let mut w = BitWriter::new();
        // Both kinds, with sub-picture parameters.
        w.bit(1).bit(1).bit(1).u(8, 9).u(5, 3).bit(1).u(5, 4).u(4, 5).u(4, 6).u(4, 7);
        w.u(5, 20).u(5, 21).u(5, 22);
        // Sub-layer 0: fixed rate, two schedules; sub-layer 1: low delay.
        w.bit(1).ue(7).ue(1);
        for value in 0..4 {
            w.ue(10 + value).ue(20 + value).ue(30 + value).ue(40 + value).bit(value & 1);
        }
        w.bit(0).bit(0).bit(1);
        for value in 4..6 {
            w.ue(10 + value).ue(20 + value).ue(30 + value).ue(40 + value).bit(value & 1);
        }
        let written = w.finish();
        let first = parse_hrd_parameters(&mut Bits::new(&written, false), None, 1).unwrap();
        assert_eq!(first.fixed_pic_rate_within_cvs_flag[..2], [1, 0]);
        assert_eq!(first.elemental_duration_in_tc_minus1[0], 7);
        assert_eq!((first.low_delay_hrd_flag[1], first.cpb_cnt_minus1), (1, [1, 0, 0, 0, 0, 0, 0]));
        assert_eq!(first.nal_sub_layer_hrd_parameters.len(), 2);
        assert_eq!(first.nal_sub_layer_hrd_parameters[0].bit_rate_value_minus1, [10, 11]);
        assert_eq!(first.vcl_sub_layer_hrd_parameters[0].bit_rate_du_value_minus1, [42, 43]);
        assert_eq!(first.vcl_sub_layer_hrd_parameters[1].cpb_size_value_minus1, [25]);
        assert_eq!(first.vcl_sub_layer_hrd_parameters[1].cbr_flag, [1]);

        // A second one without the common part: one sub-layer, one schedule.
        let mut w = BitWriter::new();
        w.bit(0).bit(1).ue(0).ue(0);
        for _ in 0..2 {
            w.ue(1).ue(2).ue(3).ue(4).bit(0);
        }
        let mut bits = Bits::new(&w.finish(), false);
        let second = parse_hrd_parameters(&mut bits, Some(&first), 0).unwrap();
        assert_eq!((second.tick_divisor_minus2, second.cpb_size_du_scale), (9, 7));
        assert_eq!(second.dpb_output_delay_length_minus1, 22);
        assert_eq!(second.fixed_pic_rate_general_flag, [0; 7]);
        assert_eq!(second.fixed_pic_rate_within_cvs_flag[..2], [1, 0]);
        assert_eq!(second.low_delay_hrd_flag, [0; 7]);
        assert_eq!(second.nal_sub_layer_hrd_parameters.len(), 1);
    }

    #[test]
    fn absent_lengths_are_24_bits() {
        let mut w = BitWriter::new();
        w.bit(0).bit(0).bit(1).ue(0).ue(31);
        let mut bits = Bits::new(&w.finish(), false);
        let hrd = parse_hrd_parameters(&mut bits, None, 0).unwrap();
        assert_eq!(hrd.au_cpb_removal_delay_length_minus1, 23);
        assert!(hrd.nal_sub_layer_hrd_parameters.is_empty());
        // 33 schedules are one too many.
        let mut w = BitWriter::new();
        w.bit(0).bit(0).bit(1).ue(0).ue(32);
        assert!(parse_hrd_parameters(&mut Bits::new(&w.finish(), false), None, 0).is_err());
    }
}
