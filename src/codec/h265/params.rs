//! H.265 parameter sets: their ids, and the sets seen so far.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.1.2 (NAL unit header) and
//! 7.4.2.4.2 (when a set takes the place of another). Each set has a module
//! of its own, and what they share too; everything is named here, so users
//! need not know which is where. Every count and size is range-checked
//! before anything is allocated or indexed with it.

use super::bits::{Bits, Field};
use super::nal::NalHeader;
use crate::Error;

pub use super::hrd::{parse_hrd_parameters, HrdParameters, SubLayerHrdParameters};
pub use super::pps::{parse_pps, Pps};
pub use super::profile_tier_level::{parse_profile_tier_level, Profile, ProfileTierLevel};
pub use super::ref_pic_set::{parse_st_ref_pic_set, StRefPicSet};
pub use super::scaling_list::{parse_scaling_list_data, ScalingList};
pub use super::sps::{parse_sps, Sps};
pub use super::vps::{parse_vps, Vps};
pub use super::vui::{parse_vui_parameters, Vui};

/// Sub-layers of a stream: `sps_max_sub_layers_minus1` is 0 to 6 (7.4.3.2.1).
pub const MAX_SUB_LAYERS: usize = 7;
/// `vps_video_parameter_set_id` is 4 bits (7.3.2.1).
pub const MAX_VPS_COUNT: usize = 16;
/// `sps_seq_parameter_set_id` is 0 to 15 (7.4.3.2.1).
pub const MAX_SPS_COUNT: usize = 16;
/// `pps_pic_parameter_set_id` is 0 to 63 (7.4.3.3.1).
pub const MAX_PPS_COUNT: usize = 64;
/// The largest `MaxDpbSize` of any level (A.4.2): pictures the decoded
/// picture buffer holds, the current one included.
pub const MAX_DPB_SIZE: u32 = 16;

/// `nal_unit_header()` (7.3.1.2). Refuses another type than `expected`.
pub(crate) fn parse_nal_header(bits: &mut Bits, expected: Option<u8>) -> Result<NalHeader, Error> {
    bits.fixed(1, "forbidden_zero_bit", 0)?;
    let kind = bits.u_subs(6, "nal_unit_type", &[])? as u8;
    if let Some(expected) = expected {
        if kind != expected {
            return Err(Error::Demux(format!(
                "nal_unit_type is {kind}, expected {expected}"
            )));
        }
    }
    let layer = bits.u_in(6, "nuh_layer_id", &[], 0..=62)? as u8;
    let temporal = bits.u_in(3, "nuh_temporal_id_plus1", &[], 1..=7)? as u8;
    Ok(NalHeader {
        forbidden_zero_bit: 0,
        nal_unit_type: kind,
        nuh_layer_id: layer,
        nuh_temporal_id_plus1: temporal,
    })
}

/// Parameter sets seen so far, replaced by id as a decoder does.
pub struct ParameterSets {
    pub vps: Vec<Option<Vps>>,
    pub sps: Vec<Option<Sps>>,
    pub pps: Vec<Option<Pps>>,
    // SPS NAL units seen before their VPS, and PPS NAL units seen before
    // their SPS. Parsing checks each against the set it refers to, so they
    // wait here until that set arrives.
    pending_sps: Vec<Vec<u8>>,
    pending_pps: Vec<Vec<u8>>,
}

impl Default for ParameterSets {
    fn default() -> Self {
        ParameterSets {
            vps: vec![None; MAX_VPS_COUNT],
            sps: vec![None; MAX_SPS_COUNT],
            pps: vec![None; MAX_PPS_COUNT],
            pending_sps: Vec::new(),
            pending_pps: Vec::new(),
        }
    }
}

impl ParameterSets {
    pub fn new() -> Self {
        ParameterSets::default()
    }

    /// Parse one layer-0 VPS, SPS or PPS and replace the stored set with the
    /// same id. Other NAL unit types are ignored.
    pub fn parse_nal(&mut self, nal: &[u8]) -> Result<(), Error> {
        match base_layer_type(nal) {
            Some(32) => {
                let (vps, _) = parse_vps(nal, false)?;
                let id = vps.vps_video_parameter_set_id;
                self.vps[usize::from(id)] = Some(vps);
                for sps in take_waiting(&mut self.pending_sps, |nal| Ok(sps_vps_id(nal)? == id))? {
                    self.parse_nal(&sps)?;
                }
            }
            Some(33) => {
                let vps = self.vps[usize::from(sps_vps_id(nal)?)].as_ref();
                if vps.is_none() {
                    keep_waiting(&mut self.pending_sps, nal, MAX_SPS_COUNT);
                    return Ok(());
                }
                let (sps, _) = parse_sps(nal, vps, false)?;
                let id = sps.sps_seq_parameter_set_id;
                self.sps[usize::from(id)] = Some(sps);
                for pps in take_waiting(&mut self.pending_pps, |nal| Ok(pps_ids(nal)?.1 == id))? {
                    self.parse_nal(&pps)?;
                }
            }
            Some(34) => {
                let sps = self.sps[usize::from(pps_ids(nal)?.1)].as_ref();
                if sps.is_none() {
                    keep_waiting(&mut self.pending_pps, nal, MAX_PPS_COUNT);
                    return Ok(());
                }
                let (pps, _) = parse_pps(nal, sps, false)?;
                let id = usize::from(pps.pps_pic_parameter_set_id);
                self.pps[id] = Some(pps);
            }
            _ => {}
        }
        Ok(())
    }
}

/// The type of a NAL unit of layer 0, `None` for one of another layer or
/// one too short for a header.
fn base_layer_type(nal: &[u8]) -> Option<u8> {
    let header = NalHeader::parse(nal)?;
    (header.nuh_layer_id == 0).then_some(header.nal_unit_type)
}

/// Add a set to the ones waiting for the set they refer to.
///
/// The same sets can come again at every keyframe, so a repeat takes the
/// place of the earlier copy. A stream has no more than `limit` ids, so the
/// oldest goes when there are more: a damaged stream cannot pile them up.
fn keep_waiting(pending: &mut Vec<Vec<u8>>, nal: &[u8], limit: usize) {
    pending.retain(|waiting| waiting != nal);
    if pending.len() >= limit {
        pending.remove(0);
    }
    pending.push(nal.to_vec());
}

/// Take out the sets whose wait is over, in the order they came.
fn take_waiting(
    pending: &mut Vec<Vec<u8>>,
    is_ready: impl Fn(&[u8]) -> Result<bool, Error>,
) -> Result<Vec<Vec<u8>>, Error> {
    let mut ready = Vec::new();
    let mut i = 0;
    while i < pending.len() {
        if is_ready(&pending[i])? {
            ready.push(pending.remove(i));
        } else {
            i += 1;
        }
    }
    Ok(ready)
}

/// The `sps_video_parameter_set_id` of an SPS NAL unit: the first thing
/// after the NAL unit header.
pub fn sps_vps_id(nal: &[u8]) -> Result<u8, Error> {
    let mut bits = Bits::new(first_bytes(nal), false);
    parse_nal_header(&mut bits, Some(33))?;
    Ok(bits.u(4, "sps_video_parameter_set_id")? as u8)
}

/// The PPS id and SPS id of a PPS NAL unit, which come first in it.
pub fn pps_ids(nal: &[u8]) -> Result<(u8, u8), Error> {
    let mut bits = Bits::new(first_bytes(nal), false);
    parse_nal_header(&mut bits, Some(34))?;
    let pps_id = bits.ue_in("pps_pic_parameter_set_id", &[], 0..=MAX_PPS_COUNT as u32 - 1)?;
    let sps_id = bits.ue_in("pps_seq_parameter_set_id", &[], 0..=MAX_SPS_COUNT as u32 - 1)?;
    Ok((pps_id as u8, sps_id as u8))
}

/// Enough of a NAL unit to read its header and the ids after it.
fn first_bytes(nal: &[u8]) -> &[u8] {
    &nal[..nal.len().min(16)]
}

/// Parse one layer-0 VPS, SPS or PPS with tracing, updating `sets` on
/// success. Returns the title of the set and its fields, or `None` for
/// another NAL unit type or another layer. Unlike [`ParameterSets::parse_nal`]
/// it does not wait for a missing set but reports it.
pub fn dump_parameter_set(
    nal: &[u8],
    sets: &mut ParameterSets,
) -> Result<Option<(&'static str, Vec<Field>)>, Error> {
    match base_layer_type(nal) {
        Some(32) => {
            let (vps, fields) = parse_vps(nal, true)?;
            let id = usize::from(vps.vps_video_parameter_set_id);
            sets.vps[id] = Some(vps);
            Ok(Some(("Video Parameter Set", fields)))
        }
        Some(33) => {
            let vps = sets.vps[usize::from(sps_vps_id(nal)?)].as_ref();
            let (sps, fields) = parse_sps(nal, vps, true)?;
            let id = usize::from(sps.sps_seq_parameter_set_id);
            sets.sps[id] = Some(sps);
            Ok(Some(("Sequence Parameter Set", fields)))
        }
        Some(34) => {
            let sps = sets.sps[usize::from(pps_ids(nal)?.1)].as_ref();
            let (pps, fields) = parse_pps(nal, sps, true)?;
            let id = usize::from(pps.pps_pic_parameter_set_id);
            sets.pps[id] = Some(pps);
            Ok(Some(("Picture Parameter Set", fields)))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer-0 NAL unit of the given type.
    fn nal(kind: u8, payload: &[u8]) -> Vec<u8> {
        [&[kind << 1, 1][..], payload].concat()
    }

    #[test]
    fn sets_without_their_parent_do_not_pile_up() {
        let mut sets = ParameterSets::new();
        for _ in 0..200 {
            // An SPS for VPS 1 and a PPS for SPS 1, neither of which comes.
            sets.parse_nal(&nal(33, &[0x10, 0xaa])).unwrap();
            sets.parse_nal(&nal(34, &[0xa8, 0xaa])).unwrap();
            assert_eq!((sets.pending_sps.len(), sets.pending_pps.len()), (1, 1));
        }
        for value in 1..=200u8 {
            sets.parse_nal(&nal(33, &[0x10, value])).unwrap();
            sets.parse_nal(&nal(34, &[0xa8, value])).unwrap();
        }
        assert_eq!(sets.pending_sps.len(), MAX_SPS_COUNT);
        assert_eq!(sets.pending_pps.len(), MAX_PPS_COUNT);
        assert_eq!(sets.pending_sps.last(), Some(&nal(33, &[0x10, 200])));
    }
}
