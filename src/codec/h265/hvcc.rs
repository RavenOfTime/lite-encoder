//! The H.265 decoder configuration record (`hvcC`) and Annex B reframing.
//!
//! Decision 4 and decision 5: build the record from the stream's layer-0
//! VPS, SPS and PPS NAL units with every header field worked out exactly as
//! ffmpeg's `libavformat/hevc.c` does; decide array completeness from
//! whether any parameter set id is redefined; reframe access units between
//! four-byte start codes and four-byte length prefixes.

use super::annexb::nal_units;
use super::nal::NalHeader;
use super::params::{parse_pps, parse_sps, parse_vps, ProfileTierLevel};
use crate::Error;

const START_CODE: [u8; 4] = [0, 0, 0, 1];
const MIN_RECORD_LEN: usize = 23;
const MAX_SPATIAL_SEGMENTATION: u16 = 4096;

/// One `hvcC` array of NAL units of one type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Array {
    pub completeness: bool,
    pub nal_unit_type: u8,
    pub nals: Vec<Vec<u8>>,
}

/// A parsed `hvcC` record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub configuration_version: u8,
    pub general_profile_space: u8,
    pub general_tier_flag: u8,
    pub general_profile_idc: u8,
    pub general_profile_compatibility_flags: u32,
    pub general_constraint_indicator_flags: u64,
    pub general_level_idc: u8,
    pub min_spatial_segmentation_idc: u16,
    pub parallelism_type: u8,
    pub chroma_format: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub avg_frame_rate: u16,
    pub constant_frame_rate: u8,
    pub num_temporal_layers: u8,
    pub temporal_id_nested: u8,
    pub length_size_minus_one: u8,
    pub arrays: Vec<Array>,
}

/// Whether `extra_data` is an `hvcC` configuration record rather than
/// Annex B parameter sets. A record opens with `configurationVersion` 1;
/// Annex B extra data always opens with a start code's zero byte.
pub fn is_record(extra_data: &[u8]) -> bool {
    extra_data.len() >= MIN_RECORD_LEN && extra_data[0] == 1
}

fn be16(data: &[u8], pos: usize) -> Option<u16> {
    Some(u16::from_be_bytes(data.get(pos..pos + 2)?.try_into().ok()?))
}

/// Parse an `hvcC` record.
pub fn parse_record(record: &[u8]) -> Result<Record, Error> {
    if !is_record(record) {
        return Err(Error::Demux(
            "not an hvcC configuration record".into(),
        ));
    }
    let b = record;
    let configuration_version = b[0];
    if configuration_version != 1 {
        return Err(Error::Demux(format!(
            "hvcC configurationVersion {configuration_version} is not 1"
        )));
    }
    let general_profile_space = b[1] >> 6;
    let general_tier_flag = (b[1] >> 5) & 1;
    let general_profile_idc = b[1] & 0x1f;
    let general_profile_compatibility_flags =
        u32::from_be_bytes([b[2], b[3], b[4], b[5]]);
    let mut constraint = 0u64;
    for &byte in &b[6..12] {
        constraint = (constraint << 8) | u64::from(byte);
    }
    let general_level_idc = b[12];
    let min_spatial_segmentation_idc = be16(b, 13).ok_or_else(|| {
        Error::Demux("truncated hvcC record".into())
    })? & 0x0fff;
    let parallelism_type = b[15] & 3;
    let chroma_format = b[16] & 3;
    let bit_depth_luma_minus8 = b[17] & 7;
    let bit_depth_chroma_minus8 = b[18] & 7;
    let avg_frame_rate = be16(b, 19).unwrap_or(0);
    let constant_frame_rate = b[21] >> 6;
    let num_temporal_layers = (b[21] >> 3) & 7;
    let temporal_id_nested = (b[21] >> 2) & 1;
    let length_size_minus_one = b[21] & 3;
    let num_arrays = usize::from(b[22]);
    let mut pos = 23usize;
    let mut arrays = Vec::with_capacity(num_arrays.min(32));
    for _ in 0..num_arrays {
        let header = *b.get(pos).ok_or_else(|| {
            Error::Demux("hvcC array header is truncated".into())
        })?;
        let completeness = header >> 7 != 0;
        let nal_unit_type = header & 0x3f;
        let count = usize::from(be16(b, pos + 1).ok_or_else(|| {
            Error::Demux("hvcC array header is truncated".into())
        })?);
        pos += 3;
        let mut nals = Vec::new();
        for _ in 0..count {
            let len = usize::from(be16(b, pos).ok_or_else(|| {
                Error::Demux("hvcC array NAL length is truncated".into())
            })?);
            pos += 2;
            let end = pos.checked_add(len).ok_or_else(|| {
                Error::Demux("hvcC array NAL length overflows".into())
            })?;
            let nal = b.get(pos..end).ok_or_else(|| {
                Error::Demux("hvcC array NAL unit overruns the record".into())
            })?;
            nals.push(nal.to_vec());
            pos = end;
        }
        arrays.push(Array {
            completeness,
            nal_unit_type,
            nals,
        });
    }
    Ok(Record {
        configuration_version,
        general_profile_space,
        general_tier_flag,
        general_profile_idc,
        general_profile_compatibility_flags,
        general_constraint_indicator_flags: constraint,
        general_level_idc,
        min_spatial_segmentation_idc,
        parallelism_type,
        chroma_format,
        bit_depth_luma_minus8,
        bit_depth_chroma_minus8,
        avg_frame_rate,
        constant_frame_rate,
        num_temporal_layers,
        temporal_id_nested,
        length_size_minus_one,
        arrays,
    })
}

/// Size in bytes of the NAL length prefix on samples for this record.
pub fn nal_length_size(record: &[u8]) -> Result<usize, Error> {
    if !is_record(record) {
        return Err(Error::Demux(
            "not an hvcC configuration record".into(),
        ));
    }
    Ok(usize::from(record[21] & 3) + 1)
}

/// Whether the VPS, SPS and PPS arrays a record carries are marked complete.
pub fn is_complete(record: &[u8]) -> Result<bool, Error> {
    let parsed = parse_record(record)?;
    for kind in [32u8, 33, 34] {
        let present = parsed
            .arrays
            .iter()
            .find(|a| a.nal_unit_type == kind && !a.nals.is_empty());
        match present {
            Some(array) if array.completeness => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// Set `array_completeness` on the VPS, SPS and PPS arrays, leaving every
/// other array and byte as it is.
pub fn set_completeness(record: &[u8], complete: bool) -> Result<Vec<u8>, Error> {
    let mut parsed = parse_record(record)?;
    for array in &mut parsed.arrays {
        if matches!(array.nal_unit_type, 32..=34) {
            array.completeness = complete;
        }
    }
    write_record(&parsed)
}

fn write_record(record: &Record) -> Result<Vec<u8>, Error> {
    // ffmpeg resets these two before writing.
    let min_spatial_segmentation_idc = if record.min_spatial_segmentation_idc > MAX_SPATIAL_SEGMENTATION
    {
        0
    } else {
        record.min_spatial_segmentation_idc
    };
    let parallelism_type = if min_spatial_segmentation_idc == 0 {
        0
    } else {
        record.parallelism_type
    };
    let num_of_arrays = record
        .arrays
        .iter()
        .filter(|a| !a.nals.is_empty())
        .count();
    if num_of_arrays > 255 {
        return Err(Error::Mux("hvcC has too many arrays".into()));
    }
    let mut out = Vec::with_capacity(64);
    out.push(1); // configurationVersion
    out.push(
        (record.general_profile_space << 6)
            | (record.general_tier_flag << 5)
            | record.general_profile_idc,
    );
    out.extend_from_slice(&record.general_profile_compatibility_flags.to_be_bytes());
    // 48 bits of constraint flags, most significant first.
    let constraint = record.general_constraint_indicator_flags & 0xffff_ffff_ffff;
    out.extend_from_slice(&[
        (constraint >> 40) as u8,
        (constraint >> 32) as u8,
        (constraint >> 24) as u8,
        (constraint >> 16) as u8,
        (constraint >> 8) as u8,
        constraint as u8,
    ]);
    out.push(record.general_level_idc);
    out.extend_from_slice(&(min_spatial_segmentation_idc | 0xf000).to_be_bytes());
    out.push(parallelism_type | 0xfc);
    out.push(record.chroma_format | 0xfc);
    out.push(record.bit_depth_luma_minus8 | 0xf8);
    out.push(record.bit_depth_chroma_minus8 | 0xf8);
    out.extend_from_slice(&0u16.to_be_bytes()); // avgFrameRate
    out.push(
        (record.constant_frame_rate << 6)
            | (record.num_temporal_layers << 3)
            | (record.temporal_id_nested << 2)
            | record.length_size_minus_one,
    );
    out.push(num_of_arrays as u8);
    for array in &record.arrays {
        if array.nals.is_empty() {
            continue;
        }
        out.push((u8::from(array.completeness) << 7) | (array.nal_unit_type & 0x3f));
        let count = u16::try_from(array.nals.len())
            .map_err(|_| Error::Mux("hvcC array has too many NAL units".into()))?;
        out.extend_from_slice(&count.to_be_bytes());
        for nal in &array.nals {
            let len = u16::try_from(nal.len())
                .map_err(|_| Error::Mux("hvcC NAL unit is too long".into()))?;
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(nal);
        }
    }
    Ok(out)
}

/// Parameter set NAL units from an `hvcC` record as Annex B, each behind a
/// four-byte start code.
pub fn annexb_parameter_sets(record: &[u8]) -> Result<Vec<u8>, Error> {
    let parsed = parse_record(record)?;
    let mut out = Vec::new();
    for array in &parsed.arrays {
        if !matches!(array.nal_unit_type, 32..=34) {
            continue;
        }
        for nal in &array.nals {
            out.extend_from_slice(&START_CODE);
            out.extend_from_slice(nal);
        }
    }
    if out.is_empty() {
        return Err(Error::Demux(
            "hvcC record carries no parameter sets".into(),
        ));
    }
    Ok(out)
}

/// Split Annex B extra data into NAL units without trimming trailing
/// zeroes on a four-byte-start-code list.
///
/// Our reader writes every parameter set behind a four-byte start code, so
/// one parameter set can end in a zero; splitting on the literal four-byte
/// pattern keeps that zero on the NAL before it, where ffmpeg's record
/// keeps it too. A three-byte-start-code list is split trimmed.
fn split_extra_data(extra_data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if extra_data.starts_with(&[0, 0, 0, 1]) {
        let mut pos = 0usize;
        loop {
            let start = pos + 4;
            let mut next = None;
            let mut i = start;
            while i + 4 <= extra_data.len() {
                if extra_data[i..i + 4] == [0, 0, 0, 1] {
                    next = Some(i);
                    break;
                }
                i += 1;
            }
            let end = next.unwrap_or(extra_data.len());
            if start < end {
                out.push(extra_data[start..end].to_vec());
            }
            match next {
                Some(n) => pos = n,
                None => break,
            }
        }
    } else {
        for nal in nal_units(extra_data) {
            out.push(nal.to_vec());
        }
    }
    out
}

fn trim_zeroes(nal: &[u8]) -> &[u8] {
    let len = nal.len() - nal.iter().rev().take_while(|&&b| b == 0).count();
    &nal[..len]
}

/// A permissive VPS used only to read an SPS that arrives before its VPS.
/// The SPS is parsed again with the real VPS once that arrives.
fn placeholder_vps() -> super::params::Vps {
    super::params::Vps {
        vps_max_sub_layers_minus1: (super::params::MAX_SUB_LAYERS - 1) as u8,
        ..super::params::Vps::default()
    }
}

fn record_seen(
    seen: &mut Vec<(u8, u8, Vec<u8>)>,
    kind: u8,
    id: u8,
    nal: &[u8],
) -> bool {
    let mut same_id = false;
    for (t, i, body) in seen.iter() {
        if *t == kind && *i == id {
            same_id = true;
            if body.as_slice() != nal {
                return true;
            }
        }
    }
    if !same_id {
        seen.push((kind, id, nal.to_vec()));
    }
    false
}

/// Whether any layer-0 VPS, SPS or PPS id in `extra_data` appears with two
/// different bodies.
fn has_redefinition(extra_data: &[u8]) -> Result<bool, Error> {
    let mut seen: Vec<(u8, u8, Vec<u8>)> = Vec::new();
    let mut sets = super::params::ParameterSets::new();
    let mut pending_sps: Vec<Vec<u8>> = Vec::new();
    for nal in nal_units(extra_data) {
        let Some(header) = NalHeader::parse(nal) else {
            continue;
        };
        if header.nuh_layer_id != 0 || !matches!(header.nal_unit_type, 32..=34) {
            continue;
        }
        let kind = header.nal_unit_type;
        let id = match kind {
            32 => {
                let (vps, _) = parse_vps(nal, false)?;
                let id = vps.vps_video_parameter_set_id;
                sets.vps[usize::from(id)] = Some(vps);
                let mut i = 0;
                while i < pending_sps.len() {
                    if sps_vps_id(&pending_sps[i])? == id {
                        let pending = pending_sps.remove(i);
                        let vps = sets.vps.get(usize::from(id)).and_then(|v| v.as_ref());
                        parse_sps(&pending, vps, false)?;
                    } else {
                        i += 1;
                    }
                }
                id
            }
            33 => {
                let vps_id = sps_vps_id(nal)?;
                let vps = sets.vps.get(usize::from(vps_id)).and_then(|v| v.as_ref());
                if let Some(vps) = vps {
                    let (sps, _) = parse_sps(nal, Some(vps), false)?;
                    sets.sps[usize::from(sps.sps_seq_parameter_set_id)] = Some(sps.clone());
                    sps.sps_seq_parameter_set_id
                } else {
                    let placeholder = placeholder_vps();
                    let (sps, _) = parse_sps(nal, Some(&placeholder), false)?;
                    pending_sps.push(nal.to_vec());
                    sps.sps_seq_parameter_set_id
                }
            }
            34 => {
                let (id, _) = pps_ids(nal)?;
                id
            }
            _ => continue,
        };
        if record_seen(&mut seen, kind, id, nal) {
            return Ok(true);
        }
    }
    if let Some(pending) = pending_sps.first() {
        parse_sps(pending, None, false)?;
    }
    Ok(false)
}

fn sps_vps_id(nal: &[u8]) -> Result<u8, Error> {
    let mut bits = super::bits::Bits::new(nal, false);
    super::params::parse_nal_header(&mut bits, Some(33))?;
    Ok(bits.u_subs(4, "sps_video_parameter_set_id", &[])? as u8)
}

fn pps_ids(nal: &[u8]) -> Result<(u8, u8), Error> {
    let mut bits = super::bits::Bits::new(nal, false);
    super::params::parse_nal_header(&mut bits, Some(34))?;
    let pps_id = bits.ue_subs("pps_pic_parameter_set_id", &[])? as u8;
    let sps_id = bits.ue_subs("pps_seq_parameter_set_id", &[])? as u8;
    Ok((pps_id, sps_id))
}

/// Whether a parameter set NAL unit's id was redefined in `extra_data`.
pub fn is_redefined(extra_data: &[u8]) -> Result<bool, Error> {
    has_redefinition(extra_data)
}

/// Build an `hvcC` record from Annex B `extra_data` (layer-0 VPS, SPS and
/// PPS NAL units, start code prefixed).
///
/// Every header field follows ffmpeg's `libavformat/hevc.c`; the arrays are
/// VPS, SPS, PPS, each holding the first NAL unit for each id. No SEI
/// arrays are written.
pub fn parameter_set_record(annexb_extra_data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut record = Record {
        configuration_version: 1,
        general_profile_space: 0,
        general_tier_flag: 0,
        general_profile_idc: 0,
        general_profile_compatibility_flags: 0xffff_ffff,
        general_constraint_indicator_flags: 0xffff_ffff_ffff,
        general_level_idc: 0,
        min_spatial_segmentation_idc: MAX_SPATIAL_SEGMENTATION + 1,
        parallelism_type: 0,
        chroma_format: 0,
        bit_depth_luma_minus8: 0,
        bit_depth_chroma_minus8: 0,
        avg_frame_rate: 0,
        constant_frame_rate: 0,
        num_temporal_layers: 0,
        temporal_id_nested: 0,
        length_size_minus_one: 3,
        arrays: Vec::new(),
    };
    let redefined = has_redefinition(annexb_extra_data)?;
    let mut sets = super::params::ParameterSets::new();
    let mut seen: Vec<(u8, u8)> = Vec::new();
    let mut pending_sps: Vec<Vec<u8>> = Vec::new();
    let mut pending_pps: Vec<Vec<u8>> = Vec::new();

    for nal_vec in split_extra_data(annexb_extra_data) {
        let nal = nal_vec.as_slice();
        let trimmed = trim_zeroes(nal);
        let Some(header) = NalHeader::parse(trimmed) else {
            continue;
        };
        if header.nuh_layer_id != 0 {
            continue;
        }
        let kind = header.nal_unit_type;
        if !matches!(kind, 32..=34) {
            continue;
        }
        let id = match kind {
            32 => {
                let (vps, _) = parse_vps(trimmed, false)?;
                let id = vps.vps_video_parameter_set_id;
                update_ptl(&mut record, &vps.profile_tier_level, true);
                if usize::from(vps.vps_max_sub_layers_minus1) + 1 > usize::from(record.num_temporal_layers) {
                    record.num_temporal_layers = vps.vps_max_sub_layers_minus1 + 1;
                }
                sets.vps[usize::from(id)] = Some(vps);
                let mut i = 0;
                while i < pending_sps.len() {
                    if sps_vps_id(&pending_sps[i])? == id {
                        let pending = pending_sps.remove(i);
                        let vps = sets.vps.get(usize::from(id)).and_then(|v| v.as_ref());
                        let (sps, _) = parse_sps(&pending, vps, false)?;
                        let sps_id = usize::from(sps.sps_seq_parameter_set_id);
                        sets.sps[sps_id] = Some(sps);
                    } else {
                        i += 1;
                    }
                }
                id
            }
            33 => {
                let vps_id = sps_vps_id(trimmed)?;
                let vps = sets.vps.get(usize::from(vps_id)).and_then(|v| v.as_ref());
                let (sps, _) = if let Some(vps) = vps {
                    parse_sps(trimmed, Some(vps), false)?
                } else {
                    let placeholder = placeholder_vps();
                    pending_sps.push(trimmed.to_vec());
                    parse_sps(trimmed, Some(&placeholder), false)?
                };
                let id = sps.sps_seq_parameter_set_id;
                update_ptl(&mut record, &sps.profile_tier_level, true);
                if usize::from(sps.sps_max_sub_layers_minus1) + 1 > usize::from(record.num_temporal_layers) {
                    record.num_temporal_layers = sps.sps_max_sub_layers_minus1 + 1;
                }
                record.temporal_id_nested = sps.sps_temporal_id_nesting_flag;
                record.chroma_format = sps.chroma_format_idc;
                record.bit_depth_luma_minus8 = sps.bit_depth_luma_minus8;
                record.bit_depth_chroma_minus8 = sps.bit_depth_chroma_minus8;
                if sps.vui_parameters_present_flag != 0
                    && sps.vui.bitstream_restriction_flag != 0
                {
                    record.min_spatial_segmentation_idc =
                        record.min_spatial_segmentation_idc.min(sps.vui.min_spatial_segmentation_idc);
                }
                sets.sps[usize::from(id)] = Some(sps);
                let mut i = 0;
                while i < pending_pps.len() {
                    let (_, pending_sps_id) = pps_ids(&pending_pps[i])?;
                    if pending_sps_id == id {
                        let pending = pending_pps.remove(i);
                        let sps = sets.sps.get(usize::from(id)).and_then(|s| s.as_ref());
                        let (pps, _) = parse_pps(&pending, sps, false)?;
                        record.parallelism_type = pps.parallelism_type();
                        let pps_id = usize::from(pps.pps_pic_parameter_set_id);
                        sets.pps[pps_id] = Some(pps);
                    } else {
                        i += 1;
                    }
                }
                id
            }
            34 => {
                let (id, sps_id) = pps_ids(trimmed)?;
                let sps = sets.sps.get(usize::from(sps_id)).and_then(|s| s.as_ref());
                if let Some(sps) = sps {
                    let (pps, _) = parse_pps(trimmed, Some(sps), false)?;
                    record.parallelism_type = pps.parallelism_type();
                    sets.pps[usize::from(id)] = Some(pps);
                } else {
                    pending_pps.push(trimmed.to_vec());
                }
                id
            }
            _ => continue,
        };
        if !seen.contains(&(kind, id)) {
            seen.push((kind, id));
            let completeness = !redefined;
            let index = record
                .arrays
                .iter()
                .position(|a| a.nal_unit_type == kind)
                .unwrap_or_else(|| {
                    record.arrays.push(Array {
                        completeness,
                        nal_unit_type: kind,
                        nals: Vec::new(),
                    });
                    record.arrays.len() - 1
                });
            record.arrays[index].completeness = completeness;
            record.arrays[index].nals.push(nal.to_vec());
        }
    }

    if let Some(pending) = pending_sps.first() {
        let vps_id = sps_vps_id(pending)?;
        return Err(Error::Demux(format!(
            "VPS id {vps_id} not available"
        )));
    }
    if let Some(pending) = pending_pps.first() {
        let (_, sps_id) = pps_ids(pending)?;
        return Err(Error::Demux(format!(
            "SPS id {sps_id} not available"
        )));
    }
    if record.arrays.is_empty() {
        return Err(Error::Mux(
            "no parameter sets in H.265 extra_data".into(),
        ));
    }
    record.arrays.sort_by_key(|a| match a.nal_unit_type {
        32 => 0,
        33 => 1,
        34 => 2,
        other => 3 + usize::from(other),
    });
    write_record(&record).map_err(|e| match e {
        Error::Demux(m) => Error::Mux(m),
        other => other,
    })
}

fn update_ptl(record: &mut Record, ptl: &ProfileTierLevel, profile_present_flag: bool) {
    if !profile_present_flag {
        if ptl.general_level_idc > record.general_level_idc {
            record.general_level_idc = ptl.general_level_idc;
        }
        return;
    }
    record.general_profile_space = ptl.general_profile_space;
    if record.general_tier_flag < ptl.general_tier_flag {
        record.general_level_idc = ptl.general_level_idc;
    } else {
        record.general_level_idc = record.general_level_idc.max(ptl.general_level_idc);
    }
    record.general_tier_flag = record.general_tier_flag.max(ptl.general_tier_flag);
    record.general_profile_idc = record.general_profile_idc.max(ptl.general_profile_idc);
    record.general_profile_compatibility_flags &=
        ptl.general_profile_compatibility;
    record.general_constraint_indicator_flags &= ptl.general_constraint_indicator;
}

/// Reframe one Annex B access unit for MP4 or Matroska: four-byte start
/// codes become four-byte big-endian lengths. Access unit delimiters (35)
/// and filler data (38) are dropped; layer-0 VPS, SPS and PPS NAL units are
/// dropped when `record_complete` is true. Everything else stays in order.
pub fn reframe_access_unit(annexb_unit: &[u8], record_complete: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(annexb_unit.len());
    for nal in nal_units(annexb_unit) {
        if nal.is_empty() {
            continue;
        }
        let header = NalHeader::parse(nal);
        let kind = header.map(|h| h.nal_unit_type);
        let layer = header.map(|h| h.nuh_layer_id).unwrap_or(0);
        if matches!(kind, Some(35 | 38)) {
            continue;
        }
        if record_complete && layer == 0 && matches!(kind, Some(32..=34)) {
            continue;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

/// Whether any sample of an H.265 track holds a layer-0 VPS, SPS or PPS NAL
/// unit (decoding a sample whose NAL length prefixes do not add up to its
/// size as `hev1` too). Returns true when the track must be `hev1`.
pub fn sample_has_parameter_sets(sample: &[u8], length_size: usize) -> bool {
    let mut pos = 0usize;
    let mut malformed = false;
    while pos < sample.len() {
        if pos + length_size > sample.len() {
            malformed = true;
            break;
        }
        let mut len = 0usize;
        for byte in &sample[pos..pos + length_size] {
            len = (len << 8) | usize::from(*byte);
        }
        pos += length_size;
        if len == 0 || pos + len > sample.len() {
            malformed = true;
            break;
        }
        let nal = &sample[pos..pos + len];
        if let Some(header) = NalHeader::parse(nal) {
            if header.nuh_layer_id == 0 && matches!(header.nal_unit_type, 32..=34) {
                return true;
            }
        }
        pos += len;
    }
    malformed || pos != sample.len()
}
