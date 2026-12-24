//! The H.265 decoder configuration record (`hvcC`) and Annex B reframing.
//!
//! The record (ISO/IEC 14496-15, 8.3.3.1) is built from the stream's layer-0
//! VPS, SPS and PPS NAL units, with every header field worked out from them.
//! Its arrays are complete unless a parameter set id is defined twice with
//! different content. Access units are reframed between four-byte start codes
//! and four-byte length prefixes. What the fields say about profile, tier
//! and level is defined in ITU-T H.265 (09/2023), 7.4.4.

use super::annexb::nal_units;
use super::nal::NalHeader;
use super::params::{
    parse_pps, parse_sps, parse_vps, pps_ids, sps_vps_id, Pps, ProfileTierLevel, Sps, Vps,
};
use crate::Error;

const START_CODE: [u8; 4] = [0, 0, 0, 1];
const MIN_RECORD_LEN: usize = 23;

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
    let parsed = parse_record(record)?;
    let mut out = record.to_vec();
    let mut pos = MIN_RECORD_LEN;
    for array in &parsed.arrays {
        if matches!(array.nal_unit_type, 32..=34) {
            out[pos] = (out[pos] & 0x7f) | (u8::from(complete) << 7);
        }
        // The array's type and count, then a length before every NAL unit.
        pos += 3 + array.nals.iter().map(|nal| 2 + nal.len()).sum::<usize>();
    }
    Ok(out)
}

fn write_record(record: &Record) -> Result<Vec<u8>, Error> {
    let num_of_arrays = u8::try_from(record.arrays.len())
        .map_err(|_| Error::Mux("hvcC has too many arrays".into()))?;
    let mut out = Vec::with_capacity(64);
    out.push(record.configuration_version);
    out.push(
        (record.general_profile_space << 6)
            | (record.general_tier_flag << 5)
            | record.general_profile_idc,
    );
    out.extend_from_slice(&record.general_profile_compatibility_flags.to_be_bytes());
    // 48 bits of constraint flags, most significant first.
    out.extend_from_slice(&record.general_constraint_indicator_flags.to_be_bytes()[2..]);
    out.push(record.general_level_idc);
    // Reserved bits are 1.
    out.extend_from_slice(&(record.min_spatial_segmentation_idc | 0xf000).to_be_bytes());
    out.push(record.parallelism_type | 0xfc);
    out.push(record.chroma_format | 0xfc);
    out.push(record.bit_depth_luma_minus8 | 0xf8);
    out.push(record.bit_depth_chroma_minus8 | 0xf8);
    out.extend_from_slice(&record.avg_frame_rate.to_be_bytes());
    out.push(
        (record.constant_frame_rate << 6)
            | (record.num_temporal_layers << 3)
            | (record.temporal_id_nested << 2)
            | record.length_size_minus_one,
    );
    out.push(num_of_arrays);
    for array in &record.arrays {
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

/// Split Annex B extra data into NAL units.
///
/// Our reader writes every parameter set behind a four-byte start code, and
/// can leave the zero bytes after one that followed it in the stream
/// (`trailing_zero_8bits`, B.2.1). Those stay with the NAL unit, so that the
/// record has the bytes of the stream. A list that begins with a three-byte
/// start code comes from elsewhere and is split without such zeros.
fn split_extra_data(extra_data: &[u8]) -> Vec<&[u8]> {
    if !extra_data.starts_with(&START_CODE) {
        return nal_units(extra_data).collect();
    }
    let mut nals = Vec::new();
    let first = START_CODE.len();
    let mut start = first;
    for i in first..=extra_data.len() {
        let rest = &extra_data[i..];
        let at_code = rest.starts_with(&START_CODE) || rest.starts_with(&START_CODE[1..]);
        if i < start || !(at_code || rest.is_empty()) {
            continue;
        }
        if i > start {
            nals.push(&extra_data[start..i]);
        }
        start = i + if rest.starts_with(&START_CODE) { 4 } else { 3 };
    }
    nals
}

fn trim_zeroes(nal: &[u8]) -> &[u8] {
    let len = nal.len() - nal.iter().rev().take_while(|&&b| b == 0).count();
    &nal[..len]
}

/// One VPS, SPS or PPS of the base layer.
struct ParameterSet<'a> {
    nal_unit_type: u8,
    id: u8,
    /// The NAL unit as it is in the extra data.
    nal: &'a [u8],
}

/// The parameter sets of some extra data: all of them in their order, and
/// what each kind says, in the order of that kind.
#[derive(Default)]
struct ParameterSetList<'a> {
    sets: Vec<ParameterSet<'a>>,
    vps: Vec<Vps>,
    sps: Vec<Sps>,
    pps: Vec<Pps>,
}

impl<'a> ParameterSetList<'a> {
    fn parse(extra_data: &'a [u8]) -> Result<Self, Error> {
        let mut nals: [Vec<(usize, &[u8])>; 3] = Default::default();
        let mut list = ParameterSetList::default();
        for nal in split_extra_data(extra_data) {
            let Some(header) = NalHeader::parse(trim_zeroes(nal)) else {
                continue;
            };
            let nal_unit_type = header.nal_unit_type;
            if header.nuh_layer_id == 0 && matches!(nal_unit_type, 32..=34) {
                nals[usize::from(nal_unit_type) - 32].push((list.sets.len(), trim_zeroes(nal)));
                list.sets.push(ParameterSet { nal_unit_type, id: 0, nal });
            }
        }
        // A set can come before the one it refers to, so one kind at a time.
        let [vps_nals, sps_nals, pps_nals] = nals;
        for &(place, nal) in &vps_nals {
            let (vps, _) = parse_vps(nal, false)?;
            list.sets[place].id = vps.vps_video_parameter_set_id;
            list.vps.push(vps);
        }
        for &(place, nal) in &sps_nals {
            let id = sps_vps_id(nal)?;
            let (sps, _) = parse_sps(nal, list.referred(&list.vps, 32, id, place), false)?;
            list.sets[place].id = sps.sps_seq_parameter_set_id;
            list.sps.push(sps);
        }
        for &(place, nal) in &pps_nals {
            let (_, id) = pps_ids(nal)?;
            let (pps, _) = parse_pps(nal, list.referred(&list.sps, 33, id, place), false)?;
            list.sets[place].id = pps.pps_pic_parameter_set_id;
            list.pps.push(pps);
        }
        Ok(list)
    }

    /// The set of one kind and id that the set at `place` refers to: the
    /// last one before it, or the first after it when there is none.
    /// `parsed` holds the sets of that kind.
    fn referred<'p, T>(&self, parsed: &'p [T], kind: u8, id: u8, place: usize) -> Option<&'p T> {
        let (before, after): (Vec<_>, Vec<_>) = self
            .sets
            .iter()
            .enumerate()
            .filter(|(_, set)| set.nal_unit_type == kind)
            .zip(parsed)
            .filter(|((_, set), _)| set.id == id)
            .partition(|((other, _), _)| *other < place);
        before.last().or(after.first()).map(|&(_, set)| set)
    }

    /// Whether an id appears with two different bodies.
    fn has_redefinition(&self) -> bool {
        self.sets.iter().enumerate().any(|(i, set)| {
            self.sets[..i].iter().any(|earlier| {
                (earlier.nal_unit_type, earlier.id) == (set.nal_unit_type, set.id)
                    && trim_zeroes(earlier.nal) != trim_zeroes(set.nal)
            })
        })
    }
}

/// Whether a parameter set NAL unit's id was redefined in `extra_data`.
pub fn is_redefined(extra_data: &[u8]) -> Result<bool, Error> {
    Ok(ParameterSetList::parse(extra_data)?.has_redefinition())
}

/// Build an `hvcC` record from Annex B `extra_data` (layer-0 VPS, SPS and
/// PPS NAL units, start code prefixed).
///
/// The arrays are
/// VPS, SPS, PPS, each holding the first NAL unit for each id. No SEI
/// arrays are written.
pub fn parameter_set_record(annexb_extra_data: &[u8]) -> Result<Vec<u8>, Error> {
    let list = ParameterSetList::parse(annexb_extra_data)?;
    let completeness = !list.has_redefinition();
    let mut arrays: Vec<Array> = Vec::new();
    for kind in 32..=34 {
        let mut ids = Vec::new();
        let mut nals = Vec::new();
        for set in list.sets.iter().filter(|set| set.nal_unit_type == kind) {
            if !ids.contains(&set.id) {
                ids.push(set.id);
                nals.push(set.nal.to_vec());
            }
        }
        if !nals.is_empty() {
            arrays.push(Array { completeness, nal_unit_type: kind, nals });
        }
    }
    if arrays.is_empty() {
        return Err(Error::Mux("no parameter sets in H.265 extra_data".into()));
    }

    let vps_ptl = list.vps.iter().map(|vps| &vps.profile_tier_level);
    let sps_ptl = list.sps.iter().map(|sps| &sps.profile_tier_level);
    let ptl = merge_profiles(&vps_ptl.chain(sps_ptl).collect::<Vec<_>>());
    let vps_sub_layers = list.vps.iter().map(|vps| vps.vps_max_sub_layers_minus1 + 1);
    let sps_sub_layers = list.sps.iter().map(|sps| sps.sps_max_sub_layers_minus1 + 1);
    // An SPS that says nothing about spatial segments promises nothing: the
    // value is inferred to be 0 (E.3.1), and so it is for the record.
    let min_spatial_segmentation_idc =
        list.sps.iter().map(|sps| sps.vui.min_spatial_segmentation_idc).min().unwrap_or(0);
    // The way to decode in parallel is worth naming only when there are
    // segments to do it with, and it is the same for every picture.
    let mut types = list.pps.iter().map(Pps::parallelism_type);
    let first_type = types.next().unwrap_or(0);
    let one_type = min_spatial_segmentation_idc != 0 && types.all(|other| other == first_type);
    let format = list.sps.last();
    write_record(&Record {
        configuration_version: 1,
        general_profile_space: ptl.general_profile_space,
        general_tier_flag: ptl.general_tier_flag,
        general_profile_idc: ptl.general_profile_idc,
        general_profile_compatibility_flags: ptl.general_profile_compatibility,
        general_constraint_indicator_flags: ptl.general_constraint_indicator,
        general_level_idc: ptl.general_level_idc,
        min_spatial_segmentation_idc,
        parallelism_type: if one_type { first_type } else { 0 },
        // Without an SPS, 4:2:0 in 8 bits is as good a guess as any.
        chroma_format: format.map_or(1, |sps| sps.chroma_format_idc),
        bit_depth_luma_minus8: format.map_or(0, |sps| sps.bit_depth_luma_minus8),
        bit_depth_chroma_minus8: format.map_or(0, |sps| sps.bit_depth_chroma_minus8),
        // 0 for both: not known.
        avg_frame_rate: 0,
        constant_frame_rate: 0,
        num_temporal_layers: vps_sub_layers.chain(sps_sub_layers).max().unwrap_or(0),
        temporal_id_nested: u8::from(
            format.is_some() && list.sps.iter().all(|sps| sps.sps_temporal_id_nesting_flag != 0),
        ),
        length_size_minus_one: 3,
        arrays,
    })
}

/// A profile, tier and level a decoder needs for all of `sets`: the highest
/// tier and level, and only the flags all of them have.
fn merge_profiles(sets: &[&ProfileTierLevel]) -> ProfileTierLevel {
    let Some((&first, others)) = sets.split_first() else {
        return ProfileTierLevel::default();
    };
    let mut merged = first.clone();
    for ptl in others {
        merged.general_tier_flag = merged.general_tier_flag.max(ptl.general_tier_flag);
        merged.general_level_idc = merged.general_level_idc.max(ptl.general_level_idc);
        merged.general_profile_compatibility &= ptl.general_profile_compatibility;
        merged.general_constraint_indicator &= ptl.general_constraint_indicator;
    }
    // Of different profiles, one that all sets say they are compatible with
    // is right for all. When there is none, the highest is the best guess.
    let named = || sets.iter().map(|ptl| ptl.general_profile_idc);
    let compatible = |idc: &u8| merged.general_profile_compatibility >> (31 - idc) & 1 != 0;
    if named().any(|idc| idc != merged.general_profile_idc) {
        merged.general_profile_idc =
            named().filter(compatible).max().or(named().max()).unwrap_or(0);
    }
    merged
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

/// Rewrite one length-prefixed sample as Annex B, with a four-byte start
/// code in front of every NAL unit.
pub fn access_unit_to_annexb(sample: &[u8], length_size: usize) -> Result<Vec<u8>, Error> {
    if !matches!(length_size, 1 | 2 | 4) {
        return Err(Error::Demux(format!(
            "unsupported hvcC NAL length size {length_size}"
        )));
    }
    let mut out = Vec::with_capacity(sample.len() + 16);
    let mut rest = sample;
    while !rest.is_empty() {
        let (prefix, after) = rest
            .split_at_checked(length_size)
            .ok_or_else(|| Error::Demux("H.265 sample ends inside a NAL length".into()))?;
        let len = prefix.iter().fold(0usize, |len, &byte| (len << 8) | usize::from(byte));
        // A bare start code would run into the next one and hide it.
        if len == 0 {
            return Err(Error::Demux("H.265 sample has a zero-length NAL".into()));
        }
        let (nal, after) = after
            .split_at_checked(len)
            .ok_or_else(|| Error::Demux("H.265 NAL length overruns the sample".into()))?;
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(nal);
        rest = after;
    }
    Ok(out)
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

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    /// What the parameter sets below say about themselves.
    #[derive(Clone, Copy)]
    struct Says {
        id: u32,
        tier: u32,
        profile_idc: u32,
        compatibility: u32,
        constraints: u32,
        level: u32,
        nested: u32,
        /// `min_spatial_segmentation_idc`, if there is a VUI with one.
        min_spatial: Option<u32>,
    }

    const MAIN: Says = Says {
        id: 0,
        tier: 0,
        profile_idc: 1,
        compatibility: 0x6000_0000,
        constraints: 0xb000_0000,
        level: 93,
        nested: 1,
        min_spatial: None,
    };

    fn ptl(w: &mut BitWriter, says: Says) {
        w.u(2, 0).bit(says.tier).u(5, says.profile_idc).u(32, says.compatibility);
        w.u(32, says.constraints).u(16, 0).u(8, says.level);
    }

    fn vps(says: Says) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(4, says.id).bit(1).bit(1).u(6, 0).u(3, 0).bit(1).u(16, 0xffff);
        ptl(&mut w, says);
        w.bit(1).ue(4).ue(0).ue(0).u(6, 0).ue(0).bit(0).bit(0).trailing().nal(32)
    }

    /// 64x64 in 4:2:0, coding tree blocks of 16x16.
    fn sps(vps_id: u32, says: Says) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(4, vps_id).u(3, 0).bit(says.nested);
        ptl(&mut w, says);
        w.ue(says.id).ue(1).ue(64).ue(64).bit(0).ue(0).ue(0).ue(4);
        w.bit(1).ue(4).ue(0).ue(0);
        w.ue(0).ue(1).ue(0).ue(2).ue(0).ue(0).u(4, 0);
        w.ue(0).u(3, 0).bit(u32::from(says.min_spatial.is_some()));
        if let Some(value) = says.min_spatial {
            // The three flags before the segmentation and five values.
            w.u(9, 0).bit(1).u(3, 0).ue(value).ue(0).ue(0).ue(0).ue(0);
        }
        w.bit(0).trailing().nal(33)
    }

    fn pps(id: u32, sps_id: u32, tiles: bool, sync: bool) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(id).ue(sps_id).u(7, 0).ue(0).ue(0).se(0).u(3, 0).se(0).se(0).u(4, 0);
        w.bit(tiles.into()).bit(sync.into());
        if tiles {
            w.ue(1).ue(0).bit(1).bit(1);
        }
        w.u(4, 0).ue(0).bit(0).bit(0).trailing().nal(34)
    }

    fn annexb(nals: &[Vec<u8>]) -> Vec<u8> {
        nals.iter().flat_map(|nal| [&START_CODE[..], nal].concat()).collect()
    }

    fn record(nals: &[Vec<u8>]) -> Record {
        parse_record(&parameter_set_record(&annexb(nals)).unwrap()).unwrap()
    }

    #[test]
    fn the_record_is_right_for_every_set_in_it() {
        let high = Says { id: 1, tier: 1, level: 90, constraints: 0x9000_0000, ..MAIN };
        let main_10 =
            Says { id: 2, profile_idc: 2, compatibility: 0x2000_0000, level: 120, nested: 0, ..MAIN };
        let pps = pps(0, 0, false, false);
        let one = record(&[vps(MAIN), sps(0, MAIN), pps.clone()]);
        assert_eq!((one.general_tier_flag, one.general_profile_idc), (0, 1));
        assert_eq!(one.general_profile_compatibility_flags, 0x6000_0000);
        assert_eq!(one.general_constraint_indicator_flags, 0xb000_0000_0000);
        assert_eq!((one.general_level_idc, one.temporal_id_nested), (93, 1));
        assert_eq!((one.num_temporal_layers, one.length_size_minus_one), (1, 3));

        let two = record(&[vps(MAIN), sps(0, MAIN), sps(0, high), pps.clone()]);
        assert_eq!((two.general_tier_flag, two.general_level_idc), (1, 93));
        assert_eq!(two.general_constraint_indicator_flags, 0x9000_0000_0000);

        // Main is compatible with Main 10, but Main 10 not with Main. The
        // order makes no difference.
        for order in [[0, 1, 2], [2, 1, 0]] {
            let sets = [sps(0, MAIN), sps(0, high), sps(0, main_10)];
            let sps = order.map(|i: usize| sets[i].clone());
            let three = record(&[&[vps(MAIN)][..], &sps, std::slice::from_ref(&pps)].concat());
            assert_eq!((three.general_tier_flag, three.general_profile_idc), (1, 2));
            assert_eq!(three.general_profile_compatibility_flags, 0x2000_0000);
            assert_eq!((three.general_level_idc, three.temporal_id_nested), (120, 0));
        }
    }

    #[test]
    fn parallelism_is_named_only_when_it_holds_for_all() {
        let segments = |id, idc| Says { id, min_spatial: Some(idc), ..MAIN };
        let parallel = |sps_says: &[Says], pps_nals: &[Vec<u8>]| {
            let sps_nals: Vec<_> = sps_says.iter().map(|&says| sps(0, says)).collect();
            let record = record(&[&[vps(MAIN)][..], &sps_nals, pps_nals].concat());
            (record.min_spatial_segmentation_idc, record.parallelism_type)
        };
        let (plain, tiles) = (pps(0, 0, false, false), pps(1, 0, true, false));
        let (sync, both) = (pps(2, 0, false, true), pps(3, 0, true, true));
        for (nal, expected) in [(&plain, 1), (&tiles, 2), (&sync, 3), (&both, 0)] {
            let nals = std::slice::from_ref(nal);
            assert_eq!(parallel(&[segments(0, 40)], nals), (40, expected));
        }
        assert_eq!(parallel(&[segments(0, 40)], &[tiles, sync.clone()]), (40, 0));
        // The smallest counts, and an SPS without one has 0.
        let plain = [plain];
        assert_eq!(parallel(&[segments(0, 40), segments(1, 9)], &plain), (9, 1));
        assert_eq!(parallel(&[segments(0, 40), Says { id: 1, ..MAIN }], &plain), (0, 0));
        assert_eq!(parallel(&[MAIN], &[sync]), (0, 0));
    }

    #[test]
    fn sets_can_come_before_the_ones_they_refer_to() {
        let in_order = [vps(MAIN), sps(0, MAIN), pps(0, 0, false, false)];
        let backwards: Vec<_> = in_order.iter().rev().cloned().collect();
        assert_eq!(record(&backwards), record(&in_order));
        let error = |nals: &[Vec<u8>]| {
            parameter_set_record(&annexb(nals)).unwrap_err().to_string()
        };
        assert!(error(&in_order[1..]).contains("VPS id 0 not available"));
        assert!(error(&[vps(MAIN), pps(0, 5, true, true)]).contains("SPS id 5 not available"));
    }

    #[test]
    fn an_id_with_two_meanings_leaves_the_arrays_incomplete() {
        let (first, second) = (sps(0, MAIN), sps(0, Says { level: 120, ..MAIN }));
        let pps = pps(0, 0, false, false);
        let same = [vps(MAIN), first.clone(), pps.clone(), first.clone()];
        assert!(!is_redefined(&annexb(&same)).unwrap());
        let nals = [vps(MAIN), first.clone(), pps.clone(), second.clone()];
        assert!(is_redefined(&annexb(&nals)).unwrap());
        let record = record(&nals);
        assert!(record.arrays.iter().all(|array| !array.completeness));
        // The first of each id is in the record.
        assert_eq!(record.arrays[1].nals, [first]);
        assert_eq!(record.general_level_idc, 120);
    }

    #[test]
    fn zeros_after_a_set_stay_and_short_start_codes_split() {
        let data = [0, 0, 0, 1, 9, 8, 0, 0, 0, 0, 1, 7, 0, 0, 1, 6, 5, 0];
        assert_eq!(split_extra_data(&data), [&[9, 8, 0][..], &[7], &[6, 5, 0]]);
        assert_eq!(split_extra_data(&data[1..]), [&[9, 8][..], &[7], &[6, 5]]);
        assert!(split_extra_data(&START_CODE).is_empty());
    }

    #[test]
    fn completeness_is_the_only_bit_that_changes() {
        // A record from elsewhere: a frame rate, an SEI array, an array
        // without NAL units, and a byte after the last array.
        let mut data = vec![1, 1, 0x60, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0, 93, 0xf0, 0, 0xfc, 0xfd];
        data.extend([0xf8, 0xf8, 25, 0, 0x4f, 5]);
        let arrays = data.len();
        data.extend([0x20, 0, 1, 0, 2, 0x40, 1]);
        data.extend([0x21, 0, 2, 0, 1, 0x42, 0, 0]);
        data.extend([0x22, 0, 0]);
        data.extend([0x27, 0, 1, 0, 1, 0x4e]);
        data.extend([0xa0, 0, 0, 77]);
        let complete = set_completeness(&data, true).unwrap();
        let mut expected = data.clone();
        for place in [0, 7, 15] {
            expected[arrays + place] |= 0x80;
        }
        assert_eq!(complete, expected);
        expected[arrays + 24] &= 0x7f;
        for place in [0, 7, 15] {
            expected[arrays + place] &= 0x7f;
        }
        assert_eq!(set_completeness(&complete, false).unwrap(), expected);
    }
}
