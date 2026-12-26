//! H.265 Annex B access units, parameter sets and display order.
//!
//! Start codes come from [`crate::codec::h264::annexb::nal_units`], which
//! splits NAL units without looking inside them.

pub use crate::codec::h264::annexb::nal_units;

use crate::media::Codec;
use crate::Error;

use super::nal::{is_irap, is_vcl, NalHeader};
use super::params::ParameterSets;
use super::decoder::dpb;
use super::poc::{self, LongTermEntry, OutputInfo, Picture, Placement};
use super::slice::parse_slice_header;

const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// Which codec an Annex B stream holds: the first NAL unit that is a
/// layer-0 H.265 VPS, SPS or PPS decides H.265, and the first NAL unit that
/// is an H.264 SPS or PPS decides H.264. With neither, this is H.264, so
/// the H.264 path and its error stay exactly as they were.
pub fn detect_codec(stream: &[u8]) -> Codec {
    for nal in nal_units(stream) {
        let Some(&first) = nal.first() else {
            continue;
        };
        if first & 0x80 != 0 {
            continue;
        }
        if let Some(header) = NalHeader::parse(nal) {
            if header.forbidden_zero_bit == 0
                && header.nuh_layer_id == 0
                && matches!(header.nal_unit_type, 32..=34)
            {
                return Codec::H265;
            }
        }
        if matches!(first & 0x1f, 7 | 8) {
            return Codec::H264;
        }
    }
    Codec::H264
}

/// Whether `nal` starts a new access unit once the current one already
/// holds a layer-0 VCL NAL unit.
fn starts_access_unit(nal: &[u8], header: Option<NalHeader>) -> bool {
    let Some(header) = header else {
        return false;
    };
    let kind = header.nal_unit_type;
    if matches!(
        kind,
        32 | 33 | 34 | 35 | 39 | 41..=44 | 48..=55
    ) {
        return true;
    }
    if is_vcl(kind) {
        return nal.get(2).is_some_and(|b| b & 0x80 != 0);
    }
    false
}

/// Access units as owned Annex B byte sequences, in decode order.
///
/// NAL units before the first picture belong to the first access unit.
/// Once an access unit holds a layer-0 VCL NAL unit, a layer-0 delimiter,
/// parameter set, prefix SEI, reserved type in 41..=44 or 48..=55, or VCL
/// NAL unit with `first_slice_segment_in_pic_flag` 1 starts a new one.
/// Suffix SEI, end of sequence, end of bitstream, filler and other layers
/// stay with the picture before them.
pub fn access_units(stream: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    let mut seen_vcl = false;

    for nal in nal_units(stream) {
        if nal.is_empty() {
            continue;
        }
        let header = NalHeader::parse(nal);
        let layer = header.map(|h| h.nuh_layer_id).unwrap_or(0);
        if seen_vcl && layer == 0 && starts_access_unit(nal, header) {
            if !current.is_empty() {
                units.push(std::mem::take(&mut current));
            }
            seen_vcl = false;
        }
        current.extend_from_slice(&START_CODE);
        current.extend_from_slice(nal);
        if layer == 0 && header.is_some_and(|h| is_vcl(h.nal_unit_type)) {
            seen_vcl = true;
        }
    }
    if !current.is_empty() {
        units.push(current);
    }
    units
}

/// Whether one access unit is a keyframe: it holds a layer-0 IRAP slice
/// (type 16 to 23).
pub fn is_keyframe(unit: &[u8]) -> bool {
    nal_units(unit).any(|nal| {
        NalHeader::parse(nal).is_some_and(|h| {
            h.nuh_layer_id == 0 && is_irap(h.nal_unit_type)
        })
    })
}

/// Every distinct layer-0 VPS, SPS and PPS NAL unit in stream order, each
/// behind a four-byte start code. A NAL unit byte-identical to an earlier
/// one is left out; redefinitions with different bytes stay.
///
/// The last parameter set before the first slice keeps any trailing zero
/// byte that followed it in the stream, so that the `hvcC` record comes out
/// the same, byte for byte, as the one ffmpeg writes for the same stream.
pub fn parameter_sets(stream: &[u8]) -> Vec<u8> {
    let mut raw_nals: Vec<(&[u8], &[u8])> = Vec::new();
    let mut last_before_vcl: Option<usize> = None;
    let mut seen_vcl = false;
    for (raw, trimmed) in raw_parameter_sets(stream) {
        let Some(header) = NalHeader::parse(trimmed) else {
            continue;
        };
        if header.nuh_layer_id != 0 {
            continue;
        }
        if is_vcl(header.nal_unit_type) {
            seen_vcl = true;
            continue;
        }
        if matches!(header.nal_unit_type, 32..=34) {
            if !seen_vcl {
                last_before_vcl = Some(raw_nals.len());
            }
            raw_nals.push((raw, trimmed));
        }
    }
    if last_before_vcl.is_none() {
        last_before_vcl = raw_nals.len().checked_sub(1);
    }

    let mut seen: Vec<&[u8]> = Vec::new();
    let mut out = Vec::new();
    for (i, (raw, trimmed)) in raw_nals.iter().enumerate() {
        if seen.contains(trimmed) {
            continue;
        }
        seen.push(trimmed);
        out.extend_from_slice(&START_CODE);
        if last_before_vcl == Some(i) {
            out.extend_from_slice(raw);
        } else {
            out.extend_from_slice(trimmed);
        }
    }
    out
}

/// Raw Annex B NAL units with trailing zeroes trimmed, paired with the raw
/// bytes the three-byte start-code scan sees before the next start code.
fn raw_parameter_sets(stream: &[u8]) -> Vec<(&[u8], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(three) = find_start_code(stream, pos) {
        let start = three + 3;
        let end = find_start_code(stream, start).unwrap_or(stream.len());
        let raw = &stream[start..end];
        let trimmed = trim_zeroes(raw);
        if !trimmed.is_empty() {
            out.push((raw, trimmed));
        }
        pos = end;
    }
    out
}

fn find_start_code(stream: &[u8], from: usize) -> Option<usize> {
    (from..stream.len().saturating_sub(2)).find(|&i| stream[i..i + 3] == [0, 0, 1])
}

fn trim_zeroes(nal: &[u8]) -> &[u8] {
    let len = nal.len() - nal.iter().rev().take_while(|&&b| b == 0).count();
    &nal[..len]
}

/// Where one unit's picture sits in display order and whether a decoder
/// outputs it. Units without a picture carry the previous picture's key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitPlacement {
    pub position: usize,
    pub output: bool,
}

/// Display position and output flag for each access unit.
///
/// Parameter sets are parsed in file order and later ones replace earlier
/// ones by id, as a decoder does; each picture comes from the first
/// layer-0 VCL slice segment header in its access unit.
pub fn placements(units: &[&[u8]]) -> Result<Vec<UnitPlacement>, Error> {
    let mut sets = ParameterSets::new();
    let mut pictures: Vec<Picture> = Vec::new();
    let mut infos: Vec<OutputInfo> = Vec::new();
    let mut unit_picture: Vec<Option<usize>> = Vec::with_capacity(units.len());
    let mut unit_eos: Vec<bool> = Vec::with_capacity(units.len());

    for (index, unit) in units.iter().enumerate() {
        let mut picture: Option<(Picture, OutputInfo)> = None;
        let mut has_eos = false;
        for nal in nal_units(unit) {
            let Some(header) = NalHeader::parse(nal) else {
                continue;
            };
            if header.nuh_layer_id != 0 {
                continue;
            }
            match header.nal_unit_type {
                32..=34 => {
                    sets.parse_nal(nal).map_err(|e| {
                        Error::Demux(format!("access unit {index}: {e}"))
                    })?;
                }
                0..=31 => {
                    if picture.is_none() {
                        let (slice, _) =
                            parse_slice_header(nal, &sets, false).map_err(|e| {
                                Error::Demux(format!("access unit {index}: {e}"))
                            })?;
                        let pps = sets
                            .pps
                            .get(usize::from(slice.slice_pic_parameter_set_id))
                            .and_then(|p| p.as_ref())
                            .ok_or_else(|| {
                                Error::Demux(format!(
                                    "access unit {index}: PPS id {} not available",
                                    slice.slice_pic_parameter_set_id
                                ))
                            })?;
                        let sps = sets
                            .sps
                            .get(usize::from(pps.pps_seq_parameter_set_id))
                            .and_then(|s| s.as_ref())
                            .ok_or_else(|| {
                                Error::Demux(format!(
                                    "access unit {index}: SPS id {} not available",
                                    pps.pps_seq_parameter_set_id
                                ))
                            })?;
                        let info = output_info(&slice, sps);
                        picture = Some((
                            Picture {
                                nal_unit_type: header.nal_unit_type,
                                temporal_id: header.temporal_id(),
                                slice_pic_order_cnt_lsb: slice.slice_pic_order_cnt_lsb,
                                pic_output_flag: slice.pic_output_flag != 0,
                                first_after_eos: false,
                                log2_max_pic_order_cnt_lsb_minus4: sps
                                    .log2_max_pic_order_cnt_lsb_minus4,
                                first_in_stream: pictures.is_empty(),
                            },
                            info,
                        ));
                    }
                }
                36 => has_eos = true,
                _ => {}
            }
        }
        unit_eos.push(has_eos);
        match picture {
            Some((pic, info)) => {
                let picture_index = pictures.len();
                pictures.push(pic);
                infos.push(info);
                unit_picture.push(Some(picture_index));
            }
            None => unit_picture.push(None),
        }
    }

    let mut eos_pending = false;
    for (unit_index, picture_index) in unit_picture.iter().enumerate() {
        if let Some(picture_index) = *picture_index {
            pictures[picture_index].first_after_eos = eos_pending;
            eos_pending = false;
        }
        if unit_eos[unit_index] {
            eos_pending = true;
        }
    }

    if pictures.is_empty() {
        return Ok((0..units.len())
            .map(|position| UnitPlacement {
                position,
                output: true,
            })
            .collect());
    }

    let mut picture_placements: Vec<Placement> = poc::display_order(&pictures)?;
    poc::apply_output_process(&pictures, &mut picture_placements, &infos);

    let mut keys: Vec<(u64, i64)> = Vec::with_capacity(units.len());
    let mut last_key = (0u64, 0i64);
    for picture_index in &unit_picture {
        match picture_index {
            Some(index) => {
                last_key = (
                    picture_placements[*index].sequence,
                    picture_placements[*index].order_count,
                );
                keys.push(last_key);
            }
            None => keys.push(last_key),
        }
    }
    let mut indices: Vec<usize> = (0..units.len()).collect();
    indices.sort_by_key(|&index| keys[index]);
    let mut out = vec![
        UnitPlacement {
            position: 0,
            output: true,
        };
        units.len()
    ];
    for (position, &index) in indices.iter().enumerate() {
        out[index].position = position;
        out[index].output = unit_picture[index]
            .map(|picture_index| picture_placements[picture_index].output)
            .unwrap_or(true);
    }
    Ok(out)
}

/// What the output process needs from a picture's first slice segment
/// header and its SPS. A reference picture set that names an SPS entry
/// that does not exist counts as empty here; decoding reports it.
pub(super) fn output_info(slice: &super::slice::SliceHeader, sps: &super::params::Sps) -> OutputInfo {
    let highest = usize::from(sps.sps_max_sub_layers_minus1);
    let short_term_deltas = dpb::short_term_set(slice, sps)
        .map(|set| {
            set.delta_poc_s0
                .iter()
                .chain(&set.delta_poc_s1)
                .map(|&delta| i64::from(delta))
                .collect()
        })
        .unwrap_or_default();
    let long_term = dpb::long_term_refs(slice, sps)
        .map(|entries| {
            entries
                .iter()
                .map(|entry| LongTermEntry {
                    lsb: entry.lsb,
                    msb_cycle: entry.msb_cycle,
                })
                .collect()
        })
        .unwrap_or_default();
    OutputInfo {
        no_output_of_prior_pics_flag: slice.no_output_of_prior_pics_flag != 0,
        max_dec_pic_buffering: sps
            .sps_max_dec_pic_buffering_minus1
            .get(highest)
            .map_or(1, |&value| value.saturating_add(1)),
        max_num_reorder_pics: sps.sps_max_num_reorder_pics.get(highest).copied().unwrap_or(0),
        short_term_deltas,
        long_term,
    }
}

/// Display position of each access unit, counted from 0.
pub fn presentation_order(units: &[&[u8]]) -> Result<Vec<usize>, Error> {
    Ok(placements(units)?
        .into_iter()
        .map(|placement| placement.position)
        .collect())
}
