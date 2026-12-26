//! An access unit as it is read: parameter sets and slice segment headers.
//!
//! This depends on the parameter sets that came before, but on no other
//! picture. So a [`Unit`] stays true when a picture before it fails and
//! everything that does depend on it is worked out again.

use std::sync::Arc;

use super::picture::{MAX_LUMA_SAMPLES, MAX_SIDE};
use super::sample::MAX_BIT_DEPTH;
use super::slice_data::Settings;
use super::tiles::TileLayout;
use crate::codec::h265::nal::NalHeader;
use crate::codec::h265::params::{ParameterSets, Pps, Sps};
use crate::codec::h265::slice::{parse_slice_header_with_data, SliceHeader};
use crate::Error;

pub struct Unit {
    /// `None` if there are only parameter sets, SEI messages and the like.
    pub picture: Option<Arc<CodedPicture>>,
    /// It has an end of sequence NAL unit.
    pub ends_sequence: bool,
}

/// The slice segments of one picture and what they all share.
pub struct CodedPicture {
    pub sps: Sps,
    pub pps: Pps,
    pub settings: Settings,
    /// The NAL unit type of the first slice segment.
    pub nal_unit_type: u8,
    /// At least one, in tile scan order.
    pub segments: Vec<SliceSegment>,
    /// The active parameter sets alone. A picture keeps those it started with,
    /// whatever comes between its slice segments (7.4.2.4.2).
    sets: ParameterSets,
    /// The last of `segments` that is an independent one.
    independent: usize,
}

pub struct SliceSegment {
    pub header: SliceHeader,
    rbsp: Vec<u8>,
    data_offset: usize,
    /// `CtbAddrRsToTs[slice_segment_address]`.
    pub start_ts: usize,
}

impl SliceSegment {
    /// `slice_segment_data()` and what follows.
    pub fn data(&self) -> &[u8] {
        self.rbsp.get(self.data_offset..).unwrap_or(&[])
    }
}

impl Unit {
    /// Reads the NAL units of an access unit, each without start code or
    /// length prefix. New parameter sets go into `sets`, up to an error.
    pub fn read(nal_units: &[&[u8]], sets: &mut ParameterSets) -> Result<Unit, Error> {
        let mut picture: Option<CodedPicture> = None;
        let mut ends_sequence = false;
        for nal in nal_units {
            let Some(header) = NalHeader::parse(nal) else {
                continue;
            };
            if header.nuh_layer_id != 0 {
                continue;
            }
            match (header.nal_unit_type, &mut picture) {
                (0..=31, None) => picture = Some(CodedPicture::start(nal, header.nal_unit_type, sets)?),
                (0..=31, Some(picture)) => picture.add(nal)?,
                (32..=34, _) => sets.parse_nal(nal)?,
                (36, _) => ends_sequence = true,
                _ => {}
            }
        }
        Ok(Unit { picture: picture.map(Arc::new), ends_sequence })
    }
}

impl CodedPicture {
    /// The first slice segment of a picture activates its PPS, and that PPS's
    /// SPS, for the whole picture.
    fn start(nal: &[u8], nal_unit_type: u8, sets: &ParameterSets) -> Result<CodedPicture, Error> {
        let (mut header, _, rbsp, data_offset) = parse_slice_header_with_data(nal, sets, false)?;
        if header.first_slice_segment_in_pic_flag != 1 {
            return Err(Error::Decode(
                "H.265 first slice segment of a picture does not have first_slice_segment_in_pic_flag 1".into(),
            ));
        }
        let pps_id = header.slice_pic_parameter_set_id;
        let pps = sets
            .pps
            .get(usize::from(pps_id))
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Demux(format!("PPS id {pps_id} not available")))?;
        let sps_id = pps.pps_seq_parameter_set_id;
        let sps = sets
            .sps
            .get(usize::from(sps_id))
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Demux(format!("SPS id {sps_id} not available")))?;
        let tiles = check_active(sps, pps)?;
        let [width, height] = [sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples].map(u32::from);
        if u64::from(width) * u64::from(height) > MAX_LUMA_SAMPLES || width > MAX_SIDE || height > MAX_SIDE {
            return Err(Error::Decode("H.265 picture is larger than this decoder allows".into()));
        }
        let mut active = ParameterSets::new();
        active.pps[usize::from(pps_id)] = Some(pps.clone());
        active.sps[usize::from(sps_id)] = Some(sps.clone());
        header.slice_addr = header.slice_segment_address;
        let mut picture = CodedPicture {
            sps: sps.clone(),
            pps: pps.clone(),
            settings: Settings::new(sps, pps, tiles),
            nal_unit_type,
            segments: Vec::new(),
            sets: active,
            independent: 0,
        };
        picture.push(header, rbsp, data_offset)?;
        Ok(picture)
    }

    /// Adds a slice segment after the first.
    fn add(&mut self, nal: &[u8]) -> Result<(), Error> {
        let (header, _, rbsp, data_offset) = parse_slice_header_with_data(nal, &self.sets, false)?;
        self.join(header, rbsp, data_offset)
    }

    /// Adds a slice segment that is read. A dependent one takes what its header
    /// leaves out from the independent one before it (7.4.7.1).
    fn join(&mut self, mut header: SliceHeader, rbsp: Vec<u8>, data_offset: usize) -> Result<(), Error> {
        if header.first_slice_segment_in_pic_flag != 0 {
            return Err(Error::Decode("H.265 access unit contains more than one picture".into()));
        }
        let pps_id = self.first().slice_pic_parameter_set_id;
        if header.slice_pic_parameter_set_id != pps_id {
            return Err(Error::Decode(format!(
                "H.265 slice segment names PPS {} instead of the picture's PPS {pps_id}",
                header.slice_pic_parameter_set_id
            )));
        }
        if header.dependent_slice_segment_flag != 0 {
            header.inherit_dependent(&self.segments[self.independent].header);
        } else {
            header.slice_addr = header.slice_segment_address;
            self.independent = self.segments.len();
        }
        self.push(header, rbsp, data_offset)
    }

    fn push(&mut self, header: SliceHeader, rbsp: Vec<u8>, data_offset: usize) -> Result<(), Error> {
        let address = header.slice_segment_address as usize;
        let start_ts = self
            .settings
            .tiles
            .rs_to_ts
            .get(address)
            .map(|&ts| ts as usize)
            .ok_or_else(|| Error::Decode("H.265 slice segment address is outside the picture".into()))?;
        if self.segments.last().is_some_and(|last| start_ts <= last.start_ts) {
            return Err(Error::Decode(
                "H.265 slice segment addresses do not rise in tile-scan order".into(),
            ));
        }
        self.segments.push(SliceSegment { header, rbsp, data_offset, start_ts });
        Ok(())
    }

    /// The header of the first slice segment, for what is the same in all.
    pub fn first(&self) -> &SliceHeader {
        &self.segments[0].header
    }
}

/// Check an SPS for a picture format this decoder does not decode.
pub fn check_format(sps: &Sps) -> Result<(), Error> {
    if sps.separate_colour_plane_flag != 0 || sps.chroma_format_idc != 1 {
        let format = match sps.chroma_format_idc {
            0 => "monochrome",
            2 => "4:2:2",
            _ => "4:4:4",
        };
        return Err(Error::Decode(format!("H.265 {format} pictures are not decoded yet")));
    }
    let bits = sps.bit_depths().into_iter().max().unwrap_or(8);
    if bits > MAX_BIT_DEPTH {
        return Err(Error::Decode(format!("H.265 {bits}-bit pictures are not decoded yet")));
    }
    if sps.sps_range_extension_flag != 0 {
        return Err(Error::Decode("H.265 range extension is not decoded yet".into()));
    }
    Ok(())
}

/// Check a PPS for range extension tools this decoder does not decode.
pub fn check_range_extension(pps: &Pps) -> Result<(), Error> {
    let used = pps.cross_component_prediction_enabled_flag != 0
        || pps.chroma_qp_offset_list_enabled_flag != 0
        || pps.log2_max_transform_skip_block_size_minus2 != 0
        || pps.log2_sao_offset_scale_luma != 0
        || pps.log2_sao_offset_scale_chroma != 0;
    if pps.pps_extension_present_flag != 0 && pps.pps_range_extension_flag != 0 && used {
        return Err(Error::Decode("H.265 PPS range extension fields are not decoded yet".into()));
    }
    Ok(())
}

/// Check the active SPS and PPS for features this decoder does not decode, and
/// for a PPS that no longer fits the SPS.
fn check_active(sps: &Sps, pps: &Pps) -> Result<TileLayout, Error> {
    check_format(sps)?;
    check_range_extension(pps)?;
    let log2_ctb = sps.ctb_log2_size_y();
    let ctb_depth = log2_ctb.saturating_sub(sps.min_cb_log2_size_y());
    let misfit = if u32::from(pps.diff_cu_qp_delta_depth) > ctb_depth {
        "diff_cu_qp_delta_depth"
    } else if u32::from(pps.diff_cu_chroma_qp_offset_depth) > ctb_depth {
        "diff_cu_chroma_qp_offset_depth"
    } else if u32::from(pps.log2_parallel_merge_level_minus2) + 2 > log2_ctb {
        "log2_parallel_merge_level_minus2"
    } else {
        return TileLayout::new(sps, pps);
    };
    Err(Error::Decode(format!("H.265 PPS {misfit} does not fit the active SPS")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The slice segment at `address` with a quantization parameter to tell
    /// it by, which a dependent one does not have.
    fn header(address: u32, qp_delta: Option<i8>) -> SliceHeader {
        SliceHeader {
            slice_segment_address: address,
            dependent_slice_segment_flag: qp_delta.is_none().into(),
            slice_qp_delta: qp_delta.unwrap_or(0),
            ..SliceHeader::default()
        }
    }

    #[test]
    fn dependent_segments_take_after_the_last_independent_one() {
        // Four coding tree blocks of 16x16.
        let sps = Sps {
            pic_width_in_luma_samples: 64,
            pic_height_in_luma_samples: 16,
            log2_diff_max_min_luma_coding_block_size: 1,
            ..Sps::default()
        };
        let pps = Pps::default();
        let tiles = TileLayout::new(&sps, &pps).unwrap();
        let mut picture = CodedPicture {
            settings: Settings::new(&sps, &pps, tiles),
            sps,
            pps,
            nal_unit_type: 1,
            segments: Vec::new(),
            sets: ParameterSets::new(),
            independent: 0,
        };
        picture.push(header(0, Some(3)), Vec::new(), 0).unwrap();
        for (address, qp_delta) in [(1, Some(5)), (2, None), (3, None)] {
            picture.join(header(address, qp_delta), Vec::new(), 0).unwrap();
        }
        let seen: Vec<_> = picture
            .segments
            .iter()
            .map(|segment| (i32::from(segment.header.slice_qp_delta), segment.header.slice_addr as usize))
            .collect();
        assert_eq!(seen, [(3, 0), (5, 1), (5, 1), (5, 1)]);
        // Addresses have to rise, and to be in the picture.
        assert!(picture.join(header(3, None), Vec::new(), 0).is_err());
        assert!(picture.join(header(4, None), Vec::new(), 0).is_err());
    }
}
