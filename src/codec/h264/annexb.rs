//! Annex B byte-stream splitting.
//!
//! RTSP hands us length-prefixed AVCC packets that are already framed, so the
//! live path never needs this. Captures on disk are Annex B, though, and the
//! differential harness works from captures: to compare two decoders frame by
//! frame we first have to agree on where each frame's bytes begin and end.
//!
//! `h264-reader` splits NAL units for us but deliberately stops there, because
//! grouping NALs into access units needs slice-header context it does not want
//! to assume. We can assume it: the scope in [`super`] has no redundant slices,
//! which reduces spec 7.4.1.2.4 to the two rules in [`starts_picture`].
//!
//! In interlaced video a frame can be coded as two pictures, one per field, and
//! each is an access unit to the standard. Containers and players count frames
//! though, so [`access_units`] keeps the two together.

use h264_reader::nal::pps::PicParameterSet;
use h264_reader::nal::sps::{FrameMbsFlags, SeqParameterSet};
use h264_reader::nal::{Nal, RefNal};
use h264_reader::rbsp::BitRead;
use h264_reader::Context;

use crate::media::{Colour, PixelAspect};
use crate::Error;

use super::poc::{OrderInfo, Poc, PocState};
use super::picture::Structure;
use super::slice::parse_order;

/// Every NAL unit payload in an Annex B stream.
///
/// Yields the bytes *between* start codes, so each slice begins with the NAL
/// header byte. Trailing zero bytes are trimmed: an encoder is allowed to pad
/// with them and they are not part of the NAL.
pub fn nal_units(stream: &[u8]) -> impl Iterator<Item = &[u8]> {
    located_nal_units(stream).map(|(_, nal)| nal)
}

/// As [`nal_units`], but pairs each NAL with the offset of its start code.
///
/// [`access_units`] needs the start code included in the bytes it hands a
/// decoder, and the code is three or four bytes depending on the encoder's
/// mood, so the offset has to come from the scanner rather than be guessed
/// back from the payload position.
fn located_nal_units(stream: &[u8]) -> impl Iterator<Item = (usize, &[u8])> {
    NalUnits { stream, pos: 0 }
}

struct NalUnits<'a> {
    stream: &'a [u8],
    pos: usize,
}

impl<'a> Iterator for NalUnits<'a> {
    type Item = (usize, &'a [u8]);

    fn next(&mut self) -> Option<(usize, &'a [u8])> {
        let three = find_start_code(self.stream, self.pos)?;
        // A leading zero before the 3-byte code makes it the 4-byte form.
        let code = if three > self.pos && self.stream[three - 1] == 0 {
            three - 1
        } else {
            three
        };
        let start = three + 3;
        // The next start code terminates this NAL. Scanning for the 3-byte
        // form finds the 4-byte form too, with one leading zero left over for
        // the trailing-zero trim below to remove.
        let end = find_start_code(self.stream, start).unwrap_or(self.stream.len());
        self.pos = end;

        let nal = &self.stream[start..end];
        let trimmed = nal.len() - nal.iter().rev().take_while(|&&b| b == 0).count();
        Some((code, &nal[..trimmed]))
    }
}

/// Where the next `00 00 01` starts, at or after `from`.
pub(crate) fn find_start_code(data: &[u8], from: usize) -> Option<usize> {
    const BLOCK: usize = 32;
    let mut at = from;
    loop {
        // A start code can't begin in a block without two zero bytes in a
        // row, and compressed pictures hardly ever have that.
        let block = data.get(at..at.saturating_add(BLOCK + 1));
        let end = match block.and_then(<[u8]>::first_chunk::<{ BLOCK + 1 }>) {
            Some(block) => {
                let pairs = block[..BLOCK].iter().zip(&block[1..]);
                if !pairs.fold(false, |found, (&a, &b)| found | (a | b == 0)) {
                    at += BLOCK;
                    continue;
                }
                at + BLOCK
            }
            None => data.len(),
        };
        while at < end {
            if data[at] == 0 && data.get(at..at + 3) == Some(&[0, 0, 1]) {
                return Some(at);
            }
            at += 1;
        }
        if at >= data.len() {
            return None;
        }
    }
}

/// Pixel dimensions from the stream's first SPS.
///
/// Shared by every demuxer that reads Annex B directly (elementary streams
/// and MPEG-TS's video PES payload): both need a track's width/height before
/// a single packet is handed out, and both get there the same way.
pub fn sps_dimensions(stream: &[u8]) -> Option<(u32, u32)> {
    nal_units(stream).find_map(|nal| {
        if nal.first()? & 0x1f != 7 {
            return None;
        }
        let rn = h264_reader::nal::RefNal::new(nal, &[], true);
        h264_reader::nal::sps::SeqParameterSet::from_bits(rn.rbsp_bits())
            .ok()?
            .pixel_dimensions()
            .ok()
    })
}

/// Colour labels from the first SPS whose VUI holds them, or the default when
/// none does.
///
/// `video_full_range_flag` counts even when there is no colour description.
pub fn sps_colour(stream: &[u8]) -> Colour {
    nal_units(stream)
        .filter(|nal| nal.first().is_some_and(|b| b & 0x1f == 7))
        .find_map(|nal| {
            let rn = h264_reader::nal::RefNal::new(nal, &[], true);
            let sps = h264_reader::nal::sps::SeqParameterSet::from_bits(rn.rbsp_bits()).ok()?;
            let signal = sps.vui_parameters?.video_signal_type?;
            Some(match signal.colour_description {
                Some(desc) => Colour {
                    primaries: desc.colour_primaries,
                    transfer: desc.transfer_characteristics,
                    matrix: desc.matrix_coefficients,
                    full_range: Some(signal.video_full_range_flag),
                },
                None => Colour {
                    full_range: Some(signal.video_full_range_flag),
                    ..Colour::default()
                },
            })
        })
        .unwrap_or_default()
}

/// Pixel shape from the first SPS whose VUI holds aspect ratio information,
/// or `None` when none states one.
///
/// `AspectRatioInfo::get` is `None` for unspecified and reserved ids and
/// for an extended ratio with a 0, which leave the shape unstated.
pub fn sps_pixel_aspect(stream: &[u8]) -> Option<PixelAspect> {
    for nal in nal_units(stream) {
        if !nal.first().is_some_and(|b| b & 0x1f == 7) {
            continue;
        }
        let rn = h264_reader::nal::RefNal::new(nal, &[], true);
        let Ok(sps) = h264_reader::nal::sps::SeqParameterSet::from_bits(rn.rbsp_bits()) else {
            continue;
        };
        let Some(info) = sps.vui_parameters.and_then(|vui| vui.aspect_ratio_info) else {
            continue;
        };
        let (width, height) = info.get()?;
        return PixelAspect::new(u64::from(width), u64::from(height));
    }
    None
}

/// The frame rate declared by the stream's first SPS VUI timing info, rounded
/// to the nearest whole frame per second.
///
/// Elementary streams carry no timestamps, so this is the only rate signal in
/// the bitstream itself. Spec 7.4.2.1.1: a progressive frame period is
/// `2 * num_units_in_tick / time_scale` seconds, hence the factor of two.
/// Returns `None` when the SPS has no timing info, or when it does not describe
/// a frame rate (see [`timing_frame_rate`]).
pub fn sps_frame_rate(stream: &[u8]) -> Option<u32> {
    nal_units(stream).find_map(|nal| {
        if nal.first()? & 0x1f != 7 {
            return None;
        }
        let rn = h264_reader::nal::RefNal::new(nal, &[], true);
        let sps =
            h264_reader::nal::sps::SeqParameterSet::from_bits(rn.rbsp_bits()).ok()?;
        let timing = sps.vui_parameters.as_ref()?.timing_info.as_ref()?;
        timing_frame_rate(timing.num_units_in_tick, timing.time_scale)
    })
}

/// The highest frame rate any H.264 level allows (spec A.3.1).
const MAX_FRAME_RATE: f64 = 300.0;

/// The frame rate VUI timing stands for, or `None` when it is not one.
///
/// Some encoders write the clock of a variable-rate source here instead, such
/// as 2,000,000 ticks a second. Read as a rate, that would put every picture
/// at time zero.
fn timing_frame_rate(num_units_in_tick: u32, time_scale: u32) -> Option<u32> {
    let fps = f64::from(time_scale) / (2.0 * f64::from(num_units_in_tick));
    let rounded = fps.round();
    // A zero tick counter gives infinity or NaN, which this refuses too.
    (1.0..=MAX_FRAME_RATE)
        .contains(&rounded)
        .then_some(rounded as u32)
}

/// The stream's first SPS and PPS, start codes included, as `extra_data`.
pub fn parameter_sets(stream: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut have_sps = false;
    let mut have_pps = false;
    for nal in nal_units(stream) {
        let kind = match nal.first() {
            Some(b) => b & 0x1f,
            None => continue,
        };
        let take = (kind == 7 && !have_sps) || (kind == 8 && !have_pps);
        if !take {
            if have_sps && have_pps {
                break;
            }
            continue;
        }
        have_sps |= kind == 7;
        have_pps |= kind == 8;
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    out
}

/// The display position of each access unit, counted from 0. One with both
/// fields of a frame has one position.
///
/// Picture order counts are derived, and each sequence (split at a new
/// sequence start) is sorted by them, keeping file order for equal counts.
///
/// A stream with no B slice hardly ever has another order than the file's, so
/// if its headers can't be read, that is what is returned: it can still be
/// copied.
pub fn presentation_order(units: &[&[u8]]) -> Result<Vec<usize>, Error> {
    derived_order(units).or_else(|error| {
        let mut nals = units.iter().flat_map(|unit| nal_units(unit));
        if nals.any(|nal| is_b_slice(nal) == Some(true)) {
            return Err(error);
        }
        Ok((0..units.len()).collect())
    })
}

/// [`presentation_order`] for headers that can all be read.
fn derived_order(units: &[&[u8]]) -> Result<Vec<usize>, Error> {
    let mut ctx = Context::default();
    let mut state = PocState::default();
    let mut outputs = Vec::with_capacity(units.len());
    let mut starts = Vec::with_capacity(units.len());
    let mut previous = Poc {
        decoding: 0,
        output: 0,
        decoding_fields: [0; 2],
        output_fields: [0; 2],
        starts_sequence: false,
    };

    for (index, unit) in units.iter().enumerate() {
        let mut first: Option<(OrderInfo, Poc)> = None;
        let mut second = None;
        for nal in nal_units(unit) {
            let kind = match nal.first() {
                Some(header) => header & 0x1f,
                None => continue,
            };
            let result = match kind {
                7 => {
                    let bits = RefNal::new(nal, &[], true).rbsp_bits();
                    match SeqParameterSet::from_bits(bits) {
                        Ok(sps) => {
                            ctx.put_seq_param_set(sps);
                            Ok(())
                        }
                        Err(e) => Err(Error::Decode(format!("invalid SPS: {e:?}"))),
                    }
                }
                8 => {
                    let bits = RefNal::new(nal, &[], true).rbsp_bits();
                    match PicParameterSet::from_bits(&ctx, bits) {
                        Ok(pps) => {
                            ctx.put_pic_param_set(pps);
                            Ok(())
                        }
                        Err(e) => Err(Error::Decode(format!("invalid PPS: {e:?}"))),
                    }
                }
                // The slices of a field can be followed by those of the other.
                1 | 5 if second.is_none() => match &first {
                    None => parse_order(&ctx, nal).map(|info| {
                        let poc = state.next(&info);
                        first = Some((info, poc));
                    }),
                    Some((info, _)) if info.structure != Structure::Frame => {
                        parse_order(&ctx, nal).map(|other| {
                            second = other.completes(info).then(|| state.next(&other));
                        })
                    }
                    Some(_) => Ok(()),
                },
                _ => Ok(()),
            };
            if let Err(error) = result {
                let message = match error {
                    Error::Decode(message) => message,
                    other => other.to_string(),
                };
                return Err(Error::Decode(format!(
                    "access unit {index}: {message}"
                )));
            }
        }
        let poc = match first {
            Some((_, poc)) => second.map_or(poc, |second| poc.with_second_field(second)),
            None => Poc {
                starts_sequence: false,
                ..previous
            },
        };
        outputs.push(poc.output);
        starts.push(poc.starts_sequence);
        previous = poc;
    }

    let boundaries = starts
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(index, &starts_sequence)| starts_sequence.then_some(index))
        .chain(std::iter::once(units.len()));
    let mut order = vec![0usize; units.len()];
    let mut position = 0;
    let mut part_start = 0;
    for index in boundaries {
        let mut indices: Vec<usize> = (part_start..index).collect();
        indices.sort_by_key(|&unit| outputs[unit]);
        for (place, unit) in indices.into_iter().enumerate() {
            order[unit] = position + place;
        }
        position += index - part_start;
        part_start = index;
    }
    Ok(order)
}

/// Whether `nal`'s slice header says B, or `None` for a non-slice NAL or a
/// header that cannot be read that far.
fn is_b_slice(nal: &[u8]) -> Option<bool> {
    let kind = *nal.first()? & 0x1f;
    if !matches!(kind, 1 | 5) {
        return None;
    }
    let mut bits = RefNal::new(nal, &[], true).rbsp_bits();
    bits.read_ue("first_mb_in_slice").ok()?;
    let slice_type = bits.read_ue("slice_type").ok()?;
    Some(matches!(slice_type, 1 | 6))
}

/// Access units, as slices of the original stream including their start codes.
///
/// Each element can be handed to a decoder as one frame's worth of bytes. The
/// two fields of a frame stay together.
pub fn access_units(stream: &[u8]) -> Vec<&[u8]> {
    // Where each one starts.
    let mut starts = Vec::new();
    let mut fields = FieldPairs::default();
    let mut planes = ColourPlanes::default();
    let mut seen_vcl = false;

    for (offset, nal) in located_nal_units(stream) {
        let is_another_plane = planes.next(nal, seen_vcl);
        if starts.is_empty() || (starts_picture(nal, seen_vcl) && !is_another_plane) {
            // Include the start code, which a decoder needs to resynchronise.
            starts.push(offset);
            seen_vcl = false;
        }
        let is_second_field = fields.next(nal, !seen_vcl);
        if is_second_field && starts.len() > 1 {
            starts.pop();
        }
        seen_vcl |= is_vcl(nal);
    }

    let ends = starts.iter().skip(1).copied().chain(std::iter::once(stream.len()));
    starts.iter().zip(ends).map(|(&start, end)| &stream[start..end]).collect()
}

/// Finds the pictures that complete a frame of which the picture before was the
/// first field.
#[derive(Default)]
struct FieldPairs {
    context: Context,
    /// Whether the stream has had any interlaced video. If not, there is no
    /// need to look into slice headers.
    interlaced: bool,
    /// The last picture, if it was a field without the other one.
    waiting: Option<OrderInfo>,
}

impl FieldPairs {
    /// Takes the next NAL unit and tells whether a second field starts with it.
    /// `may_start` says whether it is the first slice of its picture, if it is
    /// a slice. One that can't be read is left for the decoder to complain
    /// about.
    fn next(&mut self, nal: &[u8], may_start: bool) -> bool {
        let bits = || RefNal::new(nal, &[], true).rbsp_bits();
        match nal_unit_type(nal) {
            Some(7) => {
                if let Ok(sps) = SeqParameterSet::from_bits(bits()) {
                    self.interlaced |= !matches!(sps.frame_mbs_flags, FrameMbsFlags::Frames);
                    self.context.put_seq_param_set(sps);
                }
                false
            }
            Some(8) => {
                if let Ok(pps) = PicParameterSet::from_bits(&self.context, bits()) {
                    self.context.put_pic_param_set(pps);
                }
                false
            }
            Some(1 | 5) if self.interlaced && may_start => {
                let picture = parse_order(&self.context, nal).ok();
                let first = self.waiting.take();
                if let (Some(first), Some(picture)) = (&first, &picture) {
                    if picture.completes(first) {
                        return true;
                    }
                }
                self.waiting = picture.filter(|picture| picture.structure != Structure::Frame);
                false
            }
            _ => false,
        }
    }
}

/// Finds the slices that start a plane of a picture, and not a picture, in
/// streams that code the three planes of 4:4:4 video apart.
#[derive(Default)]
struct ColourPlanes {
    /// Whether the last sequence parameter set says that they are.
    separate: bool,
    /// Those of the picture that have begun, one bit each.
    begun: u8,
}

impl ColourPlanes {
    /// Takes the next NAL unit and tells whether the first slice of another
    /// plane starts with it. `seen_vcl` says whether the picture has any slices
    /// yet.
    fn next(&mut self, nal: &[u8], seen_vcl: bool) -> bool {
        if !seen_vcl {
            self.begun = 0;
        }
        match nal_unit_type(nal) {
            Some(7) => {
                let bits = RefNal::new(nal, &[], true).rbsp_bits();
                if let Ok(sps) = SeqParameterSet::from_bits(bits) {
                    self.separate = sps.chroma_info.separate_colour_plane_flag;
                }
                false
            }
            Some(1 | 5) if self.separate => {
                let plane = first_of_plane(nal).unwrap_or(0);
                let is_another = seen_vcl && self.begun & plane == 0;
                // A plane that has begun already is one of the next picture.
                self.begun = if is_another { self.begun | plane } else { plane };
                is_another
            }
            _ => false,
        }
    }
}

/// The bit of the plane that starts with this slice, or none if the slice is
/// further down in its plane. Only for slices that name their plane.
fn first_of_plane(nal: &[u8]) -> Option<u8> {
    let mut bits = RefNal::new(nal, &[], true).rbsp_bits();
    if bits.read_ue("first_mb_in_slice").ok()? != 0 {
        return None;
    }
    bits.read_ue("slice_type").ok()?;
    bits.read_ue("pic_parameter_set_id").ok()?;
    let plane: u8 = bits.read(2, "colour_plane_id").ok()?;
    Some(1 << plane)
}

/// Whether `nal` is the first NAL of a new picture.
///
/// Both rules are conditioned on a slice having already been seen, because
/// nothing can close an access unit that has not yet opened one: the leading
/// SPS and PPS of an IDR belong to the picture that follows them, not to a
/// unit of their own.
///
/// Given that, a slice starts a new picture when its `first_mb_in_slice` is
/// zero, which as a `ue(v)` is exactly a leading 1 bit. A parameter set, SEI
/// or delimiter starts one unconditionally, since those may only precede
/// slice data and so cannot belong to the picture already in progress.
fn starts_picture(nal: &[u8], seen_vcl: bool) -> bool {
    if !seen_vcl {
        return false;
    }
    match nal_unit_type(nal) {
        Some(1 | 5) => nal.get(1).is_some_and(|b| b & 0x80 != 0),
        // SEI, SPS, PPS, AUD.
        Some(6..=9) => true,
        _ => false,
    }
}

fn nal_unit_type(nal: &[u8]) -> Option<u8> {
    Some(nal.first()? & 0x1f)
}

/// Whether this NAL carries coded slice data, as opposed to metadata.
fn is_vcl(nal: &[u8]) -> bool {
    matches!(nal_unit_type(nal), Some(1..=5))
}

/// Builds parameter sets for tests that need one no fixture has.
#[cfg(test)]
pub(crate) mod test_sps {
    struct Bits {
        bytes: Vec<u8>,
        current: u8,
        count: u8,
    }

    impl Bits {
        fn new() -> Self {
            Bits {
                bytes: Vec::new(),
                current: 0,
                count: 0,
            }
        }

        fn u(&mut self, value: u64, bits: u8) {
            for shift in (0..bits).rev() {
                self.current = (self.current << 1) | ((value >> shift) & 1) as u8;
                self.count += 1;
                if self.count == 8 {
                    self.bytes.push(self.current);
                    self.current = 0;
                    self.count = 0;
                }
            }
        }

        fn ue(&mut self, value: u64) {
            let code = value + 1;
            let bits = 64 - code.leading_zeros() as u8;
            for _ in 0..bits - 1 {
                self.u(0, 1);
            }
            self.u(code, bits);
        }

        fn trailing(&mut self) {
            self.u(1, 1);
            while self.count != 0 {
                self.u(0, 1);
            }
        }
    }

    fn escape(rbsp: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut zeros = 0;
        for &b in rbsp {
            if zeros >= 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        out
    }

    /// An IDR picture and P pictures that nothing refers to, cut off soon after
    /// their slice headers, with these picture order counts.
    pub(crate) fn p_stream(counts: &[u64]) -> Vec<u8> {
        let mut out = sps_stream(None);
        let mut pps = Bits::new();
        pps.ue(0); // pic_parameter_set_id
        pps.ue(0); // seq_parameter_set_id
        pps.u(0, 2); // CAVLC, no picture order of the bottom field
        pps.ue(0); // one slice group
        pps.ue(0); // one reference in list 0
        pps.ue(0); // and in list 1
        pps.u(0, 3); // no weights
        for _ in 0..3 {
            pps.ue(0); // quantizers of 26, no offset
        }
        pps.u(0, 3); // no deblocking control, constrained intra or redundancy
        pps.trailing();
        out.extend_from_slice(&[0, 0, 0, 1, 0x68]);
        out.extend_from_slice(&escape(&pps.bytes));
        for (i, &count) in counts.iter().enumerate() {
            let mut slice = Bits::new();
            slice.ue(0); // first_mb_in_slice
            slice.ue(if i == 0 { 7 } else { 5 }); // slice_type
            slice.ue(0); // pic_parameter_set_id
            slice.u(u64::from(i > 0), 4); // frame_num
            if i == 0 {
                slice.ue(0); // idr_pic_id
            }
            slice.u(count, 4); // pic_order_cnt_lsb
            slice.u(0, 2); // sliding window; or the usual number and order of references
            slice.ue(0); // slice_qp_delta
            slice.u(0xff, 8); // the start of the macroblocks
            slice.trailing();
            out.extend_from_slice(&[0, 0, 0, 1, if i == 0 { 0x65 } else { 0x01 }]);
            out.extend_from_slice(&escape(&slice.bytes));
        }
        out
    }

    /// `video_signal_type`: the range flag, then primaries, transfer and matrix.
    /// `None` is an SPS with no VUI.
    type Signal = Option<(bool, Option<(u8, u8, u8)>)>;

    /// An Annex B stream holding one baseline-profile SPS.
    pub(crate) fn sps_stream(signal: Signal) -> Vec<u8> {
        sps_stream_with_aspect(signal, None)
    }

    /// An Annex B stream holding one baseline-profile SPS whose VUI states
    /// `aspect` when given.
    pub(crate) fn sps_stream_with_aspect(
        signal: Signal,
        aspect: Option<(u16, u16)>,
    ) -> Vec<u8> {
        let mut b = Bits::new();
        b.u(66, 8); // baseline profile
        b.u(0, 8);
        b.u(30, 8);
        b.ue(0); // seq_parameter_set_id
        b.ue(0); // log2_max_frame_num_minus4
        b.ue(0); // pic_order_cnt_type
        b.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        b.ue(1); // max_num_ref_frames
        b.u(0, 1); // gaps_in_frame_num_value_allowed_flag
        b.ue(19);
        b.ue(17);
        b.u(1, 1); // frame_mbs_only_flag
        b.u(1, 1); // direct_8x8_inference_flag
        b.u(0, 1); // frame_cropping_flag
        match signal {
            None => b.u(0, 1),
            Some((full_range, colour)) => {
                b.u(1, 1); // vui_parameters_present_flag
                match aspect {
                    None => b.u(0, 1), // aspect_ratio_info_present_flag
                    Some((width, height)) => {
                        b.u(1, 1);
                        match (width, height) {
                            (1, 1) => b.u(1, 8),
                            (12, 11) => b.u(2, 8),
                            (16, 11) => b.u(4, 8),
                            (40, 33) => b.u(5, 8),
                            _ => {
                                b.u(255, 8);
                                b.u(u64::from(width), 16);
                                b.u(u64::from(height), 16);
                            }
                        }
                    }
                }
                b.u(0, 1); // overscan_info_present_flag
                b.u(1, 1); // video_signal_type_present_flag
                b.u(5, 3); // video_format
                b.u(u64::from(full_range), 1);
                match colour {
                    None => b.u(0, 1),
                    Some((p, t, m)) => {
                        b.u(1, 1);
                        b.u(u64::from(p), 8);
                        b.u(u64::from(t), 8);
                        b.u(u64::from(m), 8);
                    }
                }
                b.u(0, 1); // chroma_loc_info_present_flag
                b.u(0, 1); // timing_info_present_flag
                b.u(0, 1); // nal_hrd_parameters_present_flag
                b.u(0, 1); // vcl_hrd_parameters_present_flag
                b.u(0, 1); // pic_struct_present_flag
                b.u(0, 1); // bitstream_restriction_flag
            }
        }
        b.trailing();
        let mut out = vec![0, 0, 0, 1, 0x67];
        out.extend_from_slice(&escape(&b.bytes));
        out
    }
}

/// Whether an SEI NAL unit says that decoding can start here
/// (`recovery_point`, payload type 6: D.1.8).
pub(crate) fn is_recovery_point(nal: &[u8]) -> bool {
    let mut payload = Vec::with_capacity(nal.len());
    for &byte in nal.iter().skip(1) {
        // An emulation prevention byte.
        if byte == 3 && payload.ends_with(&[0, 0]) {
            continue;
        }
        payload.push(byte);
    }
    let mut rest = &payload[..];
    // A message has at least two bytes, and the trailing bits are one.
    while rest.len() > 2 {
        let mut number = || {
            let count = rest.iter().take_while(|&&byte| byte == 0xff).count();
            let last = usize::from(*rest.get(count)?);
            rest = &rest[count + 1..];
            Some(count * 255 + last)
        };
        let (Some(kind), Some(size)) = (number(), number()) else {
            return false;
        };
        if kind == 6 {
            return true;
        }
        rest = rest.get(size..).unwrap_or_default();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::test_sps::{p_stream, sps_stream, sps_stream_with_aspect};
    use super::*;

    /// Builds an Annex B stream from `(nal_type, four_byte_start_code)` pairs.
    /// The second payload byte is 0x80, marking `first_mb_in_slice = 0`.
    fn stream(nals: &[(u8, bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(kind, long) in nals {
            out.extend_from_slice(if long { &[0, 0, 0, 1] } else { &[0, 0, 1] });
            out.extend_from_slice(&[kind, 0x80]);
        }
        out
    }

    #[test]
    fn both_start_code_lengths_split_the_same_way() {
        let short = stream(&[(7, false), (8, false), (5, false)]);
        let long = stream(&[(7, true), (8, true), (5, true)]);
        assert_eq!(nal_units(&short).count(), 3);
        assert_eq!(nal_units(&long).count(), 3);
        assert!(nal_units(&long).all(|n| n.len() == 2));
    }

    #[test]
    fn leading_garbage_before_the_first_start_code_is_skipped() {
        let mut s = vec![0xde, 0xad, 0xbe, 0xef];
        s.extend_from_slice(&stream(&[(5, true)]));
        let nals: Vec<_> = nal_units(&s).collect();
        assert_eq!(nals, vec![&[5u8, 0x80][..]]);
    }

    #[test]
    fn parameter_sets_attach_to_the_slice_that_follows_them() {
        let s = stream(&[(7, true), (8, true), (5, true), (1, true)]);
        let units = access_units(&s);
        // SPS+PPS+IDR is one access unit; the following P slice is another.
        assert_eq!(units.len(), 2);
        assert_eq!(nal_units(units[0]).count(), 3);
        assert_eq!(nal_units(units[1]).count(), 1);
    }

    #[test]
    fn a_slice_continuing_a_picture_does_not_open_an_access_unit() {
        let mut s = stream(&[(5, true)]);
        // A second slice of the same picture: first_mb_in_slice != 0, so the
        // leading bit of the payload is clear.
        s.extend_from_slice(&[0, 0, 0, 1, 5, 0x40]);
        assert_eq!(access_units(&s).len(), 1);
    }

    #[test]
    fn access_units_partition_the_stream_without_loss() {
        let s = stream(&[(7, true), (5, true), (1, false), (1, true)]);
        let units = access_units(&s);
        assert_eq!(units.concat(), s);
    }

    #[test]
    fn vui_timing_that_is_not_a_frame_rate_is_ignored() {
        assert_eq!(timing_frame_rate(1, 50), Some(25));
        assert_eq!(timing_frame_rate(1001, 60000), Some(30));
        assert_eq!(timing_frame_rate(1, 600), Some(300));
        // A clock, not a rate: seen in variable-rate files from x264.
        assert_eq!(timing_frame_rate(1, 2_000_000), None);
        assert_eq!(timing_frame_rate(0, 50), None);
        assert_eq!(timing_frame_rate(0, 0), None);
        assert_eq!(timing_frame_rate(1, 0), None);
        assert_eq!(timing_frame_rate(100, 60), None);
    }

    /// P pictures can be stored in another order than they are shown in, too.
    #[test]
    fn p_pictures_are_put_in_order() {
        let stream = p_stream(&[0, 8, 4, 2, 6, 7, 5]);
        let units = access_units(&stream);
        assert!(units.iter().flat_map(|unit| nal_units(unit)).all(|nal| is_b_slice(nal) != Some(true)));
        assert_eq!(presentation_order(&units).unwrap(), [0, 6, 2, 1, 4, 5, 3]);
        // The same without parameter sets: nobody can tell the order.
        let (sets, _) = located_nal_units(&stream).nth(2).unwrap();
        let units = access_units(&stream[sets..]);
        assert_eq!(presentation_order(&units).unwrap(), [0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn streams_without_b_slices_keep_file_order() {
        for fixture in [
            &include_bytes!("../../../tests/fixtures/tapo-1080p-cabac-8x8.h264")[..],
            &include_bytes!("../../../tests/fixtures/openh264-256x128-cabac-2slice.h264")[..],
            &include_bytes!("../../../tests/fixtures/x264-352x288-ref3-cabac.h264")[..],
        ] {
            let units = access_units(fixture);
            let order = presentation_order(&units).unwrap();
            assert_eq!(order, (0..units.len()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn sps_colour_reads_the_vui_and_defaults_when_missing() {
        assert_eq!(sps_colour(&[]), Colour::default());
        assert_eq!(sps_colour(&sps_stream(None)), Colour::default());
        assert_eq!(
            sps_colour(&sps_stream(Some((true, None)))),
            Colour {
                full_range: Some(true),
                ..Colour::default()
            }
        );
        assert_eq!(
            sps_colour(&sps_stream(Some((false, Some((1, 1, 1)))))),
            Colour {
                primaries: 1,
                transfer: 1,
                matrix: 1,
                full_range: Some(false),
            }
        );
        assert_eq!(
            sps_colour(&sps_stream(Some((true, Some((9, 18, 9)))))),
            Colour {
                primaries: 9,
                transfer: 18,
                matrix: 9,
                full_range: Some(true),
            }
        );
        // A damaged SPS is the default, never an error.
        let mut truncated = sps_stream(Some((true, Some((1, 1, 1)))));
        truncated.truncate(truncated.len() - 2);
        assert_eq!(sps_colour(&truncated), Colour::default());
    }

    #[test]
    fn sps_pixel_aspect_reads_aspect_ratio_info_or_none() {
        use crate::demux::Demuxer;
        let signal = Some((false, Some((1, 1, 1))));
        assert_eq!(sps_pixel_aspect(&[]), None);
        assert_eq!(sps_pixel_aspect(&sps_stream(None)), None);
        // A VUI whose aspect_ratio_info_present_flag is clear states nothing.
        assert_eq!(sps_pixel_aspect(&sps_stream(signal)), None);
        assert_eq!(
            sps_pixel_aspect(&sps_stream_with_aspect(signal, Some((16, 11)))),
            PixelAspect::new(16, 11)
        );
        assert_eq!(
            sps_pixel_aspect(&sps_stream_with_aspect(signal, Some((1, 1)))),
            Some(PixelAspect::SQUARE)
        );
        // An extended ratio is reduced through PixelAspect.
        assert_eq!(
            sps_pixel_aspect(&sps_stream_with_aspect(signal, Some((32, 22)))),
            PixelAspect::new(16, 11)
        );
        // Unspecified, reserved and zero extended ratios state nothing.
        assert_eq!(
            sps_pixel_aspect(&sps_stream_with_aspect(signal, Some((0, 11)))),
            None
        );

        // The 16:11 fixture's SPS, taken out of its avcC record.
        let fixture = include_bytes!("../../../tests/fixtures/x264-aac-352x288-sar16x11.mp4");
        let demux = crate::demux::Mp4Demuxer::new(fixture).unwrap();
        let sets =
            crate::codec::h264::avcc::annexb_parameter_sets(&demux.tracks()[0].extra_data)
                .unwrap();
        assert_eq!(
            sps_pixel_aspect(&sets),
            PixelAspect::new(16, 11)
        );
    }

    #[test]
    fn an_empty_stream_yields_nothing() {
        assert_eq!(access_units(&[]).len(), 0);
        assert_eq!(nal_units(&[]).count(), 0);
    }

    #[test]
    fn start_codes_are_found_wherever_they_are() {
        for length in 0..80 {
            for at in 0..length {
                let mut data = vec![0xffu8; length];
                data[at] = 0;
                assert_eq!(find_start_code(&data, 0), None);
                if at + 3 <= length {
                    data[at..at + 3].copy_from_slice(&[0, 0, 1]);
                    assert_eq!(find_start_code(&data, 0), Some(at), "{at} of {length}");
                    assert_eq!(find_start_code(&data, at), Some(at));
                    assert_eq!(find_start_code(&data, at + 1), None);
                }
            }
        }
        assert_eq!(find_start_code(&[0, 0, 0, 1], 0), Some(1));
        assert_eq!(find_start_code(&[0, 0], 5), None);
    }
}
