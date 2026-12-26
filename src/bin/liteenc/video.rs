//! Decoding a video track, whatever its codec and framing.
//!
//! This is the only place in `liteenc` that knows which codecs can be
//! decoded. A new decoder is one more [`VideoDecoder`] variant and its arms.

use h264_reader::nal::sps::SeqParameterSet;
use h264_reader::nal::{Nal, RefNal};

use lite_encoder::codec::h264::{annexb, avcc, decoder};
use lite_encoder::codec::h265::nal::NalHeader;
use lite_encoder::codec::h265::{frontend, hvcc, info as hevc_info};
use lite_encoder::media::{Codec, Decoder, Frame, Packet, PixelAspect, Track};
use lite_encoder::Error;

use crate::run::Failure;

/// The decoder for one video track. Takes the track's packets as the demuxer
/// returns them and gives back pictures in display order, each with the time
/// of the packet it came from.
pub enum VideoDecoder {
    H264(Box<decoder::Frontend>, SourceFraming),
    H265(Box<frontend::Frontend>, SourceFraming),
}

impl VideoDecoder {
    /// The codecs [`VideoDecoder::new`] takes.
    pub const CODECS: &'static [Codec] = &[Codec::H264, Codec::H265];

    /// Refuse a track that cannot be decoded, going by its codec and its
    /// parameter sets.
    pub fn check(track: &Track) -> Result<(), Failure> {
        match track.codec {
            Codec::H264 => Ok(()),
            Codec::H265 => hevc_info::check_decodable(&track.extra_data).map_err(|e| {
                let reason = match e {
                    Error::Decode(reason) => reason,
                    other => other.to_string(),
                };
                let format = hevc_info::from_extra_data(&track.extra_data)
                    .map(|info| format!(" ({}, {})", info.profile, info.pixel_format))
                    .unwrap_or_default();
                Failure::unsupported(format!("cannot decode hevc{format}: {reason}"))
            }),
            other => Err(Failure::unsupported(format!(
                "cannot decode {}; this build decodes h264 and h265",
                other.name()
            ))),
        }
    }

    pub fn new(track: &Track) -> Result<Self, Failure> {
        Self::check(track)?;
        let extra_data = &track.extra_data;
        Ok(if track.codec == Codec::H265 {
            VideoDecoder::H265(Box::default(), SourceFraming::h265(extra_data)?)
        } else {
            VideoDecoder::H264(Box::default(), SourceFraming::h264(extra_data)?)
        })
    }

    pub fn decode(&mut self, pkt: &Packet) -> Result<Vec<Frame>, Failure> {
        Ok(match self {
            VideoDecoder::H264(frontend, framing) => {
                frontend.decode_access_unit(&framing.annexb(pkt)?, pkt.pts)?
            }
            VideoDecoder::H265(frontend, framing) => {
                frontend.decode_access_unit(&framing.annexb(pkt)?, pkt.pts)?
            }
        })
    }

    /// The pictures still waiting at the end of the track.
    pub fn flush(&mut self) -> Result<Vec<Frame>, Failure> {
        Ok(match self {
            VideoDecoder::H264(frontend, _) => frontend.flush()?,
            VideoDecoder::H265(frontend, _) => frontend.flush()?,
        })
    }
}

/// Rewrites a sample whose NAL units each follow a length of the given size
/// as Annex B.
type ToAnnexb = fn(&[u8], usize) -> Result<Vec<u8>, Error>;

/// How a track's packets are framed, and how to get Annex B, the only
/// framing the decoders accept, back out of them.
pub struct SourceFraming {
    /// The size of the length in front of each NAL unit, and what rewrites
    /// it. `None` when the packets carry start codes already.
    lengths: Option<(usize, ToAnnexb)>,
    /// The track's own parameter sets, as Annex B.
    parameter_sets: Vec<u8>,
    /// Whether the decoder still has to be given `parameter_sets` once, even
    /// if the first packet is not marked as a keyframe.
    first: bool,
}

impl SourceFraming {
    fn h264(extra_data: &[u8]) -> Result<Self, Failure> {
        if !avcc::is_avcc_record(extra_data) {
            return Ok(SourceFraming {
                lengths: None,
                parameter_sets: Vec::new(),
                first: false,
            });
        }
        Ok(SourceFraming {
            lengths: Some((avcc::nal_length_size(extra_data)?, avcc::access_unit_to_annexb)),
            parameter_sets: avcc::annexb_parameter_sets(extra_data)?,
            first: false,
        })
    }

    fn h265(extra_data: &[u8]) -> Result<Self, Failure> {
        if !hvcc::is_record(extra_data) {
            return Ok(SourceFraming {
                lengths: None,
                parameter_sets: extra_data.to_vec(),
                first: true,
            });
        }
        // An `hev1` track may keep every parameter set in its samples and
        // leave the record without any.
        let record = hvcc::parse_record(extra_data)?;
        let has_sets = record
            .arrays
            .iter()
            .any(|array| matches!(array.nal_unit_type, 32..=34) && !array.nals.is_empty());
        Ok(SourceFraming {
            lengths: Some((hvcc::nal_length_size(extra_data)?, hvcc::access_unit_to_annexb)),
            parameter_sets: if has_sets {
                hvcc::annexb_parameter_sets(extra_data)?
            } else {
                Vec::new()
            },
            first: true,
        })
    }

    /// One packet as Annex B.
    ///
    /// A record's parameter sets go in front of every keyframe: a sample
    /// before it may have replaced them. They go in front of the sample's
    /// own sets, so where the two differ the sample's own win.
    ///
    /// Packets with start codes normally carry their own sets, and the
    /// track's copy may hold later versions of them. It is used only for a
    /// first keyframe that has none, as a Matroska file can hold.
    fn annexb(&mut self, pkt: &Packet) -> Result<Vec<u8>, Error> {
        let first = std::mem::take(&mut self.first);
        let with_sets = match self.lengths {
            Some(_) => pkt.keyframe || first,
            None => pkt.keyframe && first && !has_h265_sps(&pkt.data),
        };
        let mut unit = Vec::with_capacity(pkt.data.len() + self.parameter_sets.len() + 16);
        if with_sets {
            unit.extend_from_slice(&self.parameter_sets);
        }
        match self.lengths {
            Some((size, rewrite)) => unit.extend_from_slice(&rewrite(&pkt.data, size)?),
            None => unit.extend_from_slice(&pkt.data),
        }
        Ok(unit)
    }
}

fn has_h265_sps(unit: &[u8]) -> bool {
    annexb::nal_units(unit).any(|nal| {
        NalHeader::parse(nal).is_some_and(|h| h.nuh_layer_id == 0 && h.nal_unit_type == 33)
    })
}

/// What a track's parameter sets state about its pictures, where the track
/// itself only holds a default or nothing at all.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Stated {
    /// Frames per second as a fraction.
    pub frame_rate: Option<(u32, u32)>,
    pub pixel_aspect: Option<PixelAspect>,
}

impl Stated {
    pub fn of(track: &Track) -> Stated {
        let extra_data = &track.extra_data;
        match track.codec {
            Codec::H265 => Stated {
                frame_rate: hevc_info::frame_timing_from_extra_data(extra_data),
                pixel_aspect: hevc_info::pixel_aspect_from_extra_data(extra_data),
            },
            Codec::H264 => {
                let sets = if avcc::is_avcc_record(extra_data) {
                    avcc::annexb_parameter_sets(extra_data).unwrap_or_default()
                } else {
                    extra_data.clone()
                };
                Stated {
                    frame_rate: h264_frame_rate(&sets),
                    pixel_aspect: annexb::sps_pixel_aspect(&sets),
                }
            }
            _ => Stated::default(),
        }
    }
}

/// Frames per second from the first H.264 SPS that has VUI timing. One
/// picture lasts two ticks (spec E.2.1).
fn h264_frame_rate(parameter_sets: &[u8]) -> Option<(u32, u32)> {
    annexb::nal_units(parameter_sets).find_map(|nal| {
        if nal.first()? & 0x1f != 7 {
            return None;
        }
        let sps = SeqParameterSet::from_bits(RefNal::new(nal, &[], true).rbsp_bits()).ok()?;
        let timing = sps.vui_parameters?.timing_info?;
        Some((timing.time_scale, timing.num_units_in_tick.checked_mul(2)?))
    })
}
