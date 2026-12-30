//! Elementary H.264 or H.265 in Annex B form as a [`Demuxer`], and MPEG-4
//! Part 2, which has start codes too.
//!
//! Elementary streams carry no timestamps, so `frame_rate` is required to
//! synthesize PTS on read — the same convention the benches and
//! `transcode_webm` test already use by hand.

use std::time::Duration;

use super::Demuxer;
use crate::codec::h264::annexb::{
    access_units, nal_units, parameter_sets, presentation_order, sps_colour, sps_dimensions,
    sps_pixel_aspect,
};
use crate::codec::h265::annexb as hevc_annexb;
use crate::codec::h265::info as hevc_info;
use crate::codec::mpeg4;
use crate::media::{Codec, Display, Packet, Rotation, Track, TrackId, TrackKind};
use crate::Error;

const TRACK_ID: TrackId = TrackId(1);

pub struct AnnexBDemuxer {
    track: Track,
    units: std::vec::IntoIter<Vec<u8>>,
    /// Pictures, and the seconds they take.
    frame_rate: (u32, u32),
    /// Display position of each packet in file order.
    order: Vec<usize>,
    index: usize,
}

impl AnnexBDemuxer {
    pub fn new(data: &[u8], frame_rate: u32) -> Result<Self, Error> {
        Self::with_rate(data, (frame_rate, 1))
    }

    /// The same for a rate like 30000/1001.
    pub fn with_rate(data: &[u8], frame_rate: (u32, u32)) -> Result<Self, Error> {
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return Err(Error::Demux("frame rate must be nonzero".into()));
        }
        if mpeg4::stream::is_stream(data) {
            return Self::new_mpeg4(data, frame_rate);
        }
        if hevc_annexb::detect_codec(data) == Codec::H265 {
            return Self::new_h265(data, frame_rate);
        }

        let (width, height) = sps_dimensions(data)
            .ok_or_else(|| Error::Demux("no SPS found in Annex B stream".into()))?;

        let track = Track {
            id: TRACK_ID,
            codec: Codec::H264,
            kind: TrackKind::Video {
                width,
                height,
                display: Display {
                    rotation: Rotation::None,
                    colour: sps_colour(data),
                    pixel_aspect: sps_pixel_aspect(data).unwrap_or_default(),
                },
            },
            extra_data: parameter_sets(data),
        };

        let units: Vec<Vec<u8>> = access_units(data).into_iter().map(<[u8]>::to_vec).collect();
        let refs: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
        let order = presentation_order(&refs)?;

        Ok(AnnexBDemuxer {
            track,
            units: units.into_iter(),
            frame_rate,
            order,
            index: 0,
        })
    }
}

impl AnnexBDemuxer {
    fn new_mpeg4(data: &[u8], frame_rate: (u32, u32)) -> Result<Self, Error> {
        let headers = mpeg4::stream::headers(data).unwrap_or_default();
        let info = mpeg4::stream::Info::read(headers)
            .ok_or_else(|| Error::Demux("no usable header in the MPEG-4 stream".into()))?;
        let display = Display {
            rotation: Rotation::None,
            colour: info.colour,
            pixel_aspect: info.pixel_aspect.unwrap_or_default(),
        };
        let units = mpeg4::units::access_units(data);
        let order = mpeg4::stream::presentation_order(&units);
        let units: Vec<Vec<u8>> = units.into_iter().map(<[u8]>::to_vec).collect();
        let kind = TrackKind::Video { width: info.width, height: info.height, display };
        Ok(AnnexBDemuxer {
            track: Track { id: TRACK_ID, codec: Codec::Mpeg4, kind, extra_data: headers.to_vec() },
            units: units.into_iter(),
            frame_rate,
            order,
            index: 0,
        })
    }

    fn new_h265(data: &[u8], frame_rate: (u32, u32)) -> Result<Self, Error> {
        let extra_data = hevc_annexb::parameter_sets(data);
        let info = hevc_info::from_extra_data(&extra_data)
            .ok_or_else(|| Error::Demux("no SPS found in Annex B stream".into()))?;
        let track = Track {
            id: TRACK_ID,
            codec: Codec::H265,
            kind: TrackKind::Video {
                width: info.width,
                height: info.height,
                display: Display {
                    rotation: Rotation::None,
                    colour: info.colour,
                    pixel_aspect: info.pixel_aspect.unwrap_or_default(),
                },
            },
            extra_data,
        };
        let units = hevc_annexb::access_units(data);
        let refs: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
        let order = hevc_annexb::presentation_order(&refs)?;
        Ok(AnnexBDemuxer {
            track,
            units: units.into_iter(),
            frame_rate,
            order,
            index: 0,
        })
    }
}

impl Demuxer for AnnexBDemuxer {
    fn tracks(&self) -> &[Track] {
        std::slice::from_ref(&self.track)
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let Some(data) = self.units.next() else {
            return Ok(None);
        };
        let keyframe = if self.track.codec == Codec::H265 {
            hevc_annexb::is_keyframe(&data)
        } else if self.track.codec == Codec::Mpeg4 {
            mpeg4::stream::is_key(&data)
        } else {
            nal_units(&data).any(|nal| nal.first().is_some_and(|b| b & 0x1f == 5))
        };
        let position = self.order[self.index];
        let (pictures, seconds) = self.frame_rate;
        let units = position as u128 * u128::from(seconds) * 1_000_000_000;
        let nanos = units / u128::from(pictures);
        let pts = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
        self.index += 1;

        Ok(Some(Packet {
            track: TRACK_ID,
            pts,
            keyframe,
            data: bytes::Bytes::from(data),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/tapo-1080p-cabac-8x8.h264");

    #[test]
    fn reads_the_declared_track_and_every_access_unit() {
        let mut demux = AnnexBDemuxer::new(FIXTURE, 22).unwrap();
        assert_eq!(demux.tracks().len(), 1);
        assert_eq!(demux.tracks()[0].codec, Codec::H264);
        assert!(matches!(
            demux.tracks()[0].kind,
            TrackKind::Video {
                width: 1920,
                height: 1080,
                ..
            }
        ));
        assert!(!demux.tracks()[0].extra_data.is_empty());

        let mut count = 0;
        let mut last_pts = None;
        while let Some(pkt) = demux.read_packet().unwrap() {
            assert_eq!(pkt.track, TRACK_ID);
            if let Some(prev) = last_pts {
                assert!(pkt.pts > prev, "pts must be strictly increasing");
            }
            last_pts = Some(pkt.pts);
            count += 1;
        }
        assert_eq!(count, 4);
        assert!(
            demux.read_packet().unwrap().is_none(),
            "stream stays exhausted"
        );
    }

    #[test]
    fn first_packet_is_a_keyframe() {
        let mut demux = AnnexBDemuxer::new(FIXTURE, 22).unwrap();
        let first = demux.read_packet().unwrap().unwrap();
        assert!(first.keyframe);
    }

    #[test]
    fn rejects_a_zero_frame_rate() {
        assert!(AnnexBDemuxer::new(FIXTURE, 0).is_err());
    }

    #[test]
    fn rejects_a_stream_without_an_sps() {
        assert!(AnnexBDemuxer::new(&[0, 0, 1, 0x41, 0x80], 30).is_err());
    }
}
