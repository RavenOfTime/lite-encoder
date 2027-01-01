//! Reading a bare AAC file (`.aac`): ADTS frames one after the other.

use crate::audio::{frames_to_time, hear_aac};
use crate::codec::aac::adts::AdtsHeader;
use crate::codec::aac::AudioSpecificConfig;
use crate::media::tags::id3;
use crate::media::{Codec, Metadata, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::{no_usable_track, without_tags, Demuxer, SkippedKind, SkippedTrack};

/// Reads an ADTS file. Each packet is a frame without its ADTS header, as
/// MP4 and Matroska keep AAC, and `extra_data` is the `AudioSpecificConfig`
/// those headers stand for.
///
/// Times are counted from 0, for ADTS has none. Bytes that belong to no
/// frame are stepped over, and count as one frame that is missing.
pub struct AdtsDemuxer {
    data: bytes::Bytes,
    /// The same with the tags around it.
    file: bytes::Bytes,
    tracks: Vec<Track>,
    first: AdtsHeader,
    sample_rate: u32,
    samples_per_packet: u32,
    position: usize,
    /// Frames so far, missing ones included.
    frames: u64,
}

impl AdtsDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(bytes::Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: bytes::Bytes) -> Result<Self, Error> {
        let file = data;
        let data = file.slice(without_tags(&file));
        let start = (0..data.len())
            .find(|&at| starts_stream(&data, at))
            .ok_or_else(|| Error::Demux("no ADTS frame found".into()))?;
        let first = AdtsHeader::parse(&data[start..])?;
        let refused = |why: String| {
            no_usable_track(&[SkippedTrack {
                id: 1,
                kind: SkippedKind::Audio,
                format: format!("aac with {why}"),
            }])
        };
        if first.channel_configuration == 0 {
            return Err(refused("channel configuration 0".into()));
        }
        if first.raw_data_blocks > 1 {
            return Err(refused(format!(
                "{} raw data blocks in a frame",
                first.raw_data_blocks
            )));
        }
        let extra_data = first.audio_specific_config()?;
        let config = AudioSpecificConfig::parse(&extra_data)?;
        let mut track = Track {
            id: TrackId(1),
            codec: Codec::Aac,
            kind: TrackKind::Audio {
                sample_rate: config.sample_rate,
                // Only configuration 0 has no channel count.
                channels: config.channels.unwrap_or(0),
            },
            extra_data,
        };
        hear_aac(&mut track, &data[start + first.header_length()..start + first.frame_length]);
        Ok(AdtsDemuxer {
            tracks: vec![track],
            data,
            file,
            first,
            sample_rate: config.sample_rate,
            samples_per_packet: config.samples_per_packet,
            position: start,
            frames: 0,
        })
    }
}

fn header_at(data: &[u8], at: usize) -> Option<AdtsHeader> {
    // The two bits for the layer are 0 in AAC, and never in MP3.
    let data = data.get(at..).filter(|data| data.get(1).is_some_and(|byte| byte & 0x06 == 0))?;
    AdtsHeader::parse(data).ok()
}

fn same_stream(a: &AdtsHeader, b: &AdtsHeader) -> bool {
    a.profile == b.profile
        && a.sampling_frequency_index == b.sampling_frequency_index
        && a.channel_configuration == b.channel_configuration
}

/// Whether a frame at `at` is followed by another of its kind, or by the end
/// of the data. The sync word alone turns up in any data by chance.
fn starts_stream(data: &[u8], at: usize) -> bool {
    header_at(data, at).is_some_and(|header| {
        let end = at + header.frame_length;
        end == data.len()
            || header_at(data, end).is_some_and(|next| same_stream(&header, &next))
    })
}

impl Demuxer for AdtsDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let whole = |header: &AdtsHeader, at: usize| {
            same_stream(header, &self.first) && at + header.frame_length <= self.data.len()
        };
        // Where the frame before ends, a header is enough. Anywhere else it
        // takes another frame behind it.
        let expected = self.position;
        let found = header_at(&self.data, expected)
            .filter(|header| whole(header, expected))
            .map(|header| (expected, header))
            .or_else(|| {
                (expected + 1..self.data.len()).find_map(|at| {
                    let header = header_at(&self.data, at)?;
                    (whole(&header, at) && starts_stream(&self.data, at)).then_some((at, header))
                })
            });
        let Some((start, header)) = found else {
            self.position = self.data.len();
            return Ok(None);
        };
        if header.raw_data_blocks > 1 {
            return Err(Error::Demux(format!(
                "the ADTS frame at byte {start} holds {} raw data blocks; only one per frame is supported",
                header.raw_data_blocks
            )));
        }
        self.frames += u64::from(start != expected);
        let end = start + header.frame_length;
        let packet = Packet {
            track: self.tracks[0].id,
            pts: frames_to_time(
                self.frames * u64::from(self.samples_per_packet),
                self.sample_rate,
            ),
            keyframe: true,
            data: self.data.slice(start + header.header_length()..end),
        };
        self.position = end;
        self.frames += 1;
        Ok(Some(packet))
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        Ok(id3::read_file(&self.file))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/aac-stereo-48k.aac");

    /// A frame of AAC-LC at 48 kHz with `payload`, and its header.
    fn frame(channels: u8, payload: &[u8]) -> Vec<u8> {
        let length = payload.len() + 7;
        let mut out = vec![0xff, 0xf1, 0x4c | channels >> 2];
        out.push(channels << 6 | (length >> 11) as u8);
        out.push((length >> 3) as u8);
        out.push((length << 5) as u8 | 0x1f);
        out.push(0xfc);
        out.extend_from_slice(payload);
        out
    }

    fn packets(data: &[u8]) -> Vec<Packet> {
        let mut demuxer = AdtsDemuxer::new(data).unwrap();
        std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
    }

    #[test]
    fn reads_every_frame_without_its_header() {
        let demuxer = AdtsDemuxer::new(FIXTURE).unwrap();
        let track = &demuxer.tracks()[0];
        assert_eq!(track.codec, Codec::Aac);
        assert!(matches!(
            track.kind,
            TrackKind::Audio {
                sample_rate: 48_000,
                channels: 2
            }
        ));
        assert_eq!(track.extra_data, [0x11, 0x90]);
        assert_eq!(demuxer.audible(track.id), super::super::Audible::ALL);

        let packets = packets(FIXTURE);
        let mut reader = crate::codec::aac::adts::AdtsReader::new(FIXTURE);
        for (n, packet) in packets.iter().enumerate() {
            let frame = reader.next_frame().unwrap().expect("as many frames");
            assert_eq!(&packet.data[..], frame.raw_data_block);
            assert_eq!(packet.pts, frames_to_time(n as u64 * 1024, 48_000));
            assert!(packet.keyframe);
        }
        assert!(reader.next_frame().unwrap().is_none());
    }

    #[test]
    fn steps_over_tags_and_damage() {
        let one = frame(2, &[1; 50]);
        let mut data = b"ID3\x04\x00\x00\x00\x00\x00\x03abc".to_vec();
        data.extend(one.repeat(3));
        data.extend([0x55; 40]);
        data.extend(one.repeat(2));
        data.extend(b"TAG");
        data.extend([b' '; 125]);
        let times: Vec<u64> = packets(&data)
            .iter()
            .map(|packet| (packet.pts.as_nanos() * 48 + 500_000) as u64 / 1_000_000)
            .collect();
        // The damage counts as one frame.
        assert_eq!(times, [0, 1024, 2048, 4096, 5120]);

        // The last frame is cut short.
        let cut = one.repeat(3);
        assert_eq!(packets(&cut[..cut.len() - 1]).len(), 2);
    }

    #[test]
    fn refuses_by_name_what_it_cannot_carry() {
        let error = AdtsDemuxer::new(&frame(0, &[1; 50])).err().unwrap().to_string();
        assert!(error.contains("no usable track (found aac with channel configuration 0"), "{error}");
        let mut blocks = frame(2, &[1; 50]);
        blocks[6] |= 2;
        let error = AdtsDemuxer::new(&blocks).err().unwrap().to_string();
        assert!(error.contains("3 raw data blocks in a frame"), "{error}");
        assert!(AdtsDemuxer::new(&[0xff; 500]).is_err());
        assert!(AdtsDemuxer::new(&[]).is_err());
    }
}
