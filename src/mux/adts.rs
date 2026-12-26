//! Writing a bare AAC file (`.aac`): every packet behind an ADTS header.

use std::io::Write;

use crate::codec::aac::AudioSpecificConfig;
use crate::media::{Codec, Packet, Track};
use crate::Error;

use super::only_track;

/// Bytes in a header without a CRC.
const HEADER: usize = 7;
/// The frame length is a 13-bit field, and counts the header.
const MAX_FRAME: usize = (1 << 13) - 1;

/// Writes AAC packets as ADTS frames.
///
/// The format has no times, and no way to say how much the encoder put in
/// front of the sound.
pub struct AdtsMuxer<W: Write> {
    out: W,
    track: Track,
    /// The header, but for the frame length.
    header: [u8; HEADER],
    bytes_written: u64,
}

impl<W: Write> AdtsMuxer<W> {
    /// Fails when a header can't say what the track's `AudioSpecificConfig`
    /// does.
    pub fn new(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let track = only_track(tracks, "an ADTS file", |codec| codec == Codec::Aac)?;
        let config = &track.extra_data;
        let samples = AudioSpecificConfig::parse(config)
            .map_err(|error| Error::Mux(format!("invalid AAC AudioSpecificConfig: {error}")))?
            .samples_per_packet;
        let refuse = |what: String| Error::Mux(format!("an ADTS header cannot describe {what}"));
        // Five bits of object type, four of rate and four of channels. The
        // parser has seen that they are there.
        let bits = u16::from_be_bytes([config[0], config[1]]);
        let object_type = bits >> 11;
        let rate_index = (bits >> 7) & 0xf;
        let channels = (bits >> 3) & 0xf;
        if !(1..=4).contains(&object_type) {
            return Err(refuse(match object_type {
                5 | 29 => "HE-AAC".into(),
                _ => format!("AAC of object type {object_type}"),
            }));
        }
        if rate_index == 15 {
            return Err(refuse("a sample rate that is not in AAC's table".into()));
        }
        if channels == 0 {
            return Err(refuse("a channel layout of its own".into()));
        }
        if samples != 1024 {
            return Err(refuse(format!("AAC frames of {samples} samples")));
        }
        // MPEG-4, layer 0, no CRC. The buffer fullness is all ones: not
        // stated, as in a stream of variable bit rate.
        let header = [
            0xff,
            0xf1,
            ((object_type - 1) << 6 | rate_index << 2 | channels >> 2) as u8,
            (channels << 6) as u8,
            0,
            0x1f,
            0xfc,
        ];
        Ok(AdtsMuxer {
            out,
            track,
            header,
            bytes_written: 0,
        })
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(Error::Mux(format!("unknown track {:?}", packet.track)));
        }
        let length = HEADER + packet.data.len();
        if length > MAX_FRAME {
            return Err(Error::Mux(format!(
                "an AAC packet of {} bytes is too large for an ADTS frame",
                packet.data.len()
            )));
        }
        let mut header = self.header;
        header[3] |= (length >> 11) as u8;
        header[4] = (length >> 3) as u8;
        header[5] |= (length << 5) as u8;
        self.out.write_all(&header)?;
        self.out.write_all(&packet.data)?;
        self.bytes_written += length as u64;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Close the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.flush()?;
        Ok(self.bytes_written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::{AdtsDemuxer, Demuxer};
    use crate::media::{TrackId, TrackKind};
    use std::time::Duration;

    const FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/aac-51-48k.aac");

    fn track(config: &[u8]) -> Track {
        Track {
            id: TrackId(1),
            codec: Codec::Aac,
            kind: TrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
            extra_data: config.to_vec(),
        }
    }

    fn packet(length: usize) -> Packet {
        Packet {
            track: TrackId(1),
            pts: Duration::ZERO,
            keyframe: true,
            data: vec![0x55; length].into(),
        }
    }

    #[test]
    fn packets_come_back_from_the_file() {
        let mut source = AdtsDemuxer::new(FIXTURE).unwrap();
        let mut out = Vec::new();
        let mut muxer = AdtsMuxer::new(&mut out, source.tracks().to_vec()).unwrap();
        let mut packets = Vec::new();
        while let Some(packet) = source.read_packet().unwrap() {
            muxer.write_packet(&packet).unwrap();
            packets.push(packet.data);
        }
        let size = muxer.finalize().unwrap();
        assert_eq!(size, out.len() as u64);
        let mut copy = AdtsDemuxer::new(&out).unwrap();
        assert_eq!(copy.tracks()[0].extra_data, source.tracks()[0].extra_data);
        for data in packets {
            assert_eq!(copy.read_packet().unwrap().unwrap().data, data);
        }
        assert!(copy.read_packet().unwrap().is_none());
    }

    #[test]
    fn the_length_counts_the_header() {
        let mut out = Vec::new();
        let mut muxer = AdtsMuxer::new(&mut out, vec![track(&[0x11, 0x90])]).unwrap();
        muxer.write_packet(&packet(0x1234 - 7)).unwrap();
        assert_eq!(out[..7], [0xff, 0xf1, 0x4c, 0x82, 0x46, 0x9f, 0xfc]);
        let mut muxer = AdtsMuxer::new(Vec::new(), vec![track(&[0x11, 0x90])]).unwrap();
        assert!(muxer.write_packet(&packet(8191 - 7)).is_ok());
        assert!(muxer.write_packet(&packet(8192 - 7)).is_err());
    }

    #[test]
    fn what_a_header_cannot_say_is_refused() {
        let error = |config: &[u8]| {
            AdtsMuxer::new(Vec::new(), vec![track(config)]).err().unwrap().to_string()
        };
        // Object type 5 over 2, 24 kHz.
        assert!(error(&[0x2b, 0x11, 0x88, 0]).contains("HE-AAC"));
        // Channel configuration 0.
        assert!(error(&[0x11, 0x80]).contains("channel layout"));
        // 960-sample frames.
        assert!(error(&[0x11, 0x94]).contains("960"));
        // 44,100 Hz written out in 24 bits.
        assert!(error(&[0x17, 0x80, 0x56, 0x22, 0x10]).contains("sample rate"));
    }
}
