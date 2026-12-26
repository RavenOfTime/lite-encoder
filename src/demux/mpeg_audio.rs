//! Reading a bare MP3 or MP2 file: MPEG audio frames one after the other,
//! with whatever tags stand around them.

use crate::audio::{frames_to_time, SampleClock};
use crate::codec::mp3::{FrameHeader, FrameReader, Layer, StreamInfo};
use crate::media::tags::id3;
use crate::media::{Codec, Metadata, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::{Audible, Demuxer};

/// Samples a Layer III decoder's output lags behind its input: 528 of the
/// filter bank, and one because filters start at sample 0 and not 1. The
/// LAME tag leaves them out of the delay it states.
pub(crate) const LAYER3_DECODER_DELAY: u32 = 529;

/// Reads an `.mp3`, `.mp2` or `.mp1` file. Each packet is one frame.
///
/// ID3, APE and Lyrics3 tags are left out, and so is the Xing, Info or VBRI
/// frame, which decodes to silence. What its LAME part says about delay and
/// padding is in [`Demuxer::audible`].
///
/// Times are counted from 0, for the format has none. Bytes that belong to
/// no frame are stepped over, and count as one frame that is missing.
pub struct MpegAudioDemuxer {
    data: bytes::Bytes,
    tracks: Vec<Track>,
    frames: std::vec::IntoIter<Frame>,
    clock: SampleClock,
    samples_per_frame: u32,
    audible: Audible,
}

struct Frame {
    start: usize,
    end: usize,
    /// Bytes that are no frame came right before it.
    after_gap: bool,
}

impl MpegAudioDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(bytes::Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: bytes::Bytes) -> Result<Self, Error> {
        let mut reader = FrameReader::new(&data);
        let mut frames = Vec::new();
        let mut first = None;
        while let Some(frame) = reader.next() {
            if first.is_none() {
                first = FrameHeader::parse(frame);
            }
            let start = frame.as_ptr() as usize - data.as_ptr() as usize;
            frames.push(Frame {
                start,
                end: start + frame.len(),
                after_gap: reader.gap_before(),
            });
        }
        let Some(first) = first else {
            return Err(Error::Demux("no MPEG audio frame found".into()));
        };
        let info = reader.info().clone();
        let clock = SampleClock::new(first.sample_rate, std::time::Duration::ZERO);
        Ok(MpegAudioDemuxer {
            tracks: vec![Track {
                id: TrackId(1),
                codec: if first.layer == Layer::III { Codec::Mp3 } else { Codec::Mp2 },
                kind: TrackKind::Audio {
                    sample_rate: first.sample_rate,
                    channels: first.channels,
                },
                extra_data: Vec::new(),
            }],
            audible: audible(&info, &first, &frames),
            frames: frames.into_iter(),
            clock,
            samples_per_frame: first.samples,
            data,
        })
    }
}

/// What the file's LAME tag leaves to be heard.
fn audible(info: &StreamInfo, first: &FrameHeader, frames: &[Frame]) -> Audible {
    let Some(delay) = info.delay else {
        return Audible::ALL;
    };
    let gaps = frames.iter().filter(|frame| frame.after_gap).count();
    let total = (frames.len() + gaps) as u64 * u64::from(first.samples);
    // The padding only holds for the end the encoder wrote, not for a file
    // that was cut short or joined to another.
    let is_whole = info.frames.is_none_or(|count| count as usize == frames.len());
    let hidden = info.padding.unwrap_or(0).saturating_sub(LAYER3_DECODER_DELAY);
    let end = total.saturating_sub(u64::from(hidden));
    Audible {
        from: frames_to_time(u64::from(delay + LAYER3_DECODER_DELAY), first.sample_rate),
        to: (is_whole && hidden > 0).then(|| frames_to_time(end, first.sample_rate)),
    }
}

impl Demuxer for MpegAudioDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let Some(frame) = self.frames.next() else {
            return Ok(None);
        };
        let samples = u64::from(self.samples_per_frame);
        if frame.after_gap {
            self.clock.advance(samples);
        }
        let packet = Packet {
            track: self.tracks[0].id,
            pts: self.clock.time(self.clock.count()),
            keyframe: true,
            data: self.data.slice(frame.start..frame.end),
        };
        self.clock.advance(samples);
        Ok(Some(packet))
    }

    fn audible(&self, _track: TrackId) -> Audible {
        self.audible
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        Ok(id3::read_file(&self.data).later(self.audible.from))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MP3: &[u8] = include_bytes!("../../tests/fixtures/mp3-stereo-44k.mp3");
    const MP2: &[u8] = include_bytes!("../../tests/fixtures/mp2-stereo-48k.mp2");

    fn packets(demuxer: &mut MpegAudioDemuxer) -> Vec<Packet> {
        std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
    }

    /// 128 kbit/s joint stereo at 44.1 kHz: 417 bytes.
    fn frame() -> Vec<u8> {
        let mut out = vec![0xff, 0xfb, 0x90, 0x64];
        out.resize(417, 0);
        out
    }

    /// An Info frame for `frames` frames, with LAME's delay and padding.
    fn info_frame(frames: u32, delay: u32, padding: u32) -> Vec<u8> {
        let mut out = frame();
        out[36..40].copy_from_slice(b"Info");
        out[43] = 1; // the frame count follows
        out[44..48].copy_from_slice(&frames.to_be_bytes());
        out[48..52].copy_from_slice(b"LAME");
        let trim = delay << 12 | padding;
        out[69..72].copy_from_slice(&trim.to_be_bytes()[1..]);
        out
    }

    #[test]
    fn mp3_and_mp2_files_give_their_frames() {
        for (data, codec, rate, channels) in [
            (MP3, Codec::Mp3, 44_100, 2),
            (MP2, Codec::Mp2, 48_000, 2),
        ] {
            let mut demuxer = MpegAudioDemuxer::new(data).unwrap();
            let track = demuxer.tracks()[0].clone();
            assert_eq!(track.codec, codec);
            assert!(
                matches!(track.kind, TrackKind::Audio { sample_rate, channels: c }
                    if sample_rate == rate && c == channels)
            );
            let packets = packets(&mut demuxer);
            assert_eq!(packets.len(), FrameReader::new(data).count());
            for (n, (packet, frame)) in packets.iter().zip(FrameReader::new(data)).enumerate() {
                assert_eq!(&packet.data[..], frame);
                assert_eq!(packet.pts, frames_to_time(n as u64 * 1152, rate));
            }
        }
    }

    #[test]
    fn the_info_frame_is_not_a_packet_and_says_what_is_heard() {
        let mut data = info_frame(10, 576, 1000);
        data.extend(frame().repeat(10));
        let mut demuxer = MpegAudioDemuxer::new(&data).unwrap();
        let audible = demuxer.audible(TrackId(1));
        assert_eq!(audible.from, frames_to_time(576 + 529, 44_100));
        assert_eq!(audible.to, Some(frames_to_time(11_520 - (1000 - 529), 44_100)));
        assert_eq!(packets(&mut demuxer).len(), 10);

        // The end is another one when frames are missing.
        data.truncate(417 * 8);
        let demuxer = MpegAudioDemuxer::new(&data).unwrap();
        assert_eq!(demuxer.audible(TrackId(1)).from, audible.from);
        assert_eq!(demuxer.audible(TrackId(1)).to, None);

        // Padding shorter than the decoder's delay hides nothing.
        let mut data = info_frame(3, 576, 500);
        data.extend(frame().repeat(3));
        assert_eq!(MpegAudioDemuxer::new(&data).unwrap().audible(TrackId(1)).to, None);

        // Without a tag everything is heard.
        let demuxer = MpegAudioDemuxer::new(&frame().repeat(3)).unwrap();
        assert_eq!(demuxer.audible(TrackId(1)), Audible::ALL);
    }

    #[test]
    fn damage_counts_as_one_missing_frame() {
        let mut data = frame().repeat(3);
        data.extend([0x55; 50]);
        data.extend(frame().repeat(2));
        let mut demuxer = MpegAudioDemuxer::new(&data).unwrap();
        // The third frame has no other one behind it, and is stepped over.
        let numbers: Vec<i64> = packets(&mut demuxer)
            .iter()
            .map(|packet| demuxer.clock.sample_at(packet.pts) / 1152)
            .collect();
        assert_eq!(numbers, [0, 1, 3, 4]);
        assert!(MpegAudioDemuxer::new(&[0x55; 500]).is_err());
    }
}
