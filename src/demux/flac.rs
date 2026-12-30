//! Reading a native FLAC file (`.flac`, RFC 9639).
//!
//! A frame does not say how long it is, so its end has to be found: where
//! the CRC-16 of the bytes so far comes out right and the next frame's
//! header stands.

use std::ops::Range;
use std::time::Duration;

use crate::audio::frames_to_time;
use crate::codec::flac::crc::crc16_after;
use crate::codec::flac::frame::{find_sync, has_sync, parse_header, FrameHeader};
use crate::codec::flac::metadata::{self, StreamInfo, BLOCK_STREAMINFO, MARKER};
use crate::media::tags::{comments, id3};
use crate::media::{Codec, Metadata, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::{without_tags, Demuxer};

pub(crate) const BLOCK_VORBIS_COMMENT: u8 = 4;
const BLOCK_PICTURE: u8 = 6;
/// Marks the last metadata block, in its first byte.
const LAST_BLOCK: u8 = 0x80;

/// The setup data for a FLAC track: what its file starts with, without the
/// blocks that are not needed to play it. `speakers` is a WAV speaker mask,
/// for channels that are not the usual ones.
pub fn setup_data(info: &StreamInfo, speakers: Option<u32>) -> Vec<u8> {
    file_start(info, speakers, &Metadata::default())
}

/// The same with what the file says about itself.
pub(crate) fn file_start(info: &StreamInfo, speakers: Option<u32>, about: &Metadata) -> Vec<u8> {
    let mut blocks = vec![(BLOCK_STREAMINFO, info.to_bytes().to_vec())];
    // Speakers that are not the usual ones for that many channels are in a
    // comment (RFC 9639, section 8.6.2).
    let mask = speakers.map(mask_comment);
    if mask.is_some() || !about.tags.is_empty() || !about.chapters.is_empty() {
        let mask = mask.as_slice();
        blocks.push((BLOCK_VORBIS_COMMENT, comments::write(about, mask, false)));
    }
    let pictures = about.covers.iter().map(comments::write_picture);
    blocks.extend(pictures.map(|picture| (BLOCK_PICTURE, picture)));
    // The length of a block has 24 bits.
    blocks.retain(|(_, body)| body.len() < 1 << 24);
    let mut out = MARKER.to_vec();
    let last = blocks.len() - 1;
    for (n, (kind, body)) in blocks.iter().enumerate() {
        out.push(if n == last { LAST_BLOCK | kind } else { *kind });
        out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        out.extend_from_slice(body);
    }
    out
}

/// The comment for a speaker mask.
pub(crate) fn mask_comment(mask: u32) -> String {
    format!("{}=0x{mask:x}", comments::MASK)
}

/// The body of every metadata block and its type.
pub(crate) fn blocks(data: &[u8]) -> Vec<(u8, Range<usize>)> {
    let sizes = metadata::read(data).map(|metadata| metadata.blocks).unwrap_or_default();
    let mut end = MARKER.len();
    let place = |(kind, length)| {
        let start = end + 4;
        end = start + length;
        (kind, start..end)
    };
    sizes.into_iter().map(place).collect()
}

/// What the blocks of a FLAC stream say about it. `end` is where it ends.
pub(crate) fn read_about(data: &bytes::Bytes, end: Option<Duration>) -> Metadata {
    let mut about = Metadata::default();
    for (kind, body) in blocks(data) {
        match kind {
            BLOCK_VORBIS_COMMENT => {
                let more = comments::read(&data[body], end);
                about.tags.fill_from(&more.tags);
                about.chapters.extend(more.chapters);
                about.covers.extend(more.covers);
            }
            BLOCK_PICTURE => about.covers.extend(comments::read_picture(&data.slice(body))),
            _ => {}
        }
    }
    about
}

/// The WAV speaker mask in the comments of a FLAC stream, if there is one.
pub fn speaker_mask(data: &[u8]) -> Option<u32> {
    let (_, block) = blocks(data).into_iter().find(|(kind, _)| *kind == BLOCK_VORBIS_COMMENT)?;
    for comment in comments::comments(&data[block]) {
        let comment = std::str::from_utf8(comment).unwrap_or_default();
        let Some((name, value)) = comment.split_once('=') else {
            continue;
        };
        if name.eq_ignore_ascii_case(comments::MASK) {
            let digits = value.strip_prefix("0x").or_else(|| value.strip_prefix("0X"))?;
            return u32::from_str_radix(digits, 16).ok();
        }
    }
    None
}

/// Reads a FLAC file. Each packet is one frame, and gets its time from the
/// number in its header, so a frame that was lost leaves a gap.
pub struct FlacDemuxer {
    data: bytes::Bytes,
    /// The same with the tags of other formats around it.
    file: bytes::Bytes,
    tracks: Vec<Track>,
    info: StreamInfo,
    position: usize,
    /// Samples in every frame but the last, when the header counts frames.
    block_size: u32,
    /// The number of the file's first sample. Not 0 in a file cut from a
    /// longer one.
    origin: u64,
    /// The sample the next frame should start with.
    expected: u64,
}

impl FlacDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(bytes::Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: bytes::Bytes) -> Result<Self, Error> {
        let file = data;
        let data = file.slice(without_tags(&file));
        let metadata = metadata::read(&data)?;
        let info = metadata.stream_info;
        if info.sample_rate == 0 {
            return Err(Error::Demux("FLAC STREAMINFO gives a sample rate of 0".into()));
        }
        let mut demuxer = FlacDemuxer {
            tracks: vec![Track {
                id: TrackId(1),
                codec: Codec::Flac,
                kind: TrackKind::Audio {
                    sample_rate: info.sample_rate,
                    channels: info.channels,
                },
                extra_data: setup_data(&info, speaker_mask(&data)),
            }],
            position: metadata.frames_start,
            block_size: u32::from(info.max_block_size),
            origin: 0,
            expected: 0,
            info,
            data,
            file,
        };
        if let Some((_, header)) = demuxer.next_header(demuxer.position) {
            demuxer.block_size = header.block_size;
            demuxer.origin = demuxer.first_sample(&header);
            demuxer.expected = demuxer.origin;
        } else if demuxer.position < demuxer.data.len() {
            return Err(Error::Demux(
                "the FLAC file has no frame that fits its STREAMINFO".into(),
            ));
        }
        Ok(demuxer)
    }

    /// The header at `at`, when it belongs to this stream.
    fn header_at(&self, at: usize) -> Option<FrameHeader> {
        let data = self.data.get(at..).filter(|data| has_sync(data))?;
        let header = parse_header(data).ok()?;
        let info = &self.info;
        (header.channels.channels() == u32::from(info.channels)
            && header.sample_rate.is_none_or(|rate| rate == info.sample_rate)
            && header.bits_per_sample.is_none_or(|bits| bits == info.bits_per_sample))
        .then_some(header)
    }

    /// The first header at or after `from`.
    fn next_header(&self, from: usize) -> Option<(usize, FrameHeader)> {
        (from..self.data.len()).find_map(|at| Some((at, self.header_at(at)?)))
    }

    /// The number of the first sample in a frame.
    fn first_sample(&self, header: &FrameHeader) -> u64 {
        if header.variable_block_size {
            header.number
        } else {
            header.number * u64::from(self.block_size)
        }
    }

    /// Where the frame at `start` ends.
    ///
    /// Bytes inside a frame can look like a header, checksum and all. So the
    /// next header must have the right number, or come where this frame's
    /// CRC-16 fits. When neither happens, this frame or the one behind it is
    /// damaged, and the first header with a later number has to do.
    fn frame_end(&self, start: usize, header: &FrameHeader) -> usize {
        let first = self.first_sample(header);
        let next = first + u64::from(header.block_size);
        // A frame that is stored without any coding, rounded up.
        let bits = u64::from(self.info.bits_per_sample) + 1;
        let channel = 8 + u64::from(header.block_size) * bits / 8;
        let longest = 32 + u64::from(self.info.channels) * channel;

        // Behind this place a later header is good enough.
        let limit = start.saturating_add(usize::try_from(longest).unwrap_or(usize::MAX)).saturating_add(1);

        let mut crc = Crc16 { value: 0, end: start };
        let mut later = None;
        let mut from = start + 1;
        while let Some(at) = find_sync(self.data.get(from..).unwrap_or(&[])).map(|found| from + found) {
            if later.is_some() && at > limit {
                break;
            }
            if let Some(found) = self.header_at(at) {
                let sample = self.first_sample(&found);
                // The number first: it nearly always fits, and then nothing
                // has to be added up.
                if sample == next || crc.fits(&self.data, at) {
                    return at;
                }
                if sample > first && later.is_none() {
                    later = Some(at);
                }
            }
            if later.is_some() && at >= limit {
                break;
            }
            from = at + 1;
        }
        let end = self.data.len();
        match later {
            Some(later) if limit < end || !crc.fits(&self.data, end) => later,
            _ => end,
        }
    }
}

/// The CRC-16 of a FLAC frame up to a place that moves on.
struct Crc16 {
    value: u16,
    end: usize,
}

impl Crc16 {
    /// Whether the last two bytes before `end` are the checksum of those
    /// before them.
    fn fits(&mut self, data: &[u8], end: usize) -> bool {
        self.value = crc16_after(self.value, &data[self.end..end]);
        self.end = end;
        self.value == 0
    }
}

impl Demuxer for FlacDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        // What follows the last sample is no sound.
        let total = self.info.total_samples;
        if total != 0 && self.expected - self.origin >= total {
            return Ok(None);
        }
        let Some((start, header)) = self.next_header(self.position) else {
            self.position = self.data.len();
            return Ok(None);
        };
        let end = self.frame_end(start, &header);
        let sample = self.first_sample(&header).max(self.expected);
        let packet = Packet {
            track: self.tracks[0].id,
            pts: frames_to_time(sample - self.origin, self.info.sample_rate),
            keyframe: true,
            data: self.data.slice(start..end),
        };
        self.position = end;
        self.expected = sample + u64::from(header.block_size);
        Ok(Some(packet))
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        let samples = Some(self.info.total_samples).filter(|&total| total > 0);
        let end = samples.map(|samples| frames_to_time(samples, self.info.sample_rate));
        let mut about = read_about(&self.data, end);
        // FLAC has its own tags. Those of MP3 files don't belong here, but they
        // may be all there is.
        let others = id3::read_file(&self.file);
        if about.tags.is_empty() {
            about.tags = others.tags;
        }
        if about.covers.is_empty() {
            about.covers = others.covers;
        }
        Ok(about)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::flac::FlacReader;

    const STEREO: &[u8] = include_bytes!("../../tests/fixtures/flac-s16-stereo-c8.flac");
    const SURROUND: &[u8] = include_bytes!("../../tests/fixtures/flac-s24-51.flac");
    const SHORT_BLOCKS: &[u8] = include_bytes!("../../tests/fixtures/flac-s16-mono8k-bs256.flac");

    fn packets(data: &[u8]) -> Vec<Packet> {
        let mut demuxer = FlacDemuxer::new(data).unwrap();
        std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
    }

    /// Where the decoder, which reads them, finds the frames.
    fn frames(data: &[u8]) -> Vec<(usize, usize)> {
        let mut reader = FlacReader::new(data).unwrap();
        let mut out = Vec::new();
        loop {
            let start = reader.position();
            if reader.next_block().unwrap().is_none() {
                return out;
            }
            out.push((start, reader.position()));
        }
    }

    #[test]
    fn frames_end_where_the_decoder_says() {
        for data in [STEREO, SURROUND, SHORT_BLOCKS] {
            let frames = frames(data);
            let packets = packets(data);
            assert_eq!(packets.len(), frames.len());
            for (packet, &(start, end)) in packets.iter().zip(&frames) {
                assert_eq!(&packet.data[..], &data[start..end]);
            }
        }
        let track = FlacDemuxer::new(SURROUND).unwrap().tracks()[0].clone();
        assert_eq!(track.codec, Codec::Flac);
        assert!(matches!(track.kind, TrackKind::Audio { sample_rate: 8_000, channels: 6 }));
        assert_eq!(speaker_mask(&track.extra_data), Some(0x3f));
        assert_eq!(metadata::read(&track.extra_data).unwrap().stream_info.bits_per_sample, 24);
        // 256 samples at 8 kHz are 32 ms.
        let times: Vec<u128> = packets(SHORT_BLOCKS).iter().map(|p| p.pts.as_millis()).collect();
        assert_eq!(times, (0..16).map(|n| n * 32).collect::<Vec<_>>());
    }

    #[test]
    fn tags_and_rubbish_around_the_sound_are_left_out() {
        let plain = packets(SHORT_BLOCKS);
        let mut data = b"ID3\x04\x00\x00\x00\x00\x00\x03abc".to_vec();
        data.extend(SHORT_BLOCKS);
        data.extend(b"TAG");
        data.extend([b' '; 125]);
        let tagged = packets(&data);
        assert_eq!(tagged.len(), plain.len());
        assert!(tagged.iter().zip(&plain).all(|(a, b)| a.data == b.data && a.pts == b.pts));
    }

    #[test]
    fn a_damaged_frame_keeps_the_times_of_the_others() {
        let plain = packets(SHORT_BLOCKS);
        let frames = frames(SHORT_BLOCKS);
        // Damage inside frame 5: it is still cut out in the right place.
        let mut data = SHORT_BLOCKS.to_vec();
        data[frames[5].0 + 40] ^= 0x10;
        let damaged = packets(&data);
        assert_eq!(damaged.len(), plain.len());
        for (n, (a, b)) in damaged.iter().zip(&plain).enumerate() {
            assert_eq!((a.pts, a.data.len()), (b.pts, b.data.len()), "frame {n}");
        }
        // Damage in frame 5's header: it is lost, and leaves a gap.
        let mut data = SHORT_BLOCKS.to_vec();
        data[frames[5].0] = 0;
        let damaged = packets(&data);
        let times: Vec<_> = damaged.iter().map(|packet| packet.pts).collect();
        let mut expected: Vec<_> = plain.iter().map(|packet| packet.pts).collect();
        expected.remove(5);
        assert_eq!(times, expected);
        // Frame 4 is still there, with the lost one behind it.
        assert!(damaged[4].data.starts_with(&plain[4].data));
    }

    #[test]
    fn headers_inside_a_frame_do_not_end_it() {
        let plain = packets(SHORT_BLOCKS);
        let frames = frames(SHORT_BLOCKS);
        let lengths = |data: &[u8]| packets(data).iter().map(|p| p.data.len()).collect::<Vec<_>>();
        let whole: Vec<usize> = plain.iter().map(|packet| packet.data.len()).collect();
        // A copy of an earlier header in frame 3, and of a later one. The
        // checksum does not fit any more, but the next frame's number does.
        for copied in [1, 9] {
            let mut data = SHORT_BLOCKS.to_vec();
            data.copy_within(frames[copied].0..frames[copied].0 + 6, frames[3].0 + 30);
            assert_eq!(lengths(&data), whole, "header {copied}");
            // Without the next frame's header a later number has to do, but
            // an earlier one does not.
            data[frames[4].0] = 0;
            let ends = lengths(&data);
            assert_eq!(ends[3], if copied == 9 { 30 } else { whole[3] + whole[4] });
        }
        // A file with another one's frames behind it, whose numbers start again,
        // and two false headers in the last frame of its own. Nothing but the
        // checksum tells where that ends.
        let mut data = SHORT_BLOCKS.to_vec();
        let last = frames[15];
        for at in [last.0 + 30, last.1 - 12] {
            data.copy_within(frames[1].0..frames[1].0 + 6, at);
        }
        let checksum = crc16_after(0, &data[last.0..last.1 - 2]);
        data[last.1 - 2..last.1].copy_from_slice(&checksum.to_be_bytes());
        data.extend(&SHORT_BLOCKS[frames[0].0..]);
        assert_eq!(lengths(&data), whole);
        // Frame 4 is missing.
        let data = [&SHORT_BLOCKS[..frames[4].0], &SHORT_BLOCKS[frames[5].0..]].concat();
        let mut expected = plain;
        expected.remove(4);
        let cut = packets(&data);
        assert_eq!(cut.len(), expected.len());
        assert!(cut.iter().zip(&expected).all(|(a, b)| a.data == b.data && a.pts == b.pts));
    }

    #[test]
    fn unusual_speakers_are_in_a_comment() {
        let info = metadata::read(SHORT_BLOCKS).unwrap().stream_info;
        let plain = setup_data(&info, None);
        assert_eq!((plain.len(), speaker_mask(&plain)), (42, None));
        let setup = setup_data(&info, Some(0x60f));
        assert_eq!(speaker_mask(&setup), Some(0x60f));
        let metadata = metadata::read(&setup).unwrap();
        assert_eq!((metadata.frames_start, metadata.stream_info), (setup.len(), info));

        // The demuxer passes it on, and leaves out the file's own comments.
        let start = metadata::read(SHORT_BLOCKS).unwrap().frames_start;
        let file = [&setup, &SHORT_BLOCKS[start..]].concat();
        let demuxer = FlacDemuxer::new(&file).unwrap();
        assert_eq!(demuxer.tracks()[0].extra_data, setup);
        assert_eq!(packets(&file).len(), packets(SHORT_BLOCKS).len());

        // Comments that are cut short, or don't hold a number.
        for (from, to) in [
            ("=0x", "=0y"),
            ("CHANNEL", "CHANNEI"),
            ("liteenc", "li\u{ff}\u{ff}\u{ff}"),
        ] {
            let at = setup.windows(from.len()).position(|w| w == from.as_bytes()).unwrap();
            let mut broken = setup.clone();
            broken[at..at + from.len()].copy_from_slice(&to.as_bytes()[..from.len()]);
            assert_eq!(speaker_mask(&broken).is_some(), from == "liteenc", "{from}");
        }
        let mut broken = setup.clone();
        broken[46] = 0xff;
        assert_eq!(speaker_mask(&broken), None);
    }

    #[test]
    fn a_file_without_frames_is_empty_or_wrong() {
        let start = FlacReader::new(SHORT_BLOCKS).unwrap().position();
        assert!(packets(&SHORT_BLOCKS[..start]).is_empty());
        // Two channels instead of one, which no frame agrees with.
        let mut data = SHORT_BLOCKS.to_vec();
        data[20] |= 0x02;
        let error = FlacDemuxer::new(&data).err().unwrap().to_string();
        assert!(error.contains("no frame"), "{error}");
    }

    #[test]
    fn a_file_cut_from_a_longer_one_starts_at_0() {
        let frames = frames(SHORT_BLOCKS);
        let start = FlacReader::new(SHORT_BLOCKS).unwrap().position();
        let mut data = SHORT_BLOCKS[..start].to_vec();
        // No total or MD5, which are for the whole file.
        data[21] &= 0xf0;
        data[22..42].fill(0);
        data.extend(&SHORT_BLOCKS[frames[3].0..]);
        let cut = packets(&data);
        assert_eq!(cut.len(), frames.len() - 3);
        assert_eq!(cut[0].pts, std::time::Duration::ZERO);
        assert_eq!(cut[1].pts, std::time::Duration::from_millis(32));
    }
}
