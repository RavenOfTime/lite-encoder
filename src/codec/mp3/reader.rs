//! Finding the frames of a raw `.mp3`, `.mp2` or `.mp1` stream: the sync
//! word search and free format rule of ISO/IEC 11172-3 section 2.4.3.1, and
//! what the standard leaves out: ID3v1, ID3v2, APE and Lyrics3 tags around
//! the sound, and the Xing, LAME and VBRI frame that describes a file.

use super::header::{FrameHeader, Layer};

/// The longest free format frame looked for, in bytes: more than twice the
/// longest frame at a stated bit rate (1728, Layer II at 32 kHz).
const MAX_FREE_LENGTH: usize = 4096;

/// What a file's Xing, Info or VBRI frame says about it. Everything is
/// `None` when the file has no such frame.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamInfo {
    /// Samples per channel the encoder put in front of the sound, without
    /// the decoder's own delay (LAME tag).
    pub delay: Option<u32>,
    /// Samples per channel added after the sound (LAME tag).
    pub padding: Option<u32>,
    /// Frames of sound, not counting the frame that holds this.
    pub frames: Option<u32>,
    /// Bytes of the whole stream.
    pub bytes: Option<u32>,
}

/// Splits a raw stream into frames.
///
/// A frame counts only when another header with the same version, layer and
/// sample rate follows it where it should, or the data ends there exactly.
/// Anything else is stepped over, and so is a last frame that is cut short.
pub struct FrameReader<'a> {
    /// The stream without the tags at its start and end.
    data: &'a [u8],
    position: usize,
    /// Bytes in a free format frame without padding, once known.
    free_length: Option<usize>,
    info: StreamInfo,
    /// Bytes were stepped over right before the last frame returned.
    gap: bool,
    started: bool,
}

impl<'a> FrameReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let data = strip_end_tags(strip_id3v2(data));
        let mut reader = FrameReader {
            data,
            position: 0,
            free_length: None,
            info: StreamInfo::default(),
            gap: false,
            started: false,
        };
        // An info frame can only be the first one.
        if let Some(length) = reader.find() {
            let frame = &data[reader.position..reader.position + length];
            if let Some(info) = parse_info_frame(frame) {
                reader.info = info;
                reader.position += length;
            }
        }
        reader
    }

    /// What the file says about itself.
    pub fn info(&self) -> &StreamInfo {
        &self.info
    }

    /// Whether bytes that are not a frame came between the last frame
    /// returned and the one before it. At least one frame is missing there,
    /// so a decoder should be told: see `Mp3Decoder::note_gap`.
    pub fn gap_before(&self) -> bool {
        self.gap
    }

    /// Move to the next frame and return its length.
    fn find(&mut self) -> Option<usize> {
        while self.position + FrameHeader::LENGTH <= self.data.len() {
            if let Some(length) = self.frame_length_at(self.position) {
                return Some(length);
            }
            self.position += 1;
        }
        None
    }

    /// The length of the frame at `start`, if there is one.
    fn frame_length_at(&mut self, start: usize) -> Option<usize> {
        let header = FrameHeader::parse(&self.data[start..])?;
        if let Some(length) = header.frame_length() {
            return self.is_frame_end(&header, start + length).then_some(length);
        }
        if let Some(plain) = self.free_length {
            let length = plain + header.padding_length();
            if self.is_frame_end(&header, start + length) {
                return Some(length);
            }
        }
        // Free format: the next header of the same kind gives the length,
        // when a frame of that length from there on ends in the right place
        // too.
        let shortest = header.data_offset()
            + if header.layer == Layer::III { header.side_info_length() } else { 0 };
        for length in shortest..=MAX_FREE_LENGTH {
            let Some(next) = self.header_at(start + length) else {
                if start + length + FrameHeader::LENGTH > self.data.len() {
                    break;
                }
                continue;
            };
            let Some(plain) = length.checked_sub(header.padding_length()) else { continue };
            if !header.same_stream(&next)
                || next.bitrate.is_some()
                || plain % header.slot_length() != 0
            {
                continue;
            }
            if self.is_frame_end(&next, start + length + plain + next.padding_length()) {
                self.free_length = Some(plain);
                return Some(length);
            }
        }
        None
    }

    fn header_at(&self, position: usize) -> Option<FrameHeader> {
        FrameHeader::parse(self.data.get(position..)?)
    }

    /// Whether a frame with `header` may end at `end`.
    fn is_frame_end(&self, header: &FrameHeader, end: usize) -> bool {
        end == self.data.len()
            || self.header_at(end).is_some_and(|next| header.same_stream(&next))
    }
}

impl<'a> Iterator for FrameReader<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        let expected = self.position;
        let length = self.find()?;
        self.gap = self.started && self.position != expected;
        self.started = true;
        let frame = &self.data[self.position..self.position + length];
        self.position += length;
        Some(frame)
    }
}

/// Four bytes that hold seven bits each, as ID3v2 writes sizes.
fn synchsafe(bytes: &[u8]) -> Option<usize> {
    bytes.iter().try_fold(0usize, |size, &b| (b < 0x80).then(|| size << 7 | usize::from(b)))
}

/// Drop the ID3v2 tags at the start, one after the other. A tag that claims
/// more bytes than there are is left for the frame search to step over.
fn strip_id3v2(mut data: &[u8]) -> &[u8] {
    while let Some(header) = data.first_chunk::<10>() {
        if !header.starts_with(b"ID3") {
            break;
        }
        let Some(size) = synchsafe(&header[6..]) else { break };
        // Bit 4 of the flags: the header is repeated as a footer.
        let footer = if header[5] & 0x10 != 0 { 10 } else { 0 };
        let Some(rest) = data.get(10 + size + footer..) else { break };
        data = rest;
    }
    data
}

/// Drop the tags at the end, in whatever order they come.
fn strip_end_tags(mut data: &[u8]) -> &[u8] {
    while let Some(length) = end_tag_length(data) {
        data = &data[..data.len() - length];
    }
    data
}

/// The length of the tag `data` ends with.
fn end_tag_length(data: &[u8]) -> Option<usize> {
    let from_end = |distance: usize| data.len().checked_sub(distance).map(|at| &data[at..]);

    // ID3v1, and the enhanced tag some programs put in front of it.
    if from_end(128).is_some_and(|t| t.starts_with(b"TAG")) {
        let enhanced = from_end(128 + 227).is_some_and(|t| t.starts_with(b"TAG+"));
        return Some(if enhanced { 128 + 227 } else { 128 });
    }

    // APE: a 32-byte footer whose size field counts the items and itself,
    // but not the header that bit 31 of the flags announces.
    if let Some(footer) = from_end(32).filter(|t| t.starts_with(b"APETAGEX")) {
        let field = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| footer[at + i]));
        let header = if field(20) >> 31 == 1 { 32 } else { 0 };
        let length = (field(12) as usize).checked_add(header)?;
        return (length >= 32 && length <= data.len()).then_some(length);
    }

    // Lyrics3 version 2 states its size in six digits; version 1 is at most
    // 5100 bytes of text between two marks.
    const START: &[u8] = b"LYRICSBEGIN";
    if let Some(end) = from_end(15).filter(|t| t.ends_with(b"LYRICS200")) {
        let size: usize = std::str::from_utf8(&end[..6]).ok()?.parse().ok()?;
        return from_end(size + 15).filter(|t| t.starts_with(START)).map(<[u8]>::len);
    }
    if data.ends_with(b"LYRICSEND") {
        let area = from_end((START.len() + 5100 + 9).min(data.len()))?;
        let start = area.windows(START.len()).position(|w| w == START)?;
        return Some(area.len() - start);
    }
    None
}

/// Read a Xing, Info or VBRI frame; `None` for a frame of sound.
fn parse_info_frame(frame: &[u8]) -> Option<StreamInfo> {
    let header = FrameHeader::parse(frame)?;
    if header.layer != Layer::III {
        return None;
    }
    let number = |at: usize| -> Option<u32> {
        Some(u32::from_be_bytes(*frame.get(at..)?.first_chunk::<4>()?))
    };

    // Fraunhofer's tag is always 32 bytes after the header: version, delay
    // and quality, two bytes each, then the counts.
    if frame.get(36..40) == Some(b"VBRI") {
        return Some(StreamInfo {
            bytes: number(36 + 10),
            frames: number(36 + 14),
            ..StreamInfo::default()
        });
    }

    // Xing's is where the main data would start. Encoders differ on whether
    // a CRC moves it.
    let plain = FrameHeader::LENGTH + header.side_info_length();
    let after_crc = header.data_offset() + header.side_info_length();
    let tag = [plain, after_crc]
        .into_iter()
        .find(|&at| matches!(frame.get(at..at + 4), Some(b"Xing" | b"Info")))?;
    let flags = number(tag + 4)?;
    let mut at = tag + 8;
    let mut info = StreamInfo::default();
    if flags & 1 != 0 {
        info.frames = number(at);
        at += 4;
    }
    if flags & 2 != 0 {
        info.bytes = number(at);
        at += 4;
    }
    // A seek table and a quality figure.
    at += if flags & 4 != 0 { 100 } else { 0 };
    at += if flags & 8 != 0 { 4 } else { 0 };
    // LAME's part starts with the encoder's name. Its delay and padding are
    // 12 bits each, 21 bytes in.
    let named = frame.get(at..at + 4).is_some_and(|name| name.iter().all(u8::is_ascii_graphic));
    if let (true, Some(&[a, b, c])) = (named, frame.get(at + 21..at + 24)) {
        info.delay = Some(u32::from(a) << 4 | u32::from(b) >> 4);
        info.padding = Some(u32::from(b & 15) << 8 | u32::from(c));
    }
    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 128 kbit/s joint stereo at 44.1 kHz: 417 bytes, 418 with padding.
    const LAYER3: [u8; 4] = [0xff, 0xfb, 0x90, 0x64];

    /// A frame of `length` bytes after `header`, filled with `fill`.
    fn frame(header: [u8; 4], length: usize, fill: u8) -> Vec<u8> {
        let mut out = header.to_vec();
        out.resize(length, fill);
        out
    }

    fn padded(mut header: [u8; 4]) -> [u8; 4] {
        header[2] |= 2;
        header
    }

    fn lengths(data: &[u8]) -> Vec<usize> {
        FrameReader::new(data).map(<[u8]>::len).collect()
    }

    fn id3v2(size: usize, footer: bool) -> Vec<u8> {
        let mut tag = b"ID3\x04\x00".to_vec();
        tag.push(if footer { 0x10 } else { 0 });
        tag.extend([size >> 21, size >> 14, size >> 7, size].map(|b| b as u8 & 0x7f));
        // Tag contents that look like a frame header.
        tag.extend(LAYER3.iter().cycle().take(size));
        if footer {
            tag.extend(b"3DI\x04\x00\x10");
            tag.extend_from_within(6..10);
        }
        tag
    }

    #[test]
    fn splits_frames_with_and_without_padding() {
        let mut data = frame(LAYER3, 417, 0);
        data.extend(frame(padded(LAYER3), 418, 0));
        data.extend(frame(LAYER3, 417, 0));
        assert_eq!(lengths(&data), [417, 418, 417]);
        // Layer I pads with four bytes: 128 kbit/s at 44.1 kHz.
        let layer1 = [0xff, 0xff, 0x40, 0];
        let mut data = frame(padded(layer1), 140, 0);
        data.extend(frame(layer1, 136, 0));
        assert_eq!(lengths(&data), [140, 136]);
        assert!(lengths(&[]).is_empty());
        assert!(lengths(&[0xff]).is_empty());
    }

    #[test]
    fn a_frame_needs_another_one_behind_it() {
        // The last frame is cut short: it goes, the one before it stays.
        let mut data = frame(LAYER3, 417, 0).repeat(3);
        data.truncate(3 * 417 - 1);
        assert_eq!(lengths(&data), [417, 417]);
        // A single header in the middle of nothing is no frame.
        let mut data = vec![0u8; 100];
        data.extend(frame(LAYER3, 600, 0));
        assert!(lengths(&data).is_empty());
        // A header of another rate does not follow on.
        let mut data = frame(LAYER3, 417, 0);
        data.extend(frame([0xff, 0xfb, 0x94, 0x64], 384, 0));
        assert_eq!(lengths(&data), [384]);
        // Another bit rate and mode do.
        let mut data = frame(LAYER3, 417, 0);
        data.extend(frame([0xff, 0xfb, 0x50, 0xc4], 208, 0));
        assert_eq!(lengths(&data), [417, 208]);
    }

    #[test]
    fn steps_over_garbage_and_reports_the_gap() {
        let mut data = vec![0xffu8; 7];
        data.extend(frame(LAYER3, 417, 1).repeat(3));
        data.extend([0x55; 33]);
        data.extend(frame(LAYER3, 417, 2).repeat(2));
        let mut reader = FrameReader::new(&data);
        let mut seen = Vec::new();
        while let Some(frame) = reader.next() {
            seen.push((frame[4], reader.gap_before()));
        }
        // The third frame has no header behind it. Bytes before the first
        // frame are no gap: nothing is missing there.
        assert_eq!(seen, [(1, false), (1, false), (2, true), (2, false)]);
    }

    #[test]
    fn finds_the_length_of_free_format_frames() {
        let free = [0xff, 0xfb, 0x00, 0x64];
        // The body has a header of the same kind that leads nowhere.
        let mut first = frame(free, 700, 0);
        first[200..204].copy_from_slice(&free);
        let mut data = first;
        data.extend(frame(padded(free), 701, 0));
        data.extend(frame(free, 700, 0));
        assert_eq!(lengths(&data), [700, 701, 700]);
        // When the first frame is the padded one.
        let mut data = frame(padded(free), 701, 0);
        data.extend(frame(free, 700, 0));
        assert_eq!(lengths(&data), [701, 700]);
        // Layer I counts in slots of four bytes.
        let free = [0xff, 0xff, 0x00, 0];
        let mut data = frame(padded(free), 304, 0);
        data.extend(frame(free, 300, 0).repeat(2));
        assert_eq!(lengths(&data), [304, 300, 300]);
        // Headers closer together than the side information are not frames.
        assert_eq!(lengths(&[0xff, 0xfb, 0x00, 0x64].repeat(27)), [36, 36, 36]);
        // One frame alone has no length to go by.
        assert!(lengths(&frame(free, 300, 0)).is_empty());
    }

    #[test]
    fn skips_id3v2_tags_with_and_without_a_footer() {
        let sound = frame(LAYER3, 417, 0).repeat(2);
        // Sizes that make the fake headers inside line up as frames.
        for tags in [
            vec![id3v2(1000, false)],
            vec![id3v2(1000, true)],
            vec![id3v2(300, true), id3v2(129, false), id3v2(0, true)],
        ] {
            let mut data = tags.concat();
            let start = data.len();
            data.extend(&sound);
            let mut reader = FrameReader::new(&data);
            assert_eq!(reader.data.len(), data.len() - start);
            assert_eq!(reader.next().map(<[u8]>::len), Some(417));
            assert_eq!(reader.count(), 1);
        }
        // A tag longer than the file is not believed.
        let mut data = b"ID3\x04\x00\x00\x7f\x7f\x7f\x7f".to_vec();
        data.extend(&sound);
        assert_eq!(lengths(&data), [417, 417]);
    }

    #[test]
    fn skips_tags_at_the_end() {
        let sound = frame(LAYER3, 417, 0).repeat(2);
        let id3v1 = [b"TAG".to_vec(), vec![b' '; 125]].concat();
        let enhanced = [b"TAG+".to_vec(), vec![0; 223]].concat();
        let ape = |header: bool| {
            let part = |flags: u32| {
                let mut p = b"APETAGEX".to_vec();
                for field in [2000u32, 50 + 32, 1, flags] {
                    p.extend(field.to_le_bytes());
                }
                p.extend([0; 8]);
                p
            };
            let mut tag = if header { part(0xa000_0000) } else { Vec::new() };
            tag.extend([7; 50]);
            tag.extend(part(if header { 0x8000_0000 } else { 0 }));
            tag
        };
        let lyrics1 = b"LYRICSBEGIN[00:01]words\r\nLYRICSEND".to_vec();
        let lyrics2 = b"LYRICSBEGININD0000211LYR00005words000034LYRICS200".to_vec();
        for tags in [
            vec![id3v1.clone()],
            vec![enhanced, id3v1.clone()],
            vec![ape(true)],
            vec![ape(false), id3v1.clone()],
            vec![lyrics1, id3v1.clone()],
            vec![ape(true), lyrics2, id3v1],
        ] {
            let data = [sound.clone(), tags.concat()].concat();
            assert_eq!(FrameReader::new(&data).data.len(), sound.len());
            assert_eq!(lengths(&data), [417, 417]);
        }
        // Sizes that cannot be right are left alone.
        let mut bad = ape(false);
        let size = bad.len() - 32 + 12;
        bad[size..size + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(end_tag_length(&bad), None);
        assert_eq!(end_tag_length(b"999999LYRICS200"), None);
        assert_eq!(end_tag_length(b"LYRICSEND"), None);
    }

    /// An info frame with a LAME part, as LAME writes it.
    fn xing(name: &[u8; 4], flags: u32) -> Vec<u8> {
        let mut out = frame(LAYER3, 36, 0);
        out.extend(name);
        out.extend(flags.to_be_bytes());
        if flags & 1 != 0 {
            out.extend(155u32.to_be_bytes());
        }
        if flags & 2 != 0 {
            out.extend(64828u32.to_be_bytes());
        }
        if flags & 4 != 0 {
            out.extend([9; 100]);
        }
        if flags & 8 != 0 {
            out.extend(57u32.to_be_bytes());
        }
        out.extend(b"LAME3.100");
        out.extend([0; 12]);
        // Delay 576 (0x240), padding 1105 (0x451).
        out.extend([0x24, 0x04, 0x51]);
        out.resize(417, 0);
        out
    }

    #[test]
    fn reads_the_xing_frame_and_does_not_return_it() {
        for (name, flags) in [(b"Xing", 15), (b"Info", 15), (b"Info", 1), (b"Xing", 0)] {
            let mut data = xing(name, flags);
            data.extend(frame(LAYER3, 417, 3).repeat(2));
            let mut reader = FrameReader::new(&data);
            let info = reader.info();
            assert_eq!((info.delay, info.padding), (Some(576), Some(1105)));
            assert_eq!(info.frames, (flags & 1 != 0).then_some(155));
            assert_eq!(info.bytes, (flags & 2 != 0).then_some(64828));
            assert_eq!(reader.next().unwrap()[4], 3);
            assert!(!reader.gap_before());
            assert_eq!(reader.count(), 1);
        }
        // Without an encoder name there is no delay to read.
        let mut data = xing(b"Xing", 15);
        data[36 + 8 + 4 + 4 + 100 + 4..].fill(0);
        data.extend(frame(LAYER3, 417, 0));
        assert_eq!(FrameReader::new(&data).info().delay, None);
        assert_eq!(FrameReader::new(&data).info().frames, Some(155));
    }

    #[test]
    fn reads_the_vbri_frame() {
        let mut vbri = frame(LAYER3, 36, 0);
        vbri.extend(b"VBRI\x00\x01\x09\x31\x00\x4b");
        vbri.extend(5000u32.to_be_bytes());
        vbri.extend(12u32.to_be_bytes());
        vbri.resize(417, 0);
        vbri.extend(frame(LAYER3, 417, 0));
        let reader = FrameReader::new(&vbri);
        assert_eq!((reader.info().frames, reader.info().bytes), (Some(12), Some(5000)));
        assert_eq!(reader.count(), 1);
    }

    #[test]
    fn a_plain_first_frame_is_sound() {
        let data = frame(LAYER3, 417, 0).repeat(2);
        let reader = FrameReader::new(&data);
        assert_eq!(*reader.info(), StreamInfo::default());
        assert_eq!(reader.count(), 2);
    }
}
