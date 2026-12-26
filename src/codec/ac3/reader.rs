//! Finds the packets in a raw stream of frames.

use std::ops::Range;

use super::header::{is_intact, FrameHeader, SYNC_WORD};

/// Splits a raw stream into packets for [`Ac3Decoder`](super::Ac3Decoder):
/// each has a frame that stands alone, and all frames up to the next such one,
/// which are played at the same time.
///
/// Bytes that belong to no frame are left out. The last frame may be cut
/// short.
pub struct PacketReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> PacketReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        PacketReader { data, position: 0 }
    }

    /// Where the next search starts, in bytes: the end of the last packet.
    pub fn position(&self) -> usize {
        self.position
    }
}

/// The frame at `position`, if there is one.
fn frame_at(data: &[u8], position: usize) -> Option<FrameHeader> {
    FrameHeader::parse(data.get(position..)?)
}

/// The first frame from `from` on that starts a packet. The two bytes that a
/// frame starts with can be anywhere, so there has to be another frame behind
/// it, or nothing, or its checksum has to be right.
fn locate(data: &[u8], from: usize) -> Option<(usize, FrameHeader)> {
    let rest = data.get(from..)?;
    let places = rest.windows(2).enumerate().filter(|(_, pair)| **pair == SYNC_WORD);
    let found = places.map(|(offset, _)| from + offset).find_map(|start| {
        let header = frame_at(data, start).filter(FrameHeader::starts_packet)?;
        let end = start + header.length;
        let good = end == data.len()
            || frame_at(data, end).is_some()
            || data.get(start..end).is_some_and(is_intact);
        good.then_some((start, header))
    });
    // The last frame, if it is cut short.
    found.or_else(|| {
        let header = frame_at(data, from).filter(FrameHeader::starts_packet)?;
        (from + header.length > data.len()).then_some((from, header))
    })
}

/// Where the frame at `start` ends. If it is damaged, its header may give it
/// some of the frames behind it, and it ends where the first of those starts.
fn end_of(data: &[u8], start: usize, header: &FrameHeader) -> usize {
    let end = start + header.length;
    // Two frames in a row with the same wrong length are not to be expected.
    let is_like_next = frame_at(data, end).is_some_and(|next| next.length == header.length);
    let frame = &data[start..end.min(data.len())];
    if is_like_next || is_intact(frame) {
        return end;
    }
    let inside = frame.windows(2).enumerate().skip(1).filter(|(_, pair)| **pair == SYNC_WORD);
    let first = inside.map(|(offset, _)| start + offset).find(|&place| {
        let whole = frame_at(data, place).and_then(|header| data[place..].get(..header.length));
        whole.is_some_and(is_intact)
    });
    first.unwrap_or(end)
}

/// Where the first packet is in `data`, from `from` on.
pub fn find_packet(data: &[u8], from: usize) -> Option<Range<usize>> {
    let (start, header) = locate(data, from)?;
    let mut end = end_of(data, start, &header);
    while let Some(header) = frame_at(data, end).filter(|header| !header.starts_packet()) {
        end = end_of(data, end, &header);
    }
    Some(start..end.min(data.len()))
}

impl<'a> Iterator for PacketReader<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        let packet = find_packet(self.data, self.position)?;
        self.position = packet.end;
        Some(&self.data[packet])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of E-AC-3 of 32 bytes with nothing in it. `kind` is the type
    /// and number of its stream.
    fn frame(kind: u8) -> Vec<u8> {
        let mut frame = vec![0x0b, 0x77, kind, 15, 0x34, 16 << 3, 0, 0];
        frame.resize(32, 0);
        frame
    }

    #[test]
    fn frames_for_the_same_time_stay_together() {
        // Alone, with two dependent ones, with a second programme that has a
        // dependent one too.
        let kinds: [&[u8]; 3] = [&[0], &[0, 0x40, 0x48], &[0, 0x08, 0x40]];
        let packets = kinds.map(|kinds| kinds.iter().flat_map(|&kind| frame(kind)).collect());
        let packets: [Vec<u8>; 3] = packets;
        let whole = packets.concat();
        assert!(PacketReader::new(&whole).eq(packets.iter().map(|p| &p[..])));

        // Junk with a false start in it, and the last frame cut short.
        let junk = [&[1, 2, 3, 0x0b, 0x77, 0, 15, 0x34, 16 << 3, 7][..], &[9; 60]].concat();
        let stream = [&junk[..], &packets[1], &junk, &packets[2], &packets[0][..20]].concat();
        let mut reader = PacketReader::new(&stream);
        assert_eq!(reader.next(), Some(&packets[1][..]));
        assert_eq!(reader.position(), junk.len() + 96);
        assert_eq!(reader.next(), Some(&packets[2][..]));
        assert_eq!(reader.next(), Some(&packets[0][..20]));
        assert_eq!(reader.next(), None);
    }
}
