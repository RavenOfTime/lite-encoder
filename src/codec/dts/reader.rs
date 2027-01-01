//! Finds the packets in a raw stream of frames.

use std::ops::Range;

use super::packet::length;
use super::substream;
use super::words::WordFormat;

/// Splits a raw stream into packets for [`DtsDecoder`](super::DtsDecoder):
/// each has a core frame, and the extension substreams behind it, or only
/// those.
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

/// Whether `data` starts with one of the words that a frame starts with.
fn has_sync_word(data: &[u8]) -> bool {
    WordFormat::detect(data).is_some() || data.starts_with(&substream::SYNC_WORD.to_be_bytes())
}

/// Where the first sync word is in `data`, from `from` on.
fn find_sync_word(data: &[u8], from: usize) -> Option<usize> {
    let first = [0x7f, 0xfe, 0x1f, 0xff, 0x64];
    let rest = data.get(from..)?.iter().enumerate();
    let mut places = rest.filter(|(_, byte)| first.contains(byte)).map(|(i, _)| from + i);
    places.find(|&place| has_sync_word(&data[place..]))
}

/// Steps over zeros, which some streams have between packets so that all take
/// up as much, or so that each starts at a multiple of four bytes.
pub(crate) fn skip_padding(data: &[u8], from: usize) -> usize {
    let rest = data.get(from..).unwrap_or(&[]);
    from + rest.iter().position(|&byte| byte != 0).unwrap_or(rest.len())
}

/// Whether another packet comes next after `end`, or `data` ends there.
fn is_followed(data: &[u8], end: usize) -> bool {
    let next = skip_padding(data, end);
    next == data.len() || has_sync_word(&data[next..])
}

/// Whether `data` starts with a whole packet, and another one is behind it or
/// nothing at all.
pub(crate) fn starts_with_packet(data: &[u8]) -> bool {
    let start = skip_padding(data, 0);
    let end = data.get(start..).and_then(length).map(|length| start + length);
    end.is_some_and(|end| end <= data.len() && is_followed(data, end))
}

/// How long the extension substream is that `data` starts with, in bytes.
pub(crate) fn substream_length(data: &[u8]) -> Option<usize> {
    let (header, length) = substream::sizes(data)?;
    (data.len() < header || substream::is_intact(data)).then_some(length)
}

/// Where the first packet is in `data`, from `from` on.
pub fn find_packet(data: &[u8], from: usize) -> Option<Range<usize>> {
    // A frame that nothing follows: its length may be damaged, or what comes
    // next, or it is cut short.
    let mut doubtful: Option<Range<usize>> = None;
    let expected = skip_padding(data, from);
    let mut next = from;
    while let Some(start) = find_sync_word(data, next) {
        next = start + 1;
        let Some(length) = length(&data[start..]) else { continue };
        let end = start + length;
        if end <= data.len() && is_followed(data, end) {
            return Some(match doubtful {
                // Where none was to be expected, one that goes on into a good
                // one is there by chance.
                Some(place) if place.start == expected || place.end <= start => {
                    place.start..place.end.min(start)
                }
                _ => start..end,
            });
        }
        if doubtful.is_none() {
            doubtful = Some(start..end.min(data.len()));
        }
    }
    doubtful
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
    use super::super::random;
    use super::*;

    #[test]
    fn frames_are_cut_where_they_end() {
        let stream = random::stream(1, 9, 2, 5);
        let frames: Vec<&[u8]> = PacketReader::new(&stream).collect();
        assert_eq!(frames.len(), 6);
        assert_eq!(frames.concat(), stream);

        // Junk in front with a false start in it, and padding behind each.
        let mut padded = vec![1, 2, 0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c, 9, 9];
        for (index, frame) in frames.iter().enumerate() {
            padded.extend(*frame);
            padded.resize(padded.len() + 7 * index, 0);
        }
        assert!(PacketReader::new(&padded).eq(frames.iter().copied()));

        // The last one is cut short, and one has lost its start.
        let mut damaged = stream[..stream.len() - 50].to_vec();
        damaged[frames[0].len() + 1] = 0;
        let found: Vec<&[u8]> = PacketReader::new(&damaged).collect();
        assert_eq!(found[..4], [frames[0], frames[2], frames[3], frames[4]]);
        assert_eq!(found[4], &frames[5][..frames[5].len() - 50]);
        assert_eq!(found.len(), 5);
        assert_eq!(find_packet(&[0; 100], 0), None);
    }

    #[test]
    fn a_wrong_length_does_not_take_the_next_frame_along() {
        let mut stream = random::stream(2, 2, 0, 4);
        let frames: Vec<Range<usize>> = std::iter::successors(find_packet(&stream, 0), |last| {
            find_packet(&stream, last.end)
        })
        .collect();
        // Bit 46 is the first one of the length.
        stream[frames[2].start + 5] ^= 2;
        let mut reader = PacketReader::new(&stream);
        let found: Vec<usize> = std::iter::from_fn(|| reader.next().map(|_| reader.position())).collect();
        assert_eq!(found, frames.iter().map(|place| place.end).collect::<Vec<_>>());
    }
}
