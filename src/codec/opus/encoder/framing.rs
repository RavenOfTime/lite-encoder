//! Putting frames into packets (RFC 6716, section 3 and appendix B), and the
//! streams of a packet one after the other.

use super::range::MAX_BYTES;

/// The bytes a packet has besides its frames. `sizes` are the frames' of all
/// streams, `count` for each.
fn header_bytes(sizes: &[usize], count: usize) -> usize {
    let streams = sizes.len() / count;
    let fixed = streams * if count > 2 { 2 } else { 1 };
    // Every size is written down but the very last.
    fixed + sizes[..sizes.len() - 1].iter().map(|&size| size_bytes(size)).sum::<usize>()
}

/// The most bytes that a packet of `streams` streams with `count` frames each has
/// besides the frames.
pub(super) fn most_header_bytes(streams: usize, count: usize) -> usize {
    header_bytes(&vec![MAX_BYTES; streams * count], count)
}

/// Makes the frames larger until the packet has `bytes` bytes.
pub(super) fn fill(sizes: &mut [usize], count: usize, bytes: usize) {
    let mut left = bytes.saturating_sub(header_bytes(sizes, count) + sizes.iter().sum::<usize>());
    // The last frame's size is not written down, so it can grow freely; others
    // only while that takes no more bytes.
    for (i, size) in sizes.iter_mut().rev().enumerate() {
        let most = if i > 0 && *size < 252 { 251 } else { MAX_BYTES };
        let more = left.min(most - *size);
        *size += more;
        left -= more;
    }
}

/// How many bytes a frame's size takes (section 3.2.1).
fn size_bytes(size: usize) -> usize {
    if size < 252 {
        1
    } else {
        2
    }
}

fn write_size(packet: &mut Vec<u8>, size: usize) {
    if size < 252 {
        packet.push(size as u8);
    } else {
        // The first byte, 252 to 255, counts once and the second four times.
        let first = 252 | (size & 3);
        packet.push(first as u8);
        packet.push(((size - first) / 4) as u8);
    }
}

/// Adds one stream's packet of CELT frames of the full bandwidth, `samples` samples
/// each. All streams but the last say where they end.
pub(super) fn pack(
    packet: &mut Vec<u8>,
    stereo: bool,
    samples: usize,
    frames: &[Vec<u8>],
    last: bool,
) {
    let config = 28 + (samples / 120).ilog2() as u8;
    let code = [0, 2, 3][frames.len().min(3) - 1];
    packet.push(config << 3 | u8::from(stereo) << 2 | code);
    if code == 3 {
        // Frames of different sizes, without padding.
        packet.push(1 << 7 | frames.len() as u8);
    }
    let written = frames.len() - usize::from(last);
    for frame in &frames[..written] {
        write_size(packet, frame.len());
    }
    for frame in frames {
        packet.extend_from_slice(frame);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::packet::Packet;

    #[test]
    fn packets_have_the_size_asked_for_and_read_back() {
        for (streams, count) in [(1, 1), (1, 2), (1, 3), (2, 1), (5, 1), (4, 3)] {
            let frames = streams * count;
            let least = most_header_bytes(streams, count) + 2 * frames;
            for bytes in (least..2000).step_by(7).chain([1275 * frames]) {
                if bytes > 1275 * frames {
                    continue;
                }
                // Uneven sizes, as far as they go.
                let share = (bytes - most_header_bytes(streams, count)) / frames;
                let mut sizes: Vec<usize> = (0..frames).map(|i| share - i % 2).collect();
                fill(&mut sizes, count, bytes);
                let data: Vec<Vec<u8>> =
                    sizes.iter().map(|&size| vec![size as u8; size]).collect();
                let mut packet = Vec::new();
                for (i, data) in data.chunks(count).enumerate() {
                    pack(&mut packet, i == 0, 960, data, i + 1 == streams);
                }
                assert_eq!(packet.len(), bytes, "{streams} streams, {count} frames");
                let mut rest = &packet[..];
                for (i, data) in data.chunks(count).enumerate() {
                    let read = if i + 1 == streams {
                        Packet::parse(rest).unwrap()
                    } else {
                        let (read, after) = Packet::parse_delimited(rest).unwrap();
                        rest = after;
                        read
                    };
                    assert_eq!((read.toc.stereo, read.samples()), (i == 0, 960 * count));
                    assert_eq!(read.frames(), data);
                }
            }
        }
    }
}
