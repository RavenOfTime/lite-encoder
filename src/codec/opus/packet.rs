//! Packet framing: the TOC byte, the four ways to pack frames and padding
//! (RFC 6716, section 3, with the padding correction of RFC 8251, section 4),
//! and the self-delimiting variant that multichannel streams use (RFC 6716,
//! appendix B).

use super::damaged;
use crate::Error;

/// The largest compressed frame (section 3.4, R2).
const MAX_FRAME_BYTES: usize = 1275;
/// The longest packet: 120 ms at 48 kHz (R5).
pub(crate) const MAX_PACKET_SAMPLES: usize = 5760;
/// 120 ms of the shortest frame, 2.5 ms.
const MAX_FRAMES: usize = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Linear prediction, for speech up to 8 kHz of bandwidth.
    Silk,
    /// SILK up to 8 kHz and CELT above.
    Hybrid,
    /// MDCT only.
    Celt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Bandwidth {
    Narrow,
    Medium,
    Wide,
    SuperWide,
    Full,
}

/// The first byte of a packet (section 3.1): what all of its frames share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Toc {
    pub(crate) mode: Mode,
    pub(crate) bandwidth: Bandwidth,
    /// Samples per channel in each frame, at 48 kHz.
    pub(crate) frame_samples: usize,
    pub(crate) stereo: bool,
}

impl Toc {
    /// Table 2: the top five bits are the configuration, the next is stereo.
    pub(crate) fn parse(byte: u8) -> Self {
        let config = byte >> 3;
        let (mode, bandwidth, frame_samples) = match config {
            0..=11 => {
                let bandwidth = [Bandwidth::Narrow, Bandwidth::Medium, Bandwidth::Wide];
                (
                    Mode::Silk,
                    bandwidth[usize::from(config >> 2)],
                    [480, 960, 1920, 2880][usize::from(config & 3)],
                )
            }
            12..=15 => (
                Mode::Hybrid,
                if config < 14 { Bandwidth::SuperWide } else { Bandwidth::Full },
                480 << (config & 1),
            ),
            _ => {
                let bandwidth = [
                    Bandwidth::Narrow,
                    Bandwidth::Wide,
                    Bandwidth::SuperWide,
                    Bandwidth::Full,
                ];
                (
                    Mode::Celt,
                    bandwidth[usize::from((config >> 2) & 3)],
                    120 << (config & 3),
                )
            }
        };
        Toc {
            mode,
            bandwidth,
            frame_samples,
            stereo: byte & 4 != 0,
        }
    }
}

/// One stream's packet, taken apart.
pub(crate) struct Packet<'a> {
    pub(crate) toc: Toc,
    frames: [&'a [u8]; MAX_FRAMES],
    count: usize,
}

impl<'a> Packet<'a> {
    /// The compressed frames. An empty one stands for a frame that was not sent
    /// (DTX).
    pub(crate) fn frames(&self) -> &[&'a [u8]] {
        &self.frames[..self.count]
    }

    /// Samples per channel at 48 kHz.
    pub(crate) fn samples(&self) -> usize {
        self.count * self.toc.frame_samples
    }

    /// A packet that fills `data`.
    pub(crate) fn parse(data: &'a [u8]) -> Result<Self, Error> {
        Ok(Self::read(data, false)?.0)
    }

    /// A self-delimited packet at the start of `data`, and what follows it.
    pub(crate) fn parse_delimited(data: &'a [u8]) -> Result<(Self, &'a [u8]), Error> {
        Self::read(data, true)
    }

    fn read(data: &'a [u8], delimited: bool) -> Result<(Self, &'a [u8]), Error> {
        let (&first, mut rest) = data
            .split_first()
            .ok_or_else(|| damaged("packet is empty"))?;
        let toc = Toc::parse(first);
        let mut padding = 0;
        // Whether every frame has the same size, and how many frames there are.
        let (equal, count) = match first & 3 {
            0 => (true, 1),
            1 => (true, 2),
            2 => (false, 2),
            _ => {
                let header = take_byte(&mut rest)?;
                let count = usize::from(header & 0x3f);
                if count == 0 {
                    return Err(damaged("packet says it has no frames"));
                }
                if count * toc.frame_samples > MAX_PACKET_SAMPLES {
                    return Err(damaged("packet is longer than 120 ms"));
                }
                if header & 0x40 != 0 {
                    padding = read_padding(&mut rest)?;
                }
                (header & 0x80 == 0, count)
            }
        };

        // Every size that is written down. Without delimiting, the last one (or
        // the one all share) follows from the size of the packet.
        let mut sizes = [0usize; MAX_FRAMES];
        if !equal {
            for size in &mut sizes[..count - 1] {
                *size = read_size(&mut rest)?;
            }
        }
        if delimited {
            let last = read_size(&mut rest)?;
            if equal {
                sizes[..count].fill(last);
            } else {
                sizes[count - 1] = last;
            }
        }
        let room = rest
            .len()
            .checked_sub(padding)
            .ok_or_else(|| damaged("packet padding is larger than the packet"))?;
        if !delimited {
            if equal {
                if room % count != 0 {
                    return Err(damaged("packet does not divide into equal frames"));
                }
                sizes[..count].fill(room / count);
            } else {
                let others: usize = sizes[..count - 1].iter().sum();
                sizes[count - 1] = room
                    .checked_sub(others)
                    .ok_or_else(|| damaged("packet is shorter than its frames"))?;
            }
            if sizes[count - 1] > MAX_FRAME_BYTES {
                return Err(damaged("frame is larger than 1275 bytes"));
            }
        }

        let used: usize = sizes[..count].iter().sum();
        if used > room {
            return Err(damaged("packet is shorter than its frames"));
        }
        let mut frames: [&[u8]; MAX_FRAMES] = [&[]; MAX_FRAMES];
        for (frame, &size) in frames.iter_mut().zip(&sizes[..count]) {
            (*frame, rest) = rest.split_at(size);
        }
        // Padding comes after the frames; only a delimited packet has something
        // behind it.
        Ok((Packet { toc, frames, count }, &rest[padding..]))
    }
}

fn take_byte(data: &mut &[u8]) -> Result<u8, Error> {
    let (&byte, rest) = data
        .split_first()
        .ok_or_else(|| damaged("packet ends inside its header"))?;
    *data = rest;
    Ok(byte)
}

/// Section 3.2.1: a frame size in one byte, or in two from 252 on.
fn read_size(data: &mut &[u8]) -> Result<usize, Error> {
    let first = usize::from(take_byte(data)?);
    if first < 252 {
        return Ok(first);
    }
    Ok(first + 4 * usize::from(take_byte(data)?))
}

/// Section 3.2.5: bytes of padding at the end of the packet. Each 255 stands for
/// 254 and says that another byte follows.
fn read_padding(data: &mut &[u8]) -> Result<usize, Error> {
    let mut total = 0;
    loop {
        match take_byte(data)? {
            255 => total += 254,
            last => return Ok(total + usize::from(last)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stereo CELT packet of 20 ms frames, which may have six of them.
    const TOC: u8 = 31 << 3 | 4;

    fn sizes(packet: &Packet) -> Vec<usize> {
        packet.frames().iter().map(|frame| frame.len()).collect()
    }

    fn packet(head: &[u8], body: usize) -> Vec<u8> {
        let mut data = head.to_vec();
        data.extend((0..body).map(|i| i as u8));
        data
    }

    #[track_caller]
    fn refused(data: &[u8], reason: &str) {
        let error = Packet::parse(data).err().expect("an error").to_string();
        assert!(error.contains(reason), "{error}");
    }

    #[test]
    fn first_bytes_follow_table_2() {
        let toc = |config: u8| Toc::parse(config << 3);
        let samples: Vec<usize> = (0..32).map(|config| toc(config).frame_samples).collect();
        let (speech, celt) = ([480, 960, 1920, 2880], [120, 240, 480, 960]);
        assert_eq!(samples[..12], speech.repeat(3));
        assert_eq!(samples[12..16], [480, 960, 480, 960]);
        assert_eq!(samples[16..], celt.repeat(4));
        use Bandwidth::*;
        for (configs, mode, bandwidth) in [
            (0..4, Mode::Silk, Narrow),
            (4..8, Mode::Silk, Medium),
            (8..12, Mode::Silk, Wide),
            (12..14, Mode::Hybrid, SuperWide),
            (14..16, Mode::Hybrid, Full),
            (16..20, Mode::Celt, Narrow),
            (20..24, Mode::Celt, Wide),
            (24..28, Mode::Celt, SuperWide),
            (28..32, Mode::Celt, Full),
        ] {
            for config in configs {
                assert_eq!((toc(config).mode, toc(config).bandwidth), (mode, bandwidth));
            }
        }
        assert!(Toc::parse(4).stereo && !Toc::parse(0xfb).stereo);
    }

    #[test]
    fn code_0_is_one_frame() {
        let data = packet(&[TOC], 10);
        let packet = Packet::parse(&data).unwrap();
        assert_eq!(packet.frames(), [&data[1..]]);
        assert_eq!(packet.samples(), 960);
        // An empty one was not sent.
        assert_eq!(sizes(&Packet::parse(&[TOC]).unwrap()), [0]);
    }

    #[test]
    fn code_1_is_two_equal_frames() {
        let data = packet(&[TOC | 1], 10);
        let packet = Packet::parse(&data).unwrap();
        assert_eq!(packet.frames(), [&data[1..6], &data[6..]]);
        assert_eq!(packet.samples(), 1920);
    }

    #[test]
    fn code_2_is_two_frames_with_a_size() {
        let data = packet(&[TOC | 2, 3], 10);
        let parsed = Packet::parse(&data).unwrap();
        assert_eq!(parsed.frames(), [&data[2..5], &data[5..]]);
        // From 252 on a size takes two bytes: 253 + 4 * 2.
        let data = packet(&[TOC | 2, 253, 2], 300);
        assert_eq!(sizes(&Packet::parse(&data).unwrap()), [261, 39]);
        // The second frame may be empty.
        let data = packet(&[TOC | 2, 10], 10);
        assert_eq!(sizes(&Packet::parse(&data).unwrap()), [10, 0]);
    }

    #[test]
    fn code_3_is_any_number_of_frames() {
        let data = packet(&[TOC | 3, 3], 12);
        let parsed = Packet::parse(&data).unwrap();
        assert_eq!(parsed.frames(), [&data[2..6], &data[6..10], &data[10..]]);
        assert_eq!(parsed.samples(), 2880);
        // With the top bit, all but the last have a size.
        let data = packet(&[TOC | 3, 0x80 | 4, 1, 0, 5], 12);
        let parsed = Packet::parse(&data).unwrap();
        assert_eq!(sizes(&parsed), [1, 0, 5, 6]);
        assert_eq!(parsed.frames()[2], &data[6..11]);
    }

    #[test]
    fn padding_comes_off_the_end() {
        // The size of the padding, and the bytes that say it.
        for (padding, coded) in [
            (0, &[0][..]),
            (7, &[7]),
            (253, &[253]),
            (254, &[254]),
            // 255 stands for 254 and another byte.
            (254, &[255, 0]),
            (255, &[255, 1]),
            (508, &[255, 254]),
            (510, &[255, 255, 2]),
        ] {
            let mut head = vec![TOC | 3, 0x40 | 2];
            head.extend_from_slice(coded);
            let data = packet(&head, 20 + padding);
            let parsed = Packet::parse(&data).unwrap();
            assert_eq!(sizes(&parsed), [10, 10], "{coded:?}");
            assert_eq!(parsed.frames()[0], &data[head.len()..][..10]);
            // One byte less no longer divides into two frames.
            refused(&data[..data.len() - 1], "equal frames");
        }
        // The same with sizes: they come after the padding's size.
        let data = packet(&[TOC | 3, 0xc0 | 2, 5, 4], 20);
        assert_eq!(sizes(&Packet::parse(&data).unwrap()), [4, 11]);
    }

    #[test]
    fn broken_packets_are_refused() {
        // R1: at least one byte.
        refused(&[], "empty");
        // R2: no frame over 1275 bytes.
        assert!(Packet::parse(&packet(&[TOC], 1275)).is_ok());
        refused(&packet(&[TOC], 1276), "1275");
        refused(&packet(&[TOC | 1], 2 * 1276), "1275");
        refused(&packet(&[TOC | 2, 1], 1 + 1276), "1275");
        refused(&packet(&[TOC | 3, 1], 1276), "1275");
        refused(&packet(&[TOC | 3, 0x81], 1276), "1275");
        // R3: code 1 has an even number of bytes left.
        refused(&packet(&[TOC | 1], 9), "equal frames");
        // R4: code 2 has room for its first frame's size and for the frame.
        refused(&[TOC | 2], "header");
        refused(&[TOC | 2, 252], "header");
        refused(&packet(&[TOC | 2, 11], 10), "shorter");
        // R5: code 3 has at least one frame, and 120 ms at most.
        refused(&[TOC | 3], "header");
        refused(&packet(&[TOC | 3, 0], 10), "no frames");
        assert!(Packet::parse(&packet(&[TOC | 3, 6], 12)).is_ok());
        refused(&packet(&[TOC | 3, 7], 14), "120 ms");
        // 48 frames of 2.5 ms are exactly that.
        assert!(Packet::parse(&packet(&[16 << 3 | 3, 48], 48)).is_ok());
        refused(&packet(&[16 << 3 | 3, 49], 49), "120 ms");
        // R6: code 3 with equal frames divides evenly, after its padding.
        refused(&packet(&[TOC | 3, 3], 10), "equal frames");
        refused(&packet(&[TOC | 3, 0x43, 4], 3), "padding");
        refused(&packet(&[TOC | 3, 0x43, 255], 0), "header");
        // R7: code 3 with sizes has room for them, the frames and the padding.
        refused(&packet(&[TOC | 3, 0x83, 1], 0), "header");
        refused(&packet(&[TOC | 3, 0x83, 5, 6], 10), "shorter");
        refused(&packet(&[TOC | 3, 0xc3, 1, 5, 5], 10), "shorter");
    }

    #[test]
    fn delimited_packets_say_where_they_end() {
        // Each packet, then the sizes of its frames; three bytes follow.
        for (head, body, expected) in [
            (&[TOC, 10][..], 10, &[10][..]),
            (&[TOC, 0], 0, &[0]),
            (&[TOC, 252, 1], 256, &[256]),
            (&[TOC | 1, 4], 8, &[4, 4]),
            (&[TOC | 2, 3, 6], 9, &[3, 6]),
            (&[TOC | 3, 3, 4], 12, &[4, 4, 4]),
            (&[TOC | 3, 0x83, 1, 2, 3], 6, &[1, 2, 3]),
            // With padding, which comes after the frames.
            (&[TOC | 3, 0x42, 5, 4], 13, &[4, 4]),
        ] {
            let data = packet(head, body + 3);
            let (parsed, rest) = Packet::parse_delimited(&data).unwrap();
            assert_eq!(sizes(&parsed), expected, "{head:?}");
            assert_eq!(parsed.frames()[0], &data[head.len()..][..expected[0]]);
            assert_eq!(rest, &data[head.len() + body..], "{head:?}");
        }
        assert!(Packet::parse_delimited(&packet(&[TOC, 10], 9)).is_err());
        assert!(Packet::parse_delimited(&packet(&[TOC | 1, 5], 9)).is_err());
        assert!(Packet::parse_delimited(&[TOC]).is_err());
    }
}
