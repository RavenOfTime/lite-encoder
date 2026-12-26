//! Opus in a transport stream: the draft ETSI mapping, "Opus in MPEG-TS",
//! v0.1.3. The number of its descriptor, which the draft leaves open, is the
//! one that is in use.
//!
//! A packet is stored as in Matroska and MP4, behind a control header that
//! says how long it is, and how much at its ends is not meant to be heard.

use crate::codec::opus::OpusHead;
use crate::Error;

/// `descriptor_tag` of a registration descriptor, and what it holds.
pub(crate) const REGISTRATION: u8 = 0x05;
pub(crate) const FORMAT: &[u8; 4] = b"Opus";
/// `descriptor_tag` of an extension descriptor, and the extension for Opus.
pub(crate) const EXTENSION: u8 = 0x7f;
pub(crate) const OPUS_EXTENSION: u8 = 0x80;

/// The first 11 bits of a control header, which no Opus packet starts with.
const PREFIX: u16 = 0x7fe0;
const START_TRIM: u16 = 0x10;
const END_TRIM: u16 = 0x08;
const HAS_EXTENSION: u16 = 0x04;
/// A trim is 13 bits.
const MAX_TRIM: u32 = (1 << 13) - 1;

/// `channel_config_code` for a layout that is written out.
const EXPLICIT: u8 = 0x81;

/// Streams, coupled streams and channel mapping of `channel_config_code` 3 to
/// 8, which is also the number of channels: the usual layouts of mapping
/// family 1 in RFC 7845.
const LAYOUTS: [(u8, u8, &[u8]); 6] = [
    (2, 1, &[0, 2, 1]),
    (2, 2, &[0, 1, 2, 3]),
    (3, 2, &[0, 4, 1, 2, 3]),
    (4, 2, &[0, 4, 1, 2, 3, 5]),
    (4, 3, &[0, 4, 1, 2, 3, 5, 6]),
    (5, 3, &[0, 6, 1, 2, 3, 4, 5, 7]),
];

/// Bits in `ceil(log2(count))`.
fn bits_for(count: u16) -> u32 {
    u16::BITS - count.saturating_sub(1).leading_zeros()
}

/// The descriptors of an Opus track in the PMT.
pub(crate) fn descriptors(head: &OpusHead) -> Result<Vec<u8>, Error> {
    let mut out = vec![REGISTRATION, FORMAT.len() as u8];
    out.extend_from_slice(FORMAT);
    let config = channel_config(head);
    let length = u8::try_from(1 + config.len())
        .map_err(|_| Error::Mux("too many Opus channels for a transport stream".into()))?;
    out.extend_from_slice(&[EXTENSION, length, OPUS_EXTENSION]);
    out.extend_from_slice(&config);
    Ok(out)
}

fn channel_config(head: &OpusHead) -> Vec<u8> {
    if head.mapping_family == 0 {
        return vec![head.channels];
    }
    let (streams, coupled) = (head.streams, head.coupled_streams);
    let usual = usize::from(head.channels).checked_sub(3).and_then(|i| LAYOUTS.get(i));
    if head.mapping_family == 1 && usual == Some(&(streams, coupled, &head.mapping[..])) {
        return vec![head.channels];
    }
    let mut out = vec![EXPLICIT, head.channels, head.mapping_family];
    let mut bits = BitWriter::default();
    bits.push(u16::from(streams) - 1, bits_for(head.channels.into()));
    bits.push(coupled.into(), bits_for(u16::from(streams) + 1));
    let width = bits_for(u16::from(streams) + u16::from(coupled) + 1);
    for &channel in &head.mapping {
        // Silence is all ones in as many bits as there are.
        bits.push(channel.into(), width);
    }
    out.extend_from_slice(&bits.bytes);
    out
}

/// The setup data that a channel configuration in a PMT stands for, with
/// `pre_skip` samples to drop from the start. `None` when it means nothing.
pub(crate) fn head(config: &[u8], pre_skip: u16) -> Option<OpusHead> {
    let (&code, rest) = config.split_first()?;
    let (channels, mapping_family, streams, coupled_streams, mapping) = match code {
        // Two unrelated channels, in one stream or two.
        0x00 | 0x80 => (2, 255, 1 + (code >> 7), 1 - (code >> 7), vec![0, 1]),
        1 | 2 => (code, 0, 1, code - 1, (0..code).collect()),
        3..=8 => {
            let (streams, coupled, mapping) = LAYOUTS[usize::from(code) - 3];
            (code, 1, streams, coupled, mapping.to_vec())
        }
        // Every channel in a stream of its own.
        0x82..=0x88 => (code - 0x80, 1, code - 0x80, 0, (0..code - 0x80).collect()),
        EXPLICIT => {
            let &[channels, family, ref rest @ ..] = rest else {
                return None;
            };
            if family == 0 {
                if !matches!(channels, 1 | 2) {
                    return None;
                }
                (channels, 0, 1, channels - 1, (0..channels).collect())
            } else {
                let mut bits = BitReader { data: rest, position: 0 };
                let streams = bits.take(bits_for(channels.into()))? + 1;
                let coupled = bits.take(bits_for(streams + 1))?;
                let width = bits_for(streams + coupled + 1);
                let mut mapping = Vec::new();
                for _ in 0..channels {
                    let channel = bits.take(width)?;
                    let is_silent = channel == (1 << width) - 1;
                    mapping.push(if is_silent { 255 } else { channel as u8 });
                }
                (channels, family, u8::try_from(streams).ok()?, coupled as u8, mapping)
            }
        }
        _ => return None,
    };
    let head = OpusHead {
        version: 1,
        channels,
        pre_skip,
        input_sample_rate: 48_000,
        output_gain: 0,
        mapping_family,
        streams,
        coupled_streams,
        mapping,
    };
    // The reader of the setup data knows best what it can take.
    OpusHead::parse(&head.to_bytes()).ok()
}

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    used: u32,
}

impl BitWriter {
    fn push(&mut self, value: u16, width: u32) {
        for i in (0..width).rev() {
            if self.used.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if let Some(last) = self.bytes.last_mut() {
                *last |= ((value >> i & 1) as u8) << (7 - self.used % 8);
            }
            self.used += 1;
        }
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    position: u32,
}

impl BitReader<'_> {
    fn take(&mut self, width: u32) -> Option<u16> {
        let mut value = 0;
        for _ in 0..width {
            let byte = *self.data.get(self.position as usize / 8)?;
            value = value << 1 | u16::from(byte >> (7 - self.position % 8) & 1);
            self.position += 1;
        }
        Some(value)
    }
}

/// What goes in front of an Opus packet of `size` bytes, from which `start`
/// and `end` samples are not meant to be heard.
pub(crate) fn control_header(size: usize, start: u32, end: u32) -> Vec<u8> {
    let mut flags = PREFIX;
    let mut trims = Vec::new();
    for (trim, flag) in [(start, START_TRIM), (end, END_TRIM)] {
        if trim > 0 {
            flags |= flag;
            trims.extend_from_slice(&(trim.min(MAX_TRIM) as u16).to_be_bytes());
        }
    }
    let mut out = flags.to_be_bytes().to_vec();
    out.resize(2 + size / 255, 0xff);
    out.push((size % 255) as u8);
    out.extend_from_slice(&trims);
    out
}

/// A control header that was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Control {
    /// Bytes in the header, and in the packet behind it.
    pub(crate) header: usize,
    pub(crate) size: usize,
    pub(crate) start_trim: u32,
    pub(crate) end_trim: u32,
}

impl Control {
    /// Read the control header at the start of `data`. `None` when there is
    /// none, or not all of it.
    pub(crate) fn parse(data: &[u8]) -> Option<Control> {
        let flags = u16::from_be_bytes(*data.first_chunk::<2>()?);
        if flags & 0xffe0 != PREFIX {
            return None;
        }
        let mut position = 2;
        let mut size = 0;
        loop {
            let byte = *data.get(position)?;
            position += 1;
            size += usize::from(byte);
            if byte != 0xff {
                break;
            }
        }
        let mut trim = |flag| {
            if flags & flag == 0 {
                return Some(0);
            }
            let bytes = data.get(position..position + 2)?;
            position += 2;
            Some(u32::from(u16::from_be_bytes([bytes[0], bytes[1]])) & MAX_TRIM)
        };
        let start_trim = trim(START_TRIM)?;
        let end_trim = trim(END_TRIM)?;
        if flags & HAS_EXTENSION != 0 {
            position += 1 + usize::from(*data.get(position)?);
        }
        Some(Control {
            header: position,
            size,
            start_trim,
            end_trim,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(family: u8, streams: u8, coupled_streams: u8, mapping: &[u8]) -> OpusHead {
        OpusHead {
            version: 1,
            channels: mapping.len() as u8,
            pre_skip: 312,
            input_sample_rate: 48_000,
            output_gain: 0,
            mapping_family: family,
            streams,
            coupled_streams,
            mapping: mapping.to_vec(),
        }
    }

    #[test]
    fn channel_layouts_go_there_and_back() {
        let stereo = layout(0, 1, 1, &[0, 1]);
        assert_eq!(
            descriptors(&stereo).unwrap(),
            [5, 4, b'O', b'p', b'u', b's', 0x7f, 2, 0x80, 2]
        );
        let surround = layout(1, 4, 2, &[0, 4, 1, 2, 3, 5]);
        assert_eq!(channel_config(&surround), [6]);
        for (head_in, is_short) in [
            (layout(0, 1, 0, &[0]), true),
            (stereo, true),
            (surround, true),
            (layout(1, 5, 3, &[0, 6, 1, 2, 3, 4, 5, 7]), true),
            (layout(1, 4, 2, &[0, 1, 4, 5, 2, 3]), false),
            (layout(1, 3, 1, &[0, 255, 3]), false),
            (layout(255, 2, 0, &[1, 0]), false),
            (layout(255, 9, 4, &[12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]), false),
        ] {
            let config = channel_config(&head_in);
            assert_eq!(config.len() == 1, is_short, "{config:x?}");
            assert_eq!(head(&config, 312), Some(head_in));
        }
        // Dual mono, as others may write it.
        assert_eq!(head(&[0x80], 0).map(|head| (head.streams, head.coupled_streams)), Some((2, 0)));
        assert_eq!(head(&[0x00], 0).map(|head| (head.streams, head.coupled_streams)), Some((1, 1)));
        for config in [&[][..], &[9], &[0xff], &[EXPLICIT], &[EXPLICIT, 3, 1], &[EXPLICIT, 3, 0]] {
            assert_eq!(head(config, 0), None, "{config:x?}");
        }
    }

    #[test]
    fn control_headers_go_there_and_back() {
        assert_eq!(control_header(3, 0, 0), [0x7f, 0xe0, 3]);
        assert_eq!(control_header(255, 312, 0), [0x7f, 0xf0, 0xff, 0, 1, 0x38]);
        for size in [0, 1, 254, 255, 256, 509, 510, 511, 5000] {
            for (start_trim, end_trim) in [(0, 0), (312, 0), (0, 700), (1, 2)] {
                let header = control_header(size, start_trim, end_trim);
                let control = Control { header: header.len(), size, start_trim, end_trim };
                assert_eq!(Control::parse(&header), Some(control));
                assert_eq!(Control::parse(&header[..header.len() - 1]), None);
            }
        }
        // An extension is stepped over.
        assert_eq!(Control::parse(&[0x7f, 0xe4, 9, 2, 0, 0]).map(|c| c.header), Some(6));
        assert_eq!(Control::parse(&[0xfc, 0xff, 0xfe]), None);
    }
}
