//! FLAC frame headers: the sync code, block size, sample rate, channel
//! assignment and sample size codes, the coded frame or sample number and
//! the header's CRC-8. Also the stereo decorrelation that the channel
//! assignment names.

use super::crc::crc8;
use crate::avx2::{self, Kernel};
use crate::Error;

fn bad(message: impl Into<String>) -> Error {
    Error::Decode(message.into())
}

/// How a frame's channels were coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelAssignment {
    /// Each of this many channels (1 to 8) coded on its own.
    Independent(u8),
    /// Left, then side (left minus right).
    LeftSide,
    /// Side, then right.
    RightSide,
    /// Mid (left plus right, halved), then side.
    MidSide,
}

impl ChannelAssignment {
    pub fn channels(self) -> u32 {
        match self {
            ChannelAssignment::Independent(n) => u32::from(n),
            _ => 2,
        }
    }

    /// The 4-bit code in the frame header.
    pub fn code(self) -> u8 {
        match self {
            ChannelAssignment::Independent(n) => n - 1,
            ChannelAssignment::LeftSide => 8,
            ChannelAssignment::RightSide => 9,
            ChannelAssignment::MidSide => 10,
        }
    }

    /// Whether subframe `channel` is a side channel, which carries one more
    /// bit than the frame's sample size.
    pub fn is_side(self, channel: usize) -> bool {
        matches!(
            (self, channel),
            (ChannelAssignment::LeftSide, 1)
                | (ChannelAssignment::RightSide, 0)
                | (ChannelAssignment::MidSide, 1)
        )
    }
}

/// Turns the two decoded subframes of a stereo frame back into left and
/// right, in place: `first` becomes left and `second` right.
pub fn restore_stereo(assignment: ChannelAssignment, first: &mut [i32], second: &mut [i32]) {
    match assignment {
        ChannelAssignment::Independent(_) => {}
        ChannelAssignment::LeftSide => avx2::run(Restore::<LEFT_SIDE> { first, second }),
        ChannelAssignment::RightSide => avx2::run(Restore::<RIGHT_SIDE> { first, second }),
        ChannelAssignment::MidSide => avx2::run(Restore::<MID_SIDE> { first, second }),
    }
}

const LEFT_SIDE: u8 = 0;
const RIGHT_SIDE: u8 = 1;
const MID_SIDE: u8 = 2;

/// Works on both channels in place, for one of the assignments above.
struct Restore<'a, const ASSIGNMENT: u8> {
    first: &'a mut [i32],
    second: &'a mut [i32],
}

impl<const ASSIGNMENT: u8> Kernel for Restore<'_, ASSIGNMENT> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (first, second) in self.first.iter_mut().zip(self.second) {
            let (a, b) = (*first, *second);
            [*first, *second] = match ASSIGNMENT {
                LEFT_SIDE => [a, a - b],
                RIGHT_SIDE => [a + b, b],
                _ => {
                    // The mid channel lost its low bit when halved; it equals
                    // the side channel's low bit, since left + right and left -
                    // right are both odd or both even.
                    let sum = (a << 1) | (b & 1);
                    [(sum + b) >> 1, (sum - b) >> 1]
                }
            };
        }
    }
}

/// A parsed frame header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameHeader {
    /// Variable block size: `number` is the first sample's number rather
    /// than the frame's.
    pub variable_block_size: bool,
    pub block_size: u32,
    /// `None`: take it from STREAMINFO.
    pub sample_rate: Option<u32>,
    pub channels: ChannelAssignment,
    /// `None`: take it from STREAMINFO.
    pub bits_per_sample: Option<u8>,
    pub number: u64,
    /// Header length in bytes, CRC-8 included.
    pub len: usize,
}

const RATES: [u32; 12] = [
    0, 88_200, 176_400, 192_000, 8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
];
const SAMPLE_SIZES: [Option<u8>; 8] = [None, Some(8), Some(12), None, Some(16), Some(20), Some(24), Some(32)];

/// Reads the UTF-8-style coded number at the start of `data`: one to seven
/// bytes, the count given by the leading 1 bits of the first byte. Returns
/// the number and its length in bytes.
pub fn read_coded_number(data: &[u8]) -> Result<(u64, usize), Error> {
    let first = *data.first().ok_or_else(|| bad("FLAC frame header is cut short"))?;
    let len = match first.leading_ones() {
        0 => return Ok((u64::from(first), 1)),
        1 | 8 => return Err(bad("FLAC frame number has an invalid first byte")),
        ones => ones as usize,
    };
    let bytes = data
        .get(1..len)
        .ok_or_else(|| bad("FLAC frame header is cut short"))?;
    // The first byte keeps the bits after its length prefix and a 0; seven
    // bytes leave none.
    let mut value = u64::from(first & (0x7F >> len));
    for &byte in bytes {
        if byte & 0xC0 != 0x80 {
            return Err(bad("FLAC frame number has an invalid continuation byte"));
        }
        value = (value << 6) | u64::from(byte & 0x3F);
    }
    Ok((value, len))
}

/// Appends `value` (below 2^36) as a coded number.
pub fn write_coded_number(value: u64, out: &mut Vec<u8>) {
    if value < 0x80 {
        out.push(value as u8);
        return;
    }
    // Each continuation byte holds 6 bits; the first byte holds what the
    // length prefix leaves (5 bits for two bytes, down to 0 for seven).
    let mut len = 2;
    while len < 7 && value >= 1u64 << (5 * len + 1) {
        len += 1;
    }
    let prefix = !(0xFFu8 >> len);
    let first_bits = if len == 7 { 0 } else { (value >> (6 * (len - 1))) as u8 };
    out.push(prefix | first_bits);
    for i in (0..len - 1).rev() {
        out.push(0x80 | ((value >> (6 * i)) & 0x3F) as u8);
    }
}

/// Whether `data` starts with a frame sync code (14 one-and-zero bits then a
/// 0 reserved bit).
pub fn has_sync(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0xFF && data[1] & 0xFE == 0xF8
}

/// The first place in `data` with a frame sync code.
pub fn find_sync(data: &[u8]) -> Option<usize> {
    let mut from = 0;
    while from < data.len() {
        let near = from + avx2::run(NearSync(&data[from..]));
        // One is among the next `SPAN` places, or this is near the end.
        let end = data.len().min(near + SPAN);
        if let Some(at) = (near..end).find(|&at| has_sync(&data[at..])) {
            return Some(at);
        }
        from = end;
    }
    None
}

/// Places that are looked at together.
const SPAN: usize = 64;

/// Skips groups of [`SPAN`] places without a sync code, as long as there are
/// whole ones, and says how many places that were.
struct NearSync<'a>(&'a [u8]);

impl Kernel for NearSync<'_> {
    type Output = usize;

    #[inline(always)]
    fn run(self) -> usize {
        let mut at = 0;
        while let Some(group) = self.0[at..].first_chunk::<{ SPAN + 1 }>() {
            let mut any = false;
            for i in 0..SPAN {
                any |= (group[i] == 0xFF) & (group[i + 1] & 0xFE == 0xF8);
            }
            if any {
                break;
            }
            at += SPAN;
        }
        at
    }
}

/// Reads the frame header at the start of `data` and checks its CRC-8.
pub fn parse_header(data: &[u8]) -> Result<FrameHeader, Error> {
    if data.len() < 4 {
        return Err(bad("FLAC frame header is cut short"));
    }
    if !has_sync(data) {
        return Err(bad("no FLAC frame sync code"));
    }
    let variable_block_size = data[1] & 1 != 0;
    let size_code = data[2] >> 4;
    let rate_code = data[2] & 0xF;
    let channel_code = data[3] >> 4;
    let sample_size_code = (data[3] >> 1) & 0x7;
    if data[3] & 1 != 0 {
        return Err(bad("FLAC frame header reserved bit is set"));
    }
    let channels = match channel_code {
        0..=7 => ChannelAssignment::Independent(channel_code + 1),
        8 => ChannelAssignment::LeftSide,
        9 => ChannelAssignment::RightSide,
        10 => ChannelAssignment::MidSide,
        _ => return Err(bad(format!("FLAC channel assignment {channel_code} is reserved"))),
    };
    if sample_size_code == 3 {
        return Err(bad("FLAC sample size code 3 is reserved"));
    }
    let bits_per_sample = SAMPLE_SIZES[usize::from(sample_size_code)];

    let (number, number_len) = read_coded_number(&data[4..])?;
    if !variable_block_size && number_len == 7 {
        return Err(bad("FLAC frame number is longer than 31 bits"));
    }
    let mut pos = 4 + number_len;
    let mut take = |count: usize| -> Result<u32, Error> {
        let bytes = data
            .get(pos..pos + count)
            .ok_or_else(|| bad("FLAC frame header is cut short"))?;
        pos += count;
        Ok(bytes.iter().fold(0u32, |acc, &b| (acc << 8) | u32::from(b)))
    };
    let block_size = match size_code {
        0 => return Err(bad("FLAC block size code 0 is reserved")),
        1 => 192,
        2..=5 => 576 << (size_code - 2),
        6 => take(1)? + 1,
        7 => take(2)? + 1,
        _ => 256 << (size_code - 8),
    };
    let sample_rate = match rate_code {
        0 => None,
        1..=11 => Some(RATES[usize::from(rate_code)]),
        12 => Some(take(1)? * 1000),
        13 => Some(take(2)?),
        14 => Some(take(2)? * 10),
        _ => return Err(bad("FLAC sample rate code 15 is invalid")),
    };
    if sample_rate == Some(0) {
        return Err(bad("FLAC frame gives a sample rate of 0"));
    }
    let crc = *data.get(pos).ok_or_else(|| bad("FLAC frame header is cut short"))?;
    if crc8(&data[..pos]) != crc {
        return Err(bad("FLAC frame header CRC-8 mismatch"));
    }
    Ok(FrameHeader {
        variable_block_size,
        block_size,
        sample_rate,
        channels,
        bits_per_sample,
        number,
        len: pos + 1,
    })
}

/// Appends a fixed-block-size frame header, with its CRC-8. Block sizes and
/// rates outside the code tables go in the "from end of header" forms; a
/// rate none of those can hold is left to STREAMINFO.
pub fn write_header(
    frame_number: u64,
    block_size: u32,
    sample_rate: u32,
    channels: ChannelAssignment,
    bits_per_sample: u8,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    let mut tail = Vec::new();
    let size_code = match block_size {
        192 => 1,
        576 | 1152 | 2304 | 4608 => 2 + (block_size / 576).trailing_zeros() as u8,
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 => {
            8 + (block_size / 256).trailing_zeros() as u8
        }
        1..=256 => {
            tail.push((block_size - 1) as u8);
            6
        }
        _ => {
            tail.extend_from_slice(&((block_size - 1) as u16).to_be_bytes());
            7
        }
    };
    let rate_code = if let Some(code) = RATES.iter().skip(1).position(|&r| r == sample_rate) {
        code as u8 + 1
    } else if sample_rate.is_multiple_of(1000) && sample_rate / 1000 <= 255 {
        tail.push((sample_rate / 1000) as u8);
        12
    } else if sample_rate <= 0xFFFF {
        tail.extend_from_slice(&(sample_rate as u16).to_be_bytes());
        13
    } else if sample_rate.is_multiple_of(10) && sample_rate / 10 <= 0xFFFF {
        tail.extend_from_slice(&((sample_rate / 10) as u16).to_be_bytes());
        14
    } else {
        0
    };
    let sample_size_code = SAMPLE_SIZES
        .iter()
        .position(|&s| s == Some(bits_per_sample))
        .unwrap_or(0) as u8;
    out.extend_from_slice(&[0xFF, 0xF8]);
    out.push((size_code << 4) | rate_code);
    out.push((channels.code() << 4) | (sample_size_code << 1));
    write_coded_number(frame_number, out);
    out.extend_from_slice(&tail);
    let crc = crc8(&out[start..]);
    out.push(crc);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coded_numbers_of_one_to_seven_bytes() {
        let cases: [(u64, &[u8]); 10] = [
            (0, &[0x00]),
            (0x7F, &[0x7F]),
            (0x80, &[0xC2, 0x80]),
            (0x7FF, &[0xDF, 0xBF]),
            (0x800, &[0xE0, 0xA0, 0x80]),
            (0x1_0000, &[0xF0, 0x90, 0x80, 0x80]),
            (1 << 21, &[0xF8, 0x88, 0x80, 0x80, 0x80]),
            (1 << 26, &[0xFC, 0x84, 0x80, 0x80, 0x80, 0x80]),
            (1 << 31, &[0xFE, 0x82, 0x80, 0x80, 0x80, 0x80, 0x80]),
            ((1 << 36) - 1, &[0xFE, 0xBF, 0xBF, 0xBF, 0xBF, 0xBF, 0xBF]),
        ];
        for (value, bytes) in cases {
            let mut with_tail = bytes.to_vec();
            with_tail.push(0x55);
            assert_eq!(read_coded_number(&with_tail).unwrap(), (value, bytes.len()), "{value:#x}");
            let mut written = Vec::new();
            write_coded_number(value, &mut written);
            assert_eq!(written, bytes, "{value:#x}");
        }
        // A continuation byte that does not start with 10, a lone
        // continuation byte, a cut number.
        assert!(read_coded_number(&[0xC2, 0x40]).is_err());
        assert!(read_coded_number(&[0x80]).is_err());
        assert!(read_coded_number(&[0xE0, 0xA0]).is_err());
        assert!(read_coded_number(&[0xFF, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80]).is_err());
    }

    fn with_crc(mut header: Vec<u8>) -> Vec<u8> {
        header.push(crc8(&header));
        header
    }

    #[test]
    fn sizes_and_rates_from_the_end_of_the_header() {
        // Block size code 6 (8-bit, minus one) and rate code 12 (kHz).
        let header = with_crc(vec![0xFF, 0xF8, 0x6C, 0x08, 0x00, 31, 11]);
        let parsed = parse_header(&header).unwrap();
        assert_eq!(parsed.block_size, 32);
        assert_eq!(parsed.sample_rate, Some(11_000));
        assert_eq!(parsed.channels, ChannelAssignment::Independent(1));
        assert_eq!(parsed.bits_per_sample, Some(16));
        assert_eq!(parsed.len, header.len());

        // Block size code 7 (16-bit, minus one) and rate code 13 (Hz).
        let header = with_crc(vec![0xFF, 0xF8, 0x7D, 0xA8, 0x05, 0x12, 0x34, 0xAC, 0x44]);
        let parsed = parse_header(&header).unwrap();
        assert_eq!(parsed.block_size, 0x1235);
        assert_eq!(parsed.sample_rate, Some(44_100));
        assert_eq!(parsed.channels, ChannelAssignment::MidSide);
        assert_eq!(parsed.number, 5);

        // Rate code 14 (tens of Hz), 8-bit block size first.
        let header = with_crc(vec![0xFF, 0xF9, 0x6E, 0x12, 0x07, 0xFF, 0x2B, 0x11]);
        let parsed = parse_header(&header).unwrap();
        assert!(parsed.variable_block_size);
        assert_eq!(parsed.block_size, 256);
        assert_eq!(parsed.sample_rate, Some(110_250));
        assert_eq!(parsed.bits_per_sample, Some(8));
    }

    #[test]
    fn written_headers_parse_back() {
        let cases = [
            (0u64, 4096u32, 44_100u32, ChannelAssignment::MidSide, 16u8),
            (200, 1000, 11_000, ChannelAssignment::Independent(6), 24),
            (1 << 30, 4096, 12_345, ChannelAssignment::LeftSide, 8),
            (77, 17, 700_000, ChannelAssignment::RightSide, 16),
            (3, 65_535, 96_000, ChannelAssignment::Independent(1), 16),
        ];
        for (number, size, rate, channels, bits) in cases {
            let mut out = Vec::new();
            write_header(number, size, rate, channels, bits, &mut out);
            let parsed = parse_header(&out).unwrap();
            assert_eq!(parsed.number, number);
            assert_eq!(parsed.block_size, size);
            // 700 kHz fits none of the header's forms, so it is left to
            // STREAMINFO.
            let expected_rate = if rate == 700_000 { None } else { Some(rate) };
            assert_eq!(parsed.sample_rate, expected_rate);
            assert_eq!(parsed.channels, channels);
            assert_eq!(parsed.bits_per_sample, Some(bits));
            assert_eq!(parsed.len, out.len());
        }
    }

    #[test]
    fn header_damage_is_caught() {
        let mut out = Vec::new();
        write_header(9, 4096, 48_000, ChannelAssignment::Independent(2), 16, &mut out);
        for byte in 2..out.len() {
            let mut bad = out.clone();
            bad[byte] ^= 0x10;
            assert!(parse_header(&bad).is_err(), "byte {byte}");
        }
    }

    #[test]
    fn sync_codes_are_found_anywhere() {
        for length in [0, 1, 2, 63, 64, 65, 66, 130, 200] {
            // Halves of codes and a wrong one all over the place.
            let plain: Vec<u8> = (0..length).map(|i| [0xFF, 0xFF, 0xFA, 0xF8, 0xF9][i % 5]).collect();
            let plain: Vec<u8> = plain.iter().map(|&byte| if byte == 0xFA { 0xFB } else { byte }).collect();
            assert_eq!(find_sync(&plain), None, "{length} bytes");
            for at in 0..usize::saturating_sub(length, 1) {
                for second in [0xF8, 0xF9] {
                    let mut data = plain.clone();
                    data[at..at + 2].copy_from_slice(&[0xFF, second]);
                    assert_eq!(find_sync(&data), Some(at), "{length} bytes");
                }
            }
        }
    }

    #[test]
    fn stereo_decorrelation() {
        // Left 10 and -5, right 7 and 2: side 3 and -7 (both odd), mid 8
        // and -2.
        let mut left = [10, -5];
        let mut side = [3, -7];
        restore_stereo(ChannelAssignment::LeftSide, &mut left, &mut side);
        assert_eq!((left, side), ([10, -5], [7, 2]));

        let mut side = [3, -7];
        let mut right = [7, 2];
        restore_stereo(ChannelAssignment::RightSide, &mut side, &mut right);
        assert_eq!((side, right), ([10, -5], [7, 2]));

        let mut mid = [8, -2];
        let mut side = [3, -7];
        restore_stereo(ChannelAssignment::MidSide, &mut mid, &mut side);
        assert_eq!((mid, side), ([10, -5], [7, 2]));

        // Even side: left 6, right 2.
        let mut mid = [4];
        let mut side = [4];
        restore_stereo(ChannelAssignment::MidSide, &mut mid, &mut side);
        assert_eq!((mid, side), ([6], [2]));

        let mut a = [1, 2];
        let mut b = [3, 4];
        restore_stereo(ChannelAssignment::Independent(2), &mut a, &mut b);
        assert_eq!((a, b), ([1, 2], [3, 4]));
    }
}
