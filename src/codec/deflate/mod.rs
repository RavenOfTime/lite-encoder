//! DEFLATE (RFC 1951) in both directions, and the zlib wrapper around it
//! (RFC 1950), as PNG and some containers use them.
//!
//! [`inflate`] expands and never holds much more than the limit it is given,
//! whatever the data claims. [`deflate`] compresses, with three [`Effort`]s.

mod checksum;
mod codes;
mod compress;
mod inflate;
pub(crate) mod lengths;

pub use checksum::{adler32, crc32, Crc32};
pub use compress::{deflate, Effort};
pub use inflate::{inflate, Inflated};

use crate::{Error, Result};

/// Expand a zlib stream. More than `limit` bytes of output are an error, and
/// so is a wrong checksum. Bytes after the stream are ignored.
pub fn zlib_expand(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let Some((&[method, flags], rest)) = data.split_first_chunk::<2>() else {
        return Err(Error::Decode("the zlib data has no header".into()));
    };
    // RFC 1950, clause 2.2: method 8, a window of up to 32 KB, and the two
    // bytes together a multiple of 31.
    let is_sound = u16::from_be_bytes([method, flags]) % 31 == 0;
    if method & 0x0F != 8 || method >> 4 > 7 || !is_sound {
        return Err(Error::Decode("this is not zlib data".into()));
    }
    if flags & 0x20 != 0 {
        return Err(Error::Decode("the zlib data needs a dictionary".into()));
    }
    let Inflated { data: expanded, consumed } = inflate(rest, limit)?;
    let Some(stated) = rest[consumed..].first_chunk::<4>() else {
        return Err(Error::Decode("the zlib data has no checksum".into()));
    };
    if u32::from_be_bytes(*stated) != adler32(&expanded) {
        return Err(Error::Decode("the zlib data has a wrong checksum".into()));
    }
    Ok(expanded)
}

/// `data` as a zlib stream.
pub fn zlib_compress(data: &[u8], effort: Effort) -> Vec<u8> {
    // A 32 KB window, and how hard the compressor tried.
    let level: u16 = match effort {
        Effort::Fast => 0,
        Effort::Normal => 2,
        Effort::Slow => 3,
    };
    let header = 0x7800 | level << 6;
    let header = header + (31 - header % 31);
    let mut out = compress::BitWriter::after(Vec::with_capacity(data.len() / 2 + 16));
    out.bytes.extend_from_slice(&header.to_be_bytes());
    compress::deflate_into(data, effort, &mut out);
    let mut bytes = out.finish();
    bytes.extend_from_slice(&adler32(data).to_be_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(length: usize) -> Vec<u8> {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        (0..length).map(|_| next()).collect()
    }

    fn round_trip(data: &[u8]) {
        for effort in [Effort::Fast, Effort::Normal, Effort::Slow] {
            let packed = deflate(data, effort);
            let expanded = inflate(&packed, data.len()).unwrap();
            assert!(expanded.data == data, "{} bytes, {effort:?}", data.len());
            assert_eq!(expanded.consumed, packed.len());
            let wrapped = zlib_compress(data, effort);
            assert!(zlib_expand(&wrapped, data.len()).unwrap() == data);
        }
    }

    #[test]
    fn everything_comes_back() {
        round_trip(b"");
        round_trip(b"a");
        round_trip(b"abcabcabcabcabcabcabcabcabcabcabcab");
        for length in [65_534, 65_535, 65_536, 65_537, 200_000] {
            round_trip(&vec![0; length]);
            round_trip(&noise(length));
        }
        let text: Vec<u8> = (0..60_000u32).flat_map(|i| (i / 7).to_string().into_bytes()).collect();
        round_trip(&text);
        for period in 1..40 {
            round_trip(&noise(period).repeat(600 / period));
        }
    }
}
