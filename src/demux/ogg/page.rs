//! Pages (RFC 3533, section 6): finding them, and checking that they are whole.

use bytes::Bytes;

use crate::demux::Source;
use crate::Error;

pub(crate) const MAGIC: &[u8; 4] = b"OggS";
/// A page up to its list of segment sizes.
pub(crate) const HEADER_LENGTH: usize = 27;
/// Where its checksum is, and where the count of its segments.
pub(crate) const CHECKSUM_AT: usize = 22;
const COUNT_AT: usize = 26;
/// The largest page: 255 segments of 255 bytes.
const LARGEST: usize = HEADER_LENGTH + 255 + 255 * 255;
/// How much is read at a time.
const PIECE: u64 = 128 * 1024;

/// The flags of a page: it starts in the middle of a packet, it is the first of
/// its stream, it is the last.
pub(crate) const CONTINUED: u8 = 1;
pub(crate) const FIRST: u8 = 2;
pub(crate) const LAST: u8 = 4;

/// One page, whose checksum was right.
pub(super) struct Page {
    pub(super) flags: u8,
    /// The end of the last packet that ends on this page. What it counts depends
    /// on the codec, which for sound is samples. `None` if no packet ends here.
    pub(super) granule: Option<i64>,
    pub(super) serial: u32,
    pub(super) sequence: u32,
    /// A packet takes as many segments as it needs. The last one has less than
    /// 255 bytes.
    sizes: Bytes,
    body: Bytes,
}

impl Page {
    pub(super) fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    /// The parts of packets on this page, and whether the packet ends there.
    pub(super) fn parts(&self) -> impl Iterator<Item = (Bytes, bool)> + '_ {
        let mut sizes = &self.sizes[..];
        let mut start = 0;
        std::iter::from_fn(move || {
            let end = sizes.iter().position(|&size| size < 255);
            let (part, rest) = sizes.split_at(end.map_or(sizes.len(), |end| end + 1));
            if part.is_empty() {
                return None;
            }
            sizes = rest;
            let length: usize = part.iter().copied().map(usize::from).sum();
            start += length;
            Some((self.body.slice(start - length..start), end.is_some()))
        })
    }
}

/// Reads one page after the other, and passes over everything between them.
pub(super) struct Pages {
    source: Source,
    position: u64,
    /// A piece of the source and where it starts.
    piece: Bytes,
    piece_start: u64,
}

impl Pages {
    pub(super) fn new(source: Source) -> Self {
        Pages { source, position: 0, piece: Bytes::new(), piece_start: 0 }
    }

    pub(super) fn next(&mut self) -> Result<Option<Page>, Error> {
        loop {
            let data = self.look()?;
            if data.len() < HEADER_LENGTH {
                return Ok(None);
            }
            if let Some((page, length)) = parse(&data) {
                self.position += length as u64;
                return Ok(Some(page));
            }
            // Damage, or something that is not Ogg. The next page may be inside
            // of what looked like one.
            let next = data[1..].windows(MAGIC.len()).position(|bytes| bytes == MAGIC);
            self.position += next.map_or(data.len() - MAGIC.len() + 1, |next| next + 1) as u64;
        }
    }

    /// What follows from the current position: one whole page at least, unless
    /// the source ends before.
    fn look(&mut self) -> Result<Bytes, Error> {
        let end = self.piece_start + self.piece.len() as u64;
        if self.position + LARGEST as u64 > end && end < self.source.len() || self.piece.is_empty() {
            self.piece = self.source.read_up_to(self.position, PIECE)?;
            self.piece_start = self.position;
        }
        let start = (self.position - self.piece_start).min(self.piece.len() as u64);
        Ok(self.piece.slice(start as usize..))
    }
}

/// The page that `data` starts with and its length, if it is a whole one.
fn parse(data: &Bytes) -> Option<(Page, usize)> {
    let header = data.first_chunk::<HEADER_LENGTH>()?;
    // Version 0 is the only one.
    if !header.starts_with(MAGIC) || header[4] != 0 {
        return None;
    }
    let body = HEADER_LENGTH + usize::from(header[COUNT_AT]);
    let sizes = data.get(HEADER_LENGTH..body)?;
    let end = body + sizes.iter().copied().map(usize::from).sum::<usize>();
    let page = data.get(..end)?;
    let word = |at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]);
    if checksum(page) != word(CHECKSUM_AT) {
        return None;
    }
    let granule = (u64::from(word(6)) | u64::from(word(10)) << 32) as i64;
    let page = Page {
        flags: header[5],
        // -1 says so, and other negative numbers mean nothing.
        granule: (granule >= 0).then_some(granule),
        serial: word(14),
        sequence: word(18),
        sizes: data.slice(HEADER_LENGTH..body),
        body: data.slice(body..end),
    };
    Some((page, end))
}

/// The CRC-32 with polynomial 0x04c11db7, highest bit first, that starts at 0.
/// The checksum's own bytes count as 0.
pub(crate) fn checksum(page: &[u8]) -> u32 {
    let (before, after) = page.split_at(page.len().min(CHECKSUM_AT));
    let after = after.get(4..).unwrap_or_default();
    [before, &[0; 4], after].iter().fold(0, |state, bytes| add_to_checksum(state, bytes))
}

fn add_to_checksum(mut state: u32, bytes: &[u8]) -> u32 {
    let (blocks, rest) = bytes.as_chunks::<4>();
    for block in blocks {
        let [a, b, c, d] = (state ^ u32::from_be_bytes(*block)).to_be_bytes().map(usize::from);
        state = TABLES[3][a] ^ TABLES[2][b] ^ TABLES[1][c] ^ TABLES[0][d];
    }
    for byte in rest {
        state = state << 8 ^ TABLES[0][usize::from((state >> 24) as u8 ^ byte)];
    }
    state
}

/// What a byte does to the checksum, with 0 to 3 bytes after it.
static TABLES: [[u32; 256]; 4] = {
    let mut tables = [[0; 256]; 4];
    let mut byte = 0;
    while byte < 256 {
        let mut state = (byte as u32) << 24;
        let mut bits = 0;
        while bits < 4 * 8 {
            state = if state >> 31 == 1 { state << 1 ^ 0x04c1_1db7 } else { state << 1 };
            bits += 1;
            if bits % 8 == 0 {
                tables[bits / 8 - 1][byte] = state;
            }
        }
        byte += 1;
    }
    tables
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checksum_is_the_one_of_a_plain_loop() {
        let plain = |bytes: &[u8]| {
            bytes.iter().fold(0u32, |state, &byte| {
                (0..8).fold(state ^ u32::from(byte) << 24, |state, _| {
                    state << 1 ^ if state >> 31 == 1 { 0x04c1_1db7 } else { 0 }
                })
            })
        };
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i * i / 7) as u8).collect();
        for length in [0, 1, 3, 4, 5, 100, 999] {
            assert_eq!(add_to_checksum(0, &bytes[..length]), plain(&bytes[..length]), "{length}");
        }
        let mut page = bytes.clone();
        page[CHECKSUM_AT..][..4].fill(0);
        assert_eq!(checksum(&bytes), plain(&page));
    }
}
