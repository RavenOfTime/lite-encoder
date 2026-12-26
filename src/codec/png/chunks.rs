//! The chunks a PNG file consists of (clause 5.3): a length, four letters, the
//! data, and a CRC-32 over the letters and the data.

use super::super::deflate::{crc32, Crc32};
use super::SIGNATURE;
use crate::{Error, Result};

/// The largest number clause 7.1 allows.
const MAX_NUMBER: u32 = (1 << 31) - 1;

pub(super) struct Chunk<'a> {
    pub kind: [u8; 4],
    pub data: &'a [u8],
}

impl Chunk<'_> {
    /// Its four letters, for messages.
    pub fn name(&self) -> String {
        String::from_utf8_lossy(&self.kind).into_owned()
    }
}

/// Whether a decoder must understand a chunk (clause 5.4).
pub(super) fn is_critical(kind: [u8; 4]) -> bool {
    kind[0].is_ascii_uppercase()
}

/// Reads the chunks of a file in turn.
#[derive(Clone)]
pub(super) struct ChunkReader<'a> {
    data: &'a [u8],
}

impl<'a> ChunkReader<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self> {
        match data.strip_prefix(&SIGNATURE) {
            Some(data) => Ok(ChunkReader { data }),
            None => Err(Error::Decode("this is not a PNG file".into())),
        }
    }

    /// The next chunk with a correct CRC, or `None` at the end of the file. A
    /// wrong CRC is an error in a chunk that is needed for the pictures, and
    /// any other chunk with one is skipped (clause 13.2).
    pub fn next(&mut self) -> Result<Option<Chunk<'a>>> {
        loop {
            if self.data.is_empty() {
                return Ok(None);
            }
            let truncated = || Error::Decode("the PNG file ends inside a chunk".into());
            let (length, rest) = self.data.split_first_chunk::<4>().ok_or_else(truncated)?;
            let (&kind, rest) = rest.split_first_chunk::<4>().ok_or_else(truncated)?;
            let length = u32::from_be_bytes(*length);
            if length > MAX_NUMBER || !kind.iter().all(u8::is_ascii_alphabetic) {
                return Err(Error::Decode("a PNG chunk has no sound header".into()));
            }
            let (data, rest) = rest.split_at_checked(length as usize).ok_or_else(truncated)?;
            let (&stated, rest) = rest.split_first_chunk::<4>().ok_or_else(truncated)?;
            self.data = rest;

            let mut crc = Crc32::default();
            crc.update(&kind);
            crc.update(data);
            let chunk = Chunk { kind, data };
            if crc.finish() == u32::from_be_bytes(stated) {
                return Ok(Some(chunk));
            }
            if is_critical(kind) || matches!(&kind, b"acTL" | b"fcTL" | b"fdAT") {
                return Err(Error::Decode(format!("a {} chunk is damaged", chunk.name())));
            }
        }
    }
}

/// Append a chunk to a file.
pub(super) fn write_chunk(file: &mut Vec<u8>, kind: &[u8; 4], parts: &[&[u8]]) {
    let length: usize = parts.iter().map(|part| part.len()).sum();
    debug_assert!(length <= MAX_NUMBER as usize);
    file.extend_from_slice(&(length as u32).to_be_bytes());
    let start = file.len();
    file.extend_from_slice(kind);
    for part in parts {
        file.extend_from_slice(part);
    }
    let crc = crc32(&file[start..]);
    file.extend_from_slice(&crc.to_be_bytes());
}
