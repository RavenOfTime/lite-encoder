//! What was done to the frames of a track to make them smaller
//! (`ContentEncodings`). Older mkvmerge versions left out the bytes that all
//! frames start with unless told not to.

use bytes::Bytes;

use super::{read_child, read_uint};
use crate::codec::deflate::zlib_expand;
use crate::codec::prores;
use crate::demux::samples::Change;
use crate::Error;

const CONTENT_ENCODING: u32 = 0x6240;
const SCOPE: u32 = 0x5032;
const TYPE: u32 = 0x5033;
const COMPRESSION: u32 = 0x5034;
const ALGORITHM: u32 = 0x4254;
const SETTINGS: u32 = 0x4255;

/// More than any frame has.
const LIMIT: usize = 1 << 28;

/// How to get a track's frames back.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Packing {
    /// All frames start with these bytes, which are left out.
    Start(Bytes),
    Zlib,
    /// Raw samples of so many bytes, with the highest one first.
    HighestFirst(usize),
    /// Frames of ProRes, which Matroska keeps without their size and the name
    /// behind it, and what else was done to them.
    ProRes(Option<Box<Packing>>),
}

/// What a `ContentEncodings` element says: how frames are packed, and whether
/// the codec's own data is packed as well.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Packed {
    pub(super) frames: Option<Packing>,
    pub(super) private: Option<Packing>,
}

impl Packed {
    /// `Err` with what it is for a track that can't be unpacked.
    pub(super) fn read(body: &[u8]) -> Result<Result<Self, &'static str>, Error> {
        let mut packed = Packed::default();
        let mut pos = 0;
        while pos < body.len() {
            let (eid, child, next) = read_child(body, pos, body.len(), "ContentEncodings")?;
            pos = next;
            if eid != CONTENT_ENCODING {
                continue;
            }
            let (scope, packing) = match read_encoding(child)? {
                Ok(encoding) => encoding,
                Err(reason) => return Ok(Err(reason)),
            };
            for (bit, slot) in [(1, &mut packed.frames), (2, &mut packed.private)] {
                if scope & bit != 0 && slot.replace(packing.clone()).is_some() {
                    return Ok(Err("packed twice"));
                }
            }
        }
        Ok(Ok(packed))
    }
}

fn read_encoding(body: &[u8]) -> Result<Result<(u64, Packing), &'static str>, Error> {
    let mut scope = 1;
    let mut algorithm = 0;
    let mut settings = Bytes::new();
    let mut pos = 0;
    while pos < body.len() {
        let (eid, child, next) = read_child(body, pos, body.len(), "ContentEncoding")?;
        pos = next;
        match eid {
            SCOPE => scope = read_uint(child),
            TYPE if read_uint(child) != 0 => return Ok(Err("encrypted")),
            COMPRESSION => {
                let mut pos = 0;
                while pos < child.len() {
                    let (eid, value, next) =
                        read_child(child, pos, child.len(), "ContentCompression")?;
                    pos = next;
                    match eid {
                        ALGORITHM => algorithm = read_uint(value),
                        SETTINGS => settings = Bytes::copy_from_slice(value),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(match algorithm {
        0 => Ok((scope, Packing::Zlib)),
        3 => Ok((scope, Packing::Start(settings))),
        1 => Err("compressed with bzip2"),
        _ => Err("compressed with LZO"),
    })
}

impl Packing {
    pub(super) fn unpack(&self, data: &[u8]) -> Result<Bytes, Error> {
        Ok(match self {
            Packing::Start(start) => [start, data].concat(),
            Packing::Zlib => zlib_expand(data, LIMIT)?,
            &Packing::HighestFirst(bytes) => {
                let mut data = data.to_vec();
                Change::Reverse(bytes).apply(&mut data);
                data
            }
            Packing::ProRes(other) => {
                let data = match other {
                    Some(other) => other.unpack(data)?,
                    None => Bytes::copy_from_slice(data),
                };
                prores::with_size(&data)
            }
        }
        .into())
    }
}
