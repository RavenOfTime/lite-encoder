//! ProRes, the codec that cameras and cutting programs exchange pictures in, as
//! SMPTE RDD 36 describes it.
//!
//! [`decoder::Frontend`] reads all six kinds of it. [`encode::ProResEncoder`] writes
//! the four with 4:2:2.

mod codes;
pub mod decoder;
pub mod encode;
mod forward;
pub mod header;
mod picture;
mod transform;

pub use decoder::Frontend;
pub use encode::{ProResEncoder, Profile, Settings};

use bytes::Bytes;

/// What QuickTime calls the kinds, which is what other files call them too: 422
/// Proxy, 422 LT, 422, 422 HQ, 4444 and 4444 XQ.
pub const NAMES: [[u8; 4]; 6] = [*b"apco", *b"apcs", *b"apcn", *b"apch", *b"ap4h", *b"ap4x"];

pub fn is_name(name: &[u8]) -> bool {
    self::name(name).is_some()
}

/// The one of [`NAMES`] that these letters are.
pub fn name(letters: &[u8]) -> Option<&'static [u8; 4]> {
    NAMES.iter().find(|name| name[..] == *letters)
}

/// What stands behind the size of each frame.
const MARK: &[u8; 4] = b"icpf";

/// A frame as Matroska has it, without its size and the mark.
pub fn without_size(frame: &Bytes) -> Bytes {
    if frame.get(4..8) == Some(MARK) { frame.slice(8..) } else { frame.clone() }
}

/// A frame from a Matroska file with its size and the mark, unless it has them.
pub fn with_size(frame: &[u8]) -> Vec<u8> {
    if frame.get(4..8) == Some(MARK) {
        return frame.to_vec();
    }
    let size = (frame.len() + 8) as u32;
    [&size.to_be_bytes(), &MARK[..], frame].concat()
}
