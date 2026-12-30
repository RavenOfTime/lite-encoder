//! FFV1, a codec that loses nothing, as RFC 9043 describes it. Archives keep
//! film and video in it, mostly in Matroska and AVI.
//!
//! [`decoder::Frontend`] reads versions 0, 1 and 3 with both coders, any
//! chroma, grey and RGB, and up to 16 bits a sample. [`encode::Ffv1Encoder`]
//! writes version 3 from 8-bit 4:2:0 pictures.

pub mod config;
mod crc;
pub mod decoder;
pub mod encode;
pub mod planar;
mod range;
mod rice;
mod slice;

pub use config::Config;
pub use decoder::Frontend;
pub use encode::{Ffv1Encoder, Settings};
pub use planar::{AnyPicture, Colours, Form, Layout, Planar};

/// Whether a packet has a key picture, which is the first thing it says.
pub fn is_key(packet: &[u8]) -> bool {
    !packet.is_empty() && range::RangeDecoder::new(packet).bit(&Default::default(), &mut 128)
}
