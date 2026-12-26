//! An Opus decoder: RFC 6716 with the corrections of RFC 8251, and the setup
//! data and channel layouts of RFC 7845. All of it: the SILK layer for speech,
//! the CELT layer for music, both together, and several streams in a packet for
//! surround sound.
//!
//! The output is float samples at 48 kHz, whatever the encoder was given, with
//! the output gain applied. Its channels are in this crate's order: mono; FL FR;
//! FL FR FC; FL FR BL BR; FL FR FC BL BR; FL FR FC LFE BL BR;
//! FL FR FC LFE BC SL SR; FL FR FC LFE BL BR SL SR. That is the order
//! [`AacDecoder`](crate::codec::aac::AacDecoder) has for 3, 5, 6 and 8 channels.
//! Channels that the setup data gives no meaning (mapping family 255) stay in
//! the order they come in.
//!
//! The tables, and the integer steps that the result depends on, come from the
//! source code in the RFC, whose copyright notice and licence are in `NOTICE`
//! next to this file.

mod celt;
mod decoder;
pub mod encoder;
mod head;
mod packet;
mod range;
mod silk;
mod stream;

pub use decoder::{AudioBlock, OpusDecoder};
pub use head::OpusHead;

use crate::Error;

fn damaged(what: &str) -> Error {
    Error::Decode(format!("Opus {what}"))
}
