//! Vorbis: the sound of `.ogg` files and of older WebM files.
//!
//! Written from the "Vorbis I specification" of the Xiph.Org Foundation.
//! [`VorbisDecoder`] decodes all of it, for up to 8 channels. [`encoder`] has an
//! encoder of our own.
//!
//! # Channels
//!
//! In the order of [`crate::audio::ChannelLayout`], which is not the one inside
//! the packets: FL FR FC for three, FL FR BL BR for four, FL FR FC BL BR for
//! five, FL FR FC LFE BL BR for six, FL FR FC LFE BC SL SR for seven and
//! FL FR FC LFE BL BR SL SR for eight.
//!
//! # Lengths
//!
//! A packet has one block, and each block overlaps its neighbours, so a packet
//! finishes the sound from the middle of the block before to the middle of its
//! own. The first packet of a stream has nothing before it. Players that write
//! the length of every packet down (Matroska's do) count half of its block for
//! it, as if one of the same size had been there. So does this crate:
//! [`VorbisDecoder`] gives that many silent samples, and readers have the track
//! audible from behind them, as they do for the start of an Opus stream.

mod bits;
mod codebook;
mod decoder;
pub mod encoder;
mod floor;
mod headers;
pub(crate) mod mdct;
mod residue;
mod tables;

pub use decoder::VorbisDecoder;
pub(crate) use headers::is_header;
pub use headers::{join_headers, split_headers, Blocks, Info};

use std::time::Duration;

use crate::audio::SampleClock;
use crate::Error;

/// How many samples a track's first packet stands for: `length`, which is what
/// [`VorbisDecoder`] gives for it, or less if the second one comes sooner. That is
/// so where a stream was cut, and some programs that write Matroska give both the
/// same time. `clock` starts with the first packet.
pub fn lead_in(clock: &SampleClock, length: u64, second: Duration) -> u64 {
    let between = u64::try_from(clock.sample_at(second)).unwrap_or(0);
    // Matroska's times are whole milliseconds.
    let rounding = clock.sample_at(clock.time(0).saturating_add(Duration::from_millis(1)));
    if between.saturating_add_signed(rounding) < length { between } else { length }
}

fn damaged(what: &str) -> Error {
    Error::Decode(format!("Vorbis {what}"))
}
