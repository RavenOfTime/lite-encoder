//! Work on decoded sound between a decoder and an encoder.
//!
//! Every decoder has its own block type; here they all become one
//! [`AudioBuffer`], which knows its speakers ([`ChannelLayout`]), its sample
//! rate and the time of its first sample. From there:
//!
//! - [`Mixer`] turns one speaker layout into another;
//! - [`Resampler`] changes the sample rate;
//! - [`Chunker`] cuts the result into the block size an encoder wants, and
//!   gives every block its time;
//! - [`format`] reads and writes raw samples as integers or floats.
//!
//! None of them allocates once it has seen a few blocks, as long as the
//! caller keeps using the same output buffers.

mod buffer;
mod chunk;
pub mod format;
mod layout;
mod mix;
mod resample;

pub use buffer::{frames_to_time, AudioBuffer};
pub use chunk::{Chunker, Jump};
pub use layout::{ChannelLayout, Speaker};
pub use mix::Mixer;
pub use resample::{Resampler, MAX_CHANNELS, MAX_RATE, MIN_RATE};
