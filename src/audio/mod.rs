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
//! - [`SampleClock`] finds gaps and overlaps between packets, and
//!   [`packet_frames`] how long a packet is;
//! - [`Biquad`] makes some frequencies louder, and [`Tempo`] all of it faster;
//! - [`Loudness`] measures how loud it is to people, [`Normalizer`] and
//!   [`Leveller`] make it as loud as it should be, [`Compressor`] and
//!   [`Limiter`] take care of what is too loud, and [`SilenceCutter`] of pauses;
//! - [`format`] reads and writes raw samples as integers or floats.
//!
//! None of them allocates once it has seen a few blocks, as long as the
//! caller keeps using the same output buffers.

mod biquad;
mod buffer;
mod chunk;
mod clock;
mod dynamics;
pub mod format;
mod layout;
mod loudness;
mod mix;
mod packet;
mod resample;
mod silence;
mod tempo;

pub use biquad::{Biquad, Response, Width};
pub use buffer::{frames_to_time, AudioBuffer};
pub use chunk::{Chunker, Jump};
pub use clock::{SampleClock, Step, MAX_JITTER};
pub use dynamics::{Compression, Compressor, Leveller, Levelling, Limiter};
pub use layout::{ChannelLayout, Speaker};
pub use loudness::{Loudness, Measured, Normalizer, Target};
pub use mix::Mixer;
pub use packet::{decoded_rate, packet_frames, PacketCounter};
pub use resample::{Resampler, MAX_CHANNELS, MAX_RATE, MIN_RATE};
pub use silence::{Cuts, Detection, Quiet, SilenceCutter};
pub use tempo::Tempo;
