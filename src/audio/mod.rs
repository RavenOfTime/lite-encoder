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
//! - [`Denoiser`] and [`AlikeMean`] take noise away, [`Repairer`] clicks and
//!   clipping, [`Deesser`] what hisses, and [`Gate`] what is too quiet;
//! - [`FactFinder`] and [`SpectrumMeter`] say what there is to know about samples,
//!   [`ReplayGain`] how loud music has to be played, and [`NoiseMaker`] makes noise;
//! - [`Emphasis`], [`Convolver`], [`Cascade`] and [`Crossover`] are filters for a
//!   curve, for an answer of any length, for any order, and for bands;
//! - [`format`] reads and writes raw samples as integers or floats.
//!
//! None of them allocates once it has seen a few blocks, as long as the
//! caller keeps using the same output buffers.

mod alike;
mod biquad;
mod buffer;
mod chunk;
mod clock;
mod convolve;
mod deess;
mod denoise;
mod dialogue;
mod dynamics;
mod emphasis;
mod equalize;
mod facts;
pub mod format;
mod fourier;
mod layout;
mod loudness;
mod mix;
mod noise;
mod packet;
mod pieces;
mod recursive;
mod repair;
mod replay;
mod resample;
mod silence;
mod spectral;
mod tempo;

pub use alike::{Alike, AlikeMean};
pub use biquad::{Biquad, Response, Width};
pub use buffer::{frames_to_time, AudioBuffer};
pub use chunk::{Chunker, Jump};
pub use clock::{SampleClock, Step, MAX_JITTER};
pub use convolve::{Convolver, LONGEST_ANSWER};
pub use deess::{Deesser, Deessing};
pub use denoise::{Denoiser, Denoising, NoiseLink, NoiseProfile, NOISE_BANDS};
pub use dialogue::{Dialogue, Middle};
pub use dynamics::{
    Compression, Compressor, Gate, Gating, Heard, Leveller, Levelling, Limiter,
};
pub use emphasis::{Curve, Emphasis};
pub use equalize::{band_answer, curve_answer, Taper, BANDS, BAND_DELAY};
pub use facts::{FactFinder, Facts, Stored};
pub use layout::{ChannelLayout, Speaker};
pub use loudness::{Loudness, Measured, Moment, Normalizer, Target};
pub use mix::Mixer;
pub use noise::{NoiseColour, NoiseMaker};
pub(crate) use packet::hear_aac;
pub use packet::{decoded_rate, packet_frames, PacketCounter};
pub use recursive::{butterworth, steep_band, Cascade, Crossover, Section, Shape, Side};
pub use repair::{Fault, Repair, Repairer};
pub use replay::ReplayGain;
pub use resample::{Resampler, MAX_CHANNELS, MAX_RATE, MIN_RATE};
pub use silence::{Cuts, Detection, Quiet, SilenceCutter};
pub use spectral::{SpectrumFacts, SpectrumMeter};
pub use tempo::Tempo;
