//! The one type all decoded sound is carried in, and how to get there from
//! what each decoder gives.

use std::time::Duration;

use super::format::Quantizer;
use super::ChannelLayout;
use crate::avx2::{self, Kernel};
use crate::codec::aac;
use crate::codec::flac::PcmBlock;
use crate::demux::wav::{FloatBlock, WavBlock};
use crate::{Error, Result};

/// A stretch of sound.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    /// Interleaved: one sample of every channel, then the next of every
    /// channel. Full scale is ±1.0, and louder samples are allowed.
    pub samples: Vec<f32>,
    /// The speaker of each channel.
    pub layout: ChannelLayout,
    pub sample_rate: u32,
    /// The time of the first sample.
    pub pts: Duration,
}

/// How long `frames` samples per channel last at `sample_rate`, to the
/// nearest nanosecond. A rate of 0 gives no time at all.
pub fn frames_to_time(frames: u64, sample_rate: u32) -> Duration {
    if sample_rate == 0 {
        return Duration::ZERO;
    }
    let rate = u64::from(sample_rate);
    let nanos = ((frames % rate) * 1_000_000_000 + rate / 2) / rate;
    Duration::from_secs(frames / rate).saturating_add(Duration::from_nanos(nanos))
}

fn no_layout(channels: u16) -> Error {
    Error::Spec(format!("no speaker layout is known for {channels} channels"))
}

impl AudioBuffer {
    /// A buffer without samples, to be filled.
    pub fn empty(layout: ChannelLayout, sample_rate: u32) -> Self {
        AudioBuffer {
            samples: Vec::new(),
            layout,
            sample_rate,
            pts: Duration::ZERO,
        }
    }

    /// From one list of samples per channel, as the MP3 and Opus decoders
    /// give them.
    pub fn from_planes(
        planes: &[Vec<f32>],
        layout: ChannelLayout,
        sample_rate: u32,
        pts: Duration,
    ) -> Result<Self> {
        let frames = planes.first().map_or(0, Vec::len);
        if planes.len() != layout.channels() || planes.iter().any(|p| p.len() != frames) {
            return Err(Error::Spec(format!(
                "{} takes {} channels of the same length",
                layout.name(),
                layout.channels()
            )));
        }
        let mut samples = Vec::with_capacity(frames * planes.len());
        for n in 0..frames {
            samples.extend(planes.iter().map(|plane| plane[n]));
        }
        Ok(AudioBuffer {
            samples,
            layout,
            sample_rate,
            pts,
        })
    }

    /// The same sound, starting at `pts`.
    pub fn at(mut self, pts: Duration) -> Self {
        self.pts = pts;
        self
    }

    /// Samples per channel.
    pub fn frames(&self) -> usize {
        self.samples.len() / self.layout.channels()
    }

    pub fn duration(&self) -> Duration {
        frames_to_time(self.frames() as u64, self.sample_rate)
    }

    /// The samples as integers, which is what the FLAC encoder and the WAV
    /// writer take.
    pub fn to_pcm(&self, quantizer: &mut Quantizer) -> PcmBlock {
        PcmBlock {
            samples: {
                let mut samples = Vec::with_capacity(self.samples.len());
                quantizer.quantize_all(&self.samples, &mut samples);
                samples
            },
            channels: self.layout.channels() as u16,
            sample_rate: self.sample_rate,
            bits_per_sample: quantizer.bits() as u8,
        }
    }
}

// The decoders' blocks don't say when they start or which speakers they are
// for. The conversions below start at time 0 (`AudioBuffer::at` moves them) and
// assume the usual layout for the number of channels.

impl TryFrom<aac::AudioBlock> for AudioBuffer {
    type Error = Error;

    /// AAC's own layouts: four channels are 4.0, not quad. No standard AAC
    /// channel configuration has seven, so those are refused.
    fn try_from(block: aac::AudioBlock) -> Result<Self> {
        let layout = match block.channels {
            4 => Some(ChannelLayout::Surround40),
            7 => None,
            n => ChannelLayout::for_channels(n),
        }
        .ok_or_else(|| no_layout(block.channels))?;
        Ok(AudioBuffer {
            samples: block.samples,
            layout,
            sample_rate: block.sample_rate,
            pts: Duration::ZERO,
        })
    }
}

/// From the FLAC decoder, or from a WAV file with integer samples.
impl TryFrom<&PcmBlock> for AudioBuffer {
    type Error = Error;

    fn try_from(block: &PcmBlock) -> Result<Self> {
        let layout =
            ChannelLayout::for_channels(block.channels).ok_or_else(|| no_layout(block.channels))?;
        let bits = block.bits_per_sample;
        if !(1..=32).contains(&bits) {
            return Err(Error::Spec(format!("samples of {bits} bits are not supported")));
        }
        let full_scale = (1u64 << (bits - 1)) as f64;
        Ok(AudioBuffer {
            samples: {
                let mut samples = vec![0.0; block.samples.len()];
                avx2::run(Scale { from: &block.samples, full_scale, to: &mut samples });
                samples
            },
            layout,
            sample_rate: block.sample_rate,
            pts: Duration::ZERO,
        })
    }
}

struct Scale<'a> {
    from: &'a [i32],
    full_scale: f64,
    to: &'a mut [f32],
}

impl Kernel for Scale<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        // A power of two, and so the same as dividing.
        let part = 1.0 / self.full_scale;
        for (to, &sample) in self.to.iter_mut().zip(self.from) {
            *to = (f64::from(sample) * part) as f32;
        }
    }
}

/// From a WAV file with float samples.
impl TryFrom<&FloatBlock> for AudioBuffer {
    type Error = Error;

    fn try_from(block: &FloatBlock) -> Result<Self> {
        let layout =
            ChannelLayout::for_channels(block.channels).ok_or_else(|| no_layout(block.channels))?;
        Ok(AudioBuffer {
            samples: block.samples.iter().map(|&s| s as f32).collect(),
            layout,
            sample_rate: block.sample_rate,
            pts: Duration::ZERO,
        })
    }
}

impl TryFrom<&WavBlock> for AudioBuffer {
    type Error = Error;

    fn try_from(block: &WavBlock) -> Result<Self> {
        match block {
            WavBlock::Int(block) => block.try_into(),
            WavBlock::Float(block) => block.try_into(),
        }
    }
}
