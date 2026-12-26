//! FLAC (RFC 9639): native `.flac` streams, decoded and encoded.
//!
//! The parts follow the format's own layers:
//!
//! - [`metadata`]: the `fLaC` marker, metadata block headers and STREAMINFO;
//! - [`frame`]: frame headers, with their coded frame or sample number;
//! - [`subframe`]: CONSTANT, VERBATIM, FIXED and LPC subframes;
//! - [`residual`]: Rice-coded residual partitions;
//! - [`decoder`]: [`FlacReader`], which walks the frames and checks CRCs and
//!   the stream MD5;
//! - [`encoder`] and [`lpc`]: [`FlacEncoder`] and its predictor analysis;
//! - [`bits`], [`crc`] and [`md5`]: the bit reader and writer and the
//!   checksums the format uses.
//!
//! Samples move in and out as [`PcmBlock`]s, which the WAV reader and writer
//! (`demux::wav`, `mux::wav`) share.

pub mod bits;
pub mod crc;
pub mod decoder;
pub mod encoder;
pub mod frame;
pub mod lpc;
pub mod md5;
pub mod metadata;
pub mod residual;
pub mod subframe;

pub use decoder::FlacReader;
pub use encoder::{FlacEncoder, FrameEncoder};
pub use metadata::StreamInfo;

/// Interleaved integer PCM samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcmBlock {
    /// Interleaved; each value is the sample as coded, sign-extended (a
    /// 16-bit sample is -32768..=32767), not shifted.
    pub samples: Vec<i32>,
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u8,
}

impl PcmBlock {
    /// Samples per channel in this block.
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / usize::from(self.channels)
        }
    }
}

/// The smallest and largest value a signed sample of `bits` bits can hold.
pub(crate) fn sample_range(bits: u32) -> (i64, i64) {
    let half = 1i64 << (bits.clamp(1, 63) - 1);
    (-half, half - 1)
}
