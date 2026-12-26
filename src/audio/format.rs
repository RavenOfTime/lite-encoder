//! Raw samples as bytes: integers of 8 to 32 bits and floats of 32 and 64,
//! in either byte order.
//!
//! An integer format's full scale, such as 32768 for 16 bits, is 1.0. Its
//! highest value is one step below that, so 1.0 itself is clipped.

use crate::{Error, Result};

/// How a sample is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SampleFormat {
    /// Unsigned, with silence at 128.
    U8,
    S16,
    /// Three bytes.
    S24,
    S32,
    F32,
    F64,
}

impl SampleFormat {
    pub const ALL: [SampleFormat; 6] = [
        SampleFormat::U8,
        SampleFormat::S16,
        SampleFormat::S24,
        SampleFormat::S32,
        SampleFormat::F32,
        SampleFormat::F64,
    ];

    /// Bytes in a sample.
    pub fn bytes(self) -> usize {
        match self {
            SampleFormat::U8 => 1,
            SampleFormat::S16 => 2,
            SampleFormat::S24 => 3,
            SampleFormat::S32 | SampleFormat::F32 => 4,
            SampleFormat::F64 => 8,
        }
    }

    /// Whether samples are floats rather than integers.
    pub fn is_float(self) -> bool {
        matches!(self, SampleFormat::F32 | SampleFormat::F64)
    }
}

/// Which end of a sample comes first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    Little,
    Big,
}

/// 0 for a sample that is not a number.
fn number(sample: f64) -> f64 {
    if sample.is_nan() {
        0.0
    } else {
        sample
    }
}

/// Append every `N` bytes of `bytes`, turned into a sample by `convert`,
/// which gets them in little-endian order.
fn read_each<const N: usize>(
    bytes: &[u8],
    order: ByteOrder,
    output: &mut Vec<f32>,
    convert: impl Fn([u8; N]) -> f64,
) {
    output.extend(bytes.as_chunks::<N>().0.iter().map(|&(mut sample)| {
        if order == ByteOrder::Big {
            sample.reverse();
        }
        number(convert(sample)) as f32
    }));
}

/// Read samples and append them to `output`. NaN is read as 0. What doesn't
/// fit in 24 bits of precision is rounded.
pub fn read(
    bytes: &[u8],
    format: SampleFormat,
    order: ByteOrder,
    output: &mut Vec<f32>,
) -> Result<()> {
    if !bytes.len().is_multiple_of(format.bytes()) {
        return Err(Error::Spec(format!(
            "{} bytes do not divide into samples of {}",
            bytes.len(),
            format.bytes()
        )));
    }
    match format {
        SampleFormat::U8 => read_each(bytes, order, output, |[b]| (f64::from(b) - 128.0) / 128.0),
        SampleFormat::S16 => read_each(bytes, order, output, |b| {
            f64::from(i16::from_le_bytes(b)) / 32768.0
        }),
        SampleFormat::S24 => read_each(bytes, order, output, |[a, b, c]| {
            // In the upper three bytes, so that the sign is where i32 has it.
            f64::from(i32::from_le_bytes([0, a, b, c])) / 2_147_483_648.0
        }),
        SampleFormat::S32 => read_each(bytes, order, output, |b| {
            f64::from(i32::from_le_bytes(b)) / 2_147_483_648.0
        }),
        SampleFormat::F32 => read_each(bytes, order, output, |b| f64::from(f32::from_le_bytes(b))),
        SampleFormat::F64 => read_each(bytes, order, output, f64::from_le_bytes),
    }
    Ok(())
}

/// Noise added before rounding to integers. It turns the rounding error,
/// which follows the sound and can be heard as distortion, into a steady
/// hiss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dither {
    None,
    /// The sum of two evenly spread random numbers: at most one step up or
    /// down, and small values more often than large ones. The same seed
    /// always gives the same noise.
    Triangular { seed: u64 },
}

/// Turns samples into integers: rounded to the nearest one, to the even one
/// if two are equally near, and clipped to what the integer can hold.
#[derive(Debug, Clone)]
pub struct Quantizer {
    bits: u32,
    /// The value of full scale.
    scale: f64,
    /// The state of the random number generator, when there is dither.
    noise: Option<u64>,
}

impl Quantizer {
    /// For signed integers of `bits` bits, 1 to 32. Dither only applies up
    /// to 24 bits: `f32` has no more precision than that.
    pub fn new(bits: u32, dither: Dither) -> Result<Self> {
        if !(1..=32).contains(&bits) {
            return Err(Error::Spec(format!("cannot make samples of {bits} bits")));
        }
        Ok(Quantizer::with_bits(bits, dither))
    }

    fn with_bits(bits: u32, dither: Dither) -> Self {
        Quantizer {
            bits,
            scale: (1u64 << (bits - 1)) as f64,
            noise: match dither {
                Dither::Triangular { seed } if bits <= 24 => Some(seed),
                _ => None,
            },
        }
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The integer for one sample. NaN counts as 0.
    pub fn quantize(&mut self, sample: f32) -> i32 {
        let mut value = number(f64::from(sample)) * self.scale;
        if let Some(state) = &mut self.noise {
            value += triangular(state);
        }
        value.round_ties_even().clamp(-self.scale, self.scale - 1.0) as i32
    }
}

/// The next number between -1 and 1, near 0 more often than far from it.
fn triangular(state: &mut u64) -> f64 {
    // SplitMix64, by Sebastiano Vigna, in the public domain.
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    // The difference of two even spreads has the same shape as their sum,
    // and 0 in the middle.
    let (high, low) = ((z >> 32) as u32, z as u32);
    (f64::from(high) - f64::from(low)) / 4_294_967_296.0
}

/// Writes samples as bytes.
#[derive(Debug, Clone)]
pub struct SampleWriter {
    format: SampleFormat,
    order: ByteOrder,
    quantizer: Quantizer,
}

impl SampleWriter {
    /// Dither applies to the formats of 8, 16 and 24 bits.
    pub fn new(format: SampleFormat, order: ByteOrder, dither: Dither) -> Self {
        SampleWriter {
            format,
            order,
            // Floats don't use it.
            quantizer: Quantizer::with_bits(format.bytes().min(4) as u32 * 8, dither),
        }
    }

    /// Append `samples` to `output`. Integers are rounded and clipped, and
    /// NaN becomes 0. Floats stay as they are, but for NaN.
    pub fn write(&mut self, samples: &[f32], output: &mut Vec<u8>) {
        output.reserve(samples.len() * self.format.bytes());
        let order = self.order;
        let quantizer = &mut self.quantizer;
        match self.format {
            SampleFormat::U8 => {
                write_each(samples, order, output, |s| [(quantizer.quantize(s) + 128) as u8]);
            }
            SampleFormat::S16 => write_each(samples, order, output, |s| {
                (quantizer.quantize(s) as i16).to_le_bytes()
            }),
            SampleFormat::S24 => write_each(samples, order, output, |s| {
                let [a, b, c, _] = quantizer.quantize(s).to_le_bytes();
                [a, b, c]
            }),
            SampleFormat::S32 => write_each(samples, order, output, |s| {
                quantizer.quantize(s).to_le_bytes()
            }),
            SampleFormat::F32 => write_each(samples, order, output, |s| {
                (number(f64::from(s)) as f32).to_le_bytes()
            }),
            SampleFormat::F64 => {
                write_each(samples, order, output, |s| number(f64::from(s)).to_le_bytes());
            }
        }
    }
}

/// Append every sample as the bytes `convert` gives, in little-endian order.
fn write_each<const N: usize>(
    samples: &[f32],
    order: ByteOrder,
    output: &mut Vec<u8>,
    mut convert: impl FnMut(f32) -> [u8; N],
) {
    for &sample in samples {
        let mut bytes = convert(sample);
        if order == ByteOrder::Big {
            bytes.reverse();
        }
        output.extend_from_slice(&bytes);
    }
}
