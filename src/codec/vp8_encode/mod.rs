//! VP8 encoder, for key frames: the pictures of lossy WebP files.
//!
//! Written from RFC 6386, whose section numbers are used in this module. What has to
//! give the same result as in a decoder is that of [`vp8`](super::vp8): the tables
//! and the prediction. The parts, in the order a picture goes through them:
//!
//! - [`segments`]: finer steps for flat areas than for those with much detail;
//! - [`rows`]: the rows of macroblocks, several at the same time;
//! - [`macroblock`]: how each is predicted, with [`guesses`] for its 4x4 blocks;
//! - [`blocks`]: the transforms, and the coefficients that are worth their bits;
//! - [`tokens`]: what those cost, and the probabilities that suit them;
//! - [`bits`]: the boolean encoder.

mod bits;
mod blocks;
mod filter;
mod group;
mod guesses;
mod inter;
mod interp;
mod job;
mod macroblock;
mod places;
mod rate;
mod rows;
mod search;
mod segments;
mod syntax;
#[cfg(test)]
mod tests;
mod tokens;
mod tries;
mod vectors;
mod video;
mod zones;

use bits::BoolWriter;
use macroblock::{block_mode_path, chroma_mode_path, whole_mode_path, IntraPrices, Quantizer, Tries};
pub use rows::Source;
use rows::{Job, Row};
use segments::Segments;
use tokens::{Counts, Probabilities, TokenPrices};

pub use super::deflate::Effort;
pub use video::{Limit, RateControl, Statistics, Vp8Encoder, Vp8Settings};

use super::vp8::modes::BlockMode;
use super::vp8::tables::{AC_FACTORS, KEY_BLOCK_MODES};
use crate::{Error, Result};

/// The longest a side can be (9.1).
pub const MOST_SIDE: usize = (1 << 14) - 1;
/// The most bytes there can be before the coefficients.
const MOST_FIRST: usize = (1 << 19) - 1;

/// How a key frame is coded.
#[derive(Clone, Copy, Debug)]
pub struct KeyFrameOptions {
    /// 0 to 127, coarser with every step.
    pub quantizer: u8,
    pub effort: Effort,
    /// How many threads there can be, at least one. The frame is the same.
    pub threads: usize,
}

/// The quantizer for a quality from 0 to 100, on the scale that people know from
/// JPEG and WebP. At 75 details are lost that few would notice.
pub fn quantizer_for(quality: f32) -> u8 {
    /// Measured: at these, SSIM is what libwebp gives at that quality, in the mean
    /// over photos and drawings.
    const PLACES: [(f32, f32); 15] = [
        (0.0, 100.0),
        (5.0, 72.0),
        (10.0, 62.0),
        (20.0, 51.0),
        (30.0, 42.0),
        (40.0, 35.0),
        (50.0, 30.0),
        (60.0, 26.0),
        (70.0, 22.0),
        (75.0, 20.0),
        (80.0, 15.0),
        (85.0, 11.0),
        (90.0, 6.0),
        (95.0, 2.0),
        (98.0, 0.0),
    ];
    let above = PLACES.partition_point(|&(place, _)| place < quality);
    let (Some(&(high, last)), Some(&(low, first))) = (PLACES.get(above), PLACES.get(above.wrapping_sub(1))) else {
        return if quality > 50.0 { 0 } else { 100 };
    };
    (first + (last - first) * (quality - low) / (high - low)).round() as u8
}

/// Codes one picture.
pub fn encode_key_frame(source: Source, options: &KeyFrameOptions) -> Result<Vec<u8>> {
    if [source.width, source.height].iter().any(|&side| side == 0 || side > MOST_SIDE) {
        return Err(Error::Spec(format!(
            "a {}x{} picture; each side of a VP8 one is 1 to {MOST_SIDE}",
            source.width, source.height
        )));
    }
    encode_within(source, options, MOST_FIRST)
}

/// Codes a picture with at most `most` bytes for the modes of all macroblocks.
/// Pictures of more than some 20 million pixels can come across the limit.
fn encode_within(source: Source, options: &KeyFrameOptions, most: usize) -> Result<Vec<u8>> {
    // The probabilities of the coefficients can take a kilobyte.
    let bits = most.saturating_sub(1024) * 8;
    let room = bits as f32 * 0.95 / (source.columns() * source.rows()) as f32;
    for thrift in [Thrift::None, Thrift::FewBlocks { room }, Thrift::NoModes] {
        let (first, tokens) = encode_parts(source, options, thrift);
        if first.len() <= most {
            return Ok(frame(source, &first, &tokens));
        }
    }
    Err(Error::Spec("the picture is too large for VP8".into()))
}

/// How much is done to save bits for the modes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Thrift {
    None,
    /// Only as many macroblocks as there is room for are predicted in blocks. Each
    /// of all macroblocks has that many bits.
    FewBlocks { room: f32 },
    /// All are predicted in the same way, and have the same quantizer.
    NoModes,
}

/// The two parts of a frame: the header with all modes, and the coefficients.
fn encode_parts(source: Source, options: &KeyFrameOptions, thrift: Thrift) -> (Vec<u8>, Vec<u8>) {
    let is_plain = thrift == Thrift::NoModes;
    let segments = match is_plain {
        true => Segments::one(&source, options.quantizer),
        false => Segments::new(&source, options.quantizer, options.threads),
    };
    let tries = match options.effort {
        _ if is_plain => Tries { blocks: 0, whole: 0, is_hasty: false },
        Effort::Fast => Tries { blocks: 1, whole: 1, is_hasty: false },
        Effort::Normal => Tries { blocks: 3, whole: 1, is_hasty: false },
        Effort::Slow => Tries { blocks: 8, whole: 4, is_hasty: false },
    };
    let job = Job {
        source,
        quantizers: &segments.quantizers.map(Quantizer::new),
        segments: &segments,
        prices: &TokenPrices::new(&Probabilities::default()),
        modes: &IntraPrices::default(),
        tries,
        mode_bits: match thrift {
            Thrift::FewBlocks { room } => Some(room),
            _ => None,
        },
    };
    let rows = job.run(options.threads);
    let mut counts = Counts::default();
    rows.iter().for_each(|row| counts.add(&row.counts));
    let probabilities = Probabilities::default().fitting(&counts);
    let mut tokens = BoolWriter::new();
    rows.iter().for_each(|row| probabilities.write_tape(&row.tape, &mut tokens));
    (first_part(source.columns(), options.quantizer, &segments, &rows, &probabilities), tokens.finish())
}

/// The level of the loop filter that suits a quantizer: measured, and hardly
/// different between pictures.
fn filter_level(quantizer: u8) -> i32 {
    ((0.35 * f32::from(AC_FACTORS[usize::from(quantizer)])).round() as i32 + 1).min(63)
}

/// The probability of "no" that suits these counts.
fn share(no: usize, yes: usize) -> u8 {
    ((no * 256 + (no + yes) / 2) / (no + yes).max(1)).clamp(1, 255) as u8
}

/// The header and the modes (9.2 to 9.11, 19.2, 19.3).
fn first_part(
    columns: usize,
    quantizer: u8,
    segments: &Segments,
    rows: &[Row],
    probabilities: &Probabilities,
) -> Vec<u8> {
    let mut bits = BoolWriter::new();
    // The colour space, and that samples have to be clamped.
    bits.literal(0, 2);
    let has_segments = segments.are_different();
    bits.flag(has_segments);
    let mut tree = [255; 3];
    if has_segments {
        // There is a map, and there are values, which are not to be added to those
        // of the frame.
        (0..3).for_each(|_| bits.flag(true));
        segments.quantizers.iter().for_each(|&quantizer| bits.optional_signed(quantizer.into(), 7));
        segments.quantizers.iter().for_each(|&quantizer| bits.optional_signed(filter_level(quantizer), 6));
        let mut counts = [0; 4];
        segments.map.iter().for_each(|&segment| counts[usize::from(segment)] += 1);
        let [a, b, c, d] = counts;
        tree = [share(a + b, c + d), share(a, b), share(c, d)];
        for probability in tree {
            bits.flag(true);
            bits.literal(probability.into(), 8);
        }
    }
    // The normal loop filter, with sharpness 0 and no differences between modes.
    bits.flag(false);
    bits.literal(filter_level(quantizer) as u32, 6);
    bits.literal(0, 3);
    bits.flag(false);
    // One partition of coefficients.
    bits.literal(0, 2);
    // The quantizer, the same for all kinds of coefficients.
    bits.literal(quantizer.into(), 7);
    bits.literal(0, 5);
    // The probabilities are not for later frames.
    bits.flag(false);
    probabilities.write(&Probabilities::default(), &mut bits);
    let choices = || rows.iter().flat_map(|row| &row.choices);
    let empty = choices().filter(|choice| choice.is_empty).count();
    let not_empty = share(choices().count() - empty, empty);
    bits.flag(true);
    bits.literal(not_empty.into(), 8);

    let mut above = vec![[BlockMode::Mean; 4]; columns];
    for row in rows {
        let mut left = [BlockMode::Mean; 4];
        for (choice, above) in row.choices.iter().zip(&mut above) {
            if has_segments {
                bits.put(choice.segment > 1, tree[0]);
                bits.put(choice.segment % 2 == 1, tree[1 + usize::from(choice.segment / 2)]);
            }
            bits.put(choice.is_empty, not_empty);
            match choice.luma {
                Some(mode) => whole_mode_path(mode).iter().for_each(|&(bit, p)| bits.put(bit, p)),
                None => bits.put(false, 145),
            }
            for (i, &mode) in choice.blocks.iter().enumerate() {
                let (above, left) = (&mut above[i % 4], &mut left[i / 4]);
                if choice.luma.is_none() {
                    let p = &KEY_BLOCK_MODES[*above as usize][*left as usize];
                    block_mode_path(mode).iter().for_each(|&(bit, node)| bits.put(bit, p[usize::from(node)]));
                }
                (*above, *left) = (mode, mode);
            }
            chroma_mode_path(choice.chroma).iter().for_each(|&(bit, p)| bits.put(bit, p));
        }
    }
    bits.finish()
}

/// Puts the uncompressed start of a key frame in front of its parts (9.1).
fn frame(source: Source, first: &[u8], tokens: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(10 + first.len() + tokens.len());
    // Version 0, and shown.
    let tag = 1 << 4 | (first.len() as u32) << 5;
    frame.extend_from_slice(&tag.to_le_bytes()[..3]);
    frame.extend_from_slice(&[0x9d, 0x01, 0x2a]);
    for side in [source.width, source.height] {
        frame.extend_from_slice(&(side as u16).to_le_bytes());
    }
    frame.extend_from_slice(first);
    frame.extend_from_slice(tokens);
    frame
}
