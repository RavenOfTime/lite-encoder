//! Encoding PCM into a native FLAC stream: `fLaC`, a STREAMINFO block with
//! the real MD5, sizes and sample count, then fixed-size frames of 4096
//! samples (the last one shorter).
//!
//! A frame is coded in two steps. First every channel is looked at, for
//! stereo also the side and mid channels: which FIXED predictor suits it,
//! which LPC orders look best by the error that Levinson-Durbin says they
//! leave, and about how large it will be. Those sizes pick the channel
//! assignment. Then only the channels that are stored are coded, each with
//! the few predictors that looked best, and the smallest result is kept.

use super::bits::BitWriter;
use super::crc::crc16;
use super::decoder::update_md5;
use super::frame::{self, ChannelAssignment};
use super::md5::Md5;
use super::metadata::{StreamInfo, BLOCK_STREAMINFO, MARKER, STREAMINFO_LEN};
use super::residual;
use super::subframe::{self, Coding, Encoded};
use super::{lpc, sample_range, PcmBlock};
use crate::Error;

/// Samples per channel in every frame but the last.
pub const BLOCK_SIZE: usize = 4096;
/// Highest FIXED predictor order the format has.
const MAX_FIXED_ORDER: usize = 4;
/// Highest LPC order the encoder tries at up to 48 kHz. The format's
/// streamable subset (RFC 9639, section 7) allows no more there.
pub const MAX_LPC_ORDER: usize = 12;

/// Highest LPC order the encoder tries at `sample_rate`.
fn max_lpc_order(sample_rate: u32) -> usize {
    if sample_rate <= 48_000 {
        MAX_LPC_ORDER
    } else {
        subframe::MAX_LPC_ORDER
    }
}

/// LPC orders that are coded in full, the most promising first. On twelve
/// seconds each of nine kinds of music and speech, all of them instead of
/// two made the files 0.05% smaller and the encoder two to three times
/// slower.
const LPC_TRIES: usize = 2;

/// About how many bits a Rice code takes on average for values with a
/// standard deviation of 1, and the least it takes for any value. Twice the
/// deviation takes one bit more.
const RICE_BITS: f64 = 2.0;
const MIN_RICE_BITS: f64 = 1.0;

fn bad(message: impl Into<String>) -> Error {
    Error::Encode(message.into())
}

/// Builds a FLAC stream in memory from pushed blocks.
pub struct FlacEncoder {
    frame_encoder: FrameEncoder,
    /// Interleaved samples not yet making a whole frame.
    pending: Vec<i32>,
    /// Encoded frames so far.
    frames: Vec<u8>,
    md5: Md5,
    total_samples: u64,
    frame_number: u64,
    min_frame_size: u32,
    max_frame_size: u32,
}

impl FlacEncoder {
    /// An encoder for 1 to 8 channels of 8-, 16- or 24-bit samples.
    pub fn new(channels: u16, sample_rate: u32, bits_per_sample: u8) -> Result<Self, Error> {
        Ok(FlacEncoder {
            frame_encoder: FrameEncoder::new(channels, sample_rate, bits_per_sample)?,
            pending: Vec::new(),
            frames: Vec::new(),
            md5: Md5::new(),
            total_samples: 0,
            frame_number: 0,
            min_frame_size: u32::MAX,
            max_frame_size: 0,
        })
    }

    /// Adds samples, which must match the encoder's channels, rate and
    /// sample size, and encodes every whole frame they complete.
    pub fn push(&mut self, block: &PcmBlock) -> Result<(), Error> {
        let FrameEncoder { channels, sample_rate, bits_per_sample, .. } = self.frame_encoder;
        if block.channels != channels
            || block.sample_rate != sample_rate
            || block.bits_per_sample != bits_per_sample
        {
            return Err(bad(format!(
                "block of {} channels at {} Hz, {}-bit, pushed to an encoder for {channels} channels at {sample_rate} Hz, {bits_per_sample}-bit",
                block.channels, block.sample_rate, block.bits_per_sample,
            )));
        }
        let channels = usize::from(channels);
        if !block.samples.len().is_multiple_of(channels) {
            return Err(bad("block does not hold a whole number of samples per channel"));
        }
        check_range(&block.samples, bits_per_sample)?;
        update_md5(&mut self.md5, &block.samples, bits_per_sample);
        self.total_samples += (block.samples.len() / channels) as u64;
        let frame_len = BLOCK_SIZE * channels;
        let mut pending = std::mem::take(&mut self.pending);
        pending.extend_from_slice(&block.samples);
        let mut frames = pending.chunks_exact(frame_len);
        for frame in &mut frames {
            self.add_frame(frame)?;
        }
        let whole = pending.len() - frames.remainder().len();
        pending.drain(..whole);
        self.pending = pending;
        Ok(())
    }

    fn add_frame(&mut self, interleaved: &[i32]) -> Result<(), Error> {
        let frame = self.frame_encoder.encode(interleaved, self.frame_number)?;
        let size = frame.len() as u32;
        self.min_frame_size = self.min_frame_size.min(size);
        self.max_frame_size = self.max_frame_size.max(size);
        self.frames.extend_from_slice(&frame);
        self.frame_number += 1;
        Ok(())
    }

    /// Encodes what is left and returns the whole stream.
    pub fn finish(mut self) -> Result<Vec<u8>, Error> {
        if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            self.add_frame(&pending)?;
        }
        if self.total_samples >= 1 << 36 {
            return Err(bad("too many samples for STREAMINFO's 36-bit count"));
        }
        let info = StreamInfo {
            min_block_size: BLOCK_SIZE as u16,
            max_block_size: BLOCK_SIZE as u16,
            min_frame_size: if self.frame_number == 0 { 0 } else { self.min_frame_size },
            max_frame_size: self.max_frame_size,
            sample_rate: self.frame_encoder.sample_rate,
            channels: self.frame_encoder.channels as u8,
            bits_per_sample: self.frame_encoder.bits_per_sample,
            total_samples: self.total_samples,
            md5: self.md5.finish(),
        };
        let mut out = Vec::with_capacity(MARKER.len() + 4 + STREAMINFO_LEN + self.frames.len());
        out.extend_from_slice(MARKER);
        // The only metadata block, so marked last.
        out.extend_from_slice(&[0x80 | BLOCK_STREAMINFO, 0, 0, STREAMINFO_LEN as u8]);
        out.extend_from_slice(&info.to_bytes());
        out.extend_from_slice(&self.frames);
        Ok(out)
    }
}

/// Refuses samples that do not fit in `bits` bits.
fn check_range(samples: &[i32], bits: u8) -> Result<(), Error> {
    let (low, high) = sample_range(u32::from(bits));
    // `bits` is 24 at most, so the limits fit too.
    let (low, high) = (low as i32, high as i32);
    let outside = |s: i32| s < low || s > high;
    if samples.iter().fold(false, |any, &s| any | outside(s)) {
        let sample = samples.iter().find(|&&s| outside(s)).unwrap_or(&0);
        return Err(bad(format!("sample {sample} does not fit in {bits} bits")));
    }
    Ok(())
}

/// Encodes single frames, for containers that store them one by one. The
/// frames do not depend on each other.
pub struct FrameEncoder {
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u8,
    /// The analysis window for the last block length seen.
    window: Vec<f64>,
    /// The sum of its squares.
    window_energy: f64,
}

impl FrameEncoder {
    /// An encoder for 1 to 8 channels of 8-, 16- or 24-bit samples.
    pub fn new(channels: u16, sample_rate: u32, bits_per_sample: u8) -> Result<Self, Error> {
        if !(1..=8).contains(&channels) {
            return Err(bad(format!(
                "FLAC holds 1 to 8 channels, not {channels}"
            )));
        }
        if !matches!(bits_per_sample, 8 | 16 | 24) {
            return Err(bad(format!(
                "the FLAC encoder takes 8-, 16- or 24-bit samples, not {bits_per_sample}-bit"
            )));
        }
        if sample_rate == 0 || sample_rate > 0xF_FFFF {
            return Err(bad(format!(
                "FLAC sample rate {sample_rate} is outside 1 to 1048575 Hz"
            )));
        }
        Ok(FrameEncoder {
            channels,
            sample_rate,
            bits_per_sample,
            window: Vec::new(),
            window_energy: 0.0,
        })
    }

    /// Frame `number` of a stream with a fixed block size, from 1 to
    /// [`BLOCK_SIZE`] samples of each channel, interleaved.
    pub fn encode(&mut self, interleaved: &[i32], number: u64) -> Result<Vec<u8>, Error> {
        let whole = interleaved.len().is_multiple_of(usize::from(self.channels));
        if interleaved.is_empty() || !whole || interleaved.len() > BLOCK_SIZE * usize::from(self.channels) {
            return Err(bad(format!(
                "{} samples do not make a FLAC frame of {} channels",
                interleaved.len(),
                self.channels
            )));
        }
        check_range(interleaved, self.bits_per_sample)?;
        let channels = usize::from(self.channels);
        let block_size = interleaved.len() / channels;
        let bits = u32::from(self.bits_per_sample);
        let mut planes: Vec<Vec<i32>> = (0..channels)
            .map(|c| interleaved.iter().skip(c).step_by(channels).copied().collect())
            .collect();

        let mut assignment = ChannelAssignment::Independent(self.channels as u8);
        let chosen: Vec<Channel> = if channels == 2 {
            let (right, left) = (planes.pop().unwrap_or_default(), planes.pop().unwrap_or_default());
            let side = left.iter().zip(&right).map(|(l, r)| l - r).collect();
            let mid = left.iter().zip(&right).map(|(l, r)| (l + r) >> 1).collect();
            let left = self.analyse(left, bits);
            let right = self.analyse(right, bits);
            let side = self.analyse(side, bits + 1);
            let mid = self.analyse(mid, bits);
            let options = [
                (ChannelAssignment::Independent(2), left.estimate + right.estimate),
                (ChannelAssignment::LeftSide, left.estimate + side.estimate),
                (ChannelAssignment::RightSide, side.estimate + right.estimate),
                (ChannelAssignment::MidSide, mid.estimate + side.estimate),
            ];
            let mut least = f64::INFINITY;
            for (option, size) in options {
                if size < least {
                    (assignment, least) = (option, size);
                }
            }
            match assignment {
                ChannelAssignment::LeftSide => vec![left, side],
                ChannelAssignment::RightSide => vec![side, right],
                ChannelAssignment::MidSide => vec![mid, side],
                ChannelAssignment::Independent(_) => vec![left, right],
            }
        } else {
            planes.into_iter().map(|plane| self.analyse(plane, bits)).collect()
        };

        let mut header = Vec::with_capacity(16);
        frame::write_header(
            number,
            block_size as u32,
            self.sample_rate,
            assignment,
            self.bits_per_sample,
            &mut header,
        );
        let mut writer = BitWriter::with_capacity(interleaved.len() * 4);
        for &byte in &header {
            writer.write(u32::from(byte), 8);
        }
        for channel in &chosen {
            subframe::write(&mut writer, &channel.encode(), &channel.samples, channel.bits);
        }
        let mut bytes = writer.into_bytes();
        let crc = crc16(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());
        Ok(bytes)
    }

    /// Looks for good predictors of one channel of a frame and estimates its
    /// size, without coding anything.
    fn analyse(&mut self, samples: Vec<i32>, bits: u32) -> Channel {
        let n = samples.len();
        let first = samples[0];
        let mut channel = Channel {
            samples,
            bits,
            wasted: 0,
            fixed_order: 0,
            predictors: Vec::new(),
            estimate: 0.0,
        };
        if channel.samples.iter().all(|&s| s == first) {
            return channel;
        }
        // Low bits that are zero in every sample need not be stored.
        let used = channel.samples.iter().fold(0, |acc, &s| acc | s);
        channel.wasted = used.trailing_zeros().min(bits - 1);
        if channel.wasted > 0 {
            channel.samples.iter_mut().for_each(|s| *s >>= channel.wasted);
        }
        let samples = &channel.samples;
        let (order, size) = best_fixed_order(samples);
        channel.fixed_order = order;
        channel.estimate = size as f64;

        let max_order = max_lpc_order(self.sample_rate).min(n / 2);
        if max_order == 0 {
            return channel;
        }
        if self.window.len() != n {
            self.window = lpc::welch_window(n);
            self.window_energy = self.window.iter().map(|w| w * w).sum();
        }
        let windowed: Vec<f64> = samples.iter().zip(&self.window).map(|(&s, w)| f64::from(s) * w).collect();
        let autoc = lpc::autocorrelation(&windowed, max_order);
        // What each order should come to, from the error that the recursion
        // says it leaves.
        let coded_bits = bits - channel.wasted;
        let mut found: Vec<(f64, Vec<f64>)> = lpc::levinson_durbin(&autoc, max_order)
            .into_iter()
            .map(|predictor| {
                let order = predictor.coefs.len();
                let deviation = (predictor.error / self.window_energy).max(1e-9).sqrt();
                let per_sample = (deviation.log2() + RICE_BITS).max(MIN_RICE_BITS);
                let extra = order as f64 * f64::from(coded_bits + lpc_precision(n));
                (extra + (n - order) as f64 * per_sample, predictor.coefs)
            })
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found.truncate(LPC_TRIES);
        if let Some((size, _)) = found.first() {
            channel.estimate = channel.estimate.min(*size);
        }
        channel.predictors = found.into_iter().map(|(_, coefs)| coefs).collect();
        channel
    }
}

/// One channel of a frame, looked at but not coded yet.
struct Channel {
    /// Without the wasted bits.
    samples: Vec<i32>,
    /// Sample size, wasted bits included.
    bits: u32,
    wasted: u32,
    /// The FIXED predictor to try.
    fixed_order: usize,
    /// The LPC predictors to try.
    predictors: Vec<Vec<f64>>,
    /// Estimated size in bits, to compare with other channels.
    estimate: f64,
}

impl Channel {
    /// The smallest of the codings worth trying.
    fn encode(&self) -> Encoded {
        let samples = &self.samples[..];
        let n = samples.len();
        let first = samples[0];
        if samples.iter().all(|&s| s == first) {
            return Encoded {
                coding: Coding::Constant(first),
                wasted: 0,
                bits: 8 + u64::from(self.bits),
            };
        }
        let wasted = self.wasted;
        let header_bits = 8 + u64::from(wasted);
        let warmup_bits = |order: usize| order as u64 * u64::from(self.bits - wasted);
        let mut best = Encoded {
            coding: Coding::Verbatim,
            wasted,
            bits: header_bits + warmup_bits(n),
        };
        let order = self.fixed_order;
        let residual = fixed_residual(samples, order);
        let plan = residual::plan(&residual, order);
        let size = header_bits + warmup_bits(order) + plan.bits;
        if size < best.bits {
            best = Encoded {
                coding: Coding::Fixed {
                    order,
                    residual,
                    plan,
                },
                wasted,
                bits: size,
            };
        }

        let real: Vec<f64> = samples.iter().map(|&s| f64::from(s)).collect();
        let largest = samples.iter().fold(0, |most: u32, s| most.max(s.unsigned_abs()));
        let precision = lpc_precision(n);
        for predictor in &self.predictors {
            let order = predictor.len();
            let (coefs, shift) = lpc::quantize(predictor, precision);
            if coefs.iter().all(|&c| c == 0) {
                continue;
            }
            let Some(residual) = lpc::residual(samples, &real, largest, &coefs, shift) else {
                continue;
            };
            let plan = residual::plan(&residual, order);
            let size = header_bits
                + warmup_bits(order)
                + 4
                + 5
                + order as u64 * u64::from(precision)
                + plan.bits;
            if size < best.bits {
                best = Encoded {
                    coding: Coding::Lpc {
                        coefs,
                        precision,
                        shift,
                        residual,
                        plan,
                    },
                    wasted,
                    bits: size,
                };
            }
        }
        best
    }
}

/// Coefficient precision for a block of `n` samples: 15 bits for full
/// blocks, fewer for short ones, where the coefficients' own cost weighs
/// more against the residual they save.
fn lpc_precision(n: usize) -> u32 {
    (n.max(1).ilog2() + 4).clamp(7, 15)
}

/// Differences of `samples` taken `order` times over, the FIXED predictors'
/// residuals, from sample `order` on. Samples are at most 25 bits, so the
/// fourth differences stay within 29.
fn fixed_residual(samples: &[i32], order: usize) -> Vec<i32> {
    // Each sample with the ones before it.
    let back = |places: usize| &samples[order - places..];
    let first = samples[order..].iter();
    match order {
        0 => samples.to_vec(),
        1 => first.zip(back(1)).map(|(a, b)| a - b).collect(),
        2 => first.zip(back(1)).zip(back(2)).map(|((a, b), c)| a - 2 * b + c).collect(),
        3 => first
            .zip(back(1))
            .zip(back(2))
            .zip(back(3))
            .map(|(((a, b), c), d)| a - 3 * (b - c) - d)
            .collect(),
        _ => first
            .zip(back(1))
            .zip(back(2))
            .zip(back(3))
            .zip(back(4))
            .map(|((((a, b), c), d), e)| a - 4 * (b + d) + 6 * c + e)
            .collect(),
    }
}

/// The FIXED order that should code `samples` in the fewest bits, and about
/// how many, judged by Rice codes with a parameter of their own for every
/// `RUN` samples.
fn best_fixed_order(samples: &[i32]) -> (usize, u64) {
    const RUN: usize = 64;
    const LANES: usize = 8;
    const TERMS: usize = MAX_FIXED_ORDER + 1;
    // Adds the magnitudes of the differences of every order, at `N` samples
    // from `at` on.
    fn add<const N: usize>(samples: &[i32], at: usize, sums: &mut [[u32; N]; TERMS]) {
        let mut differences = [[0i32; N]; TERMS];
        for (back, row) in differences.iter_mut().enumerate() {
            if let Some(earlier) = samples[at - back..].first_chunk::<N>() {
                *row = *earlier;
            }
        }
        for (order, sums) in sums.iter_mut().enumerate() {
            // Row 0 holds the differences of this order, the later rows
            // those of one sample earlier each.
            for (sum, d) in sums.iter_mut().zip(&differences[0]) {
                *sum += d.unsigned_abs();
            }
            for i in 0..MAX_FIXED_ORDER - order {
                let earlier = differences[i + 1];
                for (d, e) in differences[i].iter_mut().zip(earlier) {
                    *d -= e;
                }
            }
        }
    }
    let mut sizes = [0u64; TERMS];
    let mut start = MAX_FIXED_ORDER;
    while start < samples.len() {
        let end = (start + RUN).min(samples.len());
        // A sum takes at most `RUN / LANES` magnitudes of 28 bits, and so
        // fits in 32.
        let mut sums = [[0u32; LANES]; TERMS];
        let mut rest = [[0u32; 1]; TERMS];
        let mut at = start;
        while at + LANES <= end {
            add(samples, at, &mut sums);
            at += LANES;
        }
        for at in at..end {
            add(samples, at, &mut rest);
        }
        let count = (end - start) as u64;
        for ((size, sums), [rest]) in sizes.iter_mut().zip(sums).zip(rest) {
            let sum = sums.iter().map(|&s| u64::from(s)).sum::<u64>() + u64::from(rest);
            // Folding doubles a magnitude.
            *size += residual::rice_parameter(2 * sum, count, 30).1;
        }
        start = end;
    }
    // With no more samples than the highest order, all sizes are 0 and the
    // first, order 0, is taken.
    sizes.into_iter().enumerate().min_by_key(|&(_, size)| size).unwrap_or((0, 0))
}

#[cfg(test)]
mod tests {
    use super::super::decoder::FlacReader;
    use super::super::metadata;
    use super::*;

    fn round_trip(channels: u16, bits: u8, samples: Vec<i32>) -> Vec<u8> {
        let block = PcmBlock {
            samples,
            channels,
            sample_rate: 44_100,
            bits_per_sample: bits,
        };
        let mut encoder = FlacEncoder::new(channels, 44_100, bits).unwrap();
        encoder.push(&block).unwrap();
        let bytes = encoder.finish().unwrap();
        let mut reader = FlacReader::new(&bytes).unwrap();
        let mut decoded = Vec::new();
        while let Some(b) = reader.next_block().unwrap() {
            decoded.extend(b.samples);
        }
        assert_eq!(decoded, block.samples);
        bytes
    }

    #[test]
    fn short_and_odd_blocks_round_trip() {
        round_trip(1, 16, vec![5]);
        round_trip(2, 16, vec![1, -1, 2, -2, 3, -3]);
        round_trip(1, 8, (0..4100).map(|i| (i % 256) - 128).collect());
        round_trip(3, 24, (0..3 * 5000).map(|i| (i * 977) % 16_000_000 - 8_000_000).collect());
        // Wasted bits: 16-bit samples that are multiples of 8 take no more
        // room than an eighth of them, but for the 3 bits that say so.
        let small: Vec<i32> = noise(9000, 12);
        let eightfold = small.iter().map(|s| s * 8).collect();
        assert!(round_trip(1, 16, eightfold).len() <= round_trip(1, 16, small).len() + 3);
        // Full-scale noise, where VERBATIM wins.
        let mut x = 12_345u32;
        let noise = (0..8192)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (x >> 16) as i32 - 32_768
            })
            .collect();
        round_trip(2, 16, noise);
    }

    /// Pseudo-random values of `bits` bits.
    fn noise(count: usize, bits: u32) -> Vec<i32> {
        let mut x = 0x2545_F491u32;
        (0..count)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as i32) >> (32 - bits)
            })
            .collect()
    }

    #[test]
    fn fixed_residuals_are_repeated_differences() {
        // 25 bits, the most a side channel has: nothing may overflow.
        for len in [5, 9, 64, 100] {
            let samples = noise(len, 25);
            let mut differences = samples.clone();
            for order in 0..=MAX_FIXED_ORDER {
                assert_eq!(fixed_residual(&samples, order), differences, "order {order}");
                differences = differences.windows(2).map(|w| w[1] - w[0]).collect();
            }
        }
    }

    #[test]
    fn best_fixed_order_fits_the_signal() {
        // The n-th sums of small noise are what order n predicts best.
        for (len, orders) in [(4096usize, 0..=1usize), (5000, 0..=1), (77, 0..=MAX_FIXED_ORDER)] {
            let mut samples = noise(len, 4);
            for order in orders {
                let (best, size) = best_fixed_order(&samples);
                assert_eq!(best, order, "{len} samples");
                // The plan may do better: it has escape codes, and splits
                // where it likes.
                let planned = residual::plan(&fixed_residual(&samples, order), order).bits;
                assert!(size > planned * 9 / 10 && size < planned * 5 / 4, "{size} against {planned}");
                let mut sum = 0;
                samples.iter_mut().for_each(|s| {
                    sum += *s;
                    *s = sum;
                });
            }
        }
        // Fewer than eight samples in a run count too.
        let (_, size) = best_fixed_order(&[0, 0, 0, 0, 90, -90, 90, -90, 90, -90, 90]);
        assert!(size >= 7 * 7, "{size}");
        // Orders that need more samples than there are must not come out.
        for len in 1..=5usize {
            let line: Vec<i32> = (0..len as i32).map(|i| i * i * i * 100).collect();
            assert!(best_fixed_order(&line).0 < len);
        }
    }

    /// Each kind of stereo goes to the assignment that suits it, and comes
    /// back whole.
    #[test]
    fn stereo_picks_the_cheapest_assignment() {
        let wave: Vec<i32> = (0..BLOCK_SIZE).map(|i| ((i as f64 * 0.31).sin() * 9000.0) as i32).collect();
        let hiss = noise(BLOCK_SIZE, 12);
        let other = noise(BLOCK_SIZE * 2, 8)[BLOCK_SIZE..].to_vec();
        let little = noise(BLOCK_SIZE, 3);
        let zip = |f: &dyn Fn(usize) -> [i32; 2]| (0..BLOCK_SIZE).flat_map(f).collect::<Vec<i32>>();
        let cases = [
            // Nothing in common, and one side much quieter.
            (zip(&|i| [hiss[i], other[i]]), ChannelAssignment::Independent(2)),
            // The left is smooth, and the right follows it.
            (zip(&|i| [wave[i], wave[i] + little[i]]), ChannelAssignment::LeftSide),
            (zip(&|i| [wave[i] + little[i], wave[i]]), ChannelAssignment::RightSide),
            // Noise that cancels out in the middle.
            (zip(&|i| [wave[i] + hiss[i], wave[i] - hiss[i]]), ChannelAssignment::MidSide),
        ];
        for (samples, wanted) in cases {
            let bytes = round_trip(2, 16, samples);
            let start = metadata::read(&bytes).unwrap().frames_start;
            assert_eq!(frame::parse_header(&bytes[start..]).unwrap().channels, wanted);
        }
    }

    /// Two tones close together need a high order, which the streamable
    /// subset allows only above 48 kHz.
    #[test]
    fn high_orders_only_above_48_khz() {
        let samples: Vec<i32> = (0..BLOCK_SIZE)
            .map(|i| {
                let i = i as f64;
                let tones: f64 = (1..=14).map(|k| (i * 0.2 * f64::from(k) + f64::from(k * k)).sin()).sum();
                (tones * 200_000.0) as i32
            })
            .collect();
        let order = |rate: u32| {
            let mut encoder = FrameEncoder::new(1, rate, 24).unwrap();
            match encoder.analyse(samples.clone(), 24).encode().coding {
                Coding::Lpc { coefs, .. } => coefs.len(),
                other => panic!("{other:?}"),
            }
        };
        assert!(order(48_000) <= 12);
        assert!(order(96_000) > 12);
    }

    #[test]
    fn frames_alone_equal_frames_in_a_stream() {
        let samples = noise(2 * (BLOCK_SIZE + 100), 10);
        let stream = round_trip(2, 16, samples.clone());
        let mut encoder = FrameEncoder::new(2, 44_100, 16).unwrap();
        let (first, second) = samples.split_at(2 * BLOCK_SIZE);
        let mut frames = encoder.encode(first, 0).unwrap();
        frames.extend(encoder.encode(second, 1).unwrap());
        assert!(stream.ends_with(&frames));
        for wrong in [&samples[..0], &samples[..3], &samples[..]] {
            assert!(encoder.encode(wrong, 0).is_err(), "{} samples", wrong.len());
        }
        assert!(encoder.encode(&[40_000, 0], 0).is_err());
    }

    #[test]
    fn out_of_range_and_mismatched_blocks_are_refused() {
        let mut encoder = FlacEncoder::new(1, 8_000, 8).unwrap();
        let block = PcmBlock {
            samples: vec![128],
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 8,
        };
        assert!(encoder.push(&block).is_err());
        let block = PcmBlock {
            samples: vec![1],
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 16,
        };
        assert!(encoder.push(&block).is_err());
        assert!(FlacEncoder::new(2, 48_000, 32).is_err());
        assert!(FlacEncoder::new(9, 48_000, 16).is_err());
        assert!(FlacEncoder::new(2, 0, 16).is_err());
    }
}
