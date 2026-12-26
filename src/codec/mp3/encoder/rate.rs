//! How many bits every frame gets: the lengths the format has, the bit
//! reservoir, the price of a bit and the bandwidth.
//!
//! The rate control works with one number, the price: how much audible noise
//! one more bit must take away to be worth it. For a constant quality the
//! price is fixed. For a constant rate it is the lowest one at which the frames
//! known so far fit into the bits that will be there for them, and for an
//! average rate it follows how far the sound so far is off it.

use std::collections::VecDeque;

use super::part::Part;
use super::{Frame, Mp3Rate, Mp3Settings, MOST_PART_BITS};
use crate::codec::mp3::bands::Layout;
use crate::codec::mp3::header::{FrameHeader, Version, BITRATES_LSF, BITRATES_MPEG1};
use crate::codec::sound_coding::price::{lowest_affordable, raise};
use crate::Error;

/// Frames the rate control sees besides the one it codes.
pub(super) const AHEAD: usize = 6;
/// How full the plan leaves the reservoir after the last frame it knows.
const FULL_AFTER_PLAN: f64 = 0.6;
/// The share of the shortest frames that a plan to use them well goes for.
const SPARE_SHARE: f64 = 0.9;
/// How fast the estimate of bits follows what frames really took.
const LEARNING: f64 = 0.1;
const LEARNING_PARTS: f64 = 0.25;
/// Estimates below this say nothing about how good estimates are.
const MEANINGFUL_BITS: f64 = 100.0;

/// The lowest price, in log2. The noise left then is some 50 dB below what can
/// be heard; frames of a constant rate rather stay partly empty than take more.
const LOWEST: f32 = -20.0;
/// The share of the bits there are that a price found from an estimate goes for,
/// so that they likely suffice.
const RETRY_SHARE: f64 = 0.96;
const FULL_PART: f64 = RETRY_SHARE * MOST_PART_BITS as f64;

/// The price each quality comes to, in log2, from 0 (best) to 9. With these, a
/// mix of music and speech takes as much as with `-q:a` in ffmpeg.
const QUALITY_PRICES: [f32; 10] = [-10.4, -9.1, -8.1, -7.4, -6.6, -5.6, -4.9, -4.3, -4.0, -3.7];
/// For an average rate: how much the price rises for every second of sound
/// that was sent too much, and how much of that stays for good per second.
const PRICE_PER_SECOND: f64 = 8.0;
const STAYS_PER_SECOND: f64 = 0.5;

/// The highest frequency to keep, by bits per second for each channel.
/// At a low rate, bits are better spent on less noise in the lines that carry
/// most of the sound than on faint high ones.
const BANDWIDTHS: [(u32, u32); 9] = [
    (16_000, 5_500),
    (24_000, 8_000),
    (32_000, 10_500),
    (40_000, 13_000),
    (48_000, 15_000),
    (56_000, 16_000),
    (64_000, 17_000),
    (80_000, 18_500),
    (112_000, 19_500),
];
const FULL_BANDWIDTH: u32 = 20_500;
/// The same for a constant quality, by whole steps.
const QUALITY_BANDWIDTHS: [u32; 10] = [20_500, 20_000, 19_500, 19_000, 18_500, 17_500, 16_500, 15_500, 14_000, 12_000];

/// The highest frequency to keep.
pub(super) fn bandwidth(settings: &Mp3Settings) -> u32 {
    match settings.rate {
        Mp3Rate::Quality(quality) => QUALITY_BANDWIDTHS[quality.round() as usize],
        Mp3Rate::Constant(rate) | Mp3Rate::Average(rate) => {
            let each = rate / u32::from(settings.channels);
            BANDWIDTHS.iter().find(|(most, _)| each <= *most).map_or(FULL_BANDWIDTH, |&(_, hz)| hz)
        }
    }
}

/// A price from its log2. It is rounded from 64 bits, because 32-bit functions
/// of different maths libraries differ in the last bit.
pub(super) fn linear(price: f32) -> f32 {
    f64::from(price).exp2() as f32
}

/// The prices at which something is coded until it is small enough.
pub(super) struct Retry {
    planned: f32,
    /// The next price is at least this much above the planned one. It grows
    /// until nothing is sent at all, so this ends.
    least: f32,
    pub price: f32,
}

impl Retry {
    pub(super) fn new(planned: f32) -> Retry {
        Retry { planned, least: 0.0, price: planned }
    }

    pub(super) fn is_first(&self) -> bool {
        self.least == 0.0
    }

    /// Raise the price, which made `used` bits where there may be `most`, given
    /// an estimate of the bits at any price: it will be off by as much there as
    /// it is here.
    pub(super) fn again(&mut self, used: usize, most: usize, mut estimate: impl FnMut(f32) -> f64) {
        self.least = raise(0.0, self.least);
        let least = self.planned + self.least;
        if self.price.is_finite() {
            let goal = estimate(self.price) * RETRY_SHARE * most as f64 / used as f64;
            self.price = lowest_affordable(self.price, |price| estimate(price) <= goal);
        }
        self.price = self.price.max(least);
    }
}

/// The format's bit rates for a version, in bits per second.
pub(super) fn bitrates(version: Version) -> [u32; 14] {
    let table = if version == Version::Mpeg1 { &BITRATES_MPEG1 } else { &BITRATES_LSF };
    table[2].map(|kilobits| kilobits * 1000)
}

/// Check a rate, and give the index of a constant one.
pub(super) fn check(rate: Mp3Rate, header: &FrameHeader) -> Result<Option<usize>, Error> {
    let rates = bitrates(header.version);
    let (least, most) = (rates[0], rates[13]);
    let at = header.sample_rate;
    match rate {
        Mp3Rate::Constant(rate) => {
            if let Some(index) = rates.iter().position(|&r| r == rate) {
                return Ok(Some(index));
            }
            let above = rates.partition_point(|&r| r < rate);
            let nearest = match above {
                0 => format!("the lowest are {} and {}", rates[0], rates[1]),
                14 => format!("the highest are {} and {}", rates[12], rates[13]),
                _ => format!("the nearest are {} and {}", rates[above - 1], rates[above]),
            };
            Err(Error::Spec(format!("MP3 has no bit rate of {rate} b/s at {at} Hz; {nearest}")))
        }
        Mp3Rate::Average(rate) if !(least..=most).contains(&rate) => {
            Err(Error::Spec(format!("an average of {rate} b/s is outside what MP3 has at {at} Hz, {least} to {most} b/s")))
        }
        Mp3Rate::Quality(quality) if !(0.0..=9.0).contains(&quality) => {
            Err(Error::Spec(format!("an MP3 quality of {quality} is outside 0 (best) to 9 (smallest)")))
        }
        _ => Ok(None),
    }
}

/// The length of a frame: what its header says, and the bytes in it for the
/// main data.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    /// `bitrate_index`, from 1 on.
    pub bitrate_index: u8,
    pub padding: bool,
    pub main_bytes: usize,
}

/// The frame lengths of a stream and the reservoir: bytes of frames already
/// begun that the next one may use.
pub(super) struct Reservoir {
    /// Main data bytes of a frame at each bit rate, without padding.
    lengths: [usize; 14],
    /// A constant rate's index, the remainder of its frame length in bytes over
    /// the sample rate, and what these add up to.
    constant: Option<(usize, u32, u32)>,
    sample_rate: u32,
    /// Bytes that `main_data_begin` can go back.
    capacity: usize,
    fill: usize,
}

impl Reservoir {
    pub(super) fn new(header: &FrameHeader, constant: Option<usize>) -> Reservoir {
        let overhead = FrameHeader::LENGTH + header.side_info_length();
        let bytes = |rate: u32| header.samples / 8 * rate;
        let rates = bitrates(header.version);
        Reservoir {
            lengths: rates.map(|rate| (bytes(rate) / header.sample_rate) as usize - overhead),
            constant: constant.map(|index| (index, bytes(rates[index]) % header.sample_rate, 0)),
            sample_rate: header.sample_rate,
            capacity: if header.is_lsf() { 255 } else { 511 },
            fill: 0,
        }
    }

    /// `main_data_begin` of the next frame.
    pub(super) fn fill(&self) -> usize {
        self.fill
    }

    /// Whether the next frame of a constant rate has a byte more than others.
    fn is_padded(&self) -> bool {
        self.constant.is_some_and(|(_, rest, sum)| sum + rest >= self.sample_rate)
    }

    /// Most bytes of main data the next frame may have.
    pub(super) fn room(&self) -> usize {
        let index = self.constant.map_or(13, |(index, ..)| index);
        self.fill + self.lengths[index] + usize::from(self.is_padded())
    }

    /// Take `bytes` for the next frame, at most [`Self::room`]. Gives its
    /// length, and how many bytes there must be after them because the
    /// reservoir can't hold more.
    pub(super) fn spend(&mut self, bytes: usize) -> (Slot, usize) {
        let padding = self.is_padded();
        let index = match &mut self.constant {
            Some((index, rest, sum)) => {
                *sum += *rest;
                if padding {
                    *sum -= self.sample_rate;
                }
                *index
            }
            // The shortest that holds them.
            None => self.lengths.iter().position(|&length| self.fill + length >= bytes).unwrap_or(13),
        };
        let main_bytes = self.lengths[index] + usize::from(padding);
        let left = (self.fill + main_bytes).saturating_sub(bytes);
        self.fill = left.min(self.capacity);
        (Slot { bitrate_index: index as u8 + 1, padding, main_bytes }, left - self.fill)
    }
}

/// How the price is set.
enum Control {
    /// It stays at this.
    Fixed(f32),
    /// The frames known must fit into the reservoir.
    Constant {
        /// Bits a frame adds on average.
        mean: f64,
    },
    /// Follows the average so far.
    Average {
        /// Bits of a frame, header included, and frames in a second.
        mean: f64,
        per_second: f64,
        /// Frames of sound sent too much so far.
        excess: f64,
        /// The price without an excess, once it is known.
        base: Option<f64>,
    },
}

/// Let a correction follow what something took against the estimate for it.
fn learn(correction: &mut f64, used: usize, estimate: f64, speed: f64) {
    if estimate > MEANINGFUL_BITS {
        let ratio = (used as f64 / estimate).clamp(0.3, 3.0);
        *correction += speed * (ratio - *correction);
    }
}

pub(super) struct RateControl {
    /// log2 of the price the next frame is coded at.
    price: f32,
    control: Control,
    /// What estimates must be multiplied by, learned from past frames.
    correction: f64,
    /// The same for single parts that have many bits.
    part_correction: f64,
    pub reservoir: Reservoir,
}

impl RateControl {
    pub(super) fn new(settings: &Mp3Settings, header: &FrameHeader, constant: Option<usize>) -> RateControl {
        let reservoir = Reservoir::new(header, constant);
        let per_second = f64::from(header.sample_rate) / f64::from(header.samples);
        let control = match settings.rate {
            Mp3Rate::Constant(rate) => {
                let overhead = 8 * (FrameHeader::LENGTH + header.side_info_length());
                Control::Constant { mean: f64::from(rate) / per_second - overhead as f64 }
            }
            Mp3Rate::Average(rate) => Control::Average { mean: f64::from(rate) / per_second, per_second, excess: 0.0, base: None },
            Mp3Rate::Quality(quality) => {
                let step = (quality as usize).min(8);
                let (low, high) = (QUALITY_PRICES[step], QUALITY_PRICES[step + 1]);
                Control::Fixed(low + (high - low) * (quality - step as f32))
            }
        };
        let price = if let Control::Fixed(price) = control { price } else { 0.0 };
        RateControl { price, control, correction: 1.1, part_correction: 1.1, reservoir }
    }

    /// log2 of the price of a bit.
    pub(super) fn price(&self) -> f32 {
        self.price
    }

    /// Whether a frame may have parts that need a price of their own, see
    /// [`Self::price_of`].
    pub(super) fn is_crowded(&self, frame: &mut Frame, price: f32) -> bool {
        price.is_finite() && frame.bits(price) * self.part_correction > FULL_PART
    }

    /// The price for one part of a frame planned at `price`: higher if the part
    /// would otherwise take more bits than the format allows it.
    pub(super) fn price_of(&self, part: &Part, layout: &Layout, price: f32) -> f32 {
        let fits = |price: f32| f64::from(part.entropy(layout, linear(price))) * self.part_correction <= FULL_PART;
        if fits(price) {
            price
        } else {
            lowest_affordable(price, fits).max(price)
        }
    }

    /// See how far off the estimate for a part was at the price of
    /// [`Self::price_of`].
    pub(super) fn learn_part(&mut self, used: usize, estimate: f32) {
        learn(&mut self.part_correction, used, estimate.into(), LEARNING_PARTS);
    }

    /// Account for a finished frame of `bits`, header included.
    pub(super) fn spend(&mut self, bits: usize) {
        if let Control::Average { mean, per_second, excess, base: Some(base) } = &mut self.control {
            *excess += bits as f64 / *mean - 1.0;
            *base += *excess / *per_second * STAYS_PER_SECOND / *per_second;
            *base = base.max(f64::from(LOWEST));
        }
    }

    /// See how far the estimate for a frame was off. `used` are the bits of its
    /// main data.
    pub(super) fn learn(&mut self, used: usize, price: f32, frame: &mut Frame) {
        if !price.is_finite() {
            return;
        }
        learn(&mut self.correction, used, frame.bits(price), LEARNING);
    }

    /// Set the price for the next frame, the first of `frames`, given the ones
    /// after it.
    pub(super) fn plan(&mut self, frames: &mut VecDeque<Frame>) {
        let correction = self.correction;
        let price = match &mut self.control {
            Control::Constant { mean } => {
                let mean = *mean;
                self.price = self.sustainable(frames, mean);
                return;
            }
            Control::Fixed(price) => *price,
            Control::Average { mean, per_second, excess, base } => {
                let base = *base.get_or_insert_with(|| {
                    // Start where the first frames would take the average.
                    let most = *mean * frames.len() as f64;
                    lowest_affordable(0.0, |price| frames.iter_mut().map(|frame| frame.bits(price) * correction).sum::<f64>() <= most).into()
                });
                ((base + PRICE_PER_SECOND * *excess / *per_second) as f32).max(LOWEST)
            }
        };
        // Even the shortest frame may have more room than this needs. Then the
        // sound can be better without taking more.
        let least = 8.0 * self.reservoir.lengths[0] as f64;
        let is_short = frames.front_mut().is_some_and(|frame| frame.bits(price) * correction < least);
        self.price = if is_short { price.min(self.sustainable(frames, SPARE_SHARE * least)) } else { price };
    }

    /// The lowest price at which frames fit into the reservoir if each of them
    /// adds `mean` bits.
    fn sustainable(&self, frames: &mut VecDeque<Frame>, mean: f64) -> f32 {
        let capacity = 8.0 * self.reservoir.capacity as f64;
        let start = 8.0 * self.reservoir.fill as f64;
        let affordable = |price: f32| {
            let mut fill = start;
            for frame in frames.iter_mut() {
                fill += mean - frame.bits(price) * self.correction;
                if fill < 0.0 {
                    return false;
                }
                fill = fill.min(capacity);
            }
            fill >= capacity.min(mean) * FULL_AFTER_PLAN
        };
        lowest_affordable(self.price, affordable).max(LOWEST)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(sample_rate: u32) -> FrameHeader {
        crate::codec::mp3::encoder::header(sample_rate, 2).unwrap()
    }

    /// The frames of a constant rate are as long as it says, to the byte, and
    /// the reservoir never holds more than can be pointed at.
    #[test]
    fn frames_of_a_constant_rate_add_up() {
        for sample_rate in crate::codec::mp3::encoder::SAMPLE_RATES {
            let header = header(sample_rate);
            for (index, rate) in bitrates(header.version).into_iter().enumerate() {
                let mut reservoir = Reservoir::new(&header, Some(index));
                let overhead = FrameHeader::LENGTH + header.side_info_length();
                let (mut total, mut late) = (0, 0);
                for frame in 1..=1000u64 {
                    // Take now everything, now nothing.
                    let taken = if frame % 5 < 3 { 0 } else { reservoir.room() };
                    let (slot, stuffing) = reservoir.spend(taken);
                    late += slot.main_bytes;
                    assert!(taken + stuffing <= late, "{sample_rate} at {rate}");
                    late -= taken + stuffing;
                    assert_eq!(late, reservoir.fill());
                    assert!(late <= if header.is_lsf() { 255 } else { 511 });
                    total += (overhead + slot.main_bytes) as u64;
                    let exact = frame * u64::from(header.samples / 8 * rate) / u64::from(sample_rate);
                    assert_eq!(total, exact, "{sample_rate} at {rate}, frame {frame}");
                }
            }
        }
    }

    #[test]
    fn a_rate_the_format_lacks_is_refused_with_the_two_nearest() {
        let message = |sample_rate, rate| check(rate, &header(sample_rate)).unwrap_err().to_string();
        for (rate, nearest) in [(100_000, ["96000", "112000"]), (1000, ["32000", "40000"]), (400_000, ["256000", "320000"])] {
            let text = message(44100, Mp3Rate::Constant(rate));
            assert!(nearest.iter().all(|n| text.contains(n)), "{text}");
        }
        assert!(message(22050, Mp3Rate::Constant(320_000)).contains("144000 and 160000"));
        for rate in [Mp3Rate::Average(31_000), Mp3Rate::Average(330_000), Mp3Rate::Quality(-0.1), Mp3Rate::Quality(9.5), Mp3Rate::Quality(f32::NAN)] {
            message(44100, rate);
        }
        assert_eq!(check(Mp3Rate::Constant(128_000), &header(44100)).unwrap(), Some(8));
        assert_eq!(check(Mp3Rate::Average(100_000), &header(44100)).unwrap(), None);
    }

    /// Whatever the estimates say, trying again ends with sending nothing.
    #[test]
    fn trying_again_comes_to_an_end() {
        for estimate in [|_: f32| 0.0, |price: f32| f64::from(1000.0 - price), |_: f32| 1e9] {
            for planned in [LOWEST, 0.0, 29.0] {
                let mut retry = Retry::new(planned);
                let mut tries = 0;
                while retry.price.is_finite() {
                    let last = retry.price;
                    retry.again(5000, 4095, estimate);
                    assert!(retry.price > last);
                    tries += 1;
                }
                assert!(tries < 30, "{tries} tries from {planned}");
            }
        }
    }
}
