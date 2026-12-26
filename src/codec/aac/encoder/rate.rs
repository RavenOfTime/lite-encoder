//! How many bits every frame gets: the price of a bit, the bit reservoir and
//! the bandwidth.
//!
//! The rate control works with one number, the price: how much audible noise
//! one more bit must take away to be worth it. At the same price everywhere,
//! no bit could do more good elsewhere, in another band, channel or frame
//! (the constant-slope condition of rate-distortion theory; Shoham and Gersho,
//! 1988). For a constant quality the price is fixed. For a constant rate it
//! is the lowest one at which the frames known so far fit into the bits that
//! will be there for them; how many bits a frame takes at a price is
//! estimated from its perceptual entropy (Johnston, 1988).

use std::collections::VecDeque;

use super::filterbank::FRAME;
use super::frame::Element;
use super::{AacRate, AacSettings, Format, Frame};

/// Most bits of a raw data block for each full channel (ISO/IEC 14496-3,
/// subpart 4, section 4.5.3: the decoder's input buffer).
pub(super) const MOST_BITS: usize = 6144;
/// Fewest bits a frame has on average for each full channel: enough for the
/// side information of an empty frame in every layout, and little else.
pub(super) const LEAST_BITS: usize = 128;
/// Frames the rate control sees besides the one it codes.
pub(super) const AHEAD: usize = 8;

/// Seconds of sound the reservoir holds at most, so that a few seconds
/// always come close to the rate asked for.
const RESERVOIR_SECONDS: f64 = 0.15;
/// How full the reservoir is at the start, and how full the plan leaves it
/// after the last frame it knows.
const FULL_AT_START: f64 = 0.8;
const FULL_AFTER_PLAN: f64 = 0.5;
/// Prices are searched between these, in log2.
const LOWEST_PRICE: f32 = -30.0;
const HIGHEST_PRICE: f32 = 30.0;
/// How fast the estimate of bits follows what frames really took.
const LEARNING: f64 = 0.1;
/// Estimates below this say nothing about how good estimates are.
const MEANINGFUL_BITS: f64 = 100.0;

/// The price a constant quality comes to: log2, for 0.0 and for 1.0.
const QUALITY_PRICES: (f32, f32) = (-1.5, -12.5);

/// The highest frequency to keep, by bits per second for each full channel.
/// At a low rate, bits are better spent on less noise in the lines that carry
/// most of the sound than on faint high ones.
const BANDWIDTHS: [(f64, u32); 6] = [
    (10_000.0, 6_000),
    (16_000.0, 9_000),
    (24_000.0, 12_000),
    (32_000.0, 14_000),
    (48_000.0, 16_500),
    (96_000.0, 19_000),
];
const FULL_BANDWIDTH: u32 = 20_500;
/// The same for a constant quality.
const QUALITY_BANDWIDTHS: [(f32, u32); 4] = [(0.1, 14_000), (0.3, 16_500), (0.6, 19_000), (1.0, FULL_BANDWIDTH)];

/// The highest frequency to keep when the settings name none.
pub(super) fn bandwidth(settings: &AacSettings, format: &Format) -> u32 {
    match settings.rate {
        AacRate::Quality(quality) => {
            QUALITY_BANDWIDTHS.iter().find(|(most, _)| quality <= *most).map_or(FULL_BANDWIDTH, |&(_, hz)| hz)
        }
        AacRate::Constant(rate) => {
            let each = f64::from(rate) / format.full_channels as f64;
            BANDWIDTHS.iter().find(|(most, _)| each <= *most).map_or(FULL_BANDWIDTH, |&(_, hz)| hz)
        }
    }
}

/// The bits a constant rate has in hand. The decoder's input buffer fills
/// steadily at that rate and every frame takes its block out of it, so what
/// quiet frames leave there is what loud ones may take on top.
#[derive(Debug, Clone)]
pub(super) struct Reservoir {
    /// Bits a frame adds.
    mean: f64,
    capacity: f64,
    fill: f64,
}

impl Reservoir {
    /// `None` when the rate is not constant.
    pub(super) fn new(settings: &AacSettings, format: &Format) -> Option<Reservoir> {
        let rate = format.rate?;
        let mean = rate * FRAME as f64 / f64::from(settings.sample_rate);
        let capacity = (format.most_bits() as f64 - mean).min(rate * RESERVOIR_SECONDS).max(0.0);
        Some(Reservoir { mean, capacity, fill: capacity * FULL_AT_START })
    }

    /// Most bits the next block may have, in whole bytes.
    fn room(&self) -> usize {
        (self.fill + self.mean) as usize & !7
    }

    /// Fewest bits the next block must have for the rest to fit in, in whole
    /// bytes. Less than a byte may be left over for the block after it.
    fn least_bits(&self) -> usize {
        (self.fill + self.mean - self.capacity).max(0.0) as usize & !7
    }

    pub(super) fn spend(&mut self, bits: usize) {
        self.fill += self.mean - bits as f64;
    }

    /// Bits in hand after the last block.
    pub(super) fn fill(&self) -> f64 {
        self.fill
    }
}

/// How many bits a frame takes at different prices, as far as worked out.
#[derive(Default)]
pub(super) struct BitCurve {
    /// Bits by whole steps of the price's log2.
    points: Vec<(i32, f32)>,
}

impl BitCurve {
    pub(super) fn clear(&mut self) {
        self.points.clear();
    }

    fn point(&mut self, step: i32, elements: &[Element]) -> f32 {
        if let Some(&(_, bits)) = self.points.iter().find(|(s, _)| *s == step) {
            return bits;
        }
        let price = (step as f32).exp2();
        let bits = elements
            .iter()
            .flat_map(|e| e.channels.iter().map(|c| (c, &e.layout.offsets)))
            .map(|(channel, offsets)| channel.entropy(offsets, price))
            .sum();
        self.points.push((step, bits));
        bits
    }

    /// Bits at a price given in log2, before correction.
    fn bits(&mut self, price: f32, elements: &[Element]) -> f64 {
        let step = price.floor();
        let low = self.point(step as i32, elements);
        let high = self.point(step as i32 + 1, elements);
        f64::from(low + (high - low) * (price - step))
    }
}

/// The next price to try, in log2, when a frame is too big at `price`, having
/// started from `planned`. The steps grow, and at an infinite price nothing is
/// sent, so this ends.
pub(super) fn raise(planned: f32, price: f32) -> f32 {
    let next = price + (0.5 * (price - planned)).max(0.25);
    if next > HIGHEST_PRICE + 20.0 {
        f32::INFINITY
    } else {
        next
    }
}

pub(super) struct RateControl {
    /// log2 of the price the next frame is coded at.
    price: f32,
    /// What estimates must be multiplied by, learned from past frames.
    correction: f64,
    /// `None` for a constant quality.
    reservoir: Option<Reservoir>,
    /// The format's limit for one block.
    most_bits: usize,
}

impl RateControl {
    pub(super) fn new(settings: &AacSettings, format: &Format) -> RateControl {
        let price = match settings.rate {
            AacRate::Quality(quality) => QUALITY_PRICES.0 + (QUALITY_PRICES.1 - QUALITY_PRICES.0) * quality,
            AacRate::Constant(_) => 0.0,
        };
        RateControl {
            price,
            correction: 1.1,
            reservoir: Reservoir::new(settings, format),
            most_bits: format.most_bits(),
        }
    }

    /// log2 of the price of a bit.
    pub(super) fn price(&self) -> f32 {
        self.price
    }

    /// Most bits the next block may have.
    pub(super) fn room(&self) -> usize {
        self.reservoir.as_ref().map_or(self.most_bits, |r| r.room().min(self.most_bits))
    }

    /// Fewest bits the next block must have, padding included.
    pub(super) fn least_bits(&self) -> usize {
        self.reservoir.as_ref().map_or(0, |r| r.least_bits().min(self.most_bits))
    }

    /// Bits in hand after the last block, for a constant rate.
    #[cfg(test)]
    pub(super) fn fill(&self) -> Option<f64> {
        self.reservoir.as_ref().map(Reservoir::fill)
    }

    /// Account for a finished block.
    pub(super) fn spend(&mut self, bits: usize) {
        if let Some(reservoir) = &mut self.reservoir {
            reservoir.spend(bits);
        }
    }

    /// See how far the estimate for a frame was off.
    pub(super) fn learn(&mut self, used: usize, price: f32, frame: &mut Frame) {
        if self.reservoir.is_none() || !price.is_finite() {
            return;
        }
        let estimate = frame.curve.bits(price, &frame.elements);
        if estimate > MEANINGFUL_BITS {
            let ratio = (used as f64 / estimate).clamp(0.5, 3.0);
            self.correction += LEARNING * (ratio - self.correction);
        }
    }

    /// Find the lowest price at which the frames to come, the next one first,
    /// fit into the bits there will be.
    pub(super) fn plan(&mut self, frames: &mut VecDeque<Frame>) {
        let Some(reservoir) = &self.reservoir else {
            return;
        };
        let mut affordable = |price: f32| {
            let mut fill = reservoir.fill;
            for frame in frames.iter_mut() {
                let bits = frame.curve.bits(price, &frame.elements) * self.correction;
                fill += reservoir.mean - bits;
                if fill < 0.0 || bits > self.most_bits as f64 {
                    return false;
                }
                fill = fill.min(reservoir.capacity);
            }
            fill >= reservoir.capacity * FULL_AFTER_PLAN
        };
        // Whole steps from the last price on, whose bits are likely known,
        // then ever smaller ones.
        let mut high = self.price.round();
        let mut low;
        if affordable(high) {
            loop {
                low = high - 1.0;
                if low < LOWEST_PRICE || !affordable(low) {
                    break;
                }
                high = low;
            }
        } else {
            loop {
                low = high;
                high += 1.0;
                if high > HIGHEST_PRICE || affordable(high) {
                    break;
                }
            }
        }
        for _ in 0..6 {
            let middle = 0.5 * (low + high);
            if affordable(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        self.price = high;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(rate: AacRate) -> AacSettings {
        AacSettings { sample_rate: 48000, channels: 2, rate, bandwidth: None }
    }

    #[test]
    fn a_raised_price_ends_at_infinity() {
        for planned in [LOWEST_PRICE, 0.0, HIGHEST_PRICE] {
            let mut price = planned;
            let mut steps = 0;
            while price.is_finite() {
                let next = raise(planned, price);
                assert!(next > price);
                price = next;
                steps += 1;
            }
            assert!(steps < 25, "{steps} steps from {planned}");
        }
    }

    #[test]
    fn the_reservoir_stays_within_the_formats_buffer() {
        for rate in [24_000, 128_000, 400_000, 576_000, 1_000_000] {
            let settings = settings(AacRate::Constant(rate));
            let format = Format::new(&settings).unwrap();
            let reservoir = Reservoir::new(&settings, &format).unwrap();
            assert!(reservoir.mean + reservoir.capacity <= 12288.0, "{rate}");
            assert!(reservoir.fill <= reservoir.capacity && reservoir.fill >= 0.0);
            // Padding to the least there must be never takes more than there
            // may be.
            assert!(reservoir.least_bits() <= reservoir.room());
        }
        let settings = settings(AacRate::Quality(0.5));
        assert!(Reservoir::new(&settings, &Format::new(&settings).unwrap()).is_none());
    }

    #[test]
    fn more_rate_or_quality_never_narrows_the_band() {
        let width = |rate| {
            let settings = settings(rate);
            bandwidth(&settings, &Format::new(&settings).unwrap())
        };
        let by_rate: Vec<u32> = (12..=500).map(|k| width(AacRate::Constant(k * 1000))).collect();
        assert!(by_rate.is_sorted() && by_rate[0] < 10_000 && by_rate[488] == FULL_BANDWIDTH);
        let by_quality: Vec<u32> = (0..=100).map(|q| width(AacRate::Quality(q as f32 / 100.0))).collect();
        assert!(by_quality.is_sorted() && by_quality[100] == FULL_BANDWIDTH);
    }
}
