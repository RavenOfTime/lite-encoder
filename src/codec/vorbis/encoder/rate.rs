//! The price of a bit: how much audible noise one more bit must take away to be
//! worth it.
//!
//! For a quality it is always the same, so that every bit does as much good as
//! any other, and simple sound takes few of them. For an average bit rate it
//! follows slowly what the sound needs.

use super::{VorbisRate, VorbisSettings};

/// log2 of the price for the qualities from -1 to 10. With these, files have
/// about the sizes that users of other encoders expect.
const PRICES: [f32; 12] = [-1.2, -3.7, -4.6, -5.3, -5.9, -6.5, -7.7, -9.0, -10.1, -11.3, -13.6, -17.2];

/// The bits of a block grow by this power of the price, near enough: about 13
/// % when it is two thirds.
const BITS_BY_PRICE: f64 = -0.18;
/// Bits per sample that an ordinary channel takes at a price of 1.
const USUAL_BITS: f64 = 0.42;
/// Seconds of ordinary sound that weigh as much as what has been heard, and for
/// how long that is remembered.
const EXPECTED_SECONDS: f64 = 0.3;
const REMEMBERED_SECONDS: f64 = 12.0;
/// In how many seconds bits left over, or spent too many, are made up for.
const EVEN_SECONDS: f64 = 3.0;
/// The lowest and highest price of an average rate.
const LIMITS: (f64, f64) = (-26.0, 14.0);

pub(super) struct RateControl {
    /// log2.
    price: f32,
    average: Option<Average>,
}

/// What an average bit rate has to go by.
struct Average {
    sample_rate: f64,
    /// Bits for a sample of all channels.
    wanted: f64,
    /// Bits not spent so far.
    saved: f64,
    /// Bits for a sample at a price of 1, by what was heard, and how many samples
    /// that was.
    needed: f64,
    heard: f64,
}

impl RateControl {
    pub(super) fn new(settings: &VorbisSettings, channels: usize) -> RateControl {
        match settings.rate {
            VorbisRate::Quality(quality) => {
                let place = (quality + 1.0).clamp(0.0, 11.0);
                let below = (place as usize).min(10);
                let price = PRICES[below] + (PRICES[below + 1] - PRICES[below]) * (place - below as f32);
                RateControl { price, average: None }
            }
            VorbisRate::Average(rate) => {
                let sample_rate = f64::from(settings.sample_rate);
                let average = Average {
                    sample_rate,
                    wanted: f64::from(rate) / sample_rate,
                    saved: 0.0,
                    needed: USUAL_BITS * channels as f64,
                    heard: EXPECTED_SECONDS * sample_rate,
                };
                RateControl { price: average.price(), average: Some(average) }
            }
        }
    }

    /// The price of a bit for the next block.
    pub(super) fn price(&self) -> f32 {
        self.price.exp2()
    }

    /// Account for a block of so many bits and samples.
    pub(super) fn spend(&mut self, bits: usize, samples: usize) {
        let Some(average) = &mut self.average else { return };
        let (bits, samples) = (bits as f64, samples as f64);
        average.saved += average.wanted * samples - bits;
        let needed = bits / samples * (-BITS_BY_PRICE * f64::from(self.price)).exp2();
        average.heard = (average.heard + samples).min(REMEMBERED_SECONDS * average.sample_rate);
        average.needed += (needed - average.needed) * samples / average.heard;
        self.price = average.price();
    }
}

impl Average {
    fn price(&self) -> f32 {
        let extra = self.saved / (EVEN_SECONDS * self.sample_rate);
        let wanted = self.wanted + extra.clamp(-0.5 * self.wanted, self.wanted);
        ((wanted / self.needed).log2() / BITS_BY_PRICE).clamp(LIMITS.0, LIMITS.1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::ChannelLayout;

    fn control(rate: VorbisRate) -> RateControl {
        RateControl::new(&VorbisSettings { sample_rate: 48_000, layout: ChannelLayout::Stereo, rate }, 2)
    }

    #[test]
    fn a_better_quality_has_a_lower_price() {
        let prices: Vec<f32> = (-10..=100).map(|q| control(VorbisRate::Quality(q as f32 / 10.0)).price()).collect();
        assert!(prices.windows(2).all(|pair| pair[0] > pair[1]), "{prices:?}");
        // The last digit depends on the system.
        let is_near = |price: f32, wanted: f32| (price / wanted.exp2() - 1.0).abs() < 1e-6;
        assert!(is_near(prices[0], PRICES[0]) && is_near(prices[110], PRICES[11]), "{prices:?}");
    }

    /// Sound that takes far more or fewer bits than expected, and changes,
    /// still comes out at the rate asked for.
    #[test]
    fn an_average_rate_is_kept() {
        for rate in [48_000, 128_000, 320_000] {
            for needed in [0.2, 1.0, 3.0] {
                let mut control = control(VorbisRate::Average(rate));
                let mut total = 0.0;
                for block in 0..2000 {
                    let needed = needed * if block / 300 % 2 == 0 { 1.0 } else { 1.5 };
                    let bits = needed * 1024.0 * f64::from(control.price()).powf(-0.22);
                    control.spend(bits as usize, 1024);
                    total += bits;
                }
                let got = total / (2000.0 * 1024.0) * 48_000.0;
                assert!((got / f64::from(rate) - 1.0).abs() < 0.02, "{got} for {rate}");
            }
        }
    }
}
