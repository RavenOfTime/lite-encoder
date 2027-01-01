//! The curves that records, FM radio and some CDs are made with, and the way back.

use std::f64::consts::TAU;

use super::biquad::{Biquad, Response, Width};

/// Whose curve it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Curve {
    Columbia,
    Emi,
    Bsi,
    Riaa,
    /// 50 and 15 microseconds.
    Cd,
    /// Radio with 50 or 75 microseconds.
    Fm50,
    Fm75,
    /// The same as a shelf that is right at the top, too.
    Shelf50,
    Shelf75,
}

/// How often a time constant of so many microseconds turns.
fn hertz(microseconds: f64) -> f64 {
    1e6 / (TAU * microseconds)
}

/// Puts a curve on sound, or takes it away.
pub struct Emphasis {
    filters: Vec<Biquad>,
    gain: f64,
}

impl Emphasis {
    /// `is_production` is what the studio did, and without it the sound becomes
    /// what it was before. The lowest and highest frequencies of the curves are
    /// those in the standards; how they are made is what ffmpeg was measured to do.
    pub fn new(channels: usize, rate: u32, curve: Curve, is_production: bool) -> Self {
        // The zero and the poles of the way back, in Hz.
        let (zeros, poles) = match curve {
            Curve::Columbia => ([500.0], [100.0, 1590.0]),
            Curve::Emi => ([500.0], [70.0, 2500.0]),
            Curve::Bsi => ([353.0], [50.0, 3180.0]),
            Curve::Riaa => ([hertz(318.0)], [hertz(3180.0), hertz(75.0)]),
            Curve::Cd => ([hertz(15.0)], [hertz(50.0), 500.0 * hertz(50.0)]),
            Curve::Fm50 => ([20.0 * hertz(50.0)], [hertz(50.0), 50.0 * hertz(50.0)]),
            Curve::Fm75 => ([20.0 * hertz(75.0)], [hertz(75.0), 50.0 * hertz(75.0)]),
            Curve::Shelf50 => return Self::shelf(channels, rate, 50.0, 4750.0, is_production),
            Curve::Shelf75 => return Self::shelf(channels, rate, 75.0, 3269.0, is_production),
        };
        let top = (0.45 * f64::from(rate)).min(21_000.0);
        let end = Biquad::new(channels, rate, Response::LowPass, top, Width::Quality(0.707));
        let curve = match is_production {
            true => Biquad::analog(channels, rate, &poles, &zeros),
            false => Biquad::analog(channels, rate, &zeros, &poles),
        };
        // 1 kHz stays as loud as it is.
        let gain = 1.0 / curve.gain_at(1000.0, rate);
        Emphasis { filters: vec![curve, end], gain }
    }

    fn shelf(channels: usize, rate: u32, time: f64, slope: f64, is_production: bool) -> Self {
        let corner = hertz(time);
        let rate_of = f64::from(rate);
        // As much as one pole would take away at the highest frequency.
        let gain = 1.0_f64.hypot(rate_of / 2.0 / corner);
        let frequency = corner * (gain - 1.0).sqrt();
        // Measured at several rates: with this one it is close to one pole below.
        let quality = (rate_of / slope + 19.5).powf(-0.25);
        let decibels = 20.0 * gain.log10() * if is_production { 1.0 } else { -1.0 };
        let response = Response::HighShelf(decibels);
        let filter = Biquad::new(channels, rate, response, frequency, Width::Quality(quality));
        Emphasis { filters: vec![filter], gain: 1.0 }
    }

    /// The next samples of all channels, with these gains in front and behind.
    pub fn process(&mut self, samples: &mut [f32], gain: f64) {
        let gain = (self.gain * gain) as f32;
        samples.iter_mut().for_each(|sample| *sample *= gain);
        for filter in &mut self.filters {
            filter.process(samples, 1.0, |_| true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_way_back_is_the_way_back() {
        for curve in [Curve::Columbia, Curve::Riaa, Curve::Cd, Curve::Fm50, Curve::Shelf75] {
            let mut filters = [true, false].map(|way| Emphasis::new(1, 48_000, curve, way));
            for frequency in [50.0, 400.0, 1000.0, 5000.0] {
                let gains = filters.each_ref().map(|filter| {
                    let each = filter.filters.iter().map(|own| own.gain_at(frequency, 48_000));
                    filter.gain * each.product::<f64>()
                });
                assert!((gains[0] * gains[1] - 1.0).abs() < 0.01, "{curve:?} {frequency}: {gains:?}");
            }
            let mut samples = [1.0, 0.0, 0.0];
            filters[0].process(&mut samples, 1.0);
            assert!(samples[0] != 1.0);
        }
        // What records have: 50 Hz is 17 dB below 1 kHz.
        let riaa = Emphasis::new(1, 48_000, Curve::Riaa, true);
        let bass = 20.0 * (riaa.gain * riaa.filters[0].gain_at(50.0, 48_000)).log10();
        assert!((bass + 16.95).abs() < 0.05, "{bass}");
    }
}
