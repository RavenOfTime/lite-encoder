//! Answers to a single sample for a [`Convolver`](super::Convolver) that make each
//! frequency as loud as it is wanted, and all of them equally late.

use std::f64::consts::{PI, TAU};

use super::fourier::RealFft;

/// The bands of [`band_answer`]: half an octave each, but for the first and the
/// last one.
pub const BANDS: usize = 18;

/// How many samples it makes the sound late.
pub const BAND_DELAY: usize = 4095;

/// Where a band ends and the next one starts, in half octaves around the A of
/// 440 Hz. The bands are called after these frequencies, though they end there.
fn band_edge(number: usize) -> f64 {
    440.0 * 2.0_f64.powf((6.0 * number as f64 - 33.0) / 12.0)
}

/// Bessel's function I0, as Kaiser's window needs it.
fn bessel(x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..60 {
        term *= (x / 2.0 / f64::from(n)).powi(2);
        sum += term;
    }
    sum
}

/// Makes each band so many times as loud. The steps between them are as steep as
/// Kaiser's window with a stop band of 96 dB allows.
pub fn band_answer(rate: u32, gains: &[f64; BANDS]) -> Vec<f32> {
    const BETA: f64 = 9.62;
    let half = BAND_DELAY as f64;
    let edges: Vec<(f64, f64)> = (0..BANDS - 1)
        .map(|number| (band_edge(number) / f64::from(rate), gains[number] - gains[number + 1]))
        .filter(|(edge, step)| *edge < 0.5 && *step != 0.0)
        .collect();
    // What is above the highest band that this rate has.
    let last = (0..BANDS - 1).take_while(|number| 2.0 * band_edge(*number) < f64::from(rate)).count();
    let one = |n: f64| {
        if n == 0.0 {
            return gains[last] + edges.iter().map(|(edge, step)| step * 2.0 * edge).sum::<f64>();
        }
        let window = bessel(BETA * (1.0 - (n / half).powi(2)).max(0.0).sqrt()) / bessel(BETA);
        edges.iter().map(|(edge, step)| step * (TAU * edge * n).sin()).sum::<f64>() / (PI * n) * window
    };
    let right: Vec<f32> = (0..=BAND_DELAY).map(|n| one(n as f64) as f32).collect();
    right.iter().skip(1).rev().chain(&right).copied().collect()
}

/// The windows that [`curve_answer`] can be cut out with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Taper {
    /// The factors of a sum of cosines.
    Cosines([f64; 4]),
    /// Half of it is flat.
    Tukey,
}

impl Taper {
    pub const NAMES: [(&'static str, Taper); 10] = [
        ("rectangular", Taper::Cosines([1.0, 0.0, 0.0, 0.0])),
        ("hann", Taper::Cosines([0.5, 0.5, 0.0, 0.0])),
        ("hamming", Taper::Cosines([0.53836, 0.46164, 0.0, 0.0])),
        ("blackman", Taper::Cosines([0.42, 0.5, 0.08, 0.0])),
        ("nuttall3", Taper::Cosines([0.40897, 0.5, 0.09103, 0.0])),
        ("mnuttall3", Taper::Cosines([0.424_380_1, 0.497_340_6, 0.078_279_3, 0.0])),
        ("nuttall", Taper::Cosines([0.355_768, 0.487_396, 0.144_232, 0.012_604])),
        ("bnuttall", Taper::Cosines([0.363_581_9, 0.489_177_5, 0.136_599_5, 0.010_641_1])),
        ("bharris", Taper::Cosines([0.35875, 0.48829, 0.14128, 0.01168])),
        ("tukey", Taper::Tukey),
    ];

    /// `place` is 0 in the middle and 1 at the end.
    fn at(self, place: f64) -> f64 {
        match self {
            Taper::Cosines(factors) => {
                let terms = factors.iter().enumerate();
                terms.map(|(n, factor)| factor * (n as f64 * PI * place).cos()).sum()
            }
            Taper::Tukey if place <= 0.5 => 1.0,
            Taper::Tukey => 0.5 + 0.5 * (TAU * (place - 0.5)).cos(),
        }
    }
}

/// The longest transform of [`curve_answer`].
const LONGEST: usize = 1 << 17;

/// Makes each frequency as many times as loud as `gain` says for it, which it is
/// asked for in steps of `accuracy` Hz or less. The sound gets `delay` samples late.
/// `None` if that is too long.
pub fn curve_answer(
    rate: u32,
    delay: usize,
    accuracy: f64,
    taper: Taper,
    mut gain: impl FnMut(f64) -> f64,
) -> Option<Vec<f32>> {
    let delay = delay.max(1);
    let wanted = (f64::from(rate) / accuracy).max((2 * delay + 1) as f64);
    if wanted > LONGEST as f64 {
        return None;
    }
    let length = (wanted.ceil() as usize).next_power_of_two().max(8);
    let mut fourier = RealFft::new(length);
    let step = f64::from(rate) / length as f64;
    let gains: Vec<f32> = (0..fourier.bins()).map(|bin| gain(bin as f64 * step) as f32).collect();
    let mut answer = vec![0.0; length];
    fourier.inverse(&gains, &vec![0.0; gains.len()], &mut answer);
    let part = |n: usize| answer[n] * taper.at(n as f64 / delay as f64) as f32;
    let right: Vec<f32> = (0..=delay).map(part).collect();
    Some(right.iter().skip(1).rev().chain(&right).copied().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gain_at(answer: &[f32], frequency: f64, rate: f64) -> f64 {
        let middle = answer.len() as f64 / 2.0 - 0.5;
        let turned = |(n, part): (usize, &f32)| {
            f64::from(*part) * (TAU * frequency / rate * (n as f64 - middle)).cos()
        };
        answer.iter().enumerate().map(turned).sum()
    }

    #[test]
    fn bands_are_as_loud_as_they_should_be() {
        let mut gains = [1.0; BANDS];
        assert_eq!(band_answer(48_000, &gains).iter().filter(|part| **part != 0.0).count(), 1);
        (gains[4], gains[17]) = (3.0, 0.5);
        for rate in [48_000, 44_100] {
            let answer = band_answer(rate, &gains);
            assert_eq!(answer.len(), 2 * BAND_DELAY + 1);
            for (frequency, wanted) in [(220.0, 3.0), (156.0, 1.0), (311.0, 1.0), (18_000.0, 0.5)] {
                let own = gain_at(&answer, frequency, f64::from(rate));
                assert!((own - wanted).abs() < 1e-3, "{frequency} Hz at {rate}: {own}");
            }
        }
        // At 8 kHz the last bands are not there.
        let answer = band_answer(8000, &gains);
        assert!((gain_at(&answer, 3500.0, 8000.0) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn curves_are_followed() {
        let curve = |frequency: f64| 1.0 / (1.0 + frequency / 1000.0);
        for (_, taper) in Taper::NAMES {
            let answer = curve_answer(16_000, 400, 5.0, taper, curve).unwrap();
            assert_eq!(answer.len(), 801);
            for frequency in [500.0, 1000.0, 5000.0] {
                let own = gain_at(&answer, frequency, 16_000.0);
                assert!((own - curve(frequency)).abs() < 0.01, "{taper:?} {frequency}: {own}");
            }
        }
        assert!(curve_answer(48_000, 1 << 17, 5.0, Taper::Tukey, curve).is_none());
        assert!(curve_answer(48_000, 10, 0.0, Taper::Tukey, curve).is_none());
        assert_eq!(curve_answer(8000, 0, 5.0, Taper::NAMES[1].1, |_| 2.0).unwrap()[1], 2.0);
    }
}
