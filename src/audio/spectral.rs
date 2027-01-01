//! What the spectrum of a piece of sound is like, in a few numbers.
//!
//! The measures are those of G. Peeters, "A large set of audio features for
//! sound description" (IRCAM, 2004). Their scales are what ffmpeg was measured to
//! give.

use super::fourier::RealFft;

/// The measures of one piece.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpectrumFacts {
    /// Of the strengths of all frequencies.
    pub mean: f64,
    pub variance: f64,
    /// Where the middle of it is, in Hz, and how far it reaches around that.
    pub centroid: f64,
    pub spread: f64,
    pub skewness: f64,
    pub kurtosis: f64,
    pub entropy: f64,
    /// The geometric mean for the other one, which is 1 for noise and 0 for tones.
    pub flatness: f64,
    pub crest: f64,
    /// How much it is unlike the last piece.
    pub flux: f64,
    pub slope: f64,
    pub decrease: f64,
    /// 85% are below this, in Hz.
    pub rolloff: f64,
}

/// Measures one channel.
pub struct SpectrumMeter {
    fourier: RealFft,
    window: Vec<f32>,
    hop: usize,
    rate: f64,
    piece: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    strengths: Vec<f64>,
    last: Vec<f64>,
}

impl SpectrumMeter {
    /// The length of the window has to be a power of two. With each piece it goes on
    /// by `hop` samples.
    pub fn new(window: &[f64], hop: usize, rate: u32) -> Self {
        let length = window.len();
        SpectrumMeter {
            fourier: RealFft::new(length),
            window: window.iter().map(|height| *height as f32).collect(),
            hop: hop.min(length),
            rate: f64::from(rate),
            piece: vec![0.0; length],
            re: vec![0.0; length / 2 + 1],
            im: vec![0.0; length / 2 + 1],
            strengths: vec![0.0; length / 2],
            last: vec![0.0; length / 2],
        }
    }

    /// Move on by these samples and measure the last ones. Silence follows where there are
    /// fewer than usual, which is after the end.
    pub fn measure(&mut self, samples: impl Iterator<Item = f32>) -> SpectrumFacts {
        let length = self.window.len();
        self.piece.copy_within(self.hop.., 0);
        let samples = samples.chain(std::iter::repeat(0.0));
        for (place, sample) in self.piece[length - self.hop..].iter_mut().zip(samples) {
            *place = sample;
        }
        let windowed: Vec<f32> =
            self.piece.iter().zip(&self.window).map(|(sample, height)| sample * height).collect();
        self.fourier.forward(&windowed, &mut self.re, &mut self.im);
        std::mem::swap(&mut self.strengths, &mut self.last);
        for (strength, (re, im)) in self.strengths.iter_mut().zip(self.re.iter().zip(&self.im)) {
            *strength = f64::from(re.hypot(*im)) / length as f64;
        }
        self.facts()
    }

    fn facts(&self) -> SpectrumFacts {
        let all = &self.strengths;
        let count = all.len() as f64;
        let step = self.rate / (2.0 * count);
        let sum: f64 = all.iter().sum();
        let mean = sum / count;
        let part = |value: f64, of: f64| if of > 0.0 { value / of } else { 0.0 };
        let moment = |middle: f64, power: i32| -> f64 {
            let far = |place: usize| (place as f64 * step - middle).powi(power);
            all.iter().enumerate().map(|(place, strength)| far(place) * strength).sum()
        };
        let centroid = part(moment(0.0, 1), sum);
        let spread = part(moment(centroid, 2), sum).sqrt();
        let logs = |least: f64| all.iter().map(move |strength| (strength + least).ln());
        let used = all.iter().filter(|strength| **strength > 0.0);
        let changes = all.iter().zip(&self.last).map(|(now, last)| (now - last).powi(2));
        // The middle is half a step beside the real one, as in ffmpeg.
        let middle = count / 2.0;
        let places = || (0..all.len()).map(|place| (place as f64 - middle) / middle);
        let slope: f64 = places().zip(all).map(|(place, strength)| place * (strength - mean)).sum();
        let decrease: f64 = all
            .iter()
            .enumerate()
            .skip(1)
            .map(|(place, strength)| (strength - all[0]) / place as f64)
            .sum();
        let mut below = 0.0;
        let last = all.iter().position(|strength| {
            below += strength;
            below >= 0.85 * sum
        });
        SpectrumFacts {
            mean,
            variance: all.iter().map(|strength| (strength - mean).powi(2)).sum::<f64>() / count,
            centroid,
            spread,
            skewness: part(moment(centroid, 3), sum * spread.powi(3)),
            kurtosis: part(moment(centroid, 4), sum * spread.powi(4)),
            entropy: -used.map(|strength| strength * strength.ln()).sum::<f64>() / count.ln(),
            flatness: part((logs(f64::from(f32::EPSILON)).sum::<f64>() / count).exp(), mean),
            crest: part(all.iter().copied().fold(0.0, f64::max), mean),
            flux: changes.sum::<f64>().sqrt(),
            slope: slope / places().map(|place| place * place).sum::<f64>(),
            decrease: part(decrease, sum - all[0]),
            rolloff: last.unwrap_or(0) as f64 * step,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn a_tone_is_where_it_sounds() {
        let window: Vec<f64> = (0..256).map(|n| 0.5 - 0.5 * (TAU * n as f64 / 255.0).cos()).collect();
        let mut meter = SpectrumMeter::new(&window, 128, 8000);
        let tone = |n: usize| (TAU * 1000.0 * n as f64 / 8000.0).sin() as f32;
        meter.measure((0..128).map(tone));
        let facts = meter.measure((128..256).map(tone));
        assert!((facts.centroid - 1000.0).abs() < 2.0, "{facts:?}");
        assert!(facts.spread < 100.0 && facts.crest > 50.0 && facts.flatness < 0.1, "{facts:?}");
        let silent = SpectrumMeter::new(&window, 128, 8000).measure((0..128).map(|_| 0.0));
        assert_eq!((silent.centroid, silent.flatness, silent.rolloff), (0.0, 0.0, 0.0));
    }
}
