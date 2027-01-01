//! Filters of second order: they make some frequencies louder or quieter.

use std::f64::consts::{LN_2, PI, SQRT_2, TAU};

/// What a [`Biquad`] does around its frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Response {
    /// What is above goes.
    LowPass,
    /// What is below goes.
    HighPass,
    /// The same with half as steep a slope. They have no width.
    GentleLowPass,
    GentleHighPass,
    /// Only what is around the frequency stays. The skirt has the same height for
    /// each quality in the second one, and in the first one the peak has.
    BandPass,
    BandPassSkirt,
    /// What is around the frequency goes.
    BandReject,
    /// Everything stays as loud, but some of it comes later.
    AllPass,
    GentleAllPass,
    /// So many decibels more around the frequency, below it or above it.
    Peak(f64),
    LowShelf(f64),
    HighShelf(f64),
    /// So many decibels more below it and less above it.
    Tilt(f64),
    /// Shelves that are half as steep.
    GentleLowShelf(f64),
    GentleHighShelf(f64),
    GentleTilt(f64),
    /// Shelves that are not as wide for the same number.
    Bass(f64),
    Treble(f64),
}

/// How wide the change is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Width {
    Quality(f64),
    Octaves(f64),
    Hertz(f64),
    /// Of a shelf: 1 is the steepest without a bump.
    Slope(f64),
}

/// A filter with two poles and two zeros for interleaved samples. The formulas
/// are those of Robert Bristow-Johnson's "Cookbook formulae for audio equalizer
/// biquad filter coefficients".
#[derive(Debug, Clone)]
pub struct Biquad {
    ahead: [f64; 3],
    back: [f64; 2],
    /// For each channel, what the samples so far add to the next two.
    state: Vec<[f64; 2]>,
}

impl Biquad {
    /// `frequency` is taken to be below half the sample rate.
    pub fn new(channels: usize, rate: u32, response: Response, frequency: f64, width: Width) -> Self {
        let rate = f64::from(rate);
        let turn = TAU * frequency.clamp(rate * 1e-6, rate * 0.4999) / rate;
        let (sin, cos) = turn.sin_cos();
        let gain = match response {
            Response::Peak(gain)
            | Response::LowShelf(gain)
            | Response::HighShelf(gain)
            | Response::GentleLowShelf(gain)
            | Response::GentleHighShelf(gain)
            | Response::Bass(gain)
            | Response::Treble(gain) => gain,
            // It is a shelf of twice the height, and all of it is lower.
            Response::Tilt(gain) | Response::GentleTilt(gain) => 2.0 * gain,
            _ => 0.0,
        };
        // The square root of the gain.
        let root = 10_f64.powf(gain / 40.0);
        let spread = match width {
            Width::Quality(quality) => sin / (2.0 * quality.max(1e-9)),
            Width::Hertz(hertz) => sin * hertz.max(1e-9) / (2.0 * frequency.max(1e-9)),
            Width::Octaves(octaves) => sin * (LN_2 / 2.0 * octaves * turn / sin).sinh(),
            Width::Slope(slope) => {
                let part = (root + 1.0 / root) * (1.0 / slope.max(1e-9) - 1.0) + 2.0;
                sin / 2.0 * part.max(0.0).sqrt()
            }
        };
        let shelf = |sign: f64| {
            let (more, less) = (root + 1.0, root - 1.0);
            let side = match response {
                // The cookbook has 2 here. This is how steep the shelves of ffmpeg's
                // `bass` and `treble` were measured to be, and people know their
                // numbers.
                Response::Bass(_) | Response::Treble(_) => SQRT_2 * root.sqrt() * spread,
                _ => 2.0 * root.sqrt() * spread,
            };
            let ahead = [
                root * (more - sign * less * cos + side),
                sign * 2.0 * root * (less - sign * more * cos),
                root * (more - sign * less * cos - side),
            ];
            let back = [
                more + sign * less * cos + side,
                sign * -2.0 * (less + sign * more * cos),
                more + sign * less * cos - side,
            ];
            (ahead, back)
        };
        // One pole and one zero: the gain is `ahead[1] / back[1]` at the bottom and
        // that of the others at the top.
        let corner = (turn / 2.0).tan();
        let gentle = |ahead: [f64; 2], back: [f64; 2]| {
            let turned = |[top, bottom]: [f64; 2]| {
                [top + bottom * corner, bottom * corner - top, 0.0]
            };
            (turned(ahead), turned(back))
        };
        let whole = [1.0 + spread, -2.0 * cos, 1.0 - spread];
        let (ahead, back) = match response {
            Response::LowPass => {
                let part = (1.0 - cos) / 2.0;
                ([part, 2.0 * part, part], whole)
            }
            Response::HighPass => {
                let part = (1.0 + cos) / 2.0;
                ([part, -2.0 * part, part], whole)
            }
            Response::GentleLowPass => {
                let rest = (-turn).exp();
                ([1.0 - rest, 0.0, 0.0], [1.0, -rest, 0.0])
            }
            Response::GentleHighPass => {
                let rest = (-turn).exp();
                let part = (1.0 + rest) / 2.0;
                ([part, -part, 0.0], [1.0, -rest, 0.0])
            }
            Response::Peak(_) => (
                [1.0 + spread * root, -2.0 * cos, 1.0 - spread * root],
                [1.0 + spread / root, -2.0 * cos, 1.0 - spread / root],
            ),
            Response::BandPass => ([spread, 0.0, -spread], whole),
            Response::BandPassSkirt => ([sin / 2.0, 0.0, -sin / 2.0], whole),
            Response::BandReject => ([1.0, -2.0 * cos, 1.0], whole),
            Response::AllPass => ([1.0 - spread, -2.0 * cos, 1.0 + spread], whole),
            Response::GentleAllPass => gentle([-1.0, 1.0], [1.0, 1.0]),
            Response::LowShelf(_) | Response::Bass(_) | Response::Tilt(_) => shelf(1.0),
            Response::HighShelf(_) | Response::Treble(_) => shelf(-1.0),
            Response::GentleLowShelf(_) | Response::GentleTilt(_) => {
                gentle([1.0, root], [1.0, 1.0 / root])
            }
            Response::GentleHighShelf(_) => gentle([root * root, root], [1.0, root]),
        };
        let share = match response {
            Response::Tilt(_) | Response::GentleTilt(_) => 1.0 / root,
            _ => 1.0,
        };
        Self::of(channels, ahead.map(|part| part * share), back)
    }

    /// A filter of continuous sound with these zeros and poles, at most two each,
    /// in Hz. They are where they were, only bent like the frequencies by the way
    /// from there to samples.
    pub fn analog(channels: usize, rate: u32, zeros: &[f64], poles: &[f64]) -> Self {
        let step = 2.0 * f64::from(rate);
        let part = |places: &[f64]| {
            let by = |number: usize| places.get(number).map_or(0.0, |place| step / (TAU * place));
            let (sum, both) = (by(0) + by(1), by(0) * by(1));
            [1.0 + sum + both, 2.0 - 2.0 * both, 1.0 - sum + both]
        };
        Self::of(channels, part(zeros), part(poles))
    }

    /// The same filter with another volume, so that the lowest frequencies stay as
    /// they are. If none of them are left, it is this one.
    pub fn normal(mut self) -> Self {
        let gain = self.ahead.iter().sum::<f64>() / (1.0 + self.back[0] + self.back[1]);
        if gain.abs() > 1e-6 {
            self.ahead = self.ahead.map(|part| part / gain);
        }
        self
    }

    /// `ahead` belongs to the samples that come in and `back` to those that went
    /// out, from the newest one on.
    pub fn of(channels: usize, ahead: [f64; 3], back: [f64; 3]) -> Self {
        Biquad {
            ahead: ahead.map(|part| part / back[0]),
            back: [back[1] / back[0], back[2] / back[0]],
            state: vec![[0.0; 2]; channels.max(1)],
        }
    }

    /// The same filter for another sample rate, where this one is for `from`.
    pub(super) fn at_rate(&self, from: f64, to: f64) -> Self {
        // Seen as a filter of continuous sound: s is (z - 1) / (z + 1).
        // The way back is the same.
        let map = |[a, b, c]: [f64; 3]| [a + b + c, 2.0 * (a - c), a - b + c];
        let (ahead, back) = (map(self.ahead), map([1.0, self.back[0], self.back[1]]));
        // The corner keeps its frequency, in spite of how that map bends them.
        let corner = (back[0] / back[2]).abs().sqrt();
        let stretch = corner / (corner.atan() * from / to).min(PI / 2.0 - 1e-6).tan();
        let scale = |[a, b, c]: [f64; 3]| [a, b * stretch, c * stretch * stretch];
        Self::of(self.state.len(), map(scale(ahead)), map(scale(back)))
    }

    /// How much louder a frequency gets, as a factor.
    pub fn gain_at(&self, frequency: f64, rate: u32) -> f64 {
        let turn = TAU * frequency / f64::from(rate);
        let size = |parts: [f64; 3]| {
            let sum = |of: fn(f64) -> f64| -> f64 {
                parts.iter().enumerate().map(|(n, part)| part * of(n as f64 * turn)).sum()
            };
            sum(f64::cos).hypot(sum(f64::sin))
        };
        size(self.ahead) / size([1.0, self.back[0], self.back[1]])
    }

    /// The next samples of all channels, `mix` of what the filter makes of them
    /// and the rest as they were. Only those channels change that `is_meant` is
    /// true for.
    pub fn process(&mut self, samples: &mut [f32], mix: f64, is_meant: impl Fn(usize) -> bool) {
        let channels = self.state.len();
        let ([a0, a1, a2], [b1, b2]) = (self.ahead, self.back);
        for (channel, state) in self.state.iter_mut().enumerate().filter(|(n, _)| is_meant(*n)) {
            let [mut next, mut second] = *state;
            for sample in samples.iter_mut().skip(channel).step_by(channels) {
                let old = f64::from(*sample);
                let new = a0 * old + next;
                next = a1 * old - b1 * new + second;
                second = a2 * old - b2 * new;
                *sample = (old + (new - old) * mix) as f32;
            }
            // Numbers near 0 would take a hundred times as long.
            *state = [next, second].map(|part| if part.abs() < 1e-30 { 0.0 } else { part });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    /// How much louder a tone gets, in decibels.
    fn heard(filter: &Biquad, frequency: f64) -> f64 {
        let mut filter = filter.clone();
        let mut samples: Vec<f32> = (0..RATE)
            .map(|n| (TAU * frequency * f64::from(n) / f64::from(RATE)).sin() as f32)
            .collect();
        filter.process(&mut samples, 1.0, |_| true);
        let end = &samples[samples.len() / 2..];
        let power: f64 = end.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>() / end.len() as f64;
        10.0 * (2.0 * power).log10()
    }

    #[test]
    fn tones_get_as_loud_as_they_should() {
        let make = |response, frequency, width| Biquad::new(1, RATE, response, frequency, width);
        let half = Width::Quality(std::f64::consts::FRAC_1_SQRT_2);
        for (filter, frequency, decibels) in [
            (make(Response::LowPass, 1000.0, half), 1000.0, -3.01),
            (make(Response::LowPass, 1000.0, half), 100.0, 0.0),
            (make(Response::HighPass, 1000.0, half), 1000.0, -3.01),
            (make(Response::HighPass, 1000.0, half), 100.0, -40.0),
            (make(Response::Peak(6.0), 1000.0, Width::Octaves(1.0)), 1000.0, 6.0),
            (make(Response::Peak(-12.0), 1000.0, Width::Hertz(200.0)), 1000.0, -12.0),
            (make(Response::LowShelf(9.0), 500.0, Width::Slope(1.0)), 500.0, 4.5),
            (make(Response::LowShelf(9.0), 500.0, Width::Slope(1.0)), 20.0, 9.0),
            (make(Response::HighShelf(-9.0), 500.0, Width::Slope(1.0)), 10_000.0, -9.0),
            (make(Response::BandPass, 1000.0, half), 1000.0, 0.0),
            (make(Response::BandPassSkirt, 1000.0, Width::Quality(2.0)), 1000.0, 6.02),
            (make(Response::BandReject, 1000.0, half), 10.0, 0.0),
            (make(Response::AllPass, 1000.0, half), 700.0, 0.0),
            (make(Response::GentleAllPass, 1000.0, half), 700.0, 0.0),
            (make(Response::GentleLowShelf(6.0), 1000.0, half), 1000.0, 3.0),
            (make(Response::GentleHighShelf(6.0), 1000.0, half), 1000.0, 3.0),
            (make(Response::Tilt(6.0), 1000.0, half), 10.0, 6.0),
            (make(Response::GentleTilt(6.0), 1000.0, half), 1000.0, 0.0),
            (make(Response::LowShelf(6.0), 1000.0, half).normal(), 10.0, 0.0),
            (make(Response::GentleHighPass, 1000.0, half), 10.0, -40.0),
            (make(Response::GentleLowPass, 1000.0, half), 10.0, 0.0),
        ] {
            let made = heard(&filter, frequency);
            assert!((made - decibels).abs() < 0.12, "{frequency}: {made}, not {decibels}");
            let said = 20.0 * filter.gain_at(frequency, RATE).log10();
            assert!((made - said).abs() < 0.05, "{frequency}: {made}, and it says {said}");
        }
    }

    #[test]
    fn channels_are_apart_and_a_part_can_stay() {
        let mut filter = Biquad::new(2, RATE, Response::LowPass, 100.0, Width::Quality(0.7));
        let mut samples = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0];
        filter.process(&mut samples, 1.0, |channel| channel == 1);
        assert_eq!([samples[0], samples[2], samples[4]], [1.0, -1.0, 1.0]);
        assert!(samples[1].abs() < 0.01 && samples[3].abs() < 0.01);
        let mut filter = Biquad::new(1, RATE, Response::LowPass, 100.0, Width::Quality(0.7));
        let mut samples = [1.0];
        filter.process(&mut samples, 0.25, |_| true);
        assert!((samples[0] - 0.75).abs() < 0.001, "{samples:?}");
    }
}
