//! Less of the hiss of "s" and "sh".

/// What a [`Deesser`] does, each from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Deessing {
    /// How little hiss is enough. With 0 none is.
    pub intensity: f64,
    /// How much of the hiss stays at least: 1 for all of it, and 48 decibels less
    /// for 0.
    pub least: f64,
    /// How much of the sound below the hiss is left alone.
    pub kept: f64,
}

/// Makes what is high quieter while there is much of it.
///
/// Hiss moves fastest, so how far each sample is off the line through its two
/// neighbours tells how much there is. The levels at which it sets in were chosen
/// to be near those of ffmpeg.
pub struct Deesser {
    /// From where on it is too much.
    limit: f64,
    most: f64,
    /// How fast the low part follows.
    speed: f64,
    /// How much of the way the measure goes up and down with each sample.
    rise: f64,
    fall: f64,
    lanes: Vec<Lane>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Lane {
    before: [f64; 2],
    low: f64,
    hiss: f64,
}

impl Deesser {
    pub fn new(channels: usize, rate: u32, deessing: Deessing) -> Self {
        let Deessing { intensity, least, kept } = deessing;
        let rate = f64::from(rate);
        // The same sound bends less from one sample to the next at a higher rate.
        let bend = (44_100.0 / rate).powi(2);
        let part = |seconds: f64| 1.0 - (-1.0 / (seconds * rate)).exp();
        Deesser {
            limit: 0.0065 * bend * intensity.max(1e-9).powf(-2.7),
            most: 10_f64.powf((1.0 - least) * 48.0 / 20.0),
            speed: 1.0 - (1.0 - kept * kept / 2.0).powf(44_100.0 / rate),
            rise: part(0.0003),
            fall: part(0.004),
            lanes: vec![Lane::default(); channels.max(1)],
        }
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        let Deesser { limit, most, speed, rise, fall, .. } = *self;
        for frame in samples.chunks_exact_mut(self.lanes.len()) {
            for (sample, lane) in frame.iter_mut().zip(&mut self.lanes) {
                let now = f64::from(*sample);
                let bend = (now - 2.0 * lane.before[0] + lane.before[1]).abs();
                lane.before = [now, lane.before[0]];
                lane.hiss += (bend - lane.hiss) * if bend > lane.hiss { rise } else { fall };
                lane.low += (now - lane.low) * speed;
                if lane.hiss.abs() < 1e-30 {
                    lane.hiss = 0.0;
                }
                if lane.low.abs() < 1e-30 {
                    lane.low = 0.0;
                }
                let over = lane.hiss / limit;
                if over > 1.0 {
                    let part = (over * over).min(most);
                    *sample = (lane.low + (now - lane.low) / part) as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How much quieter a tone gets, in decibels.
    fn less(deessing: Deessing, rate: u32, frequency: f64, level: f64) -> f64 {
        let turn = std::f64::consts::TAU * frequency / f64::from(rate);
        let tone = |n: u32| ((f64::from(n) * turn).sin() * level) as f32;
        let mut samples: Vec<f32> = (0..rate / 2).map(tone).collect();
        let power = |samples: &[f32]| -> f64 { samples.iter().map(|s| f64::from(*s).powi(2)).sum() };
        let half = samples.len() / 2;
        let before = power(&samples[half..]);
        Deesser::new(1, rate, deessing).process(&mut samples);
        10.0 * (before / power(&samples[half..])).log10()
    }

    #[test]
    fn hiss_goes_and_vowels_stay() {
        let deessing = Deessing { intensity: 0.6, least: 0.5, kept: 0.5 };
        for rate in [44_100, 96_000] {
            assert!(less(deessing, rate, 300.0, 0.5) < 0.01, "{rate}");
            assert!(less(deessing, rate, 8000.0, 0.5) > 12.0, "{rate}");
            assert!(less(deessing, rate, 5000.0, 0.01) < 0.01, "{rate}");
        }
        // All of it goes down by 24 decibels when nothing is left alone.
        let all = less(Deessing { kept: 0.0, ..deessing }, 48_000, 9000.0, 0.5);
        assert!((all - 24.0).abs() < 0.2, "{all}");
        assert_eq!(less(Deessing { intensity: 0.0, ..deessing }, 48_000, 9000.0, 0.5), 0.0);
        assert_eq!(less(Deessing { least: 1.0, ..deessing }, 48_000, 9000.0, 0.5), 0.0);
    }
}
