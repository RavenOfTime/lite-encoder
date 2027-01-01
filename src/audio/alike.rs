//! Less noise by the mean of places that sound alike: "non-local means" of
//! Buades, Coll and Morel, for sound instead of pictures.

use std::collections::VecDeque;

use crate::avx2::{self, Kernel};

/// What an [`AlikeMean`] does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alike {
    /// The more, the more places count that are not quite alike.
    pub strength: f64,
    /// Places are compared from so many samples before to so many behind them.
    pub patch: usize,
    /// So far away, in samples, they are looked for.
    pub reach: usize,
    /// Places whose weight would be below `e^-cut` don't count.
    pub cut: f64,
}

/// Puts the mean of all places nearby that are like it in the place of each
/// sample. What comes out is [`Self::late`] samples late.
pub struct AlikeMean {
    alike: Alike,
    lanes: Vec<Lane>,
}

struct Lane {
    /// Samples from `patch + reach` before the next one to be made.
    samples: Vec<f32>,
    /// How far apart the surroundings of the next sample and of those around it
    /// are, from `reach` before it on.
    apart: Vec<f32>,
    made: VecDeque<f32>,
}

impl AlikeMean {
    pub fn new(channels: usize, alike: Alike) -> Self {
        let alike = Alike { patch: alike.patch.max(1), reach: alike.reach.max(1), ..alike };
        let lane = || Lane {
            // What was before the start is silence, and so is what comes out first.
            samples: vec![0.0; 2 * (alike.patch + alike.reach)],
            apart: vec![0.0; 2 * alike.reach + 1],
            made: VecDeque::new(),
        };
        AlikeMean { alike, lanes: (0..channels.max(1)).map(|_| lane()).collect() }
    }

    pub fn late(&self) -> usize {
        self.alike.patch + self.alike.reach
    }

    /// Append as many samples of all channels as come in.
    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        let channels = self.lanes.len();
        for (channel, lane) in self.lanes.iter_mut().enumerate() {
            lane.samples.extend(samples.iter().skip(channel).step_by(channels));
            lane.work(&self.alike);
        }
        for _ in 0..samples.len() / channels {
            output.extend(self.lanes.iter_mut().map(|lane| lane.made.pop_front().unwrap_or(0.0)));
        }
    }
}

impl Lane {
    fn work(&mut self, alike: &Alike) {
        let Alike { strength, patch, reach, cut } = *alike;
        let around = patch + reach;
        // How fast likeness fades is what ffmpeg was measured to have, so that
        // strengths mean the same.
        let slope = 65_536.0 / (4 * patch + 2) as f64 / strength.sqrt();
        let step = 2 * patch + 1;
        let mut from = 0;
        while self.samples.len() - from > 2 * around {
            let count = step.min(self.samples.len() - from - 2 * around);
            avx2::run(Means {
                samples: &self.samples[from..from + count + 2 * around],
                apart: &mut self.apart,
                patch,
                reach,
                slope: slope as f32,
                cut: cut as f32,
                made: &mut self.made,
            });
            from += count;
        }
        self.samples.drain(..from);
    }
}

/// Makes some samples one after the other. The distances are counted afresh for
/// each such row, so that rounding does not add up.
struct Means<'a> {
    samples: &'a [f32],
    apart: &'a mut [f32],
    patch: usize,
    reach: usize,
    slope: f32,
    cut: f32,
    made: &'a mut VecDeque<f32>,
}

/// `e^-x` for x from 0 to 80, to six digits.
#[inline(always)]
fn fade(x: f32) -> f32 {
    /// Adding this rounds to a whole number, which is then in the lowest bits.
    const ROUND: f32 = 12_582_912.0;
    let doublings = x * -std::f32::consts::LOG2_E + ROUND;
    let whole = doublings - ROUND;
    let rest = x * -std::f32::consts::LOG2_E - whole;
    // 2^rest for -0.5 to 0.5, by the first terms of its series.
    let part = 1.0
        + rest
            * (std::f32::consts::LN_2
                + rest * (0.240_226_5 + rest * (0.055_504_1 + rest * (0.009_618_1 + rest * 0.001_333_4))));
    let scale = f32::from_bits((doublings.to_bits() << 23).wrapping_add(0x3f80_0000));
    part * scale
}

/// Values that are worked on together.
const WIDE: usize = 16;

impl Kernel for Means<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Means { samples, apart, patch, reach, slope, cut, made } = self;
        let around = patch + reach;
        let count = samples.len() - 2 * around;
        let lags = apart.len();
        // From here on are the samples that the first distance compares with.
        apart.fill(0.0);
        for k in 0..=2 * patch {
            let own = samples[reach + k];
            for (sum, other) in apart.iter_mut().zip(&samples[k..k + lags]) {
                *sum += (own - other) * (own - other);
            }
        }
        for at in 0..count {
            let near = &samples[at + patch..at + patch + lags];
            let (sums, others) = (apart.as_chunks::<WIDE>(), near.as_chunks::<WIDE>());
            let (mut total, mut weights) = ([0.0f32; WIDE], [0.0f32; WIDE]);
            for (sums, others) in sums.0.iter().zip(others.0) {
                for k in 0..WIDE {
                    let x = (sums[k] * slope).max(0.0);
                    let weight = if x < cut { fade(x.min(80.0)) } else { 0.0 };
                    weights[k] += weight;
                    total[k] += weight * others[k];
                }
            }
            for (sum, other) in sums.1.iter().zip(others.1) {
                let x = (sum * slope).max(0.0);
                let weight = if x < cut { fade(x.min(80.0)) } else { 0.0 };
                weights[0] += weight;
                total[0] += weight * other;
            }
            made.push_back(total.iter().sum::<f32>() / weights.iter().sum::<f32>());
            if at + 1 == count {
                break;
            }
            // One sample leaves each comparison and another one joins.
            let (old, new) = (samples[at + reach], samples[at + reach + 2 * patch + 1]);
            let olds = &samples[at..at + lags];
            let news = &samples[at + 2 * patch + 1..at + 2 * patch + 1 + lags];
            for ((sum, was), is) in apart.iter_mut().zip(olds).zip(news) {
                *sum += (new - is) * (new - is) - (old - was) * (old - was);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALIKE: Alike = Alike { strength: 1e-3, patch: 8, reach: 40, cut: 11.0 };

    #[test]
    fn fading_is_exact_enough() {
        for n in 0..800 {
            let x = n as f32 / 10.0;
            let (made, wanted) = (f64::from(fade(x)), (-f64::from(x)).exp());
            assert!((made / wanted - 1.0).abs() < 2e-5, "{x}: {made}, not {wanted}");
        }
    }

    #[test]
    fn a_sum_over_all_places_gives_the_same() {
        let noise = |n: usize| ((n * 7919 + n * n * 31) % 1009) as f32 / 1009.0 - 0.5;
        let samples: Vec<f32> = (0..600).map(|n| (n as f32 * 0.2).sin() * 0.2 + noise(n) * 0.02).collect();
        let mut filter = AlikeMean::new(1, ALIKE);
        let mut made = Vec::new();
        // Pieces of any size.
        for (n, piece) in samples.chunks(37).enumerate() {
            let (a, b) = piece.split_at(n.min(piece.len()));
            filter.process(a, &mut made);
            filter.process(b, &mut made);
        }
        assert_eq!((made.len(), filter.late()), (600, 48));
        let at = |n: i64| f64::from(usize::try_from(n).ok().and_then(|n| samples.get(n)).copied().unwrap_or(0.0));
        let slope = 65_536.0 / 34.0 / 1e-3_f64.sqrt();
        for (n, sample) in made.iter().enumerate().skip(48) {
            let own = n as i64 - 48;
            let (mut total, mut weights) = (0.0, 0.0);
            for other in own - 40..=own + 40 {
                let apart: f64 = (-8..=8).map(|k| (at(own + k) - at(other + k)).powi(2)).sum();
                let weight = if apart * slope < 11.0 { (-apart * slope).exp() } else { 0.0 };
                (total, weights) = (total + weight * at(other), weights + weight);
            }
            let wanted = total / weights;
            assert!((f64::from(*sample) - wanted).abs() < 1e-4, "{n}: {sample}, not {wanted}");
        }
    }

    #[test]
    fn both_versions_give_the_same_bits() {
        let samples: Vec<f32> = (0..200).map(|n| ((n * n) % 101) as f32 / 400.0).collect();
        let make = |fast: bool| {
            let (mut apart, mut made) = (vec![0.0; 81], VecDeque::new());
            let means = Means {
                samples: &samples,
                apart: &mut apart,
                patch: 8,
                reach: 40,
                slope: 3000.0,
                cut: 11.0,
                made: &mut made,
            };
            if fast { avx2::run(means) } else { means.run() };
            made
        };
        assert_eq!(make(true), make(false));
        assert_eq!(make(true).len(), 104);
    }
}
