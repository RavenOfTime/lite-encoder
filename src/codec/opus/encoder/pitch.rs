//! The pitch pre-filter (RFC 6716, section 5.3.1): a comb filter that takes down
//! the harmonics of a sound. The decoder's post-filter brings them back, and with
//! them shapes the noise.

use std::hint::black_box;
use std::ops::RangeInclusive;

use super::resolution::transpose;
use crate::avx2::{self, Kernel};
use crate::codec::opus::celt::mdct::{OVERLAP, WINDOW};
use crate::codec::opus::celt::postfilter::{Comb, MIN_PERIOD};
use crate::codec::opus::celt::tables::BAND_EDGES;
use crate::codec::opus::celt::BANDS;

const MAX_PERIOD: usize = 1022;
/// The samples before a frame that the search and the filter need.
pub(super) const PAST: usize = 1512;
/// The search goes over at least this many samples.
const LEAST_WINDOW: usize = 480;
/// The first search looks at every eighth sample.
const STEP: usize = 8;
const LOW_PASS: [f32; 15] = {
    let mut gains = [0.0; 15];
    let mut i = 0;
    while i < 15 {
        gains[i] = if i < 8 { i + 1 } else { 15 - i } as f32 / 64.0;
        i += 1;
    }
    gains
};
/// How much of a sound must repeat.
const REPEATS: f32 = 0.8;
/// The step between two gains, of which there are eight.
pub(super) const GAIN_STEP: f32 = 0.09375;

/// Filters the samples from `PAST` on into `out`, `from` fading into `to` over the
/// first 120.
pub(super) fn take_out(sound: &[f32], from: Comb, to: Comb, out: &mut [f32]) {
    out.copy_from_slice(&sound[PAST..PAST + out.len()]);
    let around = |i: usize, comb: Comb| &sound[PAST + i - comb.period - 2..][..5];
    let (old, new) = (from.taps(), to.taps());
    let window = &*WINDOW;
    if from.gain > 0.0 || to.gain > 0.0 {
        for (i, out) in out.iter_mut().enumerate().take(OVERLAP) {
            let fade = window[i] * window[i];
            *out -= (1.0 - fade) * Comb::sum(old, around(i, from))
                + fade * Comb::sum(new, around(i, to));
        }
    }
    if to.gain > 0.0 {
        let history = &sound[PAST + OVERLAP - to.period - 2..];
        for (out, around) in out[OVERLAP..].iter_mut().zip(history.windows(5)) {
            *out -= Comb::sum(new, around);
        }
    }
}

/// The filter that takes the most out of a frame whose samples begin at `PAST`.
/// `None` if the sound does not repeat.
pub(super) fn search(sounds: &[&[f32]]) -> Option<Comb> {
    let end = sounds[0].len();
    let window = (end - PAST).max(LEAST_WINDOW);
    let first = end - window;

    // Roughly, on every eighth sample.
    let small: Vec<Vec<f32>> = sounds.iter().map(|sound| avx2::run(EveryEighth { sound })).collect();
    let small = small.iter().map(|sound| &sound[..]).collect();
    let small = Repeating::new(small, first / STEP, window / STEP - 1);
    let scores = small.after(0..=MAX_PERIOD / STEP + 1);
    // A sound of low frequencies is much like itself just before, too, but that is
    // no peak.
    let peak = |lag: usize| {
        let score = scores[lag];
        let is_peak = score >= scores[lag - 1] && score >= scores[lag + 1];
        is_peak.then_some((score, lag))
    };
    let mut best = (MIN_PERIOD.div_ceil(STEP)..=MAX_PERIOD / STEP)
        .filter_map(peak)
        .max_by(|a, b| a.0.total_cmp(&b.0))?;
    if best.0 < REPEATS {
        return None;
    }
    // The sound repeats after two or more periods as well.
    let near = |middle: usize| (middle - 1..=middle + 1).filter_map(peak).next();
    let shorter = (2..=best.1 * STEP / MIN_PERIOD)
        .rev()
        .filter_map(|part| near((best.1 + part / 2) / part))
        .find(|shorter| shorter.0 > 0.9 * best.0);
    best = shorter.unwrap_or(best);

    let middle = best.1 * STEP;
    let fine = Repeating::new(sounds.to_vec(), first, window);
    let lags = (middle - STEP + 1).max(MIN_PERIOD)..=(middle + STEP - 1).min(MAX_PERIOD);
    let best = fine.after(lags.clone()).into_iter().zip(lags).max_by(|a, b| a.0.total_cmp(&b.0))?;

    // The tap set and the gain that leave the least.
    let combs = [0, 1, 2].map(|tap_set| Comb { period: best.1, gain: 1.0, tap_set });
    let mut sums = [[0.0, 1e-9]; 3];
    for sound in sounds {
        let history = &sound[first - best.1 - 2..];
        sums = avx2::run(Taken { sound: &sound[first..], history, taps: combs.map(|comb| comb.taps()), sums });
    }
    let mut found = (0.0, None);
    for (comb, [both, own]) in combs.into_iter().zip(sums) {
        let steps = (both / own / GAIN_STEP).round().clamp(0.0, 8.0);
        let gain = steps * GAIN_STEP;
        let taken = gain * (2.0 * both - gain * own);
        if steps > 0.0 && taken > found.0 {
            found = (taken, Some(Comb { gain, ..comb }));
        }
    }
    found.1
}

/// A sound's low frequencies, one sample for every eight.
struct EveryEighth<'a> {
    sound: &'a [f32],
}

impl Kernel for EveryEighth<'_> {
    type Output = Vec<f32>;

    #[inline(always)]
    fn run(self) -> Vec<f32> {
        const TAPS: usize = LOW_PASS.len();
        let sound = self.sound;
        let count = (sound.len() + 1).saturating_sub(TAPS).div_ceil(STEP);
        let mut means = vec![0.0f32; count];
        // Eight at a time, whose samples are `STEP`, which is eight, apart.
        let (groups, rest) = means.as_chunks_mut::<8>();
        let done = groups.len() * 8;
        for (group, means) in groups.iter_mut().enumerate() {
            let mut sums = [0.0f32; 8];
            for half in 0..2 {
                let samples = &sound[(8 * group + half) * STEP..];
                let mut rows = [[0.0; 8]; 8];
                let to = rows.as_flattened_mut();
                if let Some(samples) = samples.first_chunk::<64>() {
                    to.copy_from_slice(samples);
                } else {
                    // The last window ends with its last tap.
                    to[..samples.len()].copy_from_slice(samples);
                }
                for (row, gain) in transpose(black_box(&rows)).iter().zip(&LOW_PASS[half * 8..]) {
                    for (sum, value) in sums.iter_mut().zip(row) {
                        *sum += value * gain;
                    }
                }
            }
            *means = sums;
        }
        for (i, mean) in rest.iter_mut().enumerate() {
            let samples = &sound[(done + i) * STEP..][..TAPS];
            *mean = samples.iter().zip(&LOW_PASS).map(|(value, gain)| value * gain).sum();
        }
        means
    }
}

/// How much is like what three filters make of the past: the sums of the products
/// and of the squares of what they make, both added to `sums`.
struct Taken<'a> {
    sound: &'a [f32],
    history: &'a [f32],
    taps: [[f32; 3]; 3],
    sums: [[f32; 2]; 3],
}

impl Kernel for Taken<'_> {
    type Output = [[f32; 2]; 3];

    #[inline(always)]
    fn run(self) -> [[f32; 2]; 3] {
        let Taken { sound, history, taps, sums } = self;
        // The order of the additions matters, so the filters go side by side.
        let gains: [[f32; 4]; 3] = std::array::from_fn(|tap| [taps[0][tap], taps[1][tap], taps[2][tap], 0.0]);
        let mut both = [sums[0][0], sums[1][0], sums[2][0], 0.0];
        let mut own = [sums[0][1], sums[1][1], sums[2][1], 0.0];
        for (value, around) in sound.iter().zip(history.array_windows::<5>()) {
            let (near, far) = (around[1] + around[3], around[0] + around[4]);
            let past: [f32; 4] =
                std::array::from_fn(|i| gains[0][i] * around[2] + gains[1][i] * near + gains[2][i] * far);
            for ((both, own), past) in both.iter_mut().zip(&mut own).zip(past) {
                *both += value * past;
                *own += past * past;
            }
        }
        [[both[0], own[0]], [both[1], own[1]], [both[2], own[2]]]
    }
}

/// Sounds that may repeat themselves.
struct Repeating<'a> {
    sounds: Vec<&'a [f32]>,
    /// The energy up to each sample, of all channels.
    energy: Vec<f64>,
    /// The samples that are compared with earlier ones.
    first: usize,
    count: usize,
}

impl<'a> Repeating<'a> {
    fn new(sounds: Vec<&'a [f32]>, first: usize, count: usize) -> Self {
        let mut energy = vec![0.0; first + count + 1];
        for sound in &sounds {
            for (energy, value) in energy[1..].iter_mut().zip(*sound) {
                *energy += f64::from(value * value);
            }
        }
        let mut sum = 0.0;
        for energy in &mut energy {
            sum += *energy;
            *energy = sum;
        }
        Repeating { sounds, energy, first, count }
    }

    /// How alike the samples and those `lag` before them are, at most 1, for each
    /// of `lags`.
    fn after(&self, lags: RangeInclusive<usize>) -> Vec<f32> {
        let mut scores = vec![0.0; lags.clone().count()];
        for sound in &self.sounds {
            let (first, count) = (self.first, self.count);
            avx2::run(Products { sound, first, count, least: *lags.start(), sums: &mut scores });
        }
        let energy = |from: usize| self.energy[from + self.count] - self.energy[from];
        for (score, lag) in scores.iter_mut().zip(lags) {
            *score /= (energy(self.first) * energy(self.first - lag)).sqrt() as f32 + 1e-9;
        }
        scores
    }
}

/// Adds to each of `sums` the product of the `count` samples from `first` on and
/// those before them, by `least` for the first sum, and one more for each next.
struct Products<'a> {
    sound: &'a [f32],
    first: usize,
    count: usize,
    least: usize,
    sums: &'a mut [f32],
}

impl Kernel for Products<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Products { sound, first, count, least, sums } = self;
        let now = sound[first..first + count].as_chunks::<8>().0;
        // Four sums go on together: one addition takes as long as three can be
        // started in.
        for (group, sums) in sums.chunks_mut(4).enumerate() {
            let last = sums.len() - 1;
            let then = |i: usize| &sound[first - least - group * 4 - i.min(last)..];
            // Hidden from the compiler, which would put each row together from its
            // neighbours.
            let then = black_box([then(0), then(1), then(2), then(3)]).map(|then| then.as_chunks::<8>().0);
            let [mut a, mut b, mut c, mut d] = [[0.0f32; 8]; 4];
            let then = then[0].iter().zip(then[1]).zip(then[2].iter().zip(then[3]));
            for (now, ((then0, then1), (then2, then3))) in now.iter().zip(then) {
                a = std::array::from_fn(|i| a[i] + now[i] * then0[i]);
                b = std::array::from_fn(|i| b[i] + now[i] * then1[i]);
                c = std::array::from_fn(|i| c[i] + now[i] * then2[i]);
                d = std::array::from_fn(|i| d[i] + now[i] * then3[i]);
            }
            for (sum, row) in sums.iter_mut().zip(black_box(&[a, b, c, d])) {
                *sum += row.iter().sum::<f32>();
            }
        }
    }
}

/// By how much the post-filter raises noise in each band, on average over a
/// harmonic's distance.
pub(super) fn noise_gains(comb: Comb) -> [f32; BANDS] {
    let taps = comb.taps();
    std::array::from_fn(|band| {
        // Bins of 200 Hz.
        let middle = (BAND_EDGES[band] + BAND_EDGES[band + 1]) as f32 / 2.0;
        let angle = std::f32::consts::PI * middle / 120.0;
        let gain = taps[0] + 2.0 * (taps[1] * angle.cos() + taps[2] * (2.0 * angle).cos());
        1.0 / (1.0 - gain * gain)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::postfilter::filter;

    const SIZE: usize = 960;

    fn noise(count: usize) -> Vec<f32> {
        let mut state = 5u32;
        let next = |_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        };
        (0..count).map(next).collect()
    }

    fn harmonics(period: f32, count: usize) -> Vec<f32> {
        let tone = |i: usize, k: usize| (std::f32::consts::TAU * (k * i) as f32 / period).sin();
        (0..count).map(|i| (1..9).map(|k| tone(i, k) / k as f32).sum()).collect()
    }

    /// The decoder's filter must give back what this one takes out, also while one
    /// fades into the other.
    #[test]
    fn the_decoder_undoes_the_filter() {
        let combs = [
            Comb::OFF,
            Comb { period: 15, gain: 0.75, tap_set: 1 },
            Comb { period: 333, gain: 0.375, tap_set: 0 },
            Comb { period: MAX_PERIOD, gain: 0.75, tap_set: 2 },
            Comb::OFF,
        ];
        let sound = noise(PAST + combs.len() * SIZE);
        let mut decoded = sound.clone();
        let mut last = Comb::OFF;
        for (i, &comb) in combs.iter().enumerate() {
            let end = PAST + (i + 1) * SIZE;
            take_out(&sound[i * SIZE..end], last, comb, &mut decoded[end - SIZE..end]);
            if comb != Comb::OFF {
                assert!(decoded[end - 1] != sound[end - 1]);
            }
            filter(&mut decoded[..end], end - SIZE, last, comb);
            last = comb;
        }
        for (a, b) in sound.iter().zip(&decoded) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }
    }

    /// Whatever goes on side by side gives what comes out one by one, to the last
    /// bit.
    #[test]
    fn kernels_do_what_plain_loops_do() {
        for size in [120, 240, 480, 960] {
            let sounds = [noise(PAST + size), harmonics(77.0, PAST + size)];
            let sound = &sounds[1][..];
            let small: Vec<f32> = sound
                .windows(LOW_PASS.len())
                .step_by(STEP)
                .map(|x| x.iter().zip(&LOW_PASS).map(|(x, gain)| x * gain).sum())
                .collect();
            assert_eq!(EveryEighth { sound }.run(), small, "{size}");
            assert_eq!(avx2::run(EveryEighth { sound }), small, "{size}");

            let (first, count) = (PAST + size - 480, 480);
            let repeating = Repeating::new(sounds.iter().map(|sound| &sound[..]).collect(), first, count);
            // Numbers of lags that do and do not fill the groups.
            for lags in [0..=0, 20..=34, 1000..=1023] {
                for (score, lag) in repeating.after(lags.clone()).into_iter().zip(lags) {
                    let (mut both, mut now, mut then) = (0.0, 0.0, 0.0);
                    for i in first..first + count {
                        both += sounds.iter().map(|x| f64::from(x[i] * x[i - lag])).sum::<f64>();
                        now += sounds.iter().map(|x| f64::from(x[i] * x[i])).sum::<f64>();
                        then += sounds.iter().map(|x| f64::from(x[i - lag] * x[i - lag])).sum::<f64>();
                    }
                    let expected = both / (now * then).sqrt();
                    assert!((f64::from(score) - expected).abs() < 1e-5, "{size} {lag}: {score} {expected}");
                }
            }

            let combs = [0, 1, 2].map(|tap_set| Comb { period: 77, gain: 1.0, tap_set });
            let taken = || Taken {
                sound: &sound[first..],
                history: &sound[first - 77 - 2..],
                taps: combs.map(|comb| comb.taps()),
                sums: [[0.0, 1e-9]; 3],
            };
            let expected = combs.map(|comb| {
                let history = sound[first - 77 - 2..].windows(5);
                sound[first..].iter().zip(history).fold([0.0, 1e-9], |[both, own], (value, around)| {
                    let past = Comb::sum(comb.taps(), around);
                    [both + value * past, own + past * past]
                })
            });
            assert_eq!(taken().run(), expected, "{size}");
            assert_eq!(avx2::run(taken()), expected, "{size}");
        }
    }

    #[test]
    fn finds_what_repeats() {
        for period in [40, 101, 256, 700, 1_000] {
            let sound = harmonics(period as f32, PAST + SIZE);
            for sounds in [&[&sound[..]][..], &[&sound[..], &sound[..]]] {
                let comb = search(sounds).unwrap();
                assert!(comb.period.abs_diff(period) <= 1, "{period}: {comb:?}");
                assert!(comb.gain > 0.6 && comb.gain <= 0.75);
            }
        }
        assert_eq!(search(&[&noise(PAST + SIZE)]), None);
        assert_eq!(search(&[&[0.0; PAST + 120]]), None);
    }

    #[test]
    fn noise_grows_as_expected() {
        for tap_set in 0..3 {
            let comb = Comb { period: 400, gain: 0.75, tap_set };
            let mut sound = noise(200_000);
            let before = sound.iter().map(|x| x * x).sum::<f32>();
            filter(&mut sound, 1_024, comb, comb);
            let grown = sound.iter().map(|x| x * x).sum::<f32>() / before;
            let widths = BAND_EDGES.windows(2).map(|edges| (edges[1] - edges[0]) as f32);
            let gains = noise_gains(comb);
            let sum: f32 = gains.iter().zip(widths).map(|(gain, width)| gain * width).sum();
            // The last 20 bins of 200 Hz are in no band.
            let expected = (sum + 20.0 * gains[BANDS - 1]) / 120.0;
            assert!((grown / expected - 1.0).abs() < 0.1, "{tap_set}: {grown} {expected}");
        }
    }
}
