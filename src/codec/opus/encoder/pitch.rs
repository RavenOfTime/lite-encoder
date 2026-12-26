//! The pitch pre-filter (RFC 6716, section 5.3.1): a comb filter that takes down
//! the harmonics of a sound. The decoder's post-filter brings them back, and with
//! them shapes the noise.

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
    let small: Vec<Vec<f32>> = sounds
        .iter()
        .map(|sound| {
            let mean = |x: &[f32]| x.iter().zip(&LOW_PASS).map(|(x, gain)| x * gain).sum::<f32>();
            sound.windows(LOW_PASS.len()).step_by(STEP).map(mean).collect()
        })
        .collect();
    let small = small.iter().map(|sound| &sound[..]).collect();
    let small = Repeating::new(small, first / STEP, window / STEP - 1);
    let scores: Vec<f32> = (0..=MAX_PERIOD / STEP + 1).map(|lag| small.after(lag)).collect();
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
    let best = ((middle - STEP + 1).max(MIN_PERIOD)..=(middle + STEP - 1).min(MAX_PERIOD))
        .map(|lag| (fine.after(lag), lag))
        .max_by(|a, b| a.0.total_cmp(&b.0))?;

    // The tap set and the gain that leave the least.
    let mut found = (0.0, None);
    for tap_set in 0..3 {
        let comb = Comb { period: best.1, gain: 1.0, tap_set };
        let taps = comb.taps();
        let (mut both, mut own) = (0.0f32, 1e-9f32);
        for sound in sounds {
            let history = &sound[first - comb.period - 2..];
            for (value, around) in sound[first..].iter().zip(history.windows(5)) {
                let past = Comb::sum(taps, around);
                both += value * past;
                own += past * past;
            }
        }
        let steps = (both / own / GAIN_STEP).round().clamp(0.0, 8.0);
        let gain = steps * GAIN_STEP;
        let taken = gain * (2.0 * both - gain * own);
        if steps > 0.0 && taken > found.0 {
            found = (taken, Some(Comb { gain, ..comb }));
        }
    }
    found.1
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
        let mut sum = 0.0;
        let energy = (0..first + count)
            .map(|i| {
                let before = sum;
                sum += sounds.iter().map(|sound| f64::from(sound[i] * sound[i])).sum::<f64>();
                before
            })
            .collect::<Vec<_>>();
        Repeating { sounds, energy: [energy, vec![sum]].concat(), first, count }
    }

    /// How alike the samples and those `lag` before them are, at most 1.
    fn after(&self, lag: usize) -> f32 {
        let mut both = 0.0;
        for sound in &self.sounds {
            let now = &sound[self.first..self.first + self.count];
            let then = &sound[self.first - lag..][..self.count];
            let mut sums = [0.0f32; 8];
            for (now, then) in now.as_chunks::<8>().0.iter().zip(then.as_chunks::<8>().0) {
                for ((sum, now), then) in sums.iter_mut().zip(now).zip(then) {
                    *sum += now * then;
                }
            }
            both += sums.iter().sum::<f32>();
        }
        let energy = |from: usize| self.energy[from + self.count] - self.energy[from];
        both / ((energy(self.first) * energy(self.first - lag)).sqrt() as f32 + 1e-9)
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
