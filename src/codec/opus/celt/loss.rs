//! Making up frames that were lost (RFC 6716, section 4.4): the last pitch
//! period goes on, quieter each time, and after 100 ms only the background noise
//! is left.
//!
//! None of this is normative. The method is that of the RFC's `celt/celt.c`,
//! since a change of mode without a redundant frame also fades from it.

use super::bands::{next_random, normalise};
use super::mdct::{OVERLAP, WINDOW};
use super::postfilter::Comb;
use super::tables::BAND_EDGES;
use super::{CeltDecoder, Shape, BANDS, HISTORY, MAX_FRAME};

/// Order of the linear prediction.
const ORDER: usize = 24;
/// Samples of history that the prediction works on.
const SPAN: usize = 1024;
/// Shortest and longest pitch period looked for.
const MIN_PITCH: usize = 100;
const MAX_PITCH: usize = 720;
/// Losses in a row after which only noise is played.
const NOISE_AFTER: u32 = 5;
/// The most samples made at once: a frame, and the overlap with the next one.
const MAX_MADE: usize = MAX_FRAME + OVERLAP;

/// What the first lost frame found out, for the ones after it.
pub(super) struct Prediction {
    pitch: usize,
    /// Prediction coefficients by channel.
    filters: [[f32; ORDER]; 2],
    /// The repeated sound has died away.
    silent: bool,
}

impl Prediction {
    pub(super) fn new() -> Self {
        Prediction {
            pitch: MIN_PITCH,
            filters: [[0.0; ORDER]; 2],
            silent: false,
        }
    }
}

impl CeltDecoder {
    /// Puts `size` made-up samples at the end of `output`.
    pub(super) fn predict(&mut self, start: usize, end: usize, size: usize) {
        let repeats = self.lost < NOISE_AFTER && start == 0;
        if !repeats || (self.lost > 0 && self.prediction.silent) {
            self.make_noise(start, end, size);
            return;
        }
        let channels = self.channels;
        if self.lost == 0 {
            self.prediction.pitch = find_pitch(&self.output[..channels]);
            for (filter, output) in self.prediction.filters.iter_mut().zip(&self.output[..channels])
            {
                *filter = predictor(&output[HISTORY - SPAN..]);
            }
        }
        let fade = if self.lost == 0 { 1.0 } else { 0.8 };
        let energy = |samples: &[f32]| samples.iter().map(|x| x * x).sum::<f32>();
        self.prediction.silent = true;
        for channel in 0..channels {
            let made = repeat_pitch(
                &self.output[channel],
                &self.prediction.filters[channel],
                self.prediction.pitch,
                fade,
                size + OVERLAP,
            );
            let output = &mut self.output[channel];
            // 20 dB below the samples before.
            self.prediction.silent &=
                energy(&made[..size]) <= 0.01 * energy(&output[HISTORY - size..]);
            output.copy_within(size.., 0);
            output[HISTORY - size..].copy_from_slice(&made[..size]);
            make_tail(output, &made[size..size + OVERLAP], self.comb, &mut self.tails[channel]);
        }
    }

    /// Noise with the energy of the last frame, or of the background.
    fn make_noise(&mut self, start: usize, end: usize, size: usize) {
        let lm = (size / OVERLAP).trailing_zeros() as usize;
        let shape = Shape {
            start,
            end,
            lm,
            channels: self.channels,
        };
        let background = self.lost >= NOISE_AFTER || start == 0;
        if !background {
            let drop = if self.lost == 0 { 1.5 } else { 0.5 };
            for energies in &mut self.history.last[..self.channels] {
                for energy in &mut energies[start..end] {
                    *energy -= drop;
                }
            }
        }
        for channel in 0..self.channels {
            let spectrum = &mut self.spectra[channel][..size];
            for band in start..end {
                let band = &mut spectrum[BAND_EDGES[band] << lm..BAND_EDGES[band + 1] << lm];
                for value in band.iter_mut() {
                    *value = (next_random(&mut self.seed) as i32 >> 20) as f32;
                }
                normalise(band, 1.0);
            }
            let energies: [f32; BANDS] = if background {
                self.history.background[channel]
            } else {
                self.history.last[channel]
            };
            super::scale_bands(spectrum, shape, &energies);
        }
        self.synthesise(size, 1);
    }
}

/// Autocorrelation of `x` for lags `0..result.len()`.
fn autocorrelate(x: &[f32], result: &mut [f32]) {
    for (lag, sum) in result.iter_mut().enumerate() {
        *sum = x[lag..].iter().zip(x).map(|(a, b)| a * b).sum();
    }
    // A little noise, so that silence and pure tones stay stable.
    result[0] = result[0] * 1.0001 + 10.0;
    for (lag, sum) in result.iter_mut().enumerate().skip(1) {
        let width = 0.008 * lag as f32;
        *sum -= *sum * width * width;
    }
}

/// Levinson-Durbin recursion: the filter whose output, added to a sample, leaves
/// what the samples before could not predict.
fn solve_predictor<const N: usize>(correlation: &[f32]) -> [f32; N] {
    let mut filter = [0.0; N];
    let mut error = correlation[0];
    for i in 0..N {
        let known: f32 = (0..i).map(|j| filter[j] * correlation[i - j]).sum();
        let reflection = -(known + correlation[i + 1]) / error;
        filter[i] = reflection;
        for j in 0..i.div_ceil(2) {
            let (a, b) = (filter[j], filter[i - 1 - j]);
            filter[j] = a + reflection * b;
            filter[i - 1 - j] = b + reflection * a;
        }
        error -= reflection * reflection * error;
        if error < 0.001 * correlation[0] {
            break;
        }
    }
    filter
}

fn predictor(history: &[f32]) -> [f32; ORDER] {
    let mut windowed = [0.0; SPAN];
    windowed.copy_from_slice(history);
    for (i, &weight) in WINDOW.iter().enumerate() {
        windowed[i] *= weight;
        windowed[SPAN - 1 - i] *= weight;
    }
    let mut correlation = [0.0; ORDER + 1];
    autocorrelate(&windowed, &mut correlation);
    solve_predictor(&correlation)
}

/// The pitch period of the last samples, of all channels together.
fn find_pitch(output: &[[f32; HISTORY]]) -> usize {
    const HALF: usize = HISTORY / 2;
    const LAGS: usize = MAX_PITCH - MIN_PITCH;
    const LENGTH: usize = HISTORY - MAX_PITCH;
    // At half the rate, and flattened, so that the strongest harmonic does not
    // decide alone.
    let mut half = [0.0f32; HALF];
    for output in output {
        for (i, value) in half.iter_mut().enumerate() {
            let before = if i > 0 { output[2 * i - 1] } else { 0.0 };
            *value += 0.25 * (before + output[2 * i + 1]) + 0.5 * output[2 * i];
        }
    }
    let mut correlation = [0.0; 5];
    autocorrelate(&half, &mut correlation);
    let mut filter: [f32; 4] = solve_predictor(&correlation);
    let mut damping = 1.0;
    for value in &mut filter {
        damping *= 0.9;
        *value *= damping;
    }
    for i in (0..HALF).rev() {
        for (j, &value) in filter.iter().enumerate().take(i) {
            half[i] += value * half[i - 1 - j];
        }
    }
    for i in (1..HALF).rev() {
        half[i] += 0.8 * half[i - 1];
    }

    // Roughly at a quarter of the rate, then around the best two at half.
    let recent = &half[MAX_PITCH / 2..];
    let quarter: Vec<f32> = half.iter().step_by(2).copied().collect();
    let recent_quarter = &quarter[MAX_PITCH / 4..];
    let mut scores = [0.0f32; LAGS / 2];
    let product = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    for (i, score) in scores[..LAGS / 4].iter_mut().enumerate() {
        *score = product(&recent_quarter[..LENGTH / 4], &quarter[i..]);
    }
    let rough = best_two(&scores[..LAGS / 4], &quarter, LENGTH / 4);
    for (i, score) in scores.iter_mut().enumerate() {
        *score = if rough.iter().any(|&best| i.abs_diff(2 * best) <= 2) {
            product(&recent[..LENGTH / 2], &half[i..])
        } else {
            0.0
        };
    }
    let best = best_two(&scores, &half, LENGTH / 2)[0];
    // Between two lags at half the rate: whichever side is clearly higher.
    let mut offset = 2 * best;
    if best > 0 && best + 1 < scores.len() {
        let [a, b, c] = [scores[best - 1], scores[best], scores[best + 1]];
        if c - a > 0.7 * (b - a) {
            offset += 1;
        } else if a - c > 0.7 * (b - c) {
            offset -= 1;
        }
    }
    MAX_PITCH - offset
}

/// The two positions whose correlation is highest, relative to the energy of the
/// `length` samples there.
fn best_two(scores: &[f32], samples: &[f32], length: usize) -> [usize; 2] {
    let mut energy = 1.0 + samples[..length].iter().map(|x| x * x).sum::<f32>();
    // Position, squared score and energy.
    let mut best = [(0, 0.0f32, 1.0f32), (1, 0.0, 1.0)];
    for (i, &score) in scores.iter().enumerate() {
        if score > 0.0 {
            let square = score * score;
            let beats = |other: (usize, f32, f32)| square * other.2 > other.1 * energy;
            if beats(best[1]) {
                best[1] = (i, square, energy);
                if beats(best[0]) {
                    best.swap(0, 1);
                }
            }
        }
        energy += samples[i + length] * samples[i + length] - samples[i] * samples[i];
        energy = energy.max(1.0);
    }
    [best[0].0, best[1].0]
}

/// Goes on with the last pitch period for `count` samples: what the prediction
/// filter leaves of it is repeated, and filtered back.
fn repeat_pitch(
    output: &[f32; HISTORY],
    filter: &[f32; ORDER],
    pitch: usize,
    fade: f32,
    count: usize,
) -> [f32; MAX_MADE] {
    let history = &output[HISTORY - SPAN..];
    let mut residual = [0.0f32; SPAN];
    for (i, value) in residual.iter_mut().enumerate() {
        let position = HISTORY - SPAN + i;
        let before = output[position - ORDER..position].iter().rev();
        *value = history[i] + filter.iter().zip(before).map(|(a, b)| a * b).sum::<f32>();
    }

    // How much quieter each period is than the one before, but never louder.
    let period = pitch.min(SPAN / 2);
    let energy = |samples: &[f32]| 1.0 + samples.iter().map(|x| x * x).sum::<f32>();
    let last = energy(&residual[SPAN - period..]);
    let before = energy(&residual[SPAN - 2 * period..SPAN - period]);
    let mut decay = (last.min(before) / before).sqrt();

    let mut made = [0.0f32; MAX_MADE];
    let mut from = SPAN - pitch;
    let mut source_energy = 0.0;
    for value in &mut made[..count] {
        if from == SPAN {
            from -= pitch;
            decay *= decay;
        }
        *value = fade * decay * residual[from];
        source_energy += history[from] * history[from];
        from += 1;
    }
    for i in 0..count {
        let mut sum = made[i];
        for (j, &value) in filter.iter().enumerate() {
            let sample = if j < i { made[i - 1 - j] } else { history[SPAN + i - 1 - j] };
            sum -= value * sample;
        }
        made[i] = sum;
    }

    // The filter may ring. Keep the energy down to that of the samples repeated.
    let made_energy: f32 = made[..count].iter().map(|x| x * x).sum();
    let gain = if source_energy <= 0.2 * made_energy || !made_energy.is_finite() {
        0.0
    } else if source_energy < made_energy {
        (source_energy / made_energy).sqrt()
    } else {
        1.0
    };
    for value in &mut made[..count] {
        *value *= gain;
    }
    made
}

/// Turns the samples made for the next 2.5 ms into what a real block would have
/// left there: folded and windowed by the MDCT, and not yet post-filtered.
fn make_tail(output: &[f32; HISTORY], next: &[f32], comb: Comb, tail: &mut [f32; OVERLAP]) {
    let window = &*WINDOW;
    let mut folded = [0.0f32; OVERLAP];
    for i in 0..OVERLAP / 2 {
        let mirror = OVERLAP - 1 - i;
        let sum = window[i] * next[mirror] + window[mirror] * next[i];
        folded[i] = window[mirror] * sum;
        folded[mirror] = window[i] * sum;
    }
    let taps = comb.taps();
    let sample = |position: usize| {
        if position < HISTORY {
            output[position]
        } else {
            folded[position - HISTORY]
        }
    };
    for (i, value) in tail.iter_mut().enumerate() {
        let first = HISTORY + i - comb.period - 2;
        let around: [f32; 5] = std::array::from_fn(|j| sample(first + j));
        *value = folded[i] - Comb::sum(taps, &around);
    }
}
