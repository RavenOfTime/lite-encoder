//! Takes what is in the middle of stereo sound, which is mostly speech, into a
//! channel of its own.

use super::fourier::{hann, RealFft};
use super::pieces::Pieces;

/// Speech has little outside of these frequencies.
const SPEECH: (f64, f64) = (90.0, 9_000.0);

/// In so many seconds it finds out that somebody speaks.
const TRUST: f64 = 0.1;

/// What [`Dialogue`] does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Middle {
    /// How much of the middle goes into the new channel.
    pub plain: f32,
    /// How much of it goes there on top of that while it is most of the sound.
    pub speech: f32,
    /// The higher, the less of the sound has to be in the middle for that.
    pub voice: f32,
}

/// Makes three channels of two: left and right as they were, and the middle.
///
/// For each frequency the middle is the sum of both, times how much smaller their
/// difference is than the sum: all of it if they are the same, and nothing if only
/// one of them is there.
pub struct Dialogue {
    middle: Middle,
    pieces: Pieces,
    look: Look,
}

struct Look {
    fft: RealFft,
    window: Vec<f32>,
    /// The spectra of left and right.
    left: [Vec<f32>; 2],
    right: [Vec<f32>; 2],
    piece: Vec<f32>,
    /// How much each frequency has to do with speech.
    speech: Vec<f32>,
    /// How sure it is of late that somebody speaks, and how much of that is new
    /// with each piece.
    trust: f32,
    new: f32,
}

impl Dialogue {
    pub fn new(rate: u32, middle: Middle) -> Self {
        let length = Self::length(rate);
        let fft = RealFft::new(length);
        let bins = fft.bins();
        let step = f64::from(rate) / length as f64;
        // It comes in and goes out over half an octave.
        let speech = |bin: usize| {
            let frequency = (bin as f64 * step).max(1e-9);
            let inside = (frequency / SPEECH.0).log2().min((SPEECH.1 / frequency).log2());
            (inside * 2.0 + 0.5).clamp(0.0, 1.0) as f32
        };
        let look = Look {
            window: hann(length).map(|part| part.sqrt() as f32).collect(),
            left: [vec![0.0; bins], vec![0.0; bins]],
            right: [vec![0.0; bins], vec![0.0; bins]],
            piece: vec![0.0; length],
            trust: 0.0,
            new: (1.0 - (-(length as f64 / 4.0) / (f64::from(rate) * TRUST)).exp()) as f32,
            speech: (0..bins).map(speech).collect(),
            fft,
        };
        let pieces = Pieces::new((2, 3), length, length / 4, Self::late(rate));
        Dialogue { middle, pieces, look }
    }

    /// The samples of a piece: at least 2048, and about 40 ms.
    fn length(rate: u32) -> usize {
        2048 << (rate / 50_000).min(16).next_power_of_two().ilog2()
    }

    /// By how much it is late.
    pub fn late(rate: u32) -> usize {
        Self::length(rate) / 4 * 3
    }

    /// The next samples, left and right in turn. Behind `output` come those of
    /// left, right and middle.
    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        let (look, middle) = (&mut self.look, self.middle);
        self.pieces.process(samples, output, &mut |from, to| look.work(middle, from, to));
    }

    pub fn finish(&mut self, output: &mut Vec<f32>) {
        let (look, middle) = (&mut self.look, self.middle);
        self.pieces.finish(output, &mut |from, to| look.work(middle, from, to));
    }
}

impl Look {
    fn work(&mut self, middle: Middle, from: &[Vec<f32>], to: &mut [Vec<f32>]) {
        for (samples, [re, im]) in from.iter().zip([&mut self.left, &mut self.right]) {
            let windowed = samples.iter().zip(&self.window).map(|(sample, part)| sample * part);
            self.piece.iter_mut().zip(windowed).for_each(|(place, sample)| *place = sample);
            self.fft.forward(&self.piece, re, im);
        }
        let (mut inside, mut whole) = (0.0_f32, 0.0_f32);
        for (bin, speech) in self.speech.iter().enumerate() {
            let left = [self.left[0][bin], self.left[1][bin]];
            let right = [self.right[0][bin], self.right[1][bin]];
            let power = |own: [f32; 2]| own[0] * own[0] + own[1] * own[1];
            let sum = [left[0] + right[0], left[1] + right[1]];
            let other = power([left[0] - right[0], left[1] - right[1]]);
            let same = power(sum);
            let part = if same > 0.0 { 0.5 - 0.5 * (other / same).sqrt() } else { 0.0 };
            let own = [sum[0] * part, sum[1] * part];
            inside += power(own) * speech;
            whole += (power(left) + power(right)) / 2.0;
            (self.left[0][bin], self.left[1][bin]) = (own[0], own[1]);
        }
        // Music has much in the middle too, so most of the sound has to be there.
        let share = if whole > 0.0 { (inside / whole).min(1.0) } else { 0.0 };
        self.trust += (share.powf(6.8 / middle.voice.powf(0.3)) - self.trust) * self.new;
        let more = middle.speech * self.trust;
        for (bin, speech) in self.speech.iter().enumerate() {
            let gain = middle.plain + more * speech;
            self.left[0][bin] *= gain;
            self.left[1][bin] *= gain;
        }
        self.fft.inverse(&self.left[0], &self.left[1], &mut self.piece);
        // Four windows lie over each other, whose squares have a sum of 2; that of
        // both sides is there as loud as it was.
        for (channel, samples) in from.iter().enumerate() {
            let parts = samples.iter().zip(&self.window).map(|(sample, part)| sample * part * part / 2.0);
            to[channel].iter_mut().zip(parts).for_each(|(sum, part)| *sum += part);
        }
        let parts = self.piece.iter().zip(&self.window).map(|(sample, part)| sample * part / 2.0);
        to[2].iter_mut().zip(parts).for_each(|(sum, part)| *sum += part);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// How loud the three channels are for a tone that is so loud on both sides.
    fn levels(gains: [f64; 2], middle: Middle) -> [f64; 3] {
        let mut dialogue = Dialogue::new(48_000, middle);
        let sample = |n: usize| (TAU * 440.0 * n as f64 / 48_000.0).sin();
        let samples: Vec<f32> =
            (0..20_000).flat_map(|n| gains.map(|gain| (sample(n) * gain) as f32)).collect();
        let mut made = Vec::new();
        samples.chunks(700).for_each(|part| dialogue.process(part, &mut made));
        dialogue.finish(&mut made);
        assert_eq!(made.len(), samples.len() / 2 * 3);
        let level = |channel: usize| {
            let lane = made.iter().skip(channel).step_by(3).skip(8000).take(9600);
            (lane.map(|sample| f64::from(*sample).powi(2)).sum::<f64>() / 9600.0 * 2.0).sqrt()
        };
        [0, 1, 2].map(level)
    }

    /// The middle for left and right was measured with ffmpeg 8.1.
    #[test]
    fn only_what_is_alike_is_in_the_middle() {
        let near = |made: [f64; 3], wanted: [f64; 3]| {
            let is = made.iter().zip(wanted).all(|(made, wanted)| (made - wanted).abs() < 2e-3);
            assert!(is, "{made:?}, not {wanted:?}");
        };
        let middle = Middle { plain: 1.0, speech: 0.0, voice: 2.0 };
        near(levels([0.5, 0.5], middle), [0.5, 0.5, 0.5]);
        near(levels([0.5, 0.25], middle), [0.5, 0.25, 0.25]);
        near(levels([0.5, 0.1], middle), [0.5, 0.1, 0.1]);
        near(levels([0.5, 0.0], middle), [0.5, 0.0, 0.0]);
        // Speech counts once it is sure that somebody speaks.
        let middle = Middle { plain: 0.0, speech: 1.0, voice: 2.0 };
        let made = levels([0.5, 0.5], middle)[2];
        assert!((0.4..0.5).contains(&made), "{made}");
        assert!(levels([0.5, 0.1], middle)[2] < 0.005);
    }
}
