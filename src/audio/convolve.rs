//! Filters that are given by what they make of a single sample: long ones are
//! quick here, because the sums are done on spectra.

use super::fourier::RealFft;
use crate::avx2::{self, Kernel};

/// The longest answer to a single sample, in samples.
pub const LONGEST_ANSWER: usize = 1 << 23;

/// Convolves each channel with an answer of its own, by the overlap-save method:
/// the answer is cut into parts as long as a block, and each part works on the
/// spectrum of an older block.
pub struct Convolver {
    fourier: RealFft,
    block: usize,
    lanes: Vec<Lane>,
    /// Samples of each channel that no block has had.
    filled: usize,
    work: Vec<f32>,
    sum: Spectrum,
}

#[derive(Clone)]
struct Spectrum {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Spectrum {
    fn new(bins: usize) -> Self {
        Spectrum { re: vec![0.0; bins], im: vec![0.0; bins] }
    }
}

struct Lane {
    /// The last block and the one that fills up.
    samples: Vec<f32>,
    /// Spectra of the parts of the answer; those of the past blocks; and which of
    /// them is the newest.
    parts: Vec<Spectrum>,
    past: Vec<Spectrum>,
    newest: usize,
}

impl Convolver {
    /// One answer for each channel; they may have different lengths.
    pub fn new(answers: &[Vec<f32>]) -> Self {
        let longest = answers.iter().map(Vec::len).max().unwrap_or(1).max(1);
        // For a longer block there is less to add up, but it doesn't fit into the
        // cache any more.
        let block = longest.next_power_of_two().clamp(256, 8192);
        let mut fourier = RealFft::new(2 * block);
        let bins = fourier.bins();
        let lanes = answers
            .iter()
            .map(|answer| {
                let parts: Vec<Spectrum> = answer
                    .chunks(block)
                    .map(|part| {
                        let mut padded = part.to_vec();
                        padded.resize(2 * block, 0.0);
                        let mut spectrum = Spectrum::new(bins);
                        fourier.forward(&padded, &mut spectrum.re, &mut spectrum.im);
                        spectrum
                    })
                    .collect();
                Lane {
                    samples: vec![0.0; 2 * block],
                    past: vec![Spectrum::new(bins); parts.len()],
                    parts,
                    newest: 0,
                }
            })
            .collect();
        Convolver {
            fourier,
            block,
            lanes,
            filled: 0,
            work: vec![0.0; 2 * block],
            sum: Spectrum::new(bins),
        }
    }

    /// The next samples of all channels in turn. As soon as a block is full, its
    /// samples come out behind `output`.
    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        let channels = self.lanes.len();
        let mut rest = samples;
        while !rest.is_empty() {
            let count = (self.block - self.filled).min(rest.len() / channels);
            let (now, later) = rest.split_at(count * channels);
            for (channel, lane) in self.lanes.iter_mut().enumerate() {
                let places = &mut lane.samples[self.block + self.filled..][..count];
                for (place, sample) in places.iter_mut().zip(now.iter().skip(channel).step_by(channels)) {
                    *place = *sample;
                }
            }
            self.filled += count;
            rest = later;
            if self.filled == self.block {
                self.run(self.block, output);
            } else if count == 0 {
                break;
            }
        }
    }

    /// There is no more sound: give what is left of as many samples as came in.
    pub fn finish(&mut self, output: &mut Vec<f32>) {
        let left = std::mem::take(&mut self.filled);
        if left > 0 {
            for lane in &mut self.lanes {
                lane.samples[self.block + left..].fill(0.0);
            }
            self.run(left, output);
        }
    }

    /// Work on a block and give the first `count` samples.
    fn run(&mut self, count: usize, output: &mut Vec<f32>) {
        let channels = self.lanes.len();
        let from = output.len();
        output.resize(from + count * channels, 0.0);
        for (channel, lane) in self.lanes.iter_mut().enumerate() {
            lane.newest = (lane.newest + lane.past.len() - 1) % lane.past.len().max(1);
            if let Some(newest) = lane.past.get_mut(lane.newest) {
                self.fourier.forward(&lane.samples, &mut newest.re, &mut newest.im);
            }
            self.sum.re.fill(0.0);
            self.sum.im.fill(0.0);
            for (number, part) in lane.parts.iter().enumerate() {
                let past = &lane.past[(lane.newest + number) % lane.past.len()];
                avx2::run(Times { a: part, b: past, sum: &mut self.sum });
            }
            self.fourier.inverse(&self.sum.re, &self.sum.im, &mut self.work);
            let made = &self.work[self.block..][..count];
            let places = output[from..].iter_mut().skip(channel).step_by(channels);
            places.zip(made).for_each(|(place, sample)| *place = *sample);
            lane.samples.copy_within(self.block.., 0);
        }
        self.filled = 0;
    }
}

/// Adds the product of two spectra to a third one.
struct Times<'a> {
    a: &'a Spectrum,
    b: &'a Spectrum,
    sum: &'a mut Spectrum,
}

impl Kernel for Times<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let (a, b, sum) = (self.a, self.b, self.sum);
        let count = sum.re.len();
        let (a_re, a_im) = (&a.re[..count], &a.im[..count]);
        let (b_re, b_im) = (&b.re[..count], &b.im[..count]);
        let sum_im = &mut sum.im[..count];
        let pairs = a_re.iter().zip(a_im).zip(b_re.iter().zip(b_im));
        for ((re, im), ((ar, ai), (br, bi))) in sum.re.iter_mut().zip(sum_im).zip(pairs) {
            *re += ar * br - ai * bi;
            *im += ar * bi + ai * br;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_the_plain_sum() {
        let noise = |n: usize| ((n * 7919 + 13) % 1009) as f32 / 504.5 - 1.0;
        let answers = [
            (0..700).map(|n| noise(n + 5) * 0.99_f32.powi(n as i32)).collect::<Vec<f32>>(),
            vec![0.0, 0.0, 2.0],
        ];
        let samples: Vec<f32> = (0..2 * 3000).map(noise).collect();
        let mut convolver = Convolver::new(&answers);
        let mut made = Vec::new();
        for piece in samples.chunks(2 * 77) {
            convolver.process(piece, &mut made);
        }
        convolver.finish(&mut made);
        assert_eq!(made.len(), samples.len());
        for at in (0..3000).step_by(37) {
            for (channel, answer) in answers.iter().enumerate() {
                let parts = answer.iter().enumerate().take(at + 1);
                let wanted: f32 = parts.map(|(n, part)| part * samples[2 * (at - n) + channel]).sum();
                let own = made[2 * at + channel];
                assert!((own - wanted).abs() < 2e-5 * 30.0, "{at} {channel}: {own}, not {wanted}");
            }
        }
    }

    #[test]
    fn long_answers_have_many_parts() {
        let mut answer = vec![0.0; 20_000];
        (answer[0], answer[19_999]) = (0.5, 1.0);
        let mut convolver = Convolver::new(&[answer]);
        let mut samples = vec![0.0; 30_000];
        samples[100] = 1.0;
        let mut made = Vec::new();
        convolver.process(&samples, &mut made);
        convolver.finish(&mut made);
        for (at, sample) in made.iter().enumerate() {
            let wanted = if at == 100 { 0.5 } else if at == 20_099 { 1.0 } else { 0.0 };
            assert!((sample - wanted).abs() < 1e-5, "{at}: {sample}");
        }
    }
}
