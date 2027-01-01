//! Sound in overlapping pieces, for filters that need to see some of it at once.

/// Cuts sound into pieces that overlap, and adds up what is made of them.
///
/// As many samples come out as go in, [`Self::late`] samples later than those
/// they belong to.
pub struct Pieces {
    length: usize,
    hop: usize,
    /// For each channel, the samples from the start of the next piece on.
    waiting: Vec<Vec<f32>>,
    /// For each channel that comes out, the sums from there on.
    sums: Vec<Vec<f32>>,
    late: usize,
    /// So many of the next samples lie before the start.
    early: usize,
    /// How many have come in, and how many went out.
    taken: u64,
    given: u64,
}

/// What is done to a piece: it gets one slice for each channel, and adds what
/// comes out of that to one for each channel of the output.
pub type Work<'a> = dyn FnMut(&[Vec<f32>], &mut [Vec<f32>]) + 'a;

impl Pieces {
    /// Pieces of `length` samples, `hop` samples from one to the next one.
    pub fn new(channels: (usize, usize), length: usize, hop: usize, late: usize) -> Self {
        let (length, hop) = (length.max(1), hop.clamp(1, length.max(1)));
        // The first sample is in as many pieces as all others.
        let early = length - hop;
        Pieces {
            length,
            hop,
            waiting: vec![vec![0.0; early]; channels.0.max(1)],
            sums: vec![vec![0.0; length]; channels.1.max(1)],
            late,
            early,
            taken: 0,
            given: 0,
        }
    }

    pub fn late(&self) -> usize {
        self.late
    }

    /// The next samples of all channels in turn. What is finished goes behind
    /// `output`.
    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>, work: &mut Work) {
        let channels = self.waiting.len();
        for (channel, waiting) in self.waiting.iter_mut().enumerate() {
            waiting.extend(samples.iter().skip(channel).step_by(channels));
        }
        self.taken += (samples.len() / channels) as u64;
        // The start of the output belongs to nothing.
        let silence = self.taken.min(self.late as u64).saturating_sub(self.given);
        output.resize(output.len() + silence as usize * self.sums.len(), 0.0);
        self.given += silence;
        while self.waiting[0].len() >= self.length {
            // What is too early waits.
            if self.taken - self.given < (self.hop - self.early.min(self.hop)) as u64 {
                break;
            }
            self.go_on(output, work);
        }
    }

    /// There is nothing more to come.
    pub fn finish(&mut self, output: &mut Vec<f32>, work: &mut Work) {
        while self.given < self.taken {
            // Behind the end is silence.
            let length = self.length.max(self.waiting[0].len());
            self.waiting.iter_mut().for_each(|waiting| waiting.resize(length, 0.0));
            self.go_on(output, work);
        }
    }

    /// One piece.
    fn go_on(&mut self, output: &mut Vec<f32>, work: &mut Work) {
        work(&self.waiting, &mut self.sums);
        let from = self.early.min(self.hop);
        self.early -= from;
        // Never more than went in.
        let count = ((self.hop - from) as u64).min(self.taken - self.given) as usize;
        for at in from..from + count {
            output.extend(self.sums.iter().map(|sum| sum[at]));
        }
        self.given += count as u64;
        for sum in &mut self.sums {
            sum.copy_within(self.hop.., 0);
            sum[self.length - self.hop..].fill(0.0);
        }
        self.waiting.iter_mut().for_each(|waiting| drop(waiting.drain(..self.hop)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pieces whose parts add up to what went in.
    fn same(pieces: &[Vec<f32>], sums: &mut [Vec<f32>]) {
        for (piece, sum) in pieces.iter().zip(sums) {
            piece.iter().zip(sum.iter_mut()).for_each(|(sample, sum)| *sum += sample / 4.0);
        }
    }

    #[test]
    fn as_much_comes_out_and_at_the_right_place() {
        for late in [0, 5, 16, 40] {
            for count in [0, 1, 3, 17, 100, 333] {
                let samples: Vec<f32> = (0..2 * count).map(|n| n as f32 + 1.0).collect();
                let mut pieces = Pieces::new((2, 2), 32, 8, late);
                let mut made = Vec::new();
                for part in samples.chunks(14) {
                    pieces.process(part, &mut made, &mut same);
                }
                pieces.finish(&mut made, &mut same);
                let mut wanted = vec![0.0; 2 * late];
                wanted.extend(&samples);
                wanted.truncate(samples.len());
                assert_eq!(made, wanted, "{count} samples, {late} late");
            }
        }
    }
}
