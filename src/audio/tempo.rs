//! Sound that is faster or slower and keeps its pitch.

/// Of one piece, in seconds. Shorter ones lose low tones, and longer ones
/// repeat what should be heard once.
const PIECE: f64 = 0.06;

/// How far a piece may be from its place, in seconds: a wave of 70 Hz fits.
const REACH: f64 = 0.0145;

/// Every so many samples are one while a place is looked for roughly.
const COARSE: usize = 4;

/// Plays interleaved sound `tempo` times as fast.
///
/// The output is made of pieces of the input that overlap by half, each blended
/// into the next. A piece starts a little before or after the place where it
/// should, there where it is most like what would have followed the piece before
/// it, so that the waves of both go on in each other.
pub struct Tempo {
    channels: usize,
    tempo: f64,
    /// Half a piece, in samples of one channel.
    half: usize,
    reach: usize,
    /// How much of the new piece is heard at each sample of the overlap.
    slope: Vec<f32>,
    /// What may still be needed of the input. `mono` is all its channels
    /// together, and `rough` has one value for [`COARSE`] of those.
    input: Vec<f32>,
    mono: Vec<f32>,
    /// How many samples came before those.
    gone: usize,
    /// How many samples came in, and how many went out.
    taken: usize,
    given: usize,
    /// How many pieces there were.
    pieces: usize,
    /// Where the sound after the first half of the last piece is.
    next: usize,
}

impl Tempo {
    pub fn new(channels: usize, rate: u32, tempo: f64) -> Self {
        let rate = f64::from(rate);
        let half = ((PIECE / 2.0 * rate) as usize).max(16) / COARSE * COARSE;
        let slope = |n| {
            let turn = std::f64::consts::PI * (n as f64 + 0.5) / half as f64;
            (0.5 - 0.5 * turn.cos()) as f32
        };
        Tempo {
            channels: channels.max(1),
            tempo,
            half,
            reach: (REACH * rate) as usize,
            slope: (0..half).map(slope).collect(),
            input: Vec::new(),
            mono: Vec::new(),
            gone: 0,
            taken: 0,
            given: 0,
            pieces: 0,
            next: 0,
        }
    }

    /// Take the next samples, and append what is finished to `output`.
    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        self.input.extend_from_slice(samples);
        let frames = samples.chunks_exact(self.channels);
        self.taken += frames.len();
        self.mono.extend(frames.map(|frame| frame.iter().sum::<f32>()));
        while self.place() + self.reach + 2 * self.half <= self.taken {
            self.piece(output);
        }
    }

    /// Append the rest. In all, `n` samples give `n / tempo`.
    pub fn finish(&mut self, output: &mut Vec<f32>) {
        let wanted = (self.taken as f64 / self.tempo).round() as usize;
        let start = output.len();
        let before = self.given;
        // Silence stands for what comes after the end.
        let padding = self.reach + 2 * self.half + COARSE;
        self.input.resize(self.input.len() + padding * self.channels, 0.0);
        self.mono.resize(self.mono.len() + padding, 0.0);
        while self.given < wanted {
            // A piece may not start where there is nothing but that.
            if self.place() >= self.taken + self.reach {
                output.resize(start + (wanted - before) * self.channels, 0.0);
                self.given = wanted;
                break;
            }
            self.piece(output);
        }
        output.truncate(start + (wanted - before) * self.channels);
        (self.input, self.mono) = Default::default();
    }

    /// Where the next piece should start.
    fn place(&self) -> usize {
        ((self.pieces * self.half) as f64 * self.tempo).round() as usize
    }

    /// Make the overlap of the last piece with the next one.
    fn piece(&mut self, output: &mut Vec<f32>) {
        let place = self.place();
        let start = if self.pieces == 0 { 0 } else { self.best(place) };
        let from = (start - self.gone) * self.channels;
        let size = self.half * self.channels;
        if self.pieces == 0 {
            // Nothing comes before it, so it doesn't fade in.
            output.extend_from_slice(&self.input[from..from + size]);
        } else {
            let old = (self.next - self.gone) * self.channels;
            let (old, new) = (&self.input[old..old + size], &self.input[from..from + size]);
            let frames = old.chunks_exact(self.channels).zip(new.chunks_exact(self.channels));
            for ((old, new), part) in frames.zip(&self.slope) {
                output.extend(old.iter().zip(new).map(|(old, new)| old + (new - old) * part));
            }
        }
        self.given += self.half;
        self.pieces += 1;
        self.next = start + self.half;
        // Drop what no later piece can reach.
        let least = self.next.min(self.place().saturating_sub(self.reach)).min(self.taken);
        if least > self.gone + 8 * self.half {
            let count = least - self.gone;
            self.input.drain(..count * self.channels);
            self.mono.drain(..count);
            self.gone = least;
        }
    }

    /// Where within reach of `place` the sound is most like that at `next`.
    fn best(&self, place: usize) -> usize {
        let first = place.saturating_sub(self.reach).max(self.gone);
        let last = place + self.reach;
        if (first..=last).contains(&self.next) {
            // It simply goes on.
            return self.next;
        }
        let wanted = &self.mono[self.next - self.gone..][..self.half];
        let all = &self.mono[first - self.gone..last - self.gone + self.half];

        let rough = |samples: &[f32]| -> Vec<f32> {
            samples.as_chunks::<COARSE>().0.iter().map(|some| some.iter().sum()).collect()
        };
        let near = closest(&rough(wanted), &rough(all)) * COARSE;
        let from = near.saturating_sub(COARSE);
        let to = (near + COARSE).min(last - first);
        first + from + closest(wanted, &all[from..to + self.half])
    }
}

/// Where in `all` there is what is most like `wanted`, however loud it is.
fn closest(wanted: &[f32], all: &[f32]) -> usize {
    let size = wanted.len();
    let square = |samples: &[f32]| samples.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>();
    let mut power = square(&all[..size]);
    let (mut best, mut most) = (0, f64::MIN);
    for at in 0..=all.len() - size {
        let part = &all[at..at + size];
        if at > 0 {
            power += f64::from(part[size - 1]).powi(2) - f64::from(all[at - 1]).powi(2);
        }
        let likeness = f64::from(product(wanted, part)) / power.max(1e-9).sqrt();
        if likeness > most {
            (best, most) = (at, likeness);
        }
    }
    best
}

fn product(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let mut sums = [0.0_f32; LANES];
    let (a, rest_a) = a.as_chunks::<LANES>();
    let (b, rest_b) = b.as_chunks::<LANES>();
    for (a, b) in a.iter().zip(b) {
        for lane in 0..LANES {
            sums[lane] += a[lane] * b[lane];
        }
    }
    let rest: f32 = rest_a.iter().zip(rest_b).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn play(samples: &[f32], channels: usize, tempo: f64, block: usize) -> Vec<f32> {
        let mut player = Tempo::new(channels, 48_000, tempo);
        let mut output = Vec::new();
        for block in samples.chunks(block * channels) {
            player.process(block, &mut output);
        }
        player.finish(&mut output);
        output
    }

    fn tone(frequency: f64, count: usize) -> Vec<f32> {
        (0..count).map(|n| (0.5 * (TAU * frequency * n as f64 / 48_000.0).sin()) as f32).collect()
    }

    /// How much of a frequency there is, 1 for a full tone.
    fn part(samples: &[f32], frequency: f64) -> f64 {
        let sum = |of: fn(f64) -> f64| -> f64 {
            let wave = |n: usize| of(TAU * frequency * n as f64 / 48_000.0);
            samples.iter().enumerate().map(|(n, s)| f64::from(*s) * wave(n)).sum()
        };
        2.0 * sum(f64::cos).hypot(sum(f64::sin)) / samples.len() as f64
    }

    #[test]
    fn a_tone_keeps_its_pitch_and_its_loudness() {
        for tempo in [0.5, 0.8, 1.25, 2.0, 3.7] {
            for frequency in [110.0, 440.0, 3000.0] {
                let made = play(&tone(frequency, 96_000), 1, tempo, 1024);
                assert_eq!(made.len(), (96_000.0 / tempo).round() as usize);
                let middle = &made[4800..made.len() - 4800];
                let power = middle.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>();
                let loud = (2.0 * power / middle.len() as f64).sqrt();
                assert!((loud - 0.5).abs() < 0.02, "{tempo}, {frequency}: {loud}");
                // Short enough that small steps of the phase do not matter.
                let short = &middle[..4800];
                assert!(part(short, frequency) > 0.45, "{tempo}, {frequency}");
            }
        }
    }

    #[test]
    fn one_leaves_everything_as_it_is_and_blocks_make_no_difference() {
        let mut state = 1_u32;
        let noise: Vec<f32> = (0..60_000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state as f32 / u32::MAX as f32 - 0.5
            })
            .collect();
        assert!(play(&noise, 2, 1.0, 333) == noise);
        assert!(play(&noise, 2, 1.7, 100) == play(&noise, 2, 1.7, 30_000));
    }

    #[test]
    fn very_short_sound_works() {
        for count in [0, 1, 100, 3000] {
            for tempo in [0.5, 1.0, 100.0] {
                let made = play(&tone(440.0, count), 1, tempo, 64);
                assert_eq!(made.len(), (count as f64 / tempo).round() as usize);
            }
        }
    }
}
