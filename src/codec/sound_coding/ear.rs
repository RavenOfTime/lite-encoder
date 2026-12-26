//! The ear model: how much noise each part of a spectrum hides.
//!
//! It follows the published models, ISO/IEC 11172-3's and 13818-7's
//! informative psychoacoustic model 2 and above all ITU-R BS.1387's (PEAQ)
//! basic ear: the power spectrum is weighted by the outer and middle ear,
//! gathered into partitions a quarter of a Bark wide, given the ear's own
//! noise (the threshold in quiet), spread over the neighbouring partitions,
//! more upwards the louder it is, and held for a moment after it ends. The
//! threshold lies a few dB below the result, and further below it where the
//! spectrum is made of tones, which hide noise less well than noise does.

use super::math::{exp2, log2, sum};
use crate::avx2::{self, Kernel};

/// Exponent excitations of several maskers add up with (BS.1387, 2.1.7).
const ADDITION: f32 = 0.4;
/// Width of a partition in Bark.
const STEP: f32 = 0.25;
/// Slope towards lower frequencies, in dB per Bark.
const DOWN_SLOPE: f32 = 27.0;
/// Slopes towards higher frequencies come in steps of half a dB per Bark
/// from the flattest up.
const FLATTEST: f32 = 4.0;
const SLOPES: usize = 80;
/// How far the threshold of noise lies below the excitation, in dB, up to 12
/// Bark. It grows in proportion to the frequency in Bark above.
const NOISE_OFFSET: f32 = 1.0;
/// How much further below it lies for tones.
const TONE_OFFSET: f32 = 6.0;
/// Loudness of a full-scale sine, in dB.
const FULL_SCALE_LEVEL: f32 = 92.0;
/// Power in a Hann-windowed spectrum per line of power in an MDCT spectrum,
/// for noise: the mean square of the window.
pub(crate) const HANN_POWER: f32 = 0.375;

/// One dB of power in log2: `log2(10) / 10`.
const LOG2_PER_DB: f32 = 0.332_192_8;

/// How the functions that a model's tables are made with are worked out.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Functions {
    /// In 32 bits. The last bit depends on the system's maths library.
    Single,
    /// In 64 bits and then rounded, which gives the same everywhere.
    Rounded,
}

impl Functions {
    /// `base^exponent`.
    fn power(self, base: f32, exponent: f32) -> f32 {
        match self {
            Functions::Single => base.powf(exponent),
            Functions::Rounded => f64::from(base).powf(f64::from(exponent)) as f32,
        }
    }

    fn exp(self, x: f32) -> f32 {
        match self {
            Functions::Single => x.exp(),
            Functions::Rounded => f64::from(x).exp() as f32,
        }
    }

    /// The Bark scale of BS.1387.
    fn bark(self, frequency: f32) -> f32 {
        let x = frequency / 650.0;
        7.0 * match self {
            Functions::Single => x.asinh(),
            Functions::Rounded => f64::from(x).asinh() as f32,
        }
    }
}

/// Most partitions a model has.
pub(crate) const MAX_PARTITIONS: usize = 144;

/// A value for each partition.
pub(crate) type Partitions = [f32; MAX_PARTITIONS];

/// The model for one transform length and sample rate.
pub(crate) struct Ear {
    /// First line of each partition, and the end of the last.
    pub starts: Vec<usize>,
    /// Width in quarters of a Bark, at least 1: what a partition counts for.
    pub width: Vec<f32>,
    /// From spectrum power to the ear's units, outer ear included.
    weight: Vec<f32>,
    /// The ear's own noise.
    quiet: Vec<f32>,
    /// Threshold over excitation, for noise maskers, in log2.
    offset: Vec<f32>,
    /// What one partition keeps of the next one's excitation, compressed.
    down: Vec<f32>,
    /// The same for the partition below, one row per slope: what is left one
    /// to four partitions further up.
    up: Vec<Vec<[f32; 4]>>,
    /// Share of a masker that stays in its partition, compressed, per slope.
    peak: Vec<f32>,
    /// Slope at a level of 0 dB, in dB per Bark.
    steepest: Vec<f32>,
    /// One over what a flat excitation is raised by when it spreads.
    level: Vec<f32>,
    /// What remains of the excitation one hop later.
    keep: Vec<f32>,
}

/// What the ear remembers of a channel from one hop to the next.
#[derive(Clone)]
pub(crate) struct Memory {
    past: Partitions,
}

impl Memory {
    pub(crate) fn new() -> Memory {
        Memory { past: [0.0; MAX_PARTITIONS] }
    }
}

impl Ear {
    /// For spectra of `lines` lines, half the length of the transform, that
    /// come every `lines` samples.
    pub(crate) fn new(sample_rate: u32, lines: usize) -> Ear {
        Ear::with_hop(sample_rate, lines, lines, Functions::Single)
    }

    /// The same for spectra that come every `hop` samples.
    pub(crate) fn with_hop(sample_rate: u32, lines: usize, hop: usize, functions: Functions) -> Ear {
        let rate = sample_rate as f32;
        let line_width = rate / (2 * lines) as f32;
        let mut starts = vec![0usize];
        let mut line = 1;
        while line < lines {
            let from = functions.bark(*starts.last().unwrap_or(&0) as f32 * line_width);
            if functions.bark(line as f32 * line_width) - from >= STEP * 0.98 {
                starts.push(line);
            }
            line += 1;
        }
        // A narrow rest joins the last partition.
        if starts.len() > 1 && functions.bark(lines as f32 * line_width) - functions.bark(starts[starts.len() - 1] as f32 * line_width) < STEP * 0.6 {
            starts.pop();
        }
        starts.push(lines);
        let count = starts.len() - 1;
        debug_assert!(count <= MAX_PARTITIONS);
        let edge = |p: usize| functions.bark(starts[p] as f32 * line_width);
        let centres: Vec<f32> = (0..count)
            .map(|p| ((starts[p] + starts[p + 1]) as f32 / 2.0 * line_width).max(20.0))
            .collect();
        let z: Vec<f32> = centres.iter().map(|&f| functions.bark(f)).collect();
        let width: Vec<f32> = (0..count).map(|p| ((edge(p + 1) - edge(p)) / STEP).max(1.0)).collect();

        // A full-scale sine peaks at a quarter of the transform's length.
        let peak_power = (32768.0 * lines as f32 / 2.0).powi(2);
        let scale = functions.power(10.0, FULL_SCALE_LEVEL / 10.0) / peak_power;
        let weight = centres
            .iter()
            .map(|f| {
                // The formula falls without end; past 24 kHz nothing is heard
                // anyway.
                let k = f.min(24_000.0) / 1000.0;
                let db = -0.6 * 3.64 * functions.power(k, -0.8) + 6.5 * functions.exp(-0.6 * (k - 3.3) * (k - 3.3)) - 1e-3 * functions.power(k, 3.6);
                scale * functions.power(10.0, db / 10.0)
            })
            .collect();
        let quiet = centres.iter().zip(&width).map(|(f, w)| w * functions.power(10.0, 0.4 * 0.364 * functions.power(f / 1000.0, -0.8))).collect();
        let offset = z.iter().map(|&z| -LOG2_PER_DB * NOISE_OFFSET * (z / 12.0).max(1.0)).collect();
        let steps: Vec<f32> = (0..count).map(|p| if p + 1 < count { z[p + 1] - z[p] } else { STEP }).collect();
        let down = steps.iter().map(|&s| functions.power(10.0, -DOWN_SLOPE * s * ADDITION / 10.0)).collect();
        let slope = |row: usize| FLATTEST + 0.5 * row as f32;
        let up = (0..SLOPES)
            .map(|row| {
                (0..count)
                    .map(|p| {
                        let mut left = 1.0;
                        std::array::from_fn(|i| {
                            let step = steps.get(p + i).copied().unwrap_or(STEP);
                            left *= functions.power(10.0, -slope(row) * step * ADDITION / 10.0);
                            left
                        })
                    })
                    .collect()
            })
            .collect();
        let peak = (0..SLOPES)
            .map(|row| {
                let below = functions.power(10.0, -DOWN_SLOPE * STEP / 10.0);
                let above = functions.power(10.0, -slope(row) * STEP / 10.0);
                functions.power(1.0 / (1.0 / (1.0 - below) + above / (1.0 - above)), ADDITION)
            })
            .collect();
        let keep = centres
            .iter()
            .map(|f| {
                let seconds = 0.008 + 100.0 / f.max(100.0) * 0.022;
                functions.exp(-(hop as f32 / rate) / seconds)
            })
            .collect();
        let mut ear = Ear {
            starts,
            width,
            weight,
            quiet,
            offset,
            down,
            up,
            peak,
            steepest: centres.iter().map(|f| 24.0 + 230.0 / f).collect(),
            level: vec![1.0; count],
            keep,
        };
        let mut flat = [0.0; MAX_PARTITIONS];
        ear.spread(&[1.0; MAX_PARTITIONS], &mut flat);
        ear.level = flat[..count].iter().map(|v| 1.0 / v).collect();
        ear
    }

    pub(crate) fn partitions(&self) -> usize {
        self.width.len()
    }

    /// Spread the excitation of every partition over its neighbours.
    #[inline(always)]
    fn spread(&self, excitation: &Partitions, out: &mut Partitions) {
        let count = self.partitions();
        // Room for the last step of four.
        let mut sum = [0.0f32; MAX_PARTITIONS + 4];
        let mut own: Partitions = [0.0; MAX_PARTITIONS];
        let mut level: Partitions = [0.0; MAX_PARTITIONS];
        for (level, &e) in level[..count].iter_mut().zip(excitation) {
            *level = log2(e);
        }
        for (own, &level) in own[..count].iter_mut().zip(&level) {
            *own = exp2(ADDITION * level);
        }
        let mut rows = [0u8; MAX_PARTITIONS];
        for p in 0..count {
            let slope = self.steepest[p] - 0.2 / LOG2_PER_DB * level[p];
            let row = ((slope - FLATTEST) * 2.0).clamp(0.0, (SLOPES - 1) as f32) as usize;
            rows[p] = row as u8;
            own[p] *= self.peak[row];
        }
        let mut below = 0.0;
        for p in (0..count).rev() {
            below = below * self.down[p] + own[p];
            sum[p] = below;
        }
        for p in 0..count {
            let mut part = own[p];
            let least = part * 1e-3;
            let further = self.up[usize::from(rows[p])][p..count].iter().step_by(4);
            for (sum, left) in sum[p + 1..].as_chunks_mut::<4>().0.iter_mut().zip(further) {
                for i in 0..4 {
                    sum[i] += part * left[i];
                }
                part *= left[3];
                if part < least {
                    break;
                }
            }
        }
        for ((out, sum), level) in out.iter_mut().zip(&sum[..count]).zip(&self.level) {
            *out = sum * sum * sum.sqrt() * level;
        }
    }

    /// The noise power each partition hides, in units of the spectrum
    /// `power`, one value per line.
    pub(crate) fn thresholds(&self, power_spectrum: &[f32], memory: &mut Memory, out: &mut Partitions, tonal: &mut Partitions) {
        avx2::run(Thresholds { ear: self, power_spectrum, memory, out, tonal });
    }

    #[inline(always)]
    fn find_thresholds(&self, power_spectrum: &[f32], memory: &mut Memory, out: &mut Partitions, tonal: &mut Partitions) {
        let count = self.partitions();
        let lines = self.starts[count];
        let spectrum = &power_spectrum[..lines];
        let mut excitation = [0.0f32; MAX_PARTITIONS];
        for p in 0..count {
            let power = sum(&spectrum[self.starts[p]..self.starts[p + 1]]);
            excitation[p] = power * self.weight[p] + self.quiet[p];
        }
        let mut spread = [0.0f32; MAX_PARTITIONS];
        self.spread(&excitation, &mut spread);
        self.tonality(spectrum, tonal);
        let mut hidden: Partitions = [0.0; MAX_PARTITIONS];
        for ((hidden, offset), tonal) in hidden.iter_mut().zip(&self.offset).zip(tonal.iter()) {
            *hidden = exp2(offset - LOG2_PER_DB * TONE_OFFSET * tonal);
        }
        for p in 0..count {
            let now = spread[p];
            let past = self.keep[p] * memory.past[p] + (1.0 - self.keep[p]) * now;
            memory.past[p] = past;
            out[p] = now.max(past) * hidden[p] / self.weight[p];
        }
    }

    /// How much each partition's spectrum looks like tones, 0 to 1, by its
    /// flatness: the geometric over the arithmetic mean of the power of the
    /// lines in and around it. Noise has a flatness of -2.5 dB.
    #[inline(always)]
    fn tonality(&self, spectrum: &[f32], out: &mut Partitions) {
        const NOISE: f32 = -4.0;
        const TONE: f32 = -14.0;
        let lines = spectrum.len();
        let mut logs = [0.0f32; 1024];
        for (log, &power) in logs[..lines].iter_mut().zip(spectrum) {
            *log = log2(power + 1e-3);
        }
        let mut means: Partitions = [1.0; MAX_PARTITIONS];
        for ((geometric, arithmetic), edge) in out.iter_mut().zip(&mut means).zip(self.starts.windows(2)) {
            let middle = (edge[0] + edge[1]) / 2;
            let start = edge[0].min(middle.saturating_sub(4));
            let end = edge[1].max(middle + 4).min(lines);
            let count = (end - start) as f32;
            *geometric = sum(&logs[start..end]) / count;
            *arithmetic = sum(&spectrum[start..end]) / count + 1e-3;
        }
        for (out, mean) in out.iter_mut().zip(means) {
            let flatness = (*out - log2(mean)) / LOG2_PER_DB;
            *out = ((flatness - NOISE) / (TONE - NOISE)).clamp(0.0, 1.0);
        }
    }
}

/// [`Ear::thresholds`], to be compiled twice.
struct Thresholds<'a> {
    ear: &'a Ear,
    power_spectrum: &'a [f32],
    memory: &'a mut Memory,
    out: &'a mut Partitions,
    tonal: &'a mut Partitions,
}

impl Kernel for Thresholds<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        self.ear.find_thresholds(self.power_spectrum, self.memory, self.out, self.tonal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_RATES: [u32; 13] =
        [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

    /// Thresholds, per line, of a spectrum heard for a while.
    fn thresholds(ear: &Ear, spectrum: &[f32]) -> Vec<f32> {
        let (mut memory, mut out, mut tonal) = (Memory::new(), [0.0; MAX_PARTITIONS], [0.0; MAX_PARTITIONS]);
        for _ in 0..20 {
            ear.thresholds(spectrum, &mut memory, &mut out, &mut tonal);
        }
        out[..ear.partitions()].to_vec()
    }

    #[test]
    fn partitions_cover_every_rate_and_length() {
        for rate in SAMPLE_RATES {
            for lines in [128, 1024] {
                let ear = Ear::new(rate, lines);
                assert!(ear.partitions() <= MAX_PARTITIONS, "{rate} {lines}: {}", ear.partitions());
                assert_eq!((ear.starts[0], ear.starts[ear.partitions()]), (0, lines));
                assert!(ear.starts.windows(2).all(|s| s[0] < s[1]));
                let quiet = thresholds(&ear, &vec![0.0; lines]);
                assert!(quiet.iter().all(|t| t.is_finite() && *t > 0.0), "{rate} {lines}");
            }
        }
    }

    #[test]
    fn a_sound_hides_noise_near_it_and_more_above_than_below() {
        let ear = Ear::new(48000, 1024);
        let quiet = thresholds(&ear, &[0.0; 1024]);
        let mut spectrum = [0.0f32; 1024];
        // Noise around 2 kHz, at about -30 dB.
        spectrum[80..90].fill((32768.0f32 * 512.0).powi(2) * 1e-3);
        let masked = thresholds(&ear, &spectrum);
        let raised = |line: usize| {
            let p = ear.starts.partition_point(|&s| s <= line) - 1;
            10.0 * (masked[p] / quiet[p]).log10()
        };
        assert!(raised(85) > 40.0, "{}", raised(85));
        assert!(raised(130) > raised(55) + 5.0, "{} {}", raised(130), raised(55));
        assert!(raised(2) < 1.0 && raised(900) < 3.0, "{} {}", raised(2), raised(900));
    }

    /// Tones hide less noise than noise of the same energy does.
    #[test]
    fn tones_hide_less_than_noise() {
        let ear = Ear::new(48000, 1024);
        let mut state = 3u32;
        // The power of a line of noise is spread exponentially.
        let noise: Vec<f32> = (0..1024)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                -1e10 * ((state >> 1) as f32 / 2f32.powi(31)).max(1e-9).ln()
            })
            .collect();
        let tones: Vec<f32> = (0..1024).map(|k| if k % 16 == 8 { 16e10 } else { 0.0 }).collect();
        let (n, t) = (thresholds(&ear, &noise), thresholds(&ear, &tones));
        let p = ear.starts.partition_point(|&s| s <= 400) - 1;
        let mean = |x: &[f32]| x[p - 4..p + 4].iter().sum::<f32>();
        let ratio = 10.0 * (mean(&n) / mean(&t)).log10();
        assert!((4.0..8.0).contains(&ratio), "{ratio}");
    }
}
