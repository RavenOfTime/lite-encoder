//! What sound is made of, frequency by frequency, and the colours for it. For
//! `showspectrum` and `showspectrumpic`.

use std::f64::consts::PI;

use crate::avx2::{self, Kernel};

/// How the samples of a piece of sound fade in and out, so that its ends do not
/// sound themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundWindow {
    Rectangle,
    Triangle,
    Hann,
    Hamming,
    Blackman,
    Welch,
    FlatTop,
    BlackmanHarris,
    BlackmanNuttall,
    BartlettHann,
    Sine,
    Nuttall,
    Lanczos,
    Tukey,
    Bohman,
}

impl SoundWindow {
    pub const NAMES: [(&'static str, SoundWindow); 16] = [
        ("rect", SoundWindow::Rectangle),
        ("bartlett", SoundWindow::Triangle),
        ("hann", SoundWindow::Hann),
        ("hanning", SoundWindow::Hann),
        ("hamming", SoundWindow::Hamming),
        ("blackman", SoundWindow::Blackman),
        ("welch", SoundWindow::Welch),
        ("flattop", SoundWindow::FlatTop),
        ("bharris", SoundWindow::BlackmanHarris),
        ("bnuttall", SoundWindow::BlackmanNuttall),
        ("bhann", SoundWindow::BartlettHann),
        ("sine", SoundWindow::Sine),
        ("nuttall", SoundWindow::Nuttall),
        ("lanczos", SoundWindow::Lanczos),
        ("tukey", SoundWindow::Tukey),
        ("bohman", SoundWindow::Bohman),
    ];

    /// How far pieces of sound usually go over each other with this window, so
    /// that every sample counts about as much. Most are in the paper of
    /// G. Heinzel and others that is named below; the numbers are what ffmpeg
    /// was measured to take.
    pub fn usual_overlap(self) -> f64 {
        match self {
            SoundWindow::Rectangle => 0.0,
            SoundWindow::Triangle | SoundWindow::Hann | SoundWindow::Hamming | SoundWindow::BartlettHann => 0.5,
            SoundWindow::Blackman | SoundWindow::BlackmanHarris | SoundWindow::BlackmanNuttall => 0.661,
            SoundWindow::Welch => 0.293,
            SoundWindow::FlatTop => 0.841,
            SoundWindow::Nuttall => 0.663,
            SoundWindow::Tukey => 0.33,
            SoundWindow::Sine | SoundWindow::Lanczos | SoundWindow::Bohman => 0.75,
        }
    }

    /// Its height at `x` from -1 to 1, with the middle at 0. Most are in F. J.
    /// Harris, "On the Use of Windows for Harmonic Analysis with the Discrete
    /// Fourier Transform" (Proceedings of the IEEE, 1978), the flat one in
    /// G. Heinzel and others, "Spectrum and spectral density estimation by the
    /// Discrete Fourier transform" (2002).
    fn at(self, x: f64) -> f64 {
        let far = x.abs();
        // A sum of cosines, whose signs take turns from the edge on.
        let sum = |parts: &[f64]| {
            let terms = parts.iter().enumerate();
            terms.map(|(k, part)| part * (PI * k as f64 * x).cos()).sum::<f64>()
        };
        match self {
            SoundWindow::Rectangle => 1.0,
            SoundWindow::Triangle => 1.0 - far,
            SoundWindow::Hann => sum(&[0.5, 0.5]),
            SoundWindow::Hamming => sum(&[0.54, 0.46]),
            SoundWindow::Blackman => sum(&[7938.0 / 18608.0, 9240.0 / 18608.0, 1430.0 / 18608.0]),
            SoundWindow::Welch => 1.0 - x * x,
            SoundWindow::FlatTop => sum(&[
                1.0,
                1.985844164102,
                1.791176438506,
                1.282075284005,
                0.667777530266,
                0.240160796576,
                0.056656381764,
                0.008134974479,
                0.000624544650,
                0.000019808998,
                0.000000132974,
            ]),
            SoundWindow::BlackmanHarris => sum(&[0.35875, 0.48829, 0.14128, 0.01168]),
            SoundWindow::BlackmanNuttall => sum(&[0.3635819, 0.4891775, 0.1365995, 0.0106411]),
            SoundWindow::BartlettHann => 0.62 - 0.24 * far + 0.38 * (PI * x).cos(),
            SoundWindow::Sine => (PI / 2.0 * x).cos(),
            SoundWindow::Nuttall => sum(&[0.355768, 0.487396, 0.144232, 0.012604]),
            SoundWindow::Lanczos if far < 1e-9 => 1.0,
            SoundWindow::Lanczos => (PI * x).sin() / (PI * x),
            SoundWindow::Tukey if far < 0.3 => 1.0,
            SoundWindow::Tukey => 0.5 + 0.5 * (PI * (far - 0.3) / 0.7).cos(),
            SoundWindow::Bohman => (1.0 - far) * (PI * far).cos() + (PI * far).sin() / PI,
        }
    }

    /// As many heights, with the ends at both ends.
    pub fn samples(self, length: usize) -> Vec<f64> {
        let last = (length.max(2) - 1) as f64;
        (0..length).map(|n| self.at(2.0 * n as f64 / last - 1.0)).collect()
    }
}

/// A Fourier transform whose length is a power of two.
struct Fourier {
    length: usize,
    /// `e^(-2 pi i k / length)` for the first half of the circle.
    turns: [Vec<f64>; 2],
}

impl Fourier {
    fn new(length: usize) -> Self {
        debug_assert!(length.is_power_of_two());
        let angle = |k: usize| -2.0 * PI * k as f64 / length as f64;
        let turns = [
            (0..length / 2).map(|k| angle(k).cos()).collect(),
            (0..length / 2).map(|k| angle(k).sin()).collect(),
        ];
        Fourier { length, turns }
    }

    fn run(&self, re: &mut [f64], im: &mut [f64]) {
        let bits = self.length.trailing_zeros();
        for at in 1..self.length {
            let other = at.reverse_bits() >> (usize::BITS - bits);
            if at < other {
                re.swap(at, other);
                im.swap(at, other);
            }
        }
        avx2::run(Butterflies { turns: &self.turns, re, im });
    }
}

struct Butterflies<'a> {
    turns: &'a [Vec<f64>; 2],
    re: &'a mut [f64],
    im: &'a mut [f64],
}

impl Kernel for Butterflies<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Butterflies { turns: [cos, sin], re, im } = self;
        let length = re.len();
        let mut half = 1;
        // The turns of a stage next to each other, so that several are read at once.
        let [mut c, mut s] = [(); 2].map(|()| Vec::<f64>::with_capacity(length / 2));
        while half < length {
            let step = length / (2 * half);
            c.clear();
            s.clear();
            c.extend(cos.iter().step_by(step));
            s.extend(sin.iter().step_by(step));
            for (re, im) in re.chunks_exact_mut(2 * half).zip(im.chunks_exact_mut(2 * half)) {
                let ((ar, br), (ai, bi)) = (re.split_at_mut(half), im.split_at_mut(half));
                let (c, s) = (&c[..half], &s[..half]);
                let (br, ai, bi) = (&mut br[..half], &mut ai[..half], &mut bi[..half]);
                for k in 0..half {
                    let (r, i) = (br[k] * c[k] - bi[k] * s[k], br[k] * s[k] + bi[k] * c[k]);
                    (br[k], bi[k]) = (ar[k] - r, ai[k] - i);
                    (ar[k], ai[k]) = (ar[k] + r, ai[k] + i);
                }
            }
            half *= 2;
        }
    }
}

/// How loud each of a row of frequencies is in a piece of sound. The pieces can
/// have any length, and the frequencies any distance: this is the chirp z
/// transform (L. Rabiner, R. Schafer and C. Rader, 1969).
pub struct Spectrum {
    /// The window, turned as the transform asks for it.
    turns: [Vec<f64>; 2],
    fourier: Fourier,
    /// What the turned samples are folded with. None if the plain transform
    /// gives the same.
    chirp: Option<[Vec<f64>; 2]>,
    rows: usize,
    /// The sum of the squares of the window.
    pub power: f64,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Spectrum {
    /// For pieces of `length` samples and `rows` frequencies from `first` on,
    /// each `step` more than the one before, in turns per sample.
    pub fn new(window: SoundWindow, length: usize, rows: usize, first: f64, step: f64) -> Self {
        let window = window.samples(length);
        let power = window.iter().map(|own| own * own).sum();
        let is_plain =
            length.is_power_of_two() && rows <= length && first == 0.0 && step * length as f64 == 1.0;
        let size = if is_plain { length } else { (length + rows).next_power_of_two() };
        let fourier = Fourier::new(size);
        // Whole turns do not count, and large angles are not exact.
        let bend = |n: usize| (step * (n as f64).powi(2)) % 2.0 * PI;
        let angle = |n: usize| if is_plain { 0.0 } else { -(first * n as f64 % 1.0) * 2.0 * PI - bend(n) };
        let turns = [
            window.iter().enumerate().map(|(n, own)| own * angle(n).cos()).collect(),
            window.iter().enumerate().map(|(n, own)| own * angle(n).sin()).collect(),
        ];
        let chirp = (!is_plain).then(|| {
            let (mut re, mut im) = (vec![0.0; size], vec![0.0; size]);
            // From the last sample at the first frequency to the first one at the
            // last. What is before 0 stands at the end.
            for (n, at) in (0..rows).map(|n| (n, n)).chain((1..length).map(|n| (n, size - n))) {
                (re[at], im[at]) = (bend(n).cos() / size as f64, bend(n).sin() / size as f64);
            }
            fourier.run(&mut re, &mut im);
            [re, im]
        });
        Spectrum { turns, fourier, chirp, rows, power, re: vec![0.0; size], im: vec![0.0; size] }
    }

    /// How many samples a piece has.
    pub fn length(&self) -> usize {
        self.turns[0].len()
    }

    /// Add how loud each frequency is to `sums`.
    pub fn add(&mut self, samples: impl Iterator<Item = f32>, sums: &mut [f64]) {
        let Spectrum { turns: [cos, sin], fourier, chirp, rows, re, im, .. } = self;
        re.fill(0.0);
        im.fill(0.0);
        for (at, sample) in samples.enumerate().take(cos.len()) {
            let sample = f64::from(sample);
            (re[at], im[at]) = (sample * cos[at], sample * sin[at]);
        }
        fourier.run(re, im);
        if let Some([chirp_re, chirp_im]) = chirp {
            for (((re, im), c), s) in re.iter_mut().zip(im.iter_mut()).zip(chirp_re).zip(chirp_im) {
                // The other way round this is the transform back.
                (*re, *im) = (*re * *c - *im * *s, -(*re * *s + *im * *c));
            }
            fourier.run(re, im);
        }
        for ((sum, re), im) in sums.iter_mut().zip(re).zip(im).take(*rows) {
            *sum += (*re * *re + *im * *im).sqrt();
        }
    }
}

/// How light a frequency is for its loudness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpectrumScale {
    /// The root of this degree.
    Root(u8),
    /// In decibels, from `limit - range` to `limit`.
    Logarithmic { limit: f64, range: f64 },
}

/// The colours from silent to loud.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpectrumColours {
    /// Each channel has a hue of its own.
    ByChannel,
    /// From a table: how loud in 1/1000, and Y, U and V from 0 to 255.
    Table(&'static [[u16; 4]]),
}

/// What a drawing of a spectrum is like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectrumLook {
    pub scale: SpectrumScale,
    pub colours: SpectrumColours,
    pub gain: f64,
    pub saturation: f64,
    /// Turns the hues, in half turns.
    pub rotation: f64,
    /// Whether every channel has its own part of the picture.
    pub is_split: bool,
}

impl SpectrumLook {
    /// From 0 to 1 how light a frequency is, for its loudness in the transform
    /// and the power of the window.
    fn level(&self, loudness: f64, power: f64) -> f64 {
        let level = match self.scale {
            SpectrumScale::Root(degree) => {
                (loudness * self.gain / power.sqrt()).powf(1.0 / f64::from(degree))
            }
            SpectrumScale::Logarithmic { limit, range } => {
                1.0 + (20.0 * (loudness * self.gain / power).log10() - limit) / range
            }
        };
        level.clamp(0.0, 1.0)
    }

    /// Y, and how far U and V are from the middle, for a level of a channel.
    /// All go to 1.
    fn colour(&self, level: f64, channel: usize, channels: usize) -> [f64; 3] {
        let part = if self.is_split { 1.0 } else { 1.0 / channels as f64 };
        let turn = PI * self.rotation;
        let [y, u, v] = match self.colours {
            SpectrumColours::ByChannel => {
                let hue = 2.0 * PI * channel as f64 / channels as f64 + turn;
                let strength = match (channels, self.is_split) {
                    (1, _) => 0.0,
                    (_, true) => 0.5,
                    (_, false) => PI / 2.0,
                };
                [level, level * strength * hue.sin(), level * strength * hue.cos()]
            }
            SpectrumColours::Table(table) => {
                let level = level * 1000.0;
                let at = table.partition_point(|point| f64::from(point[0]) <= level);
                let next = table[at.clamp(1, table.len() - 1)].map(f64::from);
                let last = table[at.clamp(1, table.len() - 1) - 1].map(f64::from);
                let way = (level - last[0]) / (next[0] - last[0]);
                let [y, u, v] = [1, 2, 3].map(|own| (last[own] + (next[own] - last[own]) * way) / 256.0);
                [y, (u - 0.5) * (1.0 + turn.sin()), (v - 0.5) * (1.0 - turn.sin())]
            }
        };
        [y * part, u * part * self.saturation, v * part * self.saturation]
    }

    /// The colour of a level by itself, as red, green and blue. For a legend.
    pub fn sample(&self, level: f64) -> [u8; 3] {
        let alone = SpectrumLook { is_split: true, ..*self };
        rgb(alone.colour(level, 0, 1))
    }

    /// The colours of one piece of sound from the lowest frequency to the
    /// highest one, as red, green and blue. `loud` has the frequencies of every
    /// channel. Split channels follow each other. With `octaves`, the highest
    /// frequency, the rows go up by even factors.
    pub fn colours(&self, loud: &[Vec<f64>], power: f64, octaves: Option<f64>) -> Vec<[u8; 3]> {
        let rows = loud.first().map_or(0, Vec::len);
        // The levels are what gets read between two frequencies, not the
        // loudness: ffmpeg's pictures only agree this way round.
        let level = |own: &Vec<f64>| {
            let levels: Vec<f64> = own.iter().map(|&own| self.level(own, power)).collect();
            match octaves {
                Some(most) => by_octaves(&levels, most),
                None => levels,
            }
        };
        let levels: Vec<Vec<f64>> = loud.iter().map(level).collect();
        let of = |channel: usize, row: usize| self.colour(levels[channel][row], channel, loud.len());
        if self.is_split {
            let all = (0..loud.len()).flat_map(|channel| (0..rows).map(move |row| (channel, row)));
            return all.map(|(channel, row)| rgb(of(channel, row))).collect();
        }
        let sum = |row| {
            let all = (0..loud.len()).map(|channel| of(channel, row));
            all.fold([0.0; 3], |sum, own| [0, 1, 2].map(|at| sum[at] + own[at]))
        };
        (0..rows).map(|row| rgb(sum(row))).collect()
    }
}

/// YUV of the whole range by BT.601, as ffmpeg takes these colours.
fn rgb([y, u, v]: [f64; 3]) -> [u8; 3] {
    let whole = |own: f64| (own * 256.0).round().clamp(0.0, 255.0);
    let (y, u, v) = (whole(y), whole(u + 0.5) - 128.0, whole(v + 0.5) - 128.0);
    let made = [y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u];
    made.map(|own| own.round().clamp(0.0, 255.0) as u8)
}

/// Levels by even steps of frequency, read at steps that grow: 20 Hz and what
/// goes from 20 Hz to the highest frequency, `most`, by even factors.
fn by_octaves(levels: &[f64], most: f64) -> Vec<f64> {
    let rows = levels.len();
    let read = |row: usize| {
        let frequency = 20.0 + 20.0 * (most / 20.0).max(1.0).powf(row as f64 / rows as f64);
        let place = (frequency / most * rows as f64).clamp(0.0, (rows - 1) as f64);
        let (at, way) = (place as usize, place.fract());
        levels[at] + (levels[(at + 1).min(rows - 1)] - levels[at]) * way
    };
    (0..rows).map(read).collect()
}

/// The table of a name.
pub fn spectrum_colours(name: &str) -> Option<SpectrumColours> {
    let table: &'static [[u16; 4]] = match name {
        "channel" => return Some(SpectrumColours::ByChannel),
        "intensity" => &[
            [0, 0, 128, 127], [128, 9, 167, 121], [297, 47, 173, 171], [600, 72, 87, 248],
            [725, 165, 34, 192], [781, 196, 18, 170], [906, 243, 74, 137], [1000, 255, 126, 128],
        ],
        "rainbow" => &[
            [0, 1, 128, 128], [129, 44, 188, 137], [249, 29, 186, 119], [381, 119, 193, 53],
            [600, 111, 73, 58], [717, 196, 24, 140], [731, 204, 19, 149], [859, 136, 82, 199],
            [1000, 74, 94, 224],
        ],
        "moreland" => &[
            [0, 45, 180, 111], [129, 126, 177, 106], [237, 160, 164, 108], [377, 199, 140, 119],
            [596, 201, 117, 140], [721, 179, 103, 163], [857, 137, 100, 182], [1000, 69, 116, 202],
        ],
        "nebulae" => &[
            [0, 10, 134, 131], [183, 19, 136, 130], [426, 33, 134, 133], [570, 51, 130, 138],
            [667, 103, 116, 161], [767, 120, 105, 187], [871, 141, 105, 187],
            [1000, 254, 127, 128],
        ],
        "fire" => &[
            [0, 0, 128, 127], [225, 43, 131, 127], [412, 59, 118, 137], [554, 73, 106, 150],
            [657, 92, 92, 164], [767, 125, 74, 171], [871, 164, 73, 161], [1000, 255, 127, 128],
        ],
        "fiery" => &[
            [0, 0, 127, 128], [221, 35, 116, 161], [450, 52, 101, 199], [562, 112, 85, 196],
            [661, 153, 68, 182], [771, 193, 40, 154], [869, 221, 100, 134], [1000, 255, 127, 128],
        ],
        "fruit" => &[
            [0, 0, 128, 127], [197, 29, 135, 119], [297, 59, 119, 90], [398, 85, 91, 85],
            [494, 114, 71, 103], [598, 150, 50, 145], [699, 191, 62, 177], [1000, 99, 79, 220],
        ],
        "cool" => &[
            [0, 0, 129, 126], [149, 0, 255, 0], [1000, 255, 0, 255],
        ],
        "magma" => &[
            [0, 0, 128, 127], [100, 23, 174, 120], [229, 43, 158, 143], [347, 84, 138, 178],
            [472, 95, 128, 188], [639, 128, 103, 213], [920, 205, 80, 151], [1000, 255, 126, 128],
        ],
        "green" => &[
            [0, 0, 128, 127], [751, 129, 128, 0], [1000, 255, 128, 127],
        ],
        "viridis" => &[
            [0, 1, 128, 128], [100, 57, 156, 142], [223, 91, 154, 105], [323, 102, 148, 90],
            [472, 118, 136, 75], [632, 137, 115, 78], [773, 159, 85, 97], [1000, 204, 46, 134],
        ],
        "plasma" => &[
            [0, 1, 129, 128], [100, 39, 193, 129], [580, 91, 154, 174], [699, 137, 68, 171],
            [799, 180, 42, 158], [910, 211, 56, 145], [1000, 255, 126, 128],
        ],
        "cividis" => &[
            [0, 0, 128, 127], [193, 39, 151, 111], [492, 71, 149, 115], [608, 100, 134, 125],
            [757, 137, 117, 131], [817, 166, 90, 138], [900, 207, 53, 148], [1000, 255, 126, 128],
        ],
        "terrain" => &[
            [0, 0, 129, 128], [149, 0, 255, 128], [600, 255, 0, 0], [717, 255, 0, 120],
            [851, 255, 0, 255], [1000, 255, 126, 129],
        ],
        _ => return None,
    };
    Some(SpectrumColours::Table(table))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// By the definition of the transform.
    fn slowly(samples: &[f32], window: SoundWindow, frequency: f64) -> f64 {
        let window = window.samples(samples.len());
        let mut sums = [0.0f64; 2];
        for (n, (sample, own)) in samples.iter().zip(window).enumerate() {
            let angle = 2.0 * PI * frequency * n as f64;
            sums[0] += f64::from(*sample) * own * angle.cos();
            sums[1] += f64::from(*sample) * own * angle.sin();
        }
        sums[0].hypot(sums[1])
    }

    #[test]
    fn spectra_are_those_of_the_definition() {
        for (length, rows, first, step) in [
            (64, 32, 0.0, 1.0 / 64.0),
            (2, 1, 0.0, 0.5),
            (70, 35, 0.0, 1.0 / 70.0),
            (64, 33, 0.0625, 0.25 / 32.0),
            (50, 300, 0.1, 0.001),
            (1, 3, 0.0, 0.1),
        ] {
            let samples: Vec<f32> = (0..length).map(|n| ((n * n * 7 + n) % 19) as f32 / 9.0 - 1.0).collect();
            let mut spectrum = Spectrum::new(SoundWindow::Hamming, length, rows, first, step);
            let mut sums = vec![0.0; rows];
            spectrum.add(samples.iter().copied(), &mut sums);
            for (row, own) in sums.iter().enumerate() {
                let wanted = slowly(&samples, SoundWindow::Hamming, first + step * row as f64);
                assert!((own - wanted).abs() < 1e-9 * length as f64, "{length} {rows}: {own} {wanted}");
            }
        }
    }

    #[test]
    fn windows_are_highest_in_the_middle() {
        for (name, window) in SoundWindow::NAMES {
            let samples = window.samples(33);
            let most = samples.iter().copied().fold(0.0, f64::max);
            assert!((samples[16] - most).abs() < 1e-9, "{name}");
            assert!((0..33).all(|n| (samples[n] - samples[32 - n]).abs() < 1e-9), "{name}");
        }
    }

    #[test]
    fn colours_go_by_loudness_and_channel() {
        let look = SpectrumLook {
            scale: SpectrumScale::Root(2),
            colours: SpectrumColours::ByChannel,
            gain: 1.0,
            saturation: 1.0,
            rotation: 0.0,
            is_split: false,
        };
        // Alone a channel is grey, and two of them are of opposite hues.
        assert_eq!(look.colours(&[vec![0.0, 0.25, 9.0]], 1.0, None), [[0; 3], [128; 3], [255; 3]]);
        let both = look.colours(&[vec![1.0, 0.0], vec![0.0, 1.0]], 1.0, None);
        assert!(both[0][0] > 200 && both[1][0] == 0 && both[1][1] > 200, "{both:?}");
        // By octaves the four rows are at 40, 48.3, 60 and 76.6 Hz of 80, and
        // the second one is 0.41 of the way from the level 0.25 to 1.
        let grown = look.colours(&[vec![0.0, 0.0, 0.0625, 1.0]], 1.0, Some(80.0));
        assert_eq!(grown.iter().map(|own| own[0]).collect::<Vec<u8>>(), [64, 144, 255, 255]);
        let table = spectrum_colours("intensity").unwrap();
        let look = SpectrumLook {
            colours: table,
            scale: SpectrumScale::Logarithmic { limit: 0.0, range: 120.0 },
            ..look
        };
        let made = look.colours(&[vec![1e-7, 1e-3, 1.0]], 1.0, None);
        // The table is of Y, U and V, whose way to RGB rounds.
        assert!(made[0].iter().all(|own| *own <= 4) && made[2].iter().all(|own| *own >= 251), "{made:?}");
        // Half of the way is red: between 47, 173, 171 and 72, 87, 248 in YUV.
        assert!(made[1][0] > 190 && made[1][1] < 20 && made[1][2] < 60, "{made:?}");
    }
}
