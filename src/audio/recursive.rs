//! Chains of filters that go by what they gave before, of any order: the bands of
//! an equaliser as steep as wanted, crossovers, and filters given by their numbers.

use std::f64::consts::{PI, TAU};

/// One filter in a chain. `ahead` belongs to the samples that come in and `back` to
/// those that went out, from the newest one on; the first of `back` is 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    ahead: Vec<f64>,
    back: Vec<f64>,
    state: Vec<f64>,
}

impl Section {
    /// `None` if the first of `back` is 0 or missing.
    pub fn new(mut ahead: Vec<f64>, mut back: Vec<f64>) -> Option<Self> {
        let first = back.first().copied().filter(|first| *first != 0.0)?;
        let size = ahead.len().max(back.len()).max(2);
        ahead.resize(size, 0.0);
        back.resize(size, 0.0);
        ahead.iter_mut().chain(&mut back).for_each(|part| *part /= first);
        Some(Section { ahead, back, state: vec![0.0; size - 1] })
    }

    /// The same one from numbers that are known to be right.
    fn of(ahead: Vec<f64>, back: Vec<f64>) -> Self {
        let state = vec![0.0; ahead.len() - 1];
        Section { ahead, back, state }
    }

    fn times(mut self, gain: f64) -> Self {
        self.ahead.iter_mut().for_each(|part| *part *= gain);
        self
    }

    /// The gain at the lowest frequencies, above and below the line.
    fn bottom(&self) -> [f64; 2] {
        [&self.ahead, &self.back].map(|parts| parts.iter().sum())
    }

    fn run(&mut self, samples: &mut [f64]) {
        match self.state.len() {
            1 => self.run_as::<1, 2>(samples),
            2 => self.run_as::<2, 3>(samples),
            4 => self.run_as::<4, 5>(samples),
            _ => {
                let Section { ahead, back, state } = self;
                for sample in samples {
                    let old = *sample;
                    let new = ahead[0] * old + state[0];
                    for n in 1..state.len() {
                        state[n - 1] = ahead[n] * old - back[n] * new + state[n];
                    }
                    let last = state.len();
                    state[last - 1] = ahead[last] * old - back[last] * new;
                    *sample = new;
                }
            }
        }
        // Numbers near 0 would take a hundred times as long.
        self.state.iter_mut().filter(|part| part.abs() < 1e-30).for_each(|part| *part = 0.0);
    }

    /// The same for an order that is known; `M` is one more than `N`.
    fn run_as<const N: usize, const M: usize>(&mut self, samples: &mut [f64]) {
        let as_many = "it has as many as its order says";
        let ahead: [f64; M] = self.ahead[..].try_into().expect(as_many);
        let back: [f64; M] = self.back[..].try_into().expect(as_many);
        let mut state: [f64; N] = self.state[..].try_into().expect(as_many);
        for sample in samples {
            let old = *sample;
            let new = ahead[0] * old + state[0];
            for n in 1..N {
                state[n - 1] = ahead[n] * old - back[n] * new + state[n];
            }
            state[N - 1] = ahead[N] * old - back[N] * new;
            *sample = new;
        }
        self.state.copy_from_slice(&state);
    }
}

/// Such filters one behind the other, for one channel.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cascade {
    sections: Vec<Section>,
}

impl Cascade {
    pub fn new(sections: Vec<Section>) -> Self {
        Cascade { sections }
    }

    pub fn extend(&mut self, more: Cascade) {
        self.sections.extend(more.sections);
    }

    /// How many sections there are.
    pub fn count(&self) -> usize {
        self.sections.len()
    }

    /// The same with another volume.
    pub fn times(mut self, gain: f64) -> Self {
        if self.sections.is_empty() {
            self.sections.push(Section::of(vec![1.0, 0.0], vec![1.0, 0.0]));
        }
        let first = self.sections.remove(0).times(gain);
        self.sections.insert(0, first);
        self
    }

    /// The same with such a volume that the lowest frequencies stay as they are, if
    /// any of them are left.
    pub fn normal(self) -> Self {
        let gain = self.sections.iter().fold(1.0, |gain, section| {
            let [ahead, back] = section.bottom();
            gain * ahead / back
        });
        if gain != 0.0 && gain.is_finite() { self.times(1.0 / gain) } else { self }
    }

    pub fn run(&mut self, samples: &mut [f64]) {
        for section in &mut self.sections {
            section.run(samples);
        }
    }
}

/// What becomes of a sound around the corner of a filter by Butterworth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Low,
    High,
    /// All stays, but as late as in both others together.
    Both,
}

/// A filter by Butterworth of this order.
pub fn butterworth(rate: u32, order: usize, corner: f64, side: Side) -> Cascade {
    let warped = (PI * corner / f64::from(rate)).tan();
    let mut sections = Vec::new();
    for pair in 0..order / 2 {
        // The angle of the pole from the axis.
        let place = PI * (order - 1 - 2 * pair) as f64 / (2 * order) as f64;
        let spread = 2.0 * place.cos() * warped;
        let square = warped * warped;
        let whole = 1.0 + spread + square;
        let back = vec![1.0, 2.0 * (square - 1.0) / whole, (1.0 - spread + square) / whole];
        let ahead = match side {
            Side::Low => vec![square / whole, 2.0 * square / whole, square / whole],
            Side::High => vec![1.0 / whole, -2.0 / whole, 1.0 / whole],
            Side::Both => vec![back[2], back[1], 1.0],
        };
        sections.push(Section::of(ahead, back));
    }
    if order % 2 == 1 {
        let whole = 1.0 + warped;
        let back = vec![1.0, (warped - 1.0) / whole];
        sections.push(match side {
            Side::Low => Section::of(vec![warped / whole; 2], back),
            Side::High => Section::of(vec![1.0 / whole, -1.0 / whole], back),
            // This pole is where ffmpeg was measured to have it, which is not quite
            // the same.
            Side::Both => {
                let pole = (-TAU * corner / f64::from(rate)).exp();
                Section::of(vec![-pole, 1.0], vec![1.0, -pole])
            }
        });
    }
    Cascade { sections }
}

/// The shapes that a band of [`steep_band`] can have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Flat at the top and around the band.
    Butterworth,
    /// With ripples at the top.
    Chebyshev1,
    /// With ripples around the band.
    Chebyshev2,
}

/// Makes the frequencies from `centre - width / 2` to `centre + width / 2` so many
/// decibels louder, with a filter of eighth order. The design is that of S. J.
/// Orfanidis, "High-Order Digital Parametric Equalizer Design", 2005. `None` if
/// there is nothing to do.
pub fn steep_band(rate: u32, centre: f64, width: f64, decibels: f64, shape: Shape) -> Option<Cascade> {
    const ORDER: usize = 4;
    if decibels == 0.0 || width <= 0.0 || centre < 0.0 || centre >= f64::from(rate) / 2.0 {
        return None;
    }
    // How loud the ends of the band are; ffmpeg was measured to have them there.
    let size = decibels.abs();
    let end = match shape {
        Shape::Butterworth => if size > 6.0 { size - 3.0 } else { size * 0.5 },
        Shape::Chebyshev1 => if size >= 6.0 { size - 1.0 } else { size * 0.9 },
        Shape::Chebyshev2 => if size >= 6.0 { 3.0 } else { size * 0.3 },
    };
    let factor = |decibels: f64| 10.0_f64.powf(decibels / 20.0);
    let (peak, end) = (factor(decibels), factor(end * decibels.signum()));
    let root = |number: f64| number.powf(1.0 / ORDER as f64);
    let half = (PI * width / f64::from(rate)).tan();
    let middle = (TAU * centre / f64::from(rate)).cos();
    let ripple = ((peak * peak - end * end) / (end * end - 1.0)).sqrt();
    let sections = (0..ORDER / 2).map(|pair| {
        let (sin, cos) = (PI * (2 * pair + 1) as f64 / (2 * ORDER) as f64).sin_cos();
        // Of a low pass, for (1 - 1/z) / (1 + 1/z): the square, the double and the
        // single part, above and below the line.
        let (above, below) = match shape {
            Shape::Butterworth => {
                let corner = half / root(ripple);
                let gain = root(peak) * corner;
                ([1.0, 2.0 * gain * sin, gain * gain], [1.0, 2.0 * corner * sin, corner * corner])
            }
            Shape::Chebyshev1 => {
                let slope = (1.0 + 1.0 / (ripple * ripple)).sqrt();
                let part = |from: f64| (from - 1.0 / from) / 2.0;
                let a = part(root(1.0 / ripple + slope));
                let b = part(root(peak / ripple + end * slope));
                let line = |x: f64| {
                    [1.0, 2.0 * x * sin * half, (x * x + cos * cos) * half * half]
                };
                (line(b), line(a))
            }
            Shape::Chebyshev2 => {
                let slope = (1.0 + ripple * ripple).sqrt();
                let gain = root(peak);
                let a = root(ripple + slope);
                let b = root(ripple + end * slope);
                let (a, b) = ((a - 1.0 / a) / 2.0, (b - gain * gain / b) / 2.0);
                let line = |x: f64, gain: f64| {
                    let square = gain * gain;
                    [x * x + square * cos * cos, 2.0 * gain * x * sin * half, square * half * half]
                };
                (line(b, gain), line(a, 1.0))
            }
        };
        let turned = |[square, double, single]: [f64; 3]| {
            let (b0, b1, b2) = (single + double + square, 2.0 * (single - square), single - double + square);
            // Each step back becomes one that goes around the middle of the band.
            vec![
                b0,
                middle * (b1 - 2.0 * b0),
                middle * middle * (b0 + b2) - b1 * (1.0 + middle * middle),
                middle * (b1 - 2.0 * b2),
                b2,
            ]
        };
        Section::new(turned(above), turned(below))
    });
    Some(Cascade::new(sections.collect::<Option<Vec<_>>>()?))
}

/// Splits one channel into bands that are the whole again when they are added, with
/// filters by Linkwitz and Riley.
pub struct Crossover {
    /// For each frequency what is below, what is above, and what the bands below
    /// have to go through in addition.
    splits: Vec<(Cascade, Cascade)>,
    /// For each band but the last.
    rest: Vec<Cascade>,
}

impl Crossover {
    /// `order` is even: half of it is that of a filter by Butterworth, which is there
    /// twice. The frequencies go up.
    pub fn new(rate: u32, frequencies: &[f64], order: usize) -> Self {
        let half = order / 2;
        let twice = |corner: f64, side: Side| {
            let mut cascade = butterworth(rate, half, corner, side);
            cascade.extend(cascade.clone());
            // With an odd half the two sides are opposite to each other.
            if side == Side::High && half % 2 == 1 { cascade.times(-1.0) } else { cascade }
        };
        let split = |corner: &f64| (twice(*corner, Side::Low), twice(*corner, Side::High));
        let rest = (1..=frequencies.len()).map(|from| {
            let mut all = Cascade::default();
            for corner in &frequencies[from..] {
                all.extend(butterworth(rate, half, *corner, Side::Both));
            }
            all
        });
        Crossover { splits: frequencies.iter().map(split).collect(), rest: rest.collect() }
    }

    pub fn bands(&self) -> usize {
        self.splits.len() + 1
    }

    /// Gives each band to `out`, with its number.
    pub fn run(&mut self, samples: &[f64], mut out: impl FnMut(usize, &[f64])) {
        let mut above = samples.to_vec();
        for (number, ((low, high), rest)) in self.splits.iter_mut().zip(&mut self.rest).enumerate() {
            let mut below = above.clone();
            low.run(&mut below);
            rest.run(&mut below);
            high.run(&mut above);
            out(number, &below);
        }
        out(self.splits.len(), &above);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gain_at(cascade: &Cascade, frequency: f64) -> f64 {
        let mut cascade = cascade.clone();
        let mut samples = vec![0.0; 48_000];
        samples[0] = 1.0;
        cascade.run(&mut samples);
        level(&samples, frequency)
    }

    /// How loud a tone is in the answer to a single sample at 48 kHz, in decibels.
    fn level(samples: &[f64], frequency: f64) -> f64 {
        let part = |of: fn(f64) -> f64| -> f64 {
            let turn = TAU * frequency / 48_000.0;
            samples.iter().enumerate().map(|(n, sample)| sample * of(n as f64 * turn)).sum()
        };
        20.0 * part(f64::cos).hypot(part(f64::sin)).max(1e-9).log10()
    }

    /// The levels are those that ffmpeg was measured to have.
    #[test]
    fn steep_bands_are_as_loud_as_those_of_ffmpeg() {
        for (shape, decibels, wanted) in [
            (Shape::Butterworth, 20.0, [0.0, 0.60, 11.08, 15.98, 19.98, 20.0]),
            (Shape::Butterworth, -4.0, [0.0, -0.01, -0.5, -1.58, -3.98, -4.0]),
            (Shape::Chebyshev1, 10.0, [0.0, 0.0, 1.24, 7.07, 9.66, 9.0]),
            (Shape::Chebyshev2, 10.0, [2.45, 0.34, 2.63, 0.33, 10.0, 10.0]),
            (Shape::Chebyshev2, -4.0, [-0.97, -0.12, -1.04, -0.12, -4.0, -4.0]),
        ] {
            let band = steep_band(48_000, 1000.0, 200.0, decibels, shape).unwrap();
            for (frequency, wanted) in [500.0, 800.0, 880.0, 900.0, 950.0, 1000.0].iter().zip(wanted) {
                let own = gain_at(&band, *frequency);
                assert!((own - wanted).abs() < 0.006, "{shape:?} {decibels} {frequency}: {own}");
            }
        }
        for (centre, width, decibels) in [(1000.0, 200.0, 0.0), (1000.0, 0.0, 3.0), (24_000.0, 9.0, 3.0)] {
            assert!(steep_band(48_000, centre, width, decibels, Shape::Butterworth).is_none());
        }
    }

    #[test]
    fn bands_add_up_to_the_whole() {
        for order in [2, 4, 6, 8, 20] {
            let mut crossover = Crossover::new(48_000, &[500.0, 3000.0], order);
            assert_eq!(crossover.bands(), 3);
            let mut samples = vec![0.0; 24_000];
            samples[0] = 1.0;
            let mut sum = vec![0.0; samples.len()];
            let mut heard = Vec::new();
            crossover.run(&samples, |band, samples| {
                heard.push(level(samples, [500.0, 1200.0, 3000.0][band]));
                sum.iter_mut().zip(samples).for_each(|(sum, sample)| *sum += sample);
            });
            assert!(heard[0] + 6.02 < 0.01 && (heard[2] + 6.02).abs() < 0.3, "{order}: {heard:?}");
            for frequency in [100.0, 500.0, 1000.0, 3000.0, 9000.0] {
                let own = level(&sum, frequency);
                assert!(own.abs() < 0.03, "{order} at {frequency}: {own}");
            }
        }
    }

    #[test]
    fn corners_are_at_three_decibels() {
        for order in 1..=20 {
            for side in [Side::Low, Side::High, Side::Both] {
                let filter = butterworth(48_000, order, 2000.0, side);
                let wanted = if side == Side::Both { 0.0 } else { -3.0103 };
                let own = gain_at(&filter, 2000.0);
                assert!((own - wanted).abs() < 1e-3, "{order} {side:?}: {own}");
            }
        }
    }

    #[test]
    fn numbers_are_taken_as_they_are() {
        // 1, 0.8, 0.24, ... is what these make of a single sample.
        let section = Section::new(vec![2.0, 1.0], vec![2.0, -0.6]).unwrap();
        let mut samples = [1.0, 0.0, 0.0];
        Cascade::new(vec![section.clone()]).run(&mut samples);
        assert!(samples.iter().zip([1.0, 0.8, 0.24]).all(|(own, wanted)| (own - wanted).abs() < 1e-12));
        let mut long = Section::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], vec![1.0]).unwrap();
        let mut samples = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        long.run(&mut samples);
        assert_eq!(samples, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0]);
        assert!((gain_at(&Cascade::new(vec![section]).normal().times(2.0), 0.0) - 6.0206).abs() < 1e-3);
        assert!(Section::new(vec![1.0], vec![0.0, 1.0]).is_none());
        assert!(Section::new(vec![1.0], Vec::new()).is_none());
    }
}
