//! Parametric stereo, the tool that makes HE-AAC into its version 2: two channels
//! from one, and a few numbers for how they differ in each band.
//!
//! Written from 3GPP TS 26.401 V1.0.0 (document SP-040428 of 3GPP), which holds the
//! whole description of the tool, section 8, with its tables. It works on the bands
//! that [`sbr`](super::sbr) makes, right in front of the last filter bank:
//!
//! 1. The lowest bands are split into narrower ones (8.6.1.3).
//! 2. A second signal that sounds alike but is not correlated comes from all-pass
//!    filters and delays, softer where a transient would leave a tail (8.6.1.5).
//! 3. Left and right are mixtures of the two. Their factors follow from the
//!    parameters, and move in a straight line between envelopes (8.6.1.6).

mod data;
mod tables;

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};
use std::sync::OnceLock;

use super::bits::BitReader;
use super::sbr::qmf::{LowSlot, Slot};
use crate::avx2::{self, Kernel};
use crate::Error;
use data::{Data, Envelope, Setup, MOST};

/// Room for all bands with the lowest ones split: 71 or 91.
const WIDTH: usize = 96;
/// Slots that the splitting filters look at before and after each one.
pub(super) const REACH: usize = 6;
/// Bands of the large filter bank that are split at most.
const SPLIT: usize = 5;
/// The longest delay of the second signal.
const DELAY: usize = 14;
/// All-pass filters in a row.
const LINKS: usize = 3;
/// The delays of these filters, table 8.13, and the longest one.
const LINK_DELAYS: [usize; LINKS] = [3, 4, 5];
const LINK_DELAY: usize = 5;
/// Of the transient detector: how much of a peak is left after a slot, and the share of
/// each slot in the averages.
const PEAK_DECAY: f32 = 0.765_928_4;
const SMOOTHING: f32 = 0.25;

/// Real and imaginary parts of a slot with the lowest bands split.
type Wide = [[f32; WIDTH]; 2];
const SILENCE: Wide = [[0.0; WIDTH]; 2];

/// How the lowest bands are split, tables 8.10 to 8.12: the first half of each
/// prototype filter with the middle, and the bands that each part goes to.
struct Splitter {
    filter: [f64; REACH + 1],
    /// The parts have real factors (type B).
    is_real: bool,
    targets: &'static [usize],
}

#[rustfmt::skip]
const SPLIT_20: [Splitter; 3] = [
    Splitter {
        filter: [
            0.00746082949812, 0.02270420949825, 0.04546865930473, 0.07266113929591,
            0.09885108575264, 0.11793710567217, 0.125,
        ],
        is_real: false,
        // Opposite frequencies go together, but for the lowest two.
        targets: &[2, 3, 4, 5, 5, 4, 0, 1],
    },
    Splitter {
        filter: [0.0, 0.01899487526049, 0.0, -0.07293139167538, 0.0, 0.30596630545168, 0.5],
        is_real: true,
        targets: &[7, 6],
    },
    Splitter {
        filter: [0.0, 0.01899487526049, 0.0, -0.07293139167538, 0.0, 0.30596630545168, 0.5],
        is_real: true,
        targets: &[8, 9],
    },
];

#[rustfmt::skip]
const QUARTERS: [f64; REACH + 1] = [
    -0.05908211155639, -0.04871498374946, 0.0, 0.07778723915851,
    0.16486303567403, 0.23279856662996, 0.25,
];

#[rustfmt::skip]
const SPLIT_34: [Splitter; 5] = [
    Splitter {
        filter: [
            0.04081179924692, 0.03812810994926, 0.05144908135699, 0.06399831151592,
            0.07428313801106, 0.08100347892914, 0.08333333333333,
        ],
        is_real: false,
        targets: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    },
    Splitter {
        filter: [
            0.01565675600122, 0.03752716391991, 0.05417891378782, 0.08417044116767,
            0.10307344158036, 0.12222452249753, 0.125,
        ],
        is_real: false,
        targets: &[12, 13, 14, 15, 16, 17, 18, 19],
    },
    Splitter { filter: QUARTERS, is_real: false, targets: &[20, 21, 22, 23] },
    Splitter { filter: QUARTERS, is_real: false, targets: &[24, 25, 26, 27] },
    Splitter { filter: QUARTERS, is_real: false, targets: &[28, 29, 30, 31] },
];

/// The middles of the split bands, tables 8.14 and 8.15, in eighths and in
/// twenty-fourths of a band.
const MIDDLES_20: [i8; 10] = [-3, -1, 1, 3, 5, 7, 10, 14, 18, 22];
#[rustfmt::skip]
const MIDDLES_34: [i8; 32] = [
    2, 6, 10, 14, 18, 22, 26, 30, 34, -10, -6, -2, 51, 57, 15, 21,
    27, 33, 39, 45, 54, 66, 78, 42, 102, 66, 78, 90, 102, 114, 126, 90,
];

/// The stereo band of each band, tables 8.22 and 8.23. The negative ones, less one,
/// are those whose phases turn the other way.
#[rustfmt::skip]
const STEREO_BANDS_20: [i8; 71] = [
    -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14, 15, 15, 15, 16, 16, 16, 16,
    17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19,
];
#[rustfmt::skip]
const STEREO_BANDS_34: [i8; 91] = [
    0, 1, 2, 3, 4, 5, 6, 6, 7, -3, -2, -1, 10, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 9,
    14, 11, 12, 13, 14, 15, 16, 13, 16, 17, 18, 19, 20, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26,
    27, 27, 27, 28, 28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31, 31, 32, 32, 32, 32,
    33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33,
];

/// What stays the same for a resolution. The text of 2004 has shorter all-pass filters and
/// a faster transient detector for output below 32 kHz. ffmpeg uses the ones for higher
/// rates there too, and so do we: that is how such streams have been heard so far.
struct Constants {
    splitters: &'static [Splitter],
    /// For each of the split bands: the filters' cosines and sines, for the middle
    /// and each distance from it, and for each part.
    waves: Vec<[[[f32; 12]; 2]; REACH + 1]>,
    /// The number of parts in front of the bands that are not split.
    parts: usize,
    /// All bands.
    bands: usize,
    stereo_bands: &'static [i8],
    /// Bands with all-pass filters, and then those with the long delay.
    all_pass: usize,
    long_delay: usize,
    /// What the filters turn each band by: in front of them, and in each.
    turn: Wide,
    turns: [Wide; LINKS],
    /// `a(m)` with the slope for higher bands.
    feedback: [[f32; WIDTH]; LINKS],
}

impl Constants {
    fn new(is_fine: bool) -> Constants {
        let splitters: &[Splitter] = if is_fine { &SPLIT_34 } else { &SPLIT_20 };
        let waves = splitters.iter().map(|splitter| {
            let count = splitter.targets.len() as f64;
            let mut waves = [[[0.0; 12]; 2]; REACH + 1];
            for (distance, wave) in waves.iter_mut().enumerate() {
                let factor = splitter.filter[REACH - distance];
                let [cosines, sines] = wave;
                let parts = cosines.iter_mut().zip(sines).take(splitter.targets.len());
                for (part, (cos, sin)) in parts.enumerate() {
                    let half = if splitter.is_real { 0.0 } else { 0.5 };
                    let angle = 2.0 * PI / count * (part as f64 + half) * distance as f64;
                    *cos = (factor * angle.cos()) as f32;
                    *sin = if splitter.is_real { 0.0 } else { (factor * angle.sin()) as f32 };
                }
            }
            waves
        });
        let parts = splitters.iter().map(|splitter| splitter.targets.len()).sum::<usize>()
            - if is_fine { 0 } else { 2 };
        let bands = parts + 64 - splitters.len();
        let middle = |band: usize| match is_fine {
            true if band < 32 => f64::from(MIDDLES_34[band]) / 24.0,
            true => band as f64 + 0.5 - 27.0,
            false if band < 10 => f64::from(MIDDLES_20[band]) / 8.0,
            false => band as f64 + 0.5 - 7.0,
        };
        let turned = |by: f64| {
            let mut turned = SILENCE;
            let [real, imaginary] = &mut turned;
            for (band, (real, imaginary)) in real.iter_mut().zip(imaginary).enumerate().take(bands) {
                let (sin, cos) = (-PI * by * middle(band)).sin_cos();
                (*real, *imaginary) = (cos as f32, sin as f32);
            }
            turned
        };
        let cutoff = if is_fine { 32 } else { 10 };
        let feedback = [0.65143905753106, 0.56471812200776, 0.48954165955695].map(|a| {
            std::array::from_fn(|band| {
                (a * (1.0 - 0.05 * (band as f64 - cutoff as f64).max(0.0)).max(0.0)) as f32
            })
        });
        let further = if is_fine { 20 } else { 0 };
        Constants {
            splitters,
            waves: waves.collect(),
            parts,
            bands,
            stereo_bands: if is_fine { &STEREO_BANDS_34 } else { &STEREO_BANDS_20 },
            all_pass: further + 30,
            long_delay: further + 42,
            turn: turned(0.39),
            turns: [0.43, 0.75, 0.347].map(turned),
            feedback,
        }
    }

    fn of(is_fine: bool) -> &'static Constants {
        static ALL: [OnceLock<Constants>; 2] = [const { OnceLock::new() }; 2];
        ALL[usize::from(is_fine)].get_or_init(|| Constants::new(is_fine))
    }
}

/// Factors for each stereo band: from both signals to both channels, `h11`, `h12`,
/// `h21` and `h22`, first real and then imaginary parts.
type Matrix = [[[f32; MOST]; 4]; 2];

/// The state of the tool between frames.
#[derive(Clone)]
pub(super) struct Stereo {
    slots: usize,
    setup: Option<Setup>,
    /// The last envelope's parameters, and phases of the two last ones for the
    /// stereo bands in use.
    before: Envelope,
    phases: [[[i8; MOST]; 2]; 2],
    is_fine: bool,
    matrix: Matrix,
    /// The lowest bands of the last slots, for the splitting filters.
    low: [[[f32; SPLIT]; 2]; REACH],
    /// The signal of the last [`DELAY`] slots, and room for a frame behind it.
    signal: Vec<Wide>,
    /// What goes round in each all-pass filter, in the same way.
    links: [Vec<Wide>; LINKS],
    /// Of the transient detector: peaks, and smoothed energies and distances from
    /// the peaks.
    levels: [[f32; MOST]; 3],
}

impl Stereo {
    /// For frames of `slots` slots.
    pub(super) fn new(slots: usize) -> Stereo {
        Stereo {
            slots,
            setup: None,
            before: Envelope::NONE,
            phases: [[[0; MOST]; 2]; 2],
            is_fine: false,
            matrix: NO_STEREO,
            low: [[[0.0; SPLIT]; 2]; REACH],
            signal: vec![SILENCE; DELAY + slots],
            links: std::array::from_fn(|_| vec![SILENCE; LINK_DELAY + slots]),
            levels: [[0.0; MOST]; 3],
        }
    }

    /// Whether a header has come, without which there is nothing to do.
    pub(super) fn has_started(&self) -> bool {
        self.setup.is_some()
    }

    /// Reads the data of a frame, from `place` on for so many bits.
    pub(super) fn read(&self, data: &[u8], place: (usize, usize)) -> Result<Frame, Error> {
        let end = place.0 + place.1;
        let mut r = BitReader::new(&data[..end.div_ceil(8).min(data.len())]);
        r.skip(place.0)?;
        Data::read(&mut r, end, self.setup, &self.before, self.slots).map(Frame)
    }

    /// Makes two channels of `all`: the left one stays there, the right one goes to
    /// `right`. `ahead` has the lowest bands of the [`REACH`] slots after it. Without
    /// a frame of its own, the parameters stay as they are. Before the first header
    /// `right` is left alone.
    pub(super) fn run(
        &mut self,
        frame: Option<Frame>,
        all: &mut [Slot],
        ahead: &[LowSlot],
        right: &mut [Slot],
    ) {
        let data = frame.and_then(|frame| frame.0);
        if let Some(data) = &data {
            self.setup = Some(data.setup);
            if data.setup.is_fine().is_some_and(|is_fine| is_fine != self.is_fine) {
                self.change_resolution();
            }
        }
        // The factors at the end of each envelope.
        let mut steps: Vec<(usize, Matrix)> = Vec::new();
        for (end, envelope) in data.iter().flat_map(|data| &data.envelopes) {
            steps.push((*end, self.factors(envelope, data.as_ref().is_some_and(|d| d.has_phases))));
            self.before = *envelope;
        }
        // Where the last envelope ends before the frame does, its parameters hold for
        // the rest, which counts as one more envelope for the smoothing of the phases.
        // The text has nothing on that; this is what ffmpeg plays.
        if let (Some(data), Some(&(end, _))) = (&data, steps.last()) {
            if end + 1 < all.len() {
                let last = self.before;
                steps.push((all.len() - 1, self.factors(&last, data.has_phases)));
            }
        }
        if !self.has_started() {
            // The channels are still the same. The second signal starts from silence.
            let last = &all[all.len() - REACH..];
            for (low, all) in self.low.iter_mut().zip(last) {
                *low = all.each_ref().map(|part| std::array::from_fn(|band| part[band]));
            }
            return;
        }
        let constants = Constants::of(self.is_fine);
        avx2::run(Split { constants, before: &mut self.low, all, ahead, out: &mut self.signal });
        avx2::run(Mix { constants, stereo: self, steps: &steps, all, right });
        if let Some((_, matrix)) = steps.last() {
            self.matrix = *matrix;
        }
    }

    /// The factors that an envelope leads to, sections 8.6.1.6.2 and 8.6.1.6.3.
    fn factors(&mut self, envelope: &Envelope, has_phases: bool) -> Matrix {
        let setup = self.setup.unwrap_or_default();
        let spread = |values: &[i8; MOST], count: usize| spread(values, count, self.is_fine);
        let (count, fine) = setup.levels.unwrap_or((20, false));
        let levels = spread(&envelope.levels, count);
        let (count, second) = setup.coherences.unwrap_or((20, false));
        let coherences = spread(&envelope.coherences, count);
        // As many as go with the level differences, half of the bands.
        let phases = envelope.phases.map(|phases| spread(&phases, setup.level_count()));
        let mut matrix = [[[0.0; MOST]; 4]; 2];
        for band in 0..if self.is_fine { MOST } else { 20 } {
            let factors = mixture(levels[band], fine, coherences[band], second);
            if !has_phases {
                for (which, factor) in factors.into_iter().enumerate() {
                    matrix[0][which][band] = factor;
                }
                continue;
            }
            let [between, both] = [0, 1].map(|which| {
                let turns = |phase: i8| (FRAC_PI_4 * f64::from(phase)).sin_cos();
                let (first, second) =
                    (turns(self.phases[0][which][band]), turns(self.phases[1][which][band]));
                let now = turns(phases[which][band]);
                let cos = 0.25 * first.1 + 0.5 * second.1 + now.1;
                let sin = 0.25 * first.0 + 0.5 * second.0 + now.0;
                sin.atan2(cos)
            });
            for (which, factor) in factors.into_iter().enumerate() {
                let angle = if which % 2 == 0 { both } else { both - between };
                matrix[0][which][band] = factor * angle.cos() as f32;
                matrix[1][which][band] = factor * angle.sin() as f32;
            }
        }
        self.phases = [self.phases[1], phases];
        matrix
    }

    /// From 20 stereo bands to 34, or back.
    fn change_resolution(&mut self) {
        self.is_fine = !self.is_fine;
        let to_fine = self.is_fine;
        for factors in self.matrix.iter_mut().flatten() {
            *factors = if to_fine { finer_factors(factors) } else { coarser_factors(factors) };
        }
        for phases in self.phases.iter_mut().flatten() {
            *phases = if to_fine { finer(phases) } else { coarser(phases) };
        }
        // The text has a table for which bands go on as which, 8.21. ISO's own
        // samples start again from silence, and so does ffmpeg.
        for slots in std::iter::once(&mut self.signal).chain(&mut self.links) {
            slots.fill(SILENCE);
        }
        self.levels = [[0.0; MOST]; 3];
    }
}

/// The data of one frame.
pub(super) struct Frame(Option<Data>);

/// Both channels like the one they come from. The first parameters are led up to from
/// here, 8.6.1.4. (ffmpeg starts from silence, which leaves a gap in the sound if they
/// come in mid-stream.)
const NO_STEREO: Matrix =
    [[[1.0; MOST], [1.0; MOST], [0.0; MOST], [0.0; MOST]], [[0.0; MOST]; 4]];

/// Parameters that were sent for `count` bands, for the 20 or 34 in use.
fn spread(values: &[i8; MOST], count: usize, is_fine: bool) -> [i8; MOST] {
    let mut values = *values;
    if count == 10 {
        let few = values;
        for (band, value) in values.iter_mut().enumerate() {
            *value = if band < 20 { few[band / 2] } else { 0 };
        }
    }
    match (is_fine, count == MOST) {
        (true, false) => finer(&values),
        (false, true) => coarser(&values),
        _ => values,
    }
}

/// Table 8.19: which of 20 bands each of 34 takes its value from. The two at 1 and 4
/// lie between two of them.
#[rustfmt::skip]
const FROM_20: [usize; MOST] = [
    0, 0, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9, 9, 10,
    11, 12, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 18, 18, 19, 19,
];

fn finer(values: &[i8; MOST]) -> [i8; MOST] {
    let mut fine = FROM_20.map(|band| values[band]);
    fine[1] = (values[0] + values[1]) / 2;
    fine[4] = (values[2] + values[3]) / 2;
    fine
}

fn finer_factors(values: &[f32; MOST]) -> [f32; MOST] {
    let mut fine = FROM_20.map(|band| values[band]);
    fine[1] = (values[0] + values[1]) / 2.0;
    fine[4] = (values[2] + values[3]) / 2.0;
    fine
}

/// Table 8.20: the first of the 34 bands that each of 20 takes its value from, and
/// how many it takes them from. The lowest four are shares of two.
#[rustfmt::skip]
const FROM_34: [(usize, usize); 20] = [
    (0, 0), (1, 0), (3, 0), (4, 0), (6, 2), (8, 2), (10, 1), (11, 1), (12, 2), (14, 2),
    (16, 1), (17, 1), (18, 1), (19, 1), (20, 2), (22, 2), (24, 2), (26, 2), (28, 4), (32, 2),
];

fn coarser(values: &[i8; MOST]) -> [i8; MOST] {
    let mut coarse = [0; MOST];
    for (coarse, (first, count)) in coarse.iter_mut().zip(FROM_34) {
        let sum: i8 = values[first..first + count].iter().sum();
        *coarse = sum / count.max(1) as i8;
    }
    let v = values;
    coarse[0] = (2 * v[0] + v[1]) / 3;
    coarse[1] = (v[1] + 2 * v[2]) / 3;
    coarse[2] = (2 * v[3] + v[4]) / 3;
    coarse[3] = (v[4] + 2 * v[5]) / 3;
    coarse
}

fn coarser_factors(values: &[f32; MOST]) -> [f32; MOST] {
    let mut coarse = [0.0; MOST];
    for (coarse, (first, count)) in coarse.iter_mut().zip(FROM_34) {
        let sum: f32 = values[first..first + count].iter().sum();
        *coarse = sum / count.max(1) as f32;
    }
    let v = values;
    coarse[0] = (2.0 * v[0] + v[1]) / 3.0;
    coarse[1] = (v[1] + 2.0 * v[2]) / 3.0;
    coarse[2] = (2.0 * v[3] + v[4]) / 3.0;
    coarse[3] = (v[4] + 2.0 * v[5]) / 3.0;
    coarse
}

/// The four factors for a level difference and a coherence: section 8.6.1.6.2.1, or
/// 8.6.1.6.2.2 for the second procedure.
fn mixture(level: i8, fine: bool, coherence: i8, second: bool) -> [f32; 4] {
    static ALL: OnceLock<Vec<[f32; 4]>> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        let mut all = Vec::with_capacity(4 * 31 * 8);
        for case in 0..4 {
            for level in -15..=15 {
                all.extend((0..8).map(|coherence| {
                    work_out_mixture(level, case & 1 != 0, coherence, case & 2 != 0)
                }));
            }
        }
        all
    });
    let case = usize::from(fine) + 2 * usize::from(second);
    all[(case * 31 + (level + 15) as usize) * 8 + (coherence & 7) as usize]
}

fn work_out_mixture(level: i8, fine: bool, coherence: usize, second: bool) -> [f32; 4] {
    /// Tables 8.3, 8.4 and 8.6.
    const USUAL: [u8; 8] = [0, 2, 4, 7, 10, 14, 18, 25];
    const FINE: [u8; 16] = [0, 2, 4, 6, 8, 10, 13, 16, 19, 22, 25, 30, 35, 40, 45, 50];
    const COHERENCES: [f64; 8] = [1.0, 0.937, 0.84118, 0.60092, 0.36764, 0.0, -0.589, -1.0];
    let size = usize::from(level.unsigned_abs());
    let decibels = if fine { FINE[size] } else { USUAL[size.min(7)] };
    let c = 10f64.powf(f64::from(decibels) * f64::from(level.signum()) / 20.0);
    let coherence = COHERENCES[coherence];
    let factors = if second {
        let coherence = coherence.max(0.05);
        let mut alpha = if level == 0 {
            FRAC_PI_4
        } else {
            0.5 * (2.0 * c * coherence / (c * c - 1.0)).atan()
        };
        alpha -= (alpha / FRAC_PI_2).floor() * FRAC_PI_2;
        let mu = 1.0 + (4.0 * coherence * coherence - 4.0) / (c + 1.0 / c).powi(2);
        let mu = mu.max(0.0).sqrt();
        let gamma = ((1.0 - mu) / (1.0 + mu)).sqrt().atan();
        [
            alpha.cos() * gamma.cos(),
            alpha.sin() * gamma.cos(),
            -alpha.sin() * gamma.sin(),
            alpha.cos() * gamma.sin(),
        ]
        .map(|factor| SQRT_2 * factor)
    } else {
        let c1 = SQRT_2 / (1.0 + c * c).sqrt();
        let c2 = c1 * c;
        let alpha = 0.5 * coherence.acos();
        let beta = alpha * (c1 - c2) / SQRT_2;
        [
            (alpha + beta).cos() * c2,
            (beta - alpha).cos() * c1,
            (alpha + beta).sin() * c2,
            (beta - alpha).sin() * c1,
        ]
    };
    factors.map(|factor| factor as f32)
}

/// Splits the lowest bands of a frame, and puts the others behind them.
struct Split<'a> {
    constants: &'static Constants,
    before: &'a mut [[[f32; SPLIT]; 2]; REACH],
    all: &'a [Slot],
    ahead: &'a [LowSlot],
    out: &'a mut [Wide],
}

impl Kernel for Split<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Split { constants, before, all, ahead, out } = self;
        let slots = all.len();
        out.copy_within(slots.., 0);
        let out = &mut out[DELAY..DELAY + slots];
        // What the filters see: some slots before, the frame, and some after.
        let mut low = [[[0f32; SPLIT]; 2]; 32 + 2 * REACH];
        let low = &mut low[..slots + 2 * REACH];
        low[..REACH].copy_from_slice(before);
        let first = |part: &[f32]| std::array::from_fn(|band| part[band]);
        for (low, all) in low[REACH..].iter_mut().zip(all) {
            *low = [first(&all[0]), first(&all[1])];
        }
        for (low, ahead) in low[REACH + slots..].iter_mut().zip(ahead) {
            *low = [first(&ahead[0]), first(&ahead[1])];
        }
        before.copy_from_slice(&low[slots..slots + REACH]);

        for (slot, out) in out.iter_mut().enumerate() {
            for part in 0..2 {
                out[part] = [0.0; WIDTH];
                out[part][constants.parts..constants.bands]
                    .copy_from_slice(&all[slot][part][constants.splitters.len()..]);
            }
            let low = &low[slot..slot + 2 * REACH + 1];
            for (band, splitter) in constants.splitters.iter().enumerate() {
                let waves = &constants.waves[band];
                let middle = low[REACH];
                let mut parts = [middle[0][band], middle[1][band]].map(|x| waves[0][0].map(|w| w * x));
                for distance in 1..=REACH {
                    let (a, b) = (low[REACH - distance], low[REACH + distance]);
                    let sum = [a[0][band] + b[0][band], a[1][band] + b[1][band]];
                    let difference = [a[0][band] - b[0][band], a[1][band] - b[1][band]];
                    let [cos, sin] = &waves[distance];
                    for i in 0..12 {
                        parts[0][i] += cos[i] * sum[0] - sin[i] * difference[1];
                        parts[1][i] += cos[i] * sum[1] + sin[i] * difference[0];
                    }
                }
                for (i, &target) in splitter.targets.iter().enumerate() {
                    out[0][target] += parts[0][i];
                    out[1][target] += parts[1][i];
                }
            }
        }
    }
}

/// Makes the second signal and mixes both channels from the two.
struct Mix<'a> {
    constants: &'static Constants,
    stereo: &'a mut Stereo,
    steps: &'a [(usize, Matrix)],
    all: &'a mut [Slot],
    right: &'a mut [Slot],
}

impl Kernel for Mix<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Mix { constants, stereo, steps, all, right } = self;
        let slots = all.len();
        let Stereo { signal, links, levels, matrix, .. } = stereo;
        for link in links.iter_mut() {
            link.copy_within(slots.., 0);
        }
        let mut now = Factors::spread(matrix, constants);
        let mut step = Factors::ZERO;
        // Where the next envelope ends, and how many slots each goes on.
        let mut ends = steps.iter();
        let mut next = 0;
        for slot in 0..slots {
            while slot == next {
                // From the last slot of one envelope to the last one of the next.
                step = Factors::ZERO;
                let Some((end, matrix)) = ends.next() else {
                    next = usize::MAX;
                    break;
                };
                let goal = Factors::spread(matrix, constants);
                if *end < slot {
                    now = goal;
                    continue;
                }
                step = now.step(&goal, end + 1 - slot);
                next = end + 1;
            }
            now.add(&step);
            let mut second = second_signal(constants, signal, links, slot);
            soften_transients(constants, &signal[DELAY + slot], levels, &mut second);
            let (left, right) = (&mut all[slot], &mut right[slot]);
            now.mix(constants, &signal[DELAY + slot], &second, left, right);
        }
    }
}

/// The signal behind the all-pass filters and delays, section 8.6.1.5.2.
#[inline(always)]
fn second_signal(
    constants: &Constants,
    signal: &[Wide],
    links: &mut [Vec<Wide>; LINKS],
    slot: usize,
) -> Wide {
    let mut out = SILENCE;
    // Whole registers. The bands too many are written again below.
    let count = constants.all_pass.next_multiple_of(8);
    let now = &signal[slot + DELAY - 2];
    multiply(&mut out, now, &constants.turn, count);
    for (link, line) in links.iter_mut().enumerate() {
        let at = LINK_DELAY + slot;
        let (old, new) = line.split_at_mut(at);
        let old = &old[at - LINK_DELAYS[link]];
        let new = &mut new[0];
        let mut turned = SILENCE;
        multiply(&mut turned, old, &constants.turns[link], count);
        let feedback = &constants.feedback[link][..count];
        for part in 0..2 {
            let (new, turned) = (&mut new[part][..count], &turned[part][..count]);
            for (((new, &turned), out), &feedback) in
                new.iter_mut().zip(turned).zip(&mut out[part][..count]).zip(feedback)
            {
                let kept = *out + feedback * turned;
                *new = kept;
                *out = turned - feedback * kept;
            }
        }
    }
    let (first, middle, bands) = (constants.all_pass, constants.long_delay, constants.bands);
    for part in 0..2 {
        out[part][first..middle].copy_from_slice(&signal[slot][part][first..middle]);
        out[part][middle..bands]
            .copy_from_slice(&signal[slot + DELAY - 1][part][middle..bands]);
    }
    out
}

/// `out = a * b` for the first `count` complex numbers.
#[inline(always)]
fn multiply(out: &mut Wide, a: &Wide, b: &Wide, count: usize) {
    let [out_re, out_im] = out;
    let (a_re, a_im) = (&a[0][..count], &a[1][..count]);
    let (b_re, b_im) = (&b[0][..count], &b[1][..count]);
    let (out_re, out_im) = (&mut out_re[..count], &mut out_im[..count]);
    for i in 0..count {
        out_re[i] = a_re[i] * b_re[i] - a_im[i] * b_im[i];
        out_im[i] = a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
}

/// Section 8.6.1.5.3: where the signal gets softer faster than its peaks decay, the
/// second signal would be heard behind it.
#[inline(always)]
fn soften_transients(
    constants: &Constants,
    signal: &Wide,
    levels: &mut [[f32; MOST]; 3],
    second: &mut Wide,
) {
    let mut squares = [0f32; WIDTH];
    for ((square, re), im) in squares.iter_mut().zip(&signal[0]).zip(&signal[1]) {
        *square = re * re + im * im;
    }
    let mut energies = [0f32; MOST];
    for (&square, &band) in squares.iter().zip(constants.stereo_bands) {
        energies[stereo_band(band)] += square;
    }
    let [peaks, smoothed, distances] = levels;
    let mut gains = [0f32; MOST];
    for band in 0..MOST {
        let energy = energies[band];
        peaks[band] = energy.max(PEAK_DECAY * peaks[band]);
        smoothed[band] += SMOOTHING * (energy - smoothed[band]);
        distances[band] += SMOOTHING * (peaks[band] - energy - distances[band]);
        let distance = 1.5 * distances[band];
        gains[band] = if distance > smoothed[band] { smoothed[band] / distance } else { 1.0 };
    }
    let mut spread = [0f32; WIDTH];
    for (gain, &band) in spread.iter_mut().zip(constants.stereo_bands) {
        *gain = gains[stereo_band(band)];
    }
    for part in second {
        for (value, gain) in part.iter_mut().zip(&spread) {
            *value *= gain;
        }
    }
}

#[inline(always)]
fn stereo_band(band: i8) -> usize {
    (if band < 0 { -1 - band } else { band }) as usize & 63
}

/// A [`Matrix`] for each band.
struct Factors {
    real: [[f32; WIDTH]; 4],
    imaginary: [[f32; WIDTH]; 4],
    is_real: bool,
}

impl Factors {
    const ZERO: Factors =
        Factors { real: [[0.0; WIDTH]; 4], imaginary: [[0.0; WIDTH]; 4], is_real: true };

    #[inline(always)]
    fn spread(matrix: &Matrix, constants: &Constants) -> Factors {
        let mut factors = Factors::ZERO;
        factors.is_real = matrix[1].iter().flatten().all(|&factor| factor == 0.0);
        for (which, (real, imaginary)) in matrix[0].iter().zip(&matrix[1]).enumerate() {
            for (i, &band) in constants.stereo_bands.iter().enumerate() {
                let from = stereo_band(band);
                factors.real[which][i] = real[from];
                let imaginary = imaginary[from];
                factors.imaginary[which][i] = if band < 0 { -imaginary } else { imaginary };
            }
        }
        factors
    }

    /// What to add in each of `count` slots to get to `goal`.
    #[inline(always)]
    fn step(&self, goal: &Factors, count: usize) -> Factors {
        let share = 1.0 / count as f32;
        let mut step = Factors::ZERO;
        for which in 0..4 {
            for i in 0..WIDTH {
                step.real[which][i] = share * (goal.real[which][i] - self.real[which][i]);
                step.imaginary[which][i] =
                    share * (goal.imaginary[which][i] - self.imaginary[which][i]);
            }
        }
        step.is_real = self.is_real && goal.is_real;
        step
    }

    #[inline(always)]
    fn add(&mut self, step: &Factors) {
        for which in 0..4 {
            for (value, step) in self.real[which].iter_mut().zip(&step.real[which]) {
                *value += step;
            }
        }
        if step.is_real {
            return;
        }
        self.is_real = false;
        for which in 0..4 {
            for (value, step) in self.imaginary[which].iter_mut().zip(&step.imaginary[which]) {
                *value += step;
            }
        }
    }

    /// Both channels of a slot, with the split bands put together again.
    #[inline(always)]
    fn mix(
        &self,
        constants: &Constants,
        first: &Wide,
        second: &Wide,
        left: &mut Slot,
        right: &mut Slot,
    ) {
        for (channel, out) in [left, right].into_iter().enumerate() {
            let (a, b) = (&self.real[channel], &self.real[2 + channel]);
            let mut mixed = SILENCE;
            for part in 0..2 {
                for i in 0..WIDTH {
                    mixed[part][i] = a[i] * first[part][i] + b[i] * second[part][i];
                }
            }
            if !self.is_real {
                let (a, b) = (&self.imaginary[channel], &self.imaginary[2 + channel]);
                for i in 0..WIDTH {
                    mixed[0][i] -= a[i] * first[1][i] + b[i] * second[1][i];
                    mixed[1][i] += a[i] * first[0][i] + b[i] * second[0][i];
                }
            }
            let split = constants.splitters.len();
            for part in 0..2 {
                out[part][split..].copy_from_slice(&mixed[part][constants.parts..constants.bands]);
                let mut at = 0;
                for (band, out) in out[part][..split].iter_mut().enumerate() {
                    let count = parts_of(constants, band);
                    *out = mixed[part][at..at + count].iter().sum();
                    at += count;
                }
            }
        }
    }
}

/// How many bands a split one is in, after opposite frequencies went together.
#[inline(always)]
fn parts_of(constants: &Constants, band: usize) -> usize {
    match (constants.splitters.len(), band) {
        (3, 0) => 6,
        _ => constants.splitters[band].targets.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::sbr::qmf::{Analysis, Synthesis};
    use super::*;

    /// Low tones with a quarter of a turn between the channels. The lowest band has the
    /// frequencies on both sides of zero, and those below zero have to turn the other
    /// way: else this phase would not be in the sound that comes out.
    #[test]
    fn the_phases_of_low_tones_come_out_as_sent() {
        const SLOTS: usize = 32;
        let mut setup = Setup::default();
        setup.levels = Some((20, false));
        // A phase of two eighths, all of it in the second channel.
        let envelope = Envelope { phases: [[2; MOST], [0; MOST]], ..Envelope::NONE };
        for frequency in [70.0, 150.0, 260.0, 400.0] {
            let mut tool = Stereo::new(SLOTS);
            let mut analysis = Analysis::new();
            let mut banks = [Synthesis::new(SLOTS), Synthesis::new(SLOTS)];
            // The bands of this frame, and of the slots behind it.
            let mut low = vec![[[0.0; 32]; 2]; SLOTS + REACH];
            // For each channel the sums with the cosine and the sine of the tone.
            let mut sums = [[0f64; 2]; 2];
            for frame in 0..12 {
                let tone: Vec<f32> = (0..32 * SLOTS)
                    .map(|n| (32 * SLOTS * frame + n) as f64 * frequency / 24000.0)
                    .map(|turns| 0.5 * (2.0 * PI * turns).sin() as f32)
                    .collect();
                low.copy_within(SLOTS.., 0);
                analysis.run(&tone, &mut low[REACH..]);
                let mut all = vec![[[0.0; 64]; 2]; SLOTS];
                for (all, low) in all.iter_mut().zip(&low) {
                    all[0][..32].copy_from_slice(&low[0]);
                    all[1][..32].copy_from_slice(&low[1]);
                }
                let data = Data { setup, envelopes: vec![(SLOTS - 1, envelope)], has_phases: true };
                let mut right = vec![[[0.0; 64]; 2]; SLOTS];
                let frame_data = Some(Frame(Some(data)));
                tool.run(frame_data, &mut all, &low[SLOTS..], &mut right);
                for ((bank, slots), sums) in banks.iter_mut().zip([&all, &right]).zip(&mut sums) {
                    let mut out = vec![0.0; 64 * SLOTS];
                    bank.run(false, slots, &mut out);
                    // The first frames lead up to it.
                    for (n, sample) in out.iter().enumerate().filter(|_| frame >= 4) {
                        let turns = (64 * SLOTS * frame + n) as f64 * frequency / 48000.0;
                        let (sin, cos) = (2.0 * PI * turns).sin_cos();
                        sums[0] += f64::from(*sample) * cos;
                        sums[1] += f64::from(*sample) * sin;
                    }
                }
            }
            let [left, right] = sums.map(|[cos, sin]| cos.atan2(sin));
            let between = (left - right).rem_euclid(2.0 * PI);
            assert!((between - PI / 2.0).abs() < 0.1, "{frequency} Hz: {between}");
        }
    }
}
