//! What the ear makes of a frame: which blocks have a sudden onset, and how
//! audible noise is in each band of each block.

use super::transform::{Spectra, WINDOW};
use crate::avx2::{self, Kernel};
use super::{BLOCKS, FRAME};
use crate::codec::ac3::allocation::{BANDS, BAND_START};
use crate::codec::ac3::header::BLOCK;
use crate::codec::sound_coding::attack::AttackFinder;
use crate::codec::sound_coding::bands::{Purpose, Resolution};
use crate::codec::sound_coding::ear::{Memory, MAX_PARTITIONS};
use crate::codec::sound_coding::views::{spectra, Views};

/// Lines of the spectra the ear model works from for each half of a block with
/// an onset. For a whole frame it gets the power of the coefficients
/// themselves, which on average over six blocks says as much.
const SHORT: usize = 256;
/// Samples needed from before the first block's new ones, and from there on.
pub(super) const BEFORE: usize = BLOCK / 2 + SHORT;
pub(super) const AFTER: usize = FRAME - BLOCK / 2 + SHORT;

/// How much more audible noise is in the lowest bands than the model says. It
/// tells partitions apart there that are far narrower than a coefficient, but
/// all it gets to see is one level for several of them.
const LOW_BANDS: [f32; 13] = [3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5];

/// How much more audible noise is below [`MIDDLE`] than the model says, as a
/// ratio. By the model alone a frame with too few bits loses notes that stand
/// out, for the sake of faint sound at the top that hardly anybody would miss.
const MIDDLE_WEIGHT: f32 = 3.0;
const MIDDLE: f32 = 8_000.0;

/// How much more audible noise may be before an onset than after it. What
/// comes suddenly also hides what was up to about 5 ms before it.
const BEFORE_ONSET: f32 = 30.0;

/// The views the ear has of a pair: left, right, their mean and half their
/// difference.
pub(super) const VIEWS: usize = 4;

/// A number for every band.
pub(super) type Bands = [f32; BANDS];
/// And one for each half of the samples a block covers.
pub(super) type Halves = [Bands; 2];

/// What channels share at one sample rate.
pub(super) struct Tools {
    long: Resolution,
    short: Resolution,
    /// Partitions of the ear each band spans.
    pub partitions: Bands,
    /// How much more audible noise is in each band than the model says, in a
    /// whole frame and in a block with an onset.
    weights: [Bands; 2],
}

impl Tools {
    pub(super) fn new(sample_rate: u32) -> Tools {
        let edges = BAND_START.map(usize::from);
        // A long block of noise with one unit in all lines has that much power
        // in each sample, and a short one half of it.
        let resolution = |lines, hop, power| {
            Resolution::new(Purpose { sample_rate, lines, hop, edges: &edges, codec_lines: BLOCK, power })
        };
        let long = resolution(BLOCK, FRAME, WINDOW as f32);
        let mut partitions = [0.0; BANDS];
        for (out, value) in partitions.iter_mut().zip(long.partitions()) {
            *out = value;
        }
        let middle: Bands = std::array::from_fn(|band| {
            let bins = f32::from(BAND_START[band]) + f32::from(BAND_START[band + 1]);
            let frequency = 0.25 * bins * sample_rate as f32 / BLOCK as f32;
            MIDDLE_WEIGHT.powf(1.0 / (1.0 + (frequency / MIDDLE).powi(4)))
        });
        let mut whole = middle;
        for (weight, low) in whole.iter_mut().zip(LOW_BANDS) {
            *weight *= low;
        }
        Tools { short: resolution(SHORT, BLOCK, BLOCK as f32), long, partitions, weights: [whole, middle] }
    }
}

/// What the ear remembers of one or two channels, which are heard as a pair or
/// each by itself.
pub(super) struct Listener {
    finders: Vec<AttackFinder>,
    memories: [Memory; VIEWS],
    views: Box<Views>,
    work: [Vec<f32>; 2],
}

/// What it says about a frame of a pair or a channel.
pub(super) struct Heard {
    /// Whether each block has a sudden onset. A pair shares this.
    pub onset: [bool; BLOCKS],
    /// Audibility of noise by view, block and band, for one unit of energy: in
    /// the first and in the second half of what the block covers.
    pub audibility: [[Halves; BLOCKS]; VIEWS],
    /// Whether a block with an onset gets short transforms, so that each half
    /// has noise of its own.
    pub short: [bool; BLOCKS],
}

impl Heard {
    pub(super) fn new() -> Heard {
        Heard { onset: [false; BLOCKS], short: [false; BLOCKS], audibility: [[[[0.0; BANDS]; 2]; BLOCKS]; VIEWS] }
    }

    /// Whether noise is as audible in a block as in the one before: always, but
    /// for onsets.
    pub(super) fn is_steady(&self, block: usize) -> bool {
        block > 0 && !self.onset[block] && !self.onset[block - 1]
    }

    /// Audibility of the noise a block will have in a view.
    #[inline(always)]
    pub(super) fn of(&self, view: usize, block: usize) -> Halves {
        let halves = &self.audibility[view][block];
        // Without an onset both are the same.
        if self.onset[block] && !self.short[block] { mean(halves) } else { *halves }
    }
}

/// Audibility of noise that is spread over both halves of a block.
#[inline(always)]
pub(super) fn mean(halves: &Halves) -> Halves {
    let mean = std::array::from_fn(|band| 0.5 * (halves[0][band] + halves[1][band]));
    [mean; 2]
}

impl Listener {
    pub(super) fn new(channels: usize) -> Listener {
        Listener {
            finders: (0..channels).map(|_| AttackFinder::new()).collect(),
            memories: std::array::from_fn(|_| Memory::new()),
            views: Box::new([[0.0; 1024]; VIEWS]),
            work: [vec![0.0; 2 * SHORT], vec![0.0; 2 * SHORT]],
        }
    }

    /// Listen to a frame whose new samples begin at `start`, with [`BEFORE`]
    /// samples before them and [`AFTER`] from there on, and whose coefficients
    /// are `coefficients`, by view. Two channels are a pair if there is one
    /// place for what is heard, and else have one each.
    pub(super) fn listen(&mut self, tools: &Tools, input: &[&[f32]], coefficients: &[Spectra], start: usize, heard: &mut [Heard]) {
        let pair = heard.len() < input.len();
        // A block's noise spreads over the block before it too, so a sudden
        // sound among its new samples is what matters.
        heard.iter_mut().for_each(|heard| heard.onset = [false; BLOCKS]);
        for (c, (finder, channel)) in self.finders.iter_mut().zip(input).enumerate() {
            let blocks = channel[start..start + FRAME].as_chunks::<BLOCK>().0;
            let onset = &mut heard[if pair { 0 } else { c }].onset;
            for (onset, block) in onset.iter_mut().zip(blocks) {
                *onset |= finder.follow(block);
            }
        }

        let views = if pair { VIEWS } else { input.len() };
        // Where a view's audibility goes.
        let place = |view: usize| if pair { (0, view) } else { (view, 0) };
        let mut thresholds = [0.0f32; MAX_PARTITIONS];
        let mut tonality = [0.0f32; MAX_PARTITIONS];
        for (v, coefficients) in coefficients.iter().enumerate().take(views) {
            avx2::run(MeanPower { coefficients, scale: tools.long.power() / BLOCKS as f32, out: &mut self.views[v] });
            tools.long.ear.thresholds(&self.views[v], &mut self.memories[v], &mut thresholds, &mut tonality);
            let (channel, view) = place(v);
            let mut all = [[0.0; BANDS]; 2];
            tools.long.audibility(&thresholds, &mut all[0]);
            for (audibility, weight) in all[0].iter_mut().zip(&tools.weights[0]) {
                *audibility *= weight;
            }
            all[1] = all[0];
            heard[channel].audibility[view] = [all; BLOCKS];
        }

        let [re, im] = &mut self.work;
        let mut spectra = |resolution: &Resolution, middle: usize, out: &mut Views| {
            let reach = resolution.window.len() / 2;
            let samples = |c: usize| input.get(c).map(|input| &input[middle - reach..middle + reach]);
            spectra(&resolution.fft, &resolution.window, samples(0).unwrap_or(&[]), samples(1), out, (re, im));
        };
        for n in 0..BLOCKS {
            if !heard.iter().any(|heard| heard.onset[n]) {
                continue;
            }
            for half in 0..2 {
                spectra(&tools.short, start + n * BLOCK + half * BLOCK - BLOCK / 2, &mut self.views);
                for v in 0..views {
                    let (channel, view) = place(v);
                    if !heard[channel].onset[n] {
                        continue;
                    }
                    tools.short.ear.thresholds(&self.views[v], &mut Memory::new(), &mut thresholds, &mut tonality);
                    let audibility = &mut heard[channel].audibility[view][n];
                    tools.short.audibility(&thresholds, &mut audibility[half]);
                    for (audibility, weight) in audibility[half].iter_mut().zip(&tools.weights[1]) {
                        *audibility *= weight;
                    }
                    if half == 1 {
                        let [before, after] = audibility;
                        for (before, after) in before.iter_mut().zip(after) {
                            *before = before.min(BEFORE_ONSET * *after);
                        }
                    }
                }
            }
        }
    }
}

/// The mean power of the coefficients of a frame.
struct MeanPower<'a> {
    coefficients: &'a Spectra,
    scale: f32,
    out: &'a mut [f32],
}

impl Kernel for MeanPower<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let mut sum = [0.0f32; BLOCK];
        for block in self.coefficients {
            for (sum, x) in sum.iter_mut().zip(block) {
                *sum += x * x;
            }
        }
        for (out, sum) in self.out.iter_mut().zip(&sum) {
            *out = sum * self.scale;
        }
    }
}
