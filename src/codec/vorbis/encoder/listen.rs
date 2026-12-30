//! How audible noise is along the spectrum of a block.

use super::plan::{Sizes, LONGEST};
use crate::codec::sound_coding::ear::{Ear, Functions, Memory, Partitions, HANN_POWER, MAX_PARTITIONS};
use crate::codec::sound_coding::fft::Fft;
use crate::codec::sound_coding::views::{hann, spectra, Views};

/// The views the ear has of a pair: left, right, their mean and half their
/// difference. A single channel has only the first.
const VIEWS: usize = 4;

/// Samples needed before the middle of a block, and from there on.
pub(super) const BEFORE: usize = LONGEST;
pub(super) const AFTER: usize = LONGEST / 2;

/// The ear for blocks of one size.
struct Resolution {
    ear: Ear,
    fft: Fft,
    window: Vec<f32>,
    /// How audible noise of one unit of energy is in each partition, times the
    /// threshold there.
    scale: Vec<f32>,
}

impl Resolution {
    fn new(sample_rate: u32, size: usize) -> Resolution {
        let lines = size / 2;
        let ear = Ear::with_hop(sample_rate, lines, lines, Functions::Rounded);
        // Noise of one unit in every line is white noise with half as much power
        // per sample as there are lines.
        let power = lines as f32 / 2.0 * size as f32 * HANN_POWER * 32768.0 * 32768.0;
        Resolution { fft: Fft::new(size), window: hann(size), scale: ear.width.iter().map(|width| width * power).collect(), ear }
    }
}

/// What all channels share.
pub(super) struct Tools {
    resolutions: [Resolution; 2],
}

impl Tools {
    pub(super) fn new(sample_rate: u32, sizes: Sizes) -> Tools {
        Tools { resolutions: sizes.0.map(|size| Resolution::new(sample_rate, size)) }
    }

    /// The first line of each partition, and the end of the last.
    pub(super) fn starts(&self, long: bool) -> &[usize] {
        &self.resolutions[usize::from(long)].ear.starts
    }

    /// How many of the ear's units of width each partition has.
    pub(super) fn widths(&self, long: bool) -> &[f32] {
        &self.resolutions[usize::from(long)].ear.width
    }
}

/// What the ear remembers of a pair or a single channel.
pub(super) struct Listener {
    memories: [Memory; VIEWS],
    /// The size and the middle of the last block.
    last: Option<(bool, i64)>,
    views: Box<Views>,
    work: [Vec<f32>; 2],
    /// How audible noise is by view and partition, for one unit of energy.
    pub audibility: [Partitions; VIEWS],
}

impl Listener {
    pub(super) fn new() -> Listener {
        Listener {
            memories: std::array::from_fn(|_| Memory::new()),
            last: None,
            views: Box::new([[0.0; LONGEST / 2]; VIEWS]),
            work: [vec![0.0; LONGEST], vec![0.0; LONGEST]],
            audibility: [[0.0; MAX_PARTITIONS]; VIEWS],
        }
    }

    /// Listen to the block with its middle at `at` in the samples, `middle`
    /// samples from the start of the sound.
    pub(super) fn listen(&mut self, tools: &Tools, channels: &[&[f32]], at: usize, middle: i64, long: bool) {
        let resolution = &tools.resolutions[usize::from(long)];
        let hop = resolution.window.len() / 2;
        if self.last != Some((long, middle - hop as i64)) {
            // After a block of the other size the ear must hear again what was
            // before.
            self.memories = std::array::from_fn(|_| Memory::new());
            self.hear(resolution, channels, at - hop);
        }
        self.last = Some((long, middle));
        self.hear(resolution, channels, at);
    }

    fn hear(&mut self, resolution: &Resolution, channels: &[&[f32]], at: usize) {
        let reach = resolution.window.len() / 2;
        let samples = |c: usize| channels.get(c).map(|channel| &channel[at - reach..at + reach]);
        let [re, im] = &mut self.work;
        spectra(&resolution.fft, &resolution.window, samples(0).unwrap_or(&[]), samples(1), &mut self.views, (re, im));
        let mut tonality = [0.0; MAX_PARTITIONS];
        let views = if channels.len() > 1 { VIEWS } else { 1 };
        for ((view, memory), out) in self.views.iter().zip(&mut self.memories).zip(&mut self.audibility).take(views) {
            let mut thresholds = [0.0; MAX_PARTITIONS];
            resolution.ear.thresholds(view, memory, &mut thresholds, &mut tonality);
            for ((out, threshold), scale) in out.iter_mut().zip(&thresholds).zip(&resolution.scale) {
                *out = scale / threshold;
            }
        }
    }
}
