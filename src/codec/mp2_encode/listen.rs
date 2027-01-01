//! How audible noise is in each subband of a frame.

use super::{FRAME, PARTS, SUBBANDS};
use crate::codec::sound_coding::attack::AttackFinder;
use crate::codec::sound_coding::bands::{Purpose, Resolution};
use crate::codec::sound_coding::ear::{Memory, Partitions, MAX_PARTITIONS};
use crate::codec::sound_coding::views::{spectra, Views};

/// Lines of the spectra the ear model works from: for a whole frame, and for each
/// of its parts if there is an attack.
const LONG: usize = 1024;
const SHORT: usize = 256;
/// How many samples the middle of the window of a subband sample lies before the
/// newest one.
const LATE: usize = 240;
/// Where the middle of what a frame describes lies, from its first new sample on.
const MIDDLE: usize = FRAME / 2 - LATE;
/// Samples that must be there before a frame's first, and from there on.
pub const BEFORE: usize = LONG - MIDDLE;
pub const AFTER: usize = LONG + MIDDLE;

/// Most a threshold may rise from one frame to the next, as a ratio: what comes
/// suddenly hides less noise before it than its level says.
const RISE: f32 = 10.0;
/// But this share of the threshold always counts.
const LEAST: f32 = 0.05;

/// The views the ear has of a pair: left, right, their mean and half their
/// difference. A single channel has only the first.
const VIEWS: usize = 4;

/// For noise of power 1 in each part of a subband: how loud it is against what can
/// be heard, summed over the partitions of the ear.
pub type Audibility = [[f32; PARTS]; SUBBANDS];

pub struct Listener {
    long: Resolution,
    short: Resolution,
    finders: Vec<AttackFinder>,
    memories: [Memory; VIEWS],
    last: [Partitions; VIEWS],
    views: Box<Views>,
    work: [Vec<f32>; 2],
}

impl Listener {
    pub fn new(sample_rate: u32, channels: usize) -> Self {
        let edges: [usize; SUBBANDS + 1] = std::array::from_fn(|i| i);
        let resolution = |lines, hop| {
            // Noise of power 1 in one subband is as much in the sound.
            let power = SUBBANDS as f32;
            Resolution::new(Purpose { sample_rate, lines, hop, edges: &edges, codec_lines: SUBBANDS, power })
        };
        Self {
            long: resolution(LONG, FRAME),
            short: resolution(SHORT, FRAME / PARTS),
            finders: (0..channels).map(|_| AttackFinder::new()).collect(),
            memories: std::array::from_fn(|_| Memory::new()),
            last: [[0.0; MAX_PARTITIONS]; VIEWS],
            views: Box::new([[0.0; LONG]; VIEWS]),
            work: [vec![0.0; 2 * LONG], vec![0.0; 2 * LONG]],
        }
    }

    /// How many partitions of the ear each subband spans.
    pub fn partitions(&self) -> [f32; SUBBANDS] {
        let mut all = self.long.partitions();
        std::array::from_fn(|_| all.next().unwrap_or(1.0))
    }

    /// Listens to the frame whose samples begin at `start` of every channel, with
    /// [`BEFORE`] samples before them and [`AFTER`] from there on.
    pub fn listen(&mut self, input: &[Vec<f32>], start: usize, out: &mut [Audibility]) {
        let around = |channel: &'_ [f32]| -> std::ops::Range<usize> {
            debug_assert!(channel.len() >= start + AFTER);
            start - BEFORE..start + AFTER
        };
        let first = &input[0][around(&input[0])];
        let second = input.get(1).map(|channel| &channel[around(channel)]);
        let views = if second.is_some() { VIEWS } else { 1 };
        let mut thresholds = [0.0; MAX_PARTITIONS];
        let mut tonal = [0.0; MAX_PARTITIONS];
        let mut heard = [[[0.0; SUBBANDS]; PARTS]; VIEWS];
        let mut has_attack = false;
        for (finder, channel) in self.finders.iter_mut().zip(input) {
            has_attack |= finder.follow(&channel[start..start + FRAME]);
        }

        let [re, im] = &mut self.work;
        spectra(&self.long.fft, &self.long.window, first, second, &mut self.views, (re, im));
        for (v, heard) in heard.iter_mut().enumerate().take(views) {
            self.long.ear.thresholds(&self.views[v], &mut self.memories[v], &mut thresholds, &mut tonal);
            for (now, last) in thresholds.iter_mut().zip(&mut self.last[v]) {
                let own = *now;
                *now = own.min(*last * RISE).max(own * LEAST);
                *last = own;
            }
            self.long.audibility(&thresholds, &mut heard[0]);
            heard[1] = heard[0];
            heard[2] = heard[0];
        }
        if has_attack {
            let mut memories: [Memory; VIEWS] = std::array::from_fn(|_| Memory::new());
            for part in 0..PARTS {
                // The one in the middle of the frame has the same middle as the frame.
                let from = LONG + FRAME / PARTS * part - FRAME / PARTS - SHORT;
                let range = from..from + 2 * SHORT;
                let second = second.map(|second| &second[range.clone()]);
                let work = (&mut re[..2 * SHORT], &mut im[..2 * SHORT]);
                spectra(&self.short.fft, &self.short.window, &first[range], second, &mut self.views, work);
                for (v, heard) in heard.iter_mut().enumerate().take(views) {
                    self.short.ear.thresholds(&self.views[v], &mut memories[v], &mut thresholds, &mut tonal);
                    self.short.audibility(&thresholds, &mut heard[part]);
                }
            }
        }
        // Noise in the left channel is also in the mean and in half the difference,
        // at a quarter of its power.
        for (channel, out) in out.iter_mut().enumerate() {
            for (subband, out) in out.iter_mut().enumerate() {
                for (part, out) in out.iter_mut().enumerate() {
                    let of = |view: usize| heard[view][part][subband];
                    *out = of(channel) + if views == VIEWS { 0.25 * (of(2) + of(3)) } else { 0.0 };
                }
            }
        }
    }
}
