//! From samples to a granule's spectra: which windows it gets, how audible
//! noise is in each of its bands, and whether its channels are sent as they
//! are or as their sum and difference.

use super::filterbank::{FilterBank, HISTORY};
use super::part::Part;
use crate::avx2::{self, Kernel};
use crate::codec::sound_coding::attack::AttackFinder;
use crate::codec::sound_coding::cost::cost;
use crate::codec::sound_coding::ear::{Ear, Functions, Memory, Partitions, HANN_POWER, MAX_PARTITIONS};
use crate::codec::sound_coding::fft::Fft;
use crate::codec::sound_coding::views::{hann, spectra, Views};
use crate::codec::mp3::bands::{layouts, Layout, Layouts, LINES, MAX_BANDS};
use crate::codec::mp3::side_info::{BlockType, Granule};
use crate::codec::mp3::FrameHeader;

/// How many samples the middle of a long window lies before its granule's
/// first new sample: half the reach of the subbands' windows.
const MIDDLE: usize = 240;
/// Lines of the spectra the ear model works from.
const LONG: usize = 1024;
const SHORT: usize = 256;
/// Samples from one short window to the next.
const SHORT_HOP: usize = LINES / 3;
/// Samples that must be there before a granule's first, and after it.
pub(super) const BEFORE: usize = MIDDLE + LONG;
pub(super) const AFTER: usize = LONG - MIDDLE;
/// An attack from here on, counted from the granule's first sample, is out of
/// reach of its long window before short ones; so the next granule decides on
/// it.
const NEXT_ATTACK: usize = 2 * SHORT_HOP - MIDDLE;

/// Most a partition's threshold may rise from one granule to the next, as a
/// ratio: what comes suddenly hides less noise before it than its level says.
const THRESHOLD_RISE: f32 = 5.0;
/// But this share of the threshold always counts.
const LEAST_THRESHOLD: f32 = 0.05;
/// Share of a short window's sensitivity to noise that also counts in the
/// window after it, whose noise reaches back to it.
const REACHING_BACK: f32 = 0.3;
/// How much more audible noise is in a single channel than one view of it
/// says: a pair is judged in several views at once.
const SINGLE_CHANNEL: f32 = 1.5;

/// The views the ear has of a pair: left, right, their mean and half their
/// difference. A single channel has only the first.
const VIEWS: usize = 4;

/// Which partitions of the ear a band covers, and how it counts them.
struct BandShare {
    first: usize,
    /// For each partition from `first` on: how many spectrum lines of the ear
    /// model the band has there, times what the partition counts for.
    shares: Vec<f32>,
    /// Partitions the band spans, as the ear counts them.
    partitions: f32,
    /// Lines below the bandwidth.
    lines: usize,
}

/// What granules share for one window length.
struct Resolution {
    ear: Ear,
    fft: Fft,
    window: Vec<f32>,
    /// The bands of one window.
    bands: Vec<BandShare>,
    /// Power of noise in a line of the ear model's spectrum for noise of one
    /// unit in every line of ours.
    power: f32,
}

impl Resolution {
    /// `edges` are the bands of one window, `lines` the spectrum lines of the
    /// ear model, `hop` the samples from one window to the next.
    fn new(sample_rate: u32, lines: usize, hop: usize, edges: &[usize], bandwidth: u32) -> Resolution {
        let ear = Ear::with_hop(sample_rate, lines, hop, Functions::Rounded);
        let ours = edges[edges.len() - 1];
        let cutoff = (u64::from(bandwidth) * 2 * ours as u64).div_ceil(u64::from(sample_rate)) as usize;
        let cutoff = cutoff.clamp(4, ours);
        let ratio = lines as f32 / ours as f32;
        let bands = edges
            .windows(2)
            .map(|edge| {
                let sent = edge[1].min(cutoff).saturating_sub(edge[0]);
                // A band that isn't sent at all still needs numbers.
                let (from, to) = (edge[0] as f32 * ratio, (edge[0] + sent.max(1)) as f32 * ratio);
                let covered = |p: usize| (to.min(ear.starts[p + 1] as f32) - from.max(ear.starts[p] as f32)).max(0.0);
                let first = ear.starts.partition_point(|&s| s as f32 <= from) - 1;
                let last = ear.starts.partition_point(|&s| (s as f32) < to) - 1;
                let shares: Vec<f32> = (first..=last).map(|p| covered(p) * ear.width[p]).collect();
                let partitions = (first..=last).zip(&shares).map(|(p, share)| share / (ear.starts[p + 1] - ear.starts[p]) as f32).sum();
                BandShare { first, shares, partitions, lines: sent }
            })
            .collect();
        Resolution {
            fft: Fft::new(2 * lines),
            window: hann(2 * lines),
            bands,
            // Noise of one unit in all lines is white noise with half as much
            // power per sample as a granule has lines.
            power: ours as f32 / 2.0 * (2 * lines) as f32 * HANN_POWER * 32768.0 * 32768.0,
            ear,
        }
    }

    /// The audibility of noise of one unit of energy in each band of a window.
    fn audibility(&self, thresholds: &Partitions, out: &mut [f32]) {
        for (band, out) in self.bands.iter().zip(out) {
            let sum: f32 = band.shares.iter().zip(&thresholds[band.first..]).map(|(share, threshold)| share / threshold).sum();
            *out = sum * self.power / band.lines.max(1) as f32;
        }
    }
}

/// Everything about a sample rate and bandwidth that granules share.
pub(super) struct Tools {
    layouts: &'static Layouts,
    long: Resolution,
    short: Resolution,
}

impl Tools {
    pub(super) fn new(header: &FrameHeader, bandwidth: u32) -> Tools {
        let layouts = layouts(header);
        let edges = |block, windows: usize| -> Vec<usize> {
            let layout = layouts.of(&Granule { block, ..Granule::default() });
            layout.bands.iter().step_by(windows).map(|band| band.start / windows).chain([LINES / windows]).collect()
        };
        Tools {
            layouts,
            long: Resolution::new(header.sample_rate, LONG, LINES, &edges(BlockType::Long, 1), bandwidth),
            short: Resolution::new(header.sample_rate, SHORT, SHORT_HOP, &edges(BlockType::Short, 3), bandwidth),
        }
    }

    pub(super) fn layout(&self, block: BlockType) -> &'static Layout {
        self.layouts.of(&Granule { block, ..Granule::default() })
    }

    pub(super) fn layouts(&self) -> &'static Layouts {
        self.layouts
    }
}

/// What the channels carry from granule to granule.
pub(super) struct Listener {
    banks: Vec<FilterBank>,
    finders: Vec<AttackFinder>,
    memories: [Memory; VIEWS],
    /// Whether the granule that comes next has an attack.
    attack_ahead: bool,
    last_block: BlockType,
    last_thresholds: [Partitions; VIEWS],
    views: Box<Views>,
    work: [Vec<f32>; 2],
}

/// A granule before its channels are joined.
pub(super) struct Heard {
    pub block: BlockType,
    pub layout: &'static Layout,
    /// Audibility of noise by view and band, for one unit of energy.
    pub audibility: [[f32; MAX_BANDS]; VIEWS],
}

impl Heard {
    pub(super) fn new(tools: &Tools) -> Heard {
        Heard { block: BlockType::Long, layout: tools.layout(BlockType::Long), audibility: [[0.0; MAX_BANDS]; VIEWS] }
    }
}

impl Listener {
    pub(super) fn new(channels: usize) -> Listener {
        Listener {
            banks: (0..channels).map(|_| FilterBank::new()).collect(),
            finders: (0..channels).map(|_| AttackFinder::new()).collect(),
            memories: std::array::from_fn(|_| Memory::new()),
            attack_ahead: false,
            last_block: BlockType::Long,
            last_thresholds: [[0.0; MAX_PARTITIONS]; VIEWS],
            views: Box::new([[0.0; LONG]; VIEWS]),
            work: [vec![0.0; 2 * LONG], vec![0.0; 2 * LONG]],
        }
    }

    /// The windows for a granule, from its attacks and the next one's. Both
    /// channels switch together.
    fn block(&mut self, input: &[Vec<f32>], start: usize) -> BlockType {
        use BlockType::*;
        let now = self.attack_ahead;
        self.attack_ahead = false;
        for (finder, channel) in self.finders.iter_mut().zip(input) {
            self.attack_ahead |= finder.follow(&channel[start + NEXT_ATTACK..][..LINES]);
        }
        match (self.last_block, now) {
            (_, true) | (Start, _) => Short,
            (Short, false) if self.attack_ahead => Short,
            (Short, false) => Stop,
            (Long | Stop, false) if self.attack_ahead => Start,
            (Long | Stop, false) => Long,
        }
    }

    /// Analyse the granule whose samples begin at `start` of every channel of
    /// `input`, with [`BEFORE`] samples before them and [`AFTER`] from there on.
    pub(super) fn analyse(&mut self, tools: &Tools, input: &[Vec<f32>], start: usize, heard: &mut Heard, parts: &mut [Part]) {
        let block = self.block(input, start);
        self.last_block = block;
        heard.block = block;
        heard.layout = tools.layout(block);
        self.listen(tools, input, start, block == BlockType::Short, &mut heard.audibility);
        let layout = heard.layout;
        let (windows, resolution) = if block == BlockType::Short { (3, &tools.short) } else { (1, &tools.long) };
        for ((bank, channel), part) in self.banks.iter_mut().zip(input).zip(parts) {
            bank.analyse(&channel[start - HISTORY..], block, layout, &mut part.values);
            for (band, share) in layout.bands.chunks(windows).zip(&resolution.bands) {
                for band in band {
                    part.values[band.start + share.lines..band.start + band.width].fill(0.0);
                }
            }
            for (i, partitions) in part.partitions[..layout.bands.len()].iter_mut().enumerate() {
                *partitions = resolution.bands[i / windows].partitions / windows as f32;
            }
        }
    }

    /// Work out the audibility of noise in every view and band.
    fn listen(&mut self, tools: &Tools, input: &[Vec<f32>], start: usize, short: bool, out: &mut [[f32; MAX_BANDS]; VIEWS]) {
        let first = &input[0][start - BEFORE..start + AFTER];
        let second = input.get(1).map(|channel| &channel[start - BEFORE..start + AFTER]);
        let views = if second.is_some() { VIEWS } else { 1 };
        let mut thresholds = [0.0f32; MAX_PARTITIONS];
        let mut tonality = [0.0f32; MAX_PARTITIONS];
        let [re, im] = &mut self.work;

        // The ear follows every granule in long windows, whatever is coded.
        spectra(&tools.long.fft, &tools.long.window, first, second, &mut self.views, (re, im));
        for (v, audible) in out.iter_mut().enumerate().take(views) {
            tools.long.ear.thresholds(&self.views[v], &mut self.memories[v], &mut thresholds, &mut tonality);
            for (now, last) in thresholds.iter_mut().zip(&mut self.last_thresholds[v]) {
                let own = *now;
                *now = own.min(*last * THRESHOLD_RISE).max(own * LEAST_THRESHOLD);
                *last = own;
            }
            if !short {
                tools.long.audibility(&thresholds, audible);
            }
        }
        if !short {
            return;
        }

        let resolution = &tools.short;
        let mut memories: [Memory; VIEWS] = std::array::from_fn(|_| Memory::new());
        let mut before = [[0.0f32; MAX_BANDS / 3]; VIEWS];
        for w in 0..3 {
            // The middle window has the same middle as a long one.
            let from = LONG + SHORT_HOP * w - SHORT_HOP - SHORT;
            let part = from..from + 2 * SHORT;
            spectra(&resolution.fft, &resolution.window, &first[part.clone()], second.map(|s| &s[part]), &mut self.views, (re, im));
            for v in 0..views {
                resolution.ear.thresholds(&self.views[v], &mut memories[v], &mut thresholds, &mut tonality);
                let mut now = [0.0f32; MAX_BANDS / 3];
                resolution.audibility(&thresholds, &mut now);
                for (band, (now, before)) in now.iter().zip(&mut before[v]).enumerate() {
                    // A third of the energy of a granule makes as much noise
                    // in a third of the time.
                    *before = now + REACHING_BACK * *before;
                    out[v][3 * band + w] = *before / 3.0;
                }
            }
        }
    }
}

/// Noise is heard in every view it reaches: noise in the left channel is also
/// in the mean and in half the difference, at a quarter of its power, and noise
/// in the sum is in left and right.
fn apart_and_joint(heard: &Heard, band: usize) -> [[f32; 2]; 2] {
    let [l, r, m, s] = std::array::from_fn(|view| heard.audibility[view][band]);
    let shared = 0.25 * (m + s);
    [[l + shared, r + shared], [0.5 * (l + r + m), 0.5 * (l + r + s)]]
}

/// What it costs at `price` per bit to send a granule's channels as they are,
/// and as sum and difference.
pub(super) fn stereo_costs(heard: &Heard, parts: &[Part], price: f32) -> [f32; 2] {
    let [left, right] = parts else { return [0.0; 2] };
    avx2::run(StereoCosts { heard, left, right, price })
}

struct StereoCosts<'a> {
    heard: &'a Heard,
    left: &'a Part,
    right: &'a Part,
    price: f32,
}

impl Kernel for StereoCosts<'_> {
    type Output = [f32; 2];

    #[inline(always)]
    fn run(self) -> [f32; 2] {
        let StereoCosts { heard, left, right, price } = self;
        let mut costs = [0.0; 2];
        let (mut middle, mut side) = ([0.0f32; LINES], [0.0f32; LINES]);
        join(&left.values, &right.values, &mut middle, &mut side);
        for (i, band) in heard.layout.bands.iter().enumerate() {
            let lines = band.start..band.start + band.width;
            let partitions = left.partitions[i];
            let ways = [[&left.values, &right.values], [&middle, &side]];
            for ((total, audibility), values) in costs.iter_mut().zip(apart_and_joint(heard, i)).zip(ways) {
                for (audibility, values) in audibility.into_iter().zip(values) {
                    *total += cost(&values[lines.clone()], audibility, partitions, price);
                }
            }
        }
        costs
    }
}

#[inline(always)]
fn join(left: &[f32; LINES], right: &[f32; LINES], middle: &mut [f32; LINES], side: &mut [f32; LINES]) {
    use std::f32::consts::FRAC_1_SQRT_2;
    for (((m, s), l), r) in middle.iter_mut().zip(side).zip(left).zip(right) {
        *m = (l + r) * FRAC_1_SQRT_2;
        *s = (l - r) * FRAC_1_SQRT_2;
    }
}

/// Put the channels in the form they are sent in, and tell how audible noise is
/// in it.
pub(super) fn settle(heard: &Heard, parts: &mut [Part], joined: bool) {
    let [left, right] = parts else {
        for (out, heard) in parts.iter_mut().flat_map(|part| part.audibility.iter_mut().zip(&heard.audibility[0])) {
            *out = heard * SINGLE_CHANNEL;
        }
        return;
    };
    if joined {
        let (l, r) = (left.values, right.values);
        join(&l, &r, &mut left.values, &mut right.values);
    }
    for band in 0..MAX_BANDS {
        [left.audibility[band], right.audibility[band]] = apart_and_joint(heard, band)[usize::from(joined)];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mp3::encoder::header;

    /// Windows change shape only by way of the ones made for it, and a click is
    /// always in a short one.
    #[test]
    fn windows_follow_the_sound() {
        use BlockType::*;
        const GRANULES: usize = 60;
        let tools = Tools::new(&header(48000, 1).unwrap(), 20_000);
        for step in [700, 1300, 2500, 9000] {
            let clicks: Vec<usize> = (3000..(GRANULES - 2) * LINES).step_by(step).collect();
            let mut sound = vec![0.0f32; BEFORE + GRANULES * LINES + AFTER];
            for &at in &clicks {
                for i in 0..30 {
                    sound[BEFORE + at + i] = if i % 2 == 0 { 0.7 } else { -0.7 };
                }
            }
            let input = [sound];
            let mut listener = Listener::new(1);
            let (mut heard, mut parts) = (Heard::new(&tools), [Part::new()]);
            let mut blocks = Vec::new();
            for g in 0..GRANULES {
                listener.analyse(&tools, &input, BEFORE + g * LINES, &mut heard, &mut parts);
                blocks.push(heard.block);
            }
            for pair in blocks.windows(2) {
                let allowed = match pair[0] {
                    Long | Stop => [Long, Start],
                    Start | Short => [Short, if pair[0] == Start { Short } else { Stop }],
                };
                assert!(allowed.contains(&pair[1]), "{blocks:?}");
            }
            for at in clicks.into_iter().filter(|_| step >= 2500) {
                // The granule whose long window's middle half has the click.
                let g = (at + MIDDLE - LINES / 2) / LINES;
                assert!(blocks[g..=g + 1].contains(&Short), "a click at {at}: {blocks:?}");
            }
        }
        // A steady tone needs none after its start.
        let tone: Vec<f32> = (0..BEFORE + 20 * LINES + AFTER).map(|n| 0.5 * (n as f32 * 0.1).sin()).collect();
        let (mut listener, mut heard, mut parts) = (Listener::new(1), Heard::new(&tools), [Part::new()]);
        for g in 0..20 {
            listener.analyse(&tools, std::slice::from_ref(&tone), BEFORE + g * LINES, &mut heard, &mut parts);
            assert!(g < 3 || heard.block == Long);
        }
    }
}
