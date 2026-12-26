//! From samples to a frame's spectra: windows, stereo, and how audible noise
//! is in each band.

use super::attack::{AttackFinder, FIRST_SAMPLE};
use super::ear::{Ear, Memory, Partitions, HANN_POWER, MAX_PARTITIONS};
use super::filterbank::{analyse, short_window_start, Fft, Work, FRAME, SHORT};
use super::math::log2;
use super::search::{information, worthwhile, Channel, MAX_BANDS};
use super::stereo::{self, Band, Intensity};
use super::tns::{self, Tns};
use super::AacTools;
use crate::codec::aac::decoder::config::{ElementKind, Slot};
use crate::codec::aac::decoder::filterbank::WindowSequence;
use crate::codec::aac::decoder::tables::{SWB_OFFSET_LONG, SWB_OFFSET_SHORT, TNS_MAX_BANDS_LONG};

/// Most a partition's threshold may rise from one frame to the next, as a
/// ratio: what comes suddenly hides less noise before it than its level says.
const THRESHOLD_RISE: f32 = 8.0;
/// But this share of the threshold always counts.
const LEAST_THRESHOLD: f32 = 0.05;
/// Share of a short window's sensitivity to noise that also counts in the
/// window after it, whose noise reaches back to it.
const REACHING_BACK: f32 = 0.05;
/// A window shape has to save this share of the bits to replace the one of
/// the last frame.
const KEEP_SHAPE: f32 = 0.01;
/// Short windows share a group while the thresholds of their bands differ by
/// less than this on average, in log2.
const GROUP_DISTANCE: f32 = 1.2;
/// Frequencies from which noise substitution and intensity stereo are used,
/// where the ear no longer follows the waveform, and from which temporal
/// noise shaping is, in Hz.
const HIGH_BANDS: u32 = 5000;
const SHAPED_BANDS: u32 = 1500;
/// Lines a low-frequency channel may use.
const LFE_LINES: u16 = 12;

/// How a frame's 1024 lines are windowed and cut into bands.
pub(crate) struct Layout {
    pub sequence: WindowSequence,
    pub kbd: bool,
    /// Windows in each window group.
    pub groups: Vec<usize>,
    /// Bands in use in each group.
    pub bands: usize,
    /// Where each band of each group starts in the sorted spectrum, and the
    /// end of the last.
    pub offsets: Vec<u16>,
}

impl Layout {
    fn new() -> Layout {
        Layout { sequence: WindowSequence::OnlyLong, kbd: false, groups: vec![1], bands: 0, offsets: vec![0] }
    }

    /// Lay out the bands of `table`, once `groups` is set.
    pub(super) fn set(&mut self, sequence: WindowSequence, kbd: bool, table: &[u16], bands: usize) {
        self.sequence = sequence;
        self.kbd = kbd;
        self.bands = bands;
        self.offsets.clear();
        self.offsets.push(0);
        let mut end = 0;
        for &windows in &self.groups {
            for edge in table[..=bands].windows(2) {
                end += (edge[1] - edge[0]) * windows as u16;
                self.offsets.push(end);
            }
        }
    }

    pub(crate) fn is_short(&self) -> bool {
        self.sequence == WindowSequence::EightShort
    }

    /// The bands of all groups, when each sends its first `max_band`.
    pub(crate) fn sent_slots(&self, max_band: usize) -> impl Iterator<Item = usize> {
        let bands = self.bands;
        (0..self.groups.len()).flat_map(move |g| g * bands..g * bands + max_band)
    }
}

/// One channel element of one frame, ready for the rate control.
pub(crate) struct Element {
    pub kind: ElementKind,
    pub layout: Layout,
    pub channels: Vec<Channel>,
    /// Bands sent as middle and side.
    pub mid_side: [bool; MAX_BANDS],
    /// Bands of the right channel that follow from the left.
    pub intensity: [Option<Intensity>; MAX_BANDS],
    pub tns: Option<Tns>,
}

impl Element {
    pub(crate) fn new(kind: ElementKind) -> Element {
        Element {
            kind,
            layout: Layout::new(),
            channels: (0..kind.channels()).map(|_| Channel::new()).collect(),
            mid_side: [false; MAX_BANDS],
            intensity: [None; MAX_BANDS],
            tns: None,
        }
    }
}

/// What frames share for one window length.
struct Resolution {
    ear: Ear,
    fft: Fft,
    hann: Vec<f32>,
    /// First line of every band, and the end of the last.
    table: &'static [u16],
    /// Bands below the bandwidth.
    bands: usize,
    /// Lines below the bandwidth.
    cutoff: usize,
    /// First line of the high bands.
    high_line: usize,
}

impl Resolution {
    fn new(sample_rate: u32, lines: usize, table: &'static [u16], bandwidth: u32) -> Resolution {
        let line = |frequency: u32| (u64::from(frequency) * 2 * lines as u64).div_ceil(u64::from(sample_rate)) as usize;
        let cutoff = line(bandwidth).clamp(4, lines);
        // The spectrum of a full-scale sine is as large as in 16-bit samples.
        let step = std::f64::consts::PI / lines as f64;
        let hann = (0..2 * lines).map(|n| ((0.5 - 0.5 * (step * (n as f64 + 0.5)).cos()) * 32768.0) as f32).collect();
        Resolution {
            ear: Ear::new(sample_rate, lines),
            fft: Fft::new(2 * lines),
            hann,
            table,
            bands: table[1..].partition_point(|&end| usize::from(end) < cutoff) + 1,
            cutoff,
            high_line: line(HIGH_BANDS),
        }
    }
}

/// Everything about a sample rate and bandwidth that frames share.
pub(crate) struct Tools {
    long: Resolution,
    short: Resolution,
    /// The first line temporal noise shaping covers.
    shaped_line: usize,
    /// Bands it may cover.
    shaped_bands: usize,
    enabled: AacTools,
}

impl Tools {
    pub(crate) fn new(sample_rate: u32, sampling_index: usize, bandwidth: u32, enabled: AacTools) -> Tools {
        Tools {
            long: Resolution::new(sample_rate, FRAME, SWB_OFFSET_LONG[sampling_index], bandwidth),
            short: Resolution::new(sample_rate, SHORT, SWB_OFFSET_SHORT[sampling_index], bandwidth),
            shaped_line: (SHAPED_BANDS * 2 * FRAME as u32 / sample_rate) as usize,
            shaped_bands: usize::from(TNS_MAX_BANDS_LONG[sampling_index]),
            enabled,
        }
    }
}

/// The views the ear has of a pair: left, right, their mean and half their
/// difference. A single channel is only the first.
type Views = [[f32; FRAME]; 4];

/// The power spectra of one or two channels through one complex transform:
/// the second channel rides as the imaginary part.
fn spectra(tools: &Resolution, first: &[f32], second: Option<&[f32]>, out: &mut Views, work: &mut Work) {
    let window = &tools.hann[..];
    let length = window.len();
    let (re, im) = (&mut work.re[..length], &mut work.im[..length]);
    for ((r, x), w) in re.iter_mut().zip(first).zip(window) {
        *r = x * w;
    }
    match second {
        Some(second) => {
            for ((i, x), w) in im.iter_mut().zip(second).zip(window) {
                *i = x * w;
            }
        }
        None => im.fill(0.0),
    }
    tools.fft.forward(re, im);
    let lines = length / 2;
    let [l, r, m, s] = out;
    if second.is_none() {
        for (out, (re, im)) in l[..lines].iter_mut().zip(re.iter().zip(im.iter())) {
            *out = re * re + im * im;
        }
        return;
    }
    for k in 0..lines {
        let mirror = (length - k) % length;
        let (a, b, c, d) = (re[k], im[k], re[mirror], im[mirror]);
        let (lr, li) = ((a + c) * 0.5, (b - d) * 0.5);
        let (rr, ri) = ((b + d) * 0.5, (c - a) * 0.5);
        l[k] = lr * lr + li * li;
        r[k] = rr * rr + ri * ri;
        let (mr, mi) = ((lr + rr) * 0.5, (li + ri) * 0.5);
        let (sr, si) = ((lr - rr) * 0.5, (li - ri) * 0.5);
        m[k] = mr * mr + mi * mi;
        s[k] = sr * sr + si * si;
    }
}

/// Add up, for every band of a window, one over the threshold of each line's
/// partition: the audibility of noise of one unit per line.
fn band_audibility(ear: &Ear, thresholds: &Partitions, table: &[u16], out: &mut [f32]) {
    let mut partition = 0;
    for (edge, out) in table.windows(2).zip(out) {
        let mut line = usize::from(edge[0]);
        let end = usize::from(edge[1]);
        let mut sum = 0.0;
        while line < end {
            while ear.starts[partition + 1] <= line {
                partition += 1;
            }
            let stop = ear.starts[partition + 1].min(end);
            sum += (stop - line) as f32 * ear.width[partition] / thresholds[partition];
            line = stop;
        }
        *out = sum * HANN_POWER;
    }
}

/// Width of every band of a window, in partitions.
fn band_widths(ear: &Ear, table: &[u16], out: &mut [f32]) {
    let mut lines = [0.0; MAX_PARTITIONS];
    for (out, edge) in lines.iter_mut().zip(ear.starts.windows(2)) {
        *out = HANN_POWER * (edge[1] - edge[0]) as f32;
    }
    band_audibility(ear, &lines, table, out);
}

/// What one element's channels carry from frame to frame.
pub(crate) struct Analyser {
    kind: ElementKind,
    /// Input channels of the element.
    inputs: Vec<usize>,
    finders: Vec<AttackFinder>,
    memories: [Memory; 4],
    /// Whether the frame that comes next has an attack.
    attack_ahead: bool,
    last_sequence: WindowSequence,
    last_kbd: bool,
    last_thresholds: [Partitions; 4],
    views: Box<Views>,
    /// Audibility of noise by view, window and band, for a unit of energy
    /// per line; one long window or eight short ones.
    audibility: [Vec<f32>; 4],
    /// The channels' lines.
    lines: Vec<Vec<f32>>,
    /// The same with the other window shape.
    other: Vec<Vec<f32>>,
}

impl Analyser {
    pub(crate) fn new(slot: &Slot) -> Analyser {
        let channels = slot.kind.channels();
        Analyser {
            kind: slot.kind,
            inputs: slot.outputs[..channels].to_vec(),
            finders: (0..channels).map(|_| AttackFinder::new()).collect(),
            memories: std::array::from_fn(|_| Memory::new()),
            attack_ahead: false,
            last_sequence: WindowSequence::OnlyLong,
            last_kbd: false,
            last_thresholds: [[0.0; MAX_PARTITIONS]; 4],
            views: Box::new([[0.0; FRAME]; 4]),
            audibility: std::array::from_fn(|_| vec![0.0; MAX_BANDS]),
            lines: vec![vec![0.0; FRAME]; channels],
            other: vec![vec![0.0; FRAME]; channels],
        }
    }

    /// The window sequence for a frame, from its attacks and the next
    /// frame's. Both channels of a pair switch together.
    fn sequence(&mut self, input: &[Vec<f32>], start: usize) -> WindowSequence {
        use WindowSequence::*;
        if self.kind == ElementKind::Lfe {
            return OnlyLong;
        }
        let now = self.attack_ahead;
        self.attack_ahead = false;
        for (finder, &c) in self.finders.iter_mut().zip(&self.inputs) {
            self.attack_ahead |= finder.follow(&input[c][start + FRAME + FIRST_SAMPLE..]);
        }
        match (self.last_sequence, now) {
            (_, true) | (LongStart, _) => EightShort,
            (EightShort, false) if self.attack_ahead => EightShort,
            (EightShort, false) => LongStop,
            (OnlyLong | LongStop, false) if self.attack_ahead => LongStart,
            (OnlyLong | LongStop, false) => OnlyLong,
        }
    }

    /// Analyse the frame whose 2048 samples begin at `start` of every input
    /// channel, with 1024 more after them. `price` is about what a bit will
    /// cost.
    pub(crate) fn analyse(&mut self, tools: &Tools, input: &[Vec<f32>], start: usize, price: f32, element: &mut Element, work: &mut Work) {
        let sequence = self.sequence(input, start);
        let short = sequence == WindowSequence::EightShort;
        let lfe = self.kind == ElementKind::Lfe;
        let resolution = if short { &tools.short } else { &tools.long };
        let bands = if lfe {
            resolution.bands.min(resolution.table.partition_point(|&end| end <= LFE_LINES) - 1)
        } else {
            resolution.bands
        };
        let table = &resolution.table[..=bands];
        let windows = if short { 8 } else { 1 };
        let views = if self.inputs.len() == 2 { 4 } else { 1 };
        let mut width = [0.0f32; MAX_BANDS];
        band_widths(&resolution.ear, table, &mut width);
        let width = &width[..bands];
        // How much each band looks like tones; not used with short windows.
        let mut toned = [0.0f32; MAX_BANDS];

        self.listen(tools, input, start, short, table, &mut toned, work);
        let kbd = self.transform(input, start, sequence, table, width, price, work);
        self.last_sequence = sequence;
        self.last_kbd = kbd;

        element.tns = None;
        if tools.enabled.noise_shaping && !short && !lfe {
            element.tns = tns::shape(&mut self.lines, &mut self.audibility[..views], resolution.table, bands, tools.shaped_bands, tools.shaped_line);
        }

        element.layout.groups.clear();
        element.layout.groups.push(1);
        if short {
            group_windows(&self.audibility[..views], bands, &mut element.layout.groups);
        }
        element.layout.set(sequence, kbd, table, bands);
        self.sort_lines(resolution, table, &element.layout, &mut element.channels);

        let offsets = &element.layout.offsets;
        let mut window = 0;
        for (group, &count) in element.layout.groups.iter().enumerate() {
            for band in 0..bands {
                let index = group * bands + band;
                let lines = usize::from(offsets[index])..usize::from(offsets[index + 1]);
                let mut heard = [0.0f32; 4];
                for (heard, view) in heard.iter_mut().zip(&self.audibility[..views]) {
                    let sum: f32 = (window..window + count).map(|w| view[w * bands + band]).sum();
                    *heard = sum / (windows * lines.len()) as f32;
                }
                let part = Band {
                    index,
                    lines,
                    heard,
                    partitions: width[band] * count as f32 / windows as f32,
                    tonality: toned[band],
                    windows: count,
                    high: usize::from(table[band]) >= resolution.high_line && !lfe,
                };
                match &mut element.channels[..] {
                    [left, right] => {
                        (element.mid_side[index], element.intensity[index]) = stereo::pair(left, right, &part, price, &tools.enabled);
                    }
                    channels => {
                        element.mid_side[index] = false;
                        element.intensity[index] = None;
                        stereo::single(&mut channels[0], &part, &tools.enabled);
                    }
                }
            }
            window += count;
        }
        for channel in &mut element.channels {
            channel.prepare(offsets);
        }
    }

    /// Work out the audibility of noise in every view, window and band.
    #[allow(clippy::too_many_arguments)]
    fn listen(&mut self, tools: &Tools, input: &[Vec<f32>], start: usize, short: bool, table: &[u16], toned: &mut [f32], work: &mut Work) {
        let first = &input[self.inputs[0]][start..start + 2 * FRAME];
        let second = self.inputs.get(1).map(|&c| &input[c][start..start + 2 * FRAME]);
        let views = if second.is_some() { 4 } else { 1 };
        let bands = table.len() - 1;
        let mut thresholds = [0.0f32; MAX_PARTITIONS];
        let mut tonality = [0.0f32; MAX_PARTITIONS];

        // The ear follows every frame in long windows, whatever is coded.
        let ear = &tools.long.ear;
        spectra(&tools.long, first, second, &mut self.views, work);
        for v in 0..views {
            ear.thresholds(&self.views[v], &mut self.memories[v], &mut thresholds, &mut tonality);
            for (now, last) in thresholds.iter_mut().zip(&mut self.last_thresholds[v]) {
                let own = *now;
                *now = own.min(*last * THRESHOLD_RISE).max(own * LEAST_THRESHOLD);
                *last = own;
            }
            if short {
                continue;
            }
            band_audibility(ear, &thresholds, table, &mut self.audibility[v]);
            if v < 2 {
                for (toned, edge) in toned.iter_mut().zip(table.windows(2)) {
                    let middle = usize::from(edge[0] + edge[1]) / 2;
                    let partition = ear.starts.partition_point(|&s| s <= middle) - 1;
                    *toned = toned.max(tonality[partition]);
                }
            }
        }
        if !short {
            return;
        }

        let ear = &tools.short.ear;
        let mut memories: [Memory; 4] = std::array::from_fn(|_| Memory::new());
        for w in 0..8 {
            let part = short_window_start(w)..short_window_start(w) + 2 * SHORT;
            spectra(&tools.short, &first[part.clone()], second.map(|s| &s[part]), &mut self.views, work);
            for ((view, memory), audibility) in self.views[..views].iter().zip(&mut memories).zip(&mut self.audibility) {
                ear.thresholds(view, memory, &mut thresholds, &mut tonality);
                band_audibility(ear, &thresholds, table, &mut audibility[w * bands..(w + 1) * bands]);
            }
        }
        for view in &mut self.audibility[..views] {
            for slot in (bands..8 * bands).rev() {
                view[slot] += REACHING_BACK * view[slot - bands];
            }
        }
    }

    /// Transform the channels in the window shape that takes fewer bits: KBD
    /// keeps strong tones out of far lines, the sine keeps near lines apart.
    /// Short windows are always sine-shaped, and so is the low-frequency
    /// channel, as the format wants. Says whether the shape is KBD.
    #[allow(clippy::too_many_arguments)]
    fn transform(&mut self, input: &[Vec<f32>], start: usize, sequence: WindowSequence, table: &[u16], width: &[f32], price: f32, work: &mut Work) -> bool {
        for (&c, lines) in self.inputs.iter().zip(&mut self.lines) {
            analyse(&input[c][start..], sequence, self.last_kbd, false, lines, work);
        }
        if sequence == WindowSequence::EightShort || self.kind == ElementKind::Lfe {
            return false;
        }
        let (mut sine, mut kbd) = (0.0, 0.0);
        for (i, &c) in self.inputs.iter().enumerate() {
            analyse(&input[c][start..], sequence, self.last_kbd, true, &mut self.other[i], work);
            sine += window_information(&self.lines[i], &self.audibility[i], width, table, price);
            kbd += window_information(&self.other[i], &self.audibility[i], width, table, price);
        }
        let better = if self.last_kbd { kbd < sine * (1.0 + KEEP_SHAPE) } else { kbd < sine * (1.0 - KEEP_SHAPE) };
        if better {
            std::mem::swap(&mut self.lines, &mut self.other);
        }
        better
    }

    /// Sort the lines by group and band, and cut what lies above the
    /// bandwidth.
    fn sort_lines(&self, resolution: &Resolution, table: &[u16], layout: &Layout, channels: &mut [Channel]) {
        let cutoff = resolution.cutoff;
        for (lines, channel) in self.lines.iter().zip(channels) {
            let mut values = &mut channel.values[..];
            let mut first_window = 0;
            for &windows in &layout.groups {
                for edge in table.windows(2) {
                    let (start, end) = (usize::from(edge[0]), usize::from(edge[1]));
                    let kept = cutoff.clamp(start, end) - start;
                    for w in first_window..first_window + windows {
                        let (target, rest) = values.split_at_mut(end - start);
                        target[..kept].copy_from_slice(&lines[w * SHORT + start..][..kept]);
                        target[kept..].fill(0.0);
                        values = rest;
                    }
                }
                first_window += windows;
            }
        }
    }
}

/// The information in one long window at `price` per bit.
fn window_information(lines: &[f32], audibility: &[f32], width: &[f32], table: &[u16], price: f32) -> f32 {
    let bands = table.windows(2).zip(audibility.iter().zip(width));
    bands
        .map(|(edge, (audibility, width))| {
            let values = &lines[usize::from(edge[0])..usize::from(edge[1])];
            information(values, audibility / worthwhile(price, values.len() as f32, *width))
        })
        .sum()
}

/// Put neighbouring short windows that hide noise alike into one group.
/// `groups` comes with one window.
fn group_windows(audibility: &[Vec<f32>], bands: usize, groups: &mut Vec<usize>) {
    let mut reference = 0;
    for w in 1..8 {
        let distance: f32 = audibility
            .iter()
            .flat_map(|view| view[w * bands..(w + 1) * bands].iter().zip(&view[reference * bands..]))
            .map(|(now, before)| (log2(*now) - log2(*before)).abs())
            .sum();
        match groups.last_mut() {
            Some(last) if distance < GROUP_DISTANCE * (audibility.len() * bands) as f32 => *last += 1,
            _ => {
                groups.push(1);
                reference = w;
            }
        }
    }
}
