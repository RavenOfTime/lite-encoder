//! A pair or a single channel on its way from samples to what is sent: how
//! large the steps of its residue should be, and what errors in it cost.
//!
//! The price of a bit is given. Where noise is audible, a line is worth as many
//! bits as it takes until one more would take away less than its price. That
//! gives the noise worth leaving in each partition of the ear, and with it the
//! step whose rounding makes as much.

use super::floor::{Drawer, Floor, Wanted};
use super::listen::{Listener, Tools};
use super::residue::{Coder, Lines, Sent, LARGEST};
use super::transform::Analysis;
use crate::avx2::{self, Kernel};
use crate::codec::sound_coding::cost::worthwhile;
use crate::codec::sound_coding::ear::{Partitions, MAX_PARTITIONS};

/// The noise in a line by the square of the step. For values spread evenly it
/// would be a twelfth.
const NOISE_OF_STEP: f32 = 1.0 / 12.0;
/// How much more an error costs than the price of a bit says. A little more
/// than 1 makes up for all the lines that are 0 and leave more noise than
/// planned.
const ERRORS_COUNT: f32 = 1.2;
/// How much more audible noise is in a single channel than one view of it says:
/// a pair is judged in several views at once.
const SINGLE_CHANNEL: f32 = 1.5;
/// How much more audible noise in the difference of a pair may be than in the
/// other views. If there is hardly any difference to hear it is 0 anyway.
const DIFFERENCE: f32 = 8.0;
/// The largest value a line should get. The floor need not be drawn quite as it
/// is wanted, so this is well below the largest there is.
const LARGEST_WANTED: f32 = 1000.0;
/// How strongly a line's number of bits depends on the step: the share of
/// `log2(1 + ACTIVE x^2) / 2` that grows with `x`, its value in steps.
const ACTIVE: f32 = 6.0;

/// What a channel's floor should be like, by partition.
#[derive(Clone)]
struct Target {
    step: Partitions,
    active: Partitions,
    /// What one unit of energy of an error costs, in bits.
    weight: Partitions,
}

pub(super) struct Track {
    /// One or two channels, by their numbers in the stream.
    pub channels: Vec<usize>,
    /// Which coder sends it.
    pub coder: usize,
    listener: Listener,
    spectra: [Vec<f32>; 2],
    targets: [Box<Target>; 2],
    /// Costs of the product of the errors in both channels.
    product: Partitions,
    steps: [Vec<f32>; 2],
    lines: Lines,
    /// The floors of the channels, if there is anything to send.
    pub floors: Option<[Floor; 2]>,
    pub sent: Sent,
}

/// What a block of all tracks has in common.
pub(super) struct Block<'a> {
    pub long: bool,
    /// Whether the slopes of its window are long.
    pub slopes: [bool; 2],
    /// Its middle in the sound, and in the samples that are there.
    pub middle: i64,
    pub at: usize,
    /// How many lines it has.
    pub lines: usize,
    /// The price of a bit.
    pub price: f32,
    pub tools: &'a Tools,
    pub drawer: Drawer<'a>,
}

impl Track {
    pub(super) fn new(channels: Vec<usize>, coder: usize) -> Track {
        let target = Target { step: [1.0; MAX_PARTITIONS], active: [0.0; MAX_PARTITIONS], weight: [0.0; MAX_PARTITIONS] };
        Track {
            channels,
            coder,
            listener: Listener::new(),
            spectra: [Vec::new(), Vec::new()],
            targets: [Box::new(target.clone()), Box::new(target)],
            product: [0.0; MAX_PARTITIONS],
            steps: [Vec::new(), Vec::new()],
            lines: Lines::default(),
            floors: None,
            sent: Sent::default(),
        }
    }

    /// Decide what to send of a block.
    pub(super) fn prepare(&mut self, input: &[Vec<f32>], block: &Block, analysis: &mut Analysis, coder: &Coder) {
        let count = self.channels.len();
        for (&c, spectrum) in self.channels.iter().zip(&mut self.spectra) {
            spectrum.resize(block.lines, 0.0);
            analysis.run(&input[c][block.at - block.lines..block.at + block.lines], block.long, block.slopes, spectrum);
        }
        let samples: [&[f32]; 2] = [0, 1].map(|i| self.channels.get(i).map_or(&[][..], |&c| &input[c]));
        self.listener.listen(block.tools, &samples[..count], block.at, block.middle, block.long);
        self.aim(block);
        let empty = Floor::default();
        let mut floors = [empty.clone(), empty];
        for (((floor, target), steps), _) in floors.iter_mut().zip(&self.targets).zip(&mut self.steps).zip(&self.channels) {
            *floor = block.drawer.draw(&Wanted { starts: block.tools.starts(block.long), steps: &target.step, active: &target.active });
            steps.resize(block.lines, 0.0);
            block.drawer.render(floor, steps);
        }
        self.divide(block);
        coder.choose(&self.lines, block.long, &mut self.sent);
        self.floors = self.sent.values.iter().any(|&value| value != 0).then_some(floors);
    }

    /// Work out the best steps and what errors cost.
    fn aim(&mut self, block: &Block) {
        let audibility = &self.listener.audibility;
        let widths = block.tools.widths(block.long);
        let mut own = [[0.0; MAX_PARTITIONS]; 2];
        let paired = self.channels.len() == 2;
        for p in 0..widths.len() {
            if paired {
                // Noise in one channel is also in the mean and in half the
                // difference, at a quarter of its power. If both have the same
                // errors all of it is in the mean, and if they have opposite
                // ones in the difference.
                let [l, r, m, s] = std::array::from_fn(|view| audibility[view][p]);
                let s = s.min(DIFFERENCE * l.max(r).max(m));
                (own[0][p], own[1][p]) = (l + 0.25 * (m + s), r + 0.25 * (m + s));
                self.product[p] = 0.5 * (m - s);
            } else {
                own[0][p] = SINGLE_CHANNEL * audibility[0][p];
            }
        }
        let starts = block.tools.starts(block.long);
        for (((own, target), spectrum), _) in own.iter().zip(&mut self.targets).zip(&self.spectra).zip(&self.channels) {
            avx2::run(Aim { own, spectrum, starts, widths, price: block.price, target });
        }
        if paired {
            // The same factor as for the errors themselves, between those of the
            // two channels.
            let [one, two] = &self.targets;
            for (p, product) in self.product.iter_mut().enumerate().take(widths.len()) {
                *product *= (one.weight[p] / own[0][p] * (two.weight[p] / own[1][p])).sqrt();
            }
        }
    }

    /// Bring the spectra into the form in which the residue is chosen.
    fn divide(&mut self, block: &Block) {
        let starts = block.tools.starts(block.long);
        let count = self.channels.len();
        let all = &mut self.lines;
        all.values.resize(count * block.lines, 0.0);
        all.weights.resize(count * block.lines, 0.0);
        all.cross.resize(count * block.lines / 2, 0.0);
        if count == 2 {
            avx2::run(Divide::<2> {
                spectra: [&self.spectra[0], &self.spectra[1]],
                steps: [&self.steps[0], &self.steps[1]],
                weights: [&self.targets[0].weight, &self.targets[1].weight],
                starts,
                lines: all,
            });
            for (p, edge) in starts.windows(2).enumerate() {
                let steps = self.steps[0][edge[0]..edge[1]].iter().zip(&self.steps[1][edge[0]..edge[1]]);
                for (cross, (one, two)) in all.cross[edge[0]..edge[1]].iter_mut().zip(steps) {
                    *cross = self.product[p] * one * two;
                }
            }
        } else {
            avx2::run(Divide::<1> { spectra: [&self.spectra[0]], steps: [&self.steps[0]], weights: [&self.targets[0].weight], starts, lines: all });
            all.cross.fill(0.0);
        }
    }
}

struct Aim<'a> {
    /// How audible noise is in each partition for one unit of energy.
    own: &'a Partitions,
    spectrum: &'a [f32],
    starts: &'a [usize],
    widths: &'a [f32],
    price: f32,
    target: &'a mut Target,
}

impl Kernel for Aim<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Aim { own, spectrum, starts, widths, price, target } = self;
        for (p, (edge, &width)) in starts.windows(2).zip(widths).enumerate() {
            let lines = &spectrum[edge[0]..edge[1]];
            let count = lines.len() as f32;
            let noise = worthwhile(price, count, width);
            let largest = lines.iter().fold(0.0f32, |largest, x| if x.abs() > largest { x.abs() } else { largest });
            let step = (noise / (own[p] * count) / NOISE_OF_STEP).sqrt().max(largest / LARGEST_WANTED);
            let scale = ACTIVE / (step * step);
            let mut active = 0.0;
            for x in lines {
                let energy = x * x * scale;
                active += energy / (1.0 + energy);
            }
            target.step[p] = step;
            target.active[p] = active;
            // The slope of `audible` at that noise.
            target.weight[p] = ERRORS_COUNT * 1.25 * own[p] * (noise / width).sqrt().sqrt() / price;
        }
    }
}

struct Divide<'a, const CHANNELS: usize> {
    spectra: [&'a [f32]; CHANNELS],
    steps: [&'a [f32]; CHANNELS],
    weights: [&'a Partitions; CHANNELS],
    starts: &'a [usize],
    lines: &'a mut Lines,
}

impl<const CHANNELS: usize> Kernel for Divide<'_, CHANNELS> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Divide { spectra, steps, weights, starts, lines } = self;
        for (p, edge) in starts.windows(2).enumerate() {
            let part = edge[0] * CHANNELS..edge[1] * CHANNELS;
            let values = lines.values[part.clone()].as_chunks_mut::<CHANNELS>().0;
            let costs = lines.weights[part].as_chunks_mut::<CHANNELS>().0;
            let spectra = spectra.map(|spectrum| &spectrum[edge[0]..edge[1]]);
            let steps = steps.map(|steps| &steps[edge[0]..edge[1]]);
            for (i, (values, costs)) in values.iter_mut().zip(costs).enumerate() {
                for c in 0..CHANNELS {
                    let step = steps[c][i];
                    values[c] = (spectra[c][i] / step).clamp(-LARGEST, LARGEST);
                    costs[c] = weights[c][p] * step * step;
                }
            }
        }
    }
}
