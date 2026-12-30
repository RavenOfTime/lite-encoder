//! Bit allocation: how loud the noise may be in each band.
//!
//! The decoder works out a mask from the exponents, with a model of the ear
//! from 1990. The encoder can only move that mask: up and down as a whole for
//! each channel, by the SNR offsets, and by whole steps of 6 dB for a few
//! groups of bands. So the search looks for the moves that bring it closest to
//! what our own ear model asks for at the price of a bit, and then for the
//! price at which the frame is full.

use super::exponents::Kind;
use super::listen::Bands;
use super::part::{tables, ByHeight, Part, Set, Twin, APART, WINDOW};
use super::BLOCKS;
use crate::avx2::{self, Kernel};
use crate::codec::ac3::allocation::{offset, Hearing, Model, Tuning, BANDS, POINTERS};
use crate::codec::ac3::header::BLOCK;
use crate::codec::sound_coding::cost::{audible, FAR};

/// `sdcycod`, `fdcycod`, `sgaincod`, `dbpbcod` and `floorcod`. With this floor,
/// the lowest, no level of noise is out of reach.
pub(super) const MODEL: [u32; 5] = [2, 1, 1, 2, 7];
/// `cplfleak` and `cplsleak`: what coupled channels share is not masked by what
/// lies below it, since each channel has something else there.
pub(super) const LEAKS: [u8; 2] = [0, 0];
/// `fgaincod`.
const FAST_GAIN: u8 = 4;
/// Values the coarse and the fine offset have together, and values of the
/// coarse one.
const OFFSETS: i32 = 1024;
const COARSE: i32 = 64;
/// Fine offsets for one coarse one, and heights of the mask.
const FINE: i32 = 16;
const HEIGHTS: i32 = 2;

/// Changes to the mask go from -4 to 4 steps of 6 dB, each of which is as much
/// as this in coarse offsets.
const STEPS: usize = 9;
const NO_STEP: usize = 4;
const STEP: i32 = 2;
/// Bits a change of the mask takes, and most changes there are for a channel.
const CHANGE_BITS: f32 = 12.0;
const MOST_CHANGES: usize = 8;

/// Offsets a search goes over at once; with all changes there are a window of
/// them.
const SPAN: usize = WINDOW - 8 * STEP as usize;

/// A change of the mask for a few bands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Change {
    pub first: u8,
    pub count: u8,
    /// Steps of 6 dB, from -4 to 4.
    pub steps: i8,
}

impl Change {
    /// `deltba`.
    pub(super) fn code(self) -> u32 {
        (if self.steps < 0 { self.steps + 4 } else { self.steps + 3 }) as u32
    }
}

/// How a part is quantized.
#[derive(Clone, Default)]
pub(super) struct Choice {
    pub fine: u32,
    pub gain: u8,
    pub changes: Vec<Change>,
    /// The steps of each band.
    steps: Vec<i8>,
}

/// What the parts of a frame are sent with.
#[derive(Clone, Default)]
pub(super) struct Allocation {
    pub coarse: u32,
    pub choices: Vec<Choice>,
}

impl Allocation {
    /// Without any offset the decoder expects no mantissas at all.
    fn is_silent(&self) -> bool {
        self.coarse == 0 && self.choices.iter().all(|choice| choice.fine == 0)
    }
}

/// Bits of the mantissas of each block.
pub(super) type BlockBits = [usize; BLOCKS];

/// Costs and bits of a part by band, for offsets around the one in question.
struct Costs {
    /// The height at offset 0 of each set's bands.
    bases: Vec<[i32; BANDS]>,
    /// The first offset they are for.
    first: Option<i32>,
    noise: Box<[ByHeight; BANDS]>,
    bits: Box<[ByHeight; BANDS]>,
    /// The two together at a price.
    cost: Box<[ByHeight; BANDS]>,
}

impl Costs {
    fn new() -> Costs {
        let table = || Box::new([[0.0; WINDOW]; BANDS]);
        Costs { bases: Vec::new(), first: None, noise: table(), bits: table(), cost: table() }
    }
}

/// Finds allocations, one frame after the other.
pub(super) struct Search {
    model: Model,
    hearing: Hearing,
    partitions: Bands,
    costs: Vec<Costs>,
    /// log2 of the last frame's price, and its coarse offset.
    pub price: f32,
    coarse: i32,
}

impl Search {
    pub(super) fn new(rate_code: u8, partitions: Bands) -> Search {
        Search {
            model: Model::new(MODEL),
            hearing: Hearing { rate_code, half_rate: false },
            partitions,
            costs: Vec::new(),
            price: 0.0,
            coarse: COARSE / 2,
        }
    }

    /// Choose how to quantize the parts of a frame. `room` are the bits for the
    /// mantissas and the changes of the masks, and `fits` says whether the
    /// frame can be built with so many bits for mantissas in each block, and so
    /// many for changes.
    pub(super) fn run(&mut self, parts: &mut [Part], room: usize, out: &mut Allocation, fits: impl Fn(&BlockBits, usize) -> bool) {
        while self.costs.len() < parts.len() {
            self.costs.push(Costs::new());
        }
        out.choices.resize_with(parts.len(), Choice::default);
        for ((part, costs), choice) in parts.iter_mut().zip(&mut self.costs).zip(&mut out.choices) {
            choice.gain = FAST_GAIN;
            let tuning = Tuning { fast_gain: choice.gain, leaks: LEAKS, ..Tuning::default() };
            let (kind, bands) = (part.kind, part.bands());
            costs.bases.clear();
            costs.first = None;
            for set in part.sets_mut() {
                let bins = kind.bins();
                set.curves.set_mask(&self.model, &tuning, self.hearing, &[], bins.start, bins.end);
                let mut bases = [0; BANDS];
                for band in bands.clone() {
                    // The mask is counted from the floor, 2048 below zero, and
                    // the offset from -960.
                    bases[band] = (set.curves.mask[band] + 2048 + 960) >> 5;
                }
                costs.bases.push(bases);
            }
        }
        // Prices with too many bits, and with too few.
        let (mut low, mut high) = (None::<(f32, f32)>, None);
        let room_ = room as f32 - ROUNDING_BITS;
        let mut bits = self.attempt(parts, out);
        for _ in 0..8 {
            if (bits - room_).abs() < TOLERANCE * room_ + 8.0 {
                break;
            }
            let here = (self.price, bits);
            if bits > room_ { low = Some(here) } else { high = Some(here) }
            self.price = match (low, high) {
                (Some((p, more)), Some((q, less))) => {
                    if q - p < 0.02 {
                        break;
                    }
                    let share = ((more - room_) / (more - less)).clamp(0.1, 0.9);
                    p + share * (q - p)
                }
                (Some((p, more)), None) => p + ((more - room_) / SLOPE / room_.max(300.0)).clamp(0.05, 4.0),
                (None, Some((q, less))) => q - ((room_ - less) / SLOPE / room_.max(300.0)).clamp(0.05, 4.0),
                (None, None) => break,
            };
            if !(LOWEST..=HIGHEST).contains(&self.price) {
                self.price = self.price.clamp(LOWEST, HIGHEST);
                self.attempt(parts, out);
                break;
            }
            bits = self.attempt(parts, out);
        }
        self.fill(parts, room, out, fits);
    }

    /// The best allocation at the current price.
    fn attempt(&mut self, parts: &[Part], out: &mut Allocation) -> f32 {
        let price = f64::from(self.price).exp2() as f32;
        let mut tries = 0;
        loop {
            let first = (self.coarse - SPAN as i32 / 2).clamp(0, COARSE - SPAN as i32);
            let mut total = [0.0f32; SPAN];
            for (part, costs) in parts.iter().zip(&mut self.costs) {
                if part.twin == Twin::Follower {
                    continue;
                }
                avx2::run(Gather { part, costs, partitions: &self.partitions, first, price });
                let mut each = [0.0f32; SPAN];
                avx2::run(BestSteps { costs, part, price, out: &mut each });
                for (total, each) in total.iter_mut().zip(each) {
                    *total += each;
                }
            }
            let mut best = 0;
            for i in 0..SPAN {
                if total[i] < total[best] {
                    best = i;
                }
            }
            self.coarse = first + best as i32;
            let at_edge = (best == 0 && first > 0) || (best == SPAN - 1 && first < COARSE - SPAN as i32);
            tries += 1;
            if at_edge && tries < 16 {
                continue;
            }
            let mut bits = 0.0;
            for (i, (part, costs)) in parts.iter().zip(&mut self.costs).enumerate() {
                if part.twin == Twin::Follower {
                    // The same offset and changes as its leader where it matters.
                    avx2::run(Gather { part, costs, partitions: &self.partitions, first, price });
                    for (cost, &same) in costs.cost.iter_mut().zip(&out.choices[i - 1].steps).take(APART) {
                        for (at, cost) in cost.iter_mut().enumerate() {
                            *cost = if at == SPAN - 1 - best + steps_place(same) { 0.0 } else { FAR };
                        }
                    }
                }
                let choice = &mut out.choices[i];
                bits += steps(part, costs, price, best, choice);
                bits += choice.changes.len() as f32 * CHANGE_BITS;
            }
            return bits;
        }
    }

    /// Move all offsets up or down together until the frame is just full.
    fn fill(&mut self, parts: &mut [Part], room: usize, out: &mut Allocation, fits: impl Fn(&BlockBits, usize) -> bool) {
        // Without any mantissas a frame can always be built, but there may be no
        // room for the changes.
        if !fits(&[0; BLOCKS], change_bits(parts, &out.choices)) {
            for choice in &mut out.choices {
                choice.changes.clear();
                choice.steps.fill(0);
            }
        }
        for (part, choice) in parts.iter_mut().zip(&out.choices) {
            let bands = part.bands();
            for set in part.sets_mut() {
                for band in bands.clone() {
                    set.curves.mask[band] += i32::from(choice.steps[band]) << 7;
                }
            }
        }
        let changes = change_bits(parts, &out.choices);
        let own = FINE * self.coarse;
        let place = |more: i32, out: &mut Allocation| {
            out.coarse = ((own + more) / FINE) as u32;
            for choice in &mut out.choices {
                choice.fine = ((own + more) % FINE) as u32;
            }
        };
        // How many bits are left over, or missing.
        let left = |more: i32, out: &mut Allocation| {
            place(more, out);
            let mantissas = self.count(parts, out);
            let left = room as i32 - (mantissas.iter().sum::<usize>() + changes) as i32;
            // A frame can also be full because one part of it is.
            if fits(&mantissas, changes) { left.max(0) } else { left.min(-1) }
        };
        // The last offset that fits and the first that does not, as far as they
        // are known.
        let (mut low, mut high) = (-own, OFFSETS - own);
        let mut more = 0;
        // Bits that a step takes, by experience until two of them are known.
        let mut per_step = room as f32 / 200.0;
        let mut last = None;
        // How far to go down at least: a frame in which one part is too full
        // does not tell how much too full it is.
        let mut back = 1;
        for tries in 0.. {
            let left = left(more, out) as f32;
            if left >= 0.0 { low = more } else { high = more }
            if high - low <= 1 || (0.0..per_step).contains(&left) {
                break;
            }
            if let Some((other, other_left)) = last {
                let slope: f32 = (other_left - left) / (more - other) as f32;
                per_step = slope.clamp(0.5 * per_step, 2.0 * per_step);
            }
            last = Some((more, left));
            // Where it would be just full.
            let mut step = (left / per_step).floor() as i32;
            if left < 0.0 {
                step = step.min(-back);
                back *= 2;
            }
            more = (more + step).clamp(low + 1, high - 1);
            // Such a frame can also lead the guesses astray.
            if tries >= MOST_GUESSES {
                more = (low + high) / 2;
            }
        }
        place(low, out);
    }

    /// The bits of the mantissas of each block.
    pub(super) fn count(&self, parts: &[Part], allocation: &Allocation) -> BlockBits {
        let mut counts = [[0usize; 16]; BLOCKS];
        let mut quantizers = [0; BLOCK];
        for (part, choice) in parts.iter().zip(&allocation.choices) {
            let bins = part.kind.bins();
            for set in part.sets() {
                self.quantizers(part, set, allocation, choice, &mut quantizers);
                let mut kinds = [0usize; 16];
                for &quantizer in &quantizers[bins.clone()] {
                    kinds[usize::from(quantizer & 15)] += 1;
                }
                for counts in &mut counts[set.run.blocks.clone()] {
                    for (count, kind) in counts.iter_mut().zip(kinds) {
                        *count += kind;
                    }
                }
            }
        }
        counts.map(|count| {
            const BITS: [usize; 16] = [0, 0, 0, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];
            let shared = 5 * count[1].div_ceil(3) + 7 * count[2].div_ceil(3) + 7 * count[4].div_ceil(2);
            shared + count.iter().zip(BITS).map(|(count, bits)| count * bits).sum::<usize>()
        })
    }

    /// The quantizer of each coefficient of a set, whose mask already has the
    /// changes in it.
    pub(super) fn quantizers(&self, part: &Part, set: &Set, allocation: &Allocation, choice: &Choice, out: &mut [u8; BLOCK]) {
        if allocation.is_silent() {
            out.fill(0);
            return;
        }
        let bins = part.kind.bins();
        let offset = offset(allocation.coarse, choice.fine);
        set.curves.quantizers(&self.model, offset, &POINTERS, &set.exponents, out, bins.start, bins.end);
    }
}

/// Bits that words which several mantissas share waste at the end of a block, in
/// all blocks.
const ROUNDING_BITS: f32 = 30.0;
/// Guesses at how far to move the offsets before the search goes on by halves.
const MOST_GUESSES: usize = 6;
/// How far the bits may be off at the price that is settled for.
const TOLERANCE: f32 = 0.12;

/// Share of the bits that one step of the price's log2 takes away.
const SLOPE: f32 = 0.25;
const LOWEST: f32 = -30.0;
const HIGHEST: f32 = 24.0;

/// Bits that say how the masks are changed.
pub(super) fn change_bits(parts: &[Part], choices: &[Choice]) -> usize {
    if choices.iter().all(|choice| choice.changes.is_empty()) {
        return 0;
    }
    // Every channel but that of the low frequencies says whether it has any.
    let asked = parts.iter().filter(|part| part.kind != Kind::Low).count();
    let own = |choice: &Choice| if choice.changes.is_empty() { 0 } else { 3 + 12 * choice.changes.len() };
    2 * asked + choices.iter().map(own).sum::<usize>()
}

/// Adds up what the sets of a part cost by the offset, band by band. The first
/// place is for the last offset of the span and four steps down.
struct Gather<'a> {
    part: &'a Part,
    costs: &'a mut Costs,
    partitions: &'a Bands,
    first: i32,
    price: f32,
}

impl Kernel for Gather<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Gather { part, costs, partitions, first, price } = self;
        let Costs { bases, first: done, noise, bits, cost } = costs;
        if *done != Some(first) {
            *done = Some(first);
            let tables = tables();
            for band in part.bands() {
                let (mut all_noise, mut all_bits): (ByHeight, ByHeight) = ([0.0; WINDOW], [0.0; WINDOW]);
                for (set, bases) in part.sets().iter().zip(bases.iter()) {
                    let lowest = bases[band] - HEIGHTS * (first + SPAN as i32 - 1 + NO_STEP as i32 * STEP);
                    set.add(tables, band, lowest, &mut all_noise, &mut all_bits);
                }
                let partitions = partitions[band] * BLOCKS as f32;
                for noise in all_noise.as_chunks_mut::<8>().0 {
                    *noise = noise.map(|noise| audible(noise, partitions));
                }
                (noise[band], bits[band]) = (all_noise, all_bits);
            }
        }
        for band in part.bands() {
            let times = if part.twin == Twin::Leader && band < APART { 2.0 } else { 1.0 };
            let tables = noise[band].as_chunks::<8>().0.iter().zip(bits[band].as_chunks::<8>().0);
            for (out, (noise, bits)) in cost[band].as_chunks_mut::<8>().0.iter_mut().zip(tables) {
                *out = std::array::from_fn(|i| times * (noise[i] + price * bits[i]));
            }
        }
    }
}

/// The places of a band for a number of steps, those of all offsets of the
/// span from the last to the first.
#[inline(always)]
fn places(table: &ByHeight, steps: usize) -> &[f32; SPAN] {
    table[steps * STEP as usize..].first_chunk().expect("a table is long enough for all steps")
}

/// How far into a table a number of steps from -4 to 4 is.
fn steps_place(steps: i8) -> usize {
    (i32::from(steps) + NO_STEP as i32) as usize * STEP as usize
}

#[inline(always)]
fn least_of(a: &[f32; SPAN], b: &[f32; SPAN]) -> [f32; SPAN] {
    std::array::from_fn(|i| if a[i] < b[i] { a[i] } else { b[i] })
}

/// The lowest cost of a part at every offset, with the best changes to its
/// mask.
struct BestSteps<'a> {
    costs: &'a Costs,
    part: &'a Part,
    price: f32,
    out: &'a mut [f32; SPAN],
}

impl Kernel for BestSteps<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let BestSteps { costs, part, price, out } = self;
        let change = price * CHANGE_BITS;
        let mut paths = [[FAR; SPAN]; STEPS];
        let mut least = [0.0f32; SPAN];
        let steps = if may_change(part) { 0..STEPS } else { NO_STEP..NO_STEP + 1 };
        for band in part.bands() {
            let mut begin = [0.0; SPAN];
            for (begin, least) in begin.iter_mut().zip(&least) {
                *begin = least + change;
            }
            let mut next = [FAR; SPAN];
            for steps in steps.clone() {
                let begin = if steps == NO_STEP { &least } else { &begin };
                let (begin, path, cost) = (*begin, paths[steps], *places(&costs.cost[band], steps));
                let from = least_of(&begin, &path);
                let to: [f32; SPAN] = std::array::from_fn(|i| from[i] + cost[i]);
                next = least_of(&to, &next);
                paths[steps] = to;
            }
            least = next;
        }
        // The last place is that of the lowest offset.
        for (out, least) in out.iter_mut().zip(least.iter().rev()) {
            *out = *least;
        }
    }
}

/// Only channels with full bandwidth can have their masks changed: the low
/// frequency channel has no fields for it, and decoders differ about where the
/// bands of the coupling channel begin.
fn may_change(part: &Part) -> bool {
    matches!(part.kind, Kind::Full(_))
}

/// The best changes to the mask of a part at one offset of the span. Gives the
/// bits of its mantissas.
fn steps(part: &Part, costs: &Costs, price: f32, place: usize, choice: &mut Choice) -> f32 {
    let place = SPAN - 1 - place;
    let bands = part.bands();
    let changes = may_change(part);
    let mut change = price * CHANGE_BITS;
    loop {
        // Where the best path to each band and step came from.
        let mut from = [[0u8; STEPS]; BANDS];
        let mut paths = [1e30f32; STEPS];
        let (mut least, mut best) = (0.0f32, NO_STEP);
        for band in bands.clone() {
            let (mut next, mut next_best) = (1e30f32, NO_STEP);
            for (steps, path) in paths.iter_mut().enumerate() {
                if !changes && steps != NO_STEP {
                    continue;
                }
                let other = least + if steps == NO_STEP { 0.0 } else { change };
                from[band][steps] = if *path <= other { steps as u8 } else { best as u8 };
                *path = path.min(other) + places(&costs.cost[band], steps)[place];
                if *path < next {
                    (next, next_best) = (*path, steps);
                }
            }
            (least, best) = (next, next_best);
        }
        choice.steps.clear();
        choice.steps.resize(BANDS, 0);
        let mut bits = 0.0;
        for band in bands.clone().rev() {
            choice.steps[band] = best as i8 - NO_STEP as i8;
            bits += places(&costs.bits[band], best)[place];
            best = usize::from(from[band][best]);
        }
        set_changes(&choice.steps, &mut choice.changes);
        if choice.changes.len() <= MOST_CHANGES {
            return bits;
        }
        change *= 2.0;
    }
}

/// Writes the steps of all bands as changes. An offset has five bits and a
/// length four, so far away ones need an empty change on the way, and long ones
/// two.
fn set_changes(steps: &[i8], out: &mut Vec<Change>) {
    out.clear();
    let mut end = 0;
    let mut band = 0;
    while band < steps.len() {
        if steps[band] == 0 {
            band += 1;
            continue;
        }
        let same = steps[band..].iter().take(15).take_while(|&&s| s == steps[band]).count();
        while band - end > 31 {
            end += 31;
            out.push(Change { first: end as u8, count: 0, steps: 1 });
        }
        out.push(Change { first: band as u8, count: same as u8, steps: steps[band] });
        band += same;
        end = band;
    }
}
