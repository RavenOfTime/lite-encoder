//! Choosing the gains of a granule's bands: the global gain, the scale factors
//! that make bands finer than it, and for short windows a gain for each. The
//! choice keeps the audible noise plus the price of all bits lowest.
//!
//! What a band costs depends on its own gain and on the Huffman table that it
//! shares with its neighbours. So the search finds the best gains for the tables
//! that the granule before had, and then the best tables for the lines quantised
//! by those. Where there is no granule before, it goes round once more.

use super::huffman::{best_coding, quad_bits, region_starts, Coding, PairBits, Tally};
use super::part::{dequantised, four_thirds, slope, step, to_steps, Part, GAINS};
use crate::avx2::{self, Kernel};
use crate::codec::mp3::bands::{Layout, Layouts, LINES, MAX_BANDS};
use crate::codec::mp3::scale_factors::{LSF_COUNTS, MPEG1_LENGTHS, SCFSI_GROUPS};
use crate::codec::mp3::side_info::BlockType;
use crate::codec::mp3::spectrum::PRETAB_HIGH;
use crate::codec::sound_coding::cost::FAR;

/// Gains tried below and above the one at which the noise is about what it is
/// worth to have.
const BELOW: i32 = 2;
const ABOVE: i32 = 4;
/// Rough bits it takes for a band to have a table that it doesn't share with
/// its neighbours.
const OTHER_TABLE_BITS: u32 = 3;
/// How much more it counts to drop a band that the last granule sent, and how
/// much less not to send one that it did not send. A band that comes and goes
/// is heard as chirping.
const STAY: f32 = 2.0;

/// Global gains tried, from [`GLOBAL_BELOW`] below the coarsest of the gains
/// that are about right.
const GLOBALS: usize = 24;
const GLOBAL_BELOW: i32 = 12;
/// A window's own gain takes up to this off the global one, and a scale factor
/// and `preflag` this.
const WINDOW_REACH: usize = 56;
const FACTOR_REACH: usize = 72;
/// Gains of a window with nothing taken off for bands, and of a band.
const BASES: usize = GLOBALS + WINDOW_REACH;
const SPAN: usize = BASES + FACTOR_REACH;
/// Lengths of a scale factor: 0 to 4 bits.
const LENGTHS: usize = 5;
/// Bits a value takes more for every quarter of a power of two that its gain is
/// finer.
const BITS_PER_GAIN: f32 = 0.1875;
/// How much louder its noise is for every quarter that it is coarser.
const NOISE_PER_GAIN: f32 = 1.5422;

/// What a band costs at each of its gains.
type Costs = [f32; SPAN];
/// What a group of bands costs at each gain of its window, by the length of the
/// scale factors.
type GroupCosts = [[f32; BASES]; LENGTHS];

/// How a band's lines are coded, as far as known.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Context {
    /// In the best table for them.
    Open,
    Table(u8),
    /// In groups of four, in the first or second table.
    Quads(usize),
}

/// What a granule's part is sent with.
#[derive(Clone, Debug)]
pub(super) struct Choice {
    pub global_gain: i32,
    pub subblock_gain: [i32; 3],
    pub coarse_factors: bool,
    pub preflag: bool,
    /// `scalefac_compress`.
    pub compress: u32,
    /// Bits of the scale factors of each band.
    pub lengths: [u8; MAX_BANDS],
    pub factors: [u8; MAX_BANDS],
    /// Groups of bands that take their scale factors from the granule before.
    pub shared: [bool; 4],
    /// Bits of all scale factors.
    pub factor_bits: u32,
    /// Bands of which nothing is sent.
    empty: [bool; MAX_BANDS],
    gains: [i32; MAX_BANDS],
}

impl Choice {
    fn new() -> Choice {
        Choice {
            global_gain: 210,
            subblock_gain: [0; 3],
            coarse_factors: false,
            preflag: false,
            compress: 0,
            lengths: [0; MAX_BANDS],
            factors: [0; MAX_BANDS],
            shared: [false; 4],
            factor_bits: 0,
            empty: [true; MAX_BANDS],
            gains: [0; MAX_BANDS],
        }
    }
}

#[cfg(test)]
impl Choice {
    /// The size of a band's quantiser steps.
    pub(super) fn step(&self, band: usize) -> f32 {
        step(self.gains[band])
    }
}

/// A part as it is sent.
pub(super) struct Coded {
    pub choice: Choice,
    /// Quantised magnitudes.
    pub q: [i32; LINES],
    pub coding: Coding,
}

impl Coded {
    pub(super) fn new() -> Coded {
        Coded { choice: Choice::new(), q: [0; LINES], coding: Coding::default() }
    }

    /// `part2_3_length`.
    pub(super) fn bits(&self) -> u32 {
        self.choice.factor_bits + self.coding.bits
    }
}

/// Which bands of a channel the last granule sent.
#[derive(Clone)]
pub(super) struct Habit {
    /// What it counts for, band by band, not to send it.
    weights: [f32; MAX_BANDS],
}

impl Habit {
    pub(super) fn new() -> Habit {
        Habit { weights: [1.0; MAX_BANDS] }
    }

    /// Note which bands were sent. Short windows have other bands, so after
    /// them, and in them, nothing is known.
    pub(super) fn note(&mut self, block: BlockType, layout: &Layout, coded: &Coded) {
        self.weights.fill(1.0);
        if block != BlockType::Short {
            for (weight, band) in self.weights.iter_mut().zip(&layout.bands) {
                let sent = coded.q[band.start..band.start + band.width].iter().any(|&q| q != 0);
                *weight = if sent { STAY } else { 1.0 / STAY };
            }
        }
    }
}

/// What sending a band with one gain leads to.
#[derive(Clone, Copy)]
struct Trial {
    /// The gain, or -1 before the first.
    gain: i32,
    heard: f32,
    tally: Tally,
}

/// Trials a band remembers: a power of two, and at least as many as are made in
/// one search.
const TRIALS: usize = 16;

/// A way to divide the bands into groups whose scale factors have the same
/// length.
struct Scheme {
    preflag: bool,
    /// Bands in each group.
    counts: [usize; 4],
    /// The longest scale factors of each group.
    longest: [usize; 4],
    /// The row of `LSF_COUNTS`, or `None` for MPEG-1.
    row: Option<u32>,
}

impl Scheme {
    /// The group a band is in.
    #[inline(always)]
    fn group_of(&self, band: usize) -> usize {
        let mut end = 0;
        let mut group = 0;
        for &count in &self.counts[..3] {
            end += count;
            group += usize::from(band >= end);
        }
        group
    }
}

/// The ways there are for a kind of granule.
fn schemes(lsf: bool, block: BlockType) -> Vec<Scheme> {
    let short = block == BlockType::Short;
    if !lsf {
        let long = [0, 1, 2, 3].map(|group| SCFSI_GROUPS[group + 1] - SCFSI_GROUPS[group]);
        let counts = if short { [18, 0, 18, 0] } else { long };
        return [false, true]
            .into_iter()
            .filter(|&preflag| !(preflag && short))
            .map(|preflag| Scheme { preflag, counts, longest: [4, 4, 3, 3], row: None })
            .collect();
    }
    let longest = [[4, 4, 3, 3], [4, 4, 3, 0], [3, 2, 0, 0]];
    (0..3)
        .map(|row| Scheme {
            preflag: row == 2,
            counts: LSF_COUNTS[row][usize::from(short)].map(usize::from),
            longest: longest[row],
            row: Some(row as u32),
        })
        .collect()
}

/// What the four groups cost with the best lengths for them, at every global
/// gain, given what each costs at each length.
#[inline(always)]
fn least_costs(scheme: &Scheme, costs: &[[ByGlobal; LENGTHS]; 4]) -> ByGlobal {
    if scheme.row.is_some() {
        let mut total = [0.0; GLOBALS];
        for (costs, &longest) in costs.iter().zip(&scheme.longest) {
            let mut least = costs[0];
            for costs in &costs[1..=longest] {
                lower(&mut least, costs);
            }
            raise(&mut total, &least);
        }
        return total;
    }
    let pair = |low: usize| {
        let mut sums = costs[low];
        for (sums, more) in sums.iter_mut().zip(&costs[low + 1]) {
            raise(sums, more);
        }
        sums
    };
    let (low, high) = (pair(0), pair(2));
    let mut least = [FAR; GLOBALS];
    for &[a, b] in &MPEG1_LENGTHS {
        for ((least, &a), &b) in least.iter_mut().zip(&low[usize::from(a)]).zip(&high[usize::from(b)]) {
            *least = if a + b < *least { a + b } else { *least };
        }
    }
    least
}

/// The lengths of the four groups that cost least, given what each group costs
/// at each length, and `scalefac_compress` for them.
fn best_lengths(scheme: &Scheme, costs: &[[f32; LENGTHS]; 4]) -> ([usize; 4], u32) {
    let Some(row) = scheme.row else {
        let mut best = (FAR, [0; 4], 0);
        for (compress, lengths) in MPEG1_LENGTHS.iter().enumerate() {
            let [low, high] = lengths.map(usize::from);
            let cost = costs[0][low] + costs[1][low] + costs[2][high] + costs[3][high];
            if cost < best.0 {
                best = (cost, [low, low, high, high], compress as u32);
            }
        }
        return (best.1, best.2);
    };
    let mut lengths = [0; 4];
    for ((length, costs), &longest) in lengths.iter_mut().zip(costs).zip(&scheme.longest) {
        for (l, &cost) in costs[..=longest].iter().enumerate() {
            if cost < costs[*length] {
                *length = l;
            }
        }
    }
    let [a, b, c, d] = lengths.map(|l| l as u32);
    let compress = match row {
        0 => (a * 5 + b) << 4 | c << 2 | d,
        1 => 400 + ((a * 5 + b) << 2 | c),
        _ => 500 + a * 3 + b,
    };
    (lengths, compress)
}

/// By line: the size of its band's quantiser steps, what noise counts for there,
/// and how many steps the line is, on the scale on which they are uniform.
struct Trimming {
    sizes: [f32; LINES],
    weights: [f32; LINES],
    steps: [f32; LINES],
}

/// Buffers of the search, and what is known of the part it is about.
pub(super) struct Search {
    trials: Vec<[Trial; TRIALS]>,
    /// Room to quantise a band in.
    room: Box<[i32; LINES]>,
    /// What every line has to do with when it is trimmed.
    trimming: Box<Trimming>,
    context: [Context; MAX_BANDS],
    /// Whether the context is about short windows, once there is one.
    short: Option<bool>,
    /// What it costs not to send a band.
    unsent: [f32; MAX_BANDS],
    /// Gains worth trying, by band.
    wanted: [(i32, i32); MAX_BANDS],
    costs: Box<[Costs; MAX_BANDS]>,
    /// How much louder noise is one gain further, two gains further and so on.
    rises: Vec<f32>,
    /// By window, scheme, size of the scale factors' steps, and group.
    groups: Box<[[[[GroupCosts; 4]; 2]; 3]; 3]>,
}

/// The part of a frame the search is about.
pub(super) struct Task<'a> {
    pub part: &'a Part,
    pub block: BlockType,
    pub layouts: &'a Layouts,
    pub layout: &'a Layout,
    pub lsf: bool,
    /// Cost of a bit.
    pub price: f32,
    pub habit: &'a Habit,
    /// The scale factors of the granule before, if this one may use them.
    pub before: Option<&'a [u8; MAX_BANDS]>,
}

impl Search {
    pub(super) fn new() -> Search {
        let empty = Trial { gain: -1, heard: 0.0, tally: Tally::EMPTY };
        let rise = |rise: &f32| Some((rise * NOISE_PER_GAIN).min(FAR));
        let rises = std::iter::successors(Some(NOISE_PER_GAIN), rise).take(SPAN + GAINS).collect();
        Search {
            trials: vec![[empty; TRIALS]; MAX_BANDS],
            room: Box::new([0; LINES]),
            trimming: Box::new(Trimming { sizes: [0.0; LINES], weights: [0.0; LINES], steps: [0.0; LINES] }),
            context: [Context::Open; MAX_BANDS],
            short: None,
            unsent: [0.0; MAX_BANDS],
            wanted: [(0, 0); MAX_BANDS],
            costs: Box::new([[0.0; SPAN]; MAX_BANDS]),
            rises,
            groups: Box::new([[[[[[0.0; BASES]; LENGTHS]; 4]; 2]; 3]; 3]),
        }
    }

    /// Forget the last part.
    pub(super) fn clear(&mut self) {
        for trial in self.trials.iter_mut().flatten() {
            trial.gain = -1;
        }
    }

    /// Find the best way to send a part.
    pub(super) fn choose(&mut self, task: &Task, coded: &mut Coded) {
        let bands = &task.layout.bands;
        let short = task.block == BlockType::Short;
        let known = self.short == Some(short);
        if !known {
            self.context.fill(Context::Open);
            self.short = Some(short);
        }
        let mut top = i32::MIN;
        for (i, band) in bands.iter().enumerate() {
            let part = task.part;
            self.unsent[i] = task.habit.weights[i] * part.heard(i, part.energy[i]);
            if self.unsent[i] == 0.0 || !task.price.is_finite() {
                self.unsent[i] = 0.0;
                continue;
            }
            let ideal = part.ideal_gain(i, band.width, task.price);
            self.wanted[i] = ((ideal - BELOW).max(part.finest[i]), (ideal + ABOVE).min(part.coarsest[i]));
            top = top.max(ideal);
        }
        coded.choice = Choice::new();
        if top == i32::MIN {
            coded.q.fill(0);
            coded.coding = best_coding(&coded.q, task.block, task.layouts);
            return;
        }
        for _ in usize::from(known)..2 {
            avx2::run(Gains { search: self, task, lowest: top - GLOBAL_BELOW, choice: &mut coded.choice });
            for (i, band) in bands.iter().enumerate() {
                let q = &mut coded.q[band.start..band.start + band.width];
                if coded.choice.empty[i] {
                    q.fill(0);
                } else {
                    task.part.quantise(band.start..band.start + band.width, coded.choice.gains[i], q);
                }
            }
            coded.coding = best_coding(&coded.q, task.block, task.layouts);
            self.learn(task, &coded.coding);
        }
        avx2::run(Trim { task, coded, trimming: &mut self.trimming });
        coded.coding = best_coding(&coded.q, task.block, task.layouts);
    }

    /// Take the tables of a coding for the next search.
    fn learn(&mut self, task: &Task, coding: &Coding) {
        let starts = region_starts(task.layouts, task.block, coding);
        let quads = Context::Quads(usize::from(coding.second_quads));
        for (context, band) in self.context.iter_mut().zip(&task.layout.bands) {
            *context = match coding.table_at(band.start + band.width / 2, starts) {
                Some(0) => Context::Open,
                Some(table) => Context::Table(table),
                None => quads,
            };
        }
    }

    /// What each group costs with the scale factors of the granule before; out
    /// of reach if it can't have them.
    #[inline(always)]
    fn shared_costs(&self, task: &Task, scheme: &Scheme, coarse: usize) -> [ByGlobal; 4] {
        let mut taken = [[FAR; GLOBALS]; 4];
        let Some(before) = task.before else { return taken };
        let step = 2 << coarse;
        let mut band = 0;
        for (taken, &count) in taken.iter_mut().zip(&scheme.counts) {
            taken.fill(0.0);
            for (i, &before) in before.iter().enumerate().skip(band).take(count) {
                if self.unsent[i] > 0.0 {
                    let down = step * (usize::from(before) + pretab(scheme.preflag, i) as usize);
                    raise(taken, &self.costs[i][FACTOR_REACH - down..][..GLOBALS]);
                }
            }
            band += count;
        }
        taken
    }

    /// Work out what a band costs at `span` gains from `first` on, sent or not.
    #[inline(always)]
    fn weigh(&mut self, task: &Task, band: usize, first: i32, span: usize) {
        let (finest, coarsest) = self.wanted[band];
        let lines = task.layout.bands[band];
        let unsent = self.unsent[band];
        let costs = &mut self.costs[band][..span];
        let slot = |gain: i32| (gain - first).clamp(0, span as i32) as usize;
        let (start, end) = (slot(finest), slot(coarsest + 1));
        let each = task.price * BITS_PER_GAIN * lines.width as f32;
        let mut of_finest = unsent;
        for gain in (finest..=coarsest).rev() {
            let trial = &mut self.trials[band][gain as usize % TRIALS];
            if trial.gain != gain {
                let (tally, noise) = task.part.try_gain(lines.start..lines.start + lines.width, gain, &mut self.room);
                *trial = Trial { gain, heard: task.part.heard(band, noise), tally };
            }
            let tally = &trial.tally;
            let open = || tally.fewest().min(u32::from(tally.quads[0])).min(u32::from(tally.quads[1]));
            let bits = match self.context[band] {
                Context::Open => open(),
                Context::Table(table) => tally.bits(table).unwrap_or_else(|| open() + OTHER_TABLE_BITS),
                Context::Quads(which) if tally.largest <= 1 => u32::from(tally.quads[which]),
                Context::Quads(_) => open() + OTHER_TABLE_BITS,
            };
            let spent = task.price * bits as f32;
            of_finest = trial.heard + spent;
            if gain == coarsest {
                // Coarser still: the noise goes on rising. The first slot may
                // be some steps past the coarsest gain.
                let past = (first - coarsest - 1).max(0);
                for ((i, cost), rise) in costs[end..].iter_mut().enumerate().zip(&self.rises[past as usize..]) {
                    let steps = (past + i as i32 + 1) as f32;
                    let left = spent - each * steps;
                    let total = trial.heard * rise + if left > 0.0 { left } else { 0.0 };
                    *cost = if total < unsent { total } else { unsent };
                }
            }
            if (first..first + span as i32).contains(&gain) {
                costs[(gain - first) as usize] = of_finest.min(unsent);
            }
        }
        // Finer than need be: the bits go on rising, the noise is little.
        for (i, cost) in costs[..start].iter_mut().enumerate() {
            let total = of_finest + each * (finest - first - i as i32) as f32;
            *cost = if total < unsent { total } else { unsent };
        }
        // Finer than the format can hold.
        costs[..slot(task.part.finest[band])].fill(unsent);
    }
}

/// Find the best gains, given the tables.
struct Gains<'a, 'b> {
    search: &'a mut Search,
    task: &'a Task<'b>,
    /// The first global gain to try.
    lowest: i32,
    choice: &'a mut Choice,
}

/// What a quantity comes to at every global gain.
type ByGlobal = [f32; GLOBALS];

#[inline(always)]
fn raise(to: &mut [f32], more: &[f32]) {
    by_eight(to, more, |to, more| to + more);
}

#[inline(always)]
fn lower(to: &mut [f32], other: &[f32]) {
    by_eight(to, other, |to, other| if other < to { other } else { to });
}

/// Eight at a time, for all lengths here are multiples of it. Left to itself the
/// compiler takes short ones apart into single values.
#[inline(always)]
fn by_eight(to: &mut [f32], from: &[f32], combine: impl Fn(f32, f32) -> f32) {
    for (to, from) in to.as_chunks_mut::<8>().0.iter_mut().zip(from.as_chunks::<8>().0) {
        *to = std::array::from_fn(|i| combine(to[i], from[i]));
    }
}

/// Where a scheme puts a band.
#[derive(Clone, Copy)]
struct Way {
    group: usize,
    /// The longest scale factors of the group.
    longest: usize,
    /// What `preflag` adds to the band's scale factor.
    raised: usize,
}

/// Add to the groups what a band costs with the best scale factor of every
/// length, given what it costs at each gain.
#[inline(always)]
fn gather<const SPANNED: usize, const COUNTED: usize>(costs: &Costs, ways: &[Way], groups: &mut [[[GroupCosts; 4]; 2]; 3]) {
    /// The farthest a bit of a scale factor reaches.
    const PAD: usize = 32;
    for coarse in 0..2 {
        let step = 2 << coarse;
        // The best of all scale factors of a length, and of one bit more.
        let (mut best, mut longer) = (&mut [FAR; PAD + SPAN], &mut [FAR; PAD + SPAN]);
        best[PAD..][..SPANNED].copy_from_slice(&costs[..SPANNED]);
        for length in 0..LENGTHS {
            for (way, groups) in ways.iter().zip(&mut *groups) {
                let from = best[PAD + FACTOR_REACH - step * way.raised..].first_chunk::<COUNTED>();
                let to = groups[coarse][way.group][length].first_chunk_mut::<COUNTED>();
                if let (Some(from), Some(to), true) = (from, to, length <= way.longest) {
                    raise(to, from);
                }
            }
            if length + 1 < LENGTHS {
                // Those with the new top bit set lie further down.
                let with = best[PAD - (step << length)..].first_chunk::<SPANNED>();
                let without = best[PAD..].first_chunk::<SPANNED>();
                if let (Some(with), Some(without), Some(longer)) = (with, without, longer[PAD..].first_chunk_mut::<SPANNED>()) {
                    let from = with.as_chunks::<8>().0.iter().zip(without.as_chunks::<8>().0);
                    for (longer, (with, without)) in longer.as_chunks_mut::<8>().0.iter_mut().zip(from) {
                        *longer = std::array::from_fn(|i| if with[i] < without[i] { with[i] } else { without[i] });
                    }
                }
                std::mem::swap(&mut best, &mut longer);
            }
        }
    }
}

impl Kernel for Gains<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Gains { search, task, lowest, choice } = self;
        let short = task.block == BlockType::Short;
        let windows = if short { 3 } else { 1 };
        let bands = task.layout.bands.len();
        // The last band, in every window, has no scale factor.
        let last = bands - windows;
        // Short windows can only lie below the global gain.
        let (below, bases) = if short { (WINDOW_REACH, BASES) } else { (0, GLOBALS) };
        let first = lowest - (below + FACTOR_REACH) as i32;
        let span = bases + FACTOR_REACH;
        let schemes = schemes(task.lsf, task.block);

        for groups in search.groups[..windows].iter_mut().flat_map(|w| w[..schemes.len()].iter_mut()) {
            for costs in groups.iter_mut().flatten().flatten() {
                costs[..bases].fill(0.0);
            }
        }
        for band in 0..bands {
            if search.unsent[band] == 0.0 {
                continue;
            }
            search.weigh(task, band, first, span);
            if band >= last {
                continue;
            }
            let mut ways = [Way { group: 0, longest: 0, raised: 0 }; 3];
            for (way, scheme) in ways.iter_mut().zip(&schemes) {
                let group = scheme.group_of(band);
                let raised = if short { 0 } else { pretab(scheme.preflag, band) as usize };
                *way = Way { group, longest: scheme.longest[group], raised };
            }
            let ways = &ways[..schemes.len()];
            if short {
                gather::<SPAN, BASES>(&search.costs[band], ways, &mut search.groups[band % 3]);
            } else {
                gather::<{ GLOBALS + FACTOR_REACH }, GLOBALS>(&search.costs[band], ways, &mut search.groups[0]);
            }
        }

        let mut least = FAR;
        for (s, scheme) in schemes.iter().enumerate() {
            for coarse in 0..2 {
                let taken = search.shared_costs(task, scheme, coarse);
                let mut costs = [[[0.0f32; GLOBALS]; LENGTHS]; 4];
                let mut rest = [0.0f32; GLOBALS];
                let mut downs = [[0u8; 3]; GLOBALS];
                for (window, groups) in search.groups.iter().enumerate().take(windows) {
                    let groups = &groups[s][coarse];
                    let ends = search.unsent[last + window] > 0.0;
                    let end = &search.costs[last + window][FACTOR_REACH..][..bases];
                    if !short {
                        for (costs, group) in costs.iter_mut().flatten().zip(groups.iter().flatten()) {
                            costs.copy_from_slice(&group[..GLOBALS]);
                        }
                        if ends {
                            rest.copy_from_slice(end);
                        }
                        continue;
                    }
                    // Choose the window's own gain as if all scale factors were
                    // free.
                    let mut all = [0.0f32; BASES];
                    if ends {
                        all.copy_from_slice(end);
                    }
                    for (group, &longest) in groups.iter().zip(&scheme.longest) {
                        raise(&mut all, &group[longest]);
                    }
                    for tried in 0..GLOBALS {
                        let mut down = 0;
                        for other in 1..8 {
                            if all[below + tried - 8 * other] < all[below + tried - 8 * down] {
                                down = other;
                            }
                        }
                        downs[tried][window] = down as u8;
                        let base = below + tried - 8 * down;
                        rest[tried] += if ends { end[base] } else { 0.0 };
                        for (costs, group) in costs.iter_mut().flatten().zip(groups.iter().flatten()) {
                            costs[tried] += group[base];
                        }
                    }
                }
                for (group, costs) in costs.iter_mut().enumerate() {
                    for (length, costs) in costs.iter_mut().enumerate() {
                        let bits = task.price * (scheme.counts[group] * length) as f32;
                        for cost in costs.iter_mut() {
                            *cost += bits;
                        }
                    }
                }
                let own = costs;
                // Groups may take the scale factors of the granule before.
                for (costs, taken) in costs.iter_mut().zip(&taken) {
                    for costs in costs {
                        lower(costs, taken);
                    }
                }
                let mut totals = least_costs(scheme, &costs);
                raise(&mut totals, &rest);
                for (tried, &total) in totals.iter().enumerate() {
                    let global = lowest + tried as i32;
                    if total >= least || !(0..=255).contains(&global) {
                        continue;
                    }
                    least = total;
                    let at = std::array::from_fn(|group| std::array::from_fn(|length| costs[group][length][tried]));
                    let (lengths, compress) = best_lengths(scheme, &at);
                    choice.global_gain = global;
                    choice.subblock_gain = downs[tried].map(i32::from);
                    choice.coarse_factors = coarse == 1;
                    choice.preflag = scheme.preflag;
                    choice.compress = compress;
                    choice.shared = std::array::from_fn(|group| {
                        let taken = taken[group][tried];
                        taken < FAR && taken <= own[group][lengths[group]][tried]
                    });
                    let mut band = 0;
                    for (&length, &count) in lengths.iter().zip(&scheme.counts) {
                        choice.lengths[band..band + count].fill(length as u8);
                        band += count;
                    }
                }
            }
        }

        // Work out the scale factors of the best.
        let step = if choice.coarse_factors { 4 } else { 2 };
        choice.factor_bits = 0;
        for band in 0..bands {
            let window = if short { band % 3 } else { 0 };
            let base = choice.global_gain - 8 * choice.subblock_gain[window] - step * if short { 0 } else { pretab(choice.preflag, band) };
            let sent = search.unsent[band] > 0.0;
            let costs = &search.costs[band];
            let at = |factor: i32| costs[(base - step * factor - first) as usize];
            let mut factor = 0;
            if band < last {
                let shared = !short && choice.shared[group_of(band)];
                if shared {
                    factor = task.before.map_or(0, |before| i32::from(before[band]));
                } else {
                    choice.factor_bits += u32::from(choice.lengths[band]);
                    if sent {
                        for other in 1..1 << choice.lengths[band] {
                            if at(other) < at(factor) {
                                factor = other;
                            }
                        }
                    }
                }
            }
            choice.factors[band] = factor as u8;
            choice.gains[band] = base - step * factor;
            choice.empty[band] = !sent || at(factor) >= search.unsent[band];
        }
    }
}

/// The group of `scfsi` a long band is in.
pub(super) fn group_of(band: usize) -> usize {
    SCFSI_GROUPS[1..4].partition_point(|&start| start <= band)
}

/// What `preflag` adds to the scale factor of a long band.
fn pretab(preflag: bool, band: usize) -> i32 {
    if preflag && (11..21).contains(&band) {
        PRETAB_HIGH[band - 11]
    } else {
        0
    }
}

/// Round single values the other way where the bits that saves are worth more
/// than the noise it adds, or the other way round. The tables stay.
struct Trim<'a, 'b> {
    task: &'a Task<'b>,
    coded: &'a mut Coded,
    trimming: &'a mut Trimming,
}

impl Kernel for Trim<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Trim { task, coded, trimming: Trimming { sizes, weights, steps } } = self;
        let part = task.part;
        let starts = region_starts(task.layouts, task.block, &coded.coding);
        let big = 2 * coded.coding.big_values;
        let end = big + 4 * coded.coding.quads;
        for (i, band) in task.layout.bands.iter().enumerate() {
            let lines = band.start..band.start + band.width;
            if band.start >= end {
                break;
            }
            if coded.choice.empty[i] {
                sizes[lines.clone()].fill(0.0);
                weights[lines.clone()].fill(0.0);
                steps[lines].fill(0.0);
                continue;
            }
            let gain = coded.choice.gains[i];
            let size = step(gain);
            let noise = part.noise(lines.clone(), &coded.q[lines.clone()], size);
            sizes[lines.clone()].fill(size);
            weights[lines.clone()].fill(slope(part, i, noise));
            let to_steps = to_steps(gain);
            for (steps, root) in steps[lines.clone()].iter_mut().zip(&part.roots[lines]) {
                *steps = root * to_steps;
            }
        }
        let powers = four_thirds();
        // The two values next to a line's are its size in steps, cut off, and
        // one more. What the errors of both count for:
        let near = |line: usize| {
            let (size, weight) = (sizes[line], weights[line]);
            let low = steps[line] as i32;
            let magnitude = part.magnitudes[line];
            let (below, above) = (magnitude - dequantised(powers, low) * size, magnitude - dequantised(powers, low + 1) * size);
            (low, [weight * below * below, weight * above * above])
        };
        let regions = [0, starts.0.min(big), starts.1.min(big), big];
        for (region, &table) in regions.windows(2).zip(&coded.coding.tables) {
            if table == 0 {
                continue;
            }
            let bits = PairBits::new(table);
            for line in (region[0]..region[1]).step_by(2) {
                let ((x, ex), (y, ey)) = (near(line), near(line + 1));
                let mut best = (FAR, 0, 0);
                for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (qx, qy) = (x + i as i32, y + j as i32);
                    let cost = ex[i] + ey[j] + task.price * bits.of(qx, qy) as f32;
                    if cost < best.0 {
                        best = (cost, qx, qy);
                    }
                }
                (coded.q[line], coded.q[line + 1]) = (best.1, best.2);
            }
        }
        let costs = quad_bits(coded.coding.second_quads);
        // What cutting off everything from here on would save.
        let mut saved = 0.0;
        let mut most = 0.0;
        let mut cut = end;
        for first in (big..end).step_by(4).rev() {
            let mut errors = [[0.0f32; 2]; 4];
            let mut possible = 0;
            for (i, errors) in errors.iter_mut().enumerate() {
                let line = first + i;
                let (low, near) = near(line);
                *errors = near;
                if low > 0 {
                    // Above 1 already: it stays 1, or goes.
                    let (size, weight) = (sizes[line], weights[line]);
                    let magnitude = part.magnitudes[line];
                    *errors = [0.0, size].map(|out| weight * (magnitude - out) * (magnitude - out));
                }
                if steps[line] > 0.4 {
                    possible |= 8 >> i;
                }
            }
            let nothing: f32 = errors.iter().map(|e| e[0]).sum();
            let mut best = (FAR, 0);
            for ones in 0..16usize {
                if ones & !possible != 0 {
                    continue;
                }
                let noise: f32 = errors.iter().enumerate().map(|(i, e)| e[ones >> (3 - i) & 1]).sum();
                let cost = noise + task.price * f32::from(costs[ones]);
                if cost < best.0 {
                    best = (cost, ones);
                }
            }
            for i in 0..4 {
                coded.q[first + i] = (best.1 >> (3 - i) & 1) as i32;
            }
            saved += best.0 - nothing;
            if saved > most {
                most = saved;
                cut = first;
            }
        }
        coded.q[cut..end].fill(0);
    }
}
