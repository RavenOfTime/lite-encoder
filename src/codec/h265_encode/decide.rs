//! Deciding how a coding tree block is coded.
//!
//! A tree is searched from the top: the block as a whole is tried in every way
//! that looks promising, then its four quarters in the same manner, and the
//! cheaper of the two stays. What counts is the squared error and the bits, see
//! [`super::price`]. The bits are those that CABAC would really take with what
//! it has learnt so far, as the same code that writes the blocks adds them up.
//!
//! While one way is tried, its samples stand in the [`Field`], as blocks to its
//! right and below will need them. The best way so far is kept aside.

mod inter;
mod intra;

use super::bins::{price_table, Contexts, Recorder, Tally, Tape, BIT};
use super::block::{Block, Levels, Parts, Type};
use super::cost::Block as Samples;
use super::field::{Field, Kept, SHIFT};
use super::grid::{Grid, DC};
use super::levels::Kind;
use super::measure;
use super::plane::{Mv, Picture};
use super::price::Price;
use super::search::{Bench, Buffer as Fine, Flat, Patience, Reach};
use super::quant::{choose, error, Choice, Room, Weigh};
use super::scan::Scan;
use super::syntax::{self, Around, Rules};
use super::transform::{backward, forward, Transform};
use super::vectors::Lists;
use super::Effort;
use self::inter::PICTURES;

/// What the encoder tries, by its effort.
#[derive(Debug, Clone, Copy)]
pub(super) struct Tools {
    /// How many luma modes of a block are compared by their real cost.
    pub(super) luma_modes: usize,
    /// How many of chroma.
    pub(super) chroma_modes: usize,
    /// How many earlier pictures one is predicted from, unless told otherwise.
    pub(super) references: usize,
    /// How many candidates for merging are compared by their real cost.
    pub(super) merges: usize,
    /// Whether they may have two parts, and whether those may be uneven.
    pub(super) halves: bool,
    pub(super) uneven_parts: bool,
    /// Whether four transform blocks are tried for an inter block.
    pub(super) splits_transforms: bool,
    pub(super) patience: Patience,
    /// By how many percent the rough cost of another way may be above that of
    /// the best motion so that it is coded to compare it: for a second
    /// candidate for merging, and for intra prediction.
    pub(super) merge_slack: u32,
    pub(super) intra_slack: u32,
    /// How many percent of what the best candidate for merging roughly costs a
    /// vector of its own may cost so that a block is coded with it.
    pub(super) own_vector: u32,
    /// Two parts are only tried if the best way so far costs this many percent
    /// of what blocks of its size cost lately that were left whole.
    pub(super) unrest: u32,
    /// By how many percent the best of the even modes and the likely ones may
    /// be above the limit for intra prediction so that others are looked at.
    pub(super) mode_slack: u32,
    /// Whether the smallest blocks are cut into four intra blocks although
    /// motion suits them better than intra prediction in one piece.
    pub(super) cuts_moved: bool,
    /// A block is not split if it costs less than this many percent of what
    /// blocks of its size cost lately that were not either.
    pub(super) content: u32,
}

impl Tools {
    pub(super) fn new(effort: Effort) -> Self {
        match effort {
            Effort::Fast => Tools {
                luma_modes: 2,
                chroma_modes: 1,
                references: 1,
                merges: 1,
                halves: false,
                uneven_parts: false,
                splits_transforms: false,
                patience: Patience { steps: 4, far: false, halves: 1, quarters: 1 },
                merge_slack: 0,
                intra_slack: 10,
                own_vector: 94,
                unrest: 0,
                mode_slack: 20,
                cuts_moved: false,
                content: 110,
            },
            Effort::Normal => Tools {
                luma_modes: 3,
                chroma_modes: 2,
                references: 2,
                merges: 2,
                halves: true,
                uneven_parts: false,
                splits_transforms: false,
                patience: Patience { steps: 8, far: false, halves: 2, quarters: 2 },
                merge_slack: 6,
                intra_slack: 10,
                own_vector: 106,
                unrest: 250,
                mode_slack: u32::MAX,
                cuts_moved: false,
                content: 100,
            },
            Effort::Slow => Tools {
                luma_modes: 6,
                chroma_modes: 5,
                references: 3,
                merges: 3,
                halves: true,
                uneven_parts: true,
                splits_transforms: true,
                patience: Patience { steps: 16, far: true, halves: 3, quarters: 3 },
                merge_slack: 25,
                intra_slack: 40,
                own_vector: 106,
                unrest: 0,
                mode_slack: u32::MAX,
                cuts_moved: true,
                content: 60,
            },
        }
    }
}

/// What is the same for all blocks of a picture.
pub(super) struct Sheet<'a> {
    pub(super) source: &'a Picture,
    pub(super) rules: Rules,
    pub(super) tools: Tools,
    /// By luma quantizer.
    pub(super) prices: &'a [Price],
    /// The quantizer of the slice.
    pub(super) qp: u8,
    /// The quantizer wanted for each 16x16 block of the picture, if blocks have
    /// their own.
    pub(super) quantizers: Option<&'a [u8]>,
    /// Whether no levels are coded at all, and everything in the largest blocks.
    pub(super) blank: bool,
    /// The pictures that blocks may come from, and where in them those of this
    /// row may begin.
    pub(super) lists: &'a Lists,
    pub(super) reaches: &'a [Vec<Reach>; 2],
    /// Size of the picture as it is coded.
    pub(super) width: usize,
    pub(super) height: usize,
}

/// The logarithm of the size of the blocks that may have a quantizer of their
/// own (`Log2MinCuQpDeltaSize`).
pub(super) const LOG2_GROUP: u32 = 4;

/// Follows the quantizer that a decoder expects, spec 8.6.1.
#[derive(Debug, Clone, Copy)]
pub(super) struct Expected {
    /// That of the last block.
    last: u8,
    /// What this group gets if nothing is said.
    usual: u8,
    /// Whether something was said.
    said: bool,
}

impl Expected {
    pub(super) fn new(qp: u8) -> Self {
        Expected { last: qp, usual: qp, said: false }
    }

    /// A group begins at this cell.
    fn begin(&mut self, grid: &Grid, x: usize, y: usize) {
        // Only blocks of the same coding tree block count.
        let left = if x > 0 { grid.cell(x as i32 - 1, y as i32).qp } else { self.last };
        let above = if y > 0 { grid.cell(x as i32, y as i32 - 1).qp } else { self.last };
        (self.usual, self.said) = ((left + above + 1) >> 1, false);
    }

    /// The quantizer that a block has which wants `qp`, once it is written. If
    /// `delta` is still there, it had no levels to go with it.
    fn settle(&mut self, qp: u8, delta: Option<i32>) -> u8 {
        self.said |= delta.is_none();
        self.last = if self.said { qp } else { self.usual };
        self.last
    }
}

/// The best way to code a block so far.
#[derive(Default)]
struct Best {
    cost: u64,
    block: Option<Block>,
    after: Option<(Contexts, Expected)>,
    levels: Levels,
    samples: Kept,
}

impl Best {
    fn forget(&mut self) {
        (self.cost, self.block, self.after) = (u64::MAX, None, None);
    }
}

/// Room for a thread to decide coding tree blocks in. Nothing in it may matter
/// to the next one, which another thread may get.
#[derive(Default)]
pub(super) struct Desk {
    pub(super) field: Field,
    /// The levels of what is being tried, and of what is decided.
    trial: Levels,
    chosen: Levels,
    pub(super) blocks: Vec<Block>,
    /// For blocks of 64, 32, 16 and 8 samples.
    best: [Best; 4],
    room: Room,
    residual: Buffer,
    coefficients: Buffer,
    scaled: Buffer,
    bench: Bench,
    second: Fine,
    /// The source as it would be without a fade.
    faded: Flat,
    /// A prediction that is needed twice.
    predicted: Kept,
    /// What the best motion of a block roughly costs.
    rough: u32,
    /// The vectors that were found for blocks of 64, 32, 16 and 8 samples in
    /// each picture.
    known: [[Mv; PICTURES]; 4],
}

/// The samples or coefficients of the largest transform block.
struct Buffer([i16; 32 * 32]);

impl Default for Buffer {
    fn default() -> Self {
        Buffer([0; 32 * 32])
    }
}

/// Decides one coding tree block.
pub(super) struct Decider<'a> {
    pub(super) sheet: &'a Sheet<'a>,
    pub(super) desk: &'a mut Desk,
    pub(super) grid: &'a mut Grid,
    /// Where the coding tree block begins in the picture.
    pub(super) left: usize,
    pub(super) top: usize,
    pub(super) contexts: Contexts,
    pub(super) expected: Expected,
    pub(super) habits: Habits,
}

/// What blocks cost lately that were left whole, by depth.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Habits {
    whole: [u64; 4],
}

impl Habits {
    fn note(&mut self, depth: usize, cost: u64) {
        let mean = &mut self.whole[depth];
        *mean = if *mean == 0 { cost } else { (*mean * 7 + cost) / 8 };
    }

    /// Whether `cost` is less than `percent` of the usual.
    fn is_content(&self, depth: usize, cost: u64, percent: u32) -> bool {
        cost < self.whole[depth] * u64::from(percent) / 100
    }
}

/// Where a block is: its place in the coding tree block, and its size.
#[derive(Debug, Clone, Copy)]
struct Spot {
    x: usize,
    y: usize,
    log2_size: u32,
}

impl Spot {
    fn size(self) -> usize {
        1 << self.log2_size
    }

    fn place(self) -> (usize, usize) {
        (self.x, self.y)
    }

    fn cell(self) -> (usize, usize) {
        (self.x / 4, self.y / 4)
    }

    fn quarters(self) -> [Spot; 4] {
        let half = self.size() / 2;
        std::array::from_fn(|i| Spot {
            x: self.x + i % 2 * half,
            y: self.y + i / 2 * half,
            log2_size: self.log2_size - 1,
        })
    }
}

/// Squared errors of each component.
type Errors = [u32; 3];

impl<'a> Decider<'a> {
    /// Decides everything and writes it to the tape. The decided samples are
    /// then in the field, the blocks in [`Desk::blocks`].
    pub(super) fn run(&mut self, tape: &mut Tape) {
        let whole = Spot { x: 0, y: 0, log2_size: self.sheet.rules.log2_tree };
        self.desk.blocks.clear();
        self.desk.known = Default::default();
        let start = (self.contexts.clone(), self.expected);
        self.tree(whole);
        let after = std::mem::replace(&mut self.contexts, start.0);
        self.expected = start.1;
        let mut next = 0;
        self.record(whole, tape, &mut next);
        debug_assert_eq!(next, self.desk.blocks.len());
        debug_assert_eq!(after, self.contexts, "the bits were counted as they are written");
        tape.end_block();
    }

    /// How much of the picture there is from the coding tree block on.
    fn extent(&self) -> (usize, usize) {
        (self.sheet.width - self.left, self.sheet.height - self.top)
    }

    fn is_inside(&self, spot: Spot) -> bool {
        let (width, height) = self.extent();
        spot.x + spot.size() <= width && spot.y + spot.size() <= height
    }

    fn begins_inside(&self, spot: Spot) -> bool {
        let (width, height) = self.extent();
        spot.x < width && spot.y < height
    }

    fn depth(&self, spot: Spot) -> usize {
        (self.sheet.rules.log2_tree - spot.log2_size) as usize
    }

    fn begin_group(&mut self, spot: Spot) {
        if self.sheet.quantizers.is_some() && spot.log2_size >= LOG2_GROUP {
            let (x, y) = spot.cell();
            self.expected.begin(self.grid, x, y);
        }
    }

    /// The quantizer that a block should have: the mean of its parts.
    fn wanted_qp(&self, spot: Spot) -> u8 {
        let Some(quantizers) = self.sheet.quantizers else { return self.sheet.qp };
        let stride = self.sheet.width.div_ceil(16);
        let (x, y) = ((self.left + spot.x) / 16, (self.top + spot.y) / 16);
        let count = (spot.size() / 16).max(1);
        let sum: usize = (0..count * count)
            .map(|i| usize::from(quantizers[(y + i / count) * stride + x + i % count]))
            .sum();
        ((sum + count * count / 2) / (count * count)) as u8
    }

    /// Writes what was decided for a part of the tree.
    fn record(&mut self, spot: Spot, tape: &mut Tape, next: &mut usize) {
        if !self.begins_inside(spot) {
            return;
        }
        self.begin_group(spot);
        let inside = self.is_inside(spot);
        let block = self.desk.blocks.get(*next).copied();
        let block = block.filter(|block| inside && u32::from(block.log2_size) == spot.log2_size);
        let (x, y) = spot.cell();
        let (deeper, skipped) = self.grid.around(x, y, self.depth(spot) as u8);
        let mut recorder = Recorder { tape, contexts: &mut self.contexts };
        if inside && spot.log2_size > 3 {
            syntax::write_split(&mut recorder, deeper, block.is_none());
        }
        let Some(block) = block else {
            for quarter in spot.quarters() {
                self.record(quarter, tape, next);
            }
            return;
        };
        *next += 1;
        let around = Around { skipped, likely: likely_modes(self.grid, &block) };
        let mut delta = delta(self.sheet, &self.expected, block.qp);
        syntax::write_block(&mut recorder, &self.sheet.rules, &block, &around, &self.desk.chosen, &mut delta);
        let qp = self.expected.settle(block.qp, delta);
        debug_assert_eq!(qp, self.grid.cell(x as i32, y as i32).qp);
    }

    /// Decides a part of the tree. Returns what it costs.
    fn tree(&mut self, spot: Spot) -> u64 {
        if !self.begins_inside(spot) {
            return 0;
        }
        self.begin_group(spot);
        if !self.is_inside(spot) {
            // It has to be split, and nobody needs to be told.
            return spot.quarters().map(|quarter| self.tree(quarter)).iter().sum();
        }
        let depth = self.depth(spot);
        if self.sheet.blank {
            self.desk.best[depth].forget();
            self.try_nothing(spot);
            self.settle(spot);
            return self.desk.best[depth].cost;
        }
        let start = (self.contexts.clone(), self.expected);
        let is_predicted = self.sheet.rules.predicted;
        self.desk.best[depth].forget();
        // Where all around is split twice more, this will be as well.
        let is_hopeless = is_predicted && spot.log2_size > 3 && self.least_depth(spot) >= depth + 2;
        let is_done = !is_hopeless && self.try_whole(spot);
        let whole = self.desk.best[depth].cost;
        // A decoder must never get much more for a block than its samples have.
        let is_usual = self.habits.is_content(depth, whole, self.sheet.tools.content) && whole < raw_price(spot);
        let is_done = is_done || is_predicted && is_usual;
        if spot.log2_size > 3 && !is_done {
            let count = self.desk.blocks.len();
            (self.contexts, self.expected) = start;
            let (x, y) = spot.cell();
            let (deeper, _) = self.grid.around(x, y, depth as u8);
            let mut tally = Tally::new(&mut self.contexts);
            syntax::write_split(&mut tally, deeper, true);
            let mut split = u64::from(tally.price);
            for quarter in spot.quarters() {
                if split < whole {
                    split += self.tree(quarter);
                }
            }
            if split < whole {
                return split;
            }
            self.desk.blocks.truncate(count);
        }
        self.settle(spot);
        self.habits.note(depth, whole);
        whole
    }

    /// The least depth of the blocks to the left and above, or 0 if one is
    /// missing.
    fn least_depth(&self, spot: Spot) -> usize {
        let (x, y) = spot.cell();
        let (x, y) = (x as i32, y as i32);
        let count = spot.size() as i32 / 4;
        let cells = (0..count).flat_map(|i| [(x - 1, y + i), (x + i, y - 1)]);
        cells.map(|(x, y)| self.grid.cell(x, y)).map(|cell| if cell.there { cell.depth.into() } else { 0 }).min().unwrap_or(0)
    }

    /// Makes the best way to code a block as a whole the one that is taken.
    fn settle(&mut self, spot: Spot) {
        let depth = self.depth(spot);
        let Desk { field, chosen, blocks, best, .. } = &mut *self.desk;
        let best = &mut best[depth];
        let (Some(block), Some((contexts, expected))) = (best.block, best.after.take()) else {
            unreachable!("there is always one way");
        };
        field.restore(&best.samples, spot.place(), spot.size());
        chosen.copy_block(&best.levels, &block);
        blocks.push(block);
        (self.contexts, self.expected) = (contexts, expected);
        self.grid.enter(&block, depth as u8, self.expected.last);
    }

    /// Tries a block as a whole in all ways there are. The best one is then in
    /// [`Desk::best`]. Returns whether it is so good that its quarters are not
    /// worth a look.
    fn try_whole(&mut self, spot: Spot) -> bool {
        if self.sheet.rules.predicted {
            if self.try_inter(spot) {
                return true;
            }
            // What moved well has nothing left to code.
            if self.best_block(spot).is_some_and(|best| spot.log2_size == 6 || best.residue.is_empty()) {
                return false;
            }
        }
        let Tools { intra_slack, cuts_moved, .. } = self.sheet.tools;
        let is_predicted = self.sheet.rules.predicted;
        let limit = if is_predicted { with_slack(self.desk.rough, intra_slack) } else { u32::MAX };
        self.try_intra(spot, limit);
        let suits = |best: &Block| !is_predicted || cuts_moved || best.kind == Type::Intra;
        if spot.log2_size == 3 && self.best_block(spot).is_none_or(suits) {
            self.try_quarters(spot);
        }
        if spot.log2_size == 3 && self.desk.best[self.depth(spot)].cost > raw_price(spot) {
            self.try_raw(spot);
        }
        false
    }

    /// Codes the samples as they are.
    fn try_raw(&mut self, spot: Spot) {
        let mut block = Block::new(spot.x, spot.y, spot.log2_size, self.wanted_qp(spot));
        let price = self.sheet.prices[usize::from(block.qp)];
        // What neighbours take it to be.
        (block.raw, block.luma_modes, block.residue.used) = (true, [DC; 4], [1; 3]);
        for (component, shift) in SHIFT.into_iter().enumerate() {
            let source = self.source(component, spot.place());
            let (x, y) = (spot.x >> shift, spot.y >> shift);
            let log2_size = spot.log2_size - shift as u32;
            let Desk { field, trial, .. } = &mut *self.desk;
            let levels = trial.of_mut(component, spot.place(), log2_size);
            let (field, stride) = field.block_mut(component, x, y);
            for (y, levels) in levels.chunks_exact_mut(1 << log2_size).enumerate() {
                let row = &source.samples[y * source.stride..][..levels.len()];
                field[y * stride..][..levels.len()].copy_from_slice(row);
                for (level, &sample) in levels.iter_mut().zip(row) {
                    *level = sample.into();
                }
            }
        }
        self.consider(spot, &block, [0; 3], &price);
    }

    /// Predicts the block in the simplest way there is, and leaves it at that.
    fn try_nothing(&mut self, spot: Spot) {
        let mut block = Block::new(spot.x, spot.y, spot.log2_size, self.wanted_qp(spot));
        let price = self.sheet.prices[usize::from(block.qp)];
        if self.sheet.rules.predicted {
            self.stand_still(spot, &mut block);
        } else {
            self.predict_evenly(spot, &mut block);
        }
        self.consider(spot, &block, [0; 3], &price);
    }

    /// The samples to code, from a place of luma in the coding tree block on.
    #[inline(always)]
    fn source(&self, component: usize, (x, y): (usize, usize)) -> Samples<'a> {
        let plane = match component {
            0 => &self.sheet.source.luma,
            _ => &self.sheet.source.chroma[component - 1],
        };
        let shift = SHIFT[component];
        plane.block(((self.left + x) >> shift) as i32, ((self.top + y) >> shift) as i32)
    }

    /// The prediction, or what was made of it.
    #[inline(always)]
    fn field(&self, component: usize, (x, y): (usize, usize)) -> Samples<'_> {
        self.desk.field.block(component, x >> SHIFT[component], y >> SHIFT[component])
    }

    /// Codes the difference between the source and the prediction that is in
    /// the field. The levels go to [`Desk::trial`]. Returns whether there are
    /// any, and the squared error that is left. The field has the samples as a
    /// decoder will have them if `rebuild` says so.
    fn code(&mut self, piece: Piece, price: &Price, choice: Choice, contexts: &Contexts, rebuild: bool) -> (bool, u32) {
        let Piece { component, place, log2_size, transform, scan, flag } = piece;
        let (size, count) = (1 << log2_size, 1 << (2 * log2_size));
        let source = self.source(component, place);
        let Desk { field, trial, room, residual, coefficients, scaled, .. } = &mut *self.desk;
        let shift = SHIFT[component];
        let here = (place.0 >> shift, place.1 >> shift);
        let [residual, coefficients, scaled] = [residual, coefficients, scaled].map(|buffer| &mut buffer.0[..count]);
        measure::residual(source, field.block(component, here.0, here.1), size, residual);
        forward(transform, log2_size, residual, coefficients);
        let kind = Kind { log2_size, luma: component == 0, scan };
        let quantizer = price.quantizer(component);
        let levels = trial.of_mut(component, place, log2_size);
        let flags = [0, 1].map(|value| contexts.price(price_table(), flag, value));
        let weigh = Weigh { contexts, lambda: price.lambda_of(component), flags };
        if !choose(room, coefficients, levels, kind, quantizer, choice, weigh) {
            return (false, measure::squares(source, field.block(component, here.0, here.1), size, size));
        }
        let extent = quantizer.scale(log2_size, levels, scaled);
        if !rebuild {
            return (true, error(log2_size, coefficients, scaled));
        }
        backward(transform, log2_size, scaled, extent);
        field.add(component, here, log2_size, scaled);
        (true, measure::squares(source, field.block(component, here.0, here.1), size, size))
    }

    /// Compares what is in the field and in [`Desk::trial`] with the best way
    /// so far, and keeps it if it is better.
    fn consider(&mut self, spot: Spot, block: &Block, errors: Errors, price: &Price) {
        let depth = self.depth(spot);
        let (x, y) = spot.cell();
        let (deeper, skipped) = self.grid.around(x, y, depth as u8);
        let (mut contexts, mut expected) = (self.contexts.clone(), self.expected);
        let mut tally = Tally::new(&mut contexts);
        if spot.log2_size > 3 {
            syntax::write_split(&mut tally, deeper, false);
        }
        let around = Around { skipped, likely: likely_modes(self.grid, block) };
        let mut delta = delta(self.sheet, &expected, block.qp);
        syntax::write_block(&mut tally, &self.sheet.rules, block, &around, &self.desk.trial, &mut delta);
        let cost = u64::from(tally.price) + self.cost_of(errors, price);
        let Desk { field, trial, best, .. } = &mut *self.desk;
        let best = &mut best[depth];
        if cost < best.cost {
            expected.settle(block.qp, delta);
            field.save(&mut best.samples, spot.place(), spot.size());
            // What was there is of no use to anyone.
            std::mem::swap(&mut best.levels, trial);
            (best.cost, best.block, best.after) = (cost, Some(*block), Some((contexts, expected)));
        }
    }

    fn cost_of(&self, errors: Errors, price: &Price) -> u64 {
        errors.into_iter().enumerate().map(|(component, squares)| price.errors(component, squares)).sum()
    }
}

/// A transform block.
#[derive(Debug, Clone, Copy)]
struct Piece {
    component: usize,
    /// Its place in the coding tree block, in luma samples.
    place: (usize, usize),
    /// Its size in samples of the component.
    log2_size: u32,
    transform: Transform,
    scan: Scan,
    /// The context of the flag that says whether it has levels.
    flag: usize,
}

/// What the samples of a block cost as they are.
fn raw_price(spot: Spot) -> u64 {
    (12 * u64::from(BIT)) << (2 * spot.log2_size)
}

/// So many percent of a cost.
fn share(cost: u32, percent: u32) -> u32 {
    (u64::from(cost) * u64::from(percent) / 100).min(u32::MAX.into()) as u32
}

/// A cost and so many percent more.
fn with_slack(cost: u32, percent: u32) -> u32 {
    cost.saturating_add(share(cost, percent))
}

/// What to say about the quantizer of a block, if anything can be said.
fn delta(sheet: &Sheet, expected: &Expected, qp: u8) -> Option<i32> {
    (sheet.quantizers.is_some() && !expected.said).then(|| i32::from(qp) - i32::from(expected.usual))
}

/// The likely modes for each part of an intra block, whose own modes are in the
/// grid.
fn likely_modes(grid: &Grid, block: &Block) -> [[u8; 3]; 4] {
    let (x, y) = (usize::from(block.x) / 4, usize::from(block.y) / 4);
    match block.cut {
        Parts::Quarters => std::array::from_fn(|i| grid.likely_modes(x + i % 2, y + i / 2)),
        _ if block.kind == Type::Intra => [grid.likely_modes(x, y); 4],
        _ => [[0; 3]; 4],
    }
}
