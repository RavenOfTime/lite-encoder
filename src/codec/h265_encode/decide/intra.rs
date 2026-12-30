//! Blocks predicted from the samples around them.

use super::super::angles::{Square, ROW};
use super::super::bins::{at, Bins, Contexts, Tally};
use super::super::block::{Block, Parts, Type};
use super::super::cost::Block as Samples;
use super::super::field::SHIFT;
use super::super::grid::{Cell, ACROSS, DC, DOWN, PLANAR};
use super::super::levels::{self, Kind};
use super::super::measure::hadamard;
use super::super::price::Price;
use super::super::quant::Choice;
use super::super::syntax::{self, write_luma_mode};
use super::super::transform::Transform;
use super::{with_slack, Decider, Errors, Piece, Spot};

/// How far a coefficient has to be into a step of the quantizer to be rounded
/// up, in 512ths counted from its end: a third.
const DEAD: i32 = 171;

/// The most modes that are kept to be compared by their real cost.
const MOST_KEPT: usize = 8;

/// The best modes, the best one first.
#[derive(Default)]
struct Ranking {
    entries: [(u32, u8); MOST_KEPT],
    count: usize,
    keep: usize,
    /// A bit for each mode that was looked at.
    seen: u64,
}

impl Ranking {
    fn new(keep: usize) -> Self {
        Ranking { keep: keep.clamp(1, MOST_KEPT), ..Ranking::default() }
    }

    fn add(&mut self, cost: u32, mode: u8) {
        let place = self.entries[..self.count].partition_point(|entry| entry.0 <= cost);
        if place < self.keep {
            self.entries[place..self.keep].rotate_right(1);
            self.entries[place] = (cost, mode);
            self.count = (self.count + 1).min(self.keep);
        }
    }

    fn modes(&self) -> impl Iterator<Item = u8> + '_ {
        self.entries[..self.count].iter().map(|entry| entry.1)
    }
}

/// `intra_chroma_pred_mode` with the modes they stand for, spec table 8-2. A
/// mode that luma has already would be there twice, and gives way to 34.
fn chroma_modes(luma: u8) -> [u8; 5] {
    let mut modes = [PLANAR, DOWN, ACROSS, DC, luma];
    for mode in &mut modes[..4] {
        if *mode == luma {
            *mode = 34;
        }
    }
    modes
}

impl Decider<'_> {
    /// Tries the block with one luma mode.
    pub(super) fn try_intra(&mut self, spot: Spot, limit: u32) {
        let (x, y) = spot.cell();
        let likely = self.grid.likely_modes(x, y);
        let mut block = Block::new(spot.x, spot.y, spot.log2_size, self.wanted_qp(spot));
        let price = self.sheet.prices[usize::from(block.qp)];
        block.residue.split = spot.log2_size == 6;
        if block.residue.split {
            // Its transform blocks are predicted from one another.
            let cells = spot.size() / 4;
            self.grid.fill(Cell { there: true, kind: Type::Intra, ..Cell::OUTSIDE }, x, y, cells, cells);
        }
        let keep = self.sheet.tools.luma_modes;
        let ranking = if spot.log2_size == 6 {
            // Only what suits large even areas is worth a look here.
            let mut ranking = Ranking::new(keep);
            for (i, mode) in [PLANAR, DC, likely[0]].into_iter().enumerate() {
                if ranking.seen >> mode & 1 == 0 {
                    ranking.seen |= 1 << mode;
                    ranking.add(i as u32, mode);
                }
            }
            ranking
        } else {
            self.rank(spot, &likely, &price, keep, limit)
        };
        if spot.log2_size < 6 && ranking.entries[0].0 > limit {
            return;
        }
        let contexts = self.contexts.clone();
        let mode = self.best_mode(spot, &ranking, &likely, &mut block, &price, &contexts);
        block.luma_modes = [mode; 4];
        let mut errors = [0; 3];
        (block.residue.used[0], errors[0]) = self.code_luma(spot, &block, &price, Choice::Weighed, &contexts, true);
        self.code_chroma(spot, &mut block, &mut errors, &price);
        self.consider(spot, &block, errors, &price);
    }

    /// Tries the smallest block with a luma mode for each quarter.
    pub(super) fn try_quarters(&mut self, spot: Spot) {
        let mut block = Block::new(spot.x, spot.y, spot.log2_size, self.wanted_qp(spot));
        let price = self.sheet.prices[usize::from(block.qp)];
        block.cut = Parts::Quarters;
        let mut errors = [0; 3];
        let mut contexts = self.contexts.clone();
        for (i, quarter) in spot.quarters().into_iter().enumerate() {
            let (x, y) = quarter.cell();
            let likely = self.grid.likely_modes(x, y);
            let ranking = self.rank(quarter, &likely, &price, self.sheet.tools.luma_modes, u32::MAX);
            let mode = self.best_mode(quarter, &ranking, &likely, &mut block, &price, &contexts);
            block.luma_modes[i] = mode;
            let part = Block { cut: Parts::Whole, luma_modes: [mode; 4], ..Block::new(quarter.x, quarter.y, 2, block.qp) };
            let (used, error) = self.code_luma(quarter, &part, &price, Choice::Weighed, &contexts, true);
            block.residue.used[0] |= used << i;
            errors[0] += error;
            // The next quarters are predicted from this one, in every way.
            let cell = Cell { there: true, kind: Type::Intra, mode, ..Cell::OUTSIDE };
            self.grid.fill(cell, x, y, 1, 1);
            let mut tally = Tally::new(&mut contexts);
            write_luma_mode(&mut tally, mode, &likely);
            self.write_luma(&mut tally, quarter, &part, used);
        }
        block.residue.split = true;
        self.code_chroma(spot, &mut block, &mut errors, &price);
        self.consider(spot, &block, errors, &price);
    }

    /// Predicts a block in DC mode.
    pub(super) fn predict_evenly(&mut self, spot: Spot, block: &mut Block) {
        (block.kind, block.luma_modes, block.chroma_mode, block.chroma_choice) = (Type::Intra, [DC; 4], DC, 4);
        block.residue.split = spot.log2_size == 6;
        if block.residue.split {
            let ((x, y), cells) = (spot.cell(), spot.size() / 4);
            self.grid.fill(Cell { there: true, kind: Type::Intra, ..Cell::OUTSIDE }, x, y, cells, cells);
        }
        for part in parts(spot, !block.residue.split) {
            let available = self.grid.available(part.cell(), part.size() / 4);
            for (component, shift) in SHIFT.into_iter().enumerate() {
                let place = (part.x >> shift, part.y >> shift);
                self.desk.field.predict(component, place, part.log2_size - shift as u32, DC, available);
            }
        }
    }

    /// Goes through the luma modes with rough costs: first a few from every
    /// direction, then what is beside the best one. What costs more than
    /// `limit` will not be coded.
    fn rank(&mut self, spot: Spot, likely: &[u8; 3], price: &Price, keep: usize, limit: u32) -> Ranking {
        let mut ranking = Ranking::new(keep);
        let available = self.grid.available(spot.cell(), spot.size() / 4);
        let source = self.source(0, spot.place());
        let bits = [None, Some(0), Some(1)].map(|place| {
            let mut contexts = self.contexts.clone();
            let mut tally = Tally::new(&mut contexts);
            // Any mode that is in this place, or in none.
            write_luma_mode(&mut tally, place.map_or(35, |place| likely[place]), likely);
            tally.price
        });
        let size = spot.size();
        let around = self.desk.field.surroundings(0, spot.place(), size, available);
        // For predictions that lie on their side.
        let turned = turn(source, size);
        let turned = Samples::new(turned.as_flattened(), ROW);
        let mut prediction = [[0; ROW]; ROW];
        let mut look = |ranking: &mut Ranking, mode: u8| {
            if ranking.seen >> mode & 1 != 0 {
                return;
            }
            ranking.seen |= 1 << mode;
            let source = if around.predict(mode, &mut prediction) { turned } else { source };
            let differences = hadamard(source, Samples::new(prediction.as_flattened(), ROW), size, size);
            let bits = match likely.iter().position(|&other| other == mode) {
                None => bits[0],
                Some(0) => bits[1],
                Some(_) => bits[2],
            };
            ranking.add(price.rough(differences, bits), mode);
        };
        for mode in [PLANAR, DC].into_iter().chain(*likely) {
            look(&mut ranking, mode);
        }
        if ranking.entries[0].0 > with_slack(limit, self.sheet.tools.mode_slack) {
            // Another direction is not going to make up for that.
            return ranking;
        }
        for mode in (2..=34).step_by(4) {
            look(&mut ranking, mode);
        }
        for step in [2, 1] {
            let best = ranking.modes().find(|&mode| mode > DC);
            if let Some(best) = best {
                for mode in [best - step.min(best), best + step] {
                    if (2..=34).contains(&mode) {
                        look(&mut ranking, mode);
                    }
                }
            }
        }
        ranking
    }

    /// The mode among those ranked that costs least when it is really coded,
    /// with simply rounded levels. `block` has the shape of the transform
    /// blocks.
    fn best_mode(
        &mut self,
        spot: Spot,
        ranking: &Ranking,
        likely: &[u8; 3],
        block: &mut Block,
        price: &Price,
        contexts: &Contexts,
    ) -> u8 {
        if ranking.count <= 1 {
            return ranking.entries[0].1;
        }
        let mut best = (u64::MAX, DC);
        for mode in ranking.modes() {
            let part = Block {
                cut: Parts::Whole,
                luma_modes: [mode; 4],
                ..Block { residue: block.residue, ..Block::new(spot.x, spot.y, spot.log2_size, block.qp) }
            };
            let split = spot.log2_size == 6;
            let (used, error) = self.code_luma(spot, &part, price, Choice::Plain(DEAD), contexts, split);
            let mut contexts = contexts.clone();
            let mut tally = Tally::new(&mut contexts);
            write_luma_mode(&mut tally, mode, likely);
            self.write_luma(&mut tally, spot, &part, used);
            let cost = u64::from(tally.price) + price.errors(0, error);
            if cost < best.0 {
                best = (cost, mode);
            }
        }
        best.1
    }

    /// Predicts and codes luma with the first mode of the block. Returns which
    /// transform blocks have levels, and the squared error.
    fn code_luma(
        &mut self,
        spot: Spot,
        block: &Block,
        price: &Price,
        choice: Choice,
        contexts: &Contexts,
        rebuild: bool,
    ) -> (u8, u32) {
        let (mut used, mut errors) = (0, 0);
        let whole = spot.log2_size <= 5;
        let (scan, _) = syntax::scans(block, 0);
        for (i, part) in parts(spot, whole).enumerate() {
            let available = self.grid.available(part.cell(), part.size() / 4);
            self.desk.field.predict(0, part.place(), part.log2_size, block.luma_modes[0], available);
            let piece = Piece {
                component: 0,
                place: part.place(),
                log2_size: part.log2_size,
                transform: if part.log2_size == 2 { Transform::Dst } else { Transform::Dct },
                scan,
                flag: at::CBF_LUMA + usize::from(whole && part.log2_size > 2),
            };
            let (any, error) = self.code(piece, price, choice, contexts, rebuild);
            used |= u8::from(any) << i;
            errors += error;
        }
        (used, errors)
    }

    /// What the luma levels of a block take.
    fn write_luma(&self, tally: &mut Tally, spot: Spot, block: &Block, used: u8) {
        let whole = spot.log2_size <= 5;
        let (scan, _) = syntax::scans(block, 0);
        for (i, part) in parts(spot, whole).enumerate() {
            let any = used >> i & 1;
            tally.bin(at::CBF_LUMA + usize::from(whole && part.log2_size > 2), any.into());
            if any != 0 {
                let kind = Kind { log2_size: part.log2_size, luma: true, scan };
                levels::write(tally, self.desk.trial.of(0, part.place(), part.log2_size), kind);
            }
        }
    }

    /// Picks a chroma mode and codes both components with it.
    fn code_chroma(&mut self, spot: Spot, block: &mut Block, errors: &mut Errors, price: &Price) {
        let modes = chroma_modes(block.luma_modes[0]);
        let mut ranking = Ranking::new(self.sheet.tools.chroma_modes);
        if spot.log2_size == 6 {
            ranking.add(0, 4);
        } else {
            let available = self.grid.available(spot.cell(), spot.size() / 4);
            let size = spot.size() / 2;
            let both = [1, 2].map(|component| {
                let around = self.desk.field.surroundings(component, (spot.x / 2, spot.y / 2), size, available);
                let source = self.source(component, spot.place());
                (around, source, turn(source, size))
            });
            let mut prediction = [[0; ROW]; ROW];
            for (choice, &mode) in modes.iter().enumerate() {
                let mut differences = 0;
                for (around, source, turned) in &both {
                    let is_turned = around.predict(mode, &mut prediction);
                    let source = if is_turned { Samples::new(turned.as_flattened(), ROW) } else { *source };
                    differences += hadamard(source, Samples::new(prediction.as_flattened(), ROW), size, size);
                }
                let mut contexts = self.contexts.clone();
                let mut tally = Tally::new(&mut contexts);
                syntax::write_chroma_choice(&mut tally, choice as u8);
                ranking.add(price.rough(differences, tally.price), choice as u8);
            }
        }
        let contexts = self.contexts.clone();
        let mut best = (u64::MAX, 4);
        if ranking.count > 1 {
            for choice in ranking.modes() {
                let mut trial = Block { chroma_choice: choice, chroma_mode: modes[usize::from(choice)], ..*block };
                let mut errors = [0; 3];
                self.code_both(spot, &mut trial, &mut errors, price, Choice::Plain(DEAD), &contexts, false);
                let mut contexts = contexts.clone();
                let mut tally = Tally::new(&mut contexts);
                syntax::write_chroma_choice(&mut tally, choice);
                syntax::write_chroma_only(&mut tally, &trial, &self.desk.trial);
                let cost = u64::from(tally.price) + self.cost_of(errors, price);
                if cost < best.0 {
                    best = (cost, choice);
                }
            }
        } else {
            best.1 = ranking.entries[0].1;
        }
        (block.chroma_choice, block.chroma_mode) = (best.1, modes[usize::from(best.1)]);
        self.code_both(spot, block, errors, price, Choice::Weighed, &contexts, true);
    }

    /// Predicts and codes both chroma components.
    #[allow(clippy::too_many_arguments)]
    fn code_both(
        &mut self,
        spot: Spot,
        block: &mut Block,
        errors: &mut Errors,
        price: &Price,
        choice: Choice,
        contexts: &Contexts,
        rebuild: bool,
    ) {
        let whole = spot.log2_size <= 5;
        let (_, scan) = syntax::scans(block, 0);
        for (component, sum) in errors.iter_mut().enumerate().skip(1) {
            block.residue.used[component] = 0;
            for (i, part) in parts(spot, whole).enumerate() {
                let available = self.grid.available(part.cell(), part.size() / 4);
                let log2_size = part.log2_size - 1;
                let place = (part.x / 2, part.y / 2);
                self.desk.field.predict(component, place, log2_size, block.chroma_mode, available);
                let flag = at::CBF_CHROMA + usize::from(!whole);
                let transform = Transform::Dct;
                let piece = Piece { component, place: part.place(), log2_size, transform, scan, flag };
                let (any, error) = self.code(piece, price, choice, contexts, rebuild);
                block.residue.used[component] |= u8::from(any) << i;
                *sum += error;
            }
        }
    }
}

/// A block of samples with rows and columns changed over.
fn turn(source: Samples, size: usize) -> Square {
    let mut out = [[0; ROW]; ROW];
    for (y, row) in source.samples.chunks(source.stride).take(size).enumerate() {
        for (to, &sample) in out.iter_mut().zip(&row[..size]) {
            to[y] = sample;
        }
    }
    out
}

/// The block itself, or its quarters.
fn parts(spot: Spot, whole: bool) -> impl Iterator<Item = Spot> {
    let (list, count) = if whole { ([spot; 4], 1) } else { (spot.quarters(), 4) };
    list.into_iter().take(count)
}
