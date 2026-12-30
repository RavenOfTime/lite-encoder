//! Blocks that come from other pictures.

use super::super::bins::{at, BIT};
use super::super::block::{Area, Block, Coded, Motion, Part, Parts, Residue, Type, NO_PICTURE};
use super::super::cost::Block as Samples;
use super::super::fade::Weight;
use super::super::field::SHIFT;
use super::super::grid::Cell;
use super::super::interp::{before, between, mean, round, round_weighed, Fine, Halves, ROW};
use super::super::measure::{hadamard, squares};
use super::super::plane::Mv;
use super::super::price::Price;
use super::super::quant::Choice;
use super::super::scan::Scan;
use super::super::search::{less, nearest_guess, Bench, Buffer, Found, Hunt, Patience};
use super::super::transform::Transform;
use super::super::vectors::{Lists, Site, CANDIDATES};
use super::{share, with_slack, Decider, Desk, Errors, Piece, Spot};

/// Parts of a block and what they roughly cost.
#[derive(Clone, Copy)]
struct Plan {
    cost: u32,
    cut: Parts,
    parts: [Part; 2],
}

impl Plan {
    const NONE: Plan = Plan { cost: u32::MAX, cut: Parts::Whole, parts: [Part::NONE; 2] };
}

/// What the searches for a whole block came to.
#[derive(Clone, Copy)]
struct Traces {
    /// For each list the picture that suits best, by its place.
    places: [i8; 2],
    vectors: [Mv; 2],
}

/// How many pictures one can come from, whatever list they are in.
pub(super) const PICTURES: usize = 8;

impl Decider<'_> {
    /// Tries the block with motion. Returns whether that went so well that
    /// nothing else has to be tried.
    pub(super) fn try_inter(&mut self, spot: Spot) -> bool {
        let tools = self.sheet.tools;
        let mut block = Block::new(spot.x, spot.y, spot.log2_size, self.wanted_qp(spot));
        let price = self.sheet.prices[usize::from(block.qp)];
        let whole = Area { x: spot.x, y: spot.y, width: spot.size(), height: spot.size() };

        // As its neighbours move.
        let merged = self.site(whole, Parts::Whole, false, whole).merged();
        let mut costs = [(u32::MAX, 0); CANDIDATES];
        for (i, motion) in merged.iter().enumerate() {
            if merged[..i].contains(motion) || !self.allows(whole, motion) {
                continue;
            }
            let differences = self.differences(whole, motion);
            costs[i] = (price.rough(differences, candidate_bits(i)), i);
        }
        costs.sort_unstable();
        let mut is_still = false;
        for (rank, &(cost, i)) in costs[..tools.merges].iter().enumerate() {
            if cost == u32::MAX || rank > 0 && cost > with_slack(costs[0].0, tools.merge_slack) {
                break;
            }
            block.parts[0] = Part { motion: merged[i], coded: Coded::Merged(i as u8) };
            let has_levels = self.try_parts(spot, block, &price);
            if rank == 0 && !has_levels {
                is_still = true;
                break;
            }
        }
        if is_still {
            return true;
        }

        // By itself.
        let (plan, traces) = self.plan_whole(spot, whole, &merged, &price);
        let least = plan.cost.min(costs[0].0);
        self.desk.rough = least;
        // The same motion takes less as that of a neighbour.
        let is_new = !merged.contains(&plan.parts[0].motion);
        if is_new && plan.cost < u32::MAX && plan.cost <= share(costs[0].0, tools.own_vector) {
            (block.cut, block.parts) = (plan.cut, plan.parts);
            self.try_parts(spot, block, &price);
        }

        // In two parts, if there is something left to gain.
        let is_empty = self.best_block(spot).is_some_and(|best| best.residue.is_empty());
        let depth = self.depth(spot);
        let is_done = is_empty || self.habits.is_content(depth, self.desk.best[depth].cost, tools.unrest);
        if tools.halves && !is_done && spot.log2_size < 6 {
            let mut best = Plan { cost: least, ..Plan::NONE };
            for cut in [Parts::Rows, Parts::Columns] {
                let plan = self.plan_parts(whole, cut, &traces, &price, best.cost);
                if plan.cost < best.cost {
                    best = plan;
                }
            }
            if tools.uneven_parts && spot.log2_size > 3 && best.cut != Parts::Whole {
                let cuts = match best.cut {
                    Parts::Rows => [Parts::Upper, Parts::Lower],
                    _ => [Parts::Left, Parts::Right],
                };
                for cut in cuts {
                    let plan = self.plan_parts(whole, cut, &traces, &price, best.cost);
                    if plan.cost < best.cost {
                        best = plan;
                    }
                }
            }
            if best.cut != Parts::Whole {
                (block.cut, block.parts) = (best.cut, best.parts);
                self.try_parts(spot, block, &price);
            }
        }
        false
    }

    /// Predicts a block from the same place in other pictures, as it is.
    pub(super) fn stand_still(&mut self, spot: Spot, block: &mut Block) {
        let whole = Area { x: spot.x, y: spot.y, width: spot.size(), height: spot.size() };
        let merged = self.site(whole, Parts::Whole, false, whole).merged();
        let is_still = |motion: &Motion| (0..2).all(|list| motion.pictures[list] < 0 || motion.vectors[list] == Mv::ZERO);
        block.parts[0] = match merged.iter().position(is_still) {
            Some(i) => Part { motion: merged[i], coded: Coded::Merged(i as u8) },
            None => {
                let mut motion = Motion::NONE;
                (motion.pictures[0], motion.vectors[0]) = (0, Mv::ZERO);
                self.given(whole, Parts::Whole, false, motion)
            }
        };
        let is_merged = matches!(block.parts[0].coded, Coded::Merged(_));
        block.kind = if is_merged { Type::Skip } else { Type::Inter };
        self.predict_parts(spot, block);
    }

    /// The best block so far.
    pub(super) fn best_block(&self, spot: Spot) -> Option<&Block> {
        self.desk.best[self.depth(spot)].block.as_ref()
    }

    fn site(&self, block: Area, cut: Parts, second: bool, area: Area) -> Site<'_> {
        Site {
            grid: self.grid,
            lists: self.sheet.lists,
            corner: (self.left, self.top),
            size: (self.sheet.width, self.sheet.height),
            log2_tree: self.sheet.rules.log2_tree,
            block,
            cut,
            second,
            area,
        }
    }

    fn place(&self, area: Area) -> (i32, i32) {
        ((self.left + area.x) as i32, (self.top + area.y) as i32)
    }

    fn allows(&self, area: Area, motion: &Motion) -> bool {
        (0..2).all(|list| {
            let place = motion.pictures[list];
            place < 0 || self.sheet.reaches[list][place as usize].allows(self.place(area), motion.vectors[list])
        })
    }

    /// The transformed differences to where a block would come from.
    fn differences(&mut self, area: Area, motion: &Motion) -> u32 {
        let source = self.source(0, (area.x, area.y));
        let Desk { bench, second, .. } = &mut *self.desk;
        let size = (area.width, area.height);
        let lists = self.sheet.lists;
        if !lists.are_weighed() {
            let (x, y) = ((self.left + area.x) as i32, (self.top + area.y) as i32);
            let about = |list: usize| {
                let picture = &lists.cited[list][motion.pictures[list] as usize].picture;
                picture.about(x, y, motion.vectors[list])
            };
            let Bench { flat, both, .. } = bench;
            if !motion.is_double() {
                let there = match about(usize::from(motion.pictures[0] == NO_PICTURE)) {
                    (one, None) => one,
                    (one, Some(other)) => {
                        mean(one, other, size, &mut flat.0);
                        Samples::new(&flat.0, ROW)
                    }
                };
                return hadamard(source, there, area.width, area.height);
            }
            let [first, second] = both;
            let mut halves = [first, second].into_iter().enumerate().map(|(list, half)| match about(list) {
                (one, None) => one,
                (one, Some(other)) => {
                    mean(one, other, size, &mut half.0);
                    Samples::new(&half.0, ROW)
                }
            });
            if let (Some(first), Some(second)) = (halves.next(), halves.next()) {
                mean(first, second, size, &mut flat.0);
            }
            return hadamard(source, Samples::new(&flat.0, ROW), area.width, area.height);
        }
        let buffers = (&mut bench.halves, &mut bench.fine.0, &mut second.0);
        predict(self.sheet.lists, (self.left, self.top), 0, area, motion, buffers, &mut bench.flat.0, ROW);
        hadamard(source, Samples::new(&bench.flat.0, ROW), area.width, area.height)
    }

    /// The best way to code the block in one piece with vectors of its own.
    fn plan_whole(&mut self, spot: Spot, area: Area, merged: &[Motion; CANDIDATES], price: &Price) -> (Plan, Traces) {
        let depth = self.depth(spot);
        let tools = self.sheet.tools;
        let lists = self.sheet.lists;
        let mut singles = [[Found { mv: Mv::ZERO, differences: 0, cost: u32::MAX }; 4]; 2];
        let mut known = [None; PICTURES];
        let count = if lists.are_same() { 1 } else { 2 };
        for (list, singles) in singles.iter_mut().enumerate().take(count) {
            for (place, (cited, single)) in lists.cited[list].iter().zip(singles).enumerate() {
                let identity = usize::from(lists.identities[list][place]) % PICTURES;
                let guesses = self.site(area, Parts::Whole, false, area).guesses(list, place as i8);
                let mut starts = Starts::new(guesses);
                let patience = match known[identity] {
                    Some(mv) => {
                        // It was looked for in this picture already.
                        starts = Starts::new([mv; 2]);
                        Patience { steps: 0, far: false, halves: 0, quarters: 0 }
                    }
                    None => {
                        starts.add(Mv::ZERO);
                        if depth > 0 {
                            starts.add(self.desk.known[depth - 1][identity]);
                        }
                        if let Some(guide) = &cited.guide {
                            let (x, y) = (self.left + area.x, self.top + area.y);
                            let middle = area.width / 2;
                            let row = guide.row((y + middle) / 16);
                            starts.add(row[(x + middle) / 16]);
                            if area.width >= 32 {
                                starts.add(row[(x + middle) / 16 - 1]);
                                starts.add(guide.row((y + middle) / 16 - 1)[(x + middle) / 16]);
                            }
                        }
                        for motion in merged {
                            for other in 0..2 {
                                let from = motion.pictures[other];
                                if from >= 0 && lists.identities[other][from as usize] as usize == identity {
                                    starts.add(motion.vectors[other]);
                                }
                            }
                        }
                        tools.patience
                    }
                };
                let found = self.hunt(area, list, place, guesses, starts.all(), patience, price);
                if found.cost < u32::MAX {
                    known[identity] = Some(found.mv);
                    self.desk.known[depth][identity] = found.mv;
                    let bits = place_bits(place, lists.cited[list].len());
                    *single = Found { cost: found.cost + price.rough(0, bits), ..found };
                }
            }
        }
        self.join(area, Parts::Whole, false, singles, price)
    }

    /// Looks for a block in one picture.
    #[allow(clippy::too_many_arguments)]
    fn hunt(
        &mut self,
        area: Area,
        list: usize,
        place: usize,
        guesses: [Mv; 2],
        starts: &[Mv],
        patience: Patience,
        price: &Price,
    ) -> Found {
        let cited = &self.sheet.lists.cited[list][place];
        let mut source = self.source(0, (area.x, area.y));
        let Desk { bench, faded, .. } = &mut *self.desk;
        if let Some(weight) = cited.weights.luma {
            fade_back(source, weight, area, &mut faded.0);
            source = Samples::new(&faded.0, ROW);
        }
        let hunt = Hunt {
            source,
            picture: &cited.picture,
            place: ((self.left + area.x) as i32, (self.top + area.y) as i32),
            size: (area.width, area.height),
            reach: self.sheet.reaches[list][place],
            guesses,
            price,
        };
        if patience.steps == 0 {
            return hunt.fine(starts[0], bench);
        }
        hunt.run(starts, patience, bench)
    }

    /// Chooses between one picture and two, from what searches came to for each
    /// place in each list.
    fn join(&mut self, area: Area, cut: Parts, second: bool, singles: [[Found; 4]; 2], price: &Price) -> (Plan, Traces) {
        let lists = self.sheet.lists;
        let mut order = [[0, 1, 2, 3]; 2];
        for (order, singles) in order.iter_mut().zip(&singles) {
            order.sort_by_key(|&place| singles[place].cost);
        }
        let same = lists.are_same();
        let first = (0, order[0][0]);
        let other = if same { (0, order[0][1]) } else { (1, order[1][0]) };
        let found = |(list, place): (usize, usize)| singles[list][place];
        let traces = Traces {
            places: [first.1 as i8, other.1 as i8].map(|place: i8| place.max(0)),
            vectors: [found(first).mv, found(other).mv],
        };
        let best = if found(other).cost < found(first).cost { other } else { first };
        let base = 2 * BIT;
        let mut motion = Motion::NONE;
        let mut cost = u32::MAX;
        if found(best).cost < u32::MAX {
            cost = found(best).cost + price.rough(0, base);
            motion.pictures[best.0] = best.1 as i8;
            motion.vectors[best.0] = found(best).mv;
        }
        let is_small = area.width + area.height == 12;
        if !is_small && found(first).cost < u32::MAX && found(other).cost < u32::MAX {
            let double = Motion {
                pictures: [first.1 as i8, other.1 as i8],
                vectors: [found(first).mv, found(other).mv],
            };
            let bits = |at| found(at).cost - found(at).differences;
            let both = self.differences(area, &double) + bits(first) + bits(other) + price.rough(0, base);
            if both < cost {
                (cost, motion) = (both, double);
            }
        }
        if cost == u32::MAX {
            return (Plan::NONE, traces);
        }
        let part = self.given(area, cut, second, motion);
        (Plan { cost, cut: Parts::Whole, parts: [part, Part::NONE] }, traces)
    }

    /// The part with its vectors counted from the better guesses.
    fn given(&self, area: Area, cut: Parts, second: bool, motion: Motion) -> Part {
        let block = self.block_around(area, cut, second);
        let site = self.site(block, cut, second, area);
        let (mut guesses, mut differences) = ([0; 2], [Mv::ZERO; 2]);
        for list in 0..2 {
            if motion.pictures[list] >= 0 {
                let from = site.guesses(list, motion.pictures[list]);
                let mv = motion.vectors[list];
                guesses[list] = nearest_guess(&from, mv).0;
                differences[list] = less(mv, from[usize::from(guesses[list])]);
            }
        }
        Part { motion, coded: Coded::Given { guesses, differences } }
    }

    /// The coding block that such a part belongs to.
    fn block_around(&self, area: Area, cut: Parts, second: bool) -> Area {
        let size = area.width.max(area.height);
        let (x, y) = match cut {
            _ if !second => (area.x, area.y),
            Parts::Rows | Parts::Upper | Parts::Lower => (area.x, area.y + area.height - size),
            Parts::Columns | Parts::Left | Parts::Right => (area.x + area.width - size, area.y),
            _ => (area.x, area.y),
        };
        Area { x, y, width: size, height: size }
    }

    /// The best way to code the block in two parts, unless it costs more than
    /// `most`.
    fn plan_parts(&mut self, whole: Area, cut: Parts, traces: &Traces, price: &Price, most: u32) -> Plan {
        let lists = self.sheet.lists;
        let (areas, _) = cut.areas(whole.x, whole.y, whole.width);
        let mut plan = Plan { cost: price.rough(0, 2 * BIT), cut, parts: [Part::NONE; 2] };
        for (i, area) in areas.into_iter().enumerate() {
            let site = self.site(whole, cut, i == 1, area);
            let merged = site.merged();
            let mut best = (u32::MAX, Part::NONE);
            for (candidate, motion) in merged.iter().enumerate() {
                if merged[..candidate].contains(motion) || !self.allows(area, motion) {
                    continue;
                }
                let cost = price.rough(self.differences(area, motion), candidate_bits(candidate));
                if cost < best.0 {
                    best = (cost, Part { motion: *motion, coded: Coded::Merged(candidate as u8) });
                }
            }
            let mut singles = [[Found { mv: Mv::ZERO, differences: 0, cost: u32::MAX }; 4]; 2];
            for list in 0..2 {
                let (from, place) = (if lists.are_same() { 0 } else { list }, traces.places[list] as usize);
                if place >= lists.cited[from].len() || singles[from][place].cost < u32::MAX {
                    continue;
                }
                let guesses = self.site(whole, cut, i == 1, area).guesses(from, place as i8);
                let mut starts = Starts::new([traces.vectors[list]; 2]);
                starts.add(guesses[0]);
                starts.add(guesses[1]);
                let found = self.hunt(area, from, place, guesses, starts.all(), self.sheet.tools.patience, price);
                if found.cost < u32::MAX {
                    let bits = place_bits(place, lists.cited[from].len());
                    singles[from][place] = Found { cost: found.cost + price.rough(0, bits), ..found };
                }
            }
            let (given, _) = self.join(area, cut, i == 1, singles, price);
            if given.cost < best.0 {
                best = (given.cost, given.parts[0]);
            }
            plan.cost = plan.cost.saturating_add(best.0);
            if plan.cost >= most {
                return Plan::NONE;
            }
            plan.parts[i] = best.1;
            let cell = Cell { there: true, kind: Type::Inter, motion: best.1.motion, ..Cell::OUTSIDE };
            self.grid.fill(cell, area.x / 4, area.y / 4, area.width / 4, area.height / 4);
        }
        plan
    }

    /// Puts what the parts of a block come from into the field.
    fn predict_parts(&mut self, spot: Spot, block: &Block) {
        let (areas, count) = block.cut.areas(spot.x, spot.y, spot.size());
        for (area, part) in areas[..count].iter().zip(&block.parts) {
            let Desk { field, bench, second, .. } = &mut *self.desk;
            for (component, shift) in SHIFT.into_iter().enumerate() {
                let buffers = (&mut bench.halves, &mut bench.fine.0, &mut second.0);
                let (out, stride) = field.block_mut(component, area.x >> shift, area.y >> shift);
                predict(self.sheet.lists, (self.left, self.top), component, *area, &part.motion, buffers, out, stride);
            }
        }
    }

    /// Codes a block with these parts, with and without levels, and compares it
    /// with the best way so far. Returns whether there were any levels.
    fn try_parts(&mut self, spot: Spot, mut block: Block, price: &Price) -> bool {
        self.predict_parts(spot, &block);
        let errors = std::array::from_fn(|component| {
            let size = spot.size() >> SHIFT[component];
            squares(self.source(component, spot.place()), self.field(component, spot.place()), size, size)
        });
        let is_merged = block.cut == Parts::Whole && matches!(block.parts[0].coded, Coded::Merged(_));
        block.kind = if is_merged { Type::Skip } else { Type::Inter };
        block.residue = Residue::default();
        self.consider(spot, &block, errors, price);

        block.kind = Type::Inter;
        let may_split = self.sheet.tools.splits_transforms && spot.log2_size < 6;
        if may_split {
            let Desk { field, predicted, .. } = &mut *self.desk;
            field.save(predicted, spot.place(), spot.size());
        }
        let mut any = false;
        for split in [false, true] {
            if split && (!may_split || !any) || !split && spot.log2_size == 6 {
                continue;
            }
            if split && may_split {
                let Desk { field, predicted, .. } = &mut *self.desk;
                field.restore(predicted, spot.place(), spot.size());
            }
            any |= self.code_moved(spot, &mut block, split, price);
        }
        if spot.log2_size == 6 {
            any = self.code_moved(spot, &mut block, true, price);
        }
        any
    }

    /// Codes what is left of a block that is predicted, in one transform block
    /// or four. Returns whether there are any levels.
    fn code_moved(&mut self, spot: Spot, block: &mut Block, split: bool, price: &Price) -> bool {
        block.residue = Residue { split, used: [0; 3] };
        let contexts = self.contexts.clone();
        let mut errors: Errors = [0; 3];
        for component in 0..3 {
            // Chroma of the smallest blocks stays in one piece.
            let split = split && (component == 0 || spot.log2_size > 3);
            let quarters = if split { spot.quarters() } else { [spot; 4] };
            for (i, part) in quarters[..if split { 4 } else { 1 }].iter().enumerate() {
                let flag = match component {
                    0 => at::CBF_LUMA + usize::from(!split),
                    _ => at::CBF_CHROMA + usize::from(split),
                };
                let piece = Piece {
                    component,
                    place: part.place(),
                    log2_size: part.log2_size - SHIFT[component] as u32,
                    transform: Transform::Dct,
                    scan: Scan::Diagonal,
                    flag,
                };
                let (any, error) = self.code(piece, price, Choice::Weighed, &contexts, true);
                block.residue.used[component] |= u8::from(any) << i;
                errors[component] += error;
            }
        }
        let any = !block.residue.is_empty();
        if any {
            self.consider(spot, block, errors, price);
        }
        any
    }
}

/// Places to begin a search from.
struct Starts {
    list: [Mv; 16],
    count: usize,
}

impl Starts {
    fn new([first, second]: [Mv; 2]) -> Self {
        let mut list = [Mv::ZERO; 16];
        (list[0], list[1]) = (first, second);
        Starts { list, count: 2 }
    }

    fn add(&mut self, mv: Mv) {
        if self.count < self.list.len() && !self.all().contains(&mv) {
            self.list[self.count] = mv;
            self.count += 1;
        }
    }

    fn all(&self) -> &[Mv] {
        &self.list[..self.count]
    }
}

/// About what it takes to say that a block is merged with this candidate.
fn candidate_bits(candidate: usize) -> u32 {
    let candidate = candidate as u32;
    (1 + candidate + u32::from(candidate > 0 && candidate < CANDIDATES as u32 - 1)).min(CANDIDATES as u32) * BIT
}

/// The same for a place in a list with so many.
fn place_bits(place: usize, count: usize) -> u32 {
    if count > 1 { (place + 1).min(count - 1) as u32 * BIT } else { 0 }
}

/// Makes a block of the source as dark or bright as it would be in a picture
/// that is weighed with this, so that they can be compared directly.
fn fade_back(source: Samples, weight: Weight, area: Area, out: &mut [u8]) {
    let whole = 1 << weight.log2_denom;
    let factor = weight.weight.max(1);
    for y in 0..area.height {
        let from = &source.samples[y * source.stride..][..area.width];
        for (out, &sample) in out[y * ROW..].iter_mut().zip(from) {
            let sample = (i32::from(sample) - weight.offset) * whole;
            *out = ((2 * sample + factor).div_euclid(2 * factor)).clamp(0, 255) as u8;
        }
    }
}

/// Predicts one component of a block with this motion.
#[allow(clippy::too_many_arguments)]
fn predict(
    lists: &Lists,
    corner: (usize, usize),
    component: usize,
    area: Area,
    motion: &Motion,
    (halves, fine, second): (&mut Halves, &mut Fine, &mut Fine),
    out: &mut [u8],
    stride: usize,
) {
    let shift = SHIFT[component];
    let luma = component == 0;
    let size = (area.width >> shift, area.height >> shift);
    let (x, y) = (((corner.0 + area.x) >> shift) as i32, ((corner.1 + area.y) >> shift) as i32);
    let cited = |list: usize| &lists.cited[list][motion.pictures[list] as usize];
    // Where it begins, and how far behind a whole sample.
    let whole = 2 + shift;
    let at = |list: usize| {
        let mv = motion.vectors[list];
        let parts = |v: i16| (i32::from(v) >> whole, v as usize & ((1 << whole) - 1));
        let ((dx, fx), (dy, fy)) = (parts(mv.x), parts(mv.y));
        ((x + dx, y + dy), (fx, fy))
    };
    let mut load = |list: usize, fine: &mut Fine| {
        let ((x, y), phase) = at(list);
        let from = cited(list).picture.block(component, x - before(luma), y - before(luma));
        between(luma, from, phase, size, halves, fine);
    };
    let weight = |list: usize| -> Option<Weight> {
        let weights = &cited(list).weights;
        if luma { weights.luma } else { weights.chroma.map(|both| both[component - 1]) }
    };
    if motion.is_double() {
        load(0, fine);
        load(1, second);
        match (weight(0), weight(1)) {
            (None, None) => round(fine, Some(second), size, out, stride),
            (a, b) => {
                // The one without a weight has that which changes nothing.
                let log2_denom = a.or(b).map_or(0, |weight| weight.log2_denom);
                let same = Weight { log2_denom, weight: 1 << log2_denom, offset: 0 };
                let (a, b) = (a.unwrap_or(same), b.unwrap_or(same));
                round_weighed((fine, a), Some((second, b)), size, out, stride);
            }
        }
        return;
    }
    let list = usize::from(motion.pictures[0] == NO_PICTURE);
    if let Some(weight) = weight(list) {
        load(list, fine);
        round_weighed((fine, weight), None, size, out, stride);
        return;
    }
    let ((x, y), phase) = at(list);
    if phase == (0, 0) {
        let from = cited(list).picture.block(component, x, y);
        for y in 0..size.1 {
            out[y * stride..][..size.0].copy_from_slice(&from.samples[y * from.stride..][..size.0]);
        }
        return;
    }
    load(list, fine);
    round(fine, None, size, out, stride);
}

const _: () = assert!(std::mem::size_of::<Buffer>() == std::mem::size_of::<Fine>());
