//! Coding a superblock: which blocks it is cut into, and what each of them is.
//!
//! Every way to code something ends in an error, the squares of what is off in
//! the samples, and in a number of bits. The better way is the one with the
//! smaller sum of both, where a bit counts as much as the quantizer says it is
//! worth (G. J. Sullivan and T. Wiegand, "Rate-distortion optimization for video
//! compression", 1998). That sum is called a cost here.
//!
//! A square is tried whole, in halves and in quarters, and quarters are squares
//! again. What is tried is put into the window as if it was final, because
//! blocks are predicted from those before them. If something else turns out to
//! be better, the window goes back to that.

use std::ops::Range;
use std::sync::Arc;

use super::group::Modes;
use super::headers::BIT;
use super::inter::{Candidates, Shelf, Trail};
use super::levels::{choose, empty, restore, Effort, Kind, Room};
use super::measure::{hadamard, residual, squares_and_sums};
use super::prices::Prices;
use super::segments::Segments;
use super::search::Reference;
use super::tries::Tries;
use super::syntax::{neighbours, size_in_plane, transform_type, Around, Note, Parts, Rules};
use super::transform::{forward, Coefs};
use crate::codec::encode_common::cost::Block;
use crate::codec::encode_common::guide::Guide;
use crate::codec::encode_common::plane::Picture;
use crate::codec::vp9::intra::{self, Edges};
use crate::codec::vp9::mode_info::{BlockInfo, BlockMvs, Mv, Neighbours};
use crate::codec::vp9::modes::ModeRow;
use crate::codec::vp9::parse::uv_tx_size;
use crate::codec::vp9::tables::*;
use crate::codec::vp9::transform::{reconstruct, Residual};

/// A cost that nothing is worse than.
pub(super) const NEVER: f32 = f32::INFINITY;

/// The samples of a superblock, and those it is predicted from: a line above it
/// and a column to its left.
pub(super) struct Window {
    pub(super) planes: [Box<[u8; STRIDE * 65]>; 3],
}

/// The distance between two lines of the window. The margin on the left is wide
/// so that blocks begin at multiples of 32.
pub(super) const STRIDE: usize = 96;
const LEFT: usize = 32;

impl Default for Window {
    fn default() -> Self {
        Window { planes: std::array::from_fn(|_| Box::new([0; STRIDE * 65])) }
    }
}

impl Window {
    #[inline(always)]
    pub(super) fn offset(x: usize, y: usize) -> usize {
        (y + 1) * STRIDE + LEFT + x
    }

    #[inline(always)]
    pub(super) fn block(&self, plane: usize, x: usize, y: usize) -> Block<'_> {
        Block::new(&self.planes[plane][Self::offset(x, y)..], STRIDE)
    }

    /// Copies an area from one window to another.
    pub(super) fn copy(from: &Window, to: &mut Window, planes: Range<usize>, area: Area) {
        for plane in planes {
            let sub = usize::from(plane > 0);
            let (from, to) = (&from.planes[plane], &mut to.planes[plane]);
            for y in area.y >> sub..(area.y + area.high) >> sub {
                let line = Self::offset(area.x >> sub, y);
                let line = line..line + (area.wide >> sub);
                to[line.clone()].copy_from_slice(&from[line]);
            }
        }
    }

    /// Makes room for the superblock to the right: the last column of this one
    /// is next to it.
    pub(super) fn step_right(&mut self) {
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let last = LEFT + (64 >> usize::from(plane > 0)) - 1;
            for line in samples.as_chunks_mut::<STRIDE>().0 {
                line[LEFT - 1] = line[last];
            }
        }
    }

    /// The line above the superblock.
    pub(super) fn set_above(&mut self, lines: &[[u8; 64]; 3]) {
        for (samples, line) in self.planes.iter_mut().zip(lines) {
            samples[LEFT..LEFT + 64].copy_from_slice(line);
        }
    }

    pub(super) fn last_lines(&self) -> [[u8; 64]; 3] {
        std::array::from_fn(|plane| {
            let last = if plane > 0 { 31 } else { 63 };
            *self.planes[plane][Self::offset(0, last)..].first_chunk().expect("a line")
        })
    }
}

/// An area of a superblock, in luma samples.
#[derive(Clone, Copy)]
pub(super) struct Area {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) wide: usize,
    pub(super) high: usize,
}

/// Where a block is, and its size.
#[derive(Clone, Copy)]
pub(super) struct Spot {
    /// In positions of 8x8 samples.
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) size: u8,
}

impl Spot {
    pub(super) fn area(self) -> Area {
        let size = usize::from(self.size);
        Area {
            x: (self.col & 7) * 8,
            y: (self.row & 7) * 8,
            wide: usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[size]) * 8,
            high: usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[size]) * 8,
        }
    }
}

/// How coarse the quantizer is, and what follows from that.
#[derive(Clone, Copy)]
pub(super) struct Grade {
    /// The steps of luma and chroma, for the first coefficient and the others.
    pub(super) steps: [[i32; 2]; 2],
    /// What a part of a bit is worth in squared errors.
    pub(super) lambda: f32,
    /// The same for sums of absolute errors.
    pub(super) root: f32,
}

impl Grade {
    /// `index` is that of the quantizer, and `bit` what a bit is worth in
    /// squares of the step.
    pub(super) fn new(index: u8, bit: f32) -> Self {
        let (dc, ac) = (DC_QLOOKUP[usize::from(index)], AC_QLOOKUP[usize::from(index)]);
        let steps = [i32::from(dc), i32::from(ac)];
        let step = f32::from(ac) / 8.0;
        let lambda = bit * step * step;
        Grade { steps: [steps; 2], lambda: lambda / BIT as f32, root: lambda.sqrt() / BIT as f32 }
    }
}

/// Everything about a picture that its superblocks are coded from.
pub(super) struct Task {
    pub(super) rules: Rules,
    pub(super) prices: Prices,
    pub(super) source: Arc<Picture>,
    /// The quantizer of the picture, and those of its segments.
    pub(super) grade: Grade,
    pub(super) grades: [Grade; 8],
    pub(super) segments: Option<Segments>,
    pub(super) tries: Tries,
    /// LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME, as far as there are any that
    /// are of use.
    pub(super) references: [Option<Arc<Reference>>; 3],
    /// For the first vectors to try.
    pub(super) guides: [Option<Arc<Guide>>; 3],
    /// The blocks of the picture before, by rows of superblocks and tile
    /// columns, if vectors are predicted from them.
    pub(super) before: Option<Modes>,
    /// The blocks of the references.
    pub(super) nearby: [Option<Modes>; 3],
}

impl Task {
    /// The source of a block, from its first sample on.
    pub(super) fn source(&self, plane: usize, spot: Spot) -> Block<'_> {
        let sub = i32::from(plane > 0);
        let plane = if plane == 0 { &self.source.luma } else { &self.source.chroma[plane - 1] };
        plane.block((spot.col as i32 * 8) >> sub, (spot.row as i32 * 8) >> sub)
    }
}

/// One or more planes of a block as they were coded.
#[derive(Default)]
pub(super) struct Layer {
    pub(super) ends: Vec<u16>,
    pub(super) levels: Vec<i16>,
    pub(super) samples: Window,
    /// The contexts after it.
    pub(super) around: Around,
    pub(super) error: f32,
    pub(super) bits: u32,
    /// What the error is without any levels.
    pub(super) energy: f32,
}

impl Layer {
    /// Empties it. `around` is what is around the block.
    pub(super) fn begin(&mut self, around: &Around) {
        self.ends.clear();
        self.levels.clear();
        self.around = *around;
        (self.error, self.bits, self.energy) = (0.0, 0, 0.0);
    }

    pub(super) fn cost(&self, lambda: f32) -> f32 {
        self.error + lambda * self.bits as f32
    }
}

/// A square in one of the ways it can be cut.
#[derive(Default)]
struct Cut {
    parts: Parts,
    blocks: Vec<(BlockInfo, BlockMvs, [u16; 2])>,
    samples: Window,
    around: Around,
}

/// How much there is of everything, to get back to.
#[derive(Clone, Copy)]
struct Mark {
    ends: usize,
    levels: usize,
    notes: usize,
    blocks: usize,
    around: Around,
}

/// What a thread needs to code superblocks.
pub(super) struct Bench {
    pub(super) window: Window,
    pub(super) parts: Parts,
    /// What a block is predicted to be from other pictures.
    pub(super) prediction: Window,
    pub(super) trail: Trail,
    /// Where the trail has fractions of samples.
    pub(super) fine: [[bool; 64]; 3],
    pub(super) candidates: Candidates,
    pub(super) shelf: Shelf,
    /// How the best of them looked, see [`Coder::inter_block`].
    pub(super) rough: f32,
    /// See [`Coder::activity`].
    activity: [u32; 64],
    /// How the best intra prediction looked for the last block.
    pub(super) alone: f32,
    /// What the last block of 8x8 samples was, if it is an inter block.
    pub(super) eight: Option<BlockInfo>,
    /// The best cut so far of squares of each size.
    cuts: [Cut; 4],
    /// Layers that nobody uses. They change hands all the time, and are large.
    #[allow(clippy::vec_box)]
    spare: Vec<Box<Layer>>,
    room: Room,
    coefs: Coefs,
    inverse: Box<Residual>,
    residual: Box<Difference>,
}

impl Default for Bench {
    fn default() -> Self {
        Bench {
            window: Window::default(),
            parts: Parts::default(),
            prediction: Window::default(),
            trail: [[Mv::default(); 64]; 3],
            fine: [[false; 64]; 3],
            candidates: Candidates::default(),
            shelf: Shelf::default(),
            rough: NEVER,
            activity: [0; 64],
            alone: 0.0,
            eight: None,
            cuts: Default::default(),
            spare: Vec::new(),
            room: Room::default(),
            coefs: Coefs::default(),
            inverse: Box::default(),
            residual: Box::default(),
        }
    }
}

#[repr(align(32))]
struct Difference([i16; 1024]);

impl Default for Difference {
    fn default() -> Self {
        Difference([0; 1024])
    }
}

/// Codes one superblock.
pub(super) struct Coder<'a> {
    pub(super) task: &'a Task,
    pub(super) bench: &'a mut Bench,
    /// The blocks of this row of superblocks so far, and those of the one above.
    pub(super) here: &'a mut ModeRow,
    pub(super) above: Option<&'a ModeRow>,
    /// Those of the picture before.
    pub(super) prev: Option<&'a ModeRow>,
    pub(super) around: Around,
    /// The segment of the block at hand.
    pub(super) segment: u8,
}

/// What the larger block around a square says about it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Likely {
    /// The references that are worth a look, by their numbers.
    pub(super) references: [bool; 4],
    /// Whether intra prediction is.
    pub(super) intra: bool,
    /// The vectors that were found before are good enough.
    pub(super) light: bool,
    /// The smallest squares to cut into, by the logarithm of their sizes, and the
    /// largest that are worth a look.
    pub(super) least: usize,
    pub(super) most: usize,
}

impl Default for Likely {
    fn default() -> Self {
        Likely { references: [true; 4], intra: true, light: false, least: 0, most: 3 }
    }
}

/// A block that is decided.
pub(super) struct Decided {
    pub(super) info: BlockInfo,
    pub(super) mvs: BlockMvs,
    pub(super) note: Note,
    pub(super) luma: Box<Layer>,
    pub(super) chroma: Box<Layer>,
    pub(super) cost: f32,
}

impl Coder<'_> {
    /// Decides on the superblock at this position. Its blocks are in `here`
    /// then, and everything else in the bench. Returns its cost.
    pub(super) fn superblock(&mut self, row: usize, col: usize) -> f32 {
        self.bench.parts.clear();
        if self.task.tries.busy > 0.0 && !self.task.rules.header.frame_is_intra() {
            self.measure_activity(row, col);
        }
        self.bench.fine = [[false; 64]; 3];
        let rows = self.task.rules.mi_rows.div_ceil(2);
        for (trail, guide) in self.bench.trail.iter_mut().zip(&self.task.guides) {
            let Some(guide) = guide else { continue };
            for (line, trail) in trail.as_chunks_mut::<16>().0.iter_mut().enumerate().take_while(|(line, _)| row / 2 + line < rows) {
                let rough = guide.row(row / 2 + line);
                for (i, mv) in trail.iter_mut().enumerate() {
                    // In quarters of a sample.
                    let rough = rough.get((col + i % 8) / 2).copied().unwrap_or_default();
                    *mv = Mv { row: rough.y * 2, col: rough.x * 2 };
                }
            }
        }
        let (least, most) = self.sizes_around(row, col);
        let likely = Likely { least, most, ..Likely::default() };
        self.square(row, col, 3, NEVER, likely)
    }

    /// The smallest and the largest blocks to try in a superblock, from those
    /// around it: to its left, above it, and at the same place in the
    /// references. How finely a picture is cut
    /// changes little from one place to the next (L. Shen, Z. Liu, X. Zhang,
    /// W. Zhao and Z. Zhang, "An Effective CU Size Decision Method for HEVC
    /// Encoders", 2013).
    fn sizes_around(&self, row: usize, col: usize) -> (usize, usize) {
        if self.task.rules.header.frame_is_intra() {
            return (0, 3);
        }
        // How many positions are in blocks of each size.
        let mut count = [0; 4];
        let mut look = |modes: &ModeRow, row: usize, col: usize| {
            for row in row..(row + 8).min(self.task.rules.mi_rows) {
                for col in col..(col + 8).min(modes.cols().end) {
                    let size = usize::from(modes.block(row, col).mi_size);
                    let log2 = NUM_8X8_BLOCKS_WIDE_LOOKUP[size].min(NUM_8X8_BLOCKS_HIGH_LOOKUP[size]).ilog2();
                    count[log2 as usize] += 1;
                }
            }
        };
        if let Some(above) = self.above {
            look(above, row - 8, col);
        }
        if col > self.here.cols().start {
            look(self.here, row, col - 8);
        }
        for modes in self.task.nearby.iter().flatten() {
            if let Some(modes) = modes[row / 8].iter().find(|modes| modes.cols().contains(&col)) {
                look(modes, row, col);
            }
        }
        // The first size that some of the area has, from one end.
        let all = count.iter().sum::<usize>() as f32;
        let first = |sizes: [usize; 4], some: f32| {
            let mut sum = 0.0;
            sizes.into_iter().find(|&size| {
                sum += count[size] as f32;
                sum > all * some
            })
        };
        let mut least = first([0, 1, 2, 3], self.task.tries.by_depth).unwrap_or(0);
        if count[least] as f32 >= all * self.task.tries.shrinks {
            least = least.saturating_sub(1);
        }
        let mut most = first([3, 2, 1, 0], self.task.tries.by_size).unwrap_or(3);
        // Where much of the area has the size at one end, the next one may have
        // become better.
        if count[most] as f32 > all * self.task.tries.grows {
            most += 1;
        }
        (least, most.max(least + 1).min(3))
    }

    fn mark(&self) -> Mark {
        let Parts { ends, levels, notes } = &self.bench.parts;
        let blocks = self.here.blocks.len();
        Mark { ends: ends.len(), levels: levels.len(), notes: notes.len(), blocks, around: self.around }
    }

    /// Which references the blocks since `mark` are predicted from. The first one
    /// stands for intra blocks.
    fn add_used(&self, mark: &Mark, used: &mut [bool; 4]) {
        for info in &self.here.blocks[mark.blocks..] {
            used[usize::from(info.ref_frame[0])] = true;
            if info.ref_frame[1] > 0 {
                used[usize::from(info.ref_frame[1])] = true;
            }
        }
    }

    fn back_to(&mut self, mark: &Mark) {
        let Parts { ends, levels, notes } = &mut self.bench.parts;
        ends.truncate(mark.ends);
        levels.truncate(mark.levels);
        notes.truncate(mark.notes);
        self.here.blocks.truncate(mark.blocks);
        self.here.mvs.truncate(mark.blocks);
        self.here.places.truncate(mark.blocks);
        self.around = mark.around;
    }

    /// Keeps the way a square is cut now, which began at `mark`.
    fn keep(&mut self, mark: &Mark, log2: usize, area: Area) {
        let cut = &mut self.bench.cuts[log2];
        let parts = &self.bench.parts;
        cut.parts.clear();
        cut.parts.ends.extend_from_slice(&parts.ends[mark.ends..]);
        cut.parts.levels.extend_from_slice(&parts.levels[mark.levels..]);
        cut.parts.notes.extend_from_slice(&parts.notes[mark.notes..]);
        cut.blocks.clear();
        let blocks = self.here.blocks[mark.blocks..].iter().zip(&self.here.mvs[mark.blocks..]);
        let blocks = blocks.zip(&self.here.places[mark.blocks..]);
        cut.blocks.extend(blocks.map(|((&info, &mvs), &place)| (info, mvs, place)));
        cut.around = self.around;
        Window::copy(&self.bench.window, &mut cut.samples, 0..3, area);
    }

    /// Cuts the square as it was kept. Nothing of it may be there.
    fn put_back(&mut self, log2: usize, area: Area) {
        let cut = &self.bench.cuts[log2];
        let parts = &mut self.bench.parts;
        parts.ends.extend_from_slice(&cut.parts.ends);
        parts.levels.extend_from_slice(&cut.parts.levels);
        parts.notes.extend_from_slice(&cut.parts.notes);
        for &(info, mvs, [row, col]) in &cut.blocks {
            self.here.store(row.into(), col.into(), info, mvs);
        }
        self.around = cut.around;
        Window::copy(&cut.samples, &mut self.bench.window, 0..3, area);
    }

    /// Codes a square of `1 << log2` positions if that costs less than `limit`.
    /// Otherwise nothing is left of it, and the cost is [`NEVER`].
    fn square(&mut self, row: usize, col: usize, log2: usize, limit: f32, mut likely: Likely) -> f32 {
        let Rules { mi_rows, mi_cols, .. } = self.task.rules;
        if row >= mi_rows || col >= mi_cols {
            return 0.0;
        }
        const SIZES: [u8; 4] = [BLOCK_8X8, 6, 9, BLOCK_64X64];
        let size = SIZES[log2];
        let half = 1 << log2 >> 1;
        let (has_rows, has_cols) = (row + half < mi_rows, col + half < mi_cols);
        let context = self.around.partition_context(row, col, log2);
        let prices = &self.task.prices;
        let price = |partition: usize| {
            let at_edge = &prices.partition_at_edge[context];
            let parts = match (has_rows, has_cols) {
                (true, true) => prices.partition[context][partition],
                (false, true) => at_edge[0][usize::from(partition == 3)],
                (true, false) => at_edge[1][usize::from(partition == 3)],
                (false, false) => 0,
            };
            f32::from(parts) * self.task.grade.lambda
        };
        let prices: [f32; 4] = std::array::from_fn(price);
        let area = Spot { row, col, size }.area();
        let mark = self.mark();
        let mut best = limit;
        let mut found = false;

        // Whole.
        let mut whole = NEVER;
        let mut used = [false; 4];
        if has_rows && has_cols && log2 <= likely.most {
            whole = self.pieces([(row, col)].into_iter(), size, prices[0], best, &mut likely);
            self.add_used(&mark, &mut used);
            if whole < best {
                (best, found) = (whole, true);
                self.around.partitioned(row, col, 1 << log2, size);
                self.keep(&mark, log2, area);
            }
            self.back_to(&mark);
        }
        // In quarters.
        let cut = log2 > 0 || self.task.tries.sub_blocks || self.task.rules.header.frame_is_intra();
        let quarter = SUBSIZE_LOOKUP[3][usize::from(size)];
        let mut cost = prices[3];
        let enough = self.task.tries.enough * 256.0 * self.task.grade.lambda;
        let is_inter = !self.task.rules.header.frame_is_intra();
        let mut ratio = 1.0;
        if is_inter && log2 > 0 && whole < enough || log2 <= likely.least && whole < NEVER {
            self.put_back(log2, area);
            return best;
        }
        if !cut {
            cost = NEVER;
        } else if log2 == 0 {
            cost = self.pieces([(row, col)].into_iter(), quarter, cost, best, &mut likely);
        } else {
            let places = [(row, col), (row, col + half), (row + half, col), (row + half, col + half)];
            for (i, (row, col)) in places.into_iter().enumerate() {
                cost += self.square(row, col, log2 - 1, best - cost, likely);
                if cost >= best {
                    // As if the rest were like the first ones.
                    ratio = if cost < NEVER { cost.min(2.0 * best) * 4.0 / (i as f32 + 1.0) / best } else { 4.0 / (i as f32 + 1.0) };
                    cost = NEVER;
                    break;
                }
                ratio = cost / best;
            }
        }
        self.add_used(&mark, &mut used);
        if cost < best {
            (best, found) = (cost, true);
            if log2 == 0 {
                self.around.partitioned(row, col, 1, quarter);
            }
            self.keep(&mark, log2, area);
        }
        self.back_to(&mark);
        // In halves.
        if is_inter && self.task.tries.light_halves && whole < NEVER {
            let [intra, ..] = used;
            likely = Likely { references: used, intra, light: true, ..likely };
        }
        for partition in [1, 2] {
            let (possible, two) = if partition == 1 { (has_cols, has_rows) } else { (has_rows, has_cols) };
            let needed = !(has_rows && has_cols);
            if !possible || !(needed || log2 >= self.task.tries.halves_from) {
                continue;
            }
            let [low, high] = self.task.tries.halves_between;
            if is_inter && !needed && whole < NEVER && !(low..=high).contains(&ratio) {
                continue;
            }

            let size = SUBSIZE_LOOKUP[partition][usize::from(size)];
            let second = if partition == 1 { (row + half, col) } else { (row, col + half) };
            let pieces = if two && log2 > 0 { 2 } else { 1 };
            let cost = self.pieces([(row, col), second].into_iter().take(pieces), size, prices[partition], best, &mut likely.clone());
            if cost < best {
                (best, found) = (cost, true);
                self.around.partitioned(row, col, 1 << log2, size);
                self.keep(&mark, log2, area);
            }
            self.back_to(&mark);
        }
        if !found {
            return NEVER;
        }
        self.put_back(log2, area);
        best
    }

    /// Codes one or two blocks. `cost` is what telling so costs. The result is
    /// what all of it costs, or [`NEVER`] if that is not below `limit`.
    fn pieces(
        &mut self,
        places: impl Iterator<Item = (usize, usize)>,
        size: u8,
        mut cost: f32,
        limit: f32,
        likely: &mut Likely,
    ) -> f32 {
        for (row, col) in places {
            let spot = Spot { row, col, size };
            let Some(decided) = self.block(spot, limit - cost, likely) else {
                return NEVER;
            };
            cost += decided.cost;
            self.settle(spot, decided);
        }
        if cost < limit { cost } else { NEVER }
    }

    /// The quantizer of the block at hand.
    pub(super) fn grade(&self) -> &Grade {
        &self.task.grades[usize::from(self.segment)]
    }

    /// The best way to code a block, if there is one that costs less than
    /// `limit`. Tries what is `likely`, and says what is for smaller ones.
    ///
    /// Errors count less where the quantizer is coarser, so that costs of
    /// different segments can be compared: they are those of the picture's own
    /// quantizer.
    fn block(&mut self, spot: Spot, limit: f32, likely: &mut Likely) -> Option<Decided> {
        let Some(segments) = &self.task.segments else {
            return self.block_of_segment(spot, limit, likely);
        };
        self.segment = segments.of(spot);
        let lambda = self.task.grade.lambda;
        let said = lambda * f32::from(segments.price(self.segment));
        let scale = lambda / self.grade().lambda;
        let mut decided = self.block_of_segment(spot, (limit - said) / scale, likely)?;
        decided.cost = decided.cost * scale + said;
        Some(decided)
    }

    fn block_of_segment(&mut self, spot: Spot, limit: f32, likely: &mut Likely) -> Option<Decided> {
        let near = neighbours(self.here, self.above, spot.row, spot.col);
        if self.task.rules.header.frame_is_intra() {
            return self.intra_block(spot, &near, limit, NEVER);
        }
        self.bench.rough = NEVER;
        let inter = self.inter_block(spot, &near, limit, likely);
        // Hardly any block that is predicted well from another picture is
        // predicted better from its surroundings.
        if inter.as_ref().is_some_and(|inter| inter.info.skip) || !likely.intra && inter.is_some() {
            return inter;
        }
        let limit = inter.as_ref().map_or(limit, |inter| inter.cost);
        if inter.is_some() && self.bench.rough < self.task.tries.busy * self.activity(spot) {
            return inter;
        }
        let most = self.bench.rough * self.task.tries.intra_spread;
        self.bench.alone = 0.0;
        let intra = self.intra_block(spot, &near, limit, most);
        likely.intra = self.bench.alone <= most * 1.2;
        match intra {
            Some(intra) if intra.cost < limit => {
                self.drop_decided(inter);
                Some(intra)
            }
            other => {
                self.drop_decided(other);
                inter
            }
        }
    }

    /// How much is going on in a block: what the mean of each 8x8 samples leaves.
    fn activity(&self, spot: Spot) -> f32 {
        let area = spot.area();
        let rows = self.bench.activity.as_chunks::<8>().0.iter().skip(area.y / 8).take(area.high / 8);
        rows.flat_map(|row| &row[area.x / 8..(area.x + area.wide) / 8]).sum::<u32>() as f32
    }

    /// Measures what [`Self::activity`] adds up.
    fn measure_activity(&mut self, row: usize, col: usize) {
        for (i, out) in self.bench.activity.iter_mut().enumerate() {
            let source = self.task.source(0, Spot { row: row + i / 8, col: col + i % 8, size: BLOCK_8X8 });
            let sum: u32 = (0..8).flat_map(|y| source.row::<8>(y)).map(|&sample| u32::from(sample)).sum();
            let mean = [((sum + 32) / 64) as u8; 64];
            *out = hadamard(source, Block::new(&mean, 8), 8, 8);
        }
    }

    pub(super) fn drop_decided(&mut self, decided: Option<Decided>) {
        if let Some(Decided { luma, chroma, .. }) = decided {
            self.give_back(luma);
            self.give_back(chroma);
        }
    }

    /// Puts a block into its place.
    fn settle(&mut self, spot: Spot, decided: Decided) {
        let Decided { info, mvs, note, luma, chroma, .. } = decided;
        self.show(spot, &luma, 0..1);
        self.show(spot, &chroma, 1..3);
        let parts = &mut self.bench.parts;
        if info.skip {
            self.around.skipped(&info, spot.row, spot.col);
        } else {
            for layer in [&luma, &chroma] {
                parts.ends.extend_from_slice(&layer.ends);
                parts.levels.extend_from_slice(&layer.levels);
            }
            self.around.above = chroma.around.above;
            self.around.left = chroma.around.left;
            self.around.above[0] = luma.around.above[0];
            self.around.left[0] = luma.around.left[0];
        }
        if !self.task.rules.header.frame_is_intra() {
            parts.notes.push(note);
        }
        self.here.store(spot.row, spot.col, info, mvs);
        self.give_back(luma);
        self.give_back(chroma);
    }

    /// Copies the samples of a layer into the window.
    pub(super) fn show(&mut self, spot: Spot, layer: &Layer, planes: Range<usize>) {
        Window::copy(&layer.samples, &mut self.bench.window, planes, spot.area());
    }

    /// Copies the samples of the window into a layer.
    pub(super) fn hide(&self, spot: Spot, layer: &mut Layer, planes: Range<usize>) {
        Window::copy(&self.bench.window, &mut layer.samples, planes, spot.area());
    }

    pub(super) fn spare_layer(&mut self) -> Box<Layer> {
        self.bench.spare.pop().unwrap_or_default()
    }

    pub(super) fn give_back(&mut self, layer: Box<Layer>) {
        self.bench.spare.push(layer);
    }

    /// Codes some planes of a block in the window, and puts the levels into
    /// `layer`. The samples stay in the window. An intra block is predicted on
    /// the way, and for an inter block the prediction is in the window.
    ///
    /// Returns the cost, or something above `limit` once that is certain.
    pub(super) fn code(
        &mut self,
        info: &BlockInfo,
        spot: Spot,
        planes: Range<usize>,
        limit: f32,
        layer: &mut Layer,
    ) -> f32 {
        let lambda = self.task.grades[usize::from(info.segment_id)].lambda;
        layer.begin(&self.around);
        for plane in planes {
            let tx_size = if plane == 0 { info.tx_size } else { uv_tx_size(info) };
            let step = 1 << tx_size;
            let (wide, high) = size_in_plane(info.mi_size, plane);
            for y in (0..high).step_by(step) {
                for x in (0..wide).step_by(step) {
                    self.code_one(info, spot, plane, (x, y), tx_size, layer);
                }
                let cost = layer.cost(lambda);
                if cost > limit {
                    return cost;
                }
            }
        }
        layer.cost(lambda)
    }

    /// Codes one transform block, at column `x` and row `y` of the block in 4x4
    /// blocks.
    pub(super) fn code_one(
        &mut self,
        info: &BlockInfo,
        spot: Spot,
        plane: usize,
        (x, y): (usize, usize),
        tx_size: u8,
        layer: &mut Layer,
    ) {
        let task = self.task;
        let grade = &task.grades[usize::from(info.segment_id)];
        let sub = usize::from(plane > 0);
        let step = 1 << tx_size;
        let (x4, y4) = ((((spot.col & 7) * 2) >> sub) + x, (((spot.row & 7) * 2) >> sub) + y);
        let max_x = ((task.rules.mi_cols - (spot.col & !7)) * 2) >> sub;
        let max_y = ((task.rules.mi_rows - (spot.row & !7)) * 2) >> sub;
        let room = (max_x.saturating_sub(x4), max_y.saturating_sub(y4));
        if room.0 == 0 || room.1 == 0 {
            layer.around.coded(plane, x4, y4, step, false, room);
            return;
        }
        let inter = info.is_inter();
        if !inter {
            let mode = if plane == 0 { info.luma_mode(2 * y + x) } else { info.uv_mode };
            self.predict_intra(spot, plane, (x, y), tx_size, mode);
        }
        let kind = Kind {
            tx_size,
            tx_type: transform_type(plane, tx_size, info, 2 * y + x),
            chroma: plane > 0,
            inter,
            context: layer.around.coefficients(plane, x4, y4, step),
            steps: grade.steps[sub],
        };
        let source = task.source(plane, spot).at(4 * x, 4 * y);
        let bench = &mut *self.bench;
        let at = Window::offset(4 * x4, 4 * y4);
        let prediction = Block::new(&bench.window.planes[plane][at..], STRIDE);
        residual(source, prediction, 4 * step, &mut bench.residual.0);
        let nothing = task.tries.nothing;
        if inter && tx_size > 0 && nothing > 0.0 {
            // An error that is small, and as small everywhere, would leave no
            // levels.
            let (squares, sum) = squares_and_sums(&bench.residual.0, 4 * step);
            let one = kind.steps[1] as f32 / 8.0;
            if (squares as f32) < nothing * one * one * (16 * step * step) as f32 && (sum as f32) < task.tries.nothing_flat * 8.0 * one {
                let outcome = empty(kind, &task.prices, squares as f32);
                layer.ends.push(0);
                layer.around.coded(plane, x4, y4, step, false, room);
                layer.error += outcome.error;
                layer.energy += outcome.energy;
                layer.bits += outcome.bits;
                return;
            }
        }
        forward(&bench.residual.0, 4 * step, tx_size, kind.tx_type, &mut bench.coefs);
        let begin = layer.levels.len();
        let effort = Effort { lambda: grade.lambda, weigh: task.tries.weigh };
        let outcome = choose(&bench.coefs, kind, effort, &task.prices, &mut bench.room, &mut layer.levels);
        layer.ends.push(outcome.end as u16);
        layer.around.coded(plane, x4, y4, step, outcome.end > 0, room);
        layer.error += outcome.error;
        layer.energy += outcome.energy;
        layer.bits += outcome.bits;
        if outcome.end > 0 {
            let seen = restore(&layer.levels[begin..], kind, &mut bench.inverse);
            let samples = &mut bench.window.planes[plane][at..];
            reconstruct(samples, STRIDE, &mut bench.inverse, tx_size, kind.tx_type, false, seen);
        }
    }

    /// Predicts a transform block at column `x` and row `y` of a block, in 4x4
    /// blocks, from what is around it in the window.
    pub(super) fn predict_intra(&mut self, spot: Spot, plane: usize, (x, y): (usize, usize), tx_size: u8, mode: u8) {
        let Rules { mi_rows, mi_cols, .. } = self.task.rules;
        let sub = usize::from(plane > 0);
        let (wide, _) = size_in_plane(spot.size, plane);
        let area = spot.area();
        let edges = Edges {
            have_left: spot.col > self.here.col || x > 0,
            have_above: spot.row > 0 || y > 0,
            not_on_right: intra::not_on_right(x, 1 << tx_size, wide),
            max_x: LEFT + (((mi_cols - (spot.col & !7)) * 8) >> sub) - 1,
            max_y: 1 + (((mi_rows - (spot.row & !7)) * 8) >> sub) - 1,
        };
        let (x, y) = (LEFT + (area.x >> sub) + 4 * x, 1 + (area.y >> sub) + 4 * y);
        let samples = &mut self.bench.window.planes[plane][..];
        intra::predict(samples, STRIDE, x, y, u32::from(tx_size) + 2, mode, &edges);
    }

    /// What it costs to say which transform size it is, and whether anything is
    /// coded.
    pub(super) fn price_of_transform(&self, info: &BlockInfo, near: &Neighbours) -> u32 {
        let prices = &self.task.prices;
        let mut bits = u32::from(prices.skip[near.skip_ctx()][usize::from(info.skip)]);
        let largest = MAX_TXSIZE_LOOKUP[usize::from(info.mi_size)];
        if self.task.rules.says.tx_mode == 4 && info.mi_size >= BLOCK_8X8 && !(info.skip && info.is_inter()) {
            bits += u32::from(prices.tx[usize::from(largest)][near.tx_size_ctx(largest)][usize::from(info.tx_size)]);
        }
        bits
    }
}
