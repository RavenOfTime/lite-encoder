//! One macroblock: how it is predicted, and its coefficients.

use std::sync::LazyLock;

use super::blocks::{add, add_one, forward_y2, in_rows, Block, Chosen, Forward, Found, Judge, Prepared, Steps};
use super::guesses::{all_guesses, Guesses};
use super::tokens::{price, put_block, Decision, TokenPrices};
use crate::avx2;
use crate::codec::encode_common::cost::{satd, satd_of_blocks, Block as Area};
use crate::codec::vp8::intra::predict_whole;
use crate::codec::vp8::modes::{BlockMode, WholeMode};
use crate::codec::vp8::tables::{AC_FACTORS, DC_FACTORS, KEY_BLOCK_MODES};
use crate::codec::vp8::tokens::{AFTER_Y2, CHROMA, LUMA, Y2};
use crate::codec::vp8::transform::inverse_y2;

/// The samples of a macroblock: 16 lines of luma, then eight with those of Cb to
/// the left and those of Cr to the right.
pub type Samples = [[u8; 16]; 24];

/// How a macroblock is coded.
#[derive(Clone, Copy, Debug)]
pub struct Choice {
    /// If not, each block has its own.
    pub luma: Option<WholeMode>,
    pub blocks: [BlockMode; 16],
    pub chroma: WholeMode,
    /// Whether it has no coefficients.
    pub is_empty: bool,
    pub segment: u8,
}

impl Choice {
    /// About how many bits it takes to say all this, by the modes of the blocks above
    /// and to the left.
    pub fn mode_bits(&self, mut above: [BlockMode; 4], mut left: [BlockMode; 4]) -> f32 {
        let luma = match self.luma {
            Some(mode) => sum_of(&whole_mode_path(mode)),
            None => i64::from(price(false, 145)),
        };
        // The segment takes two bits, and whether it is empty one at most.
        let mut sum = luma + sum_of(chroma_mode_path(self.chroma)) + 3 * 256;
        if self.luma.is_none() {
            for (i, &mode) in self.blocks.iter().enumerate() {
                let (above, left) = (&mut above[i % 4], &mut left[i / 4]);
                let p = &KEY_BLOCK_MODES[*above as usize][*left as usize];
                let path = block_mode_path(mode).iter();
                sum += path.map(|&(bit, node)| i64::from(price(bit, p[usize::from(node)]))).sum::<i64>();
                (*above, *left) = (mode, mode);
            }
        }
        sum as f32 / 256.0
    }
}

/// What a macroblock leaves for those next to it on one side.
#[derive(Clone, Copy, Debug)]
pub struct Side {
    pub luma: [u8; 16],
    pub chroma: [[u8; 8]; 2],
    pub modes: [BlockMode; 4],
    /// Which blocks have coefficients: four of luma, two of Cb, two of Cr.
    pub filled: [u8; 8],
    /// The same for the means.
    pub y2: u8,
}

impl Side {
    /// What is outside of the picture, with samples of this value.
    pub fn outside(value: u8) -> Self {
        Side { luma: [value; 16], chroma: [[value; 8]; 2], modes: [BlockMode::Mean; 4], filled: [0; 8], y2: 0 }
    }
}

/// All there is around a macroblock.
#[derive(Clone, Copy)]
pub struct Around<'a> {
    pub above: &'a Side,
    pub left: &'a Side,
    /// The samples above and to the left of it, by plane.
    pub corner: [u8; 3],
    /// The luma samples above the next macroblock.
    pub beside: [u8; 4],
    /// Whether there are macroblocks above and to the left.
    pub inside: (bool, bool),
}

/// What a quantizer stands for.
pub struct Quantizer {
    luma: Steps,
    y2: Steps,
    chroma: Steps,
    lambda: i64,
    /// The same for sums of absolute differences.
    quick_lambda: f32,
}

impl Quantizer {
    pub fn new(index: u8) -> Self {
        let (dc, ac) = (DC_FACTORS[usize::from(index)], AC_FACTORS[usize::from(index)]);
        // Measured over photos and drawings: less makes files larger at the same
        // PSNR, more at the same SSIM.
        let lambda = 0.28 * f32::from(ac) * f32::from(ac);
        Quantizer {
            luma: Steps::new([dc, ac], false),
            y2: Steps::new([dc * 2, (i32::from(ac) * 155 / 100).max(8) as i16], true),
            chroma: Steps::new([dc.min(132), ac], false),
            lambda: lambda as i64,
            quick_lambda: lambda.sqrt() * 0.02,
        }
    }
}

/// How many ways to predict are tried to the end, after a quick look at all.
#[derive(Clone, Copy, Debug)]
pub struct Tries {
    /// For each 4x4 block, up to eight. With none a macroblock always has one mode.
    pub blocks: usize,
    /// For the whole of the luma and for the chroma, up to four. With none all
    /// macroblocks take the mean, without a look at the others.
    pub whole: usize,
}

const WHOLE_MODES: [WholeMode; 4] =
    [WholeMode::Mean, WholeMode::Vertical, WholeMode::Horizontal, WholeMode::Gradient];

/// The decisions that say how blocks are predicted (11.2, 11.3).
pub fn whole_mode_path(mode: WholeMode) -> [(bool, u8); 3] {
    let (first, second) = match mode {
        WholeMode::Mean => (false, (false, 163)),
        WholeMode::Vertical => (false, (true, 163)),
        WholeMode::Horizontal => (true, (false, 128)),
        WholeMode::Gradient => (true, (true, 128)),
    };
    [(true, 145), (first, 156), second]
}

pub fn chroma_mode_path(mode: WholeMode) -> &'static [(bool, u8)] {
    match mode {
        WholeMode::Mean => &[(false, 142)],
        WholeMode::Vertical => &[(true, 142), (false, 114)],
        WholeMode::Horizontal => &[(true, 142), (true, 114), (false, 183)],
        WholeMode::Gradient => &[(true, 142), (true, 114), (true, 183)],
    }
}

/// The same for a block, with the number of the probability.
pub fn block_mode_path(mode: BlockMode) -> &'static [(bool, u8)] {
    match mode {
        BlockMode::Mean => &[(false, 0)],
        BlockMode::Gradient => &[(true, 0), (false, 1)],
        BlockMode::Vertical => &[(true, 0), (true, 1), (false, 2)],
        BlockMode::Horizontal => &[(true, 0), (true, 1), (true, 2), (false, 3), (false, 4)],
        BlockMode::RightDown => &[(true, 0), (true, 1), (true, 2), (false, 3), (true, 4), (false, 5)],
        BlockMode::VerticalRight => &[(true, 0), (true, 1), (true, 2), (false, 3), (true, 4), (true, 5)],
        BlockMode::LeftDown => &[(true, 0), (true, 1), (true, 2), (true, 3), (false, 6)],
        BlockMode::VerticalLeft => &[(true, 0), (true, 1), (true, 2), (true, 3), (true, 6), (false, 7)],
        BlockMode::HorizontalDown => {
            &[(true, 0), (true, 1), (true, 2), (true, 3), (true, 6), (true, 7), (false, 8)]
        }
        BlockMode::HorizontalUp => {
            &[(true, 0), (true, 1), (true, 2), (true, 3), (true, 6), (true, 7), (true, 8)]
        }
    }
}

/// What the mode of a block costs, by those above and to the left.
static BLOCK_MODE_PRICES: LazyLock<[[[u16; 10]; 10]; 10]> = LazyLock::new(|| {
    std::array::from_fn(|above| {
        std::array::from_fn(|left| {
            BlockMode::ALL.map(|mode| {
                let p = &KEY_BLOCK_MODES[above][left];
                block_mode_path(mode).iter().map(|&(bit, node)| price(bit, p[usize::from(node)])).sum::<u32>() as u16
            })
        })
    })
});

fn sum_of(path: &[(bool, u8)]) -> i64 {
    path.iter().map(|&(bit, p)| i64::from(price(bit, p))).sum()
}

/// The luma of a macroblock in which each block has a mode of its own.
struct InBlocks {
    modes: [BlockMode; 16],
    /// As a decoder has them, before the loop filter.
    samples: [[u8; 16]; 16],
    chosen: [Chosen; 16],
}

/// A way to code the luma or the chroma of a macroblock.
struct Whole<const N: usize> {
    mode: WholeMode,
    guess: [[u8; 16]; N],
    /// Those of the means come last, if there are any.
    blocks: [Chosen; 16],
    y2: Chosen,
    score: i64,
}

/// Codes macroblocks of a picture, one after the other.
pub struct Coder<'a> {
    pub quantizer: &'a Quantizer,
    pub prices: &'a TokenPrices,
    pub tries: Tries,
}

/// Four blocks of coefficients in rows, made of those chosen.
fn values_of(blocks: &[Chosen], steps: &Steps) -> [Block; 4] {
    std::array::from_fn(|i| steps.multiply(&in_rows(&blocks[i].values)))
}

/// The samples around the luma of a macroblock, with room for its own from
/// [`LUMA_AT`] on.
fn luma_area(around: &Around) -> [u8; 17 * LUMA_STRIDE] {
    let mut area = [0; 17 * LUMA_STRIDE];
    area[LUMA_AT - LUMA_STRIDE..][..16].copy_from_slice(&around.above.luma);
    area[LUMA_AT - LUMA_STRIDE - 1] = around.corner[0];
    for (y, &left) in around.left.luma.iter().enumerate() {
        area[LUMA_AT + y * LUMA_STRIDE - 1] = left;
    }
    area
}

const LUMA_STRIDE: usize = 32;
const LUMA_AT: usize = LUMA_STRIDE + 8;

/// The same for each plane of chroma.
fn chroma_areas(around: &Around) -> [[u8; 9 * CHROMA_STRIDE]; 2] {
    std::array::from_fn(|plane| {
        let mut area = [0; 9 * CHROMA_STRIDE];
        area[CHROMA_AT - CHROMA_STRIDE..][..8].copy_from_slice(&around.above.chroma[plane]);
        area[CHROMA_AT - CHROMA_STRIDE - 1] = around.corner[1 + plane];
        for (y, &left) in around.left.chroma[plane].iter().enumerate() {
            area[CHROMA_AT + y * CHROMA_STRIDE - 1] = left;
        }
        area
    })
}

const CHROMA_STRIDE: usize = 16;
const CHROMA_AT: usize = CHROMA_STRIDE + 4;

/// A macroblock that nobody sees, in the way that takes the fewest bits. What it
/// leaves is the same on all sides.
pub fn code_hidden(around: &Around) -> (Choice, Side) {
    let mut luma = luma_area(around);
    predict_whole::<16>(&mut luma, LUMA_STRIDE, LUMA_AT, WholeMode::Mean, around.inside);
    let chroma = chroma_areas(around).map(|mut area| {
        predict_whole::<8>(&mut area, CHROMA_STRIDE, CHROMA_AT, WholeMode::Mean, around.inside);
        [area[CHROMA_AT]; 8]
    });
    let choice = Choice {
        luma: Some(WholeMode::Mean),
        blocks: [BlockMode::Mean; 16],
        chroma: WholeMode::Mean,
        is_empty: true,
        segment: 0,
    };
    (choice, Side { luma: [luma[LUMA_AT]; 16], chroma, ..Side::outside(0) })
}

impl Coder<'_> {
    fn judge(&self) -> Judge<'_> {
        Judge { prices: self.prices, lambda: self.quantizer.lambda }
    }

    /// Codes the macroblock `source`: its tokens go on the tape. Returns what it
    /// leaves for the one below and the one to the right too.
    pub fn code(&self, source: &Samples, around: &Around, tape: &mut Vec<Decision>) -> (Choice, Side, Side) {
        let whole = self.whole_luma(source, around);
        let blocks =
            if self.tries.blocks == 0 { None } else { self.luma_by_blocks(source, around, whole.score) };
        let chroma = self.chroma(source, around);
        let mut done: Samples = [[0; 16]; 24];
        let mut choice =
            Choice { luma: None, blocks: [BlockMode::Mean; 16], chroma: chroma.mode, is_empty: false, segment: 0 };
        let (mut below, mut right) = (*around.above, *around.left);
        let start = tape.len();
        let mut is_filled = false;
        let mut put = |values: &Block, first: usize, kind: usize, above: &mut u8, left: &mut u8| {
            let filled = put_block(tape, values, first, kind, *above + *left);
            is_filled |= filled;
            (*above, *left) = (filled.into(), filled.into());
        };
        let chosen = if let Some(InBlocks { modes, samples, chosen }) = &blocks {
            choice.blocks = *modes;
            done[..16].copy_from_slice(samples);
            below.modes = [12, 13, 14, 15].map(|i| modes[i]);
            right.modes = [3, 7, 11, 15].map(|i| modes[i]);
            chosen
        } else {
            choice.luma = Some(whole.mode);
            let mode = BlockMode::of_whole(whole.mode);
            choice.blocks = [mode; 16];
            (below.modes, right.modes) = ([mode; 4], [mode; 4]);
            put(&whole.y2.values, 0, Y2, &mut below.y2, &mut right.y2);
            let means = inverse_y2(&self.quantizer.y2.multiply(&in_rows(&whole.y2.values)));
            for row in 0..4 {
                let mut blocks = values_of(&whole.blocks[4 * row..], &self.quantizer.luma);
                blocks.iter_mut().zip(&means[4 * row..]).for_each(|(block, &mean)| block[0] = mean);
                let lines: &mut [[u8; 16]; 4] = done[4 * row..].first_chunk_mut().expect("four lines");
                lines.copy_from_slice(&whole.guess[4 * row..][..4]);
                add(&blocks, lines);
            }
            &whole.blocks
        };
        let (first, kind) = if blocks.is_some() { (0, LUMA) } else { (1, AFTER_Y2) };
        for (i, block) in chosen.iter().enumerate() {
            put(&block.values, first, kind, &mut below.filled[i % 4], &mut right.filled[i / 4]);
        }
        for plane in 0..2 {
            for i in 0..4 {
                let (row, column) = (i / 2, i % 2);
                let values = &chroma.blocks[4 * row + 2 * plane + column].values;
                let (above, left) = (4 + 2 * plane + column, 4 + 2 * plane + row);
                put(values, 0, CHROMA, &mut below.filled[above], &mut right.filled[left]);
            }
        }
        if !is_filled {
            tape.truncate(start);
            choice.is_empty = true;
        }
        for row in 0..2 {
            let lines: &mut [[u8; 16]; 4] = done[16 + 4 * row..].first_chunk_mut().expect("four lines");
            lines.copy_from_slice(&chroma.guess[4 * row..][..4]);
            add(&values_of(&chroma.blocks[4 * row..], &self.quantizer.chroma), lines);
        }
        below.luma = done[15];
        right.luma = std::array::from_fn(|y| done[y][15]);
        for plane in 0..2 {
            below.chroma[plane] = std::array::from_fn(|x| done[23][8 * plane + x]);
            right.chroma[plane] = std::array::from_fn(|y| done[16 + y][8 * plane + 7]);
        }
        (choice, below, right)
    }

    fn whole_modes(&self) -> [WholeMode; 4] {
        if self.tries.whole == 0 { [WholeMode::Mean; 4] } else { WHOLE_MODES }
    }

    /// The best way with one mode for all of the luma.
    fn whole_luma(&self, source: &Samples, around: &Around) -> Whole<16> {
        const STRIDE: usize = LUMA_STRIDE;
        const AT: usize = LUMA_AT;
        let judge = self.judge();
        let mut area = luma_area(around);
        let mut best: Option<Whole<16>> = None;
        let mut found = Found::default();
        let mut order = self.whole_modes().map(|mode| {
            predict_whole::<16>(&mut area, STRIDE, AT, mode, around.inside);
            let sum = satd::<16>(Area::new(source.as_flattened(), 16), Area::new(&area[AT..], STRIDE), 16);
            (sum as f32 * 16.0 + sum_of(&whole_mode_path(mode)) as f32 * self.quantizer.quick_lambda, mode)
        });
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, mode) in &order[..self.tries.whole.max(1)] {
            predict_whole::<16>(&mut area, STRIDE, AT, mode, around.inside);
            let guess: [[u8; 16]; 16] =
                std::array::from_fn(|y| *area[AT + y * STRIDE..].first_chunk().expect("16 samples"));
            let mut prepared = [Prepared::default(); 16];
            for (row, prepared) in prepared.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let lines = [0, 1, 2, 3].map(|y| 4 * row + y);
                let (source, guess) = (lines.map(|y| &source[y]), lines.map(|y| &guess[y]));
                *prepared = avx2::run(Forward { source, guess, steps: &self.quantizer.luma });
            }
            let mut means = [0; 16];
            means.iter_mut().zip(&mut prepared).for_each(|(mean, prepared)| *mean = prepared.take_mean());
            let means = Prepared::new(forward_y2(&means), &self.quantizer.y2);
            judge.choose(&means, &self.quantizer.y2, Y2, 0, around.above.y2 + around.left.y2, &mut found);
            let y2 = found.collect(&means);
            let mut score = found.score + judge.lambda * sum_of(&whole_mode_path(mode));
            let (mut above, mut left) = (around.above.filled, around.left.filled);
            let mut blocks = [Chosen::default(); 16];
            for (i, (chosen, prepared)) in blocks.iter_mut().zip(&prepared).enumerate() {
                let (above, left) = (&mut above[i % 4], &mut left[i / 4]);
                judge.choose(prepared, &self.quantizer.luma, AFTER_Y2, 1, *above + *left, &mut found);
                *chosen = found.collect(prepared);
                (*above, *left) = (chosen.is_filled.into(), chosen.is_filled.into());
                score += found.score;
            }
            if best.as_ref().is_none_or(|best| score < best.score) {
                best = Some(Whole { mode, guess, blocks, y2, score });
            }
        }
        best.expect("four modes")
    }

    /// The best way with a mode for each block, if it is better than `limit`.
    fn luma_by_blocks(
        &self,
        source: &Samples,
        around: &Around,
        limit: i64,
    ) -> Option<InBlocks> {
        let judge = self.judge();
        let steps = &self.quantizer.luma;
        let mut done = [[0u8; 16]; 16];
        let mut modes = [BlockMode::Mean; 16];
        let mut chosen = [Chosen::default(); 16];
        let mut found = [Found::default(); 2];
        let (mut filled_above, mut filled_left) = (around.above.filled, around.left.filled);
        let mut score = judge.lambda * i64::from(price(false, 145));
        for i in 0..16 {
            let (row, column) = (i / 4, i % 4);
            let (x, y) = (4 * column, 4 * row);
            // The nine samples above, from the corner on. Those behind the end are
            // above the next macroblock for all rows (12.3).
            let mut above = [0; 9];
            above[0] = match (row, column) {
                (0, 0) => around.corner[0],
                (0, _) => around.above.luma[x - 1],
                (_, 0) => around.left.luma[y - 1],
                _ => done[y - 1][x - 1],
            };
            let line = if row == 0 { &around.above.luma } else { &done[y - 1] };
            above[1..5].copy_from_slice(&line[x..x + 4]);
            if column < 3 {
                above[5..].copy_from_slice(&line[x + 4..x + 8]);
            } else {
                above[5..].copy_from_slice(&around.beside);
            }
            let left: [u8; 4] =
                std::array::from_fn(|n| if column == 0 { around.left.luma[y + n] } else { done[y + n][x - 1] });
            let block: [[u8; 4]; 4] =
                std::array::from_fn(|n| *source[y + n][x..].first_chunk().expect("4 samples"));
            let mode_above = if row == 0 { around.above.modes[column] } else { modes[i - 4] };
            let mode_left = if column == 0 { around.left.modes[row] } else { modes[i - 1] };
            let prices = &BLOCK_MODE_PRICES[mode_above as usize][mode_left as usize];

            let guesses = all_guesses(&above, &left);
            let candidates = self.candidates(&block, &guesses, prices);
            let context = filled_above[column] + filled_left[row];
            let sources = block.map(|four| [four; 4]);
            let (mut block_score, mut best) = (i64::MAX, 0);
            let mut chosen_block = (0, Prepared::default());
            for (n, four) in candidates.as_chunks::<4>().0.iter().enumerate() {
                if 4 * n >= self.tries.blocks {
                    break;
                }
                let lines = guesses.each_ref().map(|line| four.map(|mode| line[mode & 15]));
                let prepared = avx2::run(Forward {
                    source: sources.each_ref().map(|line| line.as_flattened().as_array().expect("four of four")),
                    guess: lines.each_ref().map(|line| line.as_flattened().as_array().expect("four of four")),
                    steps,
                });
                for (prepared, &mode) in prepared.iter().zip(four).take(self.tries.blocks - 4 * n) {
                    // Into the one of the two that is not the best so far.
                    let place = &mut found[1 - best];
                    judge.choose(prepared, steps, LUMA, 0, context, place);
                    let score = place.score + judge.lambda * i64::from(prices[mode]);
                    if score < block_score {
                        (block_score, best) = (score, 1 - best);
                        chosen_block = (mode, *prepared);
                    }
                }
            }
            let (mode, prepared) = &chosen_block;
            let one = found[best].collect(prepared);
            score += block_score;
            if score >= limit {
                return None;
            }
            modes[i] = BlockMode::ALL[*mode];
            chosen[i] = one;
            (filled_above[column], filled_left[row]) = (one.is_filled.into(), one.is_filled.into());
            let mut samples = guesses.each_ref().map(|line| line[*mode]);
            if one.is_filled {
                add_one(&steps.multiply(&in_rows(&one.values)), &mut samples);
            }
            for (line, samples) in done[y..].iter_mut().zip(&samples) {
                line[x..x + 4].copy_from_slice(samples);
            }
        }
        Some(InBlocks { modes, samples: done, chosen })
    }

    /// The most likely modes, the first of them in front: as many as are tried.
    fn candidates(&self, block: &[[u8; 4]; 4], guesses: &Guesses, prices: &[u16; 10]) -> [usize; 8] {
        let same = block.map(|four| [four; 16]);
        let sums = satd_of_blocks(same.each_ref(), guesses.each_ref());
        // The number of the mode in the lowest bits.
        let mut keys: [u32; 10] = std::array::from_fn(|i| {
            let cost = sums[i] * 16 + (f32::from(prices[i]) * self.quantizer.quick_lambda) as u32;
            cost << 4 | i as u32
        });
        let mut modes = [0; 8];
        for mode in modes.iter_mut().take(self.tries.blocks) {
            let least = keys.iter().fold(u32::MAX, |least, &key| least.min(key));
            *mode = (least & 15) as usize;
            keys[(*mode).min(9)] = u32::MAX;
        }
        modes
    }

    fn chroma(&self, source: &Samples, around: &Around) -> Whole<8> {
        const STRIDE: usize = CHROMA_STRIDE;
        const AT: usize = CHROMA_AT;
        let judge = self.judge();
        let mut areas = chroma_areas(around);
        let mut best: Option<Whole<8>> = None;
        let mut found = Found::default();
        let mut order = self.whole_modes().map(|mode| {
            let mut sum = 0;
            for (plane, area) in areas.iter_mut().enumerate() {
                predict_whole::<8>(area, STRIDE, AT, mode, around.inside);
                let source = Area::new(&source.as_flattened()[256 + 8 * plane..], 16);
                sum += satd::<8>(source, Area::new(&area[AT..], STRIDE), 8);
            }
            (sum as f32 * 16.0 + sum_of(chroma_mode_path(mode)) as f32 * self.quantizer.quick_lambda, mode)
        });
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, mode) in &order[..self.tries.whole.max(1)] {
            let mut guess = [[0; 16]; 8];
            for (plane, area) in areas.iter_mut().enumerate() {
                predict_whole::<8>(area, STRIDE, AT, mode, around.inside);
                for (y, line) in guess.iter_mut().enumerate() {
                    line[8 * plane..][..8].copy_from_slice(&area[AT + y * STRIDE..][..8]);
                }
            }
            let mut score = judge.lambda * sum_of(chroma_mode_path(mode));
            let (mut above, mut left) = (around.above.filled, around.left.filled);
            let mut blocks = [Chosen::default(); 16];
            for row in 0..2 {
                let lines = [0, 1, 2, 3].map(|y| 4 * row + y);
                let (source, guess) = (lines.map(|y| &source[16 + y]), lines.map(|y| &guess[y]));
                let steps = &self.quantizer.chroma;
                for (i, prepared) in avx2::run(Forward { source, guess, steps }).iter().enumerate() {
                    // The first four of them are luma.
                    let (above, left) = (&mut above[4 + i], &mut left[4 + i / 2 * 2 + row]);
                    judge.choose(prepared, steps, CHROMA, 0, *above + *left, &mut found);
                    let block = found.collect(prepared);
                    (*above, *left) = (block.is_filled.into(), block.is_filled.into());
                    score += found.score;
                    blocks[4 * row + i] = block;
                }
            }
            if best.as_ref().is_none_or(|best| score < best.score) {
                best = Some(Whole { mode, guess, blocks, y2: Chosen::default(), score });
            }
        }
        best.expect("four modes")
    }
}
