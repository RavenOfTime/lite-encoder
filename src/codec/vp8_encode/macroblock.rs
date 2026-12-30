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
    /// What a 256th of a bit is worth in a score.
    pub lambda: i64,
    /// The same for sums of absolute differences, of which each counts 16.
    pub quick_lambda: f32,
}

/// What 256ths of a bit are worth in the pictures of WebP files, as a part of the
/// square of the quantizer's step. Measured over photos and drawings: less makes
/// files larger at the same PSNR, more at the same SSIM.
const STILL: f32 = 0.28;

impl Quantizer {
    pub fn new(index: u8) -> Self {
        Self::with_worth(index, STILL)
    }

    /// The same with this instead of [`STILL`].
    pub fn with_worth(index: u8, worth: f32) -> Self {
        let (dc, ac) = (DC_FACTORS[usize::from(index)], AC_FACTORS[usize::from(index)]);
        let lambda = worth * f32::from(ac) * f32::from(ac);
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
    /// Give up on modes for each block when the first ones cost far more than their
    /// share of the limit.
    pub is_hasty: bool,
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

/// What it costs to say how a macroblock is predicted from what is around it, in
/// 256ths of a bit.
#[derive(Clone, Copy, Debug)]
pub struct IntraPrices {
    /// By mode.
    pub whole: [i64; 4],
    /// That each block of luma has its own.
    pub in_blocks: i64,
    pub chroma: [i64; 4],
    /// The modes of blocks, if they do not depend on those around.
    pub blocks: Option<[u16; 10]>,
}

impl Default for IntraPrices {
    /// Those of a key picture.
    fn default() -> Self {
        IntraPrices {
            whole: WHOLE_MODES.map(|mode| sum_of(&whole_mode_path(mode))),
            in_blocks: price(false, 145).into(),
            chroma: WHOLE_MODES.map(|mode| sum_of(chroma_mode_path(mode))),
            blocks: None,
        }
    }
}

/// The luma of a macroblock in which each block has a mode of its own.
struct InBlocks {
    modes: [BlockMode; 16],
    /// As a decoder has them, before the loop filter.
    samples: [[u8; 16]; 16],
    chosen: [Chosen; 16],
    score: i64,
}

/// A way to code the luma or the chroma of a macroblock.
struct Whole<const N: usize> {
    mode: WholeMode,
    guess: [[u8; 16]; N],
    blocks: [Chosen; 16],
    /// Those of the means, if there are any.
    y2: Chosen,
    score: i64,
}

/// What comes of the luma or the chroma after a prediction.
#[derive(Clone, Copy, Default)]
pub struct Rest {
    pub blocks: [Chosen; 16],
    pub y2: Chosen,
    pub score: i64,
    /// What the score would be without any coefficients, and without saying so.
    pub alone: i64,
}

/// All that is coded of a macroblock but how it is predicted.
#[derive(Clone)]
pub struct Body {
    /// The means of the luma blocks if they are on their own.
    pub y2: Option<Chosen>,
    pub luma: [Chosen; 16],
    /// Two rows of four: two blocks of Cb, two of Cr.
    pub chroma: [Chosen; 16],
    /// As a decoder has them, before the loop filter.
    pub samples: Samples,
}

impl Body {
    /// One without coefficients, that looks like what was guessed.
    pub fn empty(through_means: bool, samples: Samples) -> Self {
        let nothing = Rest::default();
        Body { y2: through_means.then_some(nothing.y2), luma: nothing.blocks, chroma: nothing.blocks, samples }
    }
}

/// A macroblock that is predicted from what is around it.
pub struct Intra {
    pub choice: Choice,
    pub body: Body,
}

/// Codes macroblocks of a picture, one after the other.
pub struct Coder<'a> {
    pub quantizer: &'a Quantizer,
    pub prices: &'a TokenPrices,
    pub modes: &'a IntraPrices,
    pub tries: Tries,
}

/// Four blocks of coefficients in rows, made of those chosen.
fn values_of(blocks: &[Chosen], steps: &Steps) -> [Block; 4] {
    std::array::from_fn(|i| steps.multiply(&in_rows(&blocks[i].values)))
}

/// Puts the coefficients of a macroblock on the tape. `below` and `right` have what
/// is above it and to the left, and get what it leaves on these sides. Returns
/// whether there are any; if not, the tape is as before.
pub fn put_coefficients(body: &Body, tape: &mut Vec<Decision>, below: &mut Side, right: &mut Side) -> bool {
    let start = tape.len();
    let mut is_filled = false;
    let mut put = |values: &Block, first: usize, kind: usize, above: &mut u8, left: &mut u8| {
        let filled = put_block(tape, values, first, kind, *above + *left);
        is_filled |= filled;
        (*above, *left) = (filled.into(), filled.into());
    };
    if let Some(y2) = &body.y2 {
        put(&y2.values, 0, Y2, &mut below.y2, &mut right.y2);
    }
    let (first, kind) = if body.y2.is_some() { (1, AFTER_Y2) } else { (0, LUMA) };
    for (i, block) in body.luma.iter().enumerate() {
        put(&block.values, first, kind, &mut below.filled[i % 4], &mut right.filled[i / 4]);
    }
    for plane in 0..2 {
        for i in 0..4 {
            let (row, column) = (i / 2, i % 2);
            let values = &body.chroma[4 * row + 2 * plane + column].values;
            let (above, left) = (4 + 2 * plane + column, 4 + 2 * plane + row);
            put(values, 0, CHROMA, &mut below.filled[above], &mut right.filled[left]);
        }
    }
    if !is_filled {
        tape.truncate(start);
    }
    is_filled
}

impl Side {
    /// Takes over the samples at the lower end of a macroblock.
    pub fn take_lowest(&mut self, samples: &Samples) {
        self.luma = samples[15];
        self.chroma = [0, 1].map(|plane| std::array::from_fn(|x| samples[23][8 * plane + x]));
    }

    /// And those at its right end.
    pub fn take_rightmost(&mut self, samples: &Samples) {
        self.luma = std::array::from_fn(|y| samples[y][15]);
        self.chroma = [0, 1].map(|plane| std::array::from_fn(|y| samples[16 + y][8 * plane + 7]));
    }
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
        let Intra { mut choice, body } = self.intra(source, around, i64::MAX).expect("there is no limit");
        let (mut below, mut right) = (*around.above, *around.left);
        below.modes = [12, 13, 14, 15].map(|i| choice.blocks[i]);
        right.modes = [3, 7, 11, 15].map(|i| choice.blocks[i]);
        choice.is_empty = !put_coefficients(&body, tape, &mut below, &mut right);
        below.take_lowest(&body.samples);
        right.take_rightmost(&body.samples);
        (choice, below, right)
    }

    /// The best way to code it from what is around it, if that is better than `limit`.
    pub fn intra(&self, source: &Samples, around: &Around, limit: i64) -> Option<Intra> {
        let whole = self.whole_luma(source, around);
        let most = whole.score.min(limit);
        let blocks = if self.tries.blocks == 0 { None } else { self.luma_by_blocks(source, around, most) };
        if blocks.is_none() && whole.score >= limit {
            return None;
        }
        let chroma = self.chroma(source, around);
        let mut choice =
            Choice { luma: None, blocks: [BlockMode::Mean; 16], chroma: chroma.mode, is_empty: false, segment: 0 };
        let score = chroma.score + blocks.as_ref().map_or(whole.score, |blocks| blocks.score);
        if score >= limit {
            return None;
        }
        let mut samples: Samples = [[0; 16]; 24];
        let (y2, luma) = if let Some(InBlocks { modes, samples: done, chosen, .. }) = blocks {
            choice.blocks = modes;
            samples[..16].copy_from_slice(&done);
            (None, chosen)
        } else {
            choice.luma = Some(whole.mode);
            choice.blocks = [BlockMode::of_whole(whole.mode); 16];
            self.rebuild_luma(&whole.guess, Some(&whole.y2), &whole.blocks, &mut samples);
            (Some(whole.y2), whole.blocks)
        };
        self.rebuild_chroma(&chroma.guess, &chroma.blocks, &mut samples);
        Some(Intra { choice, body: Body { y2, luma, chroma: chroma.blocks, samples } })
    }

    /// Adds what is coded to what was guessed.
    pub fn rebuild_luma(
        &self,
        guess: &[[u8; 16]; 16],
        y2: Option<&Chosen>,
        chosen: &[Chosen; 16],
        samples: &mut Samples,
    ) {
        let means = y2.map(|y2| inverse_y2(&self.quantizer.y2.multiply(&in_rows(&y2.values))));
        for row in 0..4 {
            let mut blocks = values_of(&chosen[4 * row..], &self.quantizer.luma);
            if let Some(means) = &means {
                blocks.iter_mut().zip(&means[4 * row..]).for_each(|(block, &mean)| block[0] = mean);
            }
            let lines: &mut [[u8; 16]; 4] = samples[4 * row..].first_chunk_mut().expect("four lines");
            lines.copy_from_slice(&guess[4 * row..][..4]);
            add(&blocks, lines);
        }
    }

    pub fn rebuild_chroma(&self, guess: &[[u8; 16]; 8], chosen: &[Chosen; 16], samples: &mut Samples) {
        for row in 0..2 {
            let lines: &mut [[u8; 16]; 4] = samples[16 + 4 * row..].first_chunk_mut().expect("four lines");
            lines.copy_from_slice(&guess[4 * row..][..4]);
            add(&values_of(&chosen[4 * row..], &self.quantizer.chroma), lines);
        }
    }

    /// The coefficients of the luma after this guess. Without `through_means` each
    /// block keeps its own mean. `None` if both the score and that without any
    /// coefficients reach `limit`.
    pub fn rest_of_luma(
        &self,
        source: &[[u8; 16]; 16],
        guess: &[[u8; 16]; 16],
        around: &Around,
        through_means: bool,
        limit: i64,
    ) -> Option<Rest> {
        let judge = self.judge();
        let mut found = Found::default();
        let mut prepared = [Prepared::default(); 16];
        for (row, to) in prepared.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let lines = [0, 1, 2, 3].map(|y| 4 * row + y);
            let (source, guess) = (lines.map(|y| &source[y]), lines.map(|y| &guess[y]));
            avx2::run(Forward { source, guess, steps: &self.quantizer.luma, to });
        }
        let mut rest = Rest::default();
        let (first, kind) = if through_means { (1, AFTER_Y2) } else { (0, LUMA) };
        if through_means {
            let mut means = [0; 16];
            means.iter_mut().zip(&mut prepared).for_each(|(mean, prepared)| *mean = prepared.take_mean());
            let means = Prepared::new(forward_y2(&means), &self.quantizer.y2);
            judge.choose(&means, &self.quantizer.y2, Y2, 0, around.above.y2 + around.left.y2, &mut found);
            rest.y2 = found.collect(&means);
            rest.score = found.score;
            rest.alone = means.error(&self.quantizer.y2);
        }
        let (mut above, mut left) = (around.above.filled, around.left.filled);
        // What the blocks that are not done yet take at least.
        let steps = &self.quantizer.luma;
        let mut to_come: i64 = if limit == i64::MAX { 0 } else { prepared.iter().map(|prepared| judge.least(prepared, steps, kind, first)).sum() };
        for (i, (chosen, prepared)) in rest.blocks.iter_mut().zip(&prepared).enumerate() {
            if rest.score.min(rest.alone) + to_come >= limit {
                return None;
            }
            if limit < i64::MAX {
                to_come -= judge.least(prepared, steps, kind, first);
            }
            let (above, left) = (&mut above[i % 4], &mut left[i / 4]);
            judge.choose(prepared, &self.quantizer.luma, kind, first, *above + *left, &mut found);
            *chosen = found.collect(prepared);
            (*above, *left) = (chosen.is_filled.into(), chosen.is_filled.into());
            rest.score += found.score;
            rest.alone += prepared.error(&self.quantizer.luma);
        }
        Some(rest)
    }

    /// The same for the chroma: eight lines, with Cb to the left.
    pub fn rest_of_chroma(&self, source: &[[u8; 16]; 8], guess: &[[u8; 16]; 8], around: &Around) -> Rest {
        let judge = self.judge();
        let mut found = Found::default();
        let mut rest = Rest::default();
        let mut prepared = [Prepared::default(); 4];
        let (mut above, mut left) = (around.above.filled, around.left.filled);
        for row in 0..2 {
            let lines = [0, 1, 2, 3].map(|y| 4 * row + y);
            let (source, guess) = (lines.map(|y| &source[y]), lines.map(|y| &guess[y]));
            let steps = &self.quantizer.chroma;
            avx2::run(Forward { source, guess, steps, to: &mut prepared });
            for (i, prepared) in prepared.iter().enumerate() {
                // The first four of them are luma.
                let (above, left) = (&mut above[4 + i], &mut left[4 + i / 2 * 2 + row]);
                judge.choose(prepared, steps, CHROMA, 0, *above + *left, &mut found);
                let block = found.collect(prepared);
                (*above, *left) = (block.is_filled.into(), block.is_filled.into());
                rest.score += found.score;
                rest.alone += prepared.error(steps);
                rest.blocks[4 * row + i] = block;
            }
        }
        rest
    }

    fn whole_modes(&self) -> [WholeMode; 4] {
        if self.tries.whole == 0 { [WholeMode::Mean; 4] } else { WHOLE_MODES }
    }

    /// What the best mode for all of the luma looks like: absolute errors after a
    /// transform, 16 for each, and the bits.
    pub fn look_at_whole(&self, source: &Samples, around: &Around) -> f32 {
        let mut area = luma_area(around);
        let looks = WHOLE_MODES.map(|mode| {
            predict_whole::<16>(&mut area, LUMA_STRIDE, LUMA_AT, mode, around.inside);
            let there = Area::new(&area[LUMA_AT..], LUMA_STRIDE);
            let sum = satd::<16>(Area::new(source.as_flattened(), 16), there, 16);
            sum as f32 * 16.0 + self.modes.whole[mode as usize] as f32 * self.quantizer.quick_lambda
        });
        looks.into_iter().fold(f32::INFINITY, f32::min)
    }

    /// The best way with one mode for all of the luma.
    fn whole_luma(&self, source: &Samples, around: &Around) -> Whole<16> {
        const STRIDE: usize = LUMA_STRIDE;
        const AT: usize = LUMA_AT;
        let mut area = luma_area(around);
        let mut best: Option<Whole<16>> = None;
        let mut order = self.whole_modes().map(|mode| {
            predict_whole::<16>(&mut area, STRIDE, AT, mode, around.inside);
            let sum = satd::<16>(Area::new(source.as_flattened(), 16), Area::new(&area[AT..], STRIDE), 16);
            (sum as f32 * 16.0 + self.modes.whole[mode as usize] as f32 * self.quantizer.quick_lambda, mode)
        });
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, mode) in &order[..self.tries.whole.max(1)] {
            predict_whole::<16>(&mut area, STRIDE, AT, mode, around.inside);
            let guess: [[u8; 16]; 16] =
                std::array::from_fn(|y| *area[AT + y * STRIDE..].first_chunk().expect("16 samples"));
            let least = best.as_ref().map_or(i64::MAX, |best| best.score);
            let source = source.first_chunk().expect("16 of 24");
            let Some(rest) = self.rest_of_luma(source, &guess, around, true, least) else { continue };
            let Rest { blocks, y2, score, .. } = rest;
            let score = score + self.quantizer.lambda * self.modes.whole[mode as usize];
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
        let mut score = judge.lambda * self.modes.in_blocks;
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
            let around_it = &BLOCK_MODE_PRICES[mode_above as usize][mode_left as usize];
            let prices = self.modes.blocks.as_ref().unwrap_or(around_it);

            let guesses = all_guesses(&above, &left);
            let candidates = self.candidates(&block, &guesses, prices);
            let context = filled_above[column] + filled_left[row];
            let sources = block.map(|four| [four; 4]);
            let (mut block_score, mut best) = (i64::MAX, 0);
            let mut chosen_block = (0, Prepared::default());
            let mut prepared = [Prepared::default(); 4];
            for (n, four) in candidates.as_chunks::<4>().0.iter().enumerate() {
                if 4 * n >= self.tries.blocks {
                    break;
                }
                let lines = guesses.each_ref().map(|line| four.map(|mode| line[mode & 15]));
                avx2::run(Forward {
                    source: sources.each_ref().map(|line| line.as_flattened().as_array().expect("four of four")),
                    guess: lines.each_ref().map(|line| line.as_flattened().as_array().expect("four of four")),
                    steps,
                    to: &mut prepared,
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
            if score >= limit || self.tries.is_hasty && score / (i as i64 + 6) > limit / 21 {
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
        Some(InBlocks { modes, samples: done, chosen, score })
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
        let mut areas = chroma_areas(around);
        let mut best: Option<Whole<8>> = None;
        let mut order = self.whole_modes().map(|mode| {
            let mut sum = 0;
            for (plane, area) in areas.iter_mut().enumerate() {
                predict_whole::<8>(area, STRIDE, AT, mode, around.inside);
                let source = Area::new(&source.as_flattened()[256 + 8 * plane..], 16);
                sum += satd::<8>(source, Area::new(&area[AT..], STRIDE), 8);
            }
            (sum as f32 * 16.0 + self.modes.chroma[mode as usize] as f32 * self.quantizer.quick_lambda, mode)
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
            let Rest { blocks, score, .. } =
                self.rest_of_chroma(source.last_chunk().expect("8 of 24"), &guess, around);
            let score = score + self.quantizer.lambda * self.modes.chroma[mode as usize];
            if best.as_ref().is_none_or(|best| score < best.score) {
                best = Some(Whole { mode, guess, blocks, y2: Chosen::default(), score });
            }
        }
        best.expect("four modes")
    }
}
