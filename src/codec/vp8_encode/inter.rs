//! One macroblock of a picture that can be predicted from others.
//!
//! All ways to do that are looked at in a hurry first, by how much is left after a
//! transform and what the vectors cost. Those that look best are coded to the end,
//! and what is best then is kept.

use std::sync::Arc;

use super::interp::{predict_chroma, predict_luma};
use super::macroblock::{
    block_mode_path, chroma_mode_path, Body, Choice, Coder, Intra, IntraPrices, Quantizer, Samples, Around,
};
use super::places::{Prices, CHROMA_MODES, FILLED, LUMA_MODES};
use super::search::{ByPart, Found as Start, Ledger, Search, Wanted};
use super::tokens::TokenPrices;
use super::tries::Tries;
use super::vectors::{
    is_near_enough, part_context, say_mode, say_parts, say_reference, say_vector, Bounds, Mode, Near,
    Neighbour, Parts, Vectors,
};
use crate::avx2::{self, Kernel};
use crate::codec::encode_common::guide::Guide;
use crate::codec::encode_common::plane::{Mv, Picture};
use crate::codec::vp8::modes::WholeMode;

/// The probabilities of the modes of blocks in a picture that is no key picture. They
/// never change (16.1).
const BLOCK_MODES: [u8; 9] = [120, 90, 79, 133, 87, 85, 80, 111, 151];

/// Says how a macroblock between others is predicted from what is around it (16.1).
pub fn say_intra(choice: &Choice, say: &mut impl FnMut(u16, bool)) {
    say_luma_mode(choice.luma, say);
    if choice.luma.is_none() {
        for &mode in &choice.blocks {
            block_mode_path(mode).iter().for_each(|&(bit, node)| say(BLOCK_MODES[usize::from(node)].into(), bit));
        }
    }
    say_chroma_mode(choice.chroma, say);
}

fn say_luma_mode(mode: Option<WholeMode>, say: &mut impl FnMut(u16, bool)) {
    let path: &[(u16, bool)] = match mode {
        Some(WholeMode::Mean) => &[(0, false)],
        Some(WholeMode::Vertical) => &[(0, true), (1, false), (2, false)],
        Some(WholeMode::Horizontal) => &[(0, true), (1, false), (2, true)],
        Some(WholeMode::Gradient) => &[(0, true), (1, true), (3, false)],
        None => &[(0, true), (1, true), (3, true)],
    };
    path.iter().for_each(|&(node, bit)| say(LUMA_MODES + node, bit));
}

fn say_chroma_mode(mode: WholeMode, say: &mut impl FnMut(u16, bool)) {
    // The tree is that of key pictures, with other probabilities.
    (CHROMA_MODES..).zip(chroma_mode_path(mode)).for_each(|(number, &(bit, _))| say(number, bit));
}

/// What `said` costs.
fn sum(prices: &Prices, said: impl FnOnce(&mut dyn FnMut(u16, bool))) -> u32 {
    let mut sum = 0;
    said(&mut |number, bit| sum += prices.of(number, bit));
    sum
}

/// What it costs to say intra modes in a picture between others.
pub fn intra_prices(prices: &Prices) -> IntraPrices {
    const MODES: [WholeMode; 4] =
        [WholeMode::Mean, WholeMode::Vertical, WholeMode::Horizontal, WholeMode::Gradient];
    let luma = |mode| i64::from(sum(prices, |mut say| say_luma_mode(mode, &mut say)));
    let block = |mode| {
        let path = block_mode_path(mode).iter();
        path.map(|&(bit, node)| prices.of(BLOCK_MODES[usize::from(node)].into(), bit)).sum::<u32>() as u16
    };
    IntraPrices {
        whole: MODES.map(|mode| luma(Some(mode))),
        in_blocks: luma(None),
        chroma: MODES.map(|mode| sum(prices, |mut say| say_chroma_mode(mode, &mut say)).into()),
        blocks: Some(crate::codec::vp8::modes::BlockMode::ALL.map(block)),
    }
}

/// How a macroblock is predicted from another picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Way {
    /// 1 to 3 for the last picture, golden and altref.
    pub reference: u8,
    pub mode: Mode,
    pub vectors: Vectors,
}

/// One that was looked at.
#[derive(Clone, Copy)]
struct Candidate {
    way: Way,
    /// What it takes to say it, in 256ths of a bit.
    bits: u32,
    /// What it looks like: errors after a transform, and the bits.
    cost: f32,
}

/// How a macroblock was coded in the end.
pub enum Outcome {
    Intra(Choice, Body),
    Inter(Way, Body),
}

/// One that was coded to the end.
struct Tried {
    score: i64,
    body: Body,
    /// Whether there is nothing but the prediction.
    is_empty: bool,
}

/// What the macroblocks around one leave for its vectors.
#[derive(Clone, Copy)]
pub struct Beside<'a> {
    /// Those above, to the left, and above that one.
    pub around: [Neighbour; 3],
    /// The vectors of the blocks next to it, above and to the left.
    pub above: &'a [Mv; 4],
    pub left: &'a [Mv; 4],
}

/// What all macroblocks of a picture have in common.
pub struct Common {
    /// In macroblocks.
    pub size: (usize, usize),
    pub references: [Option<Arc<Picture>>; 3],
    /// Where macroblocks probably came from in them.
    pub guides: [Option<Arc<Guide>>; 3],
    /// For which references vectors point the other way, by their numbers.
    pub turned: [bool; 4],
    pub tokens: Box<TokenPrices>,
    pub prices: Prices,
    pub intra: IntraPrices,
    pub tries: Tries,
}

/// Where the vectors of the blocks around are in the ledger, if they may be taken
/// over, and where no motion is.
struct Known {
    above: [Option<usize>; 4],
    left: [Option<usize>; 4],
    zero: Option<usize>,
}

/// For each part the number of the vector that is best with its price, and the cost.
struct Best<'a, P> {
    errors: &'a [ByPart],
    prices: P,
}

impl<P: Iterator<Item = u16>> Kernel for Best<'_, P> {
    type Output = ([u16; 32], ByPart);

    #[inline(always)]
    fn run(self) -> ([u16; 32], ByPart) {
        let (mut which, mut costs) = ([0; 32], [u16::MAX; 32]);
        for ((i, errors), price) in (0u16..).zip(self.errors).zip(self.prices) {
            let mut new = *errors;
            new.iter_mut().for_each(|cost| *cost = cost.saturating_add(price));
            for ((which, cost), &new) in which.iter_mut().zip(&costs).zip(&new) {
                *which = if new < *cost { i } else { *which };
            }
            costs.iter_mut().zip(&new).for_each(|(cost, &new)| *cost = (*cost).min(new));
        }
        (which, costs)
    }
}

/// Decides about one macroblock.
pub struct Decider<'a> {
    pub common: &'a Common,
    pub quantizer: &'a Quantizer,
    pub at: (usize, usize),
    pub source: &'a Samples,
    pub around: Around<'a>,
    pub beside: Beside<'a>,
    bounds: Bounds,
    /// By reference.
    near: [Near; 4],
    /// What a 256th of a bit is worth in absolute errors.
    worth: f32,
}

impl<'a> Decider<'a> {
    pub fn new(
        common: &'a Common,
        quantizer: &'a Quantizer,
        at: (usize, usize),
        source: &'a Samples,
        around: Around<'a>,
        beside: Beside<'a>,
    ) -> Self {
        let bounds = Bounds::new(at, common.size);
        let near = std::array::from_fn(|reference| match reference {
            0 => Near::default(),
            _ => Near::find(&beside.around, &common.turned, reference as u8, &bounds),
        });
        let worth = quantizer.quick_lambda / 16.0;
        Decider { common, quantizer, at, source, around, beside, bounds, near, worth }
    }

    fn coder(&self) -> Coder<'a> {
        Coder {
            quantizer: self.quantizer,
            prices: &self.common.tokens,
            modes: &self.common.intra,
            tries: self.common.tries.between,
        }
    }

    /// Says how a macroblock is predicted, from its reference on.
    pub fn say(&self, way: &Way, say: &mut impl FnMut(u16, bool)) {
        let near = &self.near[usize::from(way.reference)];
        say_reference(way.reference, say);
        say_mode(&near.weights, way.mode, say);
        match &way.vectors {
            Vectors::One(mv) if way.mode == Mode::New => say_vector(*mv, near.best, say),
            Vectors::One(_) => {}
            Vectors::Several(parts, all) => {
                say_parts((*parts, all), near.best, (self.beside.above, self.beside.left), &self.common.prices, say);
            }
        }
    }

    fn bits(&self, way: &Way) -> u32 {
        let mut sum = 0;
        self.say(way, &mut |number, bit| sum += self.common.prices.of(number, bit));
        sum
    }

    fn candidate(&self, way: Way, error: f32) -> Candidate {
        let bits = self.bits(&way);
        Candidate { way, bits, cost: error + self.worth * bits as f32 }
    }

    /// `ledgers` are room for what is tried in each reference.
    pub fn decide(&self, ledgers: &mut [Ledger; 4]) -> Outcome {
        let tries = &self.common.tries;
        if let Some(reference) = tries.still {
            let way = Way { reference, mode: Mode::Zero, vectors: Vectors::One(Mv::ZERO) };
            if tries.is_echo {
                let picture = self.common.references[usize::from(reference) - 1].as_ref();
                let picture = picture.expect("the one that is shown");
                let mut samples: Samples = [[0; 16]; 24];
                predict_luma(samples.first_chunk_mut().expect("16 of 24"), picture, self.at, &way.vectors);
                predict_chroma(samples.last_chunk_mut().expect("8 of 24"), picture, self.at, &way.vectors);
                return Outcome::Inter(way, Body::empty(true, samples));
            }
            let Tried { body, .. } = self.try_out(&self.candidate(way, 0.0), i64::MAX).expect("there is no limit");
            return Outcome::Inter(way, body);
        }
        ledgers.iter_mut().for_each(Ledger::clear);
        let wanted = Wanted::new(self.source.as_flattened().first_chunk().expect("the first 256 of 384"));
        let mut found: Vec<Candidate> = Vec::with_capacity(20);
        let mut skip_golden = false;
        let searches: [Option<Search>; 4] = std::array::from_fn(|reference| {
            let from = self.common.references[reference.checked_sub(1)?].as_ref()?;
            Some(self.search(&wanted, from, reference))
        });
        let all = || (1..).zip(&searches[1..]).filter_map(|(i, search)| Some((i, search.as_ref()?)));
        for (i, search) in all() {
            // Few macroblocks are best predicted from golden, and those are close
            // together.
            let is_golden_near = self.beside.around.iter().any(|neighbour| neighbour.reference == 2);
            if i == 2 && !is_golden_near && found.iter().any(|c| c.cost < tries.golden_from * self.unit()) {
                skip_golden = true;
                continue;
            }
            let near = &self.near[i];
            let known = [(Mode::Zero, Mv::ZERO), (Mode::Nearest, near.nearest), (Mode::Near, near.near)];
            for (n, &(mode, mv)) in known.iter().enumerate() {
                if known[..n].iter().any(|&(_, other)| other == mv) {
                    continue;
                }
                let error = search.error(&mut ledgers[i], mv);
                found.push(self.candidate(Way { reference: i as u8, mode, vectors: Vectors::One(mv) }, error));
            }
        }
        let best = |found: &[Candidate]| *found.iter().min_by(|a, b| a.cost.total_cmp(&b.cost)).expect("no motion at least");
        // Where next to nothing is left there is nothing to look for.
        let first = best(&found);
        let is_easy = first.cost < tries.easy * self.unit();
        // Nor where what is left is not worth its bits.
        let mut early = None;
        if first.cost < tries.empty_from * self.unit() {
            let tried = self.try_out(&first, i64::MAX).expect("there is no limit");
            if tried.is_empty {
                return Outcome::Inter(first.way, tried.body);
            }
            early = Some((first.way, tried));
        }
        let [above, left, _] = self.beside.around.map(|neighbour| neighbour.mv);
        let mut starts: [Option<Start>; 4] = [None; 4];
        for (i, search) in all().filter(|&(i, _)| !is_easy && !(skip_golden && i == 2)) {
            let guide = self.common.guides[i - 1].as_ref();
            let guided = guide.map_or(Mv::ZERO, |guide| guide.row(self.at.1)[self.at.0]);
            let near = &self.near[i];
            starts[i] = Some(search.begin(&[near.nearest, near.near, guided, Mv::ZERO, above, left]));
        }
        for is_rough in [true, false] {
            let costs = starts.iter().flatten().map(|start| start.cost);
            let most = costs.fold(f32::INFINITY, f32::min) * tries.reference_spread;
            for (i, search) in all() {
                let Some(start) = starts[i].filter(|start| start.cost <= most) else { continue };
                if is_rough {
                    let near = search.walk(start, tries.reach);
                    let is_bad = near.cost > tries.far_from * self.unit();
                    starts[i] = Some(if is_bad { search.look_far(near, tries.reach) } else { near });
                    continue;
                }
                let mv = search.refine(&mut ledgers[i], start.mv, tries.reach).mv;
                let near = &self.near[i];
                let is_known = [Mv::ZERO, near.nearest, near.near].contains(&mv);
                if !is_known && is_near_enough(mv, near.best) {
                    let error = search.error(&mut ledgers[i], mv);
                    let way = Way { reference: i as u8, mode: Mode::New, vectors: Vectors::One(mv) };
                    found.push(self.candidate(way, error));
                }
            }
        }
        let whole = best(&found);
        if whole.cost > tries.divide_from * self.unit() {
            let i = usize::from(whole.way.reference);
            if let Some(search) = &searches[i] {
                self.divide(search, &mut ledgers[i], whole, &mut found);
            }
        }
        found.sort_by(|a, b| a.cost.total_cmp(&b.cost));

        let least = found[0].cost;
        let early_way = early.as_ref().map(|&(way, _)| way);
        let mut kept: Option<(Way, Tried)> = early;
        let count = if is_easy { tries.inter_if_easy } else { tries.inter };
        for candidate in found.iter().take(count).take_while(|c| c.cost <= least * tries.inter_spread) {
            if early_way == Some(candidate.way) {
                continue;
            }
            let limit = kept.as_ref().map_or(i64::MAX, |(_, tried)| tried.score);
            if let Some(tried) = self.try_out(candidate, limit) {
                kept = Some((candidate.way, tried));
            }
        }
        let (way, Tried { score, body, .. }) = kept.expect("the first has no limit");
        if !is_easy || tries.intra_if_easy {
            if let Some((choice, body)) = self.try_intra(least, score) {
                return Outcome::Intra(choice, body);
            }
        }
        Outcome::Inter(way, body)
    }

    /// What errors are counted in to tell large ones from small ones: some eight
    /// times the step of the quantizer.
    fn unit(&self) -> f32 {
        256.0 * 32.0 * self.worth
    }

    fn search<'b>(&'b self, wanted: &'b Wanted, from: &'b Picture, reference: usize) -> Search<'b> {
        Search {
            wanted,
            at: (16 * self.at.0 as i32, 16 * self.at.1 as i32),
            reference: from,
            best: self.near[reference].best,
            prices: &self.common.prices,
            worth: self.worth,
            bounds: self.bounds,
        }
    }

    /// Looks whether several vectors are better than the best one.
    fn divide(&self, search: &Search, ledger: &mut Ledger, whole: Candidate, found: &mut Vec<Candidate>) {
        let tries = &self.common.tries;
        let Vectors::One(mv) = whole.way.vectors else { return };
        let (above, left) = (self.beside.above, self.beside.left);
        search.divide(ledger, &[mv, above[0], above[3], left[0], left[3], Mv::ZERO], tries.reach);
        // What the blocks around have may be taken over.
        let mut known = |mv: Mv| {
            let is_allowed = self.bounds.has((mv.x.into(), mv.y.into()));
            is_allowed.then(|| search.try_out(ledger, mv))
        };
        let known = Known { above: above.map(&mut known), left: left.map(&mut known), zero: known(Mv::ZERO) };
        let (new, costs) = self.best_by_part(ledger, whole.way.reference);
        for parts in [Parts::Rows, Parts::Columns, Parts::Quarters, Parts::Sixteenths] {
            let Some(all) = self.choose_parts(ledger, &known, (&new, &costs), parts) else { continue };
            if all.iter().all(|&i| i == all[0]) {
                continue;
            }
            let error: u32 = all.iter().enumerate().map(|(block, &i)| u32::from(ledger.errors[i][block])).sum();
            let vectors = Vectors::Several(parts, all.map(|i| ledger.vectors[i]));
            found.push(self.candidate(Way { reference: whole.way.reference, mode: Mode::Split, vectors }, error as f32));
        }
    }

    /// For every part of a macroblock the vector in the ledger that is best if it has
    /// to be said in full, and what it costs then.
    fn best_by_part(&self, ledger: &Ledger, reference: u8) -> ([u16; 32], ByPart) {
        let best = self.near[usize::from(reference)].best;
        let price = |mv: &Mv| match is_near_enough(*mv, best) {
            true => (self.worth * self.common.prices.vector(*mv, best) as f32).min(20000.0) as u16,
            false => u16::MAX,
        };
        avx2::run(Best { errors: &ledger.errors, prices: ledger.vectors.iter().map(price) })
    }

    /// The best vectors in the ledger for each block if the macroblock is divided like
    /// this. `new` has the best ones to say in full.
    fn choose_parts(
        &self,
        ledger: &Ledger,
        known: &Known,
        new: (&[u16; 32], &ByPart),
        parts: Parts,
    ) -> Option<[usize; 16]> {
        let (wide, high) = parts.size();
        let mut all = [0; 16];
        for (n, &block) in parts.first().iter().enumerate() {
            let left = if block % 4 == 0 { known.left[block / 4] } else { Some(all[block - 1]) };
            let above = if block < 4 { known.above[block] } else { Some(all[block - 4]) };
            let vector = |i: Option<usize>, outside: Mv| i.map_or(outside, |i| ledger.vectors[i]);
            let prices = &self.common.prices.parts[part_context(
                vector(left, self.beside.left[block / 4]),
                vector(above, self.beside.above[block % 4]),
            )];
            let price = |way: usize| self.worth * prices[way] as f32;
            let part = parts.number(n);
            let mut best = (f32::INFINITY, 0);
            if new.1[part] < u16::MAX {
                best = (f32::from(new.1[part]) + price(3), new.0[part].into());
            }
            for (way, i) in [left, above, known.zero].into_iter().enumerate() {
                let Some(i) = i else { continue };
                let error = f32::from(ledger.errors[i][part]);
                if error < best.0 {
                    let cost = error + price(way);
                    if cost < best.0 {
                        best = (cost, i);
                    }
                }
            }
            if best.0 == f32::INFINITY {
                return None;
            }
            for row in 0..high {
                all[block + 4 * row..][..wide].fill(best.1);
            }
        }
        Some(all)
    }

    /// Codes the macroblock in one way, if that is better than `limit`.
    fn try_out(&self, candidate: &Candidate, limit: i64) -> Option<Tried> {
        let Candidate { way, bits, .. } = candidate;
        let picture = self.common.references[usize::from(way.reference) - 1].as_ref()?;
        let coder = self.coder();
        let lambda = self.quantizer.lambda;
        let said = |is_empty: bool| lambda * i64::from(bits + self.common.prices.of(FILLED, is_empty));
        let mut luma = [[0; 16]; 16];
        predict_luma(&mut luma, picture, self.at, &way.vectors);
        let through_means = way.mode != Mode::Split;
        let source = self.source.first_chunk().expect("16 of 24");
        let limit_of_luma = limit - said(true).min(said(false));
        let rest = coder.rest_of_luma(source, &luma, &self.around, through_means, limit_of_luma)?;
        let mut chroma = [[0; 16]; 8];
        predict_chroma(&mut chroma, picture, self.at, &way.vectors);
        let rest_of_chroma = coder.rest_of_chroma(self.source.last_chunk().expect("8 of 24"), &chroma, &self.around);
        let filled = rest.score + rest_of_chroma.score + said(false);
        let alone = rest.alone + rest_of_chroma.alone + said(true);
        if filled.min(alone) >= limit {
            return None;
        }
        let mut samples: Samples = [[0; 16]; 24];
        let is_empty = alone <= filled;
        let body = if is_empty {
            samples[..16].copy_from_slice(&luma);
            samples[16..].copy_from_slice(&chroma);
            Body::empty(through_means, samples)
        } else {
            let y2 = through_means.then_some(rest.y2);
            coder.rebuild_luma(&luma, y2.as_ref(), &rest.blocks, &mut samples);
            coder.rebuild_chroma(&chroma, &rest_of_chroma.blocks, &mut samples);
            Body { y2, luma: rest.blocks, chroma: rest_of_chroma.blocks, samples }
        };
        Some(Tried { score: filled.min(alone), body, is_empty })
    }

    /// Codes it from what is around it if that looks as if it could be better than
    /// `limit`, and is. `least` is what the best vector costs.
    fn try_intra(&self, least: f32, limit: i64) -> Option<(Choice, Body)> {
        let coder = self.coder();
        let looks = coder.look_at_whole(self.source, &self.around) / 16.0;
        if looks > least * self.common.tries.intra_spread {
            return None;
        }
        let prices = &self.common.prices;
        let said = i64::from(prices.of(super::places::INTRA, false) + prices.of(FILLED, false));
        let Intra { choice, body } = coder.intra(self.source, &self.around, limit - self.quantizer.lambda * said)?;
        Some((choice, body))
    }
}
