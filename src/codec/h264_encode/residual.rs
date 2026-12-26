//! Coding the difference between a macroblock and its prediction: transform,
//! quantising, choosing which coefficients are worth their bits, and the
//! reconstruction a decoder will make of it.

use super::arith::BIT;
use super::cabac::{BlockPrices, Prices};
use super::cavlc::{BitCounter, Pattern, TokenTable};
use super::cost::ssd;
use super::macroblock::{Counts, BLOCK_ORDER};
use super::transform::{
    add_chroma, add_luma, forward, forward_chroma_dc, forward_luma_dc, inverse, legal,
    residual_chroma, residual_luma, Blocks, Quantiser, ONE, ZIGZAG,
};
use super::residual8::blocks_of;
use super::transform8;
use super::trellis::{gain, optimise, Pending};
use crate::codec::h264::mb::chroma_qp;

/// A macroblock's coded luma. Levels are in scan order, blocks in raster
/// order.
#[derive(Debug, Clone)]
pub(super) struct LumaCoded {
    /// The DC values of an Intra_16x16 macroblock, which are then missing
    /// from the blocks.
    pub(super) dc: Option<[i16; 16]>,
    pub(super) levels: [[i16; 16]; 16],
    pub(super) counts: [u8; 16],
    /// Whether it went through the 8x8 transform. Then the levels are in
    /// `wide_levels`.
    pub(super) wide: bool,
    pub(super) wide_levels: [[i16; 64]; 4],
    /// One bit per 8x8 block that has coefficients.
    pub(super) pattern: u8,
    /// Bits for the coefficients, in parts of [`BIT`].
    pub(super) bits: u32,
    /// What a decoder shows, before deblocking.
    pub(super) samples: [u8; 256],
    /// Squared error of `samples`, and of the prediction alone.
    pub(super) error: u32,
    pub(super) plain_error: u32,
}

/// A macroblock's coded chroma: blocks 0 to 3 are Cb, 4 to 7 Cr.
#[derive(Debug, Clone)]
pub(super) struct ChromaCoded {
    pub(super) dc: [[i16; 4]; 2],
    pub(super) levels: [[i16; 16]; 8],
    pub(super) counts: [u8; 8],
    /// 0 for nothing, 1 for DC values only, 2 for everything.
    pub(super) pattern: u8,
    pub(super) bits: u32,
    pub(super) samples: [[u8; 64]; 2],
    pub(super) error: u32,
    pub(super) plain_error: u32,
}

impl LumaCoded {
    pub(super) const EMPTY: LumaCoded = LumaCoded {
        dc: None,
        levels: [[0; 16]; 16],
        counts: [0; 16],
        wide: false,
        wide_levels: [[0; 64]; 4],
        pattern: 0,
        bits: 0,
        samples: [0; 256],
        error: 0,
        plain_error: 0,
    };

    /// One bit per 4x4 block, set where the transform block it lies in has
    /// coefficients.
    pub(super) fn filled(&self) -> u16 {
        if self.wide {
            let coded = (0..4).filter(|group| self.pattern >> group & 1 == 1);
            return coded.fold(0, |filled, group| filled | 0x33 << blocks_of(group)[0]);
        }
        self.counts.iter().rev().fold(0, |filled, &count| filled << 1 | u16::from(count != 0))
    }

    /// The prediction itself, with nothing coded.
    pub(super) fn set_plain(&mut self, source: &[u8; 256], prediction: &[u8; 256]) {
        self.dc = None;
        self.wide = false;
        self.counts = [0; 16];
        self.pattern = 0;
        self.bits = 0;
        self.samples = *prediction;
        self.error = ssd(source, prediction);
        self.plain_error = self.error;
    }
}

impl ChromaCoded {
    pub(super) const EMPTY: ChromaCoded = ChromaCoded {
        dc: [[0; 4]; 2],
        levels: [[0; 16]; 8],
        counts: [0; 8],
        pattern: 0,
        bits: 0,
        samples: [[0; 64]; 2],
        error: 0,
        plain_error: 0,
    };

    pub(super) fn set_plain(&mut self, source: &[[u8; 64]; 2], prediction: &[[u8; 64]; 2], coder: &ResidualCoder) {
        self.counts = [0; 8];
        self.pattern = 0;
        self.bits = 0;
        self.samples = *prediction;
        self.error = coder.weigh_chroma(chroma_error(source, prediction));
        self.plain_error = self.error;
    }
}

fn chroma_error(a: &[[u8; 64]; 2], b: &[[u8; 64]; 2]) -> u32 {
    ssd(&a[0], &b[0]) + ssd(&a[1], &b[1])
}

/// One coded 4x4 block.
#[derive(Debug, Clone, Copy)]
pub(super) struct Coded4x4 {
    pub(super) levels: [i16; 16],
    pub(super) count: u8,
    /// In parts of [`BIT`].
    pub(super) bits: u32,
    /// Whether a decoder has to accept it.
    pub(super) legal: bool,
}

/// What the bits of coefficients cost in the macroblock being coded.
pub(super) enum Costs {
    Cavlc(BitCounter),
    /// Prices as the contexts stand.
    Cabac(Box<Prices>),
}

/// What decides the cost of one block.
#[derive(Clone, Copy)]
pub(super) enum Slot<'a> {
    /// `first` is the first position the block can code.
    Cavlc { counter: BitCounter, table: TokenTable, first: usize },
    /// `flag` holds the prices of `coded_block_flag` being 0 and 1.
    Cabac { prices: &'a BlockPrices<16>, flag: [u32; 2] },
}

impl Costs {
    /// For a luma block that holds all of its coefficients.
    #[inline(always)]
    pub(super) fn luma(&self, counts: &Counts, block: usize, intra: bool) -> Slot<'_> {
        match self {
            Costs::Cavlc(counter) => {
                Slot::Cavlc { counter: *counter, table: counts.luma_table(block), first: 0 }
            }
            Costs::Cabac(prices) => {
                let flag = prices.luma.flag(counts.luma_increment(block, intra));
                Slot::Cabac { prices: &prices.luma, flag }
            }
        }
    }

    /// For a luma block of an Intra_16x16 macroblock.
    fn luma_ac(&self, counts: &Counts, block: usize) -> Slot<'_> {
        match self {
            Costs::Cavlc(counter) => {
                Slot::Cavlc { counter: *counter, table: counts.luma_table(block), first: 1 }
            }
            Costs::Cabac(prices) => {
                let flag = prices.luma_ac.flag(counts.luma_increment(block, true));
                Slot::Cabac { prices: &prices.luma_ac, flag }
            }
        }
    }

    /// For the DC values of an Intra_16x16 macroblock.
    fn luma_dc(&self, counts: &Counts) -> Slot<'_> {
        match self {
            Costs::Cavlc(counter) => {
                Slot::Cavlc { counter: *counter, table: counts.luma_table(0), first: 0 }
            }
            Costs::Cabac(prices) => {
                let flag = prices.luma_dc.flag(counts.dc_increment(0, true));
                Slot::Cabac { prices: &prices.luma_dc, flag }
            }
        }
    }

    fn chroma_dc(&self, counts: &Counts, component: usize, intra: bool) -> Slot<'_> {
        match self {
            Costs::Cavlc(counter) => {
                Slot::Cavlc { counter: *counter, table: TokenTable::CHROMA_DC, first: 0 }
            }
            Costs::Cabac(prices) => {
                let flag = prices.chroma_dc.flag(counts.dc_increment(1 + component, intra));
                Slot::Cabac { prices: &prices.chroma_dc, flag }
            }
        }
    }

    /// `block` counts through both components.
    fn chroma_ac(&self, counts: &Counts, block: usize, intra: bool) -> Slot<'_> {
        let (component, block) = (block / 4, block % 4);
        match self {
            Costs::Cavlc(counter) => {
                let table = counts.chroma_table(component, block);
                Slot::Cavlc { counter: *counter, table, first: 1 }
            }
            Costs::Cabac(prices) => {
                let flag = prices.chroma_ac.flag(counts.chroma_increment(component, block, intra));
                Slot::Cabac { prices: &prices.chroma_ac, flag }
            }
        }
    }
}

impl Slot<'_> {
    /// The price of a block without coefficients.
    #[inline(always)]
    pub(super) fn empty(&self) -> u32 {
        match self {
            Slot::Cavlc { table, .. } => BIT * BitCounter::empty(*table),
            Slot::Cabac { flag, .. } => flag[0],
        }
    }
}

/// Quantises a DC value that went through the second transform.
fn set_dc(block: &mut Pending<16>, i: usize, q: &Quantiser, coefficient: i32) {
    block.exact[i] = q.exact_dc(coefficient);
    block.levels[i] = q.round(block.exact[i]) * coefficient.signum() as i16;
    block.mask |= u64::from(block.levels[i] != 0) << i;
}

/// The positions of the bits that are set.
#[inline(always)]
fn ones(mask: u16) -> impl Iterator<Item = usize> {
    let mut rest = u32::from(mask);
    std::iter::from_fn(move || {
        let i = rest.trailing_zeros() as usize;
        rest &= rest.wrapping_sub(1);
        (i < 16).then_some(i)
    })
}

/// How the residual of one picture is coded.
#[derive(Debug, Clone)]
pub(super) struct ResidualCoder {
    /// For intra and for inter macroblocks.
    luma: [Quantiser; 2],
    chroma: [Quantiser; 2],
    pub(super) wide: [transform8::Quantiser; 2],
    /// What a bit is worth in luma and in chroma, in squared level steps of
    /// `ONE * ONE` parts.
    pub(super) luma_price: i64,
    chroma_price: i64,
    /// What an error in chroma counts against one in luma, in parts of 256.
    chroma_weight: u32,
    /// Whether each level is weighed against its bits.
    pub(super) weigh: bool,
    /// Squared differences below which an inter block quantises to nothing,
    /// in luma and chroma.
    silent: [u32; 2],
}

/// Rounding offsets for intra and inter residuals when levels are not weighed
/// one by one: a third and a sixth of a step, the values the standard's model
/// software made common. Below half a step because small levels cost more
/// bits than the error they remove is worth.
const PLAIN_ROUNDING: [i32; 2] = [ONE / 3, ONE / 6];
/// The same when they are weighed afterwards, which needs the doubtful ones
/// to be there first.
const WEIGHED_ROUNDING: [i32; 2] = [ONE * 7 / 16, ONE * 3 / 8];

/// What an error in chroma counts against one in luma, on top of what its
/// finer quantizer at high QP (table 8-15) asks for. Eyes see little detail in
/// colour, but at 1 flat areas fell into blocks of different tints from QP 38
/// on. 1.5 costs 2 % of the bits at the same luma, and saves 18 % at the same
/// chroma.
const CHROMA_WEIGHT: f64 = 1.5;

/// Most bits that dropping a level of 1, and making a larger one smaller by
/// 1, are expected to free. Dropping one can free a dozen, but seldom does.
const MOST_FREED: [i64; 2] = [6, 3];

/// Whether an error saved is worth these bits, in parts of [`BIT`], at this
/// price per bit.
#[inline(always)]
pub(super) fn pays(saved: i64, bits: i64, price: i64) -> bool {
    saved * i64::from(BIT) > price * bits
}

impl ResidualCoder {
    /// `lambda` is the price of a bit in squared sample differences.
    pub(super) fn new(qp: u8, lambda: f64, weigh: bool) -> Self {
        let chroma_qp = chroma_qp(qp, 0);
        let chroma_weight = CHROMA_WEIGHT * 2f64.powf(f64::from(qp - chroma_qp) / 3.0);
        let rounding = if weigh { WEIGHED_ROUNDING } else { PLAIN_ROUNDING };
        // One level step in a transform without scaling: 0.625 at QP 0,
        // doubling every 6.
        let step = |qp: u8| 0.625 * 2f64.powf(f64::from(qp) / 6.0);
        let price = |qp: u8| (lambda / step(qp).powi(2) * f64::from(ONE * ONE)) as i64;
        let silent = |qp: u8| {
            let least = step(qp) * f64::from(ONE - rounding[1]) / f64::from(ONE);
            least.powi(2) as u32
        };
        ResidualCoder {
            luma: rounding.map(|r| Quantiser::new(qp, r)),
            chroma: rounding.map(|r| Quantiser::new(chroma_qp, r)),
            wide: rounding.map(|r| transform8::Quantiser::new(qp, r)),
            luma_price: price(qp),
            chroma_price: (price(chroma_qp) as f64 / chroma_weight) as i64,
            chroma_weight: (chroma_weight * 256.0) as u32,
            weigh,
            silent: [silent(qp), silent(chroma_qp)],
        }
    }

    /// The bits of a block, after dropping or shrinking the levels that cost
    /// more bits than the error they save, and that saving. The bits come in
    /// parts of [`BIT`].
    #[inline]
    pub(super) fn settle(&self, block: &mut Pending<16>, slot: Slot<'_>, price: i64) -> (u32, i64) {
        let empty = slot.empty();
        if block.mask == 0 {
            return (empty, 0);
        }
        let (bits, saved) = match slot {
            Slot::Cavlc { counter, table, first } => {
                let table = (table, first);
                let (bits, saved) = self.settle_cavlc(block, counter, table, price);
                (BIT * bits, saved)
            }
            Slot::Cabac { prices, flag } => {
                let bits = match self.weigh {
                    true => optimise(prices, block, price),
                    false => prices.count(&block.levels, block.mask),
                };
                (flag[1] + bits, block.saved())
            }
        };
        if self.weigh && !pays(saved, bits as i64 - i64::from(empty), price) {
            *block = Pending::EMPTY;
            return (empty, 0);
        }
        (bits, saved)
    }

    /// [`Self::settle`] for CAVLC.
    ///
    /// Every attempt counts the block's real bits, from the highest
    /// coefficient down: those are the smallest and cost the longest runs.
    /// This is the idea of rate-distortion optimised quantising, one level at
    /// a time instead of over a whole trellis.
    #[inline]
    fn settle_cavlc(
        &self,
        block: &mut Pending<16>,
        counter: BitCounter,
        (table, first): (TokenTable, usize),
        price: i64,
    ) -> (u32, i64) {
        let count = |block: &Pending<16>| {
            let pattern = Pattern { mask: (block.mask >> first) as u32, first, table };
            i64::from(counter.count(&block.levels, pattern))
        };
        let one = i64::from(ONE);
        let mut bits = count(block);
        let mut saved = 0;
        let mut rest = block.mask;
        while rest != 0 {
            let position = 63 - rest.leading_zeros();
            rest ^= 1 << position;
            let at = position as usize & 15;
            let level = block.levels[at];
            saved += gain(block.exact[at], level.unsigned_abs());
            // The error that taking one step off adds. Counting again is only
            // worth it when the bits that could free would pay for it.
            let size = i64::from(level.abs()) * one;
            let added = one * (2 * (i64::from(block.exact[at]) - size) + one);
            let freed = MOST_FREED[usize::from(size != one)];
            if !self.weigh || added > freed * price {
                continue;
            }
            let mask = block.mask;
            block.levels[at] = level - level.signum();
            if size == one {
                block.mask ^= 1 << position;
            }
            let fewer = count(block);
            if added < price * (bits - fewer) {
                bits = fewer;
                saved -= added;
            } else {
                block.levels[at] = level;
                block.mask = mask;
            }
        }
        (bits as u32, saved)
    }

    /// Takes block `b` out of the side-by-side layout. `mask` says where its
    /// levels are.
    #[inline]
    fn pending<const B: usize>(
        q: &Quantiser,
        c: &Blocks<B>,
        levels: &Blocks<B>,
        b: usize,
        mask: u16,
    ) -> Pending<16> {
        let mut block = Pending { mask: u64::from(mask), ..Pending::EMPTY };
        for i in ones(mask) {
            let position = ZIGZAG[i];
            block.levels[i] = levels[position][b];
            block.exact[i] = q.exact(c[position][b], position);
        }
        block
    }

    /// Puts the levels that `mask` had at first back after they changed.
    #[inline]
    fn put_back<const B: usize>(block: &[i16; 16], mask: u16, levels: &mut Blocks<B>, b: usize) {
        for i in ones(mask) {
            levels[ZIGZAG[i]][b] = block[i];
        }
    }

    /// Whether every coefficient of an inter macroblock with this prediction
    /// rounds to 0, so that there is nothing to code.
    pub(super) fn is_empty(
        &self,
        source: (&[u8; 256], &[[u8; 64]; 2]),
        prediction: (&[u8; 256], &[[u8; 64]; 2]),
    ) -> bool {
        // The transforms keep the energy of the difference. When all of it in
        // a single coefficient would not make a level, nothing does.
        let luma = ssd(source.0, prediction.0);
        let chroma = [0, 1].map(|c| ssd(&source.1[c], &prediction.1[c]));
        if luma < self.silent[0] && chroma.iter().all(|&error| error < self.silent[1]) {
            return true;
        }
        let mut c = residual_luma(source.0, prediction.0);
        forward(&mut c);
        let mut levels = [[0; 16]; 16];
        if self.luma[1].quantise(&c, 0, &mut levels) != [0; 16] {
            return false;
        }
        let mut c = residual_chroma(source.1, prediction.1);
        forward(&mut c);
        let mut levels = [[0; 8]; 16];
        let q = &self.chroma[1];
        q.quantise(&c, 1, &mut levels) == [0; 8]
            && [0, 4].into_iter().all(|first| {
                let dc = forward_chroma_dc(std::array::from_fn(|b| c[0][first + b]));
                dc.iter().all(|&dc| q.round(q.exact_dc(dc)) == 0)
            })
    }

    /// Codes the luma of an inter macroblock.
    pub(super) fn inter_luma(
        &self,
        source: &[u8; 256],
        prediction: &[u8; 256],
        (costs, counts): (&Costs, &Counts),
        out: &mut LumaCoded,
    ) {
        let q = &self.luma[1];
        let mut c = residual_luma(source, prediction);
        forward(&mut c);
        let mut levels = [[0; 16]; 16];
        let masks = q.quantise(&c, 0, &mut levels);
        out.set_plain(source, prediction);
        if masks == [0; 16] {
            return;
        }
        out.levels = [[0; 16]; 16];
        let mut counts = *counts;
        for (group, blocks) in BLOCK_ORDER.as_chunks::<4>().0.iter().enumerate() {
            if blocks.iter().all(|&b| masks[b] == 0) {
                continue;
            }
            // An 8x8 block is coded as a whole or not at all.
            let before = counts;
            let (mut bits, mut saved) = (0, 0);
            for &b in blocks {
                let mut block = Pending::EMPTY;
                if masks[b] != 0 {
                    block = Self::pending(q, &c, &levels, b, masks[b]);
                }
                let slot = costs.luma(&counts, b, false);
                let (block_bits, block_saved) = self.settle(&mut block, slot, self.luma_price);
                bits += block_bits;
                saved += block_saved;
                out.levels[b] = block.levels;
                out.counts[b] = block.count();
                counts.set_luma(b, block.count());
            }
            let empty = blocks.iter().all(|&b| out.counts[b] == 0);
            if empty || (self.weigh && !pays(saved, bits.into(), self.luma_price)) {
                counts = before;
                for &b in blocks {
                    out.counts[b] = 0;
                    out.levels[b] = [0; 16];
                    Self::put_back(&[0; 16], masks[b], &mut levels, b);
                }
                continue;
            }
            for &b in blocks {
                Self::put_back(&out.levels[b], masks[b], &mut levels, b);
            }
            out.pattern |= 1 << group;
            out.bits += bits;
        }
        if out.pattern != 0 {
            q.restore(&levels, &mut c);
            Self::finish_luma(source, prediction, &mut c, out);
        }
    }

    /// Codes the luma of an Intra_16x16 macroblock.
    pub(super) fn intra_luma(
        &self,
        source: &[u8; 256],
        prediction: &[u8; 256],
        (costs, counts): (&Costs, &Counts),
        out: &mut LumaCoded,
    ) {
        let q = &self.luma[0];
        let mut c = residual_luma(source, prediction);
        forward(&mut c);
        let mut levels = [[0; 16]; 16];
        let masks = q.quantise(&c, 1, &mut levels);
        out.set_plain(source, prediction);

        let coefficients = forward_luma_dc(&c[0]);
        let (dc, bits) = self.settle_dc(q, &coefficients, costs.luma_dc(counts));
        out.bits = bits;
        out.levels = [[0; 16]; 16];

        if masks != [0; 16] {
            // Either all sixteen blocks are coded or none.
            let mut counts = *counts;
            let (mut bits, mut saved) = (0, 0);
            for b in BLOCK_ORDER {
                let mut block = Pending::EMPTY;
                if masks[b] != 0 {
                    block = Self::pending(q, &c, &levels, b, masks[b]);
                }
                let slot = costs.luma_ac(&counts, b);
                let (block_bits, block_saved) = self.settle(&mut block, slot, self.luma_price);
                bits += block_bits;
                saved += block_saved;
                out.levels[b] = block.levels;
                out.counts[b] = block.count();
                counts.set_luma(b, block.count());
            }
            let empty = out.counts == [0; 16];
            if empty || (self.weigh && !pays(saved, bits.into(), self.luma_price)) {
                out.counts = [0; 16];
                out.levels = [[0; 16]; 16];
            } else {
                out.pattern = 15;
                out.bits += bits;
            }
        }
        out.dc = Some(dc);
        if out.pattern != 0 || dc != [0; 16] {
            for (b, (block, mask)) in out.levels.iter().zip(masks).enumerate() {
                Self::put_back(block, mask, &mut levels, b);
            }
            q.restore(&levels, &mut c);
            let mut raster = [0; 16];
            for (position, level) in ZIGZAG.into_iter().zip(dc) {
                raster[position] = level;
            }
            c[0] = q.restore_luma_dc(&raster);
            Self::finish_luma(source, prediction, &mut c, out);
        }
    }

    /// Codes one Intra_4x4 block with several predictions at once:
    /// `c[position][way]` holds the differences to the source, of which the
    /// first `ways` count. They come back as what a decoder adds to each
    /// prediction.
    pub(super) fn intra_4x4(&self, c: &mut Blocks<8>, ways: usize, slot: Slot<'_>) -> [Coded4x4; 8] {
        let q = &self.luma[0];
        let mut coded = [Coded4x4 { levels: [0; 16], count: 0, bits: 0, legal: true }; 8];
        forward(c);
        let mut levels = [[0; 8]; 16];
        let masks = q.quantise(c, 0, &mut levels);
        for (way, coded) in coded.iter_mut().enumerate().take(ways) {
            if masks[way] == 0 {
                coded.bits = slot.empty();
                continue;
            }
            let mut block = Self::pending(q, c, &levels, way, masks[way]);
            (coded.bits, _) = self.settle(&mut block, slot, self.luma_price);
            (coded.levels, coded.count) = (block.levels, block.count());
            Self::put_back(&block.levels, masks[way], &mut levels, way);
        }
        q.restore(&levels, c);
        for (coded, legal) in coded.iter_mut().zip(legal(c)) {
            coded.legal = legal;
        }
        inverse(c);
        coded
    }

    /// Quantises transformed DC values. The input is in raster order.
    fn settle_dc(&self, q: &Quantiser, coefficients: &[i32; 16], slot: Slot<'_>) -> ([i16; 16], u32) {
        let mut block = Pending::EMPTY;
        for (i, position) in ZIGZAG.into_iter().enumerate() {
            set_dc(&mut block, i, q, coefficients[position]);
        }
        let (bits, _) = self.settle(&mut block, slot, self.luma_price);
        (block.levels, bits)
    }

    /// From restored coefficients to samples and their error.
    fn finish_luma(source: &[u8; 256], prediction: &[u8; 256], c: &mut Blocks<16>, out: &mut LumaCoded) {
        if legal(c) != [true; 16] {
            // Not a stream a decoder has to accept: never the best choice.
            out.error = u32::MAX;
            return;
        }
        inverse(c);
        add_luma(prediction, c, &mut out.samples);
        out.error = ssd(source, &out.samples);
    }

    /// The error of both chroma blocks, as it counts beside that of luma.
    fn weigh_chroma(&self, error: u32) -> u32 {
        ((u64::from(error) * u64::from(self.chroma_weight)) >> 8) as u32
    }

    /// Codes both chroma blocks of a macroblock.
    pub(super) fn chroma(
        &self,
        source: &[[u8; 64]; 2],
        prediction: &[[u8; 64]; 2],
        intra: bool,
        (costs, counts): (&Costs, &Counts),
        out: &mut ChromaCoded,
    ) {
        let q = &self.chroma[usize::from(!intra)];
        let mut c = residual_chroma(source, prediction);
        forward(&mut c);
        let mut levels = [[0; 8]; 16];
        let masks = q.quantise(&c, 1, &mut levels);
        out.set_plain(source, prediction, self);

        // The four DC values of each component go through a second transform.
        let mut dc_bits = 0;
        for component in 0..2 {
            let first = component * 4;
            let coefficients = forward_chroma_dc(std::array::from_fn(|b| c[0][first + b]));
            let slot = costs.chroma_dc(counts, component, intra);
            let (dc, bits) = self.settle_chroma_dc(q, &coefficients, slot);
            out.dc[component] = dc;
            dc_bits += bits;
        }

        let mut ac_bits = 0;
        if masks != [0; 8] {
            let mut counts = *counts;
            let mut saved = 0;
            for (b, mask) in masks.into_iter().enumerate() {
                let mut block = Pending::EMPTY;
                if mask != 0 {
                    block = Self::pending(q, &c, &levels, b, mask);
                }
                let slot = costs.chroma_ac(&counts, b, intra);
                let (block_bits, block_saved) = self.settle(&mut block, slot, self.chroma_price);
                ac_bits += block_bits;
                saved += block_saved;
                out.levels[b] = block.levels;
                out.counts[b] = block.count();
                counts.set_chroma(b / 4, b % 4, block.count());
            }
            let worth_it = !self.weigh || pays(saved, ac_bits.into(), self.chroma_price);
            if worth_it && out.counts != [0; 8] {
                out.pattern = 2;
            }
        }
        if out.pattern == 0 {
            out.counts = [0; 8];
            out.levels = [[0; 16]; 8];
            ac_bits = 0;
            if out.dc == [[0; 4]; 2] {
                return;
            }
            out.pattern = 1;
        }
        out.bits = dc_bits + ac_bits;

        for (b, (block, mask)) in out.levels.iter().zip(masks).enumerate() {
            Self::put_back(block, mask, &mut levels, b);
        }
        q.restore(&levels, &mut c);
        for component in 0..2 {
            let dc = q.restore_chroma_dc(out.dc[component]);
            c[0][component * 4..][..4].copy_from_slice(&dc);
        }
        if legal(&c) != [true; 8] {
            out.error = u32::MAX;
            return;
        }
        inverse(&mut c);
        add_chroma(prediction, &c, &mut out.samples);
        out.error = self.weigh_chroma(chroma_error(source, &out.samples));
    }

    /// Quantises the four transformed DC values of one component.
    fn settle_chroma_dc(&self, q: &Quantiser, coefficients: &[i32; 4], slot: Slot<'_>) -> ([i16; 4], u32) {
        let mut block = Pending::EMPTY;
        for (i, &c) in coefficients.iter().enumerate() {
            set_dc(&mut block, i, q, c);
        }
        let (bits, _) = self.settle(&mut block, slot, self.chroma_price);
        (*block.levels.first_chunk().expect("four of sixteen"), bits)
    }
}

#[cfg(test)]
mod tests {
    use super::super::arith::{Contexts, Start, Tally};
    use super::super::bits::Counter;
    use super::super::cabac;
    use super::super::macroblock::{write_residual, Around, Record};
    use super::super::transform::Blocks;
    use super::*;

    const ALONE: Around = Around { left: None, above: None, above_right: None, above_left: None };

    struct Random(u32);
    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }

        /// Samples up to `spread` away from 128.
        fn samples<const N: usize>(&mut self, spread: u32) -> [u8; N] {
            std::array::from_fn(|_| (128 + self.below(2 * spread + 1) - spread) as u8)
        }
    }

    /// Part of a level step can be a level in an intra block and nothing in an
    /// inter block, whose small levels are worth less.
    #[test]
    fn inter_blocks_round_down_more_than_intra_blocks() {
        // A flat difference of 3 is one coefficient of 12. A step is 20 at
        // QP 30, and 16 at QP 28.
        for (qp, weigh) in [(30, true), (28, false)] {
            // With bits for free, only the rounding is left.
            let coder = ResidualCoder::new(qp, 1e-9, weigh);
            let mut c: Blocks<8> = [[3; 8]; 16];
            let costs = Costs::Cavlc(BitCounter::new());
            let counts = Counts::new(&ALONE);
            let coded = coder.intra_4x4(&mut c, 1, costs.luma(&counts, 0, true));
            assert_eq!(coded[0].levels[0], 1);
            let mut out = LumaCoded::EMPTY;
            coder.inter_luma(&[103; 256], &[100; 256], (&costs, &counts), &mut out);
            assert_eq!((out.pattern, out.levels), (0, [[0; 16]; 16]));
        }
    }

    /// The bits that decisions are based on are those that get written.
    #[test]
    fn counted_bits_are_the_written_ones() {
        let mut random = Random(41);
        for round in 0..2400 {
            let qp = random.below(52) as u8;
            let coder = ResidualCoder::new(qp, super::super::bit_price(qp), round / 2 % 2 == 0);
            let contexts = Contexts::new([Start::Intra, Start::Inter(1)][round % 2], qp);
            let costs = match round % 5 {
                0 | 1 => Costs::Cavlc(BitCounter::new()),
                _ => Costs::Cabac(Box::new(Prices::new(&contexts))),
            };
            let spread = [2, 12, 60, 127][round / 4 % 4];
            let (source, prediction) = (random.samples(spread), random.samples(spread / 2));
            // Neighbours with and without coefficients, or none.
            let neighbour = |dc: u8, counts: [u8; 24]| Record { dc, counts, ..Record::EMPTY };
            let mut near = || {
                let counts = std::array::from_fn(|_| random.below(4) as u8);
                (random.below(3) > 0).then(|| neighbour(random.below(8) as u8, counts))
            };
            let around = Around { left: near(), above: near(), ..ALONE };
            let counts = Counts::new(&around);
            let with = (&costs, &counts);
            let intra = round % 3 == 0;
            let mut luma = LumaCoded::EMPTY;
            match round % 6 {
                0 | 3 => coder.intra_luma(&source, &prediction, with, &mut luma),
                1 | 5 => coder.inter_luma(&source, &prediction, with, &mut luma),
                _ => coder.inter_luma_8x8(&source, &prediction, with, &mut luma),
            }
            let mut chroma = ChromaCoded::EMPTY;
            let source = [random.samples(spread), random.samples(spread)];
            let prediction = [random.samples(spread / 3), [128; 64]];
            coder.chroma(&source, &prediction, intra, with, &mut chroma);
            let written = match costs {
                Costs::Cavlc(_) => {
                    let mut counter = Counter(0);
                    write_residual(&mut counter, &counts, &luma, &chroma);
                    counter.0 * BIT
                }
                Costs::Cabac(_) => {
                    let mut tally = Tally::new(&contexts);
                    cabac::write_residual(&mut tally, &counts, &luma, &chroma, intra);
                    tally.price
                }
            };
            assert_eq!(written, luma.bits + chroma.bits, "round {round} at QP {qp}");
        }
    }

    /// A macroblock that is skipped because nothing would be coded indeed
    /// has nothing to code.
    #[test]
    fn an_empty_macroblock_codes_nothing() {
        let mut random = Random(8);
        let mut empty = 0;
        for _ in 0..2000 {
            let qp = 10 + random.below(40) as u8;
            let coder = ResidualCoder::new(qp, 1e-9, true);
            let spread = random.below(12);
            let luma: [u8; 256] = random.samples(spread);
            let chroma = [random.samples(spread / 2), random.samples(spread / 3)];
            let flat = ([128; 256], [[128; 64]; 2]);
            let (costs, counts) = (Costs::Cavlc(BitCounter::new()), Counts::new(&ALONE));
            let (mut a, mut b) = (LumaCoded::EMPTY, ChromaCoded::EMPTY);
            coder.inter_luma(&luma, &flat.0, (&costs, &counts), &mut a);
            coder.chroma(&chroma, &flat.1, false, (&costs, &counts), &mut b);
            let nothing = coder.is_empty((&luma, &chroma), (&flat.0, &flat.1));
            assert_eq!(nothing, (a.pattern, b.pattern) == (0, 0), "QP {qp}, spread {spread}");
            empty += usize::from(nothing);
        }
        assert!((200..1800).contains(&empty), "{empty} empty");
    }
}
