//! Coding luma with the 8x8 transform of High profile: what
//! [`super::residual`] does with 4x4 blocks.

use super::cost::ssd;
use super::macroblock::Counts;
use super::residual::{pays, Costs, LumaCoded, ResidualCoder};
use super::intra8::Samples8x8;
use super::transform8::{add, difference, forward, inverse, legal, Square, SCAN};
use super::trellis::{optimise, Pending};

/// The levels of one coded 8x8 block and what they cost.
#[derive(Debug, Clone)]
pub(super) struct Coded8x8 {
    /// In scan order. With CAVLC, which knows only 4x4 blocks, they are dealt
    /// out to four of them: the first one takes every fourth level from the
    /// first on and so forth, spec 7.3.5.3.2. Then the four follow each other.
    levels: [i16; 64],
    /// As in [`super::macroblock::Record`].
    counts: [u8; 4],
    /// In parts of [`super::arith::BIT`].
    pub(super) bits: u32,
    /// Whether a decoder has to accept it.
    pub(super) legal: bool,
}

/// The 4x4 blocks of an 8x8 block in coding order, as raster positions.
pub(super) fn blocks_of(group: usize) -> [usize; 4] {
    let first = group / 2 * 8 + group % 2 * 2;
    [first, first + 1, first + 4, first + 5]
}

/// Takes one of the four 8x8 blocks out of a macroblock.
#[inline(always)]
pub(super) fn quarter(samples: &[u8; 256], group: usize) -> Samples8x8 {
    let mut out = [0; 64];
    let rows = samples[group / 2 * 128 + group % 2 * 8..].chunks(16);
    for (out, row) in out.as_chunks_mut::<8>().0.iter_mut().zip(rows) {
        *out = *row.first_chunk().expect("half a row");
    }
    out
}

/// Puts it back.
#[inline(always)]
pub(super) fn set_quarter(samples: &mut [u8; 256], group: usize, quarter: &Samples8x8) {
    let rows = samples[group / 2 * 128 + group % 2 * 8..].chunks_mut(16);
    for (quarter, row) in quarter.as_chunks::<8>().0.iter().zip(rows) {
        *row.first_chunk_mut().expect("half a row") = *quarter;
    }
}

impl LumaCoded {
    /// Puts a coded 8x8 block in its place.
    pub(super) fn set_square(&mut self, group: usize, coded: &Coded8x8, cavlc: bool) {
        self.pattern |= 1 << group;
        self.bits += coded.bits;
        for (b, count) in blocks_of(group).into_iter().zip(coded.counts) {
            self.counts[b] = count;
        }
        if cavlc {
            for (b, levels) in blocks_of(group).into_iter().zip(coded.levels.as_chunks::<16>().0) {
                self.levels[b] = *levels;
            }
        } else {
            self.wide_levels[group] = coded.levels;
        }
    }
}

impl ResidualCoder {
    /// Codes one 8x8 block of differences. Returns `None` when nothing of it
    /// is worth coding; otherwise `c` becomes what a decoder adds to the
    /// prediction.
    pub(super) fn square(
        &self,
        c: &mut Square,
        group: usize,
        intra: bool,
        (costs, counts): (&Costs, &Counts),
    ) -> Option<Coded8x8> {
        let q = &self.wide[usize::from(!intra)];
        forward(c);
        let mut levels = [[0; 8]; 8];
        let mask = q.quantise(c, &mut levels);
        if mask == 0 {
            return None;
        }
        let mut block = Pending::<64> { mask, ..Pending::EMPTY };
        let places = |mask: u64| {
            let mut rest = mask;
            std::iter::from_fn(move || {
                let i = rest.trailing_zeros() as usize;
                rest &= rest.wrapping_sub(1);
                (i < 64).then(|| (i, usize::from(SCAN[i & 63] & 63)))
            })
        };
        for (i, at) in places(mask) {
            block.levels[i] = levels[at / 8][at % 8];
            block.exact[i] = q.exact(c, i);
        }
        let (coded, saved) = match costs {
            Costs::Cabac(prices) => {
                let bits = match self.weigh {
                    true => optimise(&prices.luma_8x8, &mut block, self.luma_price),
                    false => prices.luma_8x8.count(&block.levels, mask),
                };
                let coded = Coded8x8 { levels: block.levels, counts: [1; 4], bits, legal: true };
                (coded, block.saved())
            }
            Costs::Cavlc(_) => self.deal_out(&mut block, group, (costs, counts)),
        };
        if block.mask == 0 || self.weigh && !pays(saved, coded.bits.into(), self.luma_price) {
            return None;
        }
        for (i, at) in places(mask) {
            levels[at / 8][at % 8] = block.levels[i];
        }
        q.restore(&levels, c);
        let legal = legal(c);
        inverse(c);
        Some(Coded8x8 { legal, ..coded })
    }

    /// Codes the levels as four 4x4 blocks. Those that change go back to
    /// `block`. Returns also how much error they save.
    fn deal_out(
        &self,
        block: &mut Pending<64>,
        group: usize,
        (costs, counts): (&Costs, &Counts),
    ) -> (Coded8x8, i64) {
        let mut counts = *counts;
        let mut coded = Coded8x8 { levels: [0; 64], counts: [0; 4], bits: 0, legal: true };
        let mut saved = 0;
        for (k, b) in blocks_of(group).into_iter().enumerate() {
            let mut part = Pending::<16>::EMPTY;
            for i in 0..16 {
                (part.levels[i], part.exact[i]) = (block.levels[4 * i + k], block.exact[4 * i + k]);
                part.mask |= u64::from(part.levels[i] != 0) << i;
            }
            let slot = costs.luma(&counts, b, false);
            let (part_bits, part_saved) = self.settle(&mut part, slot, self.luma_price);
            coded.bits += part_bits;
            saved += part_saved;
            coded.counts[k] = part.count();
            counts.set_luma(b, part.count());
            coded.levels[16 * k..][..16].copy_from_slice(&part.levels);
            for i in 0..16 {
                block.levels[4 * i + k] = part.levels[i];
                block.mask &= !(u64::from(part.levels[i] == 0) << (4 * i + k));
            }
        }
        (coded, saved)
    }

    /// Codes the luma of an inter macroblock with 8x8 transforms.
    pub(super) fn inter_luma_8x8(
        &self,
        source: &[u8; 256],
        prediction: &[u8; 256],
        (costs, counts): (&Costs, &Counts),
        out: &mut LumaCoded,
    ) {
        out.set_plain(source, prediction);
        let cavlc = matches!(costs, Costs::Cavlc(_));
        let mut counts = *counts;
        let mut legal = true;
        for group in 0..4 {
            let mut samples = quarter(prediction, group);
            let mut c = difference(&quarter(source, group), &samples);
            let coded = self.square(&mut c, group, false, (costs, &counts));
            for (k, b) in blocks_of(group).into_iter().enumerate() {
                counts.set_luma(b, coded.as_ref().map_or(0, |coded| coded.counts[k]));
            }
            let Some(coded) = coded else { continue };
            legal &= coded.legal;
            out.set_square(group, &coded, cavlc);
            add(&mut samples, &c);
            set_quarter(&mut out.samples, group, &samples);
        }
        if out.pattern != 0 {
            out.wide = true;
            out.error = if legal { ssd(source, &out.samples) } else { u32::MAX };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::arith::{Contexts, Start};
    use super::super::cabac::Prices;
    use super::super::cavlc::BitCounter;
    use super::super::macroblock::Around;
    use super::*;

    #[test]
    fn quarters_come_out_and_go_back() {
        let samples: [u8; 256] = std::array::from_fn(|i| i as u8);
        let mut back = [0; 256];
        for group in 0..4 {
            let part = quarter(&samples, group);
            let [first, _, _, last] = blocks_of(group);
            assert_eq!(part[0], (first / 4 * 64 + first % 4 * 4) as u8);
            assert_eq!(part[36], (last / 4 * 64 + last % 4 * 4) as u8);
            set_quarter(&mut back, group, &part);
        }
        assert_eq!(samples, back);
    }

    /// CAVLC deals the levels out like cards, and each of the four hands is
    /// counted by itself, spec 7.3.5.3.2.
    #[test]
    fn cavlc_interleaves_the_levels() {
        let coder = ResidualCoder::new(20, 1e-9, true);
        // A steep edge has many levels.
        let source: [u8; 256] = std::array::from_fn(|i| if i % 16 + i / 16 < 7 { 200 } else { 60 });
        let counts = Counts::new(&Around { left: None, above: None, above_right: None, above_left: None });
        let contexts = Contexts::new(Start::Inter(0), 20);
        let (mut dealt, mut whole) = (LumaCoded::EMPTY, LumaCoded::EMPTY);
        let cavlc = Costs::Cavlc(BitCounter::new());
        coder.inter_luma_8x8(&source, &[100; 256], (&cavlc, &counts), &mut dealt);
        let cabac = Costs::Cabac(Box::new(Prices::new(&contexts)));
        coder.inter_luma_8x8(&source, &[100; 256], (&cabac, &counts), &mut whole);
        assert!(dealt.wide && whole.wide && dealt.pattern == 15 && whole.pattern == 15);
        assert_eq!(dealt.samples, whole.samples);
        for group in 0..4 {
            for (k, b) in blocks_of(group).into_iter().enumerate() {
                let hand: [i16; 16] = std::array::from_fn(|i| whole.wide_levels[group][4 * i + k]);
                assert_eq!(dealt.levels[b], hand);
                let count = hand.iter().filter(|&&level| level != 0).count();
                assert_eq!(usize::from(dealt.counts[b]), count);
                assert_eq!(whole.counts[b], 1);
            }
        }
        // Whatever each hand holds, the deblocking filter sees whole blocks.
        assert_eq!((dealt.filled(), whole.filled()), (0xffff, 0xffff));
        dealt.pattern = 0b0110;
        assert_eq!(dealt.filled(), 0x33 << 2 | 0x33 << 8);
    }
}
