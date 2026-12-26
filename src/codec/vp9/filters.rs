//! The passes of the inter prediction filter (spec 8.5.2.4) for a reference of
//! the same size, where all samples of a block have the same fraction.
//!
//! There are two versions of a pass. The plain one multiplies 16-bit values,
//! which every processor does. Blocks of 16 samples and wider have another for
//! processors with AVX2. Its byte multiply-add (`vpmaddubsw`) takes two samples
//! in one 16-bit place, so there are half as many multiplications, and those
//! are what the time goes into. Smaller blocks gain nothing from it.

use super::tables::SUBPEL_FILTERS;
use crate::avx2::{self, Kernel};

/// The first row or column a filter reads lies so far before the block.
pub const TAPS_BEFORE: usize = 3;
/// And the last one so far after it.
pub const TAPS_AFTER: usize = 4;
/// All rows or columns that are read around those of the block.
const AROUND: usize = TAPS_BEFORE + TAPS_AFTER;

/// The interpolation filter for one fraction of a sample.
#[derive(Clone, Copy)]
pub struct Taps {
    taps: &'static [i16; 8],
    pairs: &'static TapPairs,
}

impl Taps {
    /// `filter` is an interp_filter, `fraction` in 1/16 samples and not 0: at
    /// whole positions there is nothing to filter.
    pub fn new(filter: u8, fraction: usize) -> Taps {
        debug_assert_ne!(fraction, 0);
        Taps {
            taps: &SUBPEL_FILTERS[usize::from(filter)][fraction],
            pairs: &TAP_PAIRS[usize::from(filter)][fraction],
        }
    }
}

/// Samples paired up for the filters of [`Wide`], kept for the next block.
pub struct Pairs(Box<[u8; 64 * (64 + AROUND)]>);

impl Default for Pairs {
    fn default() -> Self {
        Pairs(Box::new([0; 64 * (64 + AROUND)]))
    }
}

/// Where a pass reads, and how far.
///
/// The passes count rows and do not zip `chunks`: those divide by the stride to
/// know how many there are, which takes as long as a row of a small block.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub samples: &'a [u8],
    pub stride: usize,
    /// The rows that are made, not those that are read.
    pub high: usize,
}

/// Whole-sample positions: the block is copied, or averaged in.
pub fn copy<const W: usize, const AVERAGE: bool>(dst: &mut [u8], dst_stride: usize, src: Source) {
    for y in 0..src.high {
        put::<W, AVERAGE>(&mut dst[y * dst_stride..], samples(src.samples, y * src.stride));
    }
}

/// A fraction in the horizontal direction only. `src` starts [`TAPS_BEFORE`]
/// samples to the left of the block.
pub fn horizontal<const W: usize, const AVERAGE: bool>(
    dst: &mut [u8],
    dst_stride: usize,
    src: Source,
    taps: Taps,
    pairs: &mut Pairs,
) {
    if W >= 16 && avx2::available() {
        avx2::run(Wide::<W, AVERAGE, false> { dst, dst_stride, src, taps: taps.pairs, pairs });
    } else if W == 4 {
        row_of_4::<AVERAGE>(dst, dst_stride, src, taps.taps);
    } else {
        plain::<W, AVERAGE>(dst, dst_stride, src, 1, taps.taps);
    }
}

/// A fraction in the vertical direction only. `src` starts [`TAPS_BEFORE`] rows
/// above the block.
pub fn vertical<const W: usize, const AVERAGE: bool>(
    dst: &mut [u8],
    dst_stride: usize,
    src: Source,
    taps: Taps,
    pairs: &mut Pairs,
) {
    if W >= 16 && avx2::available() {
        avx2::run(Wide::<W, AVERAGE, true> { dst, dst_stride, src, taps: taps.pairs, pairs });
    } else {
        plain::<W, AVERAGE>(dst, dst_stride, src, src.stride, taps.taps);
    }
}

/// The pass for every processor. The samples of one sum are `step` apart.
#[inline(always)]
fn plain<const W: usize, const AVERAGE: bool>(
    dst: &mut [u8],
    dst_stride: usize,
    src: Source,
    step: usize,
    taps: &[i16; 8],
) {
    for (y, out) in dst.chunks_mut(dst_stride).take(src.high).enumerate() {
        let area = &src.samples[y * src.stride..][..7 * step + W];
        filter_row::<W, AVERAGE>(samples_mut(out), std::array::from_fn(|t| samples(area, t * step)), taps);
    }
}

/// The horizontal pass for blocks 4 wide. Eight results take half the time of
/// four, because eight samples are what a register is loaded with. So it makes
/// eight and drops the rest, as long as there are samples to read for them,
/// whatever those are.
#[inline(always)]
fn row_of_4<const AVERAGE: bool>(dst: &mut [u8], dst_stride: usize, src: Source, taps: &[i16; 8]) {
    for (y, out) in dst.chunks_mut(dst_stride).take(src.high).enumerate() {
        let row = &src.samples[y * src.stride..];
        let mut new = [0; 8];
        if let Some(row) = row.first_chunk::<{ 8 + AROUND }>() {
            filter_row::<8, false>(&mut new, std::array::from_fn(|t| samples(row, t)), taps);
        } else {
            filter_row::<4, false>(samples_mut(&mut new), std::array::from_fn(|t| samples(row, t)), taps);
        }
        put::<4, AVERAGE>(out, samples(&new, 0));
    }
}

/// `N` samples of `row` from `at` on.
#[inline(always)]
fn samples<const N: usize>(row: &[u8], at: usize) -> &[u8; N] {
    row[at..at + N].try_into().expect("N samples")
}

#[inline(always)]
fn samples_mut<const N: usize>(row: &mut [u8]) -> &mut [u8; N] {
    (&mut row[..N]).try_into().expect("N samples")
}

/// Round2( a + b, 1 ).
#[inline(always)]
pub fn average(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

/// Stores samples of the block, or averages them with the first prediction
/// of a compound block, which is there already.
#[inline(always)]
fn put<const N: usize, const AVERAGE: bool>(out: &mut [u8], new: &[u8; N]) {
    let out = samples_mut::<N>(out);
    if AVERAGE {
        for (old, &new) in out.iter_mut().zip(new) {
            *old = average(*old, new);
        }
    } else {
        *out = *new;
    }
}

/// One filtered row: each output sample is the sum of eight samples, one
/// from each of `src`, weighted by `taps`, then Round2( sum, 7 ) clipped to
/// 8 bits. With `AVERAGE` it is then averaged with the sample already there,
/// which is the first prediction of a compound block.
///
/// The two middle taps are never negative, and the six others can never add
/// up to more than 16 bits. So those six are summed first, and the two
/// middle products are added with saturation: a sum that saturates is past
/// 255 after the shift either way.
#[inline(always)]
fn filter_row<const W: usize, const AVERAGE: bool>(dst: &mut [u8; W], src: [&[u8; W]; 8], taps: &[i16; 8]) {
    for i in 0..W {
        let product = |t: usize| (i16::from(src[t][i])).wrapping_mul(taps[t]);
        let outer = product(0)
            .wrapping_add(product(1))
            .wrapping_add(product(2))
            .wrapping_add(product(5))
            .wrapping_add(product(6))
            .wrapping_add(product(7));
        let sum = outer.saturating_add(product(3)).saturating_add(product(4));
        let value = (sum.saturating_add(64) >> 7).clamp(0, 255) as u8;
        dst[i] = if AVERAGE { average(dst[i], value) } else { value };
    }
}

/// The taps of a filter in four pairs, each 16 times over.
type TapPairs = [[i8; 32]; 4];

/// By interp_filter and fraction.
///
/// A table and not made on the spot, since the compiler only finds the byte
/// multiply-add when the taps come out of memory. The tap of 128 at fraction 0
/// does not fit, and is never used.
static TAP_PAIRS: [[TapPairs; 16]; 4] = {
    let mut table = [[[[0; 32]; 4]; 16]; 4];
    let mut i = 0;
    while i < 4 * 16 * 4 * 32 {
        let (filter, fraction, pair, at) = (i >> 11, i >> 7 & 15, i >> 5 & 3, i & 31);
        table[filter][fraction][pair][at] = SUBPEL_FILTERS[filter][fraction][2 * pair + at % 2] as i8;
        i += 1;
    }
    table
};

/// A pass over a block 16, 32 or 64 samples wide for processors with AVX2.
///
/// Each step takes 32 bytes four times: samples in pairs, as the taps are. That
/// gives 16 results. A row has its samples in pairs already, one for every
/// other result, and the samples from one further on for those between them. Two
/// rows have to be brought together first, in memory: when the compiler sees
/// how the pairs were made it no longer finds the multiply-add.
struct Wide<'a, const W: usize, const AVERAGE: bool, const VERTICAL: bool> {
    dst: &'a mut [u8],
    dst_stride: usize,
    src: Source<'a>,
    taps: &'static TapPairs,
    pairs: &'a mut Pairs,
}

impl<const W: usize, const AVERAGE: bool, const VERTICAL: bool> Kernel for Wide<'_, W, AVERAGE, VERTICAL> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        match (W, VERTICAL) {
            (16, false) => self.row_of_16(),
            (16, true) => self.column_of_16(),
            (_, false) => self.rows(),
            (_, true) => self.columns(),
        }
    }
}

impl<const W: usize, const AVERAGE: bool, const VERTICAL: bool> Wide<'_, W, AVERAGE, VERTICAL> {
    /// Horizontal, 32 or 64 wide. Reads every sample where it is.
    #[inline(always)]
    fn rows(self) {
        let Wide { dst, dst_stride, src, taps, .. } = self;
        for y in 0..src.high {
            let out = &mut dst[y * dst_stride..][..W];
            let row = &src.samples[y * src.stride..][..W + AROUND];
            for x in (0..W).step_by(32) {
                let row: &[u8; 32 + AROUND] = samples(row, x);
                let (mut even, mut odd, mut new) = ([0; 16], [0; 16], [0; 32]);
                sums(&mut even, [samples(row, 0), samples(row, 2), samples(row, 4), samples(row, 6)], taps);
                sums(&mut odd, [samples(row, 1), samples(row, 3), samples(row, 5), samples(row, 7)], taps);
                merge(&mut new, &even, &odd);
                put::<32, AVERAGE>(&mut out[x..], &new);
            }
        }
    }

    /// Vertical, 32 or 64 wide, a strip of 32 at a time.
    #[inline(always)]
    fn columns(self) {
        let Wide { dst, dst_stride, src, taps, pairs } = self;
        // Of each row and the next: the even samples, then the odd ones.
        let (pairs, _) = pairs.0.as_chunks_mut::<64>();
        for x in (0..W).step_by(32) {
            for (y, pairs) in pairs.iter_mut().enumerate().take(src.high + AROUND - 1) {
                let at = y * src.stride + x;
                let (mut even, mut odd) = ([0; 32], [0; 32]);
                pair_up(&mut even, &mut odd, samples(src.samples, at), samples(src.samples, at + src.stride));
                pairs[..32].copy_from_slice(&even);
                pairs[32..].copy_from_slice(&odd);
            }
            for (y, rows) in pairs.windows(AROUND).take(src.high).enumerate() {
                let (mut even, mut odd, mut new) = ([0; 16], [0; 16], [0; 32]);
                sums(&mut even, [0, 2, 4, 6].map(|row| samples(&rows[row], 0)), taps);
                sums(&mut odd, [0, 2, 4, 6].map(|row| samples(&rows[row], 32)), taps);
                merge(&mut new, &even, &odd);
                put::<32, AVERAGE>(&mut dst[y * dst_stride + x..], &new);
            }
        }
    }

    /// Horizontal, 16 wide. One step of 32 bytes would make half of a row and
    /// 16 samples that nobody needs. So each sample is paired with the next.
    #[inline(always)]
    fn row_of_16(self) {
        let Wide { dst, dst_stride, src, taps, pairs } = self;
        let (pairs, _) = pairs.0.as_chunks_mut::<64>();
        // All rows first: a row read right after it was written would have to
        // wait until all of it has reached the cache.
        for (y, pairs) in pairs.iter_mut().enumerate().take(src.high) {
            let row: &[u8; 16 + AROUND] = samples(src.samples, y * src.stride);
            zip::<16, 32>(&mut pairs[..], samples(row, 0), samples(row, 1));
            zip::<8, 16>(&mut pairs[28..], samples(row, 14), samples(row, 15));
        }
        for (y, pairs) in pairs.iter().enumerate().take(src.high) {
            let (mut sum, mut new) = ([0; 16], [0; 16]);
            sums(&mut sum, [samples(pairs, 0), samples(pairs, 4), samples(pairs, 8), samples(pairs, 12)], taps);
            clip(&mut new, &sum);
            put::<16, AVERAGE>(&mut dst[y * dst_stride..], &new);
        }
    }

    /// Vertical, 16 wide.
    #[inline(always)]
    fn column_of_16(self) {
        let Wide { dst, dst_stride, src, taps, pairs } = self;
        let (pairs, _) = pairs.0.as_chunks_mut::<32>();
        for (y, pairs) in pairs.iter_mut().enumerate().take(src.high + AROUND - 1) {
            let at = y * src.stride;
            zip::<16, 32>(&mut pairs[..], samples(src.samples, at), samples(src.samples, at + src.stride));
        }
        for (y, rows) in pairs.windows(AROUND).take(src.high).enumerate() {
            let (mut sum, mut new) = ([0; 16], [0; 16]);
            sums(&mut sum, [&rows[0], &rows[2], &rows[4], &rows[6]], taps);
            clip(&mut new, &sum);
            put::<16, AVERAGE>(&mut dst[y * dst_stride..], &new);
        }
    }
}

/// Sixteen results before clipping: Round2( sum, 7 ) of the products of four
/// pairs each.
///
/// The two middle pairs have the large taps, and either can come close to 16
/// bits. But the smaller of the two together with the outer pairs never leaves
/// them, whatever the samples are. So only the last addition can go too far, and
/// only upwards, where the result is clipped to 255 anyway. A test goes through
/// all filters.
#[inline(always)]
fn sums(out: &mut [i16; 16], pairs: [&[u8; 32]; 4], taps: &TapPairs) {
    let mut products = [[0; 16]; 4];
    multiply_add(&mut products[0], pairs[0], &taps[0]);
    multiply_add(&mut products[1], pairs[1], &taps[1]);
    multiply_add(&mut products[2], pairs[2], &taps[2]);
    multiply_add(&mut products[3], pairs[3], &taps[3]);
    for i in 0..16 {
        let (left, right) = (products[1][i], products[2][i]);
        let outer = products[0][i].wrapping_add(products[3][i]);
        let sum = outer.wrapping_add(left.min(right)).saturating_add(left.max(right));
        out[i] = sum.saturating_add(64) >> 7;
    }
}

/// The byte multiply-add: exactly what `vpmaddubsw` does, clamp included, which
/// is how the compiler finds it. No two taps that are paired here need the clamp.
#[inline(always)]
fn multiply_add(out: &mut [i16; 16], samples: &[u8; 32], taps: &[i8; 32]) {
    for i in 0..16 {
        let first = i32::from(samples[2 * i]) * i32::from(taps[2 * i]);
        let second = i32::from(samples[2 * i + 1]) * i32::from(taps[2 * i + 1]);
        out[i] = (first + second).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    }
}

#[inline(always)]
fn clip(out: &mut [u8; 16], values: &[i16; 16]) {
    for (out, value) in out.iter_mut().zip(values) {
        *out = (*value).clamp(0, 255) as u8;
    }
}

/// Clips the results for the even and the odd samples and puts them in order.
/// Through 16-bit values: stored one by one the compiler moves them one by one.
#[inline(always)]
fn merge(out: &mut [u8; 32], even: &[i16; 16], odd: &[i16; 16]) {
    for (i, out) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        *out = (even[i].clamp(0, 255) | odd[i].clamp(0, 255) << 8).to_le_bytes();
    }
}

/// Pairs each sample of row `a` with the one below it in `b`, the even samples
/// apart from the odd ones.
#[inline(always)]
fn pair_up(even: &mut [u8; 32], odd: &mut [u8; 32], a: &[u8; 32], b: &[u8; 32]) {
    let rows = a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0);
    let out = even.as_chunks_mut::<2>().0.iter_mut().zip(odd.as_chunks_mut::<2>().0);
    for ((&a, &b), (even, odd)) in rows.zip(out) {
        let (a, b) = (u16::from_le_bytes(a), u16::from_le_bytes(b));
        *even = (a & 0xff | b << 8).to_le_bytes();
        *odd = (a >> 8 | b & 0xff00).to_le_bytes();
    }
}

/// Pairs each of the `N` samples in `a` with the one in `b`, in order. `M` is
/// twice `N`.
#[inline(always)]
fn zip<const N: usize, const M: usize>(out: &mut [u8], a: &[u8; N], b: &[u8; N]) {
    let out = samples_mut::<M>(out);
    for i in 0..N {
        out[2 * i] = a[i];
        out[2 * i + 1] = b[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `sums` relies on, for the samples that make each sum the smallest
    /// and the largest.
    #[test]
    fn only_the_last_addition_can_leave_16_bits() {
        let limits = |taps: &[i16]| {
            let sum = |sign: i32| taps.iter().map(|&tap| (i32::from(tap) * sign).max(0) * 255 * sign).sum::<i32>();
            (sum(-1), sum(1))
        };
        let (least, most) = (i32::from(i16::MIN), i32::from(i16::MAX));
        for taps in SUBPEL_FILTERS.iter().flat_map(|filter| &filter[1..]) {
            assert!(taps.iter().all(|&tap| i8::try_from(tap).is_ok()), "{taps:?}");
            for pair in taps.chunks(2) {
                assert!(limits(pair).0 >= least && limits(pair).1 <= most, "{pair:?} of {taps:?}");
            }
            let outer = limits(&[taps[0], taps[1], taps[6], taps[7]]);
            let (left, right) = (limits(&taps[2..4]), limits(&taps[4..6]));
            assert!(outer.0 + left.0.min(right.0) >= least, "{taps:?}");
            assert!(outer.1 + left.1.min(right.1) <= most, "{taps:?}");
            assert!(limits(taps).0 >= least, "{taps:?}");
        }
        // Where the last one does go too far, the result is 255.
        assert_eq!(i16::MAX >> 7, 255);
    }

    /// The three ways through a pass: the plain one, and the other one compiled
    /// for any processor and for this one.
    fn check<const W: usize, const AVERAGE: bool>(source: &[u8], before: &[u8], high: usize, taps: Taps) {
        const STRIDE: usize = 90;
        const DST_STRIDE: usize = 70;
        let src = Source { samples: source, stride: STRIDE, high };
        let pairs = &mut Pairs::default();
        let result = |pass: &mut dyn FnMut(&mut [u8])| {
            let mut dst = before.to_vec();
            pass(&mut dst);
            dst
        };
        let expected = result(&mut |dst| plain::<W, AVERAGE>(dst, DST_STRIDE, src, 1, taps.taps));
        let any = result(&mut |dst| {
            Wide::<W, AVERAGE, false> { dst, dst_stride: DST_STRIDE, src, taps: taps.pairs, pairs }.run();
        });
        let this = result(&mut |dst| horizontal::<W, AVERAGE>(dst, DST_STRIDE, src, taps, pairs));
        assert!(any == expected && this == expected, "horizontal {W}x{high}, average {AVERAGE}, {:?}", taps.taps);

        let expected = result(&mut |dst| plain::<W, AVERAGE>(dst, DST_STRIDE, src, STRIDE, taps.taps));
        let any = result(&mut |dst| {
            Wide::<W, AVERAGE, true> { dst, dst_stride: DST_STRIDE, src, taps: taps.pairs, pairs }.run();
        });
        let this = result(&mut |dst| vertical::<W, AVERAGE>(dst, DST_STRIDE, src, taps, pairs));
        assert!(any == expected && this == expected, "vertical {W}x{high}, average {AVERAGE}, {:?}", taps.taps);
    }

    /// Blocks 4 wide read further than they have to, but not past the end.
    #[test]
    fn blocks_of_4_make_do_with_the_samples_they_need() {
        const STRIDE: usize = 16;
        let source: Vec<u8> = (0..STRIDE * 8).map(|i| (i * i / 3) as u8).collect();
        let before: Vec<u8> = (0..STRIDE * 8).map(|i| (i * 5) as u8).collect();
        for spare in 0..5 {
            let samples = &source[..STRIDE * 7 + 4 + AROUND + spare];
            let src = Source { samples, stride: STRIDE, high: 8 };
            for fraction in 1..16 {
                let taps = Taps::new(1, fraction);
                let (mut got, mut want) = (before.clone(), before.clone());
                horizontal::<4, false>(&mut got, STRIDE, src, taps, &mut Pairs::default());
                plain::<4, false>(&mut want, STRIDE, src, 1, taps.taps);
                assert_eq!(got, want);
                horizontal::<4, true>(&mut got, STRIDE, src, taps, &mut Pairs::default());
                plain::<4, true>(&mut want, STRIDE, src, 1, taps.taps);
                assert_eq!(got, want);
            }
        }
    }

    /// Every width, direction and filter, on extreme samples and on others.
    #[test]
    fn all_versions_of_a_pass_give_the_same() {
        let mut state = 0x1234_5678u32;
        for extreme in [true, false] {
            let mut sample = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = (state >> 24) as u8;
                if extreme { (value >> 7) * 255 } else { value }
            };
            let source: Vec<u8> = (0..90 * 72).map(|_| sample()).collect();
            let before: Vec<u8> = (0..70 * 64).map(|_| sample()).collect();
            for (filter, fraction) in (0..4).flat_map(|filter| (1..16).map(move |fraction| (filter, fraction))) {
                let taps = Taps::new(filter, fraction);
                check::<16, false>(&source, &before, 8, taps);
                check::<16, true>(&source, &before, 32, taps);
                check::<32, false>(&source, &before, 16, taps);
                check::<32, true>(&source, &before, 64, taps);
                check::<64, false>(&source, &before, 64, taps);
                check::<64, true>(&source, &before, 32, taps);
            }
        }
    }
}
