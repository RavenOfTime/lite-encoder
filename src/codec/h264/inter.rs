//! Inter prediction: motion compensation and motion vector prediction.
//!
//! Spec 8.4. Scope here follows what the streams in scope emit: P and B
//! slices, single- and multi-reference prediction, explicit P-slice weighted
//! prediction, implicit B-slice weights and bi-prediction. B-slice direct-mode
//! derivation lives in [`super::direct`]. What remains is the interpolation
//! filters, the median motion vector predictor, and the weighting applied
//! after motion compensation.
//!
//! # Why the filters look expensive
//!
//! H.264 predicts from *fractional* sample positions. Luma resolves to
//! quarter-sample accuracy: half-sample positions come from a six-tap filter
//! `(1, -5, 20, 20, -5, 1)`, and quarter positions from averaging a full and a
//! half position. Chroma resolves to eighth-sample accuracy with plain
//! bilinear weights. This is where a real decoder spends most of its time.
//!
//! Filters run a block at a time in 16-bit arithmetic, over rows whose width
//! is known when the code is compiled, so the compiler turns them into vector
//! instructions by itself. The spec's own per-sample wording is kept under
//! `#[cfg(test)]` and the block paths are checked against it.

/// Explicit weighting for one reference and one plane. Spec 8.4.2.3.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Weight {
    pub log2_denom: u8,
    pub weight: i32,
    pub offset: i32,
}

/// The weights a P slice sends, indexed by `ref_idx_l0`.
///
/// An entry is `None` when the slice sent no weight for that reference, which
/// leaves its prediction unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WeightTable {
    pub luma: Vec<Option<Weight>>,
    /// Cb and Cr.
    pub chroma: Vec<Option<[Weight; 2]>>,
}

impl WeightTable {
    /// The luma weight for `ref_idx`, or `None` when unweighted or out of range.
    pub fn luma(&self, ref_idx: i8) -> Option<Weight> {
        let idx = usize::try_from(ref_idx).ok()?;
        self.luma.get(idx).copied().flatten()
    }

    /// The weight for chroma component `comp` (0 for Cb, 1 for Cr) at
    /// `ref_idx`, or `None` when unweighted or out of range.
    pub fn chroma(&self, ref_idx: i8, comp: usize) -> Option<Weight> {
        let idx = usize::try_from(ref_idx).ok()?;
        if comp > 1 {
            return None;
        }
        self.chroma.get(idx).copied().flatten().map(|w| w[comp])
    }
}

/// Applies `weight` to predicted samples in place.
pub fn apply_weight(samples: &mut [u8], weight: Weight) {
    // Every weight and offset the syntax allows keeps the sums inside 16
    // bits, which vectorises twice as wide as 32: 255 * -128 - 128 is
    // exactly `i16::MIN`. Anything else takes the general path.
    let fits = weight.log2_denom <= 7
        && (-128..=127).contains(&weight.weight)
        && (-128..=127).contains(&weight.offset);
    if fits {
        let (w, offset) = (weight.weight as i16, weight.offset as i16);
        let shift = weight.log2_denom;
        let round = if shift >= 1 { 1i16 << (shift - 1) } else { 0 };
        for sample in samples {
            let v = (i16::from(*sample) * w + round) >> shift;
            *sample = (v + offset).clamp(0, 255) as u8;
        }
        return;
    }
    let shift = i32::from(weight.log2_denom);
    let round = if shift >= 1 { 1 << (shift - 1) } else { 0 };
    for sample in samples {
        let v = (i32::from(*sample) * weight.weight + round) >> shift;
        *sample = clip1(v + weight.offset);
    }
}

/// A reference picture plane, with the bounds needed for edge clamping.
#[derive(Debug, Clone, Copy)]
pub struct Plane<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

#[cfg(test)]
impl Plane<'_> {
    /// Fetch a sample, clamping coordinates into the picture.
    ///
    /// Spec 8.4.2.2.1 requires exactly this: motion vectors may point outside
    /// the reference picture, and the edge sample is repeated when they do.
    /// Encoders rely on it, so it is a decoding rule rather than a safety net.
    /// Only the per-sample definitions use this; [`Source`] clamps by rows.
    fn at(&self, x: i32, y: i32) -> i32 {
        let x = x.clamp(0, self.width as i32 - 1) as usize;
        let y = y.clamp(0, self.height as i32 - 1) as usize;
        self.data[y * self.stride + x] as i32
    }
}

#[inline]
fn clip1(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Averages two predictions sample by sample into `a`, rounding halves up.
/// Spec 8.4.2.3.1. Both must have the same length.
pub fn average(a: &mut [u8], b: &[u8]) {
    debug_assert_eq!(a.len(), b.len());
    for (sample, &other) in a.iter_mut().zip(b.iter()) {
        *sample = ((u16::from(*sample) + u16::from(other) + 1) >> 1) as u8;
    }
}

/// Combines two predictions `a` (list 0) and `b` (list 1) into `a` with
/// implicit weights: `clip((a * w0 + b * w1 + 32) >> 6)`. Spec 8.4.2.3.2.
/// Both must have the same length.
pub fn implicit_average(a: &mut [u8], b: &[u8], w0: i32, w1: i32) {
    debug_assert_eq!(a.len(), b.len());
    // Implicit weights always add up to 64 and stay in -64..=128, so the sum
    // is at most 255 * 128 + 32 and fits 16 bits, which vectorises twice as
    // wide as 32.
    if (-64..=128).contains(&w0) && w0 + w1 == 64 {
        let (w0, w1) = (w0 as i16, w1 as i16);
        for (sample, &other) in a.iter_mut().zip(b.iter()) {
            let v = (i16::from(*sample) * w0 + i16::from(other) * w1 + 32) >> 6;
            *sample = v.clamp(0, 255) as u8;
        }
        return;
    }
    for (sample, &other) in a.iter_mut().zip(b.iter()) {
        let v = (i32::from(*sample) * w0 + i32::from(other) * w1 + 32) >> 6;
        *sample = clip1(v);
    }
}

/// The six-tap filter `(1, -5, 20, 20, -5, 1)`, unrounded and unshifted.
///
/// Kept unnormalised because the centre position applies it twice and rounds
/// only once at the end, at a different shift.
#[cfg(test)]
fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

/// Horizontal half-sample intermediate `b1`, spec 8-244.
///
/// Written per sample, as the spec writes it. [`predict_luma`] does not call
/// it — it filters a whole block at a time — so this and its two companions
/// exist to state the definition plainly and to be what the optimised path is
/// tested against.
#[cfg(test)]
fn half_h(p: &Plane, x: i32, y: i32) -> i32 {
    tap6(
        p.at(x - 2, y),
        p.at(x - 1, y),
        p.at(x, y),
        p.at(x + 1, y),
        p.at(x + 2, y),
        p.at(x + 3, y),
    )
}

/// Vertical half-sample intermediate `h1`, spec 8-245. See [`half_h`].
#[cfg(test)]
fn half_v(p: &Plane, x: i32, y: i32) -> i32 {
    tap6(
        p.at(x, y - 2),
        p.at(x, y - 1),
        p.at(x, y),
        p.at(x, y + 1),
        p.at(x, y + 2),
        p.at(x, y + 3),
    )
}

/// Centre half-sample intermediate `j1`, spec 8-246.
///
/// Applies the six-tap filter vertically to horizontal intermediates. The spec
/// notes the transpose gives the same value, which the tests check.
#[cfg(test)]
fn centre(p: &Plane, x: i32, y: i32) -> i32 {
    tap6(
        half_h(p, x, y - 2),
        half_h(p, x, y - 1),
        half_h(p, x, y),
        half_h(p, x, y + 1),
        half_h(p, x, y + 2),
        half_h(p, x, y + 3),
    )
}

/// Round and clip a single-pass six-tap result to a sample. Spec 8-247.
#[cfg(test)]
fn round_half(v: i32) -> i32 {
    clip1((v + 16) >> 5) as i32
}

/// Round and clip the double-pass centre result. Spec 8-248.
#[cfg(test)]
fn round_centre(v: i32) -> i32 {
    clip1((v + 512) >> 10) as i32
}

/// The six-tap filter reaches two samples back and three forward, so a
/// `bw` by `bh` block is predicted from `bw + 5` by `bh + 5` samples.
const MARGIN: usize = 5;

/// The largest patch any partition needs: a 16x16 luma block plus the margin.
const MAX_PATCH: usize = (16 + MARGIN) * (16 + MARGIN);

/// The source samples of one block with the filter's margin around them:
/// either straight out of the reference picture, or a copy with the picture's
/// edge samples repeated when the block hangs over an edge.
#[derive(Clone, Copy)]
struct Source<'a> {
    data: &'a [u8],
    stride: usize,
}

impl<'a> Source<'a> {
    /// The `pw` by `ph` samples whose top-left is `(x0, y0)`, which may lie
    /// outside the picture. `patch` holds the copy when one is needed.
    #[inline]
    fn new(p: &Plane<'a>, x0: i32, y0: i32, pw: usize, ph: usize, patch: &'a mut [u8]) -> Self {
        // The common case by far: the samples lie wholly inside the
        // reference, so they are read where they are.
        if x0 >= 0 && y0 >= 0 && x0 as usize + pw <= p.width && y0 as usize + ph <= p.height {
            return Source {
                data: &p.data[y0 as usize * p.stride + x0 as usize..],
                stride: p.stride,
            };
        }
        for (j, row) in patch.chunks_exact_mut(pw).take(ph).enumerate() {
            let y = (y0 + j as i32).clamp(0, p.height as i32 - 1) as usize;
            let line = &p.data[y * p.stride..][..p.width];
            for (i, sample) in row.iter_mut().enumerate() {
                *sample = line[(x0 + i as i32).clamp(0, p.width as i32 - 1) as usize];
            }
        }
        Source {
            data: patch,
            stride: pw,
        }
    }

    /// `len` samples of row `r`, from column `c`.
    #[inline(always)]
    fn row(&self, r: usize, c: usize, len: usize) -> &'a [u8] {
        &self.data[r * self.stride + c..][..len]
    }
}

/// `out` as rows of `W` samples.
#[cfg(test)]
fn rows_mut<const W: usize>(out: &mut [u8], bh: usize) -> &mut [[u8; W]] {
    &mut out.as_chunks_mut::<W>().0[..bh]
}

/// The six-tap filter `(1, -5, 20, 20, -5, 1)` over samples, unrounded. The
/// result lies in -2550..=10710, so 16 bits hold it with room for the
/// rounding.
#[inline(always)]
fn tap6_16(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) -> i16 {
    let outer = i16::from(a) + i16::from(f);
    let middle = i16::from(b) + i16::from(e);
    let inner = i16::from(c) + i16::from(d);
    outer - 5 * middle + 20 * inner
}

/// Rounds and clips a single-pass six-tap result to a sample. Spec 8-247.
#[inline(always)]
fn round_half_16(v: i16) -> u8 {
    ((v + 16) >> 5).clamp(0, 255) as u8
}

/// Half-sample positions between two columns (`b`, `s`), from patch row
/// `first` on.
#[inline(always)]
fn half_horizontal<const W: usize>(src: Source<'_>, first: usize, out: &mut [[u8; W]]) {
    for (r, out) in out.iter_mut().enumerate() {
        let s = src.row(first + r, 0, W + MARGIN);
        for i in 0..W {
            out[i] = round_half_16(tap6_16(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]));
        }
    }
}

/// Half-sample positions between two rows (`h`, `m`), of patch column
/// `first` on.
#[inline(always)]
fn half_vertical<const W: usize>(src: Source<'_>, first: usize, out: &mut [[u8; W]]) {
    for (r, out) in out.iter_mut().enumerate() {
        let s: [&[u8]; 6] = std::array::from_fn(|k| src.row(r + k, first, W));
        for i in 0..W {
            out[i] = round_half_16(tap6_16(s[0][i], s[1][i], s[2][i], s[3][i], s[4][i], s[5][i]));
        }
    }
}

/// The centre position `j`: the six-tap filter over unrounded horizontal
/// results, rounded once at the end. Spec 8-246 and 8-248.
#[inline(always)]
fn half_both<const W: usize>(src: Source<'_>, out: &mut [[u8; W]]) {
    let mut rows = [[0i16; W]; 16 + MARGIN];
    let rows = &mut rows[..out.len() + MARGIN];
    for (r, row) in rows.iter_mut().enumerate() {
        let s = src.row(r, 0, W + MARGIN);
        for i in 0..W {
            row[i] = tap6_16(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]);
        }
    }
    for (out, rows) in out.iter_mut().zip(rows.array_windows::<6>()) {
        for i in 0..W {
            // Two filtered values still add up inside 16 bits; the products
            // do not.
            let outer = i32::from(rows[0][i] + rows[5][i]);
            let middle = i32::from(rows[1][i] + rows[4][i]);
            let inner = i32::from(rows[2][i] + rows[3][i]);
            let v = outer - 5 * middle + 20 * inner;
            out[i] = clip1((v + 512) >> 10);
        }
    }
}

/// Averages `out` with the full samples from patch position `(r0, c0)` on.
#[inline(always)]
fn average_full<const W: usize>(src: Source<'_>, r0: usize, c0: usize, out: &mut [[u8; W]]) {
    for (r, out) in out.iter_mut().enumerate() {
        average(out, src.row(r0 + r, c0, W));
    }
}

/// [`luma_block`] for a width known only at run time, into a flat buffer.
#[cfg(test)]
fn predict_luma(
    reference: &Plane,
    x0: i32,
    y0: i32,
    mv: (i32, i32),
    bw: usize,
    bh: usize,
    out: &mut [u8],
) {
    match bw {
        16 => luma_block(reference, x0, y0, mv, rows_mut::<16>(out, bh)),
        12 => luma_block(reference, x0, y0, mv, rows_mut::<12>(out, bh)),
        8 => luma_block(reference, x0, y0, mv, rows_mut::<8>(out, bh)),
        4 => luma_block(reference, x0, y0, mv, rows_mut::<4>(out, bh)),
        _ => unreachable!("a luma partition is a whole number of 4x4 blocks wide"),
    }
}

/// Predict one luma block from a reference plane. Spec 8.4.2.2.1.
///
/// `x0`, `y0` are the block's position in the *current* picture, and `mv` is
/// in quarter-sample units. `out` has one entry per row, at most 16.
///
/// The sixteen fractional positions are the spec's lettered grid: `(0, 0)` is
/// the full sample `G`, `(2, 2)` is the centre `j`, and the rest are half
/// positions or averages of two positions.
///
/// The fractional position is fixed for the whole block, so it is resolved
/// once, and each filter is a plain loop over a row of known width, which the
/// compiler vectorises. The spec's own wording is per sample — `half_h`,
/// `half_v` and `centre` say it that way, and the tests check this against
/// them.
pub fn luma_block<const W: usize>(
    reference: &Plane,
    x0: i32,
    y0: i32,
    mv: (i32, i32),
    out: &mut [[u8; W]],
) {
    // Arithmetic shift, not division: motion vectors are signed and the spec
    // floors toward negative infinity.
    let base_x = x0 + (mv.0 >> 2);
    let base_y = y0 + (mv.1 >> 2);
    let bh = out.len();
    let mut patch = [0u8; MAX_PATCH];

    if mv.0 & 3 == 0 && mv.1 & 3 == 0 {
        let src = Source::new(reference, base_x, base_y, W, bh, &mut patch);
        for (r, out) in out.iter_mut().enumerate() {
            out.copy_from_slice(src.row(r, 0, W));
        }
        return;
    }

    // The margin puts the full sample `G` two rows down and two columns along.
    let (left, top) = (base_x - 2, base_y - 2);
    let src = Source::new(reference, left, top, W + MARGIN, bh + MARGIN, &mut patch);
    let mut second = [[0u8; W]; 16];
    let second = &mut second[..bh];

    match (mv.0 & 3, mv.1 & 3) {
        // Between two columns: the half position, or its average with the
        // full sample on the nearer side.
        (2, 0) => return half_horizontal(src, 2, out),
        (x, 0) => {
            half_horizontal(src, 2, out);
            return average_full(src, 2, if x == 1 { 2 } else { 3 }, out);
        }
        // The same between two rows.
        (0, 2) => return half_vertical(src, 2, out),
        (0, y) => {
            half_vertical(src, 2, out);
            return average_full(src, if y == 1 { 2 } else { 3 }, 2, out);
        }
        (2, 2) => return half_both(src, out),
        // Beside the centre: its average with the nearest half position.
        (2, y) => {
            half_both(src, out);
            half_horizontal(src, if y == 1 { 2 } else { 3 }, second);
        }
        (x, 2) => {
            half_both(src, out);
            half_vertical(src, if x == 1 { 2 } else { 3 }, second);
        }
        // Diagonal quarter positions: the average of the two adjacent half
        // positions, never involving the centre.
        (x, y) => {
            half_horizontal(src, if y == 1 { 2 } else { 3 }, out);
            half_vertical(src, if x == 1 { 2 } else { 3 }, second);
        }
    }
    average(out.as_flattened_mut(), second.as_flattened());
}

/// [`chroma_block`] for a width known only at run time, into a flat buffer.
#[cfg(test)]
fn predict_chroma(
    reference: &Plane,
    x0: i32,
    y0: i32,
    mv: (i32, i32),
    bw: usize,
    bh: usize,
    out: &mut [u8],
) {
    match bw {
        8 => chroma_block(reference, x0, y0, mv, rows_mut::<8>(out, bh)),
        6 => chroma_block(reference, x0, y0, mv, rows_mut::<6>(out, bh)),
        4 => chroma_block(reference, x0, y0, mv, rows_mut::<4>(out, bh)),
        2 => chroma_block(reference, x0, y0, mv, rows_mut::<2>(out, bh)),
        _ => unreachable!("a chroma partition is a whole number of 2x2 blocks wide"),
    }
}

/// Predict one chroma block for 4:2:0. Spec 8.4.2.2.2.
///
/// `mv` is the *luma* motion vector in quarter-sample units. Chroma is half
/// resolution in both axes, so the same vector addresses eighth-sample
/// positions in the chroma plane, which is why no scaling appears here and the
/// fractional mask is 7 rather than 3. `out` has one entry per row, at most 8.
pub fn chroma_block<const W: usize>(
    reference: &Plane,
    x0: i32,
    y0: i32,
    mv: (i32, i32),
    out: &mut [[u8; W]],
) {
    // Arithmetic shift: motion vectors are signed and the spec floors toward
    // negative infinity, same as the luma path.
    let base_x = x0 + (mv.0 >> 3);
    let base_y = y0 + (mv.1 >> 3);
    let (xfrac, yfrac) = ((mv.0 & 7) as u16, (mv.1 & 7) as u16);
    let bh = out.len();
    let mut patch = [0u8; 9 * 9];

    if xfrac == 0 && yfrac == 0 {
        let src = Source::new(reference, base_x, base_y, W, bh, &mut patch);
        for (r, out) in out.iter_mut().enumerate() {
            out.copy_from_slice(src.row(r, 0, W));
        }
        return;
    }

    // Bilinear over eighths, spec 8-266, which reaches one sample past the
    // block. The weights add up to 64 and the inputs are samples, so the sum
    // fits 16 bits and the rounded result is already in 0..=255.
    let src = Source::new(reference, base_x, base_y, W + 1, bh + 1, &mut patch);
    let w_a = (8 - xfrac) * (8 - yfrac);
    let w_b = xfrac * (8 - yfrac);
    let w_c = (8 - xfrac) * yfrac;
    let w_d = xfrac * yfrac;
    for (r, out) in out.iter_mut().enumerate() {
        let upper = src.row(r, 0, W + 1);
        let lower = src.row(r + 1, 0, W + 1);
        for i in 0..W {
            let sum = w_a * u16::from(upper[i])
                + w_b * u16::from(upper[i + 1])
                + w_c * u16::from(lower[i])
                + w_d * u16::from(lower[i + 1]);
            out[i] = ((sum + 32) >> 6) as u8;
        }
    }
}

// -- Motion vector prediction ---------------------------------------------

/// The motion of one neighbouring partition, as clause 8.4.1.3.2 derives it.
///
/// A partition outside the picture or slice, or not decoded yet, and one that
/// does not use the list both have a zero vector and reference index -1. Only
/// the first kind counts as missing in clause 8.4.1.3.1, where the left
/// neighbour replaces two missing upper ones, so `available` keeps the two
/// apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Neighbour {
    pub mv: (i32, i32),
    /// The reference index in the list being predicted, or -1.
    pub ref_idx: i8,
    pub available: bool,
}

impl Neighbour {
    /// A partition that does not exist or cannot be used yet.
    pub const UNAVAILABLE: Neighbour = Neighbour {
        mv: (0, 0),
        ref_idx: -1,
        available: false,
    };

    /// A partition that is there but intra coded, or without the list.
    pub const INTRA: Neighbour = Neighbour {
        available: true,
        ..Self::UNAVAILABLE
    };

    /// A partition that uses the list.
    pub const fn moving(mv: (i32, i32), ref_idx: i8) -> Self {
        Self {
            mv,
            ref_idx,
            available: true,
        }
    }
}

/// Which partition of a macroblock is being predicted.
///
/// The 16x8 and 8x16 shapes override the median rule with a directional one,
/// because a partition split across an edge usually continues the motion of
/// the neighbour on that side. Spec 8.4.1.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Partition {
    /// Any shape that uses the plain median rule.
    Other,
    /// Upper half of a 16x8 split.
    Top16x8,
    /// Lower half of a 16x8 split.
    Bottom16x8,
    /// Left half of an 8x16 split.
    Left8x16,
    /// Right half of an 8x16 split.
    Right8x16,
}

#[inline]
fn median(a: i32, b: i32, c: i32) -> i32 {
    a + b + c - a.min(b).min(c) - a.max(b).max(c)
}

/// Derive the motion vector predictor. Spec 8.4.1.3.
///
/// `a` is the left neighbour, `b` the above neighbour, and `c` the
/// above-right neighbour — or the above-left neighbour when above-right is
/// unavailable, a substitution the caller performs since it depends on
/// macroblock addressing.
pub fn predict_mv(
    a: Neighbour,
    b: Neighbour,
    c: Neighbour,
    ref_idx: i8,
    partition: Partition,
) -> (i32, i32) {
    // Directional overrides come first: when the neighbour on the split's own
    // side references the same picture, use it outright.
    match partition {
        Partition::Top16x8 if b.ref_idx == ref_idx => return b.mv,
        Partition::Bottom16x8 if a.ref_idx == ref_idx => return a.mv,
        Partition::Left8x16 if a.ref_idx == ref_idx => return a.mv,
        Partition::Right8x16 if c.ref_idx == ref_idx => return c.mv,
        _ => {}
    }

    // Clause 8.4.1.3.1: along the top edge of a picture or slice only the
    // left neighbour is there, and it stands in for the other two.
    let (b, c) = match (a.available, b.available || c.available) {
        (true, false) => (a, a),
        _ => (b, c),
    };

    // A single neighbour with the same reference decides alone.
    let [from_a, from_b, from_c] = [a, b, c].map(|n| n.ref_idx == ref_idx);
    match (from_a, from_b, from_c) {
        (true, false, false) => return a.mv,
        (false, true, false) => return b.mv,
        (false, false, true) => return c.mv,
        _ => {}
    }

    (
        median(a.mv.0, b.mv.0, c.mv.0),
        median(a.mv.1, b.mv.1, c.mv.1),
    )
}

/// Derive the motion vector for a P_Skip macroblock. Spec 8.4.1.1.
///
/// Skip is the common case in surveillance footage — most of the frame does
/// not move — so this path carries far more macroblocks than the rest of the
/// module combined.
///
/// `a_present` and `b_present` say whether the left and above *macroblocks*
/// exist and belong to this slice. That is a different question from whether
/// `a` and `b` carry motion: an intra neighbour is a perfectly present
/// macroblock that simply has no vector, and it yields
/// [`Neighbour::UNAVAILABLE`] here just as a missing one does. The spec
/// distinguishes them — only a *missing* neighbour forces the zero vector,
/// while an intra one falls through to the median — so the caller has to say
/// which it is.
pub fn predict_skip_mv(
    a: Neighbour,
    b: Neighbour,
    c: Neighbour,
    a_present: bool,
    b_present: bool,
) -> (i32, i32) {
    // A missing neighbour, or an immediately-adjacent one that is itself
    // stationary against reference 0, forces a zero vector rather than a
    // median. This is what makes static scenes collapse to almost no bits.
    if !a_present
        || !b_present
        || (a.ref_idx == 0 && a.mv == (0, 0))
        || (b.ref_idx == 0 && b.mv == (0, 0))
    {
        return (0, 0);
    }
    predict_mv(a, b, c, 0, Partition::Other)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_plane(v: u8, w: usize, h: usize) -> Vec<u8> {
        vec![v; w * h]
    }

    fn plane<'a>(data: &'a [u8], w: usize, h: usize) -> Plane<'a> {
        Plane {
            data,
            width: w,
            height: h,
            stride: w,
        }
    }

    #[test]
    fn averaging_rounds_up_at_the_half() {
        let mut a = [0u8, 1, 2, 127, 128, 254, 255, 10];
        let b = [0u8, 1, 3, 128, 129, 255, 255, 20];
        average(&mut a, &b);
        assert_eq!(a, [0, 1, 3, 128, 129, 255, 255, 15]);
    }

    #[test]
    fn weighting_rounds_down_and_clips() {
        let cases = [
            (100, 1, 3, 0, 150),
            (101, 1, 1, 0, 51),
            (100, 6, 64, 5, 105),
            (100, 1, -1, 127, 77),
            (200, 1, -2, 127, 0),
            (255, 0, 127, 127, 255),
            (10, 0, 1, -20, 0),
        ];
        for (s, log2_denom, weight, offset, expected) in cases {
            let mut samples = [s];
            apply_weight(
                &mut samples,
                Weight {
                    log2_denom,
                    weight,
                    offset,
                },
            );
            assert_eq!(
                samples[0], expected,
                "s={s} log2_denom={log2_denom} weight={weight} offset={offset}"
            );
        }
    }

    #[test]
    fn implicit_weighting_applies_each_list_weight() {
        // Distinct weights catch a swap: list 0 has w0=48 and list 1 w1=16.
        let mut a = [100u8, 0, 255];
        let b = [200u8, 255, 0];
        implicit_average(&mut a, &b, 48, 16);
        assert_eq!(a, [125, 64, 191]);
        // The weights are 6-bit fixed point: w0=w1=32 averages.
        let mut a = [100u8];
        implicit_average(&mut a, &[200], 32, 32);
        assert_eq!(a, [150]);
    }

    #[test]
    fn a_unit_weight_in_any_denominator_leaves_samples_unchanged() {
        for d in 0..=6u8 {
            for value in 0..=255u8 {
                let mut samples = [value];
                apply_weight(
                    &mut samples,
                    Weight {
                        log2_denom: d,
                        weight: 1 << d,
                        offset: 0,
                    },
                );
                assert_eq!(samples[0], value, "value {value} at log2_denom {d}");
            }
        }
    }

    /// The spec's own per-sample wording, transcribed straight from 8.4.2.2.1.
    ///
    /// Kept as a test fixture rather than as the implementation: it is the
    /// definition [`predict_luma`] has to match, and it is obviously correct
    /// in a way that a block-at-a-time filter with a gathered patch and shared
    /// intermediates is not.
    fn per_sample(p: &Plane, x: i32, y: i32, xfrac: usize, yfrac: usize) -> u8 {
        let v = match (xfrac, yfrac) {
            (0, 0) => p.at(x, y),

            (2, 0) => round_half(half_h(p, x, y)),
            (1, 0) => (p.at(x, y) + round_half(half_h(p, x, y)) + 1) >> 1,
            (3, 0) => (p.at(x + 1, y) + round_half(half_h(p, x, y)) + 1) >> 1,

            (0, 2) => round_half(half_v(p, x, y)),
            (0, 1) => (p.at(x, y) + round_half(half_v(p, x, y)) + 1) >> 1,
            (0, 3) => (p.at(x, y + 1) + round_half(half_v(p, x, y)) + 1) >> 1,

            (2, 2) => round_centre(centre(p, x, y)),
            (1, 2) => (round_half(half_v(p, x, y)) + round_centre(centre(p, x, y)) + 1) >> 1,
            (3, 2) => (round_centre(centre(p, x, y)) + round_half(half_v(p, x + 1, y)) + 1) >> 1,
            (2, 1) => (round_half(half_h(p, x, y)) + round_centre(centre(p, x, y)) + 1) >> 1,
            (2, 3) => (round_centre(centre(p, x, y)) + round_half(half_h(p, x, y + 1)) + 1) >> 1,

            (1, 1) => (round_half(half_h(p, x, y)) + round_half(half_v(p, x, y)) + 1) >> 1,
            (3, 1) => (round_half(half_h(p, x, y)) + round_half(half_v(p, x + 1, y)) + 1) >> 1,
            (1, 3) => (round_half(half_v(p, x, y)) + round_half(half_h(p, x, y + 1)) + 1) >> 1,
            (3, 3) => (round_half(half_v(p, x + 1, y)) + round_half(half_h(p, x, y + 1)) + 1) >> 1,

            _ => unreachable!(),
        };
        clip1(v)
    }

    /// The block filter must agree with that definition sample for sample, at
    /// every fractional position and every partition shape.
    ///
    /// Noise, not a gradient: a smooth reference makes wrong tap weights and
    /// transposed positions produce nearly the right answer, which is exactly
    /// the class of bug this guards. Several of the positions deliberately
    /// hang off the edge of the reference, where the gathered patch has to
    /// reproduce the spec's edge clamping.
    #[test]
    fn block_interpolation_matches_the_per_sample_definition() {
        let (w, h) = (48usize, 40usize);
        let mut data = vec![0u8; w * h];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for v in &mut data {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *v = (seed >> 33) as u8;
        }
        let p = plane(&data, w, h);

        for (bw, bh) in [(16, 16), (16, 8), (12, 16), (12, 4), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
            for (x0, y0) in [
                (8, 8),
                (0, 0),
                (w as i32 - bw as i32, h as i32 - bh as i32),
                (-3, 6),
                (6, -3),
                (w as i32 - 2, h as i32 - 2),
            ] {
                // Spans every fractional position, with the integer part both
                // negative and positive so the arithmetic shift is exercised.
                for mvy in -6..=6 {
                    for mvx in -6..=6 {
                        let mut out = vec![0u8; bw * bh];
                        predict_luma(&p, x0, y0, (mvx, mvy), bw, bh, &mut out);
                        for j in 0..bh {
                            for i in 0..bw {
                                let x = x0 + (mvx >> 2) + i as i32;
                                let y = y0 + (mvy >> 2) + j as i32;
                                let want =
                                    per_sample(&p, x, y, (mvx & 3) as usize, (mvy & 3) as usize);
                                assert_eq!(
                                    out[j * bw + i],
                                    want,
                                    "{bw}x{bh} at ({x0}, {y0}) mv ({mvx}, {mvy}) sample ({i}, {j})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Spec 8.4.2.2.2 per sample: four clamped loads and the bilinear weights.
    ///
    /// Same role as [`per_sample`] for luma — the definition the block path
    /// has to match, including at the picture edge where the gathered patch
    /// must reproduce the clamps.
    fn per_sample_chroma(p: &Plane, x: i32, y: i32, xfrac: i32, yfrac: i32) -> u8 {
        let a = p.at(x, y);
        let b = p.at(x + 1, y);
        let c = p.at(x, y + 1);
        let d = p.at(x + 1, y + 1);
        let v = ((8 - xfrac) * (8 - yfrac) * a
            + xfrac * (8 - yfrac) * b
            + (8 - xfrac) * yfrac * c
            + xfrac * yfrac * d
            + 32)
            >> 6;
        clip1(v)
    }

    /// Chroma counterpart of [`block_interpolation_matches_the_per_sample_definition`].
    ///
    /// Eighth-sample vectors instead of quarter, and the partitions chroma
    /// actually sees, which are the luma ones at half size. Noise and edge-hanging positions for the same
    /// reasons as the luma test.
    #[test]
    fn chroma_block_interpolation_matches_the_per_sample_definition() {
        let (w, h) = (40usize, 32usize);
        let mut data = vec![0u8; w * h];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut data {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *v = (seed >> 33) as u8;
        }
        let p = plane(&data, w, h);

        for (bw, bh) in [(8, 8), (8, 4), (6, 8), (6, 2), (4, 8), (4, 4), (2, 4), (2, 2)] {
            for (x0, y0) in [
                (4, 4),
                (0, 0),
                (w as i32 - bw as i32, h as i32 - bh as i32),
                (-2, 3),
                (3, -2),
                (w as i32 - 1, h as i32 - 1),
            ] {
                // Covers every eighth-sample fraction, with the integer part
                // both negative and positive so the arithmetic shift is
                // exercised the same way it is for luma.
                for mvy in -14..=14 {
                    for mvx in -14..=14 {
                        let mut out = vec![0u8; bw * bh];
                        predict_chroma(&p, x0, y0, (mvx, mvy), bw, bh, &mut out);
                        for j in 0..bh {
                            for i in 0..bw {
                                let x = x0 + (mvx >> 3) + i as i32;
                                let y = y0 + (mvy >> 3) + j as i32;
                                let want = per_sample_chroma(&p, x, y, mvx & 7, mvy & 7);
                                assert_eq!(
                                    out[j * bw + i],
                                    want,
                                    "{bw}x{bh} at ({x0}, {y0}) mv ({mvx}, {mvy}) sample ({i}, {j})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Every fractional position is a weighted average whose weights sum to a
    /// power of two, so a constant reference must predict that constant
    /// exactly. Broadest available check on the interpolation: it exercises
    /// all sixteen positions and any tap or shift error breaks it.
    #[test]
    fn constant_reference_predicts_the_constant() {
        for v in [0u8, 1, 37, 128, 254, 255] {
            let data = flat_plane(v, 32, 32);
            let p = plane(&data, 32, 32);
            for mvy in 0..4 {
                for mvx in 0..4 {
                    let mut out = [0u8; 64];
                    predict_luma(&p, 8, 8, (mvx, mvy), 8, 8, &mut out);
                    assert!(
                        out.iter().all(|&s| s == v),
                        "luma frac ({mvx},{mvy}) on constant {v} gave {:?}",
                        &out[..8]
                    );
                }
            }
            for mvy in 0..8 {
                for mvx in 0..8 {
                    let mut out = [0u8; 16];
                    predict_chroma(&p, 4, 4, (mvx, mvy), 4, 4, &mut out);
                    assert!(
                        out.iter().all(|&s| s == v),
                        "chroma frac ({mvx},{mvy}) on constant {v} was not constant"
                    );
                }
            }
        }
    }

    #[test]
    fn full_sample_position_copies_the_reference() {
        let mut data = vec![0u8; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                data[y * 32 + x] = (x * 3 + y * 7) as u8;
            }
        }
        let p = plane(&data, 32, 32);

        let mut out = [0u8; 64];
        // +2 samples right, +1 down, in quarter-sample units.
        predict_luma(&p, 8, 8, (8, 4), 8, 8, &mut out);
        for j in 0..8 {
            for i in 0..8 {
                assert_eq!(
                    out[j * 8 + i],
                    data[(9 + j) * 32 + (10 + i)],
                    "at ({i},{j})"
                );
            }
        }
    }

    /// The six-tap filter is exact on linear input: its taps sum to 32 and it
    /// is symmetric, so a half-sample position on a ramp must land precisely
    /// on the midpoint. This pins the tap values, which the constant test
    /// cannot see.
    #[test]
    fn half_sample_on_a_ramp_hits_the_midpoint() {
        let w = 40;
        let mut data = vec![0u8; w * w];
        for y in 0..w {
            for x in 0..w {
                // Slope 4 keeps midpoints on integers, so the expected value
                // is unambiguous rather than a rounding argument.
                data[y * w + x] = (4 * x + 20) as u8;
            }
        }
        let p = plane(&data, w, w);

        let mut out = [0u8; 16];
        predict_luma(&p, 10, 10, (2, 0), 4, 4, &mut out);
        for j in 0..4 {
            for i in 0..4 {
                let left = 4 * (10 + i) + 20;
                let expected = left + 2; // midpoint of a slope-4 ramp
                assert_eq!(out[j * 4 + i] as usize, expected, "at ({i},{j})");
            }
        }
    }

    /// The spec notes the centre position may be computed by filtering
    /// horizontally then vertically, or the transpose, with identical results.
    /// Checking that here validates the intermediate is unrounded, which is
    /// the thing that makes the two orders agree.
    #[test]
    fn centre_is_order_independent() {
        let w = 40;
        let mut data = vec![0u8; w * w];
        let mut seed = 7u32;
        for s in data.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = (seed >> 24) as u8;
        }
        let p = plane(&data, w, w);

        for y in 6..12 {
            for x in 6..12 {
                let vertical_of_horizontal = centre(&p, x, y);
                let horizontal_of_vertical = tap6(
                    half_v(&p, x - 2, y),
                    half_v(&p, x - 1, y),
                    half_v(&p, x, y),
                    half_v(&p, x + 1, y),
                    half_v(&p, x + 2, y),
                    half_v(&p, x + 3, y),
                );
                assert_eq!(
                    vertical_of_horizontal, horizontal_of_vertical,
                    "centre disagreed at ({x},{y})"
                );
            }
        }
    }

    /// Motion vectors legitimately point outside the reference picture, and
    /// the spec repeats the edge sample when they do. Must not panic, and must
    /// produce the edge value rather than garbage.
    #[test]
    fn out_of_bounds_motion_clamps_to_the_edge() {
        let mut data = vec![0u8; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                data[y * 16 + x] = (x + y) as u8;
            }
        }
        let p = plane(&data, 16, 16);

        // Far off the top-left corner: every sample must be the corner value.
        let mut out = [0u8; 16];
        predict_luma(&p, 0, 0, (-400, -400), 4, 4, &mut out);
        assert!(out.iter().all(|&s| s == data[0]), "got {out:?}");

        // Far off the bottom-right corner.
        predict_luma(&p, 15, 15, (400, 400), 4, 4, &mut out);
        let corner = data[15 * 16 + 15];
        assert!(out.iter().all(|&s| s == corner), "got {out:?}");

        // Straddling an edge must not panic either, and the samples that fall
        // outside must repeat the corner rather than wrapping around.
        let mut chroma = [0u8; 64];
        predict_chroma(&p, 0, 0, (-3, -3), 8, 8, &mut chroma);
        assert_eq!(chroma[0], data[0], "corner sample should be repeated");
    }

    /// Negative motion vectors must floor, not truncate toward zero: a -1
    /// quarter-sample vector is a fractional position, not a whole sample.
    #[test]
    fn negative_vectors_floor_rather_than_truncate() {
        let w = 32;
        let mut data = vec![0u8; w * w];
        for y in 0..w {
            for x in 0..w {
                data[y * w + x] = (x * 4) as u8;
            }
        }
        let p = plane(&data, w, w);

        // -4 quarter-samples is exactly one whole sample left.
        let mut whole = [0u8; 16];
        predict_luma(&p, 10, 10, (-4, 0), 4, 4, &mut whole);
        for (i, &got) in whole.iter().take(4).enumerate() {
            assert_eq!(got as usize, (9 + i) * 4);
        }

        // -1 quarter-sample must be a fractional position between samples 9
        // and 10, so it cannot equal either whole-sample prediction.
        let mut frac = [0u8; 16];
        predict_luma(&p, 10, 10, (-1, 0), 4, 4, &mut frac);
        let mut at_ten = [0u8; 16];
        predict_luma(&p, 10, 10, (0, 0), 4, 4, &mut at_ten);
        assert_ne!(frac, whole);
        assert_ne!(frac, at_ten);
    }

    #[test]
    fn chroma_bilinear_interpolates_linearly() {
        let w = 16;
        let mut data = vec![0u8; w * w];
        for y in 0..w {
            for x in 0..w {
                data[y * w + x] = (8 * x) as u8;
            }
        }
        let p = plane(&data, w, w);

        // Four eighths across is the exact midpoint of a slope-8 ramp.
        let mut out = [0u8; 16];
        predict_chroma(&p, 4, 4, (4, 0), 4, 4, &mut out);
        for (i, &got) in out.iter().take(4).enumerate() {
            assert_eq!(got as usize, 8 * (4 + i) + 4, "at {i}");
        }
    }

    // -- Motion vector prediction ----------------------------------------

    fn n(mv: (i32, i32), ref_idx: i8) -> Neighbour {
        Neighbour::moving(mv, ref_idx)
    }

    #[test]
    fn median_is_used_when_several_neighbours_match() {
        let p = predict_mv(
            n((10, -4), 0),
            n((2, 8), 0),
            n((6, 0), 0),
            0,
            Partition::Other,
        );
        assert_eq!(p, (6, 0));
    }

    /// A single matching reference index wins outright, even when its vector
    /// is the outlier the median would discard.
    #[test]
    fn a_lone_matching_reference_wins_over_the_median() {
        let p = predict_mv(
            n((100, 100), 0),
            n((2, 2), 1),
            n((4, 4), 1),
            0,
            Partition::Other,
        );
        assert_eq!(p, (100, 100));
    }

    #[test]
    fn directional_rules_apply_to_split_partitions() {
        let a = n((10, 10), 0);
        let b = n((20, 20), 0);
        let c = n((30, 30), 0);

        assert_eq!(predict_mv(a, b, c, 0, Partition::Top16x8), (20, 20));
        assert_eq!(predict_mv(a, b, c, 0, Partition::Bottom16x8), (10, 10));
        assert_eq!(predict_mv(a, b, c, 0, Partition::Left8x16), (10, 10));
        assert_eq!(predict_mv(a, b, c, 0, Partition::Right8x16), (30, 30));

        // With no reference match the directional rule does not apply and the
        // median takes over.
        let p = predict_mv(
            n((10, 10), 1),
            n((20, 20), 1),
            n((30, 30), 1),
            0,
            Partition::Top16x8,
        );
        assert_eq!(p, (20, 20), "median of the three");
    }

    #[test]
    fn missing_upper_neighbours_fall_back_to_the_left() {
        let a = n((7, -3), 0);
        let p = predict_mv(
            a,
            Neighbour::UNAVAILABLE,
            Neighbour::UNAVAILABLE,
            0,
            Partition::Other,
        );
        assert_eq!(p, (7, -3));
    }

    /// Only truly *missing* upper neighbours let the left one stand in for
    /// all three. An intra-coded upper neighbour is present and contributes a
    /// zero vector to the median rather than being replaced by the left.
    /// The left neighbour here references a different picture from the one
    /// being predicted, so substitution would change the predictor.
    #[test]
    fn intra_upper_neighbours_do_not_fall_back_to_the_left() {
        let a = n((7, -3), 1);
        assert_eq!(
            predict_mv(
                a,
                Neighbour::INTRA,
                Neighbour::UNAVAILABLE,
                0,
                Partition::Other,
            ),
            (0, 0),
            "intra above, unavailable above-right"
        );
        assert_eq!(
            predict_mv(
                a,
                Neighbour::UNAVAILABLE,
                Neighbour::INTRA,
                0,
                Partition::Other,
            ),
            (0, 0),
            "unavailable above, intra above-right"
        );
        assert_eq!(
            predict_mv(a, Neighbour::INTRA, Neighbour::INTRA, 0, Partition::Other),
            (0, 0),
            "both upper neighbours intra"
        );
        // When both upper neighbours really are missing, the left neighbour
        // still stands in for them even against a different reference.
        assert_eq!(
            predict_mv(
                a,
                Neighbour::UNAVAILABLE,
                Neighbour::UNAVAILABLE,
                0,
                Partition::Other,
            ),
            (7, -3)
        );
    }

    #[test]
    fn all_neighbours_missing_predicts_zero() {
        let p = predict_mv(
            Neighbour::UNAVAILABLE,
            Neighbour::UNAVAILABLE,
            Neighbour::UNAVAILABLE,
            0,
            Partition::Other,
        );
        assert_eq!(p, (0, 0));
    }

    #[test]
    fn skip_collapses_to_zero_next_to_a_stationary_neighbour() {
        let moving = n((40, 40), 0);

        // A stationary left neighbour forces zero.
        assert_eq!(
            predict_skip_mv(n((0, 0), 0), moving, moving, true, true),
            (0, 0),
            "stationary left neighbour"
        );
        // So does a stationary one above.
        assert_eq!(
            predict_skip_mv(moving, n((0, 0), 0), moving, true, true),
            (0, 0),
            "stationary neighbour above"
        );
        // As does an absent neighbour.
        assert_eq!(
            predict_skip_mv(Neighbour::UNAVAILABLE, moving, moving, false, true),
            (0, 0),
            "absent left neighbour"
        );
    }

    /// An intra neighbour is present but carries no vector. The spec forces
    /// zero only for a *missing* neighbour, so this must fall through to the
    /// median — where the intra neighbour contributes a zero vector like any
    /// other unusable one, but does not veto the prediction.
    #[test]
    fn an_intra_neighbour_does_not_force_a_zero_skip_vector() {
        let moving = n((40, 40), 0);
        assert_eq!(
            predict_skip_mv(Neighbour::UNAVAILABLE, moving, moving, true, true),
            (40, 40),
        );
    }

    #[test]
    fn skip_uses_the_predictor_when_neighbours_are_moving() {
        let p = predict_skip_mv(n((8, 4), 0), n((8, 4), 0), n((8, 4), 0), true, true);
        assert_eq!(p, (8, 4));
    }
}
