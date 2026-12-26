//! Inter prediction: motion compensation and motion vector prediction.
//!
//! Spec 8.4. Scope here follows what the streams in scope emit: P and B
//! slices, single- and multi-reference prediction, bi-prediction, and explicit
//! and implicit weights. B-slice direct-mode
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
//! instructions by itself. [`crate::avx2`] has them compiled twice. The spec's own
//! per-sample wording is kept under `#[cfg(test)]` and the block paths are
//! checked against it.


/// Explicit weighting for one reference and one plane. Spec 8.4.2.3.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Weight {
    pub log2_denom: u8,
    pub weight: i32,
    pub offset: i32,
}

/// The weights a slice sends for one reference list, indexed by `ref_idx`.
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
    /// The table for the field macroblocks of a frame, whose lists have both
    /// fields of every frame in turn (8.4.2.3, `refIdxL0WP`).
    pub fn for_fields(&self) -> Self {
        fn twice<T: Copy>(entries: &[T]) -> Vec<T> {
            entries.iter().flat_map(|&entry| [entry; 2]).collect()
        }
        Self {
            luma: twice(&self.luma),
            chroma: twice(&self.chroma),
        }
    }

    /// The weights of all three planes for `ref_idx`.
    pub fn planes(&self, ref_idx: i8) -> [Option<Weight>; 3] {
        [self.luma(ref_idx), self.chroma(ref_idx, 0), self.chroma(ref_idx, 1)]
    }

    /// Whether the slice sent weights for `ref_idx` in any plane.
    pub fn has(&self, ref_idx: i8) -> bool {
        let idx = usize::from(ref_idx as u8);
        self.luma.get(idx).is_some_and(Option::is_some)
            || self.chroma.get(idx).is_some_and(Option::is_some)
    }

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
#[inline]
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

/// Samples per line of a tile, see [`Lines`]: one line of the processor's
/// cache.
pub const TILE: usize = 64;

/// Something to predict blocks from: luma, or one or both chroma planes.
pub trait Reference {
    /// Points `rows` at the rows of the block with `N` columns whose top-left
    /// is `at`, the edge samples of the picture repeated outside it. Rows that
    /// cannot be read where they are go to `copied`.
    ///
    /// A row covers `SPAN` samples: more than `N` if it has the block in both
    /// chroma planes, see [`CHROMA_SPAN`].
    fn block_rows<'a, const N: usize, const SPAN: usize>(
        &'a self,
        at: (i32, i32),
        copied: &'a mut Option<Copied>,
        rows: &mut [&'a [u8; SPAN]],
    );
}

/// The samples of a decoded picture: its luma plane or both chroma planes.
///
/// A picture that is still being decoded on another thread hands its lines
/// out in pieces of `1 << piece_shift()` lines each; reading one may wait for
/// it. Asking only for the pieces a block needs is what lets the block be
/// predicted before the rest of the picture exists.
///
/// A piece consists of tiles, each with the next 64 columns of luma, or with
/// the next 32 of Cb in its left half and of Cr in the right one.
pub trait Tiles {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    /// How many columns of a plane a tile has.
    const PART: usize;
    /// The base-two logarithm of the number of lines in a piece.
    fn piece_shift(&self) -> u32;
    /// How many entries of [`Self::tile`] further the next line is.
    fn step(&self) -> usize;
    /// The lines of a tile of piece `piece`, starting with its first one.
    fn tile(&self, piece: usize, tile: usize) -> &[[u8; TILE]];
}

/// A plane in whole lines, one after the other. The encoder keeps its pictures
/// like that.
#[derive(Debug, Clone, Copy)]
pub struct Plane<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

impl Reference for Plane<'_> {
    #[inline(always)]
    fn block_rows<'a, const N: usize, const SPAN: usize>(
        &'a self,
        (x0, y0): (i32, i32),
        copied: &'a mut Option<Copied>,
        rows: &mut [&'a [u8; SPAN]],
    ) {
        const { assert!(N == SPAN) };
        if is_inside::<N>((self.width, self.height), (x0, y0), rows.len()) {
            let mut samples = &self.data[y0 as usize * self.stride + x0 as usize..];
            for row in rows {
                *row = columns(samples, 0);
                samples = samples.get(self.stride..).unwrap_or_default();
            }
            return;
        }
        let copied = copied.insert([[0; TILE]; LUMA_INPUT]);
        for (copied, y) in copied.iter_mut().zip(y0..).take(rows.len()) {
            let y = y.clamp(0, self.height as i32 - 1) as usize;
            let line = &self.data[y * self.stride..][..self.width];
            repeat_edges(self.width, x0, &mut copied[..N], |x| &line[x..]);
        }
        for (row, copied) in rows.iter_mut().zip(&*copied) {
            *row = columns(copied, 0);
        }
    }
}

/// Whether the block with `N` columns and `rows` rows whose top-left is `at`
/// lies in a picture of this size.
#[inline(always)]
fn is_inside<const N: usize>(size: (usize, usize), at: (i32, i32), rows: usize) -> bool {
    at.0 >= 0 && at.1 >= 0 && at.0 as usize + N <= size.0 && at.1 as usize + rows <= size.1
}

#[cfg(test)]
impl Plane<'_> {
    /// Fetch a sample, clamping coordinates into the picture.
    ///
    /// Spec 8.4.2.2.1 requires exactly this: motion vectors may point outside
    /// the reference picture, and the edge sample is repeated when they do.
    /// Encoders rely on it, so it is a decoding rule rather than a safety net.
    /// Only the per-sample definitions use this; [`repeat_edges`] clamps by rows.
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
#[inline]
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

/// Combines two predictions `a` (list 0) and `b` (list 1) into `a` with the
/// explicit weight of each, spec 8-299. Both weights have the same
/// denominator, and both predictions the same length.
#[inline]
pub fn explicit_average(a: &mut [u8], b: &[u8], first: Weight, second: Weight) {
    debug_assert_eq!(a.len(), b.len());
    let round = 1 << first.log2_denom;
    let shift = first.log2_denom + 1;
    let offset = (first.offset + second.offset + 1) >> 1;
    for (sample, &other) in a.iter_mut().zip(b) {
        let sum = i32::from(*sample) * first.weight + i32::from(other) * second.weight;
        *sample = clip1(((sum + round) >> shift) + offset);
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
/// Written per sample, as the spec writes it. [`luma_block`] does not call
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

/// Rows and columns of the luma filter's input, and of the chroma filter's.
const LUMA_INPUT: usize = 16 + MARGIN;
const CHROMA_INPUT: usize = 8 + 1;

/// How far after a sample of Cb the one of Cr at the same place is.
const CHROMA_APART: usize = TILE / 2;

/// How many samples a row of the chroma filter's input covers that has both
/// planes, and one without the filter's margin. What lies between the two
/// planes' samples is not used.
const CHROMA_SPAN: usize = CHROMA_APART + CHROMA_INPUT;
const CHROMA_COPY_SPAN: usize = CHROMA_APART + 8;

/// The rows of one block with the filter's margin around them: either straight
/// out of the reference picture, or out of a [`Copied`] block.
///
/// They are kept as one reference per row because they can lie in different
/// pieces of the picture. The length is that of the widest block for all, so
/// that no filter has to check it.
type Rows<'a, const N: usize, const ROWS: usize> = [&'a [u8; N]; ROWS];

/// The rows of a block that cannot be read where they are, as lines of a tile
/// of their own.
type Copied = [[u8; TILE]; LUMA_INPUT];

impl<T: Tiles> Reference for T {
    /// A block that lies in one tile is read where it is. One that lies in two
    /// is put together in `copied`.
    #[inline(always)]
    fn block_rows<'a, const N: usize, const SPAN: usize>(
        &'a self,
        (x0, y0): (i32, i32),
        copied: &'a mut Option<Copied>,
        rows: &mut [&'a [u8; SPAN]],
    ) {
        const { assert!(N <= T::PART / 2 && SPAN == TILE - T::PART + N) };
        if !is_inside::<N>((self.width(), self.height()), (x0, y0), rows.len()) {
            let copied = copied.insert([[0; TILE]; LUMA_INPUT]);
            copy_over_edges(self, (x0, y0), N, &mut copied[..rows.len()]);
            for (row, copied) in rows.iter_mut().zip(&*copied) {
                *row = columns(copied, 0);
            }
            return;
        }
        let (x, y) = (x0 as usize, y0 as usize);
        let (tile, column) = (x / T::PART, x % T::PART);
        let (shift, step) = (self.piece_shift(), self.step());
        let mut piece = y >> shift;
        let mut line = y - (piece << shift);
        if column + N <= T::PART {
            let mut left = rows;
            while !left.is_empty() {
                let (now, later) = left.split_at_mut(left.len().min((1 << shift) - line));
                let samples = self.tile(piece, tile);
                for (row, lines) in now.iter_mut().zip(samples[line * step..].chunks(step)) {
                    *row = columns(&lines[0], column);
                }
                left = later;
                piece += 1;
                line = 0;
            }
            return;
        }
        let copied = copied.insert([[0; TILE]; LUMA_INPUT]);
        let mut left = &mut copied[..rows.len()];
        while !left.is_empty() {
            let (now, later) = left.split_at_mut(left.len().min((1 << shift) - line));
            let (this, next) = (self.tile(piece, tile), self.tile(piece, tile + 1));
            let (this, next) = (&this[line * step..], &next[line * step..]);
            for (row, (this, next)) in now.iter_mut().zip(this.chunks(step).zip(next.chunks(step))) {
                let (this, next) = (&this[0], &next[0]);
                // The second half of the columns in `this` and then the first
                // half of those in `next`, for each plane they have.
                for start in (0..TILE).step_by(T::PART) {
                    let middle = start + T::PART / 2;
                    row[start..middle].copy_from_slice(&this[middle..][..T::PART / 2]);
                    row[middle..start + T::PART].copy_from_slice(&next[start..][..T::PART / 2]);
                }
            }
            left = later;
            piece += 1;
            line = 0;
        }
        for (row, copied) in rows.iter_mut().zip(&*copied) {
            *row = columns(copied, column - T::PART / 2);
        }
    }
}

/// Fills the first `n` columns of `rows`, in each plane they have, with the
/// samples whose top-left is `(x0, y0)`, repeating the edge samples of the
/// picture outside it.
#[inline(never)]
fn copy_over_edges<T: Tiles>(p: &T, (x0, y0): (i32, i32), n: usize, rows: &mut [[u8; TILE]]) {
    let (shift, step) = (p.piece_shift(), p.step());
    for (row, y) in rows.iter_mut().zip(y0..) {
        let y = y.clamp(0, p.height() as i32 - 1) as usize;
        let piece = y >> shift;
        let line = (y - (piece << shift)) * step;
        for start in (0..TILE).step_by(T::PART) {
            repeat_edges(p.width(), x0, &mut row[start..start + n], |x| {
                &p.tile(piece, x / T::PART)[line][start..start + T::PART][x % T::PART..]
            });
        }
    }
}

/// Fills `row` with samples of a line that has `width`, starting at column
/// `x0`, with its first and last one repeated outside. `samples` gives those
/// from a column of the line on, as many as lie next to each other.
#[inline(always)]
fn repeat_edges<'a>(
    width: usize,
    x0: i32,
    row: &mut [u8],
    samples: impl Fn(usize) -> &'a [u8],
) {
    let n = row.len() as i32;
    let left = (-x0).clamp(0, n) as usize;
    let right = (width as i32 - x0).clamp(left as i32, n) as usize;
    row[..left].fill(samples(0)[0]);
    row[right..].fill(samples(width - 1)[0]);
    let (mut x, mut row) = (x0.max(0) as usize, &mut row[left..right]);
    while !row.is_empty() {
        let samples = samples(x);
        let (now, later) = row.split_at_mut(row.len().min(samples.len()));
        now.copy_from_slice(&samples[..now.len()]);
        x += now.len();
        row = later;
    }
}

/// `N` samples of a row from column `c` on.
///
/// An array rather than a slice: its length is known when the code is
/// compiled, which is what lets the filters be compiled to vector instructions
/// although every row is a separate reference. For the same reason the filters
/// below write rows of samples through a reference. Returned by value, an
/// array of eight bytes counts as one integer, and the compiler then puts it
/// together byte by byte.
#[inline(always)]
fn columns<const N: usize>(row: &[u8], c: usize) -> &[u8; N] {
    row[c..].first_chunk().expect("the row covers the filter's margin")
}

/// The six-tap filter `(1, -5, 20, 20, -5, 1)` for a whole row at once,
/// unrounded, `s[0]` to `s[5]` being its six inputs. The result lies in
/// -2550..=10710, so 16 bits hold it with room for the rounding.
#[inline(always)]
fn tap6_row<const W: usize>(s: [&[u8; W]; 6], out: &mut [i16; W]) {
    for i in 0..W {
        let outer = i16::from(s[0][i]) + i16::from(s[5][i]);
        let middle = i16::from(s[1][i]) + i16::from(s[4][i]);
        let inner = i16::from(s[2][i]) + i16::from(s[3][i]);
        out[i] = outer + 5 * (4 * inner - middle);
    }
}

/// How far apart the inputs of a filter between columns are: one sample.
///
/// The compiler is not told the number. Where it knows that the inputs
/// overlap, it loads the samples once and shuffles them into place, which
/// takes twice as long as loading each input from where it is.
#[inline(always)]
fn one_column() -> usize {
    std::hint::black_box(1) & 1
}

/// [`tap6_row`] between the columns of a row that starts two samples before
/// the block. `step` is [`one_column`].
#[inline(always)]
fn tap6_columns<const W: usize>(row: &[u8; LUMA_INPUT], step: usize, out: &mut [i16; W]) {
    let inputs = [
        columns(row, 0),
        columns(row, step),
        columns(row, 2 * step),
        columns(row, 3 * step),
        columns(row, 4 * step),
        columns(row, 5 * step),
    ];
    tap6_row(inputs, out);
}

/// Rounds and clips single-pass six-tap results to samples. Spec 8-247.
#[inline(always)]
fn round_half_row<const W: usize>(row: &[i16; W], out: &mut [u8; W]) {
    for i in 0..W {
        out[i] = ((row[i] + 16) >> 5).clamp(0, 255) as u8;
    }
}

/// Half-sample positions between two columns (`b`, `s`), from patch row
/// `first` on.
#[inline(always)]
fn half_horizontal<const W: usize>(src: &Rows<'_, LUMA_INPUT, LUMA_INPUT>, first: usize, out: &mut [[u8; W]]) {
    let step = one_column();
    for (row, out) in src[first..].iter().zip(out) {
        let mut unrounded = [0; W];
        tap6_columns(row, step, &mut unrounded);
        round_half_row(&unrounded, out);
    }
}

/// Half-sample positions between two rows (`h`, `m`), of patch column
/// `first` on.
#[inline(always)]
fn half_vertical<const W: usize>(src: &Rows<'_, LUMA_INPUT, LUMA_INPUT>, first: usize, out: &mut [[u8; W]]) {
    let [a, b, c, d, e, rest @ ..] = src;
    let mut above = [a, b, c, d, e].map(|row| columns(*row, first));
    for (&row, out) in rest.iter().zip(out) {
        let [a, b, c, d, e] = above;
        let f = columns(row, first);
        let mut unrounded = [0; W];
        tap6_row([a, b, c, d, e, f], &mut unrounded);
        round_half_row(&unrounded, out);
        above = [b, c, d, e, f];
    }
}

/// The centre position `j`: the six-tap filter over unrounded horizontal
/// results, rounded once at the end. Spec 8-246 and 8-248.
#[inline(always)]
fn half_both<const W: usize>(src: &Rows<'_, LUMA_INPUT, LUMA_INPUT>, out: &mut [[u8; W]]) {
    let mut rows = [[0i16; W]; LUMA_INPUT];
    let rows = &mut rows[..out.len() + MARGIN];
    let step = one_column();
    for (row, src) in rows.iter_mut().zip(src) {
        tap6_columns(src, step, row);
    }
    for (out, rows) in out.iter_mut().zip(rows.array_windows::<6>()) {
        round_centre_row(rows, out);
    }
}

/// The six-tap filter over six rows of unrounded results of itself, rounded
/// and clipped to samples.
///
/// The filter's value `outer - 5 * middle + 20 * inner` needs 20 bits, and it
/// is then rounded away by ten. Dividing by 16 on the way keeps it within 16
/// bits, which twice as many fit in a vector: the value over 16 is
/// `((outer - middle) / 4 - middle + inner) / 4 + inner`, and dividing in
/// steps, rounding down each time, gives the same as dividing at once.
///
/// One sum may still leave 16 bits, by less than 400. It is then held at the
/// largest number of its sign, and the sample is 255 or 0 either way: `inner`
/// is over 21000 in the one case and under -4700 in the other, which puts the
/// result past 450 or below -200 before clipping.
#[inline(always)]
fn round_centre_row<const W: usize>(rows: &[[i16; W]; 6], out: &mut [u8; W]) {
    for i in 0..W {
        // Two filtered values add up inside 16 bits.
        let outer = rows[0][i] + rows[5][i];
        let middle = rows[1][i] + rows[4][i];
        let inner = rows[2][i] + rows[3][i];
        let quarter = (((outer - middle) >> 2) - middle).saturating_add(inner);
        out[i] = (((quarter >> 2) + inner + 32) >> 6).clamp(0, 255) as u8;
    }
}

/// Averages each row of `out` with the row of `other` beside it, rounding
/// halves up.
#[inline(always)]
pub(super) fn average_rows<'a, const W: usize>(
    out: &mut [[u8; W]],
    other: impl IntoIterator<Item = &'a [u8; W]>,
) {
    for (out, other) in out.iter_mut().zip(other) {
        // A copy, so that the compiler sees that `out` does not overlap it. Of
        // wider numbers, because it takes an array of eight bytes for one.
        let mut wide = [0; W];
        for i in 0..W {
            wide[i] = u16::from(other[i]);
        }
        for i in 0..W {
            out[i] = ((u16::from(out[i]) + wide[i] + 1) >> 1) as u8;
        }
    }
}

/// Averages `out` with the full samples from patch position `(r0, c0)` on.
#[inline(always)]
fn average_full<const W: usize>(src: &Rows<'_, LUMA_INPUT, LUMA_INPUT>, r0: usize, c0: usize, out: &mut [[u8; W]]) {
    average_rows(out, src[r0..].iter().map(|&row| columns(row, c0)));
}

/// Predict one luma block from a plane in whole lines, see [`predict_luma`].
pub fn luma_block<const W: usize>(
    reference: &Plane<'_>,
    x0: i32,
    y0: i32,
    mv: (i32, i32),
    out: &mut [[u8; W]],
) {
    predict_luma(reference, (x0, y0), mv, out);
}

/// Predict one luma block. Spec 8.4.2.2.1.
///
/// `(x0, y0)` is the block's position in the *current* picture, and `mv` is in
/// quarter-sample units. `out` has one entry per row, at most 16.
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
///
/// A part of the function that calls it, which is what [`crate::avx2`] needs.
#[inline(always)]
pub(super) fn predict_luma<const W: usize>(
    reference: &impl Reference,
    (x0, y0): (i32, i32),
    mv: (i32, i32),
    out: &mut [[u8; W]],
) {
    // Arithmetic shift, not division: motion vectors are signed and the spec
    // floors toward negative infinity.
    let base_x = x0 + (mv.0 >> 2);
    let base_y = y0 + (mv.1 >> 2);
    let bh = out.len();
    let mut copied = None;
    if mv.0 & 3 == 0 && mv.1 & 3 == 0 {
        let mut rows: Rows<W, 16> = [&[0; W]; 16];
        let rows = &mut rows[..bh];
        reference.block_rows::<W, W>((base_x, base_y), &mut copied, rows);
        for (out, row) in out.iter_mut().zip(rows) {
            *out = **row;
        }
        return;
    }

    // The margin puts the full sample `G` two rows down and two columns along.
    let start = (base_x - 2, base_y - 2);
    let mut src: Rows<LUMA_INPUT, LUMA_INPUT> = [&[0; LUMA_INPUT]; LUMA_INPUT];
    let rows = &mut src[..bh + MARGIN];
    reference.block_rows::<LUMA_INPUT, LUMA_INPUT>(start, &mut copied, rows);
    let src = &src;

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
    average_rows(out, &*second);
}

/// Predict one block of one chroma plane in whole lines, see
/// [`predict_chroma`].
pub fn chroma_block<const W: usize>(
    reference: &Plane<'_>,
    x0: i32,
    y0: i32,
    mv: (i32, i32),
    out: &mut [[u8; W]],
) {
    predict_planes::<W, W, CHROMA_INPUT, 8>(reference, (x0, y0), mv, out);
}

/// Predict one block of both chroma planes for 4:2:0. Spec 8.4.2.2.2.
///
/// `mv` is the *luma* motion vector in quarter-sample units. Chroma is half
/// resolution in both axes, so the same vector addresses eighth-sample
/// positions in the chroma plane, which is why no scaling appears here and the
/// fractional mask is 7 rather than 3. `out` has one entry per row, at most 8:
/// `W` samples of Cb and then as many of Cr, `BOTH` together.
///
/// The planes go together because their blocks move alike and are at most eight
/// samples wide, which leaves half of a register empty. Like [`predict_luma`] a
/// part of the function that calls it.
#[inline(always)]
pub(super) fn predict_chroma<const W: usize, const BOTH: usize>(
    reference: &impl Tiles,
    at: (i32, i32),
    mv: (i32, i32),
    out: &mut [[u8; BOTH]],
) {
    const { assert!(2 * W == BOTH) };
    predict_planes::<W, BOTH, CHROMA_SPAN, CHROMA_COPY_SPAN>(reference, at, mv, out);
}

/// The block in one plane or in two, `ALL` samples per row together. `SPAN` is
/// what a row of the filter's input covers, and `COPY_SPAN` what it does if
/// there is nothing to filter.
#[inline(always)]
fn predict_planes<
    const W: usize,
    const ALL: usize,
    const SPAN: usize,
    const COPY_SPAN: usize,
>(
    reference: &impl Reference,
    (x0, y0): (i32, i32),
    mv: (i32, i32),
    out: &mut [[u8; ALL]],
) {
    // Arithmetic shift: motion vectors are signed and the spec floors toward
    // negative infinity, same as the luma path.
    let at = (x0 + (mv.0 >> 3), y0 + (mv.1 >> 3));
    let (xfrac, yfrac) = ((mv.0 & 7) as i16, (mv.1 & 7) as i16);
    let mut copied = None;
    if xfrac == 0 && yfrac == 0 {
        let mut rows: Rows<COPY_SPAN, 8> = [&[0; COPY_SPAN]; 8];
        let rows = &mut rows[..out.len()];
        reference.block_rows::<8, COPY_SPAN>(at, &mut copied, rows);
        for (out, row) in out.iter_mut().zip(rows) {
            *out = both_planes::<W, ALL>(*row);
        }
        return;
    }

    // Bilinear over eighths, spec 8-266, which reaches one sample past the
    // block. The weights add up to 64 and the inputs are samples, so every sum
    // fits 16 bits and the rounded result is already in 0..=255.
    let mut src: Rows<SPAN, CHROMA_INPUT> = [&[0; SPAN]; CHROMA_INPUT];
    let rows = &mut src[..out.len() + 1];
    reference.block_rows::<CHROMA_INPUT, SPAN>(at, &mut copied, rows);

    // Across first and then down, unrounded in between, so that each row is
    // filtered across once although two rows of the block need it.
    let step = one_column();
    let mut upper = [0; ALL];
    across::<W, ALL>(src[0], step, xfrac, &mut upper);
    for (out, row) in out.iter_mut().zip(&src[1..]) {
        let mut lower = [0; ALL];
        across::<W, ALL>(*row, step, xfrac, &mut lower);
        for i in 0..ALL {
            let sum = 8 * upper[i] + yfrac * (lower[i] - upper[i]);
            out[i] = ((sum + 32) >> 6) as u8;
        }
        upper = lower;
    }
}

/// Eight times the samples `xfrac` eighths of the way from each of `W` samples
/// of each plane to the one on its right. `step` is [`one_column`].
#[inline(always)]
fn across<const W: usize, const ALL: usize>(
    row: &[u8],
    step: usize,
    xfrac: i16,
    out: &mut [i16; ALL],
) {
    // Plane by plane, through references: see [`columns`].
    for (side, out) in out.as_chunks_mut::<W>().0.iter_mut().enumerate() {
        let left: &[u8; W] = columns(row, side * CHROMA_APART);
        let right: &[u8; W] = columns(row, side * CHROMA_APART + step);
        for i in 0..W {
            let (left, right) = (i16::from(left[i]), i16::from(right[i]));
            out[i] = 8 * left + xfrac * (right - left);
        }
    }
}

/// The first `W` samples of each plane of a row.
#[inline(always)]
fn both_planes<const W: usize, const ALL: usize>(row: &[u8]) -> [u8; ALL] {
    let mut samples = [0; ALL];
    for (side, samples) in samples.as_chunks_mut::<W>().0.iter_mut().enumerate() {
        *samples = *columns(row, side * CHROMA_APART);
    }
    samples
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
    use crate::avx2::{self, Kernel};
    use crate::codec::h264::picture::Picture;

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

    /// A luma plane, once in whole lines and once in the tiles of a picture.
    struct Luma<'a> {
        plane: Plane<'a>,
        picture: Picture,
    }

    /// `plane` has to be a whole number of macroblocks in size.
    fn luma(plane: Plane) -> Luma {
        assert!(plane.width.is_multiple_of(16) && plane.height.is_multiple_of(16));
        let picture = Picture::ready(plane.width / 16, plane.height / 16, |p, x, y| match p {
            0 => plane.at(x as i32, y as i32) as u8,
            _ => 0,
        });
        Luma { plane, picture }
    }

    impl Luma<'_> {
        /// The block of [`predict_luma`], for a width known only at run time:
        /// from either kind of plane, with AVX2 if there is any and without.
        fn predict(&self, at: (i32, i32), mv: (i32, i32), (w, h): (usize, usize)) -> Vec<u8> {
            match w {
                16 => self.predict_all_ways::<16>(at, mv, h),
                12 => self.predict_all_ways::<12>(at, mv, h),
                8 => self.predict_all_ways::<8>(at, mv, h),
                4 => self.predict_all_ways::<4>(at, mv, h),
                _ => unreachable!("a luma partition is a whole number of 4x4 blocks wide"),
            }
        }

        fn predict_all_ways<const W: usize>(
            &self,
            at: (i32, i32),
            mv: (i32, i32),
            height: usize,
        ) -> Vec<u8> {
            let reference = self.picture.luma();
            let [mut whole, mut tiles, mut with_avx2] = [[[0; W]; 16]; 3];
            luma_block(&self.plane, at.0, at.1, mv, &mut whole[..height]);
            predict_luma(&reference, at, mv, &mut tiles[..height]);
            avx2::run(LumaBlock { reference: &reference, at, mv, out: &mut with_avx2[..height] });
            assert_eq!(whole, tiles, "at {at:?} by {mv:?}, tiles");
            assert_eq!(whole, with_avx2, "at {at:?} by {mv:?}, with AVX2");
            whole[..height].as_flattened().to_vec()
        }
    }

    struct LumaBlock<'a, T, const W: usize> {
        reference: &'a T,
        at: (i32, i32),
        mv: (i32, i32),
        out: &'a mut [[u8; W]],
    }

    impl<T: Tiles, const W: usize> Kernel for LumaBlock<'_, T, W> {
        type Output = ();

        #[inline(always)]
        fn run(self) {
            predict_luma(self.reference, self.at, self.mv, self.out);
        }
    }

    /// The same for both chroma planes.
    struct Chroma<'a> {
        planes: [Plane<'a>; 2],
        picture: Picture,
    }

    fn chroma(planes: [Plane; 2]) -> Chroma {
        let [cb, _] = &planes;
        assert!(cb.width.is_multiple_of(8) && cb.height.is_multiple_of(8));
        let picture = Picture::ready(cb.width / 8, cb.height / 8, |p, x, y| match p {
            0 => 0,
            _ => planes[p - 1].at(x as i32, y as i32) as u8,
        });
        Chroma { planes, picture }
    }

    impl Chroma<'_> {
        /// The blocks of [`predict_chroma`] in both planes.
        fn predict(&self, at: (i32, i32), mv: (i32, i32), (w, h): (usize, usize)) -> [Vec<u8>; 2] {
            match w {
                8 => self.predict_all_ways::<8, 16>(at, mv, h),
                6 => self.predict_all_ways::<6, 12>(at, mv, h),
                4 => self.predict_all_ways::<4, 8>(at, mv, h),
                2 => self.predict_all_ways::<2, 4>(at, mv, h),
                _ => unreachable!("a chroma partition is a whole number of 2x2 blocks wide"),
            }
        }

        fn predict_all_ways<const W: usize, const BOTH: usize>(
            &self,
            at: (i32, i32),
            mv: (i32, i32),
            height: usize,
        ) -> [Vec<u8>; 2] {
            let reference = self.picture.chroma();
            let [mut tiles, mut with_avx2] = [[[0; BOTH]; 8]; 2];
            predict_chroma::<W, BOTH>(&reference, at, mv, &mut tiles[..height]);
            let out = &mut with_avx2[..height];
            avx2::run(ChromaBlocks::<_, W, BOTH> { reference: &reference, at, mv, out });
            assert_eq!(tiles, with_avx2, "at {at:?} by {mv:?}, with AVX2");
            [0, 1].map(|side| {
                let mut whole = [[0; W]; 8];
                chroma_block(&self.planes[side], at.0, at.1, mv, &mut whole[..height]);
                for (whole, both) in whole.iter().zip(&tiles) {
                    assert_eq!(whole, &both[side * W..][..W], "at {at:?} by {mv:?}, tiles");
                }
                whole[..height].as_flattened().to_vec()
            })
        }
    }

    struct ChromaBlocks<'a, T, const W: usize, const BOTH: usize> {
        reference: &'a T,
        at: (i32, i32),
        mv: (i32, i32),
        out: &'a mut [[u8; BOTH]],
    }

    impl<T: Tiles, const W: usize, const BOTH: usize> Kernel for ChromaBlocks<'_, T, W, BOTH> {
        type Output = ();

        #[inline(always)]
        fn run(self) {
            predict_chroma::<W, BOTH>(self.reference, self.at, self.mv, self.out);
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
    /// hang off the edge of the reference, where the copied block has to
    /// reproduce the spec's edge clamping, and one lies in two tiles.
    #[test]
    fn block_interpolation_matches_the_per_sample_definition() {
        let (w, h) = (80usize, 48usize);
        let mut data = vec![0u8; w * h];
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for v in &mut data {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *v = (seed >> 33) as u8;
        }
        let p = plane(&data, w, h);
        let reference = luma(p);

        for (bw, bh) in [(16, 16), (16, 8), (12, 16), (12, 4), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
            for (x0, y0) in [
                (8, 8),
                (0, 0),
                (60 - bw as i32 / 2, 9),
                (w as i32 - bw as i32, h as i32 - bh as i32),
                (-3, 6),
                (6, -3),
                (w as i32 - 2, h as i32 - 2),
            ] {
                // Spans every fractional position, with the integer part both
                // negative and positive so the arithmetic shift is exercised.
                for mvy in -6..=6 {
                    for mvx in -6..=6 {
                        let out = reference.predict((x0, y0), (mvx, mvy), (bw, bh));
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
    /// has to match, including at the picture edge where the copied block must
    /// reproduce the clamps.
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
        let mut data = vec![0u8; 2 * w * h];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut data {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *v = (seed >> 33) as u8;
        }
        let (cb, cr) = data.split_at(w * h);
        let planes = [plane(cb, w, h), plane(cr, w, h)];
        let reference = chroma(planes);

        for (bw, bh) in [(8, 8), (8, 4), (6, 8), (6, 2), (4, 8), (4, 4), (2, 4), (2, 2)] {
            for (x0, y0) in [
                (4, 4),
                (0, 0),
                (30 - bw as i32 / 2, 9),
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
                        let out = reference.predict((x0, y0), (mvx, mvy), (bw, bh));
                        for (p, out) in planes.iter().zip(out) {
                            for (i, &got) in out.iter().enumerate() {
                                let x = x0 + (mvx >> 3) + (i % bw) as i32;
                                let y = y0 + (mvy >> 3) + (i / bw) as i32;
                                let want = per_sample_chroma(p, x, y, mvx & 7, mvy & 7);
                                assert_eq!(
                                    got, want,
                                    "{bw}x{bh} at ({x0}, {y0}) mv ({mvx}, {mvy}) sample {i}"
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
            let (luma, chroma) = (luma(p), chroma([p, p]));
            for mvy in 0..4 {
                for mvx in 0..4 {
                    let out = luma.predict((8, 8), (mvx, mvy), (8, 8));
                    assert!(
                        out.iter().all(|&s| s == v),
                        "luma frac ({mvx},{mvy}) on constant {v} gave {:?}",
                        &out[..8]
                    );
                }
            }
            for mvy in 0..8 {
                for mvx in 0..8 {
                    let out = chroma.predict((4, 4), (mvx, mvy), (4, 4));
                    assert!(
                        out.iter().flatten().all(|&s| s == v),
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
        let reference = luma(plane(&data, 32, 32));

        // +2 samples right, +1 down, in quarter-sample units.
        let out = reference.predict((8, 8), (8, 4), (8, 8));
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
        let w = 48;
        let mut data = vec![0u8; w * w];
        for y in 0..w {
            for x in 0..w {
                // Slope 4 keeps midpoints on integers, so the expected value
                // is unambiguous rather than a rounding argument.
                data[y * w + x] = (4 * x + 20) as u8;
            }
        }
        let reference = luma(plane(&data, w, w));

        let out = reference.predict((10, 10), (2, 0), (4, 4));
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

    /// [`round_centre_row`] divides in steps to stay within 16 bits. It must
    /// give what 32 bits give for every sum its inputs can have, the largest
    /// and smallest included, where one of its additions saturates.
    #[test]
    fn the_centre_in_16_bits_matches_32_bits() {
        // The filter's results lie in -2550..=10710.
        let values: Vec<i16> = (-2550..=10710).step_by(195).collect();
        assert_eq!(values.last(), Some(&10710));
        let mut saturated = 0;
        for &outer in &values {
            for &middle in &values {
                for &inner in &values {
                    // Two different halves, so that odd sums come up as well.
                    let rows = [[outer], [middle], [inner], [inner - 1], [middle - 1], [outer - 1]]
                        .map(|[v]| [v.max(-2550); 1]);
                    let sum = |a: usize, b: usize| i32::from(rows[a][0]) + i32::from(rows[b][0]);
                    let (o, m, i) = (sum(0, 5), sum(1, 4), sum(2, 3));
                    saturated += i32::from(!(-32768..=32767).contains(&(((o - m) >> 2) - m + i)));
                    let want = clip1((o - 5 * m + 20 * i + 512) >> 10);
                    let mut got = [0];
                    round_centre_row(&rows, &mut got);
                    assert_eq!(got[0], want, "sums {o}, {m}, {i}");
                }
            }
        }
        assert!(saturated > 0, "no input reached the saturating case");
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
        let (luma, chroma) = (luma(p), chroma([p, p]));

        // Far off the top-left corner: every sample must be the corner value.
        let out = luma.predict((0, 0), (-400, -400), (4, 4));
        assert!(out.iter().all(|&s| s == data[0]), "got {out:?}");

        // Far off the bottom-right corner.
        let out = luma.predict((15, 15), (400, 400), (4, 4));
        let corner = data[15 * 16 + 15];
        assert!(out.iter().all(|&s| s == corner), "got {out:?}");

        // Straddling an edge must not panic either, and the samples that fall
        // outside must repeat the corner rather than wrapping around.
        let both = chroma.predict((0, 0), (-3, -3), (8, 8));
        assert_eq!([both[0][0], both[1][0]], [data[0]; 2], "corner sample should be repeated");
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
        let reference = luma(plane(&data, w, w));

        // -4 quarter-samples is exactly one whole sample left.
        let whole = reference.predict((10, 10), (-4, 0), (4, 4));
        for (i, &got) in whole.iter().take(4).enumerate() {
            assert_eq!(got as usize, (9 + i) * 4);
        }

        // -1 quarter-sample must be a fractional position between samples 9
        // and 10, so it cannot equal either whole-sample prediction.
        let frac = reference.predict((10, 10), (-1, 0), (4, 4));
        let at_ten = reference.predict((10, 10), (0, 0), (4, 4));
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
        let [out, _] = chroma([p, p]).predict((4, 4), (4, 0), (4, 4));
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

    /// Field macroblocks of a frame have two list entries for each of the
    /// slice's, with the weights of that one.
    #[test]
    fn both_fields_of_a_frame_have_its_weights() {
        let weight = |weight| Some(Weight { log2_denom: 5, weight, offset: 1 });
        let table = WeightTable {
            luma: vec![weight(20), None],
            chroma: vec![None, Some([weight(3).unwrap(), weight(4).unwrap()])],
        };
        let fields = table.for_fields();
        for ref_idx in 0..4 {
            assert_eq!(fields.planes(ref_idx), table.planes(ref_idx / 2), "{ref_idx}");
        }
        assert_ne!(fields.planes(1), fields.planes(2));
    }
}
