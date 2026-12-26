//! Pictures as the encoder keeps them, and prediction from a reference
//! picture, spec 8.4.2.2.
//!
//! A motion search looks at many fractional positions of the same samples.
//! So the three half-sample pictures are computed once for the whole
//! reference; a quarter-sample position is then never more than the average
//! of two rows that lie ready in memory. This is the interpolated reference
//! that H.264 encoders have used since the standard's own model software.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::cost::Block;
use super::fade::Weights;
use crate::codec::h264::inter;

/// Samples repeated around a luma plane. Vectors may point this far outside
/// the picture, less what the filters need.
pub(super) const MARGIN: usize = 32;
/// How far outside the picture a whole macroblock may start or end.
pub(super) const REACH: i32 = 24;

/// One plane with a margin on every side.
#[derive(Debug, Clone)]
pub(super) struct Plane {
    pub(super) samples: Vec<u8>,
    pub(super) stride: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) margin: usize,
}

impl Plane {
    pub(super) fn new(width: usize, height: usize, margin: usize) -> Self {
        let stride = width + 2 * margin;
        Plane { samples: vec![0; stride * (height + 2 * margin)], stride, width, height, margin }
    }

    /// Where the sample at column `x` and row `y` is in `samples`.
    #[inline(always)]
    pub(super) fn offset(&self, x: i32, y: i32) -> usize {
        let margin = self.margin as i32;
        (y + margin) as usize * self.stride + (x + margin) as usize
    }

    /// The samples from column `x` and row `y` on.
    #[inline(always)]
    pub(super) fn block(&self, x: i32, y: i32) -> Block<'_> {
        Block::new(&self.samples[self.offset(x, y)..], self.stride)
    }

    /// Row `y` of the picture itself.
    pub(super) fn row(&self, y: usize) -> &[u8] {
        &self.samples[self.offset(0, y as i32)..][..self.width]
    }

    /// Overwrites a square block of samples given as rows.
    #[inline(always)]
    pub(super) fn write<const W: usize>(&mut self, x: usize, y: usize, rows: &[u8]) {
        let start = self.offset(x as i32, y as i32);
        let lines = self.samples[start..].chunks_mut(self.stride);
        for (line, row) in lines.zip(rows.as_chunks::<W>().0) {
            line[..W].copy_from_slice(row);
        }
    }

    /// Fills the margin beside these rows, and above or below them where the
    /// picture ends, with the nearest sample of the picture. That is what a
    /// decoder sees outside it, spec 8.4.2.2.1.
    fn extend(&mut self, rows: std::ops::Range<usize>) {
        let (stride, margin, width) = (self.stride, self.margin, self.width);
        for y in rows.clone() {
            let line = &mut self.samples[(y + margin) * stride..][..stride];
            let (first, last) = (line[margin], line[margin + width - 1]);
            line[..margin].fill(first);
            line[margin + width..].fill(last);
        }
        let mut spread = |from: usize, to: std::ops::Range<usize>| {
            for y in to {
                self.samples.copy_within(from * stride..(from + 1) * stride, y * stride);
            }
        };
        if rows.start == 0 && rows.end > 0 {
            spread(margin, 0..margin);
        }
        if rows.end == self.height && !rows.is_empty() {
            let bottom = margin + self.height;
            spread(bottom - 1, bottom..bottom + margin);
        }
    }
}

/// A picture's three planes. The sizes are whole macroblocks.
#[derive(Debug, Clone)]
pub(super) struct Picture {
    pub(super) luma: Plane,
    pub(super) chroma: [Plane; 2],
}

impl Picture {
    pub(super) fn new(width_mbs: usize, height_mbs: usize) -> Self {
        let chroma = Plane::new(width_mbs * 8, height_mbs * 8, MARGIN / 2);
        Picture {
            luma: Plane::new(width_mbs * 16, height_mbs * 16, MARGIN),
            chroma: [chroma.clone(), chroma],
        }
    }
}

/// A picture on its way to being finished, row by row, by one thread at a
/// time. What is done goes to a [`Reference`].
#[derive(Debug, Clone)]
pub(super) struct Canvas {
    pub(super) picture: Picture,
    /// Half a sample to the right, half a sample down, and both.
    half: [Plane; 3],
    /// Unrounded horizontal results, six rows of them in turn.
    rows: Vec<Vec<i16>>,
    /// How many rows of luma are ready to predict from, see [`Self::grow`].
    ready: usize,
    /// How many strips a [`Reference`] has got.
    given: usize,
}

/// Rows of samples in a strip: sixteen in which a block may start, sixteen
/// more that it may reach down to, and one because a prediction may be the
/// average of two blocks, one of them a row further down.
const LINES: usize = 33;
/// The same for chroma, whose filter also reads one row more.
const CHROMA_LINES: usize = 17;

/// Everything that prediction reads of a finished picture.
///
/// It comes in strips that overlap, one for every sixteen rows of luma,
/// margins included, so that any block lies within a single strip. Each is
/// handed over once, complete. That way the next picture can already be
/// predicted from the upper part while the lower one is still being coded.
#[derive(Debug)]
pub(super) struct Reference {
    /// Four planes of luma, whole samples first and then as in
    /// [`Canvas::half`], and two of chroma.
    strips: Vec<OnceLock<Vec<u8>>>,
    /// How many of them are there.
    ready: AtomicUsize,
    /// Buffers of the picture that was in here before.
    spare: Mutex<Vec<Vec<u8>>>,
    /// Of luma, without the margins.
    pub(super) width: usize,
    pub(super) height: usize,
    stride: usize,
}

/// How far below its own place a macroblock may be predicted from, in rows of
/// a picture that is so many rows high. The next picture can follow this one
/// the closer, the less it is. Movements that fast are rare: on eight clips of
/// films and cameras even 32 rows cost no more than 0.01 % of the bits.
pub(super) fn lowest_reach(height: usize) -> usize {
    (height / 20).next_multiple_of(16).max(32)
}

/// The six-tap filter `(1, -5, 20, 20, -5, 1)`, unrounded, spec 8-241.
#[inline(always)]
fn tap6(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) -> i16 {
    let sum = |x: u8, y: u8| i16::from(x) + i16::from(y);
    sum(a, f) - 5 * sum(b, e) + 20 * sum(c, d)
}

#[inline(always)]
fn round(v: i16) -> u8 {
    ((v + 16) >> 5).clamp(0, 255) as u8
}

impl Canvas {
    pub(super) fn new(width_mbs: usize, height_mbs: usize) -> Self {
        let picture = Picture::new(width_mbs, height_mbs);
        let half = [picture.luma.clone(), picture.luma.clone(), picture.luma.clone()];
        let rows = vec![vec![0; picture.luma.stride]; 6];
        Canvas { picture, half, rows, ready: 0, given: 0 }
    }

    /// Forgets that anything was ready, because `picture` changes.
    pub(super) fn start_over(&mut self) {
        (self.ready, self.given) = (0, 0);
    }

    /// Fills the margins and the half-sample planes as far as they follow
    /// from the first `height` rows of luma, an even number, and those of
    /// chroma beside them. These must not change any more.
    pub(super) fn grow(&mut self, height: usize) {
        let Canvas { picture, half, rows, ready, .. } = self;
        let (margin, whole) = (picture.luma.margin, picture.luma.height);
        // Rows of `samples`, which start with the margin.
        let end = |height: usize| match height {
            0 => 0,
            _ if height == whole => whole + 2 * margin,
            _ => height + margin,
        };
        let fresh = end(*ready)..end(height);
        picture.luma.extend(*ready..height);
        for plane in &mut picture.chroma {
            plane.extend(*ready / 2..height / 2);
        }
        *ready = height;
        let (stride, source) = (picture.luma.stride, &picture.luma.samples);
        let [right, down, both] = half;
        // The filter reaches two samples back and three forward, so the
        // outermost rows and columns stay unset. No vector reaches them.
        let line = |y: usize| &source[y * stride..][..stride];
        for y in fresh {
            let row = &mut rows[y % 6];
            filter_across(line(y), row, &mut right.samples[y * stride..][..stride]);
            if y < 5 {
                continue;
            }
            let target = (y - 3) * stride;
            filter_down(
                std::array::from_fn(|k| line(y - 5 + k)),
                &mut down.samples[target..][..stride],
            );
            filter_both(
                std::array::from_fn(|k| rows[(y - 5 + k) % 6].as_slice()),
                &mut both.samples[target..][..stride],
            );
        }
    }

    /// The whole picture as a reference.
    #[cfg(test)]
    pub(super) fn reference(mut self) -> Reference {
        let luma = &self.picture.luma;
        let reference = Reference::new(luma.width / 16, luma.height / 16);
        self.grow(luma.height);
        self.give(&reference);
        reference
    }

    /// Hands over the strips that are complete and were not before.
    pub(super) fn give(&mut self, reference: &Reference) {
        let luma = &self.picture.luma;
        let whole = self.ready == luma.height;
        // The filter downwards needs three rows more than it fills.
        let done = if whole { usize::MAX } else { (self.ready + luma.margin).saturating_sub(3) };
        while self.given < reference.strips.len() && self.given * 16 + LINES <= done {
            let mut strip = reference.buffer();
            let [right, down, both] = &self.half;
            let [u, v] = &self.picture.chroma;
            let copy = |strip: &mut Vec<u8>, plane: &Plane, first: usize, lines: usize| {
                // The last strips end below the margin, where nothing is read.
                let end = strip.len() + lines * plane.stride;
                let from = &plane.samples[first * plane.stride..];
                strip.extend_from_slice(&from[..from.len().min(lines * plane.stride)]);
                strip.resize(end, 0);
            };
            for plane in [luma, right, down, both] {
                copy(&mut strip, plane, self.given * 16, LINES);
            }
            for plane in [u, v] {
                copy(&mut strip, plane, self.given * 8, CHROMA_LINES);
            }
            let _ = reference.strips[self.given].set(strip);
            self.given += 1;
            reference.ready.store(self.given, Ordering::SeqCst);
        }
    }
}

impl Reference {
    pub(super) fn new(width_mbs: usize, height_mbs: usize) -> Self {
        let (width, height) = (width_mbs * 16, height_mbs * 16);
        Reference {
            strips: std::iter::repeat_with(OnceLock::new).take((height + 2 * MARGIN) / 16).collect(),
            ready: AtomicUsize::new(0),
            spare: Mutex::default(),
            width,
            height,
            stride: width + 2 * MARGIN,
        }
    }

    /// Takes everything back.
    pub(super) fn clear(&mut self) {
        *self.ready.get_mut() = 0;
        let spare = self.spare.get_mut().unwrap_or_else(PoisonError::into_inner);
        spare.extend(self.strips.iter_mut().filter_map(OnceLock::take));
    }

    /// An empty buffer for a strip.
    fn buffer(&self) -> Vec<u8> {
        let mut buffer = self.spare.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        buffer.clear();
        buffer
    }

    /// Whether everything is there that a macroblock in row `y` of them may
    /// be predicted from, see [`lowest_reach`].
    pub(super) fn serves(&self, y: usize) -> bool {
        let last = (y * 16 + MARGIN + lowest_reach(self.height)) / 16;
        self.ready.load(Ordering::SeqCst) > last.min(self.strips.len() - 1)
    }

    /// The strip that holds a block that starts in this row, counted from the
    /// top of the margin.
    #[inline(always)]
    fn strip(&self, index: usize) -> &[u8] {
        self.strips[index].get().expect("vectors stay within what is ready")
    }

    /// Samples of one of the four luma planes, from column `x` and row `y`
    /// on: whole ones, or as in [`Canvas::half`].
    #[inline(always)]
    fn block(&self, plane: u8, x: i32, y: i32) -> Block<'_> {
        let (x, y) = ((x + MARGIN as i32) as usize, (y + MARGIN as i32) as usize);
        let start = (usize::from(plane) * LINES + y % 16) * self.stride + x;
        Block::new(&self.strip(y / 16)[start..], self.stride)
    }

    /// Whole samples from column `x` and row `y` on.
    #[inline(always)]
    pub(super) fn whole(&self, x: i32, y: i32) -> Block<'_> {
        self.block(0, x, y)
    }

    /// The two planes whose average is the prediction for a fraction, and
    /// where in them the block starts; one plane when nothing is averaged.
    ///
    /// Spec 8.4.2.2.1 gives the sixteen positions letters. Every quarter
    /// position is the average of its two nearest whole or half positions,
    /// diagonal ones taking the two half positions beside them.
    #[inline(always)]
    pub(super) fn luma(&self, x: i32, y: i32, mv: Mv) -> (Block<'_>, Option<Block<'_>>) {
        const FULL: u8 = 0;
        const RIGHT: u8 = 1;
        const DOWN: u8 = 2;
        const BOTH: u8 = 3;
        /// By `4 * vertical + horizontal` fraction: plane, and whether one
        /// sample further right and down, for the first and second input.
        const PARTS: [[(u8, i32, i32); 2]; 16] = [
            [(FULL, 0, 0), (FULL, 0, 0)],
            [(FULL, 0, 0), (RIGHT, 0, 0)],
            [(RIGHT, 0, 0), (RIGHT, 0, 0)],
            [(FULL, 1, 0), (RIGHT, 0, 0)],
            [(FULL, 0, 0), (DOWN, 0, 0)],
            [(RIGHT, 0, 0), (DOWN, 0, 0)],
            [(RIGHT, 0, 0), (BOTH, 0, 0)],
            [(RIGHT, 0, 0), (DOWN, 1, 0)],
            [(DOWN, 0, 0), (DOWN, 0, 0)],
            [(DOWN, 0, 0), (BOTH, 0, 0)],
            [(BOTH, 0, 0), (BOTH, 0, 0)],
            [(DOWN, 1, 0), (BOTH, 0, 0)],
            [(FULL, 0, 1), (DOWN, 0, 0)],
            [(RIGHT, 0, 1), (DOWN, 0, 0)],
            [(RIGHT, 0, 1), (BOTH, 0, 0)],
            [(RIGHT, 0, 1), (DOWN, 1, 0)],
        ];
        let [first, second] = PARTS[(mv.y & 3) as usize * 4 + (mv.x & 3) as usize];
        let (x, y) = (x + (i32::from(mv.x) >> 2), y + (i32::from(mv.y) >> 2));
        let part = |(plane, right, down): (u8, i32, i32)| self.block(plane, x + right, y + down);
        (part(first), (first != second).then(|| part(second)))
    }

    /// The chroma prediction, spec 8.4.2.2.2, for `W` by `height` samples of
    /// both components: rows of eight Cb and eight Cr. Behind the first `W` of
    /// each they mean nothing.
    ///
    /// Both together fill a register, and rows that lie ready one after the
    /// other let the compiler work through them in one loop.
    fn chroma<const W: usize>(&self, (x, y): (i32, i32), mv: Mv, height: usize) -> [[u8; 16]; 8] {
        let margin = MARGIN as i32 / 2;
        let (left, top) = (x + margin + i32::from(mv.x >> 3), y + margin + i32::from(mv.y >> 3));
        let (across, down) = ((mv.x & 7) as u16, (mv.y & 7) as u16);
        let (left, top, stride) = (left as usize, top as usize, self.stride / 2);
        let strip = &self.strip(top / 8)[4 * LINES * self.stride..];
        let planes = [0, 1].map(|component| {
            let start = (component * CHROMA_LINES + top % 8) * stride + left;
            &strip[start..][..height * stride + W + 1]
        });
        // The samples, and those to their right.
        let mut rows = [[[0; 16]; 9]; 2];
        for (right, rows) in rows.iter_mut().enumerate() {
            for (r, row) in rows[..=height].iter_mut().enumerate() {
                let halves = row.as_chunks_mut::<8>().0;
                for (half, plane) in halves.iter_mut().zip(planes) {
                    let samples: &[u8; W] = plane[r * stride + right..].first_chunk().expect("cut to fit");
                    half[..W].copy_from_slice(samples);
                }
            }
        }
        let mut out = [[0; 16]; 8];
        interpolate(&rows, across, down, &mut out);
        out
    }
}

/// Bilinear interpolation in eighths of a sample between `rows[0]` and their
/// right neighbours `rows[1]`, and the rows below.
#[inline(never)]
fn interpolate(rows: &[[[u8; 16]; 9]; 2], across: u16, down: u16, out: &mut [[u8; 16]; 8]) {
    let [here, right] = rows.each_ref().map(|rows| rows.as_flattened());
    let mut between = [0; 9 * 16];
    for ((between, here), right) in between.iter_mut().zip(here).zip(right) {
        *between = u16::from(*here) * (8 - across) + u16::from(*right) * across;
    }
    for ((out, upper), lower) in out.as_flattened_mut().iter_mut().zip(&between).zip(&between[16..]) {
        *out = ((upper * (8 - down) + lower * down + 32) >> 6) as u8;
    }
}

/// A reference picture the way a slice predicts from it: possibly brighter or
/// darker than it is.
#[derive(Clone, Copy)]
pub(super) struct Lens<'a> {
    pub(super) picture: &'a Reference,
    pub(super) weights: Weights,
    /// By how many pictures it is shown earlier.
    pub(super) distance: i32,
}

impl Reference {
    /// The picture as it is.
    #[cfg(test)]
    pub(super) fn plain(&self) -> Lens<'_> {
        Lens { picture: self, weights: Weights::default(), distance: 1 }
    }
}

impl Lens<'_> {
    /// Calls `with` with the 16x16 luma samples from column `x` and row `y` on.
    #[inline(always)]
    pub(super) fn whole<R>(&self, x: i32, y: i32, with: impl FnOnce(Block<'_>) -> R) -> R {
        let block = self.picture.whole(x, y);
        let Some(weight) = self.weights.luma else {
            return with(block);
        };
        let mut rows = [[0u8; 16]; 16];
        for (r, row) in rows.iter_mut().enumerate() {
            *row = *block.row(r);
        }
        inter::apply_weight(rows.as_flattened_mut(), weight);
        with(Block::new(rows.as_flattened(), 16))
    }

    /// Calls `with` with the luma prediction for the block at (`x`, `y`), `W`
    /// wide and `height` high.
    #[inline(always)]
    pub(super) fn luma<const W: usize, R>(
        &self,
        (x, y): (i32, i32),
        mv: Mv,
        height: usize,
        with: impl FnOnce(Block<'_>) -> R,
    ) -> R {
        let (first, second) = self.picture.luma(x, y, mv);
        let mut rows = [[0u8; W]; 16];
        match (second, self.weights.luma) {
            (None, None) => return with(first),
            (None, Some(_)) => {
                for (r, row) in rows[..height].iter_mut().enumerate() {
                    *row = *first.row(r);
                }
            }
            (Some(second), _) => {
                for (r, row) in rows[..height].iter_mut().enumerate() {
                    average(first.row(r), second.row(r), row);
                }
            }
        }
        if let Some(weight) = self.weights.luma {
            inter::apply_weight(rows[..height].as_flattened_mut(), weight);
        }
        with(Block::new(rows.as_flattened(), W))
    }

    /// Writes the luma prediction to `out` at the given stride.
    #[inline]
    pub(super) fn predict_luma<const W: usize>(
        &self,
        at: (i32, i32),
        mv: Mv,
        height: usize,
        out: &mut [u8],
        stride: usize,
    ) {
        self.luma::<W, _>(at, mv, height, |block| {
            for (r, out) in out.chunks_mut(stride).take(height).enumerate() {
                out[..W].copy_from_slice(block.row::<W>(r));
            }
        });
    }

    /// Writes the prediction of both chroma blocks. `at` is in chroma samples,
    /// and `start` says where in the blocks of 8x8 samples it goes.
    pub(super) fn predict_chroma<const W: usize>(
        &self,
        at: (i32, i32),
        mv: Mv,
        height: usize,
        start: usize,
        out: &mut [[u8; 64]; 2],
    ) {
        let mut rows = self.picture.chroma::<W>(at, mv, height);
        for (component, out) in out.iter_mut().enumerate() {
            for (row, out) in rows[..height].iter_mut().zip(out[start..].chunks_mut(8)) {
                let row = &mut row[component * 8..][..W];
                if let Some(weights) = self.weights.chroma {
                    inter::apply_weight(row, weights[component]);
                }
                out[..W].copy_from_slice(row);
            }
        }
    }
}

/// The average of two rows, rounding halves up, spec 8-249.
#[inline(always)]
pub(super) fn average<const W: usize>(a: &[u8; W], b: &[u8; W], out: &mut [u8; W]) {
    // The same as `(a + b + 1) / 2`, but without a step to 16 bits. With one
    // the compiler does not find the instruction for a sum of differences
    // when it is asked for that of an average.
    for i in 0..W {
        out[i] = (a[i] | b[i]) - ((a[i] ^ b[i]) >> 1);
    }
}

/// Half positions between columns, both unrounded and as samples.
fn filter_across(line: &[u8], unrounded: &mut [i16], out: &mut [u8]) {
    let inner = line.len() - 5;
    let (unrounded, out) = (&mut unrounded[2..][..inner], &mut out[2..][..inner]);
    let s: [&[u8]; 6] = std::array::from_fn(|k| &line[k..][..inner]);
    for i in 0..inner {
        let v = tap6(s[0][i], s[1][i], s[2][i], s[3][i], s[4][i], s[5][i]);
        unrounded[i] = v;
        out[i] = round(v);
    }
}

/// Half positions between rows.
fn filter_down(s: [&[u8]; 6], out: &mut [u8]) {
    let width = out.len();
    let s = s.map(|row| &row[..width]);
    for i in 0..width {
        out[i] = round(tap6(s[0][i], s[1][i], s[2][i], s[3][i], s[4][i], s[5][i]));
    }
}

/// Half positions both ways: the filter over rows of unrounded results,
/// rounded once at the end, spec 8-245 and 8-248.
fn filter_both(s: [&[i16]; 6], out: &mut [u8]) {
    let width = out.len();
    let s = s.map(|row| &row[..width]);
    for i in 0..width {
        let outer = s[0][i] + s[5][i];
        let middle = s[1][i] + s[4][i];
        let inner = s[2][i] + s[3][i];
        // `outer - 5 * middle + 20 * inner` needs more than 16 bits, but a
        // sixteenth of it does not. Dividing by 4 twice rounds down to the
        // same whole number as dividing by 16 once. Only results far beyond
        // black or white can saturate.
        let quarter = ((outer - middle) >> 2).saturating_add(inner - middle);
        let sixteenth = (quarter >> 2) + inner;
        out[i] = ((sixteenth + 32) >> 6).clamp(0, 255) as u8;
    }
}

/// A motion vector in quarter samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub(super) struct Mv {
    pub(super) x: i16,
    pub(super) y: i16,
}

impl Mv {
    pub(super) const ZERO: Mv = Mv { x: 0, y: 0 };

    #[inline(always)]
    pub(super) fn new(x: i32, y: i32) -> Self {
        Mv { x: x as i16, y: y as i16 }
    }

    /// What it becomes when the same movement goes on for `to` pictures
    /// instead of `from`.
    pub(super) fn stretched(self, to: i32, from: i32) -> Self {
        if to == from || from == 0 {
            return self;
        }
        let part = |v: i16| (i32::from(v) * to / from).clamp(-(1 << 14), 1 << 14);
        Mv::new(part(self.x), part(self.y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reference picture of noise, two macroblocks by two.
    fn noise() -> (Picture, Reference) {
        let mut canvas = Canvas::new(2, 2);
        let mut reference = Reference::new(2, 2);
        // It held something else before.
        canvas.grow(32);
        canvas.give(&reference);
        canvas.start_over();
        reference.clear();
        let mut state = 9u32;
        let Picture { luma, chroma: [u, v] } = &mut canvas.picture;
        for plane in [luma, u, v] {
            for y in 0..plane.height {
                for x in 0..plane.width {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    // Mostly extreme values, which make the filters clip.
                    let value = (state >> 16) as u8;
                    let at = plane.offset(x as i32, y as i32);
                    let extreme = if value > 127 { 255 } else { 0 };
                    plane.samples[at] = if value & 3 == 0 { value } else { extreme };
                }
            }
        }
        // In steps, as when it is deblocked row by row.
        for height in [0, 12, 24, 32] {
            canvas.grow(height);
            canvas.give(&reference);
        }
        (canvas.picture, reference)
    }

    /// Every fraction at every reachable place gives what the decoder
    /// predicts from the bare picture.
    #[test]
    fn prediction_equals_the_decoders() {
        let (picture, reference) = noise();
        let bare = |plane: &Plane| -> Vec<u8> {
            (0..plane.height).flat_map(|y| plane.row(y).to_vec()).collect()
        };
        let luma = bare(&picture.luma);
        let plane = inter::Plane { data: &luma, width: 32, height: 32, stride: 32 };
        let chroma = picture.chroma.each_ref().map(bare);
        for y in (-REACH * 4..=(32 - 16 + REACH) * 4).step_by(3) {
            for x in (-REACH * 4..=(32 - 16 + REACH) * 4).step_by(3) {
                let mv = Mv::new(x, y);
                let mut ours = [0u8; 256];
                reference.plain().predict_luma::<16>((0, 0), mv, 16, &mut ours, 16);
                let mut theirs = [[0u8; 16]; 16];
                inter::luma_block(&plane, 0, 0, (x, y), &mut theirs);
                assert_eq!(ours, *theirs.as_flattened(), "luma {x} {y}");

                let mut ours = [[0u8; 64]; 2];
                reference.plain().predict_chroma::<8>((0, 0), mv, 8, 0, &mut ours);
                for (ours, plane) in ours.iter().zip(&chroma) {
                    let plane = inter::Plane { data: plane, width: 16, height: 16, stride: 16 };
                    let mut theirs = [[0u8; 8]; 8];
                    inter::chroma_block(&plane, 0, 0, (x, y), &mut theirs);
                    assert_eq!(ours, theirs.as_flattened(), "chroma {x} {y}");
                }
            }
        }
        let mut ours = [0u8; 256];
        reference.plain().predict_luma::<8>((8, 4), Mv::new(-5, 7), 4, &mut ours[3..], 16);
        let mut theirs = [[0u8; 8]; 4];
        inter::luma_block(&plane, 8, 4, (-5, 7), &mut theirs);
        for (r, row) in theirs.iter().enumerate() {
            assert_eq!(ours[3 + r * 16..][..8], *row);
        }
    }

    /// What a macroblock may reach is there as soon as [`Reference::serves`]
    /// says so, and not only once the whole picture is.
    #[test]
    fn a_macroblock_is_served_before_the_picture_is_complete() {
        let mut canvas = Canvas::new(2, 12);
        let reference = Reference::new(2, 12);
        let reach = lowest_reach(192) as i32;
        let mut early = 0;
        for done in 1..=12 {
            canvas.grow(done * 16 - if done == 12 { 0 } else { 4 });
            canvas.give(&reference);
            for y in (0..12).filter(|&y| reference.serves(y)) {
                early += usize::from(done < 12);
                let lowest = (4 * reach).min(4 * (192 - 16 - 16 * y as i32 + REACH));
                let mut out = [0; 256];
                let mut chroma = [[0; 64]; 2];
                for down in [lowest, lowest - 1, lowest - 2, lowest - 3] {
                    let mv = Mv::new(0, down);
                    reference.plain().predict_luma::<4>((12, 16 * y as i32 + 12), mv, 4, &mut out, 16);
                    reference.plain().predict_luma::<16>((0, 16 * y as i32), mv, 16, &mut out, 16);
                    reference.plain().predict_chroma::<8>((0, 8 * y as i32), mv, 8, 0, &mut chroma);
                    reference.plain().predict_chroma::<2>((6, 8 * y as i32 + 6), mv, 2, 54, &mut chroma);
                }
            }
        }
        // Each row needs the four below it: the margin and 32 rows of reach.
        assert_eq!(early, (1..=7).sum());
    }

    #[test]
    fn blocks_are_written_where_they_belong() {
        let mut plane = Plane::new(32, 16, 4);
        let rows: Vec<u8> = (1..=64).collect();
        plane.write::<8>(16, 8, &rows);
        assert_eq!(plane.row(8)[15..25], [0, 1, 2, 3, 4, 5, 6, 7, 8, 0]);
        assert_eq!(plane.row(15)[16], 57);
        assert_eq!(plane.row(7), [0; 32]);
        plane.extend(0..plane.height);
        let corner = plane.samples.len() - 1;
        assert_eq!(plane.samples[corner], 0);
        assert_eq!(plane.block(24, 12).row::<4>(0), &[0; 4]);
    }
}
