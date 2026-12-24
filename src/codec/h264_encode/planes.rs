//! Pictures as the encoder keeps them, and prediction from a reference
//! picture, spec 8.4.2.2.
//!
//! A motion search looks at many fractional positions of the same samples.
//! So the three half-sample pictures are computed once for the whole
//! reference; a quarter-sample position is then never more than the average
//! of two rows that lie ready in memory. This is the interpolated reference
//! that H.264 encoders have used since the standard's own model software.

use super::cost::Block;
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

    /// Fills the margin with the nearest sample of the picture, which is what
    /// a decoder sees outside it, spec 8.4.2.2.1.
    pub(super) fn extend(&mut self) {
        let (stride, margin, width) = (self.stride, self.margin, self.width);
        for y in margin..margin + self.height {
            let line = &mut self.samples[y * stride..][..stride];
            let (first, last) = (line[margin], line[margin + width - 1]);
            line[..margin].fill(first);
            line[margin + width..].fill(last);
        }
        let (top, bottom) = (margin * stride, (margin + self.height - 1) * stride);
        for y in 0..margin {
            self.samples.copy_within(top..top + stride, y * stride);
            self.samples.copy_within(bottom..bottom + stride, bottom + (y + 1) * stride);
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

/// A finished picture with everything that prediction reads.
#[derive(Debug, Clone)]
pub(super) struct Reference {
    pub(super) picture: Picture,
    /// Half a sample to the right, half a sample down, and both.
    half: [Plane; 3],
    /// Unrounded horizontal results, six rows of them in turn.
    rows: Vec<Vec<i16>>,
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

impl Reference {
    pub(super) fn new(width_mbs: usize, height_mbs: usize) -> Self {
        let picture = Picture::new(width_mbs, height_mbs);
        let half = [picture.luma.clone(), picture.luma.clone(), picture.luma.clone()];
        let rows = vec![vec![0; picture.luma.stride]; 6];
        Reference { picture, half, rows }
    }

    /// Fills the margins and the half-sample planes after `picture` changed.
    pub(super) fn prepare(&mut self) {
        let Reference { picture, half, rows } = self;
        picture.luma.extend();
        for plane in &mut picture.chroma {
            plane.extend();
        }
        let (stride, source) = (picture.luma.stride, &picture.luma.samples);
        let lines = source.len() / stride;
        let [right, down, both] = half;
        // The filter reaches two samples back and three forward, so the
        // outermost rows and columns stay unset. No vector reaches them.
        let line = |y: usize| &source[y * stride..][..stride];
        for y in 0..lines {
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
        let part = |(plane, right, down): (u8, i32, i32)| {
            let plane = match plane {
                FULL => &self.picture.luma,
                RIGHT => &self.half[0],
                DOWN => &self.half[1],
                _ => &self.half[2],
            };
            plane.block(x + right, y + down)
        };
        (part(first), (first != second).then(|| part(second)))
    }

    /// Luma prediction for the `W` by `height` block at (`x`, `y`), written
    /// to `out` at the given stride.
    #[inline]
    pub(super) fn predict_luma<const W: usize>(
        &self,
        (x, y): (i32, i32),
        mv: Mv,
        height: usize,
        out: &mut [u8],
        stride: usize,
    ) {
        let (first, second) = self.luma(x, y, mv);
        for (r, out) in out.chunks_mut(stride).take(height).enumerate() {
            let out: &mut [u8; W] = out.first_chunk_mut().expect("the block fits its buffer");
            match second {
                None => *out = *first.row(r),
                Some(second) => average(first.row(r), second.row(r), out),
            }
        }
    }

    /// Chroma prediction, spec 8.4.2.2.2: the decoder's own function. `x` and
    /// `y` are in chroma samples.
    pub(super) fn predict_chroma<const W: usize>(
        &self,
        component: usize,
        (x, y): (i32, i32),
        mv: Mv,
        height: usize,
        out: &mut [u8],
        stride: usize,
    ) {
        let plane = &self.picture.chroma[component];
        let margin = plane.margin as i32;
        // The margin counts as part of the picture here, so that nothing has
        // to be clamped again.
        let whole = inter::Plane {
            data: &plane.samples,
            width: plane.stride,
            height: plane.samples.len() / plane.stride,
            stride: plane.stride,
        };
        let mut block = [[0u8; W]; 8];
        let mv = (i32::from(mv.x), i32::from(mv.y));
        inter::chroma_block(&whole, x + margin, y + margin, mv, &mut block[..height]);
        for (out, row) in out.chunks_mut(stride).zip(&block[..height]) {
            out[..W].copy_from_slice(row);
        }
    }
}

/// The average of two rows, rounding halves up, spec 8-249.
#[inline(always)]
pub(super) fn average<const W: usize>(a: &[u8; W], b: &[u8; W], out: &mut [u8; W]) {
    for i in 0..W {
        out[i] = ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reference picture of noise, two macroblocks by two.
    fn noise() -> Reference {
        let mut reference = Reference::new(2, 2);
        let mut state = 9u32;
        let Picture { luma, chroma: [u, v] } = &mut reference.picture;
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
        reference.prepare();
        reference
    }

    /// Every fraction at every reachable place gives what the decoder
    /// predicts from the bare picture.
    #[test]
    fn prediction_equals_the_decoders() {
        let reference = noise();
        let bare = |plane: &Plane| -> Vec<u8> {
            (0..plane.height).flat_map(|y| plane.row(y).to_vec()).collect()
        };
        let luma = bare(&reference.picture.luma);
        let plane = inter::Plane { data: &luma, width: 32, height: 32, stride: 32 };
        let chroma = bare(&reference.picture.chroma[1]);
        let chroma = inter::Plane { data: &chroma, width: 16, height: 16, stride: 16 };
        for y in (-REACH * 4..=(32 - 16 + REACH) * 4).step_by(3) {
            for x in (-REACH * 4..=(32 - 16 + REACH) * 4).step_by(3) {
                let mv = Mv::new(x, y);
                let mut ours = [0u8; 256];
                reference.predict_luma::<16>((0, 0), mv, 16, &mut ours, 16);
                let mut theirs = [[0u8; 16]; 16];
                inter::luma_block(&plane, 0, 0, (x, y), &mut theirs);
                assert_eq!(ours, *theirs.as_flattened(), "luma {x} {y}");

                let mut ours = [0u8; 64];
                reference.predict_chroma::<8>(1, (0, 0), mv, 8, &mut ours, 8);
                let mut theirs = [[0u8; 8]; 8];
                inter::chroma_block(&chroma, 0, 0, (x, y), &mut theirs);
                assert_eq!(ours, *theirs.as_flattened(), "chroma {x} {y}");
            }
        }
        let mut ours = [0u8; 256];
        reference.predict_luma::<8>((8, 4), Mv::new(-5, 7), 4, &mut ours[3..], 16);
        let mut theirs = [[0u8; 8]; 4];
        inter::luma_block(&plane, 8, 4, (-5, 7), &mut theirs);
        for (r, row) in theirs.iter().enumerate() {
            assert_eq!(ours[3 + r * 16..][..8], *row);
        }
    }

    #[test]
    fn blocks_are_written_where_they_belong() {
        let mut plane = Plane::new(32, 16, 4);
        let rows: Vec<u8> = (1..=64).collect();
        plane.write::<8>(16, 8, &rows);
        assert_eq!(plane.row(8)[15..25], [0, 1, 2, 3, 4, 5, 6, 7, 8, 0]);
        assert_eq!(plane.row(15)[16], 57);
        assert_eq!(plane.row(7), [0; 32]);
        plane.extend();
        let corner = plane.samples.len() - 1;
        assert_eq!(plane.samples[corner], 0);
        assert_eq!(plane.block(24, 12).row::<4>(0), &[0; 4]);
    }
}
