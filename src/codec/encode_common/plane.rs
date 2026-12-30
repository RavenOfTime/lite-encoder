//! Pictures as the encoders keep them, and motion vectors.

use super::cost::Block;

/// One plane with a margin on every side.
#[derive(Debug, Clone)]
pub(crate) struct Plane {
    pub(crate) samples: Vec<u8>,
    pub(crate) stride: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) margin: usize,
}

impl Plane {
    pub(crate) fn new(width: usize, height: usize, margin: usize) -> Self {
        let stride = width + 2 * margin;
        Plane { samples: vec![0; stride * (height + 2 * margin)], stride, width, height, margin }
    }

    /// Where the sample at column `x` and row `y` is in `samples`.
    #[inline(always)]
    pub(crate) fn offset(&self, x: i32, y: i32) -> usize {
        let margin = self.margin as i32;
        (y + margin) as usize * self.stride + (x + margin) as usize
    }

    /// The samples from column `x` and row `y` on.
    #[inline(always)]
    pub(crate) fn block(&self, x: i32, y: i32) -> Block<'_> {
        Block::new(&self.samples[self.offset(x, y)..], self.stride)
    }

    /// Row `y` of the picture itself.
    pub(crate) fn row(&self, y: usize) -> &[u8] {
        &self.samples[self.offset(0, y as i32)..][..self.width]
    }

    /// Overwrites a square block of samples given as rows.
    #[inline(always)]
    pub(crate) fn write<const W: usize>(&mut self, x: usize, y: usize, rows: &[u8]) {
        let start = self.offset(x as i32, y as i32);
        let lines = self.samples[start..].chunks_mut(self.stride);
        for (line, row) in lines.zip(rows.as_chunks::<W>().0) {
            line[..W].copy_from_slice(row);
        }
    }

    /// Fills the margin beside these rows, and above or below them where the
    /// picture ends, with the nearest sample of the picture. That is what a
    /// decoder sees outside it, spec 8.4.2.2.1.
    pub(crate) fn extend(&mut self, rows: std::ops::Range<usize>) {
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

/// A picture's three planes. The sizes are whole blocks of 16x16 samples.
#[derive(Debug, Clone)]
pub(crate) struct Picture {
    pub(crate) luma: Plane,
    pub(crate) chroma: [Plane; 2],
}

impl Picture {
    /// The sizes are those of luma, and all of them are even.
    pub(crate) fn new(width: usize, height: usize, margin: usize) -> Self {
        let chroma = Plane::new(width / 2, height / 2, margin / 2);
        Picture { luma: Plane::new(width, height, margin), chroma: [chroma.clone(), chroma] }
    }
}

/// A motion vector in quarter samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub(crate) struct Mv {
    pub(crate) x: i16,
    pub(crate) y: i16,
}

impl Mv {
    pub(crate) const ZERO: Mv = Mv { x: 0, y: 0 };

    #[inline(always)]
    pub(crate) fn new(x: i32, y: i32) -> Self {
        Mv { x: x as i16, y: y as i16 }
    }

    /// What it becomes when the same movement goes on for `to` pictures
    /// instead of `from`.
    pub(crate) fn stretched(self, to: i32, from: i32) -> Self {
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
