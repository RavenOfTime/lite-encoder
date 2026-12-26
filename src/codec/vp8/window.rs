//! The samples of a picture while it is being decoded, and where they go.
//!
//! A picture is decoded from top to bottom in a small private buffer, the
//! [`Window`]: one row of macroblocks, and the lines above it that the row still
//! reads or changes. When a row is done the loop filter runs over it right there,
//! while it is still in the processor's cache. Then the buffer itself becomes a
//! [`Band`] of the picture that later ones predict from, the shown part of it is
//! copied into the frame, and the next row gets another buffer. VP9 works the
//! same way, in `vp9/window.rs`; what differs is below.
//!
//! # What is final, and when
//!
//! The RFC filters the whole reconstructed picture, macroblock after macroblock
//! (15.1). Doing it row by row gives the same samples, because filtering a
//! macroblock reads and changes only its own samples, up to four to the left of
//! it and up to four above it, and all of those have been through the filter of
//! their own macroblock by then. Three of the four lines above can change (15.3),
//! in chroma too, and that is the last time. So after a row is filtered all lines
//! are final but its last three, and the next row reads one more: [`ABOVE`].
//!
//! **Intra prediction reads samples from before the filter** (12): of the row
//! above only its last line. The window keeps both versions of that line, and
//! holds the unfiltered one in place while a row is decoded and the filtered one
//! while it is filtered.
//!
//! # The margins
//!
//! Intra prediction at the edges of the picture reads samples that do not exist,
//! and the RFC says what they are (12.2, 12.3): 127 above the picture and in the
//! corner, 129 to its left, and to the right of the line above the last sample of
//! that line. The window has them in the margins, so that every macroblock finds
//! what it needs in the same places.

use std::time::Duration;

use super::picture::{Band, Layout, ABOVE, MARGIN, ROW_SHIFT};
use crate::media::Frame;

/// The row of macroblocks being decoded.
#[derive(Default)]
pub struct Window {
    /// The lines above the row, then those of the row.
    band: Band,
    pub strides: [usize; 3],
    /// Which row it is.
    row: usize,
    /// The filtered version of the line above the row, while the unfiltered one
    /// is in its place.
    filtered: [Vec<u8>; 3],
    /// The unfiltered last line, while the row is filtered.
    unfiltered: [Vec<u8>; 3],
}

impl Window {
    /// Starts a picture with its first row, in a used buffer if there is one.
    pub fn begin_picture(&mut self, layout: &Layout, spare: Option<Band>) {
        self.strides = layout.strides;
        self.row = 0;
        self.band = spare.unwrap_or_default();
        layout.size(&mut self.band);
        for (p, stride) in self.strides.into_iter().enumerate() {
            self.filtered[p].resize(stride, 0);
            self.unfiltered[p].resize(stride, 0);
            self.band.planes[p][(ABOVE - 1) * stride..][..stride].fill(127);
        }
        self.fill_margins();
    }

    /// Puts in place what intra prediction reads to the left of the row.
    fn fill_margins(&mut self) {
        for (plane, stride) in self.band.planes.iter_mut().zip(self.strides) {
            for line in plane.chunks_exact_mut(stride).skip(ABOVE) {
                line[MARGIN - 1] = 129;
            }
        }
    }

    /// The samples of a plane, and where the macroblock in `column` starts.
    #[inline(always)]
    pub fn plane(&mut self, plane: usize, column: usize) -> (&mut [u8], usize) {
        let at = ABOVE * self.strides[plane] + MARGIN + (column << ROW_SHIFT[plane]);
        (&mut self.band.planes[plane], at)
    }

    /// Both chroma planes, and where the macroblock in `column` starts in them.
    #[inline(always)]
    pub fn chroma(&mut self, column: usize) -> ([&mut [u8]; 2], usize) {
        let at = ABOVE * self.strides[1] + MARGIN + (column << ROW_SHIFT[1]);
        let [_, cb, cr] = &mut self.band.planes;
        ([cb, cr], at)
    }

    /// Gets the row ready for the loop filter, once all of it is reconstructed.
    /// Returns its planes and where its first macroblock starts in each.
    ///
    /// The last line stays as it was in a copy, since the next row predicts from
    /// that.
    pub fn filterable(&mut self) -> (&mut [Vec<u8>; 3], [usize; 3]) {
        for (p, stride) in self.strides.into_iter().enumerate() {
            let plane = &mut self.band.planes[p];
            self.unfiltered[p].copy_from_slice(&plane[plane.len() - stride..]);
            if self.row > 0 {
                plane[(ABOVE - 1) * stride..][..stride].copy_from_slice(&self.filtered[p]);
            }
        }
        (&mut self.band.planes, self.strides.map(|stride| ABOVE * stride + MARGIN))
    }

    /// Moves on to the next row, once this one is filtered. Returns the buffer it
    /// is in.
    ///
    /// Its last lines are copied above the next row, the unfiltered version of
    /// the very last in its place.
    pub fn slide(&mut self, layout: &Layout, spare: Option<Band>) -> Band {
        let mut next = spare.unwrap_or_default();
        layout.size(&mut next);
        for (p, stride) in self.strides.into_iter().enumerate() {
            let plane = &self.band.planes[p];
            let to = &mut next.planes[p][..ABOVE * stride];
            to.copy_from_slice(&plane[plane.len() - ABOVE * stride..]);
            let line = &mut to[(ABOVE - 1) * stride..];
            self.filtered[p].copy_from_slice(line);
            line.copy_from_slice(&self.unfiltered[p]);
            let last = line[stride - MARGIN - 1];
            line[stride - MARGIN..].fill(last);
        }
        self.row += 1;
        let finished = std::mem::replace(&mut self.band, next);
        self.fill_margins();
        finished
    }

    /// Takes the buffer out, once the last row is filtered.
    pub fn take(&mut self) -> Band {
        std::mem::take(&mut self.band)
    }
}

/// Collects the picture as it is shown, line by line: at the size in the header,
/// chroma `(w + 1) / 2` by `(h + 1) / 2`, with no padding between the lines.
pub struct FrameWriter {
    layout: Layout,
    planes: [Vec<u8>; 3],
}

impl FrameWriter {
    pub fn new(layout: Layout) -> FrameWriter {
        let planes = std::array::from_fn(|plane| {
            let (width, height) = layout.plane_size(plane);
            Vec::with_capacity(width * height)
        });
        FrameWriter { layout, planes }
    }

    /// Copies the final lines of the band at `row`.
    pub fn copy(&mut self, band: &Band, row: usize) {
        for (p, plane) in band.planes.iter().enumerate() {
            let (width, height) = self.layout.plane_size(p);
            let stride = self.layout.strides[p];
            let first = row << ROW_SHIFT[p];
            // The lines of the band by their numbers in the picture, `ABOVE`
            // added.
            let start = first.max(ABOVE);
            let end = if row + 1 == self.layout.rows { height + ABOVE } else { first + (1 << ROW_SHIFT[p]) };
            let end = end.min(height + ABOVE).max(start);
            for line in plane[(start - first) * stride..(end - first) * stride].chunks_exact(stride) {
                self.planes[p].extend_from_slice(&line[MARGIN..][..width]);
            }
        }
    }

    pub fn into_frame(self) -> Frame {
        Frame {
            pts: Duration::ZERO,
            width: self.layout.width as u32,
            height: self.layout.height as u32,
            strides: std::array::from_fn(|plane| self.layout.plane_size(plane).0),
            planes: self.planes,
            concealed_macroblocks: 0,
        }
    }
}
