//! Pictures that others predict from, and how they are read while they are still
//! being decoded.
//!
//! A picture is published in bands, one for each row of macroblocks, each once
//! and for good (see [`frame_threads`](crate::codec::frame_threads)). A band is
//! the very buffer its row was decoded in, see [`super::window`]: the samples of
//! the row, moved up by the lines that are not final before the next row is
//! filtered. So it can be published as soon as its row is filtered.

use std::sync::Arc;

use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// The lines of a row of macroblocks as a power of two, for each plane.
pub const ROW_SHIFT: [u32; 3] = [4, 3, 3];

/// The lines above a row of macroblocks that filtering the row still reads or
/// changes, in every plane. [`super::window`] says why.
pub const ABOVE: usize = 4;

/// What each line has before and after its samples. Decoding a row needs a few
/// samples there.
pub const MARGIN: usize = 16;

/// The samples of a row of macroblocks: whole lines of Y, Cb and Cr. First come
/// the last [`ABOVE`] lines of the row before, then those of its own. The last
/// [`ABOVE`] of them are not final and belong to the next band, unless there is
/// none. The first ones of the first band mean nothing.
#[derive(Default, Debug)]
pub struct Band {
    pub planes: [Vec<u8>; 3],
}

/// The size of a picture, and of the buffers its samples are in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub width: usize,
    pub height: usize,
    /// The macroblocks in a row, and the rows. Predictions read whole
    /// macroblocks, also those parts that are not shown (9.1).
    pub columns: usize,
    pub rows: usize,
    /// The distance between two lines.
    pub strides: [usize; 3],
}

impl Layout {
    pub fn new(width: u16, height: u16) -> Layout {
        let (width, height) = (usize::from(width), usize::from(height));
        let columns = width.div_ceil(16);
        Layout {
            width,
            height,
            columns,
            rows: height.div_ceil(16),
            strides: ROW_SHIFT.map(|shift| (columns << shift) + 2 * MARGIN),
        }
    }

    /// The width and the height of a plane as it is shown.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let sub = usize::from(plane > 0);
        ((self.width + sub) >> sub, (self.height + sub) >> sub)
    }

    /// Gives `band` the size it needs. Its samples stay what they were: each one
    /// is written before it is read.
    pub fn size(&self, band: &mut Band) {
        for (plane, length) in band.planes.iter_mut().zip(self.plane_lengths()) {
            plane.resize(length, 0);
        }
    }

    /// The samples of each plane in a band, margins included.
    fn plane_lengths(&self) -> [usize; 3] {
        std::array::from_fn(|plane| (ABOVE + (1 << ROW_SHIFT[plane])) * self.strides[plane])
    }
}

/// A picture that others can predict from. Its samples may still be on their way.
#[derive(Debug)]
pub struct Picture {
    pub layout: Layout,
    bands: Arc<Bands<Band>>,
}

impl Picture {
    /// A picture without samples yet, and what publishes them.
    pub fn new(layout: Layout, stash: &Arc<Stash<Band>>) -> (Picture, BandWriter<Band>) {
        let spare = Arc::clone(stash);
        let blank = move |_| {
            // A new one costs nothing until something is written to it. Damage
            // can ask for very large pictures.
            spare.take().map_or_else(
                || Band { planes: layout.plane_lengths().map(|length| vec![0; length]) },
                |mut band| {
                    layout.size(&mut band);
                    band
                },
            )
        };
        let (bands, writer) = Bands::new(layout.rows, Arc::clone(stash), blank);
        (Picture { layout, bands }, writer)
    }

    #[inline]
    pub fn plane(&self, plane: usize) -> Plane<'_> {
        let shift = ROW_SHIFT[plane];
        Plane {
            bands: &self.bands,
            plane,
            stride: self.layout.strides[plane],
            shift,
            width: self.layout.columns << shift,
            height: self.layout.rows << shift,
        }
    }
}

/// One plane of a picture. Reading a line waits until its band is published;
/// there is no way to read one before that.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    bands: &'a Bands<Band>,
    plane: usize,
    pub stride: usize,
    shift: u32,
    /// The size in whole macroblocks.
    pub width: usize,
    pub height: usize,
}

impl<'a> Plane<'a> {
    /// The samples from the first one of line `y` on, [`Self::stride`] to a line,
    /// and how many final lines there are in one piece from there.
    #[inline]
    pub fn lines_from(&self, y: usize) -> (&'a [u8], usize) {
        let y = y + ABOVE;
        let last = self.bands.len() - 1;
        let index = (y >> self.shift).min(last);
        let line = y - (index << self.shift);
        let lines = if index == last { ABOVE + (1 << self.shift) } else { 1 << self.shift };
        (&self.bands.wait(index).planes[self.plane][line * self.stride + MARGIN..], lines - line)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A finished picture. `sample` gives each one by plane, column and line.
    pub fn picture(width: u16, height: u16, sample: impl Fn(usize, usize, usize) -> u8) -> Picture {
        let layout = Layout::new(width, height);
        let (picture, mut writer) = Picture::new(layout, &Arc::default());
        for row in 0..layout.rows {
            let mut band = Band::default();
            layout.size(&mut band);
            for (p, plane) in band.planes.iter_mut().enumerate() {
                let first = row << ROW_SHIFT[p];
                for (at, value) in plane.iter_mut().enumerate() {
                    let (x, line) = (at % layout.strides[p], at / layout.strides[p]);
                    // Lines that are not final have to be left alone, and so do
                    // the margins.
                    let last = row + 1 == layout.rows;
                    let is_final = first + line >= ABOVE && (last || line < 1 << ROW_SHIFT[p]);
                    let is_inside = (MARGIN..layout.strides[p] - MARGIN).contains(&x);
                    *value = if is_final && is_inside { sample(p, x - MARGIN, first + line - ABOVE) } else { 99 };
                }
            }
            writer.publish(band);
        }
        picture
    }

    #[test]
    fn every_line_is_found_in_its_band() {
        // Three rows of macroblocks, the last of them with a single line shown.
        let of = |p: usize, x: usize, y: usize| (p * 50 + x + 3 * y) as u8;
        let picture = picture(17, 33, of);
        assert_eq!((picture.layout.rows, picture.layout.strides), (3, [64, 48, 48]));
        assert_eq!([0, 1, 2].map(|plane| picture.layout.plane_size(plane)), [(17, 33), (9, 17), (9, 17)]);
        for p in 0..3 {
            let plane = picture.plane(p);
            assert_eq!((plane.width, plane.height), [(32, 48), (16, 24)][p.min(1)]);
            for y in 0..plane.height {
                let (samples, lines) = plane.lines_from(y);
                assert!(lines >= 1);
                for line in 0..lines.min(plane.height - y) {
                    for x in [0, 1, plane.width - 1] {
                        let sample = samples[line * plane.stride + x];
                        assert_eq!(sample, of(p, x, y + line), "plane {p} ({x}, {y} + {line})");
                    }
                }
            }
            // The bands end where the next row's filter begins.
            let row = 1 << ROW_SHIFT[p];
            assert_eq!(plane.lines_from(0).1, row - 4);
            assert_eq!(plane.lines_from(row - 5).1, 1);
            assert_eq!(plane.lines_from(row - 4).1, row);
        }
    }
}
