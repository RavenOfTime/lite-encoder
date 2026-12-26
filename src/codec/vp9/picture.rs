//! Pictures that others predict from, and how they are read while they are
//! still being decoded.
//!
//! A picture is published in bands, one for each row of superblocks, each once
//! and for good (see [`frame_threads`](crate::codec::frame_threads)). A band is
//! the very buffer its row was decoded in, see [`super::window`]: the samples
//! of the row, moved up by the lines that are not final before the next row is
//! filtered. So it can be published as soon as its row is filtered.

use std::sync::Arc;

use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// The lines of a row of superblocks as a power of two, for each plane.
pub const ROW_SHIFT: [u32; 3] = [6, 5, 5];

/// The lines above a row of superblocks that filtering the row still reads
/// or changes, in every plane. [`super::window`] says why.
pub const ABOVE: usize = 8;

/// The samples of a row of superblocks: whole lines of Y, Cb and Cr. First come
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
    /// How many rows of superblocks there are.
    pub rows: usize,
    /// The distance between two lines: whole superblocks, so that blocks
    /// that cross the right edge can be written whole.
    pub strides: [usize; 3],
}

impl Layout {
    pub fn new(width: u32, height: u32) -> Layout {
        let (width, height) = (width as usize, height as usize);
        let cols = width.div_ceil(64);
        Layout { width, height, rows: height.div_ceil(64), strides: ROW_SHIFT.map(|shift| cols << shift) }
    }

    /// The width and the height of a plane.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let sub = usize::from(plane > 0);
        ((self.width + sub) >> sub, (self.height + sub) >> sub)
    }

    /// Gives `band` the size it needs. Its samples stay what they were: each
    /// one is written before it is read.
    pub fn size(&self, band: &mut Band) {
        for ((plane, stride), shift) in band.planes.iter_mut().zip(self.strides).zip(ROW_SHIFT) {
            plane.resize((ABOVE + (1 << shift)) * stride, 0);
        }
    }
}

/// A picture that others can predict from. Its samples may still be on their
/// way.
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
            let mut band = spare.take().unwrap_or_default();
            layout.size(&mut band);
            band
        };
        let (bands, writer) = Bands::new(layout.rows, Arc::clone(stash), blank);
        (Picture { layout, bands }, writer)
    }

    /// The size in luma samples, as the headers have it.
    pub fn size(&self) -> (u32, u32) {
        (self.layout.width as u32, self.layout.height as u32)
    }

    /// The band at `index`, waiting for it if it is not there yet.
    pub fn band(&self, index: usize) -> &Band {
        self.bands.wait(index)
    }

    /// Whether the band at `index` is there, or the last one if there are not
    /// that many.
    pub fn has_band(&self, index: usize) -> bool {
        self.bands.get(index.min(self.layout.rows - 1)).is_some()
    }

    #[inline]
    pub fn plane(&self, plane: usize) -> Plane<'_> {
        let (width, height) = self.layout.plane_size(plane);
        Plane {
            bands: &self.bands,
            plane,
            stride: self.layout.strides[plane],
            shift: ROW_SHIFT[plane],
            width,
            height,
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
    /// The picture's real size in this plane, not the buffer's.
    pub width: usize,
    pub height: usize,
}

impl<'a> Plane<'a> {
    /// Whether line `y` is there. Then so are those above it.
    pub fn has_line(&self, y: usize) -> bool {
        let last = self.bands.len() - 1;
        self.bands.get(((y + ABOVE) >> self.shift).min(last)).is_some()
    }

    /// The samples from the start of line `y` on, [`Self::stride`] to a line,
    /// and how many final lines there are in one piece from there.
    #[inline]
    pub fn lines_from(&self, y: usize) -> (&'a [u8], usize) {
        let y = y + ABOVE;
        let last = self.bands.len() - 1;
        let index = (y >> self.shift).min(last);
        let line = y - (index << self.shift);
        let lines = if index == last { ABOVE + (1 << self.shift) } else { 1 << self.shift };
        (&self.bands.wait(index).planes[self.plane][line * self.stride..], lines - line)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A finished picture. `sample` gives each one by plane, column and line.
    pub fn picture(width: u32, height: u32, sample: impl Fn(usize, usize, usize) -> u8) -> Picture {
        let layout = Layout::new(width, height);
        let (picture, mut writer) = Picture::new(layout, &Arc::default());
        for row in 0..layout.rows {
            let mut band = Band::default();
            layout.size(&mut band);
            for (p, plane) in band.planes.iter_mut().enumerate() {
                let first = row << ROW_SHIFT[p];
                for (at, value) in plane.iter_mut().enumerate() {
                    let (x, line) = (at % layout.strides[p], at / layout.strides[p]);
                    // Lines that are not final have to be left alone.
                    let last = row + 1 == layout.rows;
                    let is_final = first + line >= ABOVE && (last || line < 1 << ROW_SHIFT[p]);
                    *value = if is_final { sample(p, x, first + line - ABOVE) } else { 99 };
                }
            }
            writer.publish(band);
        }
        picture
    }

    #[test]
    fn a_line_is_there_once_its_band_is() {
        let layout = Layout::new(70, 131);
        let (picture, mut writer) = Picture::new(layout, &Arc::default());
        for published in 0..=layout.rows {
            for (p, shift) in ROW_SHIFT.into_iter().enumerate() {
                let plane = picture.plane(p);
                // The last eight lines of each row come with the next one.
                let whole = published == layout.rows;
                let there = if whole { plane.height } else { (published << shift).saturating_sub(ABOVE) };
                for y in 0..plane.height {
                    assert_eq!(plane.has_line(y), y < there, "line {y} of plane {p}, {published} bands");
                }
            }
            assert_eq!(picture.has_band(published), published >= layout.rows);
            if published < layout.rows {
                writer.publish(Band::default());
            }
        }
        assert!(picture.has_band(layout.rows + 5));
    }

    #[test]
    fn every_line_is_found_in_its_band() {
        // Three rows of superblocks, the last of 3 lines.
        let of = |p: usize, x: usize, y: usize| (p * 50 + x + 3 * y) as u8;
        let picture = picture(70, 131, of);
        assert_eq!((picture.layout.rows, picture.layout.strides), (3, [128, 64, 64]));
        for p in 0..3 {
            let plane = picture.plane(p);
            assert_eq!((plane.width, plane.height), [(70, 131), (35, 66)][p.min(1)]);
            for y in 0..plane.height {
                let (samples, lines) = plane.lines_from(y);
                assert!(lines >= 1);
                for line in 0..lines.min(plane.height - y) {
                    for x in [0, 1, plane.width - 1] {
                        assert_eq!(samples[line * plane.stride + x], of(p, x, y + line), "plane {p} ({x}, {y} + {line})");
                    }
                }
            }
            // The bands end where the next row's filter begins.
            let row = 1 << ROW_SHIFT[p];
            assert_eq!(plane.lines_from(0).1, row - 8);
            assert_eq!(plane.lines_from(row - 9).1, 1);
            assert_eq!(plane.lines_from(row - 8).1, row);
        }
    }
}
