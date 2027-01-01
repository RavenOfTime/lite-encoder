//! Decoded pictures as others read them: rows of macroblocks that are handed
//! over one after the other, see [`frame_threads`](crate::codec::frame_threads).
//!
//! A frame that was coded as one picture is kept as one, and a frame that was
//! coded as two fields as two. [`Lines`] hides the difference: it is a frame or
//! a field of either.

use std::sync::Arc;

use super::header::Sequence;
use crate::codec::crew;
use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// The size of a frame in all its planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Samples a player shows.
    pub width: usize,
    pub height: usize,
    /// Macroblocks across, and rows of them in a whole frame.
    pub across: usize,
    pub rows: usize,
    /// Whether chroma has as many lines as luma (4:2:2), and not half as many.
    pub has_all_chroma_lines: bool,
}

impl Layout {
    pub fn of(sequence: &Sequence) -> Self {
        let (across, rows) = sequence.size_in_macroblocks();
        Self {
            width: sequence.width as usize,
            height: sequence.height as usize,
            across,
            rows,
            has_all_chroma_lines: sequence.chroma_format == 2,
        }
    }

    /// Samples from one line to the next.
    #[inline(always)]
    pub fn stride(&self, plane: usize) -> usize {
        if plane == 0 { 16 * self.across } else { 8 * self.across }
    }

    /// Lines in one row of macroblocks.
    #[inline(always)]
    pub fn lines_per_row(&self, plane: usize) -> usize {
        if plane == 0 || self.has_all_chroma_lines { 16 } else { 8 }
    }
}

/// Some rows of macroblocks of one picture, all three planes. In front of them
/// are, in every band but the first, the lines of the row above once more. So
/// nearly every block lies in one band as a whole, wherever it begins.
#[derive(Debug)]
pub struct Band {
    pub planes: [Vec<u8>; 3],
}

impl Band {
    /// `rows` rows, all grey. `spare` is used if there is one.
    fn grey(layout: &Layout, rows: usize, spare: Option<Band>) -> Self {
        let mut band = spare.unwrap_or(Band { planes: Default::default() });
        for (plane, samples) in band.planes.iter_mut().enumerate() {
            samples.clear();
            samples.resize(rows * layout.lines_per_row(plane) * layout.stride(plane), 128);
        }
        band
    }

    /// As [`Self::grey`], but whatever was in `spare` can still be there.
    pub fn any(layout: &Layout, rows: usize, spare: Option<Band>) -> Self {
        let mut band = spare.unwrap_or(Band { planes: Default::default() });
        for (plane, samples) in band.planes.iter_mut().enumerate() {
            samples.resize(rows * layout.lines_per_row(plane) * layout.stride(plane), 128);
        }
        band
    }

    /// Copies the last row of `before` to the front.
    pub fn repeat_last_row(&mut self, layout: &Layout, before: &Band) {
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let size = layout.lines_per_row(plane) * layout.stride(plane);
            let before = &before.planes[plane];
            samples[..size].copy_from_slice(&before[before.len() - size..]);
        }
    }
}

/// One coded picture, a frame or a field.
#[derive(Debug, Clone)]
pub struct Stored {
    bands: Arc<Bands<Band>>,
    /// Rows of macroblocks in every band but the last: 2 to this power. If
    /// there is only one band it is some large number.
    band_shift: u32,
    /// Rows of macroblocks altogether.
    rows: usize,
    layout: Layout,
}

impl Stored {
    /// A picture of `rows` rows, and what publishes them: `rows_per_band` at a
    /// time, a power of 2, or all together.
    pub fn new(
        layout: Layout,
        rows: usize,
        rows_per_band: Option<usize>,
        stash: &Arc<Stash<Band>>,
    ) -> (Self, BandWriter<Band>) {
        let band_shift = match rows_per_band {
            Some(count) if count < rows => count.trailing_zeros(),
            _ => usize::BITS / 2,
        };
        let sizes = Sizes { band_shift, rows };
        let (bands, writer) = Bands::new(sizes.bands(), Arc::clone(stash), move |band| {
            Band::grey(&layout, sizes.repeated(band) + sizes.rows_in(band), None)
        });
        (Self { bands, band_shift, rows, layout }, writer)
    }

    pub fn sizes(&self) -> Sizes {
        Sizes { band_shift: self.band_shift, rows: self.rows }
    }

    /// Lines `from` to `to` of a plane, where they are all in one band: the
    /// band, and where the first of them is in its plane. Waits for that band.
    #[inline(always)]
    fn run(&self, plane: usize, from: usize, to: usize) -> Option<(&Band, usize)> {
        let shift = if self.layout.lines_per_row(plane) == 16 { 4 } else { 3 };
        let band = (to - 1) >> (self.band_shift + shift);
        // The first line in the band.
        let first = ((band << self.band_shift) - usize::from(band > 0)) << shift;
        let line = from.checked_sub(first)?;
        Some((crew::band(&self.bands, band), line * self.layout.stride(plane)))
    }

    #[inline(always)]
    fn line(&self, plane: usize, line: usize) -> &[u8] {
        match self.run(plane, line, line + 1) {
            Some((band, at)) => &band.planes[plane][at..at + self.layout.stride(plane)],
            None => &[],
        }
    }
}

/// How the rows of a picture are spread over its bands.
#[derive(Debug, Clone, Copy)]
pub struct Sizes {
    band_shift: u32,
    /// All rows of the picture.
    pub rows: usize,
}

impl Sizes {
    /// A picture of which only one row is kept at a time.
    pub fn single_rows(rows: usize) -> Self {
        Self { band_shift: 0, rows }
    }

    fn bands(self) -> usize {
        ((self.rows - 1) >> self.band_shift) + 1
    }

    /// The rows that become final with a band.
    pub fn rows_in(self, band: usize) -> usize {
        self.rows.saturating_sub(band << self.band_shift).min(1 << self.band_shift)
    }

    /// The rows in front of them that are there once more.
    pub fn repeated(self, band: usize) -> usize {
        usize::from(band > 0)
    }

    /// Whether a band ends with the row before `row`.
    pub fn is_band_full(self, row: usize) -> bool {
        row == self.rows || row & ((1 << self.band_shift) - 1) == 0
    }
}

/// The lines of a frame or of a field.
#[derive(Debug, Clone)]
pub struct Lines {
    picture: Stored,
    /// The first line, and how far it is to the next.
    first: usize,
    step: usize,
    /// How many there are, in luma and in chroma.
    heights: [usize; 2],
}

impl Lines {
    fn new(picture: &Stored, first: usize, step: usize) -> Self {
        let height = |plane| picture.rows * picture.layout.lines_per_row(plane) / step;
        Self { picture: picture.clone(), first, step, heights: [height(0), height(1)] }
    }
}

/// A frame that others are predicted from, or that is shown.
#[derive(Debug, Clone)]
pub enum Reference {
    Frame(Stored),
    Fields([Stored; 2]),
}

impl Reference {
    pub fn field(&self, parity: usize) -> Lines {
        match self {
            Self::Frame(picture) => Lines::new(picture, parity, 2),
            Self::Fields(fields) => Lines::new(&fields[parity], 0, 1),
        }
    }

    pub fn frame(&self) -> FrameLines {
        match self {
            Self::Frame(picture) => FrameLines::Whole(Lines::new(picture, 0, 1)),
            Self::Fields(_) => FrameLines::Woven([self.field(0), self.field(1)]),
        }
    }
}

/// The lines of a frame, which can be stored as two fields.
#[derive(Debug, Clone)]
pub enum FrameLines {
    Whole(Lines),
    Woven([Lines; 2]),
}

/// The largest block that is ever read: 16 by 16, and one more each way for
/// half samples.
pub const LARGEST: usize = 17;
/// Room for a block whose lines do not lie behind each other.
pub type Room = [u8; LARGEST * LARGEST];

/// Where a block is: its band, its first sample in the plane there, and how far
/// it is from one line to the next. Chroma planes have the same places.
pub type Found<'a> = (&'a Band, usize, usize);

/// What a prediction reads from.
pub trait Source {
    /// How many lines there are.
    fn height(&self, plane: usize) -> usize;

    fn line(&self, plane: usize, line: usize) -> &[u8];

    /// The block of `size` (across, down) at `at` if its lines are at hand as
    /// they are. It has to be inside the picture.
    fn at_once(&self, plane: usize, at: (usize, usize), size: (usize, usize)) -> Option<Found<'_>>;

    /// The same for a block that can lie anywhere.
    #[inline(always)]
    fn find(
        &self,
        plane: usize,
        stride: usize,
        (x, y): (i32, i32),
        size: (usize, usize),
    ) -> Option<Found<'_>> {
        // Negative numbers become very large ones.
        let at = (x as u32 as usize, y as u32 as usize);
        let is_inside = at.0 + size.0 <= stride && at.1 + size.1 <= self.height(plane);
        if is_inside { self.at_once(plane, at, size) } else { None }
    }

    /// Copies a block that [`Self::find`] has not found. Whatever lies outside
    /// of the picture has the sample at its edge that is nearest: no valid
    /// stream asks for that, but a damaged one can.
    #[inline(never)]
    fn gather(
        &self,
        plane: usize,
        stride: usize,
        (x, y): (i32, i32),
        (width, height): (usize, usize),
        room: &mut Room,
    ) {
        let last = self.height(plane) as i32 - 1;
        let lines = room.as_chunks_mut::<LARGEST>().0;
        for (dy, out) in lines.iter_mut().take(height).enumerate() {
            let line = self.line(plane, y.saturating_add(dy as i32).clamp(0, last) as usize);
            if x >= 0 && x as usize + width <= stride {
                out[..width].copy_from_slice(&line[x as usize..][..width]);
                continue;
            }
            for (dx, out) in out[..width].iter_mut().enumerate() {
                *out = line[x.saturating_add(dx as i32).clamp(0, stride as i32 - 1) as usize];
            }
        }
    }
}

impl Source for Lines {
    #[inline(always)]
    fn height(&self, plane: usize) -> usize {
        self.heights[usize::from(plane > 0)]
    }

    #[inline(always)]
    fn line(&self, plane: usize, line: usize) -> &[u8] {
        self.picture.line(plane, self.first + line * self.step)
    }

    #[inline(always)]
    fn at_once(
        &self,
        plane: usize,
        (x, y): (usize, usize),
        (_, height): (usize, usize),
    ) -> Option<Found<'_>> {
        let first = self.first + y * self.step;
        let end = first + (height - 1) * self.step + 1;
        let (band, at) = self.picture.run(plane, first, end)?;
        Some((band, at + x, self.picture.layout.stride(plane) * self.step))
    }
}

impl Source for FrameLines {
    #[inline(always)]
    fn height(&self, plane: usize) -> usize {
        match self {
            Self::Whole(lines) => lines.height(plane),
            Self::Woven([top, _]) => 2 * top.height(plane),
        }
    }

    #[inline(always)]
    fn line(&self, plane: usize, line: usize) -> &[u8] {
        match self {
            Self::Whole(lines) => lines.line(plane, line),
            Self::Woven(fields) => fields[line % 2].line(plane, line / 2),
        }
    }

    #[inline(always)]
    fn at_once(&self, plane: usize, at: (usize, usize), size: (usize, usize)) -> Option<Found<'_>> {
        match self {
            Self::Whole(lines) => lines.at_once(plane, at, size),
            Self::Woven(_) => None,
        }
    }
}
