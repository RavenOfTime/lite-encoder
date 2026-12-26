//! Decoded pictures as others read them: rows of macroblocks that are handed
//! over one after the other, see [`frame_threads`](crate::codec::frame_threads).
//!
//! A frame that was coded as one picture is kept as one, and a frame that was
//! coded as two fields as two. [`Lines`] hides the difference: it is a frame or
//! a field of either.

use std::sync::Arc;

use super::header::Sequence;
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

/// Some rows of macroblocks of one picture, all three planes.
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
}

/// One coded picture, a frame or a field.
#[derive(Debug, Clone)]
pub struct Stored {
    bands: Arc<Bands<Band>>,
    /// Rows of macroblocks in every band but the last.
    rows_per_band: usize,
    /// Rows of macroblocks altogether.
    rows: usize,
    layout: Layout,
}

impl Stored {
    /// A picture of `rows` rows, and what publishes them.
    pub fn new(
        layout: Layout,
        rows: usize,
        rows_per_band: usize,
        stash: &Arc<Stash<Band>>,
    ) -> (Self, BandWriter<Band>) {
        let rows_per_band = rows_per_band.clamp(1, rows);
        let rows_in = move |band: usize| (rows - band * rows_per_band).min(rows_per_band);
        let (bands, writer) = Bands::new(rows.div_ceil(rows_per_band), Arc::clone(stash), {
            move |band| Band::grey(&layout, rows_in(band), None)
        });
        (Self { bands, rows_per_band, rows, layout }, writer)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn rows_per_band(&self) -> usize {
        self.rows_per_band
    }

    /// How many rows the band at `index` has.
    pub fn rows_in(&self, index: usize) -> usize {
        (self.rows - index * self.rows_per_band).min(self.rows_per_band)
    }

    /// Lines `from` to `to` of a plane, which are all in one band. Waits for
    /// that band.
    #[inline(always)]
    fn run(&self, plane: usize, from: usize, to: usize) -> Option<&[u8]> {
        let per_band = self.rows_per_band * self.layout.lines_per_row(plane);
        let band = if self.bands.len() == 1 { 0 } else { from / per_band };
        let (from, to) = (from - band * per_band, to - band * per_band);
        if to > per_band {
            return None;
        }
        let stride = self.layout.stride(plane);
        self.bands.wait(band).planes[plane].get(from * stride..to * stride)
    }

    #[inline(always)]
    fn line(&self, plane: usize, line: usize) -> &[u8] {
        self.run(plane, line, line + 1).unwrap_or(&[])
    }
}

/// The lines of a frame or of a field.
#[derive(Debug, Clone)]
pub struct Lines {
    picture: Stored,
    /// The first line, and how far it is to the next.
    first: usize,
    step: usize,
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
            Self::Frame(picture) => Lines { picture: picture.clone(), first: parity, step: 2 },
            Self::Fields(fields) => Lines { picture: fields[parity].clone(), first: 0, step: 1 },
        }
    }

    pub fn frame(&self) -> FrameLines {
        match self {
            Self::Frame(picture) => {
                FrameLines::Whole(Lines { picture: picture.clone(), first: 0, step: 1 })
            }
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

/// Samples of a block, and how far it is from one line to the next.
pub type Block<'a> = (&'a [u8], usize);

/// What a prediction reads from.
pub trait Source {
    /// How many lines there are.
    fn height(&self, plane: usize) -> usize;

    fn line(&self, plane: usize, line: usize) -> &[u8];

    /// The block if its lines are at hand as they are.
    fn at_once(&self, plane: usize, at: (usize, usize), size: (usize, usize)) -> Option<Block<'_>>;

    /// A block of `size` (across, down) at `at`. Whatever lies outside of the
    /// picture has the sample at its edge that is nearest: no valid stream
    /// asks for that, but a damaged one can.
    #[inline(always)]
    fn block<'a>(
        &'a self,
        plane: usize,
        stride: usize,
        (x, y): (i32, i32),
        size: (usize, usize),
        room: &'a mut Room,
    ) -> Block<'a> {
        let (width, height) = size;
        let is_inside = x >= 0
            && y >= 0
            && x as usize + width <= stride
            && y as usize + height <= self.height(plane);
        if is_inside {
            let at = (x as usize, y as usize);
            if let Some(block) = self.at_once(plane, at, size) {
                return block;
            }
            let lines = room.as_chunks_mut::<LARGEST>().0;
            for (line, out) in lines[..height].iter_mut().enumerate() {
                let line = &self.line(plane, at.1 + line)[at.0..];
                match line.first_chunk::<LARGEST>() {
                    Some(samples) => *out = *samples,
                    None => out[..width].copy_from_slice(&line[..width]),
                }
            }
        } else {
            self.block_over_edge(plane, stride, (x, y), size, room);
        }
        (room, LARGEST)
    }

    #[cold]
    fn block_over_edge(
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
            for (dx, out) in out[..width].iter_mut().enumerate() {
                *out = line[x.saturating_add(dx as i32).clamp(0, stride as i32 - 1) as usize];
            }
        }
    }
}

impl Source for Lines {
    #[inline(always)]
    fn height(&self, plane: usize) -> usize {
        self.picture.rows * self.picture.layout.lines_per_row(plane) / self.step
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
    ) -> Option<Block<'_>> {
        let first = self.first + y * self.step;
        let end = first + (height - 1) * self.step + 1;
        let lines = self.picture.run(plane, first, end)?;
        Some((lines.get(x..)?, self.picture.layout.stride(plane) * self.step))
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
    fn at_once(&self, plane: usize, at: (usize, usize), size: (usize, usize)) -> Option<Block<'_>> {
        match self {
            Self::Whole(lines) => lines.at_once(plane, at, size),
            Self::Woven(_) => None,
        }
    }
}
