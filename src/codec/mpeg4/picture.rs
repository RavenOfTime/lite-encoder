//! Decoded pictures as others read them: rows of macroblocks that are handed
//! over one after the other, see [`frame_threads`](crate::codec::frame_threads).

use std::sync::Arc;

use super::header::{Layer, Quirks};
use super::motion::{chroma_of, Vector};
use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// The size of a picture in all its planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Samples a player shows.
    pub width: usize,
    pub height: usize,
    /// Macroblocks across, and rows of them.
    pub across: usize,
    pub rows: usize,
    /// Where luma ends for predictions. Whatever lies outside has the sample at
    /// the edge that is nearest.
    pub end: (usize, usize),
}

impl Layout {
    pub fn of(layer: &Layer, quirks: Quirks) -> Self {
        let (width, height) = (layer.width as usize, layer.height as usize);
        let (across, rows) = (width.div_ceil(16), height.div_ceil(16));
        let end = if quirks.has_narrow_edges { (width, height) } else { (16 * across, 16 * rows) };
        Self { width, height, across, rows, end }
    }

    /// Samples from one line to the next.
    #[inline(always)]
    pub fn stride(&self, plane: usize) -> usize {
        size_in(plane) * self.across
    }
}

/// How large a macroblock is in a plane.
#[inline(always)]
pub fn size_in(plane: usize) -> usize {
    if plane == 0 { 16 } else { 8 }
}

/// How a macroblock was predicted, for B pictures that take their vectors from
/// it and for the vectors of its neighbours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Not coded at all.
    #[default]
    Skipped,
    /// Intra, or predicted with one vector.
    One,
    /// With one vector for each luma block.
    Four,
    /// Each field on its own, from the field with this parity.
    Fields([bool; 2]),
}

/// The vectors of a macroblock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Motion {
    pub mode: Mode,
    /// One for each luma block, in any mode: what its neighbours are coded
    /// against. With fields it is the mean of theirs.
    pub vectors: [Vector; 4],
    /// For the top and the bottom field, in lines of a field.
    pub fields: [Vector; 2],
}

impl Motion {
    pub fn one(vector: Vector) -> Self {
        Self { mode: Mode::One, vectors: [vector; 4], ..Self::default() }
    }

    /// `parities` are the fields that the two are predicted from.
    pub fn of_fields(fields: [Vector; 2], parities: [bool; 2]) -> Self {
        let sum = |part: usize| i32::from(fields[0][part]) + i32::from(fields[1][part]);
        // Lines of the picture are half as far apart as those of a field, so
        // for them the sum is the mean.
        let mean = [chroma_of(sum(0)) as i16, sum(1) as i16];
        Self { mode: Mode::Fields(parities), vectors: [mean; 4], fields }
    }
}

/// Some rows of macroblocks of one picture, all three planes.
#[derive(Debug)]
pub struct Band {
    pub planes: [Vec<u8>; 3],
    pub motion: Vec<Motion>,
}

impl Band {
    /// `rows` rows, all grey, or whatever was in `spare`.
    pub fn any(layout: &Layout, rows: usize, spare: Option<Band>) -> Self {
        let mut band = spare.unwrap_or(Band { planes: Default::default(), motion: Vec::new() });
        for (plane, samples) in band.planes.iter_mut().enumerate() {
            samples.resize(rows * size_in(plane) * layout.stride(plane), 128);
        }
        band.motion.resize(rows * layout.across, Motion::default());
        band
    }
}

/// One decoded picture.
#[derive(Debug, Clone)]
pub struct Stored {
    bands: Arc<Bands<Band>>,
    /// Rows of macroblocks in every band but the last.
    rows_per_band: usize,
    pub layout: Layout,
}

impl Stored {
    /// A picture, and what publishes its rows.
    pub fn new(
        layout: Layout,
        rows_per_band: usize,
        stash: &Arc<Stash<Band>>,
    ) -> (Self, BandWriter<Band>) {
        let rows = layout.rows;
        let rows_per_band = rows_per_band.clamp(1, rows);
        let rows_in = move |band: usize| (rows - band * rows_per_band).min(rows_per_band);
        let count = rows.div_ceil(rows_per_band);
        let (bands, writer) = Bands::new(count, Arc::clone(stash), move |band| {
            Band::any(&layout, rows_in(band), None)
        });
        (Self { bands, rows_per_band, layout }, writer)
    }

    pub fn rows_per_band(&self) -> usize {
        self.rows_per_band
    }

    /// How many rows the band at `index` has.
    pub fn rows_in(&self, index: usize) -> usize {
        (self.layout.rows - index * self.rows_per_band).min(self.rows_per_band)
    }

    /// The band that has a line of a plane, and the number of the line in it.
    #[inline(always)]
    fn band_of(&self, plane: usize, line: usize) -> (usize, usize) {
        if self.bands.len() == 1 {
            return (0, line);
        }
        let per_band = self.rows_per_band * size_in(plane);
        (line / per_band, line % per_band)
    }

    #[inline(always)]
    pub fn line(&self, plane: usize, line: usize) -> &[u8] {
        let (band, line) = self.band_of(plane, line);
        let stride = self.layout.stride(plane);
        &self.bands.wait(band).planes[plane][line * stride..][..stride]
    }

    /// The vectors of a row of macroblocks.
    pub fn motion(&self, row: usize) -> &[Motion] {
        let band = self.bands.wait(row / self.rows_per_band);
        let start = row % self.rows_per_band * self.layout.across;
        &band.motion[start..start + self.layout.across]
    }
}

/// The largest block that is ever read: 16 by 16, and one more each way for
/// places between samples.
pub const LARGEST: usize = 17;
/// Room for a block whose lines do not lie behind each other.
pub type Room = [u8; LARGEST * LARGEST];

/// Samples of a block, and how far it is from one line to the next.
pub type Block<'a> = (&'a [u8], usize);

/// Where a block is.
#[derive(Debug, Clone, Copy)]
pub enum Found {
    /// All of it in a band, from this sample on.
    Within { band: usize, start: usize },
    /// In several bands.
    Across,
    /// Partly or all outside of the picture.
    OverEdge,
}

/// The lines of a picture, or of one of its fields.
#[derive(Debug, Clone, Copy)]
pub struct Lines<'a> {
    picture: &'a Stored,
    /// The first line, and how far it is to the next.
    first: usize,
    step: usize,
}

impl<'a> Lines<'a> {
    pub fn all(picture: &'a Stored) -> Self {
        Self { picture, first: 0, step: 1 }
    }

    pub fn field(picture: &'a Stored, is_bottom: bool) -> Self {
        Self { picture, first: usize::from(is_bottom), step: 2 }
    }

    /// Where the picture ends for predictions, in lines of all of it.
    #[inline(always)]
    pub fn end(&self, plane: usize) -> (i32, i32) {
        let (width, height) = self.picture.layout.end;
        if plane == 0 {
            (width as i32, height as i32)
        } else {
            (width.div_ceil(2) as i32, height.div_ceil(2) as i32)
        }
    }

    #[inline(always)]
    pub fn line(&self, plane: usize, line: usize) -> &'a [u8] {
        self.picture.line(plane, self.first + line * self.step)
    }

    /// Finds a block of `size` (across, down) at `at`. The answer is the same for
    /// Cb and Cr.
    #[inline(always)]
    pub fn find(&self, plane: usize, (x, y): (i32, i32), size: (usize, usize)) -> Found {
        let (width, height) = size;
        let end = self.end(plane);
        let step = self.step as i32;
        let is_inside = x >= 0
            && y >= 0
            && x + width as i32 <= end.0
            && (y + height as i32 - 1) * step + (self.first as i32) < end.1;
        if !is_inside {
            return Found::OverEdge;
        }
        let first = self.first + y as usize * self.step;
        let (band, line) = self.picture.band_of(plane, first);
        let last = line + (height - 1) * self.step;
        if self.picture.bands.len() > 1 && last >= self.picture.rows_per_band * size_in(plane) {
            return Found::Across;
        }
        Found::Within { band, start: line * self.picture.layout.stride(plane) + x as usize }
    }

    /// The samples of a block that was found at `place`.
    #[inline(always)]
    pub fn block<'b>(
        &self,
        plane: usize,
        place: Found,
        at: (i32, i32),
        size: (usize, usize),
        room: &'b mut Room,
    ) -> Block<'b>
    where
        'a: 'b,
    {
        match place {
            Found::Within { band, start } => {
                let samples = &self.picture.bands.wait(band).planes[plane][start..];
                return (samples, self.picture.layout.stride(plane) * self.step);
            }
            Found::Across => {
                let (x, y) = (at.0 as usize, at.1 as usize);
                let lines = room.as_chunks_mut::<LARGEST>().0;
                for (line, out) in lines[..size.1].iter_mut().enumerate() {
                    let line = &self.line(plane, y + line)[x..];
                    match line.first_chunk::<LARGEST>() {
                        Some(samples) => *out = *samples,
                        None => out[..size.0].copy_from_slice(&line[..size.0]),
                    }
                }
            }
            Found::OverEdge => self.block_over_edge(plane, at, size, room),
        }
        (room, LARGEST)
    }

    #[cold]
    fn block_over_edge(
        &self,
        plane: usize,
        (x, y): (i32, i32),
        (width, height): (usize, usize),
        room: &mut Room,
    ) {
        let end = self.end(plane);
        let lines = room.as_chunks_mut::<LARGEST>().0;
        // How many samples lie to the left of the picture, and how many in it.
        let before = (-x).clamp(0, width as i32) as usize;
        let inside = (end.0 - x).clamp(0, width as i32) as usize - before;
        let start = x.clamp(0, end.0 - 1) as usize;
        for (dy, out) in lines.iter_mut().take(height).enumerate() {
            // The nearest line of the picture, whichever field that is in.
            let line = (y + dy as i32) * self.step as i32 + self.first as i32;
            let line = self.picture.line(plane, line.clamp(0, end.1 - 1) as usize);
            out[..before].fill(line[0]);
            out[before..before + inside].copy_from_slice(&line[start..start + inside]);
            out[before + inside..width].fill(line[end.0 as usize - 1]);
        }
    }
}
