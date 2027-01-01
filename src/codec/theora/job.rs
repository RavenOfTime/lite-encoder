//! Decoding one picture.
//!
//! Nothing that a picture says depends on the ones before it, only its samples
//! do. So several pictures can be decoded side by side, each on one thread, see
//! [`frame_threads`](crate::codec::frame_threads). Reading the tokens waits for
//! nobody, and then each row of superblocks needs a little more than the same row
//! of the pictures it is predicted from.

use std::sync::Arc;

use super::bits::Bits;
use super::dc;
use super::header::{Entry, FrameHeader, Headers, Weights};
use super::layout::{Blocks, Layout, Place, PlaneSize};
use super::loop_filter::filter_row;
use super::picture::{sized, Band, FrameWriter, Picture, Plane, Shown, ABOVE, ROW};
use super::predict::{chroma_vector, predict, Step};
use super::syntax::{Syntax, Vectors, GOLDEN, NOTHING, NOT_CODED, PREVIOUS};
use super::tokens::{dc_of, Cursor, Tokens};
use super::transform::{add, add_one, inverse};
use crate::avx2::{self, Kernel};
use crate::codec::frame_threads::{BandWriter, Stop};
use crate::Error;

/// What it takes to decode a picture.
pub struct PictureJob {
    /// The whole packet, or none to show the last picture once more.
    pub data: Arc<[u8]>,
    pub headers: Arc<Headers>,
    pub layout: Arc<Layout>,
    /// The last picture and the golden one. A key frame needs none.
    pub references: Option<[Arc<Picture>; 2]>,
    pub samples: [BandWriter<Band>; 3],
}

/// What a job works in, kept for the next one.
#[derive(Default)]
pub struct JobMemory {
    syntax: Syntax,
    tokens: Tokens,
    dc: [Blocks<i16>; 3],
    /// The first tokens of the blocks in one row of superblocks.
    firsts: Vec<Entry>,
}

impl PictureJob {
    /// Decodes the picture and publishes it band by band. Returns the planes as
    /// they are shown.
    pub fn run(self, memory: &mut JobMemory, stop: &Stop) -> Result<[Vec<u8>; 3], Error> {
        let PictureJob { data, headers, layout, references, samples } = self;
        let JobMemory { syntax, tokens, dc, firsts } = memory;
        let mut bits = Bits::new(&data);
        let header = FrameHeader::read(&mut bits)?;
        syntax.read(&mut bits, &header, &layout)?;
        stop.check()?;
        tokens.read(&mut bits, &headers.setup.codes, syntax.coded.each_ref().map(Vec::len))?;

        let mut output = FrameWriter::new(Shown::of(&headers.info));
        let mut levels = &syntax.levels[..];
        let mut planes = Vec::with_capacity(3);
        for (plane, (writer, dc)) in samples.into_iter().zip(dc).enumerate() {
            let own = levels.split_at_checked(syntax.coded[plane].len());
            let (own, rest) = own.unwrap_or_default();
            levels = rest;
            let size = layout.planes[plane];
            dc.resize(size);
            let weights = [false, true].map(|has_reference| {
                header.levels.map(|level| headers.setup.weights(has_reference, plane, level))
            });
            planes.push(PlaneJob {
                plane,
                size,
                sources: &syntax.sources[plane],
                coded: &syntax.coded[plane],
                rows: &syntax.rows[plane],
                levels: own,
                vectors: &syntax.vectors,
                columns: layout.columns,
                chroma_shifts: layout.chroma_shifts,
                weights,
                limit: headers.setup.limits[usize::from(header.levels[0])],
                references: references.as_ref().map(|pictures| pictures.each_ref().map(|picture| &picture[plane])),
                cursor: tokens.cursor(plane),
                dc,
                last_dc: [0; 3],
                window: sized(writer.spare(), size),
                writer,
            });
        }
        // Chroma follows luma closely, so that the next picture can do so, too.
        let rows = layout.planes[0].superblock_rows();
        let mut chroma_rows = 0..layout.planes[1].superblock_rows();
        for row in 0..rows {
            stop.check()?;
            planes[0].decode_row(row, firsts, &mut output);
            while !chroma_rows.is_empty() && (row + 1 == rows || (chroma_rows.start + 1) << layout.chroma_shifts.1 <= row + 1) {
                for plane in &mut planes[1..] {
                    plane.decode_row(chroma_rows.start, firsts, &mut output);
                }
                chroma_rows.start += 1;
            }
        }
        Ok(output.into_planes())
    }
}

/// One plane on its way, from below up.
struct PlaneJob<'a> {
    plane: usize,
    size: PlaneSize,
    sources: &'a Blocks<u8>,
    coded: &'a [Place],
    /// Where each row of superblocks starts in `coded`.
    rows: &'a [u32],
    /// Of the blocks in `coded`, if there are different ones.
    levels: &'a [u8],
    vectors: &'a [Vectors],
    /// How many macroblocks are in a row of `vectors`.
    columns: usize,
    chroma_shifts: (u32, u32),
    /// For blocks without and with a reference, for each level.
    weights: [[&'a Weights; 3]; 2],
    limit: u8,
    references: Option<[&'a Plane; 2]>,
    cursor: Cursor<'a>,
    dc: &'a mut Blocks<i16>,
    last_dc: dc::Last,
    /// The band of this row: the last lines of the row below it, then its own.
    window: Band,
    writer: BandWriter<Band>,
}

impl PlaneJob<'_> {
    /// Decodes a row of superblocks and publishes what is final then.
    fn decode_row(&mut self, row: usize, firsts: &mut Vec<Entry>, output: &mut FrameWriter) {
        let range = self.rows[row] as usize..self.rows[row + 1] as usize;
        let coded = &self.coded[range.clone()];
        let blocks_up = 4 * row..self.size.rows.min(4 * row + 4);
        firsts.clear();
        for &place in coded {
            let first = self.cursor.first();
            let at = self.dc.at_place(place);
            self.dc.values[at] = dc_of(first);
            firsts.push(first);
        }
        if coded.len() < blocks_up.len() * self.size.columns {
            self.copy_the_rest(row, blocks_up.clone());
        }
        for y in blocks_up {
            self.undo_dc_prediction(y);
        }
        avx2::run(CodedBlocks { row, coded, firsts, levels: self.levels.get(range).unwrap_or_default(), plane: self });
        self.filter(row);

        let width = self.size.width();
        let mut next = Band::new();
        if row + 1 < self.size.superblock_rows() {
            next = sized(self.writer.spare(), self.size);
            next[..ABOVE * width].copy_from_slice(&self.window[ROW * width..]);
        }
        let band = std::mem::replace(&mut self.window, next);
        output.copy(&band, self.plane, self.size, row);
        self.writer.publish(band);
    }

    /// Blocks that are not coded stay what they were.
    fn copy_the_rest(&mut self, row: usize, blocks_up: std::ops::Range<usize>) {
        let Some([previous, _]) = self.references else {
            return;
        };
        let width = self.size.width();
        for y in blocks_up {
            let first = self.sources.at(0, y);
            let sources = &self.sources.values[first..first + self.size.columns];
            let (from, _) = previous.lines_from(8 * y);
            let to = &mut self.window[(8 * y + ABOVE - ROW * row) * width..];
            let mut x = 0;
            for run in sources.chunk_by(|a, b| (*a == NOT_CODED) == (*b == NOT_CODED)) {
                let columns = 8 * x..8 * (x + run.len());
                x += run.len();
                if run[0] == NOT_CODED {
                    for line in 0..8 {
                        let columns = line * width + columns.start..line * width + columns.end;
                        to[columns.clone()].copy_from_slice(&from[columns]);
                    }
                }
            }
        }
    }

    fn undo_dc_prediction(&mut self, y: usize) {
        let first = self.sources.at(0, y);
        for at in first..first + self.size.columns {
            let source = self.sources.values[at];
            if source < NOT_CODED {
                let predicted = dc::predicted(self.dc, self.sources, at, source, &self.last_dc);
                let value = self.dc.values[at].wrapping_add(predicted);
                self.dc.values[at] = value;
                self.last_dc[usize::from(source)] = value;
            }
        }
    }

    /// Filters all rows of blocks that have the row above them, or that need none.
    fn filter(&mut self, row: usize) {
        if self.limit == 0 {
            return;
        }
        let is_last = row + 1 == self.size.superblock_rows();
        let end = if is_last { self.size.rows } else { 4 * row + 3 };
        let width = self.size.width();
        for y in (4 * row).saturating_sub(1)..end {
            let at = (8 * y + ABOVE - ROW * row) * width;
            avx2::run(FilterRow { samples: &mut self.window, stride: width, at, sources: self.sources, y, limit: self.limit });
        }
    }

    /// Where the block at `place` is predicted from.
    #[inline(always)]
    fn step(&self, place: Place) -> Step {
        let (x, y) = (usize::from(place.x), usize::from(place.y));
        if self.plane == 0 {
            let vectors = &self.vectors[y / 2 * self.columns + x / 2];
            return Step::new(vectors[y % 2 * 2 + x % 2], (1, 1));
        }
        let (across, down) = self.chroma_shifts;
        let (in_x, in_y) = (x & (1 >> across), y & (1 >> down));
        let vectors = &self.vectors[(y >> (1 - down)) * self.columns + (x >> (1 - across))];
        Step::new(chroma_vector(vectors, self.chroma_shifts, (in_x, in_y)), (1 + across, 1 + down))
    }
}

struct FilterRow<'a> {
    samples: &'a mut [u8],
    stride: usize,
    at: usize,
    sources: &'a Blocks<u8>,
    y: usize,
    limit: u8,
}

impl Kernel for FilterRow<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        filter_row(self.samples, self.stride, self.at, self.sources, self.y, self.limit);
    }
}

/// The coded blocks of a row of superblocks.
struct CodedBlocks<'a, 'b> {
    row: usize,
    coded: &'a [Place],
    firsts: &'a [Entry],
    levels: &'a [u8],
    plane: &'a mut PlaneJob<'b>,
}

impl Kernel for CodedBlocks<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let CodedBlocks { row, coded, firsts, levels, plane } = self;
        let width = plane.size.width();
        let mut values = [[0; 8]; 8];
        for (number, (&place, &first)) in coded.iter().zip(firsts).enumerate() {
            let at = plane.sources.at_place(place);
            let source = plane.sources.values[at];
            let (x, y) = (8 * usize::from(place.x), 8 * usize::from(place.y));
            let start = (y + ABOVE - ROW * row) * width + x;
            // A key frame has no vectors to ask for.
            let reference = match (source, plane.references) {
                (PREVIOUS, Some([from, _])) | (GOLDEN, Some([_, from])) => Some((from, plane.step(place))),
                _ => None,
            };
            let to = &mut plane.window[start..][..7 * width + 8];
            match reference {
                Some((from, step)) => predict(to, width, from, (x as i32, y as i32), step),
                None => (0..8).for_each(|line| to[line * width..][..8].fill(128)),
            }
            let level = levels.get(number).copied().unwrap_or(0);
            let weights = &plane.weights[usize::from(source != NOTHING)];
            let count = plane.cursor.rest(first, weights[usize::from(level)], values.as_flattened_mut().as_mut_array().expect("64 values"));
            let (dc, weight) = (plane.dc.values[at], weights[0][0]);
            if count < 2 {
                values[0][0] = 0;
                add_one(to, width, ((i32::from(dc) * i32::from(weight) + 15) >> 5) as i16);
                continue;
            }
            values[0][0] = dc.wrapping_mul(weight as i16);
            let differences = if count <= 10 { inverse::<4>(&values) } else { inverse::<8>(&values) };
            values = [[0; 8]; 8];
            add(to, width, &differences);
        }
    }
}
