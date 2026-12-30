//! From slices to the rows of a picture.
//!
//! A picture is decoded in bands of whole rows of macroblocks, side by side. The
//! samples of a row first have 16 bits ([`transform`](super::transform)) and all
//! of their chroma; from there they are rounded once to what was asked for.

use std::sync::Arc;

use bytes::Bytes;

use super::codes::read_coefficients;
use super::header::{slice_in_row, FrameHeader, Scan, Slice, Slices};
use super::transform::{scan, Block, Inverse, Limits, Weights};
use crate::avx2;
use crate::codec::ffv1::planar::{merged, straight, Sample};
use crate::codec::ffv1::Form;
use crate::codec::frame_threads::{BandWriter, Bands};
use crate::Error;

/// Luma and chroma blocks of the largest slice.
const MOST_BLOCKS: usize = 32;

/// What decides how a decoded picture is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub width: usize,
    pub height: usize,
    pub is_444: bool,
    pub is_progressive: bool,
    pub form: Form,
}

impl Shape {
    pub fn new(header: &FrameHeader, form: Form) -> Shape {
        Shape {
            width: header.width as usize,
            height: header.height as usize,
            is_444: header.is_444,
            is_progressive: header.scan == Scan::Progressive,
            form,
        }
    }

    /// Bits of a sample of the stream, as far as anyone counts them: the
    /// transform has no number of its own.
    pub fn bits(&self) -> u32 {
        if self.is_444 { 12 } else { 10 }
    }

    fn mbs_per_row(&self) -> usize {
        self.width.div_ceil(16)
    }

    /// Lines of the frame that a row of macroblocks stands for, in both fields.
    fn row_height(&self) -> usize {
        if self.is_progressive { 16 } else { 32 }
    }

    /// Rows of macroblocks of the higher one of the pictures.
    pub fn rows(&self) -> usize {
        self.height.div_ceil(self.row_height())
    }

    /// Width and height of a plane of the output for `lines` lines of the frame.
    pub fn plane_size(&self, plane: usize, lines: usize) -> (usize, usize) {
        if plane == 0 {
            return (self.width, lines);
        }
        let width = if self.form == Form::Whole && self.is_444 { self.width } else { self.width.div_ceil(2) };
        (width, if self.form == Form::Whole { lines } else { lines.div_ceil(2) })
    }

    fn chroma_shift(&self) -> usize {
        usize::from(!self.is_444)
    }
}

/// Some rows of the finished picture. Only one kind of planes is used.
#[derive(Debug, Default)]
pub struct Band {
    pub eight: [Vec<u8>; 3],
    pub deep: [Vec<u16>; 3],
    pub concealed: u32,
}

/// Which planes of a band have samples of this kind.
pub trait Kind: Sample {
    fn planes(band: &Band) -> &[Vec<Self>; 3];
    fn planes_mut(band: &mut Band) -> &mut [Vec<Self>; 3];
}

impl Kind for u8 {
    fn planes(band: &Band) -> &[Vec<u8>; 3] {
        &band.eight
    }

    fn planes_mut(band: &mut Band) -> &mut [Vec<u8>; 3] {
        &mut band.eight
    }
}

impl Kind for u16 {
    fn planes(band: &Band) -> &[Vec<u16>; 3] {
        &band.deep
    }

    fn planes_mut(band: &mut Band) -> &mut [Vec<u16>; 3] {
        &mut band.deep
    }
}

/// The picture before, whose content stays where a slice is damaged.
pub type Before = Option<(Shape, Arc<Vec<Arc<Bands<Band>>>>)>;

/// What all bands of a picture need.
#[derive(Debug)]
pub struct Coded {
    pub data: Bytes,
    pub header: FrameHeader,
    pub shape: Shape,
    /// One, or that of each field, in the order of the file.
    pub pictures: Vec<Slices>,
}

impl Coded {
    /// Reads the headers. Only what makes the whole picture useless is an error.
    pub fn read(data: &Bytes, form: Form) -> Result<Coded, Error> {
        let (header, mut at) = FrameHeader::read(data)?;
        let shape = Shape::new(&header, form);
        let (sizes, count) = header.pictures();
        let mut pictures = Vec::with_capacity(count);
        for &(height, _) in &sizes[..count] {
            let size = (shape.mbs_per_row(), height.div_ceil(16) as usize);
            let (slices, end) = Slices::read(data, at, size)?;
            pictures.push(slices);
            at = end;
        }
        Ok(Coded { data: data.clone(), header, shape, pictures })
    }

    fn slice(&self, picture: usize, row: usize, index: usize) -> Option<Slice<'_>> {
        let slices = &self.pictures[picture];
        let at = row * slices.per_row + index;
        let data = self.data.get(slices.starts[at]..slices.starts[at + 1])?;
        Slice::read(data, self.header.alpha_bits != 0)
    }
}

/// A job: decodes rows of macroblocks from `first` on.
pub struct BandJob {
    pub coded: Arc<Coded>,
    pub first: usize,
    pub count: usize,
    /// Which band this is.
    pub index: usize,
    pub before: Before,
}

/// The samples of a row of macroblocks in full precision, of both fields.
struct Strip {
    planes: [Vec<u16>; 3],
    strides: [usize; 3],
}

impl BandJob {
    pub fn run(self, mut writer: BandWriter<Band>) {
        let mut band = writer.spare().unwrap_or_default();
        band.concealed = 0;
        if self.coded.shape.form == Form::Eight {
            self.decode::<u8>(&mut band);
        } else {
            self.decode::<u16>(&mut band);
        }
        writer.publish(band);
    }

    fn decode<S: Kind>(&self, band: &mut Band) {
        let shape = &self.coded.shape;
        let top = self.first * shape.row_height();
        let lines = (shape.height - top).min(self.count * shape.row_height());
        for (plane, out) in S::planes_mut(band).iter_mut().enumerate() {
            let (width, height) = shape.plane_size(plane, lines);
            // Every sample is written below.
            out.resize(width * height, S::default());
        }
        let stride = 16 * shape.mbs_per_row();
        let strides = [stride, stride >> shape.chroma_shift(), stride >> shape.chroma_shift()];
        let mut strip = Strip { planes: strides.map(|stride| vec![0; stride * shape.row_height()]), strides };
        let mut blocks = vec![[0; 64]; MOST_BLOCKS];
        let mut damaged = Vec::new();
        for row in self.first..self.first + self.count {
            let line = (row - self.first) * shape.row_height();
            damaged.clear();
            self.read_row(row, &mut blocks, &mut strip, &mut damaged);
            self.write_row(&strip, line, lines, S::planes_mut(band));
            for &(first_mb, count) in &damaged {
                band.concealed += count as u32;
                self.keep_what_was_there::<S>(first_mb * 16..(first_mb + count) * 16, line, lines, band);
            }
        }
    }

    /// Decodes a row of macroblocks, of both pictures if there are two. Damaged
    /// slices are only named, by their first macroblock and their size.
    fn read_row(
        &self,
        row: usize,
        blocks: &mut [Block],
        strip: &mut Strip,
        damaged: &mut Vec<(usize, usize)>,
    ) {
        let Coded { header, shape, pictures, .. } = &*self.coded;
        let (sizes, _) = header.pictures();
        let mbs = shape.mbs_per_row();
        for (i, slices) in pictures.iter().enumerate() {
            let (height, first_line) = sizes[i];
            if row >= height.div_ceil(16) as usize {
                continue;
            }
            let mut weights: Option<(u32, [Weights; 2])> = None;
            for index in 0..slices.per_row {
                let (first_mb, log2_mbs) = slice_in_row(mbs, slices.log2_size, index);
                let decoded = self.coded.slice(i, row, index).and_then(|slice| {
                    if weights.as_ref().is_none_or(|(scale, _)| *scale != slice.scale) {
                        let new = [&header.luma, &header.chroma].map(|m| Weights::new(m, slice.scale));
                        weights = Some((slice.scale, new));
                    }
                    let (_, weights) = weights.as_ref()?;
                    let first_line = first_line as usize;
                    read_slice(&slice, shape, weights, (first_mb, log2_mbs, first_line), blocks, strip)
                });
                if decoded.is_none() {
                    damaged.push((first_mb, 1 << log2_mbs));
                }
            }
        }
    }

    /// Rounds the strip, which begins `line` lines below the top of the band, to
    /// what was asked for.
    fn write_row<S: Sample>(&self, strip: &Strip, line: usize, lines: usize, out: &mut [Vec<S>; 3]) {
        let shape = &self.coded.shape;
        let wanted = if shape.form == Form::Eight { 8 } else { shape.bits() };
        let count = (lines - line).min(shape.row_height());
        let top = self.first * shape.row_height() + line;
        for (plane, out) in out.iter_mut().enumerate() {
            let (width, _) = shape.plane_size(plane, lines);
            let row = |y: usize| {
                let width = if plane == 0 { shape.width } else { shape.width.div_ceil(1 << shape.chroma_shift()) };
                &strip.planes[plane][y * strip.strides[plane]..][..width]
            };
            if plane == 0 || shape.form == Form::Whole {
                let out = out[line * width..].chunks_exact_mut(width);
                out.take(count).enumerate().for_each(|(y, out)| straight(out, row(y), 16, wanted, top + y));
            } else {
                let out = out[line / 2 * width..].chunks_exact_mut(width);
                out.take(count.div_ceil(2)).enumerate().for_each(|(y, out)| {
                    let rows = [row(2 * y), row((2 * y + 1).min(count - 1))];
                    merged(out, rows, shape.is_444, (16, wanted), top / 2 + y);
                });
            }
        }
    }

    /// Some columns of a row of macroblocks get what the picture before had, or
    /// grey if there is none like this one.
    fn keep_what_was_there<S: Kind>(
        &self,
        columns: std::ops::Range<usize>,
        line: usize,
        lines: usize,
        band: &mut Band,
    ) {
        let shape = &self.coded.shape;
        let before = self.before.as_ref().filter(|(other, _)| other == shape);
        let before = before.and_then(|(_, bands)| bands.get(self.index)).map(|cell| cell.wait(0));
        let grey = S::from_u16(if shape.form == Form::Eight { 128 } else { 1 << (shape.bits() - 1) });
        let count = (lines - line).min(shape.row_height());
        for (plane, out) in S::planes_mut(band).iter_mut().enumerate() {
            let (width, _) = shape.plane_size(plane, lines);
            // Chroma may have half the columns and half the lines.
            let halves = usize::from(width < shape.width);
            let columns = columns.start >> halves..(columns.end >> halves).min(width);
            let rows = if plane == 0 || shape.form == Form::Whole {
                line..line + count
            } else {
                line / 2..line / 2 + count.div_ceil(2)
            };
            for y in rows {
                let span = y * width + columns.start..y * width + columns.end;
                match before.map(|before| &S::planes(before)[plane]).and_then(|plane| plane.get(span.clone())) {
                    Some(old) => out[span].copy_from_slice(old),
                    None => out[span].fill(grey),
                }
            }
        }
    }
}

/// Decodes a slice to its place in the strip: its first macroblock, how many it
/// has as a power of two, and the first line of its picture. `None` if it is
/// damaged.
fn read_slice(
    slice: &Slice,
    shape: &Shape,
    weights: &[Weights; 2],
    (first_mb, log2_mbs, first_line): (usize, u32, usize),
    blocks: &mut [Block],
    strip: &mut Strip,
) -> Option<()> {
    let places = scan(shape.is_progressive);
    // The lines of a field are every other one of the frame.
    let step = if shape.is_progressive { 1 } else { 2 };
    for (plane, &data) in slice.planes.iter().enumerate() {
        let is_narrow = plane > 0 && !shape.is_444;
        let log2_blocks = log2_mbs + if is_narrow { 1 } else { 2 };
        let blocks = &mut blocks[..1 << log2_blocks];
        blocks.as_flattened_mut().fill(0);
        read_coefficients(data, log2_blocks, places, blocks)?;

        let stride = strip.strides[plane];
        let left = first_mb * if is_narrow { 8 } else { 16 };
        let starts: [usize; MOST_BLOCKS] = std::array::from_fn(|i| {
            let (x, y) = match (is_narrow, plane) {
                (true, _) => (i / 2, i % 2),
                (false, 0) => (i / 4 * 2 + i % 2, i / 2 % 2),
                // Down first in 4:4:4 chroma.
                (false, _) => (i / 4 * 2 + i / 2 % 2, i % 2),
            };
            (first_line + step * 8 * y) * stride + left + 8 * x
        });
        avx2::run(Inverse {
            blocks,
            weights: &weights[usize::from(plane > 0)],
            out: &mut strip.planes[plane],
            stride: step * stride,
            starts: &starts[..1 << log2_blocks],
            limits: Limits::new(shape.bits()),
        });
    }
    Some(())
}
