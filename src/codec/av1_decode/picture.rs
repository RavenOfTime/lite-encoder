//! A picture that is decoded and filtered: what the slots, the pictures that
//! refer to it and the output share.
//!
//! Its samples are published in bands of whole rows, one for each row of
//! superblocks (see [`crate::codec::frame_threads`]). The filters of a row of
//! superblocks still change up to 8 luma rows above it, so every band ends 8
//! luma rows before its superblocks do, and the last one with the picture.
//! Everything else that later pictures use follows from the symbols alone and
//! is published at once, before the first band.

use std::ops::Range;
use std::sync::Arc;

use super::cdf::Cdfs;
use super::frame::Plane;
use super::grain;
use super::header::FrameHeader;
use super::motion_field::SavedMv;
use super::sample::{Depth, Sample};
use super::sequence::SequenceHeader;
use super::turns::Turns;
use super::{Av1Frame, Planes, MC_IDENTITY};
use crate::codec::frame_threads::{BandWriter, Bands};

/// Luma rows at the end of a row of superblocks that the filters of the next
/// one can change or have to see as they are now. Deblocking changes up to 6
/// of them, CDEF works on whole blocks of 8, and the stripes of loop
/// restoration end 8 rows early for the same reason (7.17).
pub const UNFINISHED: usize = 8;

/// The rows of one band in each plane.
pub type Band<S> = [Plane<S>; 3];

/// The bands of a picture, in the type that its samples are kept in.
pub enum Samples {
    Small(Arc<Bands<Band<u8>>>),
    Deep(Arc<Bands<Band<u16>>>),
}

/// The right to publish them.
pub enum SampleWriter {
    Small(BandWriter<Band<u8>>),
    Deep(BandWriter<Band<u16>>),
}

/// A type that the samples of a whole picture are kept in.
pub trait Stored: Sample {
    /// The bands of a picture whose samples are of this type.
    fn bands(samples: &Samples) -> &Bands<Band<Self>>;

    /// What a decoded picture is given as.
    fn planes(planes: [Vec<Self>; 3]) -> Planes;
}

/// Pictures of the other type are not used: a reference has the format of
/// its frame, which [`super::Reading`] sees to.
const OTHER_TYPE: &str = "samples have the type for their bit depth";

impl Stored for u8 {
    #[inline]
    fn bands(samples: &Samples) -> &Bands<Band<u8>> {
        match samples {
            Samples::Small(bands) => bands,
            Samples::Deep(_) => unreachable!("{OTHER_TYPE}"),
        }
    }

    fn planes(planes: [Vec<u8>; 3]) -> Planes {
        Planes::Eight(planes)
    }
}

impl Stored for u16 {
    #[inline]
    fn bands(samples: &Samples) -> &Bands<Band<u16>> {
        match samples {
            Samples::Deep(bands) => bands,
            Samples::Small(_) => unreachable!("{OTHER_TYPE}"),
        }
    }

    fn planes(planes: [Vec<u16>; 3]) -> Planes {
        Planes::Deep(planes)
    }
}

/// Everything that later pictures use of this one but its samples.
#[derive(Default)]
pub struct Parsed {
    pub cdfs: Box<Cdfs>,
    /// `SavedSegmentIds`, empty when they are all 0.
    pub segment_ids: Vec<u8>,
    /// `SavedMvs` and `SavedRefFrames`.
    pub saved_mvs: Vec<SavedMv>,
}

/// The size of a plane and of its buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Shape {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

/// The size of a picture's planes and how their rows are divided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub shapes: [Shape; 3],
    /// `NumPlanes`.
    pub plane_count: usize,
    sub: (usize, usize),
    /// Of the luma rows in a superblock.
    sb_log2: usize,
    /// Rows of superblocks.
    pub count: usize,
}

impl Layout {
    /// The layout of a picture as it is coded, or with `upscaled` after
    /// super-resolution. Both are the same without it.
    pub fn new(seq: &SequenceHeader, header: &FrameHeader, upscaled: bool) -> Layout {
        let size = &header.size;
        let sub = (usize::from(seq.subsampling_x), usize::from(seq.subsampling_y));
        let sb_log2 = if seq.use_128x128_superblock { 7 } else { 6 };
        let (width, blocks) = if upscaled && size.uses_superres() {
            (size.upscaled_width as usize, size.upscaled_width as usize)
        } else {
            (size.width as usize, size.mi_cols as usize * 4)
        };
        // Whole superblocks of the larger size, so that a block at the edge of
        // the picture can be written like any other.
        let mut stride = blocks.next_multiple_of(128);
        if stride.is_multiple_of(1024) {
            // The samples of a column would share a few cache lines.
            stride += 64;
        }
        let plane_count = seq.planes();
        let shapes = std::array::from_fn(|plane| {
            let (sx, sy) = if plane == 0 { (0, 0) } else { sub };
            if plane >= plane_count {
                return Shape::default();
            }
            Shape {
                width: width.div_ceil(1 << sx),
                height: (size.height as usize).div_ceil(1 << sy),
                stride: stride >> sx,
            }
        });
        let count = (size.mi_rows as usize * 4).div_ceil(1 << sb_log2);
        Layout { shapes, plane_count, sub, sb_log2, count }
    }

    /// The subsampling shifts of a plane.
    #[inline]
    pub fn subsampling(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            self.sub
        }
    }

    /// Luma rows of a superblock.
    pub fn sb_size(&self) -> usize {
        1 << self.sb_log2
    }

    /// The first row of a row of superblocks in a plane.
    pub fn sb_start(&self, plane: usize, row: usize) -> usize {
        (row << self.sb_log2) >> self.subsampling(plane).1
    }

    /// The first row of a band. Those of the superblocks start
    /// [`UNFINISHED`] luma rows later, but for the first band.
    fn start(&self, plane: usize, band: usize) -> usize {
        (band << self.sb_log2).saturating_sub(UNFINISHED) >> self.subsampling(plane).1
    }

    /// The rows of a plane that a band holds for others.
    pub fn rows(&self, plane: usize, band: usize) -> Range<usize> {
        let end = if band + 1 == self.count {
            self.shapes[plane].height
        } else {
            self.start(plane, band + 1)
        };
        self.start(plane, band)..end
    }

    /// The band that holds row `y`.
    #[inline]
    pub fn band_of(&self, plane: usize, y: usize) -> usize {
        let sub_y = self.subsampling(plane).1;
        ((y + (UNFINISHED >> sub_y)) >> (self.sb_log2 - sub_y)).min(self.count - 1)
    }

    /// Makes room for the rows of a band and those after it up to the end of
    /// its superblocks. The buffers keep what they held: all of it is written
    /// before it is read.
    pub fn prepare<S: Sample>(&self, planes: &mut Band<S>, band: usize) {
        for (i, plane) in planes.iter_mut().enumerate() {
            let Shape { width, height, stride } = self.shapes[i];
            let rows = (self.sb_size() + UNFINISHED) >> self.subsampling(i).1;
            if plane.data.is_empty() {
                // Memory that is new has only zeros, and nobody writes them.
                plane.data = vec![S::default(); stride * rows];
            }
            plane.data.resize(stride * rows, S::default());
            plane.top = self.start(i, band);
            (plane.stride, plane.width, plane.height) = (stride, width, height);
        }
    }

    /// The band of a picture whose decoding went wrong.
    pub fn blank<S: Sample>(&self, band: usize) -> Band<S> {
        let mut planes = Band::default();
        self.prepare(&mut planes, band);
        planes
    }
}

/// A frame that is decoded and filtered, before film grain, or that will be.
pub struct Picture {
    pub seq: Arc<SequenceHeader>,
    pub header: Arc<FrameHeader>,
    pub layout: Layout,
    pub samples: Samples,
    /// One entry.
    pub parsed: Arc<Bands<Parsed>>,
    /// Those of the threads that may have to wait for this picture.
    pub turns: Arc<Turns>,
}

impl Picture {
    /// Waits for what the symbols of the picture say.
    pub fn parsed(&self) -> &Parsed {
        self.parsed.get(0).unwrap_or_else(|| self.turns.pause(|| self.parsed.wait(0)))
    }

    /// The band at `index`, waiting for it if it is not there yet.
    #[inline]
    pub fn band<S: Stored>(&self, index: usize) -> &Band<S> {
        let bands = S::bands(&self.samples);
        match bands.get(index) {
            Some(band) => band,
            None => self.turns.pause(|| bands.wait(index)),
        }
    }

    /// Whether a frame has as many 4x4 blocks each way as this one.
    pub fn has_size_of(&self, header: &FrameHeader) -> bool {
        let (own, other) = (&self.header.size, &header.size);
        (own.mi_cols, own.mi_rows) == (other.mi_cols, other.mi_rows)
    }

    /// Whether the samples are of the kind `seq` says.
    pub fn has_format_of(&self, seq: &SequenceHeader) -> bool {
        let own = &self.seq;
        (own.bit_depth, own.format()) == (seq.bit_depth, seq.format())
    }

    /// The output process (7.18): a copy, with film grain.
    pub fn output(&self, film_grain: bool) -> Av1Frame {
        match self.samples {
            Samples::Small(_) => self.output_as::<u8>(film_grain),
            Samples::Deep(_) => self.output_as::<u16>(film_grain),
        }
    }

    fn output_as<S: Stored>(&self, film_grain: bool) -> Av1Frame {
        let mut output = Output::<S>::new(&self.layout);
        for band in 0..self.layout.count {
            output.add(&self.layout, band, self.band(band));
        }
        output.finish(&self.seq, &self.header, film_grain)
    }
}

/// The copy of a picture for the output, which grows band by band.
pub struct Output<S> {
    planes: [Vec<S>; 3],
    strides: [usize; 3],
}

impl<S: Stored> Output<S> {
    pub fn new(layout: &Layout) -> Self {
        Output {
            planes: layout.shapes.map(|shape| Vec::with_capacity(shape.width * shape.height)),
            strides: layout.shapes.map(|shape| shape.width),
        }
    }

    /// Adds the next band.
    pub fn add(&mut self, layout: &Layout, band: usize, planes: &Band<S>) {
        for (i, plane) in planes.iter().enumerate().take(layout.plane_count) {
            for y in layout.rows(i, band) {
                self.planes[i].extend_from_slice(&plane.row(y)[..self.strides[i]]);
            }
        }
    }

    pub fn finish(
        self,
        seq: &SequenceHeader,
        header: &FrameHeader,
        film_grain: bool,
    ) -> Av1Frame {
        let Output { mut planes, strides } = self;
        let size = &header.size;
        if let Some(params) = header.film_grain.as_ref().filter(|_| film_grain) {
            let target = grain::Target {
                planes: &mut planes,
                strides,
                plane_count: seq.planes(),
                width: size.upscaled_width as usize,
                height: size.height as usize,
                sub_x: usize::from(seq.subsampling_x),
                sub_y: usize::from(seq.subsampling_y),
                depth: Depth::new(seq.bit_depth),
                is_identity: seq.colour.matrix == MC_IDENTITY,
            };
            grain::add_grain(target, params);
        }
        Av1Frame {
            width: size.upscaled_width,
            height: size.height,
            bit_depth: seq.bit_depth,
            format: seq.format(),
            colour: seq.colour,
            planes: S::planes(planes),
            strides,
            // The decoder knows the unit that shows the picture.
            pts: Default::default(),
        }
    }
}
