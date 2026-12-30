//! What the samples of a picture are, and what decoding has to know of that.
//!
//! Nearly all H.264 video has 8 bits a sample and 4:2:0 chroma, and the
//! decoder is made for it: its tables, its order of coefficients and its
//! filters all count on 8 bits and on two small chroma planes. That format is
//! [`Common`]. The professional profiles have up to 14 bits, 4:2:2 or 4:4:4
//! chroma, no chroma at all, and macroblocks without any loss. For all of those
//! there is a second set of the parts that touch samples, [`super::wide`],
//! which takes whatever format there is, and is slower for it.
//!
//! Everything else exists once: headers, reference lists, motion, neighbours,
//! the order of macroblocks and the threads. Where that has to touch samples it
//! goes through two traits. [`Format`] says how large things are, and
//! [`Canvas`](super::picture_decode::Canvas) reads, reconstructs and filters
//! macroblocks. Both are resolved when the decoder is compiled, so the common
//! format pays nothing for the others.

use super::picture::PictureWriter;

/// The chroma planes of a picture, in the order of `chroma_format_idc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chroma {
    /// None: grey video.
    Absent,
    /// Half as wide and half as high as luma, 4:2:0.
    Quarter,
    /// Half as wide and just as high, 4:2:2.
    Half,
    /// The size of luma, 4:4:4.
    Full,
}

/// What a sequence parameter set says about samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleFormat {
    pub chroma: Chroma,
    /// How many bits a sample of luma and one of chroma have, 8 to 14.
    pub depths: [u8; 2],
    /// Whether macroblocks with the finest quantiser are coded without a
    /// transform and lose nothing, `qpprime_y_zero_transform_bypass_flag`.
    pub lossless: bool,
    /// Whether the three planes of a 4:4:4 picture are coded like three grey
    /// pictures, `separate_colour_plane_flag`.
    pub separate: bool,
    /// Whether the planes are green, blue and red.
    pub rgb: bool,
}

impl SampleFormat {
    pub const COMMON: Self = Self {
        chroma: Chroma::Quarter,
        depths: [8; 2],
        lossless: false,
        separate: false,
        rgb: false,
    };

    /// Whether [`Common`] is right for it.
    pub fn is_common(self) -> bool {
        Self { rgb: false, ..self } == Self::COMMON
    }

    /// `QpBdOffsetY`: how far below 0 the luma quantiser goes. The decoder
    /// counts quantisers from there on, so that none is negative.
    pub fn qp_offset(self) -> u8 {
        6 * (self.depths[0] - 8)
    }

    /// How many columns and lines a macroblock has in each plane.
    pub fn mb_sizes(self) -> [(usize, usize); 3] {
        let chroma = match self.chroma {
            Chroma::Absent => (0, 0),
            Chroma::Quarter => (8, 8),
            Chroma::Half => (8, 16),
            Chroma::Full => (16, 16),
        };
        [(16, 16), chroma, chroma]
    }

    /// How many luma columns and lines one step of the cropping stands for,
    /// `CropUnitX` and `CropUnitY` in a sequence without fields.
    pub fn crop_units(self) -> (usize, usize) {
        match self.chroma {
            Chroma::Quarter => (2, 2),
            Chroma::Half => (2, 1),
            Chroma::Absent | Chroma::Full => (1, 1),
        }
    }

    /// The usual name, such as `yuv422p10le`. Where luma and chroma differ in
    /// depth it has the greater one.
    pub fn name(self) -> String {
        let name = match self.chroma {
            Chroma::Absent => "gray",
            Chroma::Quarter => "yuv420p",
            Chroma::Half => "yuv422p",
            Chroma::Full if self.rgb => "gbrp",
            Chroma::Full => "yuv444p",
        };
        match self.depths[0].max(self.depths[1]) {
            8 => name.into(),
            bits => format!("{name}{bits}le"),
        }
    }

    /// Mid-grey in a plane.
    pub fn grey(self, plane: usize) -> u16 {
        1 << (self.depths[usize::from(plane > 0)] - 1)
    }
}

/// The size of things in pictures of a format.
pub trait Format: Copy + std::fmt::Debug {
    type Sample: Copy + std::fmt::Debug + Send + Sync;

    /// How many columns and lines a macroblock has in each plane, 0 in one that
    /// is not there.
    fn mb_sizes(self) -> [(usize, usize); 3];

    /// The last lines of a macroblock row that filtering the next one can
    /// still change, in progressive video.
    fn unsettled(self) -> [usize; 3];

    /// Mid-grey in a plane.
    fn grey(self, plane: usize) -> Self::Sample;

    /// Appends whole lines to a plane of a reference picture.
    fn publish(self, writer: &mut PictureWriter, plane: usize, lines: &[Self::Sample]);
}

/// 8 bits and 4:2:0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Common;

impl Format for Common {
    type Sample = u8;

    #[inline(always)]
    fn mb_sizes(self) -> [(usize, usize); 3] {
        [(16, 16), (8, 8), (8, 8)]
    }

    #[inline(always)]
    fn unsettled(self) -> [usize; 3] {
        [3, 1, 1]
    }

    #[inline(always)]
    fn grey(self, _plane: usize) -> u8 {
        128
    }

    #[inline(always)]
    fn publish(self, writer: &mut PictureWriter, plane: usize, lines: &[u8]) {
        writer.lines(plane, lines);
    }
}
