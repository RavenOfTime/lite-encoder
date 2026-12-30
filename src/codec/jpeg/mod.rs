//! JPEG, from ITU-T T.81. How its samples become a picture is from T.871, the
//! JFIF format. Clauses named here without a specification are of T.81.
//!
//! [`decode`] reads a file into a [`JpegPicture`], which keeps the components
//! as they are stored, and [`encode`] writes one. [`JpegPicture::from_picture`]
//! and [`JpegPicture::to_video`] go between that and the pictures of videos,
//! whose samples mean something else. [`MjpegDecoder`] is for videos made of
//! JPEG files.

mod colour;
mod convert;
mod dct;
mod decode;
mod encode;
mod huffman;
mod markers;
mod mjpeg;
mod scans;
mod tables;
mod trellis;

pub use super::deflate::Effort;
pub use convert::{ChromaPlace, YuvKind};
pub use decode::decode;
pub use encode::{encode, JpegOptions, Quality};
pub use mjpeg::{split_pictures, MjpegDecoder};

pub(crate) use markers::orientation;

use crate::filter::{Picture, PixelFormat};
use crate::media::{Colour, PixelAspect, Rotation};
use crate::{Error, Result};

/// What the samples of a [`Picture`] from a JPEG file mean (T.871, clause 7):
/// the matrix of BT.601, and every value from 0 to 255 in use.
pub const COLOUR: Colour = Colour {
    primaries: Colour::UNSPECIFIED,
    transfer: Colour::UNSPECIFIED,
    matrix: 5,
    full_range: Some(true),
};

/// What the components of a picture stand for, in their order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colours {
    Gray,
    /// As T.871 defines it.
    YCbCr,
    Rgb,
    /// How much light each ink lets through: 255 is no ink. That is the wrong
    /// way round, but it is what Adobe's programs write, and so all others.
    Cmyk,
    /// The first three of `Cmyk` as 255 less the RGB of a YCbCr, and black as
    /// it is.
    Ycck,
}

/// The samples of one component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    /// Sampling factors, 1 to 4 (clause A.1.1). The component with the largest
    /// ones is as large as the picture.
    pub across: u8,
    pub down: u8,
    pub width: u32,
    pub height: u32,
    /// Samples from the start of a row to that of the next.
    pub stride: usize,
    pub samples: Vec<u8>,
}

/// A YUV or grey picture in 4:2:0 whose samples mean something else.
pub(crate) fn to_kind(picture: &Picture, from: YuvKind, to: YuvKind) -> Picture {
    let (width, height) = (picture.width, picture.height);
    let mut planes = convert::yuv(picture, from, to, (2, 2));
    let half = width.div_ceil(2) as usize;
    if planes.len() == 1 {
        planes.extend(vec![vec![128; half * height.div_ceil(2) as usize]; 2]);
    }
    let strides = vec![width as usize, half, half];
    Picture { format: PixelFormat::Yuv420p, width, height, planes, strides }
}

/// The planes of a 4:2:0 picture with chroma at the size of luma, where its
/// samples lie in the middle of those they belong to.
pub(crate) fn whole_planes(picture: &Picture) -> [Vec<u8>; 3] {
    let size = (picture.width as usize, picture.height as usize);
    [0, 1, 2].map(|i| {
        let is_luma = i == 0;
        let side = |side: u32| if is_luma { side } else { side.div_ceil(2) };
        let factor = if is_luma { 2 } else { 1 };
        let component = Component {
            across: factor,
            down: factor,
            width: side(picture.width),
            height: side(picture.height),
            stride: picture.strides[i],
            samples: picture.planes[i].clone(),
        };
        colour::enlarged(&component, (2, 2), size)
    })
}

/// A picture in the form that JPEG stores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JpegPicture {
    pub width: u32,
    pub height: u32,
    pub colours: Colours,
    pub components: Vec<Component>,
}

/// What a file says about its picture besides the samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JpegInfo {
    /// The orientation of Exif 2.32, clause 4.6.4, from 1 to 8. The picture
    /// has not been turned. 1 needs no turn, and is also what files without
    /// the tag have.
    pub orientation: u8,
    /// From the densities in the JFIF segment.
    pub pixel_aspect: Option<PixelAspect>,
    pub icc_profile: Option<Vec<u8>>,
}

impl Default for JpegInfo {
    fn default() -> Self {
        JpegInfo { orientation: 1, pixel_aspect: None, icc_profile: None }
    }
}

impl JpegInfo {
    /// How far to turn the picture before showing it. The even orientations up
    /// to 4 and the odd ones after it are mirrored too, which `Rotation`
    /// cannot say.
    pub fn rotation(&self) -> Rotation {
        match self.orientation {
            1 => Rotation::None,
            3 => Rotation::Half,
            6 => Rotation::Clockwise90,
            8 => Rotation::Clockwise270,
            _ => Rotation::Unsupported,
        }
    }
}

/// A decoded file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JpegImage {
    pub picture: JpegPicture,
    pub info: JpegInfo,
    /// What is wrong with the file, if a part of the picture is lost.
    pub broken: Option<String>,
}

/// How much chroma a file has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sampling {
    /// None.
    Gray,
    /// One sample for two by two pixels.
    S420,
    /// One for two pixels in a row.
    S422,
    /// One for each pixel.
    S444,
}

impl Sampling {
    /// Pixels to a chroma sample, across and down.
    fn span(self) -> (usize, usize) {
        match self {
            Sampling::S420 => (2, 2),
            Sampling::S422 => (2, 1),
            Sampling::Gray | Sampling::S444 => (1, 1),
        }
    }
}

impl JpegPicture {
    /// Turn a picture into what a JPEG file has. `kind` says what the samples
    /// of a YUV or grey one mean. Alpha is dropped, and a grey picture stays
    /// grey.
    pub fn from_picture(
        picture: &Picture,
        kind: YuvKind,
        sampling: Sampling,
    ) -> Result<JpegPicture> {
        picture.check()?;
        let span = sampling.span();
        let mut planes = match picture.format {
            PixelFormat::Rgb24 | PixelFormat::Rgba | PixelFormat::Bgra => {
                convert::from_rgb(picture, span)
            }
            _ => convert::yuv(picture, kind, YuvKind::JPEG, span),
        };
        if sampling == Sampling::Gray {
            planes.truncate(1);
        }
        let colours = if planes.len() == 1 { Colours::Gray } else { Colours::YCbCr };
        let components = planes.into_iter().enumerate().map(|(i, samples)| {
            let is_luma = i == 0 && colours == Colours::YCbCr;
            let (across, down) = if is_luma { span } else { (1, 1) };
            let (width, height) = if i == 0 {
                (picture.width, picture.height)
            } else {
                (picture.width.div_ceil(span.0 as u32), picture.height.div_ceil(span.1 as u32))
            };
            Component {
                across: across as u8,
                down: down as u8,
                width,
                height,
                stride: width as usize,
                samples,
            }
        });
        Ok(JpegPicture {
            width: picture.width,
            height: picture.height,
            colours,
            components: components.collect(),
        })
    }

    /// The picture as a 4:2:0 one of a video of this kind.
    pub fn to_video(&self, kind: YuvKind) -> Result<Picture> {
        let (width, height) = (self.width, self.height);
        let mut picture = self.clone().into_picture()?;
        if picture.format == PixelFormat::Rgb24 {
            let strides = vec![width as usize; 3];
            let planes = convert::from_rgb(&picture, (1, 1));
            picture = Picture { format: PixelFormat::Yuv444p, width, height, planes, strides };
        }
        Ok(to_kind(&picture, YuvKind::JPEG, kind))
    }

    /// The largest sampling factors, across and down.
    fn largest_factors(&self) -> (u8, u8) {
        let across = self.components.iter().map(|component| component.across).max();
        let down = self.components.iter().map(|component| component.down).max();
        (across.unwrap_or(1), down.unwrap_or(1))
    }

    /// The format of the filters that stores the same samples, if there is one.
    fn stored_format(&self) -> Option<PixelFormat> {
        let factors = |component: &Component| (component.across, component.down);
        match (self.colours, &self.components[..]) {
            (Colours::Gray, [_]) => Some(PixelFormat::Gray),
            (Colours::YCbCr, [luma, cb, cr]) if factors(cb) == factors(cr) => {
                let (across, down) = factors(cb);
                match (luma.across, luma.down) {
                    (x, y) if (x, y) == (across, down) => Some(PixelFormat::Yuv444p),
                    (x, y) if (x, y) == (2 * across, down) => Some(PixelFormat::Yuv422p),
                    (x, y) if (x, y) == (2 * across, 2 * down) => Some(PixelFormat::Yuv420p),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The picture for the filters. Its YUV has the matrix and range of
    /// [`COLOUR`], and each chroma sample lies in the middle of the luma
    /// samples it belongs to (T.871, clause 9).
    ///
    /// Grey, 4:2:0, 4:2:2 and 4:4:4 stay as they are. Other sampling becomes
    /// 4:4:4. RGB and CMYK become RGB.
    pub fn into_picture(self) -> Result<Picture> {
        self.check()?;
        let (width, height) = (self.width, self.height);
        if let Some(format) = self.stored_format() {
            let strides = self.components.iter().map(|component| component.stride).collect();
            let planes = self.components.into_iter().map(|component| component.samples).collect();
            return Ok(Picture { format, width, height, planes, strides });
        }
        if self.colours == Colours::YCbCr {
            return Ok(Picture {
                format: PixelFormat::Yuv444p,
                width,
                height,
                planes: self.full_planes(),
                strides: vec![width as usize; 3],
            });
        }
        self.to_rgb()
    }

    /// The picture in RGB, with chroma taken from the middle of its samples.
    pub fn to_rgb(&self) -> Result<Picture> {
        self.check()?;
        Ok(Picture {
            format: PixelFormat::Rgb24,
            width: self.width,
            height: self.height,
            planes: vec![colour::to_rgb(self.colours, &self.full_planes())],
            strides: vec![3 * self.width as usize],
        })
    }

    /// Every component at the size of the picture, without padding.
    fn full_planes(&self) -> Vec<Vec<u8>> {
        let largest = self.largest_factors();
        let size = (self.width as usize, self.height as usize);
        self.components.iter().map(|component| colour::enlarged(component, largest, size)).collect()
    }

    /// Refuse components that are not what the fields say.
    fn check(&self) -> Result<()> {
        markers::check_size(self.width as usize, self.height as usize).map_err(Error::Spec)?;
        let count = match self.colours {
            Colours::Gray => 1,
            Colours::YCbCr | Colours::Rgb => 3,
            Colours::Cmyk | Colours::Ycck => 4,
        };
        let (across, down) = self.largest_factors();
        let is_sound = |component: &Component| {
            let is_size = |own: u32, side: u32, factor: u8, largest: u8| {
                (1..=4).contains(&factor)
                    && own == (side * u32::from(factor)).div_ceil(largest.into())
            };
            let (width, height) = (component.width as usize, component.height as usize);
            is_size(component.width, self.width, component.across, across)
                && is_size(component.height, self.height, component.down, down)
                && component.stride >= width
                && component.samples.len() / component.stride >= height
        };
        if self.components.len() != count || !self.components.iter().all(is_sound) {
            return Err(Error::Spec("the components of the JPEG picture do not fit".into()));
        }
        Ok(())
    }
}
