//! PNG in both directions, still and animated, from the W3C's Portable
//! Network Graphics Specification, third edition. Clauses named here are of
//! that text.
//!
//! [`decode`] gives the still picture of a file, and [`PngReader`] the
//! pictures of an animated one. [`encode`] and [`AnimationWriter`] go the
//! other way.

mod animation;
mod chunks;
mod decode;
mod encode;
mod filters;

pub use animation::AnimationFrame;
pub use decode::{decode, PngImage, PngReader};
pub use encode::{encode, AnimationWriter};

pub use super::deflate::Effort;

use crate::filter::{Picture, PixelFormat, MAX_SIDE};
use crate::media::{Colour, PixelAspect};
use crate::{Error, Result};

/// The first eight bytes of every PNG file (clause 5.2).
pub const SIGNATURE: [u8; 8] = *b"\x89PNG\r\n\x1A\n";

/// The channels of a [`PngPicture`], in the order they are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Gray,
    GrayAlpha,
    Rgb,
    Rgba,
}

impl Layout {
    pub fn channels(self) -> usize {
        match self {
            Layout::Gray => 1,
            Layout::GrayAlpha => 2,
            Layout::Rgb => 3,
            Layout::Rgba => 4,
        }
    }
}

/// A picture as PNG has it: any [`Layout`], in 8 or 16 bits.
///
/// Files with fewer bits are widened to 8 bits, and colours from a palette
/// are looked up. A colour that a file marks as transparent gets alpha 0, and
/// all others the largest alpha.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PngPicture {
    pub width: u32,
    pub height: u32,
    pub layout: Layout,
    /// Bits of a sample, 8 or 16.
    pub depth: u8,
    /// The rows from the top, without padding. 16-bit samples have their low
    /// byte first, as everywhere in this crate.
    pub samples: Vec<u8>,
}

impl PngPicture {
    /// Bytes of one pixel.
    fn pixel_size(&self) -> usize {
        self.layout.channels() * usize::from(self.depth / 8)
    }

    fn row_size(&self) -> usize {
        self.width as usize * self.pixel_size()
    }

    /// Refuse sizes and depths that no picture has.
    fn check(&self) -> Result<()> {
        check_size(self.width, self.height).map_err(Error::Spec)?;
        if self.depth != 8 && self.depth != 16 {
            return Err(Error::Spec(format!("a PNG sample has 8 or 16 bits, not {}", self.depth)));
        }
        let needed = self.row_size() * self.height as usize;
        if self.samples.len() != needed {
            return Err(Error::Spec(format!(
                "a {}x{} picture takes {needed} bytes, not {}",
                self.width,
                self.height,
                self.samples.len()
            )));
        }
        Ok(())
    }

    /// The picture for the filters, which know 8-bit grey, RGB and RGBA. 16-bit
    /// samples are rounded to the nearest 8-bit ones, and grey with alpha
    /// becomes RGBA.
    pub fn into_picture(self) -> Result<Picture> {
        self.check()?;
        let mut samples = self.samples;
        if self.depth == 16 {
            let (pairs, _) = samples.as_chunks::<2>();
            samples = pairs.iter().map(|&pair| narrowed(u16::from_le_bytes(pair))).collect();
        }
        let format = match self.layout {
            Layout::Gray => PixelFormat::Gray,
            Layout::Rgb => PixelFormat::Rgb24,
            Layout::GrayAlpha | Layout::Rgba => PixelFormat::Rgba,
        };
        if self.layout == Layout::GrayAlpha {
            let (pairs, _) = samples.as_chunks::<2>();
            samples = pairs.iter().flat_map(|&[gray, alpha]| [gray, gray, gray, alpha]).collect();
        }
        Ok(Picture {
            format,
            width: self.width,
            height: self.height,
            strides: vec![self.width as usize * format.plane_size(0, 1, 1).0],
            planes: vec![samples],
        })
    }
}

/// Clause 13.12: the nearest value in 8 bits.
fn narrowed(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_767) / 65_535) as u8
}

impl TryFrom<Picture> for PngPicture {
    type Error = Error;

    /// A grey, RGB, RGBA or BGRA picture. Grey is taken as full range, which
    /// is all that PNG knows. YUV has to be converted first.
    fn try_from(mut picture: Picture) -> Result<PngPicture> {
        let layout = match picture.format {
            PixelFormat::Gray => Layout::Gray,
            PixelFormat::Rgb24 => Layout::Rgb,
            PixelFormat::Rgba | PixelFormat::Bgra => Layout::Rgba,
            other => return Err(Error::Spec(format!("PNG cannot hold {}", other.name()))),
        };
        let (width, height) = (picture.width, picture.height);
        let row = width as usize * layout.channels();
        let is_packed = picture.strides == [row]
            && matches!(&picture.planes[..], [plane] if plane.len() == row * height as usize);
        let mut samples = if is_packed {
            std::mem::take(&mut picture.planes[0])
        } else {
            picture.to_raw()?
        };
        if picture.format == PixelFormat::Bgra {
            for pixel in samples.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
            }
        }
        let picture = PngPicture { width, height, layout, depth: 8, samples };
        picture.check()?;
        Ok(picture)
    }
}

/// What a file says about its picture besides the samples (clauses 11.3.2 and
/// 11.3.4). Nothing here has been applied to the samples.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PngInfo {
    /// `gAMA`: the exponent of the samples, times 100,000.
    pub gamma: Option<u32>,
    /// `cHRM`: x and y of white, red, green and blue, times 100,000.
    pub chromaticities: Option<[u32; 8]>,
    /// `sRGB`: the samples are sRGB, with this rendering intent.
    pub srgb_intent: Option<u8>,
    /// `cICP`: what the samples mean, in the numbers of ITU-T H.273. It wins
    /// over the other three and the profile.
    pub cicp: Option<Colour>,
    /// `iCCP`.
    pub icc_profile: Option<IccProfile>,
    /// `pHYs`: the shape of a pixel.
    pub pixel_aspect: Option<PixelAspect>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IccProfile {
    /// 1 to 79 characters of Latin-1.
    pub name: Vec<u8>,
    /// The profile, expanded.
    pub data: Vec<u8>,
}

/// Refuse a width or height outside 1 to [`MAX_SIDE`].
fn check_size(width: u32, height: u32) -> std::result::Result<(), String> {
    if (1..=MAX_SIDE).contains(&width) && (1..=MAX_SIDE).contains(&height) {
        return Ok(());
    }
    Err(format!("a {width}x{height} picture; each side must be 1 to {MAX_SIDE}"))
}
