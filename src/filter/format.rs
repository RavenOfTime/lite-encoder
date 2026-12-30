//! Pixel formats and the picture type the filters work on: which plane and
//! which byte holds each channel, and the checks that a picture's planes are
//! as large as its size says.

use std::time::Duration;

use crate::media::Frame;
use crate::{Error, Result};

/// The largest width or height of a picture.
pub const MAX_SIDE: u32 = 16384;

/// How a picture's samples are stored. Names and layouts are ffmpeg's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PixelFormat {
    /// Three planes, chroma halved both ways.
    Yuv420p,
    /// Three planes, chroma halved horizontally.
    Yuv422p,
    /// Three planes, all the same size.
    Yuv444p,
    /// A Y plane, then one plane of U and V in turn, halved both ways.
    Nv12,
    /// A Y plane only.
    Gray,
    Rgb24,
    Bgr24,
    Rgba,
    Bgra,
    /// Three planes for G, B and R, all the same size.
    Gbrp,
    /// As `Yuv420p` with 10-bit samples, each two bytes, low byte first.
    Yuv420p10,
}

/// What a format's channels mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    /// Y, U, V.
    Yuv,
    /// Y.
    Gray,
    /// R, G, B, and A when there are four channels.
    Rgb,
}

/// Where one channel's samples are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Place {
    pub plane: usize,
    /// Byte offset of the first sample in a row.
    pub offset: usize,
    /// Bytes from one sample to the next.
    pub step: usize,
}

impl PixelFormat {
    pub const ALL: [PixelFormat; 11] = [
        PixelFormat::Yuv420p,
        PixelFormat::Yuv422p,
        PixelFormat::Yuv444p,
        PixelFormat::Nv12,
        PixelFormat::Gray,
        PixelFormat::Rgb24,
        PixelFormat::Bgr24,
        PixelFormat::Rgba,
        PixelFormat::Bgra,
        PixelFormat::Gbrp,
        PixelFormat::Yuv420p10,
    ];

    /// ffmpeg's name for the format.
    pub fn name(self) -> &'static str {
        match self {
            PixelFormat::Yuv420p => "yuv420p",
            PixelFormat::Yuv422p => "yuv422p",
            PixelFormat::Yuv444p => "yuv444p",
            PixelFormat::Nv12 => "nv12",
            PixelFormat::Gray => "gray",
            PixelFormat::Rgb24 => "rgb24",
            PixelFormat::Bgr24 => "bgr24",
            PixelFormat::Rgba => "rgba",
            PixelFormat::Bgra => "bgra",
            PixelFormat::Gbrp => "gbrp",
            PixelFormat::Yuv420p10 => "yuv420p10le",
        }
    }

    /// The format with this ffmpeg name.
    pub fn from_name(name: &str) -> Option<PixelFormat> {
        PixelFormat::ALL.into_iter().find(|f| f.name() == name)
    }

    /// Bits in one sample.
    pub fn bits(self) -> u32 {
        if self == PixelFormat::Yuv420p10 {
            10
        } else {
            8
        }
    }

    pub fn plane_count(self) -> usize {
        match self {
            PixelFormat::Yuv420p
            | PixelFormat::Yuv422p
            | PixelFormat::Yuv444p
            | PixelFormat::Gbrp
            | PixelFormat::Yuv420p10 => 3,
            PixelFormat::Nv12 => 2,
            PixelFormat::Gray
            | PixelFormat::Rgb24
            | PixelFormat::Bgr24
            | PixelFormat::Rgba
            | PixelFormat::Bgra => 1,
        }
    }

    pub(crate) fn family(self) -> Family {
        match self {
            PixelFormat::Yuv420p
            | PixelFormat::Yuv422p
            | PixelFormat::Yuv444p
            | PixelFormat::Nv12
            | PixelFormat::Yuv420p10 => Family::Yuv,
            PixelFormat::Gray => Family::Gray,
            PixelFormat::Rgb24
            | PixelFormat::Bgr24
            | PixelFormat::Rgba
            | PixelFormat::Bgra
            | PixelFormat::Gbrp => Family::Rgb,
        }
    }

    pub(crate) fn channel_count(self) -> usize {
        match self {
            PixelFormat::Gray => 1,
            PixelFormat::Rgba | PixelFormat::Bgra => 4,
            _ => 3,
        }
    }

    /// How many luma samples one sample of `channel` spans, across and down.
    pub(crate) fn subsampling(self, channel: usize) -> (u32, u32) {
        match self {
            _ if channel == 0 => (1, 1),
            PixelFormat::Yuv420p | PixelFormat::Nv12 | PixelFormat::Yuv420p10 => (2, 2),
            PixelFormat::Yuv422p => (2, 1),
            _ => (1, 1),
        }
    }

    pub(crate) fn place(self, channel: usize) -> Place {
        let (plane, offset, step) = match self {
            PixelFormat::Yuv420p
            | PixelFormat::Yuv422p
            | PixelFormat::Yuv444p
            | PixelFormat::Gray => (channel, 0, 1),
            PixelFormat::Yuv420p10 => (channel, 0, 2),
            PixelFormat::Nv12 if channel == 0 => (0, 0, 1),
            PixelFormat::Nv12 => (1, channel - 1, 2),
            PixelFormat::Rgb24 => (0, channel, 3),
            PixelFormat::Bgr24 => (0, 2 - channel, 3),
            PixelFormat::Rgba => (0, channel, 4),
            PixelFormat::Bgra => (0, [2, 1, 0, 3][channel], 4),
            PixelFormat::Gbrp => ([2, 0, 1][channel], 0, 1),
        };
        Place {
            plane,
            offset,
            step,
        }
    }

    /// Bytes in a row, and rows, of `plane` in a `width` by `height` picture
    /// without padding.
    pub fn plane_size(self, plane: usize, width: u32, height: u32) -> (usize, usize) {
        let (width, height) = (width as usize, height as usize);
        let (half_width, half_height) = (width.div_ceil(2), height.div_ceil(2));
        match (self, plane) {
            (PixelFormat::Yuv420p, 1..) => (half_width, half_height),
            (PixelFormat::Yuv422p, 1..) => (half_width, height),
            (PixelFormat::Nv12, 1..) => (2 * half_width, half_height),
            (PixelFormat::Yuv420p10, 0) => (2 * width, height),
            (PixelFormat::Yuv420p10, 1..) => (2 * half_width, half_height),
            (PixelFormat::Rgb24 | PixelFormat::Bgr24, _) => (3 * width, height),
            (PixelFormat::Rgba | PixelFormat::Bgra, _) => (4 * width, height),
            (PixelFormat::Yuv420p | PixelFormat::Yuv422p | PixelFormat::Nv12, 0)
            | (PixelFormat::Yuv444p | PixelFormat::Gray | PixelFormat::Gbrp, _) => (width, height),
        }
    }
}

/// Refuse a width or height outside 1 to [`MAX_SIDE`].
pub(crate) fn check_size(what: &str, width: u32, height: u32) -> Result<()> {
    if (1..=MAX_SIDE).contains(&width) && (1..=MAX_SIDE).contains(&height) {
        return Ok(());
    }
    Err(Error::Spec(format!(
        "{what} is {width}x{height}, and each side must be 1 to {MAX_SIDE}"
    )))
}

/// One picture in one of the [`PixelFormat`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub format: PixelFormat,
    pub width: u32,
    pub height: u32,
    /// One Vec per plane, as the format has them. 10-bit samples are u16
    /// stored little-endian in the byte planes, as ffmpeg's yuv420p10le.
    pub planes: Vec<Vec<u8>>,
    /// Bytes from one row to the next, per plane.
    pub strides: Vec<usize>,
}

impl Picture {
    /// A picture of zero bytes, without padding.
    pub fn new(format: PixelFormat, width: u32, height: u32) -> Result<Picture> {
        check_size("picture", width, height)?;
        let sizes = (0..format.plane_count()).map(|p| format.plane_size(p, width, height));
        Ok(Picture {
            format,
            width,
            height,
            planes: sizes.clone().map(|(row, rows)| vec![0; row * rows]).collect(),
            strides: sizes.map(|(row, _)| row).collect(),
        })
    }

    /// Bytes in a `width` by `height` picture in ffmpeg's raw layout.
    pub fn raw_size(format: PixelFormat, width: u32, height: u32) -> Result<usize> {
        check_size("picture", width, height)?;
        Ok((0..format.plane_count())
            .map(|p| format.plane_size(p, width, height))
            .map(|(row, rows)| row * rows)
            .sum())
    }

    /// Read a picture from ffmpeg's raw layout: the planes in order, without
    /// padding.
    pub fn from_raw(format: PixelFormat, width: u32, height: u32, raw: &[u8]) -> Result<Picture> {
        let expected = Picture::raw_size(format, width, height)?;
        if raw.len() != expected {
            return Err(Error::Spec(format!(
                "a {width}x{height} {} picture is {expected} bytes, not {}",
                format.name(),
                raw.len()
            )));
        }
        let mut picture = Picture::new(format, width, height)?;
        let mut rest = raw;
        for plane in &mut picture.planes {
            let (own, after) = rest.split_at(plane.len());
            plane.copy_from_slice(own);
            rest = after;
        }
        Ok(picture)
    }

    /// The picture in ffmpeg's raw layout.
    pub fn to_raw(&self) -> Result<Vec<u8>> {
        self.check()?;
        let mut raw = Vec::with_capacity(Picture::raw_size(self.format, self.width, self.height)?);
        for plane in 0..self.planes.len() {
            let (_, rows) = self.format.plane_size(plane, self.width, self.height);
            for y in 0..rows {
                raw.extend_from_slice(self.row(plane, y));
            }
        }
        Ok(raw)
    }

    /// Row `y` of `plane`, without its padding. The picture must have passed
    /// [`Picture::check`].
    pub(crate) fn row(&self, plane: usize, y: usize) -> &[u8] {
        let (row, _) = self.format.plane_size(plane, self.width, self.height);
        let start = y * self.strides[plane];
        &self.planes[plane][start..start + row]
    }

    /// Check that every plane is there and holds every row.
    pub(crate) fn check(&self) -> Result<()> {
        check_size("picture", self.width, self.height)?;
        let count = self.format.plane_count();
        if self.planes.len() != count || self.strides.len() != count {
            return Err(Error::Spec(format!(
                "a {} picture has {count} planes, not {} with {} strides",
                self.format.name(),
                self.planes.len(),
                self.strides.len()
            )));
        }
        for (plane, (bytes, &stride)) in self.planes.iter().zip(&self.strides).enumerate() {
            let (row, rows) = self.format.plane_size(plane, self.width, self.height);
            let needed = stride.checked_mul(rows - 1).and_then(|n| n.checked_add(row));
            if stride < row || needed.is_none_or(|n| bytes.len() < n) {
                return Err(Error::Spec(format!(
                    "plane {plane} has {} bytes with stride {stride}, too few for {rows} rows of {row}",
                    bytes.len()
                )));
            }
        }
        Ok(())
    }
}

/// A decoded frame as a picture. The planes move and are not copied. The
/// frame's time and concealment count have no place in a picture and are lost.
impl From<Frame> for Picture {
    fn from(frame: Frame) -> Picture {
        Picture {
            format: PixelFormat::Yuv420p,
            width: frame.width,
            height: frame.height,
            planes: frame.planes.into(),
            strides: frame.strides.into(),
        }
    }
}

/// A `Yuv420p` picture as a frame at time 0, which the caller replaces with
/// the time of the frame it came from. The planes move and are not copied.
impl TryFrom<Picture> for Frame {
    type Error = Error;

    fn try_from(picture: Picture) -> Result<Frame> {
        if picture.format != PixelFormat::Yuv420p {
            return Err(Error::Spec(format!(
                "a frame holds yuv420p, not {}",
                picture.format.name()
            )));
        }
        picture.check()?;
        let planes = <[Vec<u8>; 3]>::try_from(picture.planes);
        let strides = <[usize; 3]>::try_from(picture.strides);
        let (Ok(planes), Ok(strides)) = (planes, strides) else {
            return Err(Error::Spec("a frame holds three planes".into()));
        };
        Ok(Frame {
            pts: Duration::ZERO,
            width: picture.width,
            height: picture.height,
            planes,
            strides,
            concealed_macroblocks: 0,
        })
    }
}
