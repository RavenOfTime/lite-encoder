//! Picture files as output: one, or a numbered one for each picture of a
//! video.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::codec::bmp;
use crate::codec::deflate::Effort;
use crate::codec::gif::{Dither, GifOptions, GifWriter};
use crate::codec::jpeg::{
    self, ChromaPlace, JpegInfo, JpegOptions, JpegPicture, Quality, Sampling, YuvKind,
};
use crate::codec::png::{self, PngInfo, PngPicture};
use crate::codec::still::{self, TiffPacking};
use crate::codec::webp;
use crate::demux::images::{ImageFormat, NamePattern};
use crate::filter::{Kernel, Picture, PixelFormat, Range, ScaleJob, Scaler};
use crate::media::{Colour, Frame, PixelAspect};
use crate::{Error, Result};

/// How to encode pictures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageOptions {
    /// For JPEG.
    pub quality: Quality,
    /// For WebP: from 0 to 100, or nothing for files that lose nothing, like those of
    /// the other formats.
    pub webp_quality: Option<f32>,
    pub effort: Effort,
    pub tiff: TiffPacking,
    pub pixel_aspect: Option<PixelAspect>,
}

impl Default for ImageOptions {
    fn default() -> Self {
        ImageOptions {
            quality: Quality::Scale(2),
            webp_quality: None,
            effort: Effort::Normal,
            tiff: TiffPacking::default(),
            pixel_aspect: None,
        }
    }
}

/// Encode a picture as a file. `kind` says what the samples of a YUV or grey
/// one mean, so that the file looks the same.
///
/// JPEG files have the chroma of the picture, and that of 4:2:0 for an RGB
/// one. PNG files are grey, RGB or RGBA, BMP and WebP files RGB or RGBA. GIF
/// files get the 256 colours that suit the picture best, and those of
/// [`codec::still`](crate::codec::still) what they can hold.
pub fn encode_image(
    picture: &Picture,
    kind: YuvKind,
    format: ImageFormat,
    options: &ImageOptions,
) -> Result<Vec<u8>> {
    match format {
        ImageFormat::Jpeg => {
            let sampling = match picture.format {
                PixelFormat::Gray => Sampling::Gray,
                PixelFormat::Yuv422p => Sampling::S422,
                PixelFormat::Yuv444p => Sampling::S444,
                _ => Sampling::S420,
            };
            let picture = JpegPicture::from_picture(picture, kind, sampling)?;
            let info = JpegInfo { pixel_aspect: options.pixel_aspect, ..Default::default() };
            let (quality, effort) = (options.quality, options.effort);
            jpeg::encode(&picture, &info, &JpegOptions { quality, effort, restart_interval: 0 })
        }
        ImageFormat::Png => {
            let picture = full_range(picture, kind)?;
            let info = PngInfo { pixel_aspect: options.pixel_aspect, ..Default::default() };
            png::encode(&PngPicture::try_from(picture)?, &info, options.effort)
        }
        ImageFormat::Gif => {
            let picture = full_range(picture, kind)?;
            let dither = Dither::ErrorDiffusion;
            let options = GifOptions { dither, plays: 1, ..Default::default() };
            let mut writer = GifWriter::new(Vec::new(), picture.width, picture.height, options)?;
            writer.write(&picture, Duration::ZERO)?;
            writer.finish(Duration::ZERO)
        }
        ImageFormat::Bmp => bmp::encode(&full_range(picture, kind)?),
        ImageFormat::Still(still) => {
            let picture = match picture.format {
                PixelFormat::Rgb24 | PixelFormat::Rgba | PixelFormat::Bgra => picture.clone(),
                // Luma is all that these need, and closer than what goes over RGB.
                _ if still.is_grey() => in_grey(picture, kind)?,
                _ => full_range(picture, kind)?,
            };
            still::encode(still, &picture, options.tiff, options.pixel_aspect)
        }
        ImageFormat::Webp => match options.webp_quality {
            None => webp::encode_lossless(&full_range(picture, kind)?, options.effort),
            Some(quality) if webp::can_take(picture.format, kind) => {
                webp::encode_lossy(picture, kind, quality, options.effort)
            }
            Some(quality) => {
                webp::encode_lossy(&full_range(picture, kind)?, YuvKind::JPEG, quality, options.effort)
            }
        },
    }
}

/// A YUV picture in RGB, or a grey one in the full range. One in RGB stays.
/// `kind` is as in [`encode_image`].
pub fn full_range(picture: &Picture, kind: YuvKind) -> Result<Picture> {
    let is_gray = picture.format == PixelFormat::Gray;
    let is_rgb =
        matches!(picture.format, PixelFormat::Rgb24 | PixelFormat::Rgba | PixelFormat::Bgra);
    if is_rgb || (is_gray && kind.range == Range::Full) {
        return Ok(picture.clone());
    }
    if !is_gray && kind.place == ChromaPlace::Middle {
        // The scaler takes chroma to lie as in video.
        return JpegPicture::from_picture(picture, kind, Sampling::S444)?.to_rgb();
    }
    let job = ScaleJob {
        out_width: picture.width,
        out_height: picture.height,
        out_format: if is_gray { PixelFormat::Gray } else { PixelFormat::Rgb24 },
        kernel: Kernel::Bilinear,
        matrix: kind.matrix,
        in_range: kind.range,
        out_range: Range::Full,
    };
    Scaler::new(picture.width, picture.height, picture.format, &job)?.run(picture)
}

/// The luma of a YUV or grey picture in the full range.
fn in_grey(picture: &Picture, kind: YuvKind) -> Result<Picture> {
    let job = ScaleJob {
        out_width: picture.width,
        out_height: picture.height,
        out_format: PixelFormat::Gray,
        kernel: Kernel::Bilinear,
        matrix: kind.matrix,
        in_range: kind.range,
        out_range: Range::Full,
    };
    Scaler::new(picture.width, picture.height, picture.format, &job)?.run(picture)
}

/// Writes the pictures of a video as files.
#[derive(Debug, Clone)]
pub struct ImageWriter {
    names: NamePattern,
    format: ImageFormat,
    options: ImageOptions,
    next: u32,
    has_written: bool,
    /// Whether one name does for all pictures, of which the last one stays.
    overwrites: bool,
}

impl ImageWriter {
    /// `name` is a [`NamePattern`], whose ending says the format. The first
    /// file gets the number `start`; ffmpeg takes 1.
    pub fn new(name: &str, start: u32, options: ImageOptions) -> Result<ImageWriter> {
        let format = ImageFormat::from_path(Path::new(name)).ok_or_else(|| {
            Error::Mux(format!("the ending of {name} is not that of a picture file"))
        })?;
        let names = NamePattern::new(name)?;
        Ok(ImageWriter { names, format, options, next: start, has_written: false, overwrites: false })
    }

    /// Whether there can be more than one file.
    pub fn is_numbered(&self) -> bool {
        self.names.is_numbered()
    }

    /// Whether each picture may take the place of the one before when there is only
    /// one name.
    pub fn overwrites(&mut self, overwrites: bool) {
        self.overwrites = overwrites;
    }

    /// The name of the next file.
    pub fn next_path(&self) -> PathBuf {
        self.names.path(self.next)
    }

    /// Write the next file, over one that has its name. Returns how large it
    /// is.
    pub fn write(&mut self, picture: &Picture, kind: YuvKind) -> Result<u64> {
        let data = encode_image(picture, kind, self.format, &self.options)?;
        self.write_file(&data)
    }

    /// The same for a picture that is already encoded.
    pub fn write_file(&mut self, data: &[u8]) -> Result<u64> {
        if self.has_written && !self.overwrites && !self.is_numbered() {
            let path = self.next_path();
            return Err(Error::Mux(format!(
                "{} can hold one picture; name the files like {}%04d.{}",
                path.display(),
                path.file_stem().unwrap_or_default().to_string_lossy(),
                path.extension().unwrap_or_default().to_string_lossy(),
            )));
        }
        let path = self.next_path();
        std::fs::write(&path, data)
            .map_err(|error| Error::Mux(format!("cannot write {}: {error}", path.display())))?;
        self.has_written = true;
        let past = || Error::Mux("there are no numbers left for more files".into());
        self.next = self.next.checked_add(1).ok_or_else(past)?;
        Ok(data.len() as u64)
    }

    /// Write a decoded picture of a video whose samples `colour` describes.
    pub fn write_frame(&mut self, frame: Frame, colour: Colour) -> Result<u64> {
        let kind = YuvKind::of_video(colour, frame.height);
        self.write(&Picture::from(frame), kind)
    }
}
