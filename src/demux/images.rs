//! Picture files as input: single ones, and numbered ones as a video, such as
//! `shot%04d.png` for `shot0000.png`, `shot0001.png` and so on.
//!
//! [`ImageReader`] finds the files and their times, and [`StillImage::decode`]
//! makes a picture of one.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::codec::gif::GifReader;
use crate::codec::jpeg::{self, ChromaPlace, JpegPicture, YuvKind};
use crate::codec::still::{self, StillKind};
use crate::codec::webp::{self, WebpPicture};
use crate::codec::{bmp, png};
use crate::filter::{Kernel, Matrix, Picture, PixelFormat, Range, ScaleJob, Scaler};
use crate::media::{Codec, Colour, Frame, PixelAspect, Rotation};
use crate::{Error, Result};

/// How many numbers from the start on are tried for the first file.
const START_RANGE: u32 = 5;

/// The formats of picture files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Jpeg,
    Png,
    /// As a still picture. [`GifReader`] reads all pictures of an animation,
    /// and [`GifWriter`](crate::codec::gif::GifWriter) makes one.
    Gif,
    Bmp,
    /// As a still picture. [`WebpReader`](webp::WebpReader) reads all pictures of
    /// an animation.
    Webp,
    Still(StillKind),
}

impl ImageFormat {
    /// By the ending of a file name.
    pub fn from_path(path: &Path) -> Option<ImageFormat> {
        let ending = path.extension()?.to_str()?.to_ascii_lowercase();
        match &ending[..] {
            "jpg" | "jpeg" | "jpe" | "jfif" => Some(ImageFormat::Jpeg),
            "png" | "apng" => Some(ImageFormat::Png),
            "gif" => Some(ImageFormat::Gif),
            "bmp" | "dib" => Some(ImageFormat::Bmp),
            "webp" => Some(ImageFormat::Webp),
            other => StillKind::from_ending(other).map(ImageFormat::Still),
        }
    }

    /// The codec whose packets are such files.
    pub fn codec(self) -> Codec {
        match self {
            ImageFormat::Jpeg => Codec::Mjpeg,
            ImageFormat::Png => Codec::Png,
            ImageFormat::Gif => Codec::Gif,
            ImageFormat::Bmp => Codec::Bmp,
            ImageFormat::Webp => Codec::Webp,
            ImageFormat::Still(kind) => Codec::Still(kind),
        }
    }

    /// The other way round, for codecs whose packets are files.
    pub fn from_codec(codec: Codec) -> Option<ImageFormat> {
        Some(match codec {
            Codec::Mjpeg => ImageFormat::Jpeg,
            Codec::Png => ImageFormat::Png,
            Codec::Gif => ImageFormat::Gif,
            Codec::Bmp => ImageFormat::Bmp,
            Codec::Webp => ImageFormat::Webp,
            Codec::Still(kind) => ImageFormat::Still(kind),
            _ => return None,
        })
    }

    /// By the first bytes of a file.
    pub fn from_bytes(data: &[u8]) -> Option<ImageFormat> {
        if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(ImageFormat::Jpeg)
        } else if data.starts_with(&png::SIGNATURE) {
            Some(ImageFormat::Png)
        } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
            Some(ImageFormat::Gif)
        } else if bmp::is_bmp(data) {
            Some(ImageFormat::Bmp)
        } else if webp::is_webp(data) {
            Some(ImageFormat::Webp)
        } else {
            StillKind::from_bytes(data).map(ImageFormat::Still)
        }
    }
}

/// The name of one file, or of numbered ones.
///
/// `%d` stands for a number, `%04d` for one of at least four digits, and `%%`
/// for a percent sign in names that have one of these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamePattern {
    before: String,
    /// The least number of digits, or nothing for a single file.
    digits: Option<usize>,
    after: String,
}

impl NamePattern {
    pub fn new(name: &str) -> Result<NamePattern> {
        let mut parts = [String::new(), String::new()];
        let mut digits = None;
        let mut rest = name;
        while let Some((text, code)) = rest.split_once('%') {
            let part = &mut parts[usize::from(digits.is_some())];
            part.push_str(text);
            if let Some(after) = code.strip_prefix('%') {
                part.push('%');
                rest = after;
                continue;
            }
            let end = code.find(|c: char| !c.is_ascii_digit()).unwrap_or(code.len());
            let (width, after) = code.split_at(end);
            // Another code is a part of the name.
            let Some(after) = after.strip_prefix('d') else {
                part.push('%');
                rest = code;
                continue;
            };
            // Without a leading 0 the number would be filled up with spaces.
            let least = match width {
                "" => Some(1),
                _ if width.starts_with('0') => width.parse().ok().filter(|&width| width <= 20),
                _ => None,
            };
            let least = least.ok_or_else(|| {
                Error::Spec(format!("%{width}d in {name} should be like %04d or %d"))
            })?;
            if digits.replace(least).is_some() {
                return Err(Error::Spec(format!("{name} has more than one number")));
            }
            rest = after;
        }
        if digits.is_none() {
            // Only a file, with any percent signs its name has.
            return Ok(NamePattern { before: name.into(), digits, after: String::new() });
        }
        parts[1].push_str(rest);
        let [before, after] = parts;
        Ok(NamePattern { before, digits, after })
    }

    pub fn is_numbered(&self) -> bool {
        self.digits.is_some()
    }

    /// The same files as seen from `folder`, or from the root of the file system
    /// if they are not in it.
    pub fn seen_from(&self, folder: &Path) -> NamePattern {
        let absolute = |path: &Path| std::path::absolute(path).unwrap_or(path.to_path_buf());
        let start = self.before.rfind(std::path::is_separator).map_or(0, |slash| slash + 1);
        let (parent, name) = self.before.split_at(start);
        let parent = absolute(&Path::new(".").join(parent));
        let folder = absolute(&Path::new(".").join(folder));
        let parent = parent.strip_prefix(&folder).unwrap_or(&parent);
        let before = parent.join(name).to_string_lossy().into_owned();
        // In a playlist it is a part of an address, on every system.
        let before = if cfg!(windows) { before.replace('\\', "/") } else { before };
        NamePattern { before, ..self.clone() }
    }

    /// The file with this number. A single file has every number.
    pub fn path(&self, number: u32) -> PathBuf {
        match self.digits {
            Some(digits) => format!("{}{number:0digits$}{}", self.before, self.after).into(),
            None => PathBuf::from(&self.before),
        }
    }
}

/// How to read picture files as a video.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageReaderOptions {
    /// The number of the first file. When that one is missing, the four after
    /// it are tried.
    pub start_number: u32,
    /// Pictures, and the seconds they take.
    pub frame_rate: (u32, u32),
    /// Start again after the last file, without end.
    pub is_looped: bool,
}

impl Default for ImageReaderOptions {
    fn default() -> Self {
        ImageReaderOptions { start_number: 0, frame_rate: (25, 1), is_looped: false }
    }
}

#[derive(Debug, Clone)]
enum Names {
    Pattern(NamePattern),
    Files(Vec<PathBuf>),
}

/// Reads one file after the other, up to the first number that is missing.
#[derive(Debug, Clone)]
pub struct ImageReader {
    names: Names,
    frame_rate: (u32, u32),
    is_looped: bool,
    first: u32,
    /// The number of the next file, and nothing after the last.
    next: Option<u32>,
    /// How many files have been read.
    count: u64,
}

/// A file from an [`ImageReader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageFile {
    pub path: PathBuf,
    /// When its picture appears.
    pub start: Duration,
    pub data: Vec<u8>,
}

impl ImageReader {
    /// Find the first file. `name` is a [`NamePattern`].
    pub fn open(name: &str, options: &ImageReaderOptions) -> Result<ImageReader> {
        let names = NamePattern::new(name)?;
        if options.frame_rate.0 == 0 || options.frame_rate.1 == 0 {
            return Err(Error::Spec("a frame rate of 0".into()));
        }
        let start = options.start_number;
        let first = if names.is_numbered() {
            let end = start.saturating_add(START_RANGE - 1);
            (start..=end).find(|&number| names.path(number).is_file()).ok_or_else(|| {
                let (first, last) = (names.path(start), names.path(end));
                Error::Demux(format!(
                    "there is none of the files {} to {}",
                    first.display(),
                    last.display()
                ))
            })?
        } else {
            start
        };
        Ok(Self::new(Names::Pattern(names), first, options))
    }

    /// Read these files, whatever their names are.
    pub fn of_files(files: Vec<PathBuf>, options: &ImageReaderOptions) -> ImageReader {
        Self::new(Names::Files(files), 0, options)
    }

    fn new(names: Names, first: u32, options: &ImageReaderOptions) -> ImageReader {
        ImageReader {
            names,
            frame_rate: options.frame_rate,
            is_looped: options.is_looped,
            first,
            next: Some(first),
            count: 0,
        }
    }

    /// Whether the name has a number in it.
    pub fn is_numbered(&self) -> bool {
        matches!(&self.names, Names::Pattern(names) if names.is_numbered())
    }

    /// File `number`, unless it is behind the last. That the first is missing
    /// shows when it is read.
    fn path(&self, number: u32) -> Option<PathBuf> {
        match &self.names {
            Names::Files(files) => files.get(number as usize).cloned(),
            Names::Pattern(names) => {
                let path = names.path(number);
                (self.count == 0 || names.is_numbered() && path.is_file()).then_some(path)
            }
        }
    }

    /// When picture `index` appears.
    fn time(&self, index: u64) -> Duration {
        let (pictures, seconds) = self.frame_rate;
        let units = u128::from(index) * u128::from(seconds);
        let nanoseconds = units * 1_000_000_000 / u128::from(pictures);
        Duration::from_nanos(u64::try_from(nanoseconds).unwrap_or(u64::MAX))
    }

    /// The next file, or nothing after the last.
    pub fn next_file(&mut self) -> Result<Option<ImageFile>> {
        let Some(mut number) = self.next else {
            return Ok(None);
        };
        let mut path = self.path(number);
        if path.is_none() && self.is_looped {
            number = self.first;
            path = match &self.names {
                Names::Files(files) => files.first().cloned(),
                Names::Pattern(names) => Some(names.path(number)),
            };
        }
        let Some(path) = path else {
            self.next = None;
            return Ok(None);
        };
        let data = std::fs::read(&path)
            .map_err(|error| Error::Demux(format!("cannot read {}: {error}", path.display())))?;
        let start = self.time(self.count);
        self.count += 1;
        self.next = number.checked_add(1);
        Ok(Some(ImageFile { path, start, data }))
    }
}

/// What the samples of a [`Frame`] from [`StillImage::to_frame`] mean: BT.709
/// in the limited range, which every player shows as it should.
pub const FRAME_COLOUR: Colour =
    Colour { primaries: 1, transfer: 1, matrix: 1, full_range: Some(false) };

/// The same with the place of chroma.
const FRAME_KIND: YuvKind =
    YuvKind { matrix: Matrix::Bt709, range: Range::Limited, place: ChromaPlace::Left };

#[derive(Debug, Clone, PartialEq, Eq)]
enum Content {
    /// As it is stored, to go to video in one step.
    Jpeg(JpegPicture),
    /// The same for lossy WebP.
    Webp {
        /// With samples as [`webp::YUV_KIND`] says.
        picture: Picture,
        /// How much each pixel covers, as grey.
        alpha: Option<Picture>,
    },
    /// Grey in the full range, RGB or RGBA.
    Other(Picture),
}

/// The decoded picture of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StillImage {
    content: Content,
    /// How far to turn it before showing it.
    pub rotation: Rotation,
    pub pixel_aspect: Option<PixelAspect>,
}

impl StillImage {
    /// Decode a file of any [`ImageFormat`]. Of an animated one this is the
    /// still picture, or the first one. Of a damaged JPEG it is what can be
    /// read.
    pub fn decode(data: &[u8]) -> Result<StillImage> {
        let other = |picture, pixel_aspect| StillImage {
            content: Content::Other(picture),
            rotation: Rotation::None,
            pixel_aspect,
        };
        match ImageFormat::from_bytes(data) {
            Some(ImageFormat::Jpeg) => {
                let image = jpeg::decode(data)?;
                Ok(StillImage {
                    content: Content::Jpeg(image.picture),
                    rotation: image.info.rotation(),
                    pixel_aspect: image.info.pixel_aspect,
                })
            }
            Some(ImageFormat::Png) => {
                let image = png::decode(data)?;
                Ok(other(image.picture.into_picture()?, image.info.pixel_aspect))
            }
            Some(ImageFormat::Gif) => {
                let mut reader = GifReader::new(data)?;
                let first = reader.next_frame()?;
                let first = first.ok_or_else(|| Error::Decode("a GIF without a picture".into()))?;
                Ok(other(first.picture, reader.pixel_aspect()))
            }
            Some(ImageFormat::Bmp) => Ok(other(bmp::decode(data)?, None)),
            Some(ImageFormat::Webp) => {
                let image = webp::decode(data)?;
                let content = match image.picture {
                    WebpPicture::Lossless(picture) => Content::Other(picture),
                    WebpPicture::Lossy { picture, alpha } => Content::Webp { picture, alpha },
                };
                Ok(StillImage { content, rotation: image.rotation, pixel_aspect: None })
            }
            Some(ImageFormat::Still(kind)) => {
                let still = still::decode(kind, data)?;
                let content = Content::Other(still.picture);
                Ok(StillImage { content, rotation: still.rotation, pixel_aspect: still.pixel_aspect })
            }
            None => Err(Error::Decode("not a picture file that we know".into())),
        }
    }

    pub fn size(&self) -> (u32, u32) {
        match &self.content {
            Content::Jpeg(picture) => (picture.width, picture.height),
            Content::Webp { picture, .. } | Content::Other(picture) => {
                (picture.width, picture.height)
            }
        }
    }

    /// The picture for the filters. YUV and grey have the full range, and YUV
    /// the matrix and chroma of [`YuvKind::JPEG`].
    pub fn into_picture(self) -> Result<Picture> {
        match self.content {
            Content::Jpeg(picture) => picture.into_picture(),
            Content::Webp { .. } => self.to_rgb(),
            Content::Other(picture) => Ok(picture),
        }
    }

    /// The picture in RGB or RGBA.
    pub fn to_rgb(&self) -> Result<Picture> {
        match &self.content {
            Content::Jpeg(picture) => picture.to_rgb(),
            Content::Webp { picture, alpha } => {
                let picture = webp::lossy_to_rgb(picture)?;
                Ok(match alpha {
                    Some(alpha) => with_alpha(&picture, alpha),
                    None => picture,
                })
            }
            Content::Other(picture) if picture.format == PixelFormat::Gray => {
                scaled(picture, PixelFormat::Rgb24)
            }
            Content::Other(picture) => Ok(picture.clone()),
        }
    }

    /// How much each pixel covers, if the file says so.
    pub fn alpha(&self) -> Result<Option<Picture>> {
        let picture = match &self.content {
            Content::Jpeg(_) => return Ok(None),
            Content::Webp { alpha, .. } => return Ok(alpha.clone()),
            Content::Other(picture) => picture,
        };
        if picture.format != PixelFormat::Rgba {
            return Ok(None);
        }
        let mut alpha = Picture::new(PixelFormat::Gray, picture.width, picture.height)?;
        for y in 0..picture.height as usize {
            let row = &mut alpha.planes[0][y * alpha.strides[0]..];
            let (pixels, _) = picture.row(0, y).as_chunks::<4>();
            row.iter_mut().zip(pixels).for_each(|(alpha, pixel)| *alpha = pixel[3]);
        }
        Ok(Some(alpha))
    }

    /// The picture for an encoder of videos, with samples as [`FRAME_COLOUR`]
    /// says. Alpha is dropped.
    pub fn to_frame(&self, pts: Duration) -> Result<Frame> {
        let picture = match &self.content {
            Content::Jpeg(picture) => picture.to_video(FRAME_KIND)?,
            Content::Webp { picture, .. } => jpeg::to_kind(picture, webp::YUV_KIND, FRAME_KIND),
            Content::Other(picture) => scaled(picture, PixelFormat::Yuv420p)?,
        };
        Ok(Frame { pts, ..Frame::try_from(picture)? })
    }
}

/// An RGB picture in RGBA. Both have rows without padding.
fn with_alpha(picture: &Picture, alpha: &Picture) -> Picture {
    let pixels = picture.planes[0].as_chunks::<3>().0.iter().zip(&alpha.planes[0]);
    Picture {
        format: PixelFormat::Rgba,
        width: picture.width,
        height: picture.height,
        planes: vec![pixels.flat_map(|(&[r, g, b], &alpha)| [r, g, b, alpha]).collect()],
        strides: vec![4 * picture.width as usize],
    }
}

/// A grey or RGB picture in another format, at the same size.
fn scaled(picture: &Picture, format: PixelFormat) -> Result<Picture> {
    let job = ScaleJob {
        out_width: picture.width,
        out_height: picture.height,
        out_format: format,
        kernel: Kernel::Bilinear,
        matrix: FRAME_KIND.matrix,
        in_range: Range::Full,
        out_range: FRAME_KIND.range,
    };
    Scaler::new(picture.width, picture.height, picture.format, &job)?.run(picture)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_go_into_names() {
        let path = |name: &str, number| {
            NamePattern::new(name).unwrap().path(number).to_str().unwrap().to_string()
        };
        assert_eq!(path("a/img%04d.png", 7), "a/img0007.png");
        assert_eq!(path("img%04d.png", 123_456), "img123456.png");
        assert_eq!(path("%d.jpg", 0), "0.jpg");
        assert_eq!(path("100%%_%02d%%.jpg", 3), "100%_03%.jpg");
        // Names without a number stay as they are.
        assert_eq!(path("50%.png", 3), "50%.png");
        assert_eq!(path("a%%b.png", 3), "a%%b.png");
        assert_eq!(path("a%x%03d.png", 3), "a%x003.png");
        assert!(!NamePattern::new("a%%d.png").unwrap().is_numbered());
    }

    #[test]
    fn names_are_seen_from_a_folder() {
        let seen = |name: &str, folder: &str| {
            let names = NamePattern::new(name).unwrap().seen_from(Path::new(folder));
            names.path(7).to_string_lossy().into_owned()
        };
        assert_eq!(seen("s%d.ts", ""), "s7.ts");
        assert_eq!(seen("out/s%d.ts", "out"), "s7.ts");
        assert_eq!(seen("out/%d.ts", "./out/"), "7.ts");
        assert_eq!(seen("out/a/%d.ts", "out"), "a/7.ts");
        assert_eq!(seen("/x/s%d.ts", "/x"), "s7.ts");
        // On Windows with the letter of the drive.
        let whole = |name: &str| {
            let name = std::path::absolute(name).unwrap().to_string_lossy().into_owned();
            if cfg!(windows) { name.replace('\\', "/") } else { name }
        };
        assert_eq!(seen("/y/s%d.ts", "/x"), whole("/y/s7.ts"));
        assert_eq!(seen("s%d.ts", "out"), whole("s7.ts"));
        if cfg!(windows) {
            assert_eq!(seen("out\\a\\%d.ts", "out"), "a/7.ts");
        }
        assert!(NamePattern::new("a%d%d.png").is_err());
        assert!(NamePattern::new("a%4d.png").is_err());
        assert!(NamePattern::new("a%0999999999999999999999d.png").is_err());
    }

    #[test]
    fn times_do_not_drift() {
        let reader = ImageReader::open(
            "one.png",
            &ImageReaderOptions { frame_rate: (30_000, 1001), ..Default::default() },
        )
        .unwrap();
        assert_eq!(reader.time(1), Duration::from_nanos(33_366_666));
        assert_eq!(reader.time(30_000), Duration::from_secs(1001));
    }
}
