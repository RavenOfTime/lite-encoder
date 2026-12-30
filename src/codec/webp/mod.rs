//! WebP, still and animated, from RFC 9649. Section numbers in this module are
//! those of the RFC.
//!
//! [`WebpReader`] gives the pictures of a file with their times, and [`decode`]
//! the first of them as it is stored: a lossy one is a key frame of VP8, with
//! alpha next to it. The lossless format is in [`lossless`]. [`WebpWriter`] makes
//! files of both kinds, still and moving.

mod animate;
mod bits;
mod changes;
mod copies;
mod encode;
mod groups;
mod lossless;
mod lossy;
mod transforms;

pub use super::deflate::Effort;
pub use animate::{WebpOptions, WebpWriter};
pub use lossy::can_take;

use std::borrow::Cow;
use std::time::Duration;

use crate::codec::jpeg::{self, ChromaPlace, JpegInfo, YuvKind};
use crate::codec::vp8::Vp8Decoder;
use crate::filter::{Matrix, Picture, PixelFormat, Range};
use crate::media::{Frame, Rotation};
use crate::{Error, Result};

/// The most pixels the canvas of an animation may have. The file says nothing
/// about how much of it is ever drawn, so that a few bytes can ask for any size.
const MOST_PIXELS: u64 = 1 << 26;

/// What the samples of a lossy picture mean (section 2.5), with chroma where all
/// programs take it to be.
pub const YUV_KIND: YuvKind =
    YuvKind { matrix: Matrix::Bt601, range: Range::Limited, place: ChromaPlace::Middle };

/// Pictures that say they are shown for no longer than 10 ms are shown for this
/// long, as in browsers.
const USUAL_DELAY: u32 = 100;

/// A picture as a file stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebpPicture {
    Lossy {
        /// 4:2:0, with samples as [`YUV_KIND`] says.
        picture: Picture,
        /// How much each pixel covers, as grey.
        alpha: Option<Picture>,
    },
    /// RGB, or RGBA where some of it is transparent.
    Lossless(Picture),
}

impl WebpPicture {
    fn size(&self) -> (u32, u32) {
        let (WebpPicture::Lossy { picture, .. } | WebpPicture::Lossless(picture)) = self;
        (picture.width, picture.height)
    }
}

/// The first picture of a file, and what the file says about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebpImage {
    pub picture: WebpPicture,
    /// How far to turn it before showing it, from Exif.
    pub rotation: Rotation,
    pub icc_profile: Option<Vec<u8>>,
}

/// One picture of a file, drawn over those before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebpFrame {
    /// The whole canvas in RGBA.
    pub picture: Picture,
    pub start: Duration,
    pub delay: Duration,
}

/// Whether a file starts as one of this format.
pub fn is_webp(data: &[u8]) -> bool {
    data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP")
}

/// Whether it has more than one picture, or says so.
pub fn is_animated(data: &[u8]) -> bool {
    is_webp(data)
        && matches!(chunks(&data[12..]).next(), Some((b"VP8X", [flags, ..])) if flags & ANIMATED != 0)
}

/// Decode the first picture of a file.
pub fn decode(data: &[u8]) -> Result<WebpImage> {
    let file = File::new(data)?;
    let first = file.parts().next().ok_or_else(|| wrong("no picture"))?;
    let exif = chunks(file.data).find(|(name, _)| *name == b"EXIF").map(|(_, exif)| exif);
    // Some programs keep the header that Exif has in JPEG files.
    let exif = exif.map(|exif| exif.strip_prefix(b"Exif\0\0").unwrap_or(exif));
    let orientation = exif.and_then(jpeg::orientation).unwrap_or(1);
    let icc_profile = chunks(file.data).find(|(name, _)| *name == b"ICCP");
    Ok(WebpImage {
        picture: read_picture(first.data)?,
        rotation: JpegInfo { orientation, ..Default::default() }.rotation(),
        icc_profile: icc_profile.map(|(_, profile)| profile.to_vec()),
    })
}

fn wrong(what: &str) -> Error {
    Error::Decode(format!("{what} in a WebP file"))
}

/// Flags of a `VP8X` chunk.
const ANIMATED: u8 = 0x02;
const HAS_ALPHA: u8 = 0x10;

/// The chunks of a file or a part of one (section 2.3), up to one that isn't
/// all there. That one is given as far as it goes.
fn chunks(mut data: &[u8]) -> impl Iterator<Item = (&[u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let (name, rest) = data.split_first_chunk::<4>()?;
        let (size, rest) = rest.split_first_chunk::<4>()?;
        let size = u32::from_le_bytes(*size) as usize;
        let body = &rest[..size.min(rest.len())];
        data = rest.get(size.saturating_add(size & 1)..).unwrap_or(&[]);
        Some((name, body))
    })
}

fn number24(bytes: &[u8; 3]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}

/// The chunks of a file, and the size of its canvas.
struct File<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    is_animated: bool,
}

/// A picture with its place on the canvas.
struct Part<'a> {
    /// Its chunks.
    data: &'a [u8],
    left: u32,
    top: u32,
    delay: u32,
    is_blended: bool,
    is_cleared: bool,
}

impl<'a> File<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        if !is_webp(data) {
            return Err(Error::Decode("not a WebP file".into()));
        }
        let data = &data[12..];
        let (mut width, mut height, mut is_animated) = (0, 0, false);
        match chunks(data).next() {
            Some((b"VP8X", [flags, _, _, _, w0, w1, w2, h0, h1, h2, ..])) => {
                width = number24(&[*w0, *w1, *w2]) + 1;
                height = number24(&[*h0, *h1, *h2]) + 1;
                is_animated = flags & ANIMATED != 0;
            }
            Some((b"VP8L", data)) => (width, height) = lossless::read_header(data)?,
            Some((b"VP8 ", [_, _, _, 0x9d, 0x01, 0x2a, w0, w1, h0, h1, ..])) => {
                // The two bits above are for showing it larger, and unused here.
                width = u32::from(u16::from_le_bytes([*w0, *w1]) & 0x3fff);
                height = u32::from(u16::from_le_bytes([*h0, *h1]) & 0x3fff);
            }
            _ => {}
        }
        if width == 0 || height == 0 {
            return Err(wrong("no picture"));
        }
        if is_animated && u64::from(width) * u64::from(height) > MOST_PIXELS {
            return Err(wrong("too large a picture"));
        }
        Ok(File { data, width, height, is_animated })
    }

    /// The pictures in their order, without looking into them.
    fn parts(&self) -> impl Iterator<Item = Part<'a>> {
        let still = (!self.is_animated).then_some(Part {
            data: self.data,
            left: 0,
            top: 0,
            delay: 0,
            is_blended: false,
            is_cleared: false,
        });
        let data = if self.is_animated { self.data } else { &[] };
        let moving = chunks(data).filter(|(name, _)| *name == b"ANMF").filter_map(|(_, body)| {
            let (head, data) = body.split_first_chunk::<16>()?;
            let number = |n: usize| number24(&[head[n], head[n + 1], head[n + 2]]);
            Some(Part {
                data,
                left: number(0) * 2,
                top: number(3) * 2,
                delay: number(12),
                is_blended: head[15] & 2 == 0,
                is_cleared: head[15] & 1 != 0,
            })
        });
        still.into_iter().chain(moving)
    }
}

/// Decode what is in the chunks of one picture.
fn read_picture(data: &[u8]) -> Result<WebpPicture> {
    let mut alpha = None;
    for (name, body) in chunks(data) {
        match name {
            b"ALPH" => alpha = Some(body),
            b"VP8L" => return Ok(WebpPicture::Lossless(lossless_picture(lossless::decode(body)?)?)),
            b"VP8 " => {
                let frame = Vp8Decoder::new().decode(body)?.ok_or_else(|| wrong("no picture"))?;
                let alpha = alpha.map(|alpha| read_alpha(alpha, &frame)).transpose()?;
                return Ok(WebpPicture::Lossy { picture: Picture::from(frame), alpha });
            }
            _ => {}
        }
    }
    Err(wrong("no picture"))
}

/// RGBA if any of it is transparent, or else RGB. What the file says about that
/// is only a hint, and not looked at.
fn lossless_picture(image: lossless::Pixels) -> Result<Picture> {
    let lossless::Pixels { width, height, pixels } = image;
    let has_alpha = pixels.iter().any(|pixel| pixel >> 24 != 255);
    let (format, samples) = if has_alpha {
        let samples: Vec<[u8; 4]> =
            pixels.iter().map(|pixel| pixel.rotate_left(8).to_be_bytes()).collect();
        (PixelFormat::Rgba, samples.into_flattened())
    } else {
        let mut samples = vec![[0; 3]; pixels.len()];
        for (sample, pixel) in samples.iter_mut().zip(&pixels) {
            let [blue, green, red, _] = pixel.to_le_bytes();
            *sample = [red, green, blue];
        }
        (PixelFormat::Rgb24, samples.into_flattened())
    };
    let stride = samples.len() / height as usize;
    Ok(Picture { format, width, height, planes: vec![samples], strides: vec![stride] })
}

/// How much each pixel of a lossy picture covers (section 2.7.1.2).
fn read_alpha(data: &[u8], frame: &Frame) -> Result<Picture> {
    let (width, height) = (frame.width as usize, frame.height as usize);
    let (&head, data) = data.split_first().ok_or_else(|| wrong("no alpha"))?;
    let mut samples = match head & 3 {
        0 => data.get(..width * height).ok_or_else(|| wrong("too little alpha"))?.to_vec(),
        1 => {
            let pixels = lossless::decode_body(data, frame.width, frame.height)?;
            pixels.iter().map(|pixel| (pixel >> 8) as u8).collect()
        }
        _ => return Err(wrong("alpha of an unknown kind")),
    };
    undo_filter(&mut samples, width, head >> 2 & 3);
    Ok(Picture {
        format: PixelFormat::Gray,
        width: frame.width,
        height: frame.height,
        planes: vec![samples],
        strides: vec![width],
    })
}

/// Add to each sample the guess by those to the left of it and above.
fn undo_filter(samples: &mut [u8], width: usize, filter: u8) {
    if filter == 0 {
        return;
    }
    let mut above: Option<&[u8]> = None;
    for row in samples.chunks_exact_mut(width) {
        // Where there is nothing above, or nothing to the left, it is the other one.
        let mut left = above.map_or(0, |above| above[0]);
        match (filter, above) {
            (2, Some(above)) => {
                for (sample, &above) in row.iter_mut().zip(above) {
                    *sample = sample.wrapping_add(above);
                }
            }
            (3, Some(above)) => {
                let mut corner = above[0];
                for (sample, &above) in row.iter_mut().zip(above) {
                    let guess = i16::from(left) + i16::from(above) - i16::from(corner);
                    *sample = sample.wrapping_add(guess.clamp(0, 255) as u8);
                    (left, corner) = (*sample, above);
                }
            }
            _ => {
                for sample in row.iter_mut() {
                    *sample = sample.wrapping_add(left);
                    left = *sample;
                }
            }
        }
        above = Some(row);
    }
}

/// Make a file of a grey, RGB, RGBA or BGRA picture that has every sample as it is,
/// but for the colours of pixels that are wholly transparent, which nobody sees.
/// Grey is taken as full range.
pub fn encode_lossless(picture: &Picture, effort: Effort) -> Result<Vec<u8>> {
    check_size(picture.width, picture.height)?;
    let mut chunk = Vec::new();
    add_chunk(&mut chunk, b"VP8L", &encode::encode(&to_pixels(picture)?, picture.width as usize, effort));
    still_file(&chunk, None)
}

/// Make a file of a picture that looks like it at `quality`, from 0 to 100, on all
/// cores. `kind` says what its samples mean; [`can_take`] knows which kinds there can
/// be.
pub fn encode_lossy(picture: &Picture, kind: YuvKind, quality: f32, effort: Effort) -> Result<Vec<u8>> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let planes = lossy::Planes::new(picture, kind)?;
    let size = planes.has_alpha().then_some([picture.width as usize, picture.height as usize]);
    still_file(&planes.encode(quality, effort, threads)?, size)
}

/// A file with nothing but the chunks of one picture. A lossy one with alpha needs its
/// size in front.
fn still_file(chunks: &[u8], size_with_alpha: Option<[usize; 2]>) -> Result<Vec<u8>> {
    let mut file = Vec::with_capacity(chunks.len() + 30);
    file.extend_from_slice(b"RIFF\0\0\0\0WEBP");
    if let Some(size) = size_with_alpha {
        let sides = size.map(|side| (side as u32 - 1).to_le_bytes());
        let sides = sides.iter().flat_map(|side| &side[..3]).copied();
        add_chunk(&mut file, b"VP8X", &[HAS_ALPHA, 0, 0, 0].into_iter().chain(sides).collect::<Vec<u8>>());
    }
    file.extend_from_slice(chunks);
    let size = u32::try_from(file.len() - 8).map_err(|_| too_long())?;
    file[4..8].copy_from_slice(&size.to_le_bytes());
    Ok(file)
}

fn too_long() -> Error {
    Error::Mux("a WebP file of more than 4 GB".into())
}

fn check_size(width: u32, height: u32) -> Result<()> {
    if width > lossless::MOST_SIDE || height > lossless::MOST_SIDE || width == 0 || height == 0 {
        return Err(Error::Spec(format!(
            "a {width}x{height} picture; each side of a WebP one is 1 to {}",
            lossless::MOST_SIDE
        )));
    }
    Ok(())
}

/// The pixels as the lossless format has them. Those that nobody sees are 0.
fn to_pixels(picture: &Picture) -> Result<Vec<u32>> {
    let raw = picture.to_raw()?;
    let pixel = |red, green, blue, alpha| u32::from_be_bytes([alpha, red, green, blue]);
    let mut pixels: Vec<u32> = match picture.format {
        PixelFormat::Gray => raw.iter().map(|&gray| pixel(gray, gray, gray, 255)).collect(),
        PixelFormat::Rgb24 => {
            raw.as_chunks().0.iter().map(|&[red, green, blue]| pixel(red, green, blue, 255)).collect()
        }
        PixelFormat::Rgba => {
            raw.as_chunks().0.iter().map(|&[red, green, blue, alpha]| pixel(red, green, blue, alpha)).collect()
        }
        PixelFormat::Bgra => raw.as_chunks().0.iter().map(|&bytes| u32::from_le_bytes(bytes)).collect(),
        other => return Err(Error::Spec(format!("lossless WebP cannot hold {}", other.name()))),
    };
    pixels.iter_mut().filter(|pixel| **pixel >> 24 == 0).for_each(|pixel| *pixel = 0);
    Ok(pixels)
}

fn add_chunk(file: &mut Vec<u8>, name: &[u8; 4], body: &[u8]) {
    file.extend_from_slice(name);
    file.extend_from_slice(&(body.len() as u32).to_le_bytes());
    file.extend_from_slice(body);
    if body.len() % 2 == 1 {
        file.push(0);
    }
}

/// Reads the pictures of a file, one after the other.
pub struct WebpReader<'a> {
    data: Cow<'a, [u8]>,
    width: u32,
    height: u32,
    /// Which picture is next.
    next: usize,
    plays: u32,
    /// The canvas in RGBA, once something was drawn.
    canvas: Vec<[u8; 4]>,
    /// The part of it to clear before the next picture: left, top, width and
    /// height.
    cleared: Option<[usize; 4]>,
    start: Duration,
}

impl<'a> WebpReader<'a> {
    /// `data` is the whole file.
    pub fn new(data: impl Into<Cow<'a, [u8]>>) -> Result<Self> {
        let data = data.into();
        let file = File::new(&data)?;
        let plays = chunks(file.data).find_map(|(name, body)| match (name, body) {
            (b"ANIM", [_, _, _, _, low, high, ..]) => Some(u16::from_le_bytes([*low, *high])),
            _ => None,
        });
        let plays = if file.is_animated { plays.unwrap_or(0).into() } else { 1 };
        let File { width, height, .. } = file;
        Ok(WebpReader {
            data,
            width,
            height,
            next: 0,
            plays,
            canvas: Vec::new(),
            cleared: None,
            start: Duration::ZERO,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// How often to show the whole, or 0 for without end.
    pub fn plays(&self) -> u32 {
        self.plays
    }

    /// The next picture, or nothing after the last. A file that breaks off ends
    /// there; an error is one in the first picture.
    pub fn next_frame(&mut self) -> Result<Option<WebpFrame>> {
        let data = std::mem::take(&mut self.data);
        let frame = self.frame_of(&data);
        self.data = data;
        frame
    }

    fn frame_of(&mut self, data: &[u8]) -> Result<Option<WebpFrame>> {
        let Some(part) = File::new(data)?.parts().nth(self.next) else {
            return if self.next == 0 { Err(wrong("no picture")) } else { Ok(None) };
        };
        self.next += 1;
        let drawn = read_picture(part.data).and_then(|picture| self.draw(&part, picture));
        match drawn {
            Ok(frame) => Ok(Some(frame)),
            Err(error) if self.next == 1 => Err(error),
            Err(_) => {
                self.next = usize::MAX;
                Ok(None)
            }
        }
    }

    fn draw(&mut self, part: &Part, picture: WebpPicture) -> Result<WebpFrame> {
        let across = self.width as usize;
        let (width, height) = picture.size();
        if part.left + width > self.width || part.top + height > self.height {
            return Err(wrong("a picture that is not on the canvas"));
        }
        if self.canvas.is_empty() {
            self.canvas = vec![[0; 4]; across * self.height as usize];
        }
        // The background is transparent, whatever colour the file names: no
        // program shows that one.
        if let Some([left, top, width, height]) = self.cleared.take() {
            for row in self.canvas.chunks_exact_mut(across).skip(top).take(height) {
                row[left..left + width].fill([0; 4]);
            }
        }
        let place = [part.left, part.top, width, height].map(|side| side as usize);
        self.cleared = part.is_cleared.then_some(place);
        let drawn = to_rgba(picture)?;
        let rows = self.canvas.chunks_exact_mut(across).skip(place[1]);
        for (row, new) in rows.zip(drawn.chunks_exact(place[2])) {
            let row = &mut row[place[0]..place[0] + place[2]];
            if part.is_blended {
                row.iter_mut().zip(new).for_each(|(below, new)| *below = blend(*below, *new));
            } else {
                row.copy_from_slice(new);
            }
        }
        let delay = if part.delay <= 10 { USUAL_DELAY } else { part.delay };
        let delay = Duration::from_millis(delay.into());
        let start = self.start;
        self.start += delay;
        let picture = Picture {
            format: PixelFormat::Rgba,
            width: self.width,
            height: self.height,
            planes: vec![self.canvas.as_flattened().to_vec()],
            strides: vec![4 * across],
        };
        Ok(WebpFrame { picture, start, delay })
    }
}

/// A pixel over another (section 2.7.1.1).
fn blend(below: [u8; 4], new: [u8; 4]) -> [u8; 4] {
    if new[3] == 255 || below[3] == 0 {
        // Without any alpha a pixel has no colour.
        return if new[3] == 0 { [0; 4] } else { new };
    }
    if new[3] == 0 {
        return below;
    }
    // Times 255.
    let ours = u32::from(new[3]) * 255;
    let theirs = u32::from(below[3]) * (255 - u32::from(new[3]));
    let all = ours + theirs;
    let mix = |new: u8, below: u8| {
        ((u32::from(new) * ours + u32::from(below) * theirs + all / 2) / all) as u8
    };
    let alpha = ((all + 127) / 255) as u8;
    [mix(new[0], below[0]), mix(new[1], below[1]), mix(new[2], below[2]), alpha]
}

/// Any picture in RGBA.
fn to_rgba(picture: WebpPicture) -> Result<Vec<[u8; 4]>> {
    let (rgb, alpha) = match picture {
        WebpPicture::Lossless(picture) if picture.format == PixelFormat::Rgba => {
            return Ok(picture.planes[0].as_chunks().0.to_vec());
        }
        WebpPicture::Lossless(picture) => (picture, None),
        WebpPicture::Lossy { picture, alpha } => (lossy_to_rgb(&picture)?, alpha),
    };
    let mut pixels: Vec<[u8; 4]> =
        rgb.planes[0].as_chunks::<3>().0.iter().map(|&[r, g, b]| [r, g, b, 255]).collect();
    if let Some(alpha) = alpha {
        pixels.iter_mut().zip(&alpha.planes[0]).for_each(|(pixel, &alpha)| pixel[3] = alpha);
    }
    Ok(pixels)
}

/// A lossy picture in RGB. Samples outside of the limited range count, too,
/// until the very end.
pub(crate) fn lossy_to_rgb(picture: &Picture) -> Result<Picture> {
    let Picture { width, height, .. } = *picture;
    let [luma, blue, red] = jpeg::whole_planes(picture);
    // The matrix of BT.601 and the steps of the limited range, times 2^16.
    const LUMA: i32 = 76_309;
    const RED: i32 = 104_597;
    const GREEN: [i32; 2] = [-25_675, -53_279];
    const BLUE: i32 = 132_201;
    let mut samples = vec![[0; 3]; luma.len()];
    for (((pixel, &luma), &blue), &red) in samples.iter_mut().zip(&luma).zip(&blue).zip(&red) {
        let luma = (i32::from(luma) - 16) * LUMA + (1 << 15);
        let (blue, red) = (i32::from(blue) - 128, i32::from(red) - 128);
        let all = [luma + RED * red, luma + GREEN[0] * blue + GREEN[1] * red, luma + BLUE * blue];
        *pixel = all.map(|sum| (sum >> 16).clamp(0, 255) as u8);
    }
    Ok(Picture {
        format: PixelFormat::Rgb24,
        width,
        height,
        planes: vec![samples.into_flattened()],
        strides: vec![3 * width as usize],
    })
}
