//! Reading PNG files: the chunks before the picture, and the way from the
//! compressed data to samples.

use std::borrow::Cow;

use super::super::deflate::zlib_expand;
use super::chunks::{is_critical, Chunk, ChunkReader};
use super::{check_size, filters, IccProfile, Layout, PngInfo, PngPicture};
use crate::media::{Colour, PixelAspect};
use crate::{Error, Result};

/// An ICC profile that expands to more than this is left out.
const MAX_PROFILE: usize = 16 << 20;

/// Some writers put a few bytes too many behind the last row. More than this
/// is an error.
const SPARE: usize = 1 << 16;

/// The still picture of a PNG file, and what the file says about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PngImage {
    pub picture: PngPicture,
    pub info: PngInfo,
}

/// Decode the still picture of a PNG file. Of an animated one this is the
/// picture for programs that cannot show animations.
pub fn decode(data: &[u8]) -> Result<PngImage> {
    let mut reader = PngReader::new(data)?;
    let picture = reader.still()?;
    Ok(PngImage { picture, info: reader.info })
}

/// A PNG file whose first chunks have been read.
pub struct PngReader<'a> {
    /// What follows the first `IDAT` chunk or the first `fcTL` chunk.
    pub(super) chunks: ChunkReader<'a>,
    /// The first chunk that belongs to a picture.
    pub(super) next: Option<Chunk<'a>>,
    pub(super) format: Format,
    info: PngInfo,
    /// Frames and plays, from `acTL`.
    pub(super) animation: Option<(u32, u32)>,
    /// What the animation has shown so far.
    pub(super) canvas: Option<super::animation::Canvas>,
}

impl<'a> PngReader<'a> {
    /// Read everything in front of the first picture.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let mut chunks = ChunkReader::new(data)?;
        let first = chunks.next()?.filter(|chunk| &chunk.kind == b"IHDR");
        let first = first.ok_or_else(|| broken("the first chunk is not IHDR"))?;
        let mut format = Format::new(Header::parse(first.data)?);
        let mut info = PngInfo::default();
        let mut animation = None;
        let next = loop {
            let Some(chunk) = chunks.next()? else {
                return Err(broken("there is no picture"));
            };
            match &chunk.kind {
                b"IDAT" | b"fcTL" => break chunk,
                b"PLTE" => format.read_palette(chunk.data)?,
                b"tRNS" => format.read_transparency(chunk.data),
                b"acTL" => animation = read_animation(chunk.data),
                b"IEND" => return Err(broken("there is no picture")),
                _ if is_critical(chunk.kind) => {
                    return Err(broken(&format!("an unknown {} chunk", chunk.name())));
                }
                _ => read_info(&chunk, &mut info),
            }
        };
        if format.header.colour == ColourType::Palette && format.palette.is_none() {
            return Err(broken("there is no palette"));
        }
        Ok(PngReader { chunks, next: Some(next), format, info, animation, canvas: None })
    }

    pub fn width(&self) -> u32 {
        self.format.header.width
    }

    pub fn height(&self) -> u32 {
        self.format.header.height
    }

    /// The channels and the depth of the still picture's samples.
    pub fn layout(&self) -> (Layout, u8) {
        (self.format.layout(), self.format.depth())
    }

    pub fn info(&self) -> &PngInfo {
        &self.info
    }

    /// How many pictures an animated file has, and how often to show them
    /// all, where 0 is for ever. `None` for a file with only a still picture.
    pub fn animation(&self) -> Option<(u32, u32)> {
        self.animation
    }

    /// Decode the still picture. Call this before the first
    /// [`next_frame`](Self::next_frame), or not at all.
    pub fn still(&mut self) -> Result<PngPicture> {
        let mut chunks = self.chunks.clone();
        let mut parts = Vec::new();
        if let Some(Chunk { kind: [b'I', b'D', b'A', b'T'], data }) = &self.next {
            parts.push(*data);
        }
        // Clause 5.6: the IDAT chunks follow each other directly.
        while let Some(chunk) = chunks.next()? {
            match &chunk.kind {
                b"IDAT" => parts.push(chunk.data),
                b"IEND" => break,
                _ if !parts.is_empty() => break,
                _ => {}
            }
        }
        if parts.is_empty() {
            return Err(broken("there is no picture"));
        }
        self.format.decode(self.width(), self.height(), &joined(&parts))
    }
}

/// The data of one picture, which may be spread over chunks (clause 10.1).
pub(super) fn joined<'a>(parts: &[&'a [u8]]) -> Cow<'a, [u8]> {
    match parts {
        [part] => Cow::Borrowed(part),
        _ => Cow::Owned(parts.concat()),
    }
}

pub(super) fn broken(what: &str) -> Error {
    Error::Decode(format!("broken PNG file: {what}"))
}

/// Clause 11.2.1, table 11.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColourType {
    Gray,
    Rgb,
    Palette,
    GrayAlpha,
    Rgba,
}

#[derive(Debug, Clone, Copy)]
struct Header {
    width: u32,
    height: u32,
    /// Bits of a sample, or of an index into the palette.
    depth: u8,
    colour: ColourType,
    is_interlaced: bool,
}

impl Header {
    fn parse(data: &[u8]) -> Result<Header> {
        let Ok([w0, w1, w2, w3, h0, h1, h2, h3, depth, colour, compression, filter, interlace]) =
            <[u8; 13]>::try_from(data)
        else {
            return Err(broken("the IHDR chunk has a wrong size"));
        };
        let width = u32::from_be_bytes([w0, w1, w2, w3]);
        let height = u32::from_be_bytes([h0, h1, h2, h3]);
        check_size(width, height).map_err(Error::Decode)?;
        let (colour, depths): (_, &[u8]) = match colour {
            0 => (ColourType::Gray, &[1, 2, 4, 8, 16]),
            2 => (ColourType::Rgb, &[8, 16]),
            3 => (ColourType::Palette, &[1, 2, 4, 8]),
            4 => (ColourType::GrayAlpha, &[8, 16]),
            6 => (ColourType::Rgba, &[8, 16]),
            _ => return Err(broken(&format!("colour type {colour}"))),
        };
        if !depths.contains(&depth) {
            return Err(broken(&format!("{depth} bits with colour type {colour:?}")));
        }
        if compression != 0 || filter != 0 || interlace > 1 {
            return Err(broken("an unknown way to store the picture"));
        }
        Ok(Header { width, height, depth, colour, is_interlaced: interlace == 1 })
    }

    /// Samples per pixel in the file.
    fn channels(&self) -> usize {
        match self.colour {
            ColourType::Gray | ColourType::Palette => 1,
            ColourType::GrayAlpha => 2,
            ColourType::Rgb => 3,
            ColourType::Rgba => 4,
        }
    }

    /// Bytes of a row of `width` pixels (clause 7.2).
    fn row_size(&self, width: usize) -> usize {
        (width * self.channels() * usize::from(self.depth)).div_ceil(8)
    }

    /// Bytes from one pixel to the next, at least 1 (clause 9.2).
    fn pixel_size(&self) -> usize {
        (self.channels() * usize::from(self.depth)).div_ceil(8)
    }
}

/// Everything that turns data into samples. All pictures of an animation share
/// it.
#[derive(Debug, Clone)]
pub(super) struct Format {
    header: Header,
    /// Entries that the file does not have are black.
    palette: Option<Box<[[u8; 4]; 256]>>,
    /// The palette has entries that are not opaque.
    has_alpha: bool,
    /// The grey level, or red, green and blue, of transparent pixels.
    transparent: Option<[u16; 3]>,
}

/// One of the smaller pictures of an interlaced one (clause 8.1): the place of
/// its first pixel, and the steps to the next.
struct Pass {
    x: usize,
    y: usize,
    step_x: usize,
    step_y: usize,
}

const WHOLE: [Pass; 1] = [Pass { x: 0, y: 0, step_x: 1, step_y: 1 }];

const ADAM7: [Pass; 7] = [
    Pass { x: 0, y: 0, step_x: 8, step_y: 8 },
    Pass { x: 4, y: 0, step_x: 8, step_y: 8 },
    Pass { x: 0, y: 4, step_x: 4, step_y: 8 },
    Pass { x: 2, y: 0, step_x: 4, step_y: 4 },
    Pass { x: 0, y: 2, step_x: 2, step_y: 4 },
    Pass { x: 1, y: 0, step_x: 2, step_y: 2 },
    Pass { x: 0, y: 1, step_x: 1, step_y: 2 },
];

impl Pass {
    /// Pixels in a row, and rows. A pass without pixels has no rows either.
    fn size(&self, width: usize, height: usize) -> (usize, usize) {
        let across = width.saturating_sub(self.x).div_ceil(self.step_x);
        let down = height.saturating_sub(self.y).div_ceil(self.step_y);
        if across == 0 { (0, 0) } else { (across, down) }
    }
}

impl Format {
    fn new(header: Header) -> Format {
        Format { header, palette: None, has_alpha: false, transparent: None }
    }

    /// Clause 11.2.2.
    fn read_palette(&mut self, data: &[u8]) -> Result<()> {
        let (entries, rest) = data.as_chunks::<3>();
        let is_first = self.palette.is_none();
        if entries.is_empty() || entries.len() > 256 || !rest.is_empty() || !is_first {
            return Err(broken("an unsound palette"));
        }
        match self.header.colour {
            ColourType::Gray | ColourType::GrayAlpha => {
                return Err(broken("a grey picture with a palette"));
            }
            // Only advice for screens with few colours.
            ColourType::Rgb | ColourType::Rgba => return Ok(()),
            ColourType::Palette => {}
        }
        let mut palette = Box::new([[0, 0, 0, 255]; 256]);
        for (entry, &[r, g, b]) in palette.iter_mut().zip(entries) {
            *entry = [r, g, b, 255];
        }
        self.palette = Some(palette);
        Ok(())
    }

    /// Clause 11.3.1.1. An unsound chunk counts as none.
    fn read_transparency(&mut self, data: &[u8]) {
        let number = |i: usize| u16::from_be_bytes([data[2 * i], data[2 * i + 1]]);
        match (self.header.colour, data.len()) {
            (ColourType::Gray, 2) => self.transparent = Some([number(0); 3]),
            (ColourType::Rgb, 6) => self.transparent = Some([number(0), number(1), number(2)]),
            (ColourType::Palette, 1..=256) => {
                if let Some(palette) = &mut self.palette {
                    for (entry, &alpha) in palette.iter_mut().zip(data) {
                        entry[3] = alpha;
                    }
                    self.has_alpha = data.iter().any(|&alpha| alpha < 255);
                }
            }
            _ => {}
        }
    }

    pub fn layout(&self) -> Layout {
        match self.header.colour {
            ColourType::Gray if self.transparent.is_none() => Layout::Gray,
            ColourType::Gray | ColourType::GrayAlpha => Layout::GrayAlpha,
            ColourType::Rgb if self.transparent.is_none() => Layout::Rgb,
            ColourType::Palette if !self.has_alpha => Layout::Rgb,
            ColourType::Rgb | ColourType::Palette | ColourType::Rgba => Layout::Rgba,
        }
    }

    pub fn depth(&self) -> u8 {
        if self.header.depth == 16 { 16 } else { 8 }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.header.width, self.header.height)
    }

    /// Decode a picture of this size from its zlib stream.
    pub fn decode(&self, width: u32, height: u32, packed: &[u8]) -> Result<PngPicture> {
        let size = (width as usize, height as usize);
        let passes: &[Pass] = if self.header.is_interlaced { &ADAM7 } else { &WHOLE };
        let needed: usize = passes
            .iter()
            .map(|pass| {
                let (across, down) = pass.size(size.0, size.1);
                (1 + self.header.row_size(across)) * down
            })
            .sum();
        // The samples exist before anything of the picture's size is made.
        let mut raw = zlib_expand(packed, needed + SPARE)?;
        if raw.len() < needed {
            return Err(broken("the picture data ends too early"));
        }
        let layout = self.layout();
        let pixel = layout.channels() * usize::from(self.depth() / 8);
        let mut samples = vec![0u8; size.0 * size.1 * pixel];
        let mut rest = &mut raw[..];
        for pass in passes {
            let (across, down) = pass.size(size.0, size.1);
            let row_size = self.header.row_size(across);
            let own;
            (own, rest) = rest.split_at_mut((1 + row_size) * down);
            if down == 0 {
                continue;
            }
            let zeros = vec![0u8; row_size];
            let mut above = &zeros[..];
            let mut wide = vec![0u8; if self.header.is_interlaced { across * pixel } else { 0 }];
            for (i, row) in own.chunks_exact_mut(1 + row_size).enumerate() {
                let (kind, row) = row.split_first_mut().expect("a row has a filter type");
                if !filters::undo(*kind, row, above, self.header.pixel_size()) {
                    return Err(broken(&format!("filter type {kind}")));
                }
                above = row;
                let start = (pass.y + i * pass.step_y) * size.0 * pixel;
                let out = &mut samples[start..start + size.0 * pixel];
                if !self.header.is_interlaced {
                    self.widen(above, out);
                    continue;
                }
                self.widen(above, &mut wide);
                let places = out.chunks_exact_mut(pixel).skip(pass.x).step_by(pass.step_x);
                for (place, own) in places.zip(wide.chunks_exact(pixel)) {
                    place.copy_from_slice(own);
                }
            }
        }
        Ok(PngPicture { width, height, layout, depth: self.depth(), samples })
    }

    /// Turn a row as the file has it into the samples of a [`PngPicture`].
    fn widen(&self, row: &[u8], out: &mut [u8]) {
        let depth = usize::from(self.header.depth);
        if let Some(palette) = &self.palette {
            let indices = indices(row, depth);
            if self.has_alpha {
                for (pixel, index) in out.as_chunks_mut::<4>().0.iter_mut().zip(indices) {
                    *pixel = palette[usize::from(index)];
                }
            } else {
                for (pixel, index) in out.as_chunks_mut::<3>().0.iter_mut().zip(indices) {
                    let [r, g, b, _] = palette[usize::from(index)];
                    *pixel = [r, g, b];
                }
            }
            return;
        }
        if depth < 8 {
            // Clause 13.12: these factors widen without error.
            let factor = 255 / ((1u16 << depth) - 1) as u8;
            let indices = indices(row, depth);
            match self.transparent {
                None => {
                    for (sample, value) in out.iter_mut().zip(indices) {
                        *sample = value * factor;
                    }
                }
                Some([level, ..]) => {
                    for (pixel, value) in out.as_chunks_mut::<2>().0.iter_mut().zip(indices) {
                        let is_transparent = u16::from(value) == level;
                        *pixel = [value * factor, if is_transparent { 0 } else { 255 }];
                    }
                }
            }
            return;
        }
        match (self.transparent, depth, self.header.channels()) {
            (None, 8, _) => out.copy_from_slice(row),
            (None, _, _) => {
                for (out, &[high, low]) in
                    out.as_chunks_mut::<2>().0.iter_mut().zip(row.as_chunks::<2>().0)
                {
                    *out = [low, high];
                }
            }
            (Some(colour), 8, 1) => add_alpha::<1, 1, 2>(row, out, colour),
            (Some(colour), 8, _) => add_alpha::<1, 3, 4>(row, out, colour),
            (Some(colour), _, 1) => add_alpha::<2, 1, 2>(row, out, colour),
            (Some(colour), _, _) => add_alpha::<2, 3, 4>(row, out, colour),
        }
    }
}

/// Copy samples of `BYTES` bytes, `IN` to a pixel, and add an alpha that is 0
/// for pixels of one colour. `OUT` is `IN + 1`.
fn add_alpha<const BYTES: usize, const IN: usize, const OUT: usize>(
    row: &[u8],
    out: &mut [u8],
    colour: [u16; 3],
) {
    let samples = row.as_chunks::<BYTES>().0.as_chunks::<IN>().0;
    let pixels = out.as_chunks_mut::<BYTES>().0.as_chunks_mut::<OUT>().0;
    for (pixel, samples) in pixels.iter_mut().zip(samples) {
        let mut is_transparent = true;
        for i in 0..IN {
            let value = samples[i].iter().fold(0u16, |value, &byte| value << 8 | u16::from(byte));
            is_transparent &= value == colour[i];
            // The file has the high byte first.
            for (byte, own) in pixel[i].iter_mut().zip(samples[i].iter().rev()) {
                *byte = *own;
            }
        }
        pixel[IN] = [if is_transparent { 0 } else { 255 }; BYTES];
    }
}

/// The samples of a row with up to 8 bits each, the first in the highest bits
/// of its byte (clause 7.2). There may be a few more than the row has pixels.
fn indices(row: &[u8], depth: usize) -> impl Iterator<Item = u8> + '_ {
    let mask = (0xFFu16 >> (8 - depth)) as u8;
    row.iter().flat_map(move |&byte| {
        (0..8 / depth).map(move |i| byte >> (8 - depth - i * depth) & mask)
    })
}

/// Clause 11.3.6.1. A number of frames that cannot be is no animation.
fn read_animation(data: &[u8]) -> Option<(u32, u32)> {
    let (&[frames, plays], []) = data.as_chunks::<4>() else { return None };
    let frames = u32::from_be_bytes(frames);
    (frames > 0).then_some((frames, u32::from_be_bytes(plays)))
}

/// Keep what an ancillary chunk says, or nothing when it is not sound.
fn read_info(chunk: &Chunk<'_>, info: &mut PngInfo) {
    let (numbers, rest) = chunk.data.as_chunks::<4>();
    let number = |i: usize| u32::from_be_bytes(numbers[i]);
    match (&chunk.kind, chunk.data.len()) {
        // Clause 11.3.2.1.
        (b"cHRM", 32) => info.chromaticities = Some(std::array::from_fn(number)),
        // Clause 11.3.2.2. A gamma of 0 has no meaning.
        (b"gAMA", 4) => info.gamma = Some(number(0)).filter(|&gamma| gamma > 0),
        // Clause 11.3.2.3.
        (b"iCCP", _) => info.icc_profile = read_profile(chunk.data),
        // Clause 11.3.2.5.
        (b"sRGB", 1) => info.srgb_intent = Some(chunk.data[0]).filter(|&intent| intent < 4),
        // Clause 11.3.2.6. The samples are RGB, so the matrix must be 0.
        (b"cICP", 4) if chunk.data[2] == 0 && chunk.data[3] < 2 => {
            info.cicp = Some(Colour {
                primaries: chunk.data[0],
                transfer: chunk.data[1],
                matrix: 0,
                full_range: Some(chunk.data[3] == 1),
            });
        }
        // Clause 11.3.4.3: pixels per unit across and down, so a pixel is wide
        // where there are few of them.
        (b"pHYs", 9) if rest[0] < 2 => {
            info.pixel_aspect = PixelAspect::new(number(1).into(), number(0).into());
        }
        _ => {}
    }
}

/// A name, a zero byte, a method, which is 0, and a zlib stream.
fn read_profile(data: &[u8]) -> Option<IccProfile> {
    let end = data.iter().take(80).position(|&byte| byte == 0)?;
    let packed = data[end + 1..].strip_prefix(&[0])?;
    let expanded = zlib_expand(packed, MAX_PROFILE).ok()?;
    (end > 0).then(|| IccProfile { name: data[..end].to_vec(), data: expanded })
}
