//! TIFF, from Adobe's "TIFF, Revision 6.0" and the "TIFF Technical Notes" for
//! Deflate, floats and files of more than 4 GB. Reads the first picture of a file.

use super::fax::{self, Coding};
use super::{check_size, finished, from_float, lzw, narrowed, pack_bits, unpack_bits};
use super::{Pixels, Still, TiffPacking};
use crate::codec::deflate::{inflate, zlib_compress, Effort};
use crate::codec::jpeg::{self, Colours};
use crate::media::{PixelAspect, Rotation};
use crate::{Error, Result};

fn wrong(what: &str) -> Error {
    Error::Decode(format!("TIFF: {what}"))
}

pub fn is_tiff(data: &[u8]) -> bool {
    [&b"II*\0"[..], b"MM\0*", b"II+\0\x08\0\0\0", b"MM\0+\0\x08\0\0"].iter().any(|start| data.starts_with(start))
}

/// The fields that we know, by their numbers.
mod tag {
    pub const WIDTH: u16 = 256;
    pub const LENGTH: u16 = 257;
    pub const BITS: u16 = 258;
    pub const COMPRESSION: u16 = 259;
    pub const PHOTOMETRIC: u16 = 262;
    pub const FILL_ORDER: u16 = 266;
    pub const STRIP_OFFSETS: u16 = 273;
    pub const ORIENTATION: u16 = 274;
    pub const CHANNELS: u16 = 277;
    pub const ROWS_PER_STRIP: u16 = 278;
    pub const STRIP_COUNTS: u16 = 279;
    pub const X_RESOLUTION: u16 = 282;
    pub const Y_RESOLUTION: u16 = 283;
    pub const PLANAR: u16 = 284;
    pub const T4_OPTIONS: u16 = 292;
    pub const RESOLUTION_UNIT: u16 = 296;
    pub const PREDICTOR: u16 = 317;
    pub const COLOUR_MAP: u16 = 320;
    pub const TILE_WIDTH: u16 = 322;
    pub const TILE_LENGTH: u16 = 323;
    pub const TILE_OFFSETS: u16 = 324;
    pub const TILE_COUNTS: u16 = 325;
    pub const EXTRA: u16 = 338;
    pub const SAMPLE_FORMAT: u16 = 339;
    pub const JPEG_TABLES: u16 = 347;
    pub const SUBSAMPLING: u16 = 530;
    pub const BLACK_AND_WHITE: u16 = 532;
}

/// The file with the order of its bytes.
#[derive(Clone, Copy)]
struct File<'a> {
    data: &'a [u8],
    is_little: bool,
}

impl File<'_> {
    /// The number in so many bytes.
    fn number(&self, at: usize, size: usize) -> Option<u64> {
        let bytes = self.data.get(at..at.checked_add(size)?)?;
        let join = |sum: u64, &byte: &u8| sum << 8 | u64::from(byte);
        Some(if self.is_little { bytes.iter().rev().fold(0, join) } else { bytes.iter().fold(0, join) })
    }
}

/// One field: where its values are, and how large each is.
struct Field {
    tag: u16,
    size: usize,
    count: usize,
    at: usize,
}

struct Fields<'a> {
    file: File<'a>,
    fields: Vec<Field>,
}

impl<'a> Fields<'a> {
    fn read(data: &'a [u8]) -> Result<Fields<'a>> {
        if !is_tiff(data) {
            return Err(wrong("the file starts with something else"));
        }
        let file = File { data, is_little: data[0] == b'I' };
        let cut = || wrong("the file ends in its header");
        // Files of more than 4 GB have wider numbers.
        let is_big = file.number(2, 2) == Some(43);
        let (at, word, entry) = if is_big { (8, 8, 20) } else { (4, 4, 12) };
        let start = file.number(at, word).ok_or_else(cut)? as usize;
        let count_size = if is_big { 8 } else { 2 };
        let count = file.number(start, count_size).ok_or_else(cut)?.min(4096) as usize;
        let mut fields = Vec::new();
        for i in 0..count {
            let at = start + count_size + i * entry;
            let (Some(tag), Some(kind)) = (file.number(at, 2), file.number(at + 2, 2)) else { break };
            let size = match kind {
                1 | 2 | 6 | 7 => 1,
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 | 16 | 17 | 18 => 8,
                _ => continue,
            };
            let Some(count) = file.number(at + 4, word) else { break };
            // Values that fit stand here, and others where this says.
            let here = at + 4 + word;
            let is_here = count.saturating_mul(size) <= word as u64;
            let at = if is_here { Some(here as u64) } else { file.number(here, word) };
            let Some(at) = at else { break };
            // More than the file has are as many as it has.
            let count = count.min(data.len() as u64 / size) as usize;
            fields.push(Field { tag: tag as u16, size: size as usize, count, at: at as usize });
        }
        Ok(Fields { file, fields })
    }

    fn field(&self, tag: u16) -> Option<&Field> {
        self.fields.iter().find(|field| field.tag == tag)
    }

    fn all(&self, tag: u16) -> Vec<u64> {
        let Some(field) = self.field(tag) else { return Vec::new() };
        let value = |i: usize| self.file.number(field.at.checked_add(i * field.size)?, field.size);
        (0..field.count).map_while(value).collect()
    }

    fn first(&self, tag: u16) -> Option<u64> {
        let field = self.field(tag)?;
        self.file.number(field.at, field.size)
    }

    fn or(&self, tag: u16, usual: u64) -> u64 {
        self.first(tag).unwrap_or(usual)
    }

    fn ratio(&self, tag: u16) -> Option<(u32, u32)> {
        let field = self.field(tag).filter(|field| field.size == 8 && field.count > 0)?;
        let number = |at: usize| self.file.number(at, 4).map(|value| value as u32);
        Some((number(field.at)?, number(field.at + 4)?))
    }

    /// Which samples are black and white, or no colour and most of one, for luma and
    /// the two of chroma, if it isn't 0 and 255 or 128 and 255.
    fn range(&self) -> Option<[(f32, f32); 3]> {
        let field = self.field(tag::BLACK_AND_WHITE).filter(|field| field.size == 8 && field.count >= 6)?;
        let ratio = |i: usize| {
            let part = |at: usize| self.file.number(field.at + i * 8 + at, 4).map(|value| value as f32);
            Some(part(0)? / part(4)?.max(1.0))
        };
        let [mut luma, blue, red] = [(ratio(0)?, ratio(1)?), (ratio(2)?, ratio(3)?), (ratio(4)?, ratio(5)?)];
        // ffmpeg's files say 15, but have the 16 of video.
        if luma == (15.0, 235.0) {
            luma.0 = 16.0;
        }
        let is_usual = luma == (0.0, 255.0) && [blue, red].iter().all(|&range| range == (128.0, 255.0));
        let makes_sense = [luma, blue, red].iter().all(|(black, white)| white - black >= 1.0);
        (makes_sense && !is_usual).then_some([luma, blue, red])
    }

    fn bytes(&self, tag: u16) -> &'a [u8] {
        let data = self.file.data;
        let range = |field: &Field| data.get(field.at..field.at.checked_add(field.count)?);
        self.field(tag).filter(|field| field.size == 1).and_then(range).unwrap_or(&[])
    }
}

/// What the samples of a pixel mean.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Photometric {
    WhiteIsZero,
    BlackIsZero,
    Rgb,
    Palette,
    Cmyk,
    YCbCr,
}

/// How the samples are stored, which is the same in every strip and tile.
struct Layout<'a> {
    compression: u64,
    photometric: Photometric,
    bits: usize,
    is_float: bool,
    is_signed: bool,
    /// Samples that stand together: all of a pixel, or one with planes.
    channels: usize,
    predictor: u64,
    /// How many pixels share chroma.
    chroma: (usize, usize),
    /// Whether the lowest bit of a byte is the first.
    is_reversed: bool,
    t4_options: u64,
    jpeg_tables: &'a [u8],
    is_little: bool,
}

pub fn decode(data: &[u8]) -> Result<Still> {
    let fields = Fields::read(data)?;
    let (width, height) =
        check_size("TIFF", fields.or(tag::WIDTH, 0), fields.or(tag::LENGTH, 0))?;
    let channels = fields.or(tag::CHANNELS, 1) as usize;
    let bits = fields.all(tag::BITS);
    let bits_of_all = bits.first().copied().unwrap_or(1);
    let photometric = match fields.first(tag::PHOTOMETRIC) {
        Some(0) => Photometric::WhiteIsZero,
        // Without the field, what most files have.
        Some(1 | 4) => Photometric::BlackIsZero,
        None if channels < 3 => Photometric::BlackIsZero,
        Some(2) | None => Photometric::Rgb,
        Some(3) => Photometric::Palette,
        Some(5) => Photometric::Cmyk,
        Some(6) => Photometric::YCbCr,
        Some(other) => return Err(wrong(&format!("pictures of kind {other} are not supported"))),
    };
    let colours = match photometric {
        Photometric::WhiteIsZero | Photometric::BlackIsZero | Photometric::Palette => 1,
        Photometric::Rgb | Photometric::YCbCr => 3,
        Photometric::Cmyk => 4,
    };
    let is_known = matches!(bits_of_all, 1 | 2 | 4 | 8 | 16 | 32);
    let format = fields.or(tag::SAMPLE_FORMAT, 1);
    let is_float = format == 3 && matches!(bits_of_all, 16 | 32);
    if !is_known || bits.iter().any(|&bits| bits != bits_of_all) || !(is_float || matches!(format, 1 | 2 | 4)) {
        return Err(wrong(&format!("samples of {bits:?} bits are not supported")));
    }
    if !(colours..=16).contains(&channels) {
        return Err(wrong(&format!("{channels} samples a pixel")));
    }
    let has_planes = fields.or(tag::PLANAR, 1) == 2 && channels > 1;
    let chroma = fields.all(tag::SUBSAMPLING);
    let chroma = |i: usize| chroma.get(i).copied().unwrap_or(2).clamp(1, 4) as usize;
    let compression = fields.or(tag::COMPRESSION, 1);
    let layout = Layout {
        compression,
        photometric,
        bits: bits_of_all as usize,
        is_float,
        is_signed: format == 2,
        channels: if has_planes { 1 } else { channels },
        predictor: fields.or(tag::PREDICTOR, 1),
        // JPEG says it on its own.
        chroma: if photometric == Photometric::YCbCr && compression != 7 && !has_planes {
            (chroma(0), chroma(1))
        } else {
            (1, 1)
        },
        is_reversed: fields.or(tag::FILL_ORDER, 1) == 2,
        t4_options: fields.or(tag::T4_OPTIONS, 0),
        jpeg_tables: fields.bytes(tag::JPEG_TABLES),
        is_little: fields.file.is_little,
    };
    // Tiles, or strips, which are tiles as wide as the picture.
    let is_tiled = fields.first(tag::TILE_WIDTH).is_some();
    let (offsets, counts, across, down) = if is_tiled {
        (tag::TILE_OFFSETS, tag::TILE_COUNTS, fields.or(tag::TILE_WIDTH, 0), fields.or(tag::TILE_LENGTH, 0))
    } else {
        let rows = fields.or(tag::ROWS_PER_STRIP, height as u64).clamp(1, height as u64);
        (tag::STRIP_OFFSETS, tag::STRIP_COUNTS, width as u64, rows)
    };
    let (across, down) = check_size("TIFF", across, down)?;
    let (offsets, counts) = (fields.all(offsets), fields.all(counts));
    let columns = width.div_ceil(across);
    let in_plane = columns * height.div_ceil(down);
    // Samples of 8 bits, or indices of up to 16, for the whole picture. A file
    // without data has none.
    let is_there = offsets.iter().any(|&offset| offset > 0 && offset < data.len() as u64);
    if !is_there {
        return Err(wrong("no pixels"));
    }
    let mut samples = vec![0_u16; width * height * channels];
    let mut has_any = false;
    for (i, &offset) in offsets.iter().enumerate().take(in_plane * channels.max(1)) {
        let (plane, i) = if has_planes { (i / in_plane, i % in_plane) } else { (0, i) };
        if i >= in_plane || plane >= channels {
            break;
        }
        let place = (i % columns * across, i / columns * down);
        // Strips may end with the picture, tiles go on behind it.
        let rows = if is_tiled { down } else { down.min(height - place.1) };
        let from = usize::try_from(offset).unwrap_or(usize::MAX);
        let stored = data.get(from..).unwrap_or(&[]);
        // Some old files don't say how long a strip is.
        let count = counts.get(i + plane * in_plane).copied().unwrap_or(u64::MAX);
        let stored = &stored[..usize::try_from(count).unwrap_or(usize::MAX).min(stored.len())];
        let Some(part) = layout.part(stored, across, rows)? else { continue };
        has_any = true;
        let wide = across.min(width - place.0);
        for (y, row) in part.chunks_exact(across * layout.channels).enumerate() {
            let Some(out) = samples.get_mut((place.1 + y) * width * channels..) else { break };
            if place.1 + y >= height {
                break;
            }
            let out = &mut out[place.0 * channels..][..wide * channels];
            if has_planes {
                out[plane..].iter_mut().step_by(channels).zip(row).for_each(|(out, &sample)| *out = sample);
            } else {
                out.copy_from_slice(&row[..wide * channels]);
            }
        }
    }
    if !has_any {
        return Err(wrong("the file ends before its pixels do"));
    }

    let extra = fields.all(tag::EXTRA);
    let has_alpha = channels > colours && matches!(extra.first(), Some(1 | 2));
    let map = fields.all(tag::COLOUR_MAP);
    let third = map.len() / 3;
    // Some programs write 8 bits where there should be 16.
    let is_narrow = map.iter().all(|&value| value < 256);
    let is_grey = matches!(photometric, Photometric::WhiteIsZero | Photometric::BlackIsZero);
    let out_channels = if has_alpha { 4 } else if is_grey { 1 } else { 3 };
    // JPEG has the whole range, whatever stands here.
    let range = fields.range().filter(|_| photometric == Photometric::YCbCr && compression != 7);
    if let Some(ranges) = range {
        let steps = [(0.0, 255.0), (128.0, 127.0), (128.0, 127.0)];
        let tables = [0, 1, 2].map(|i| {
            let ((black, white), (start, length)) = (ranges[i], steps[i]);
            let whole = |sample: u8| start + (f32::from(sample) - black) * length / (white - black);
            (0..=255).map(|sample| from_float(whole(sample) / 255.0)).collect::<Vec<u8>>()
        });
        for pixel in samples.chunks_exact_mut(channels) {
            for (sample, table) in pixel.iter_mut().zip(&tables) {
                *sample = table[usize::from(*sample)].into();
            }
        }
    }
    let mut out = Vec::with_capacity(width * height * out_channels);
    for pixel in samples.chunks_exact(channels) {
        let part = |i: usize| pixel[i] as u8;
        let colour = match photometric {
            Photometric::WhiteIsZero => [255 - part(0); 3],
            Photometric::BlackIsZero => [part(0); 3],
            Photometric::Rgb => [part(0), part(1), part(2)],
            Photometric::Palette => {
                let index = usize::from(pixel[0]);
                [0, 1, 2].map(|i| {
                    let value = if index < third { map[i * third + index] as u32 } else { 0 };
                    if is_narrow { value as u8 } else { narrowed(value, 65_535) }
                })
            }
            Photometric::Cmyk => from_ink([part(0), part(1), part(2), part(3)]),
            Photometric::YCbCr => from_ycbcr([part(0), part(1), part(2)]),
        };
        let colour = [colour[0], colour[1], colour[2], if has_alpha { part(colours) } else { 255 }];
        out.extend_from_slice(&colour[..out_channels]);
    }
    let rotation = match fields.or(tag::ORIENTATION, 1) {
        1 => Rotation::None,
        3 => Rotation::Half,
        6 => Rotation::Clockwise90,
        8 => Rotation::Clockwise270,
        _ => Rotation::Unsupported,
    };
    let resolution = (fields.ratio(tag::X_RESOLUTION), fields.ratio(tag::Y_RESOLUTION));
    Ok(Still {
        picture: finished(width, height, out_channels, out),
        rotation,
        pixel_aspect: match resolution {
            // Many to an inch are narrow ones.
            (Some((x, x_by)), Some((y, y_by))) => {
                PixelAspect::new(u64::from(y) * u64::from(x_by), u64::from(x) * u64::from(y_by))
            }
            _ => None,
        },
    })
}

/// 255 is all of an ink.
fn from_ink([cyan, magenta, yellow, black]: [u8; 4]) -> [u8; 3] {
    let light = 255 - u32::from(black);
    [cyan, magenta, yellow].map(|ink| (((255 - u32::from(ink)) * light + 127) / 255) as u8)
}

/// Full range with the weights of ITU-R BT.601, as JPEG has it.
fn from_ycbcr([y, blue, red]: [u8; 3]) -> [u8; 3] {
    let (y, blue, red) = (i32::from(y) << 16, i32::from(blue) - 128, i32::from(red) - 128);
    [y + 91_881 * red, y - 22_554 * blue - 46_802 * red, y + 116_130 * blue]
        .map(|value| ((value + (1 << 15)) >> 16).clamp(0, 255) as u8)
}

impl Layout<'_> {
    /// The samples of a strip or tile, or nothing if the data is not there. What is
    /// missing at the end of it is black.
    fn part(&self, stored: &[u8], width: usize, height: usize) -> Result<Option<Vec<u16>>> {
        if stored.is_empty() {
            return Ok(None);
        }
        let flipped: Vec<u8>;
        let stored = if self.is_reversed && self.compression != 7 {
            flipped = stored.iter().map(|byte| byte.reverse_bits()).collect();
            &flipped[..]
        } else {
            stored
        };
        if self.compression == 7 {
            return self.jpeg(stored, width, height).map(Some);
        }
        if let 2..=4 = self.compression {
            if self.bits != 1 || self.channels != 1 {
                return Err(wrong("fax coding for more than black and white"));
            }
            let coding = match self.compression {
                2 => Coding::Rows,
                3 => Coding::T4 { has_two_dimensions: self.t4_options & 1 != 0 },
                _ => Coding::T6,
            };
            let mut dots = fax::decode(stored, coding, width, height);
            // Black is a bit that is set, whatever that means in the end.
            dots.iter_mut().for_each(|dot| *dot *= 255);
            return Ok(Some(dots.into_iter().map(u16::from).collect()));
        }
        let (across, down) = self.chroma;
        // The bytes of a row, or with shared chroma of as many rows as share it.
        let (row, rows) = if (across, down) == (1, 1) {
            ((width * self.channels * self.bits).div_ceil(8), height)
        } else {
            if self.bits != 8 {
                return Err(wrong("YCbCr with other samples than 8 bits"));
            }
            (width.div_ceil(across) * (across * down + 2), height.div_ceil(down))
        };
        let length = row * rows;
        let mut bytes = match self.compression {
            1 => stored[..length.min(stored.len())].to_vec(),
            5 if stored.starts_with(&[0]) && stored.get(1).is_some_and(|byte| byte & 1 != 0) => {
                return Err(wrong("LZW of versions before 5.0 is not supported"));
            }
            5 => lzw::expand(stored, length),
            8 | 32_946 => {
                // The checksum is missing in some files, and nobody looks at it.
                let stored = stored.get(2..).unwrap_or(&[]);
                inflate(stored, length)?.data
            }
            32_773 => {
                let mut out = vec![0; length];
                unpack_bits(stored, &mut out);
                out
            }
            other => return Err(wrong(&format!("compression {other} is not supported"))),
        };
        bytes.resize(length, 0);
        if (across, down) != (1, 1) {
            return Ok(Some(spread(&bytes, (across, down), width, height)));
        }
        for row in bytes.chunks_exact_mut(row.max(1)) {
            self.undo_prediction(row, width);
        }
        let mut out = Vec::with_capacity(width * height * self.channels);
        for row in bytes.chunks_exact(row.max(1)) {
            self.samples(row, width * self.channels, &mut out);
        }
        Ok(Some(out))
    }

    fn undo_prediction(&self, row: &mut [u8], width: usize) {
        let channels = self.channels;
        match (self.predictor, self.bits) {
            (2, 8) => (channels..row.len()).for_each(|i| row[i] = row[i].wrapping_add(row[i - channels])),
            (2, 16 | 32) => {
                // Differences of whole samples, in the order of the file's bytes.
                let size = self.bits / 8;
                for at in (channels * size..row.len()).step_by(size) {
                    let mut carry = 0;
                    for i in 0..size {
                        let i = at + if self.is_little { i } else { size - 1 - i };
                        let sum = u16::from(row[i]) + u16::from(row[i - channels * size]) + carry;
                        row[i] = sum as u8;
                        carry = sum >> 8;
                    }
                }
            }
            (3, 16 | 32) => {
                // Differences of bytes, with all first bytes of the floats in front,
                // then all second ones, from the highest on.
                (channels..row.len()).for_each(|i| row[i] = row[i].wrapping_add(row[i - channels]));
                let size = self.bits / 8;
                let mixed = row.to_vec();
                let count = width * channels;
                for i in 0..count {
                    for byte in 0..size {
                        let to = if self.is_little { size - 1 - byte } else { byte };
                        row[i * size + to] = mixed[byte * count + i];
                    }
                }
            }
            _ => {}
        }
    }

    /// Samples of any size in 8 bits, but for indices, which stay.
    fn samples(&self, row: &[u8], count: usize, out: &mut Vec<u16>) {
        let is_index = self.photometric == Photometric::Palette;
        let flip = |value: u16, top: u16| if self.is_signed { value ^ top } else { value };
        match self.bits {
            8 => out.extend(row[..count].iter().map(|&value| flip(value.into(), 0x80))),
            16 => {
                let read = if self.is_little { u16::from_le_bytes } else { u16::from_be_bytes };
                out.extend(row.as_chunks::<2>().0[..count].iter().map(|&pair| {
                    let value = read(pair);
                    if self.is_float {
                        from_float(half(value)).into()
                    } else if is_index {
                        value
                    } else {
                        narrowed(flip(value, 0x8000).into(), 65_535).into()
                    }
                }));
            }
            32 => {
                let read = if self.is_little { u32::from_le_bytes } else { u32::from_be_bytes };
                out.extend(row.as_chunks::<4>().0[..count].iter().map(|&bytes| {
                    let value = read(bytes);
                    let sample = if self.is_float {
                        from_float(f32::from_bits(value))
                    } else {
                        narrowed(flip((value >> 16) as u16, 0x8000).into(), 65_535)
                    };
                    u16::from(sample)
                }));
            }
            bits => {
                let most = (1_u32 << bits) - 1;
                out.extend((0..count).map(|i| {
                    let shift = 8 - bits - i * bits % 8;
                    let value = u32::from(row[i * bits / 8]) >> shift & most;
                    if is_index { value as u16 } else { narrowed(value, most).into() }
                }));
            }
        }
    }

    /// A strip or tile that is a JPEG file, but for tables that all of them share.
    fn jpeg(&self, stored: &[u8], width: usize, height: usize) -> Result<Vec<u16>> {
        let mut file = Vec::with_capacity(self.jpeg_tables.len() + stored.len());
        // One start and one end for both.
        match self.jpeg_tables.strip_suffix(&[0xFF, 0xD9]) {
            Some(tables) if tables.len() > 2 => {
                file.extend_from_slice(tables);
                file.extend_from_slice(stored.get(2..).unwrap_or(&[]));
            }
            _ => file.extend_from_slice(stored),
        }
        let mut picture = jpeg::decode(&file)?.picture;
        let channels = self.channels;
        // It is the TIFF file that says what the samples are.
        picture.colours = match (self.photometric, picture.components.len()) {
            (Photometric::Rgb, 3) => Colours::Rgb,
            (_, 1) => Colours::Gray,
            (_, 3) => Colours::YCbCr,
            (Photometric::Cmyk, 4) => {
                // The other way round than in JPEG files: 255 is all of an ink.
                let samples = picture.components.iter_mut().flat_map(|component| &mut component.samples);
                samples.for_each(|sample| *sample = 255 - *sample);
                Colours::Cmyk
            }
            _ => return Err(wrong("JPEG with other channels than the file")),
        };
        let picture = if channels == 1 { picture.into_picture()? } else { picture.to_rgb()? };
        let stored = if channels == 1 { 1 } else { 3 };
        let mut out = vec![0; width * height * channels];
        let wide = width.min(picture.width as usize);
        for y in 0..height.min(picture.height as usize) {
            let row = picture.row(0, y)[..wide * stored].chunks_exact(stored);
            for (out, pixel) in out[y * width * channels..].chunks_exact_mut(channels).zip(row) {
                out.iter_mut().zip(pixel).for_each(|(out, &sample)| *out = sample.into());
                match (self.photometric, &mut *out) {
                    (Photometric::YCbCr, [y, blue, red]) => {
                        [*y, *blue, *red] = to_ycbcr([*y, *blue, *red]);
                    }
                    // No black, and as much of the inks as takes the light away.
                    (Photometric::Cmyk, [inks @ .., _]) => inks.iter_mut().for_each(|ink| *ink = 255 - *ink),
                    _ => {}
                }
            }
        }
        Ok(out)
    }
}

/// Back to what the other kinds of compression have, so that all go the same way.
fn to_ycbcr(pixel: [u16; 3]) -> [u16; 3] {
    let [red, green, blue] = pixel.map(i32::from);
    let y = 19_595 * red + 38_470 * green + 7_471 * blue;
    let blueness = -11_059 * red - 21_709 * green + 32_768 * blue + (128 << 16);
    let redness = 32_768 * red - 27_439 * green - 5_329 * blue + (128 << 16);
    [y, blueness, redness].map(|value| ((value + (1 << 15)) >> 16).clamp(0, 255) as u16)
}

/// Blocks of luma, each with the two samples of chroma that belong to them, as
/// three samples for every pixel.
fn spread(bytes: &[u8], (across, down): (usize, usize), width: usize, height: usize) -> Vec<u16> {
    let size = across * down + 2;
    let row = width.div_ceil(across) * size;
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let blocks = &bytes[y / down * row..][..row];
        for x in 0..width {
            let block = &blocks[x / across * size..][..size];
            let luma = block[y % down * across + x % across];
            out.extend([luma, block[size - 2], block[size - 1]].map(u16::from));
        }
    }
    out
}

/// A float of 16 bits (IEEE 754, binary16).
fn half(bits: u16) -> f32 {
    let sign = if bits >> 15 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023));
    sign * match exponent {
        0 => fraction * 2.0_f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + fraction / 1024.0) * 2.0_f32.powi(exponent - 15),
    }
}

/// Strips are of about so many bytes before they are packed.
const STRIP: usize = 1 << 16;

pub fn encode(
    pixels: &Pixels,
    packing: TiffPacking,
    aspect: Option<PixelAspect>,
) -> Result<Vec<u8>> {
    let Pixels { width, height, channels, ref samples } = *pixels;
    let row = width * channels;
    let rows = (STRIP / row.max(1)).clamp(1, height);
    // Where there are strings to be found, differences make more of them.
    let has_differences = matches!(packing, TiffPacking::Lzw | TiffPacking::Deflate);
    let mut out = b"II*\0\0\0\0\0".to_vec();
    let (mut offsets, mut counts) = (Vec::new(), Vec::new());
    for strip in samples.chunks(rows * row) {
        let mut differences;
        let strip = if has_differences {
            differences = strip.to_vec();
            for row in differences.chunks_exact_mut(row) {
                (channels..row.len()).rev().for_each(|i| row[i] = row[i].wrapping_sub(row[i - channels]));
            }
            &differences[..]
        } else {
            strip
        };
        let start = out.len();
        match packing {
            TiffPacking::None => out.extend_from_slice(strip),
            // Runs end with the row.
            TiffPacking::PackBits => strip.chunks_exact(row).for_each(|row| pack_bits(row, &mut out)),
            TiffPacking::Lzw => out.extend(lzw::pack(strip)),
            TiffPacking::Deflate => out.extend(zlib_compress(strip, Effort::Normal)),
        }
        offsets.push(start as u32);
        counts.push((out.len() - start) as u32);
        // Everything starts at an even place.
        out.resize(out.len().next_multiple_of(2), 0);
    }
    if out.len() > u32::MAX as usize - (1 << 20) {
        return Err(Error::Encode(format!("a TIFF file cannot hold {width}x{height}")));
    }
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    const RATIONAL: u16 = 5;
    let compression = match packing {
        TiffPacking::None => 1,
        TiffPacking::Lzw => 5,
        TiffPacking::Deflate => 8,
        TiffPacking::PackBits => 32_773,
    };
    // Wide pixels are fewer to an inch across.
    let aspect = aspect.unwrap_or(PixelAspect::SQUARE);
    let (wide, high) = (aspect.width(), aspect.height());
    let resolution = |by: u32| vec![by.saturating_mul(72), 1];
    let mut fields: Vec<(u16, u16, Vec<u32>)> = vec![
        (tag::WIDTH, LONG, vec![width as u32]),
        (tag::LENGTH, LONG, vec![height as u32]),
        (tag::BITS, SHORT, vec![8; channels]),
        (tag::COMPRESSION, SHORT, vec![compression]),
        (tag::PHOTOMETRIC, SHORT, vec![if channels == 1 { 1 } else { 2 }]),
        (tag::STRIP_OFFSETS, LONG, offsets),
        (tag::CHANNELS, SHORT, vec![channels as u32]),
        (tag::ROWS_PER_STRIP, LONG, vec![rows as u32]),
        (tag::STRIP_COUNTS, LONG, counts),
        (tag::X_RESOLUTION, RATIONAL, resolution(high)),
        (tag::Y_RESOLUTION, RATIONAL, resolution(wide)),
        // To an inch, or only one against the other.
        (tag::RESOLUTION_UNIT, SHORT, vec![if wide == high { 2 } else { 1 }]),
    ];
    if has_differences {
        fields.push((tag::PREDICTOR, SHORT, vec![2]));
    }
    if channels == 4 {
        // Alpha that the colours are not multiplied with.
        fields.push((tag::EXTRA, SHORT, vec![2]));
    }
    let start = out.len();
    out[4..8].copy_from_slice(&(start as u32).to_le_bytes());
    out.extend((fields.len() as u16).to_le_bytes());
    // Behind the fields and the 0 for no other picture.
    let mut behind = start + 2 + fields.len() * 12 + 4;
    let mut values_behind = Vec::new();
    for (tag, kind, values) in fields {
        let values_of = |values: &[u32]| -> Vec<u8> {
            if kind == SHORT {
                values.iter().flat_map(|&value| (value as u16).to_le_bytes()).collect()
            } else {
                values.iter().flat_map(|value| value.to_le_bytes()).collect()
            }
        };
        let count = if kind == RATIONAL { values.len() / 2 } else { values.len() } as u32;
        out.extend([tag, kind].iter().flat_map(|value| value.to_le_bytes()));
        out.extend(count.to_le_bytes());
        let mut bytes = values_of(&values);
        if bytes.len() <= 4 {
            bytes.resize(4, 0);
            out.extend(bytes);
        } else {
            out.extend((behind as u32).to_le_bytes());
            bytes.resize(bytes.len().next_multiple_of(2), 0);
            behind += bytes.len();
            values_behind.extend(bytes);
        }
    }
    out.extend([0; 4]);
    out.extend(values_behind);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file with these fields, all of one value of 4 bytes or fewer, and the pixels
    /// at byte 8.
    fn file(is_little: bool, fields: &[(u16, u32)], pixels: &[u8]) -> Vec<u8> {
        let short = |value: u16| if is_little { value.to_le_bytes() } else { value.to_be_bytes() };
        let long = |value: u32| if is_little { value.to_le_bytes() } else { value.to_be_bytes() };
        let mut out = if is_little { b"II*\0".to_vec() } else { b"MM\0*".to_vec() };
        out.extend(long(8 + pixels.len() as u32));
        out.extend(pixels);
        out.extend(short(fields.len() as u16 + 2));
        let more = [(tag::STRIP_OFFSETS, 8), (tag::STRIP_COUNTS, pixels.len() as u32)];
        for &(tag, value) in fields.iter().chain(&more) {
            out.extend([short(tag), short(4)].concat());
            out.extend([long(1), long(value)].concat());
        }
        out.extend([0; 4]);
        out
    }

    fn samples(file: &[u8]) -> Vec<u8> {
        decode(file).unwrap().picture.planes.remove(0)
    }

    #[test]
    fn samples_of_every_size() {
        let of = |bits: u32, more: &[(u16, u32)], pixels: &[u8]| {
            let mut fields = vec![(tag::WIDTH, 2), (tag::LENGTH, 1), (tag::BITS, bits)];
            fields.extend(more);
            samples(&file(true, &fields, pixels))
        };
        assert_eq!(of(1, &[], &[0x40]), [0, 255]);
        assert_eq!(of(1, &[(tag::PHOTOMETRIC, 0)], &[0x40]), [255, 0]);
        assert_eq!(of(4, &[], &[0x3F]), [51, 255]);
        assert_eq!(of(16, &[], &[0, 0x80, 0xFF, 0xFF]), [128, 255]);
        let floats = [0.5_f32, 2.0].map(f32::to_le_bytes).concat();
        assert_eq!(of(32, &[(tag::SAMPLE_FORMAT, 3)], &floats), [128, 255]);
        assert_eq!(of(16, &[(tag::SAMPLE_FORMAT, 3)], &[0, 0x38, 0, 0x3C]), [128, 255]);
        // Differences go over the border of a byte.
        assert_eq!(of(16, &[(tag::PREDICTOR, 2)], &[0xFF, 0x7F, 1, 0]), [127, 128]);
    }

    #[test]
    fn either_byte_can_come_first() {
        let fields = [(tag::WIDTH, 1), (tag::LENGTH, 2), (tag::BITS, 16)];
        assert_eq!(samples(&file(false, &fields, &[0x80, 0, 0xFF, 0xFF])), [128, 255]);
    }

    #[test]
    fn chroma_can_be_shared() {
        // Two blocks of four pixels, the second of them outside to the right.
        let fields = [
            (tag::WIDTH, 3),
            (tag::LENGTH, 2),
            (tag::BITS, 8),
            (tag::CHANNELS, 3),
            (tag::PHOTOMETRIC, 6),
        ];
        let pixels = [10, 20, 30, 40, 128, 128, 50, 60, 70, 80, 128, 128];
        let grey: Vec<u8> = samples(&file(true, &fields, &pixels)).into_iter().step_by(3).collect();
        assert_eq!(grey, [10, 20, 50, 30, 40, 70]);
    }

    #[test]
    fn wide_pixels_are_said_and_read() {
        let pixels = Pixels { width: 2, height: 1, channels: 1, samples: vec![1, 2] };
        let file = encode(&pixels, TiffPacking::None, PixelAspect::new(4, 3)).unwrap();
        let aspect = decode(&file).unwrap().pixel_aspect.unwrap();
        assert_eq!((aspect.width(), aspect.height()), (4, 3));
    }
}
