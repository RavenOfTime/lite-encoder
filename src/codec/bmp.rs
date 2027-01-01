//! BMP pictures in both directions, from Microsoft's description of the format
//! (Windows GDI, "Bitmap Storage", with the structures `BITMAPFILEHEADER`,
//! `BITMAPCOREHEADER`, `BITMAPINFOHEADER` and `BITMAPV5HEADER`, and "Bitmap
//! Compression").

use crate::filter::{Picture, PixelFormat, MAX_SIDE};
use crate::{Error, Result};

/// The size of `BITMAPFILEHEADER`.
const FILE_HEADER: usize = 14;
/// The sizes of the information headers that differ in what we read.
const CORE_HEADER: usize = 12;
const INFO_HEADER: usize = 40;
const V4_HEADER: usize = 108;

/// The most pixels of a run-length coded picture. A few bytes can stand for
/// any number of them.
const MOST_CODED_PIXELS: usize = 1 << 26;

/// Whether this is the start of a BMP file.
pub fn is_bmp(data: &[u8]) -> bool {
    data.starts_with(b"BM") && word(data, FILE_HEADER).is_some_and(|size| (12..=124).contains(&size))
}

fn short(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?))
}

fn word(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn wrong(what: &str) -> Error {
    Error::Decode(format!("BMP: {what}"))
}

/// A picture as it is in an icon, without the header of a file: the height that it
/// says is twice the real one, as a row of bits for each row of pixels follows them,
/// set where nothing is to be seen.
pub(crate) fn decode_icon(data: &[u8]) -> Result<Picture> {
    let doubled = word(data, 8).ok_or_else(|| wrong("an icon ends in its header"))? as i32;
    let mut file = b"BM".to_vec();
    file.extend([0; FILE_HEADER - 2]);
    file.extend_from_slice(data);
    let height = doubled / 2;
    file[FILE_HEADER + 8..FILE_HEADER + 12].copy_from_slice(&height.to_le_bytes());
    let header = Header::read(&file)?;
    if header.coding != Coding::Plain {
        return Err(wrong("an icon of runs"));
    }
    let pixels = FILE_HEADER + header.behind + header.colours.len() * 4;
    file[10..14].copy_from_slice(&(pixels as u32).to_le_bytes());
    let picture = decode(&file)?;
    if picture.format == PixelFormat::Rgba {
        return Ok(picture);
    }
    let (width, height) = (header.width, header.height);
    let start = pixels + (width * header.bits).div_ceil(32) * 4 * height;
    let mask = file.get(start..).unwrap_or(&[]);
    let stride = width.div_ceil(32) * 4;
    let mut samples = Vec::with_capacity(width * height * 4);
    for (i, pixel) in picture.planes[0].as_chunks::<3>().0.iter().enumerate() {
        let (x, y) = (i % width, height - 1 - i / width);
        let byte = mask.get(y * stride + x / 8).copied().unwrap_or(0);
        samples.extend(pixel);
        samples.push(if byte << (x % 8) & 128 == 0 { 255 } else { 0 });
    }
    let format = PixelFormat::Rgba;
    Ok(Picture { format, planes: vec![samples], strides: vec![width * 4], ..picture })
}

/// The way there, from rows of RGBA.
pub(crate) fn encode_icon(width: usize, height: usize, samples: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let sides = [INFO_HEADER, width, 2 * height].map(|field| field as u32);
    out.extend(sides.iter().flat_map(|field| field.to_le_bytes()));
    // One plane, 32 bits, and nothing that needs more words.
    out.extend([1, 0, 32, 0]);
    out.resize(INFO_HEADER, 0);
    for row in samples.chunks_exact(width * 4).rev() {
        let pixels = row.as_chunks::<4>().0.iter();
        out.extend(pixels.flat_map(|&[red, green, blue, alpha]| [blue, green, red, alpha]));
    }
    let stride = width.div_ceil(32) * 4;
    for row in samples.chunks_exact(width * 4).rev() {
        let start = out.len();
        out.resize(start + stride, 0);
        for (x, pixel) in row.as_chunks::<4>().0.iter().enumerate() {
            out[start + x / 8] |= u8::from(pixel[3] == 0) << (7 - x % 8);
        }
    }
    out
}

/// How the pixels are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Coding {
    /// Rows of whole pixels, or of indices into the colours.
    Plain,
    /// `BI_RLE4` and `BI_RLE8`.
    Runs,
}

struct Header {
    width: usize,
    height: usize,
    /// The first row stored is the lowest one.
    is_bottom_up: bool,
    bits: usize,
    coding: Coding,
    /// For 16 and 32 bits: which are red, green, blue and alpha.
    masks: [u32; 4],
    colours: Vec<[u8; 3]>,
    /// Where the pixels start.
    pixels: usize,
    /// The size of the header with its masks, which the colours come behind.
    behind: usize,
}

impl Header {
    fn read(data: &[u8]) -> Result<Self> {
        let cut = || wrong("the file ends in its header");
        if !data.starts_with(b"BM") {
            return Err(wrong("the file starts with something else"));
        }
        let pixels = word(data, 10).ok_or_else(cut)? as usize;
        let info = &data[FILE_HEADER.min(data.len())..];
        let size = word(info, 0).ok_or_else(cut)? as usize;
        let is_core = size == CORE_HEADER;
        if !is_core && !(16..=1 << 16).contains(&size) || info.len() < size {
            return Err(wrong("the header has a size that is not known"));
        }
        // Headers between the two sizes are short of their last fields, which
        // are zero then.
        let field = |at: usize| if at + 4 <= size { word(info, at).unwrap_or(0) } else { 0 };
        let (width, height, bits) = if is_core {
            let side = |at| short(info, at).map_or(0, i32::from);
            // Unsigned here, and always from the bottom up.
            (side(4), side(6), short(info, 10))
        } else {
            (field(4) as i32, field(8) as i32, short(info, 14))
        };
        let bits = usize::from(bits.ok_or_else(cut)?);
        let is_bottom_up = height > 0;
        let sides = [width, height.checked_abs().unwrap_or(0)];
        if !sides.iter().all(|&side| (1..=MAX_SIDE as i32).contains(&side)) {
            return Err(wrong(&format!("a picture of {width}x{height}")));
        }
        let [width, height] = sides.map(|side| side as usize);

        let compression = if is_core { 0 } else { field(16) };
        let mut behind = size;
        let mut masks = if bits == 16 { [0x7C00, 0x3E0, 0x1F, 0] } else { [0xFF_0000, 0xFF00, 0xFF, 0] };
        let coding = match (compression, bits) {
            (0, 32) => {
                // Nothing says so, but many programs put alpha there.
                masks[3] = 0xFF00_0000;
                Coding::Plain
            }
            (0, 1 | 4 | 8 | 16 | 24) => Coding::Plain,
            (1, 8) | (2, 4) if is_bottom_up => Coding::Runs,
            // BI_BITFIELDS and BI_ALPHABITFIELDS: the masks are part of the
            // longer headers, and follow the short one.
            (3 | 6, 16 | 32) => {
                let count = if compression == 6 || size >= INFO_HEADER + 16 { 4 } else { 3 };
                for (i, mask) in masks.iter_mut().take(count).enumerate() {
                    *mask = word(info, INFO_HEADER + 4 * i).ok_or_else(cut)?;
                }
                behind = behind.max(INFO_HEADER + 4 * count);
                Coding::Plain
            }
            _ => return Err(wrong(&format!("{bits} bits with compression {compression}"))),
        };
        let colours = if bits <= 8 {
            let entry = if is_core { 3 } else { 4 };
            let most = 1 << bits;
            let count = if is_core { 0 } else { field(32) as usize };
            let count = if count == 0 || count > most { most } else { count };
            // Some files have fewer colours than they say, up to the pixels.
            let end = if pixels > FILE_HEADER + behind { pixels - FILE_HEADER } else { info.len() };
            let table = info.get(behind..end.min(info.len())).unwrap_or(&[]);
            table.chunks_exact(entry).take(count).map(|c| [c[2], c[1], c[0]]).collect()
        } else {
            Vec::new()
        };
        Ok(Self { width, height, is_bottom_up, bits, coding, masks, colours, pixels, behind })
    }
}

/// Decode a file, to RGB or, when the file has alpha, to RGBA.
pub fn decode(data: &[u8]) -> Result<Picture> {
    let header = Header::read(data)?;
    let Header { width, height, bits, .. } = header;
    let stored = data.get(header.pixels..).unwrap_or(&[]);
    let indices;
    // Every row starts at a multiple of four bytes. The last may lack its end.
    let (rows, stride, bits) = match header.coding {
        Coding::Plain => {
            let stride = (width * bits).div_ceil(32) * 4;
            if stored.len() < stride * (height - 1) + (width * bits).div_ceil(8) {
                return Err(wrong("the file ends before its pixels do"));
            }
            (stored, stride, bits)
        }
        Coding::Runs => {
            if width * height > MOST_CODED_PIXELS {
                return Err(wrong(&format!("runs for a picture of {width}x{height}")));
            }
            indices = expand_runs(stored, width, height, bits == 4);
            (&indices[..], width, 8)
        }
    };
    let has_alpha = bits > 8 && header.masks[3] != 0;
    let size = if has_alpha { 4 } else { 3 };
    let mut samples = Vec::with_capacity(width * height * size);
    let channels = header.masks.map(Channel::new);
    for y in 0..height {
        let at = if header.is_bottom_up { height - 1 - y } else { y };
        let row = &rows[at * stride..];
        match bits {
            1 | 4 | 8 => {
                for x in 0..width {
                    let shift = 8 - bits - x * bits % 8;
                    let index = row[x * bits / 8] >> shift & (0xFF >> (8 - bits)) as u8;
                    // An index without a colour is black.
                    samples.extend(header.colours.get(usize::from(index)).unwrap_or(&[0; 3]));
                }
            }
            24 => {
                let (pixels, _) = row[..width * 3].as_chunks::<3>();
                samples.extend(pixels.iter().flat_map(|&[blue, green, red]| [red, green, blue]));
            }
            _ => {
                for pixel in row[..width * bits / 8].chunks_exact(bits / 8) {
                    let mut bytes = [0; 4];
                    bytes[..pixel.len()].copy_from_slice(pixel);
                    let value = u32::from_le_bytes(bytes);
                    samples.extend(channels[..size].iter().map(|channel| channel.sample(value)));
                }
            }
        }
    }
    // Where nothing would be seen at all, it isn't alpha.
    let is_unused = has_alpha && samples.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 0);
    if is_unused {
        samples = samples.as_chunks::<4>().0.iter().flat_map(|&[red, green, blue, _]| [red, green, blue]).collect();
    }
    Ok(Picture {
        format: if has_alpha && !is_unused { PixelFormat::Rgba } else { PixelFormat::Rgb24 },
        width: width as u32,
        height: height as u32,
        planes: vec![samples],
        strides: vec![width * size],
    })
}

/// The bits of a pixel that make one sample.
#[derive(Clone, Copy)]
struct Channel {
    mask: u32,
    shift: u32,
    most: u64,
}

impl Channel {
    fn new(mask: u32) -> Self {
        let shift = mask.trailing_zeros() % 32;
        Self { mask, shift, most: u64::from(mask >> shift).max(1) }
    }

    /// The sample in 8 bits, rounded.
    fn sample(self, pixel: u32) -> u8 {
        let value = u64::from((pixel & self.mask) >> self.shift);
        ((value * 255 + self.most / 2) / self.most) as u8
    }
}

/// `BI_RLE8` and `BI_RLE4`: the indices, a byte each, the lowest row first.
/// Pixels that the data leaves out have index 0.
fn expand_runs(data: &[u8], width: usize, height: usize, has_halves: bool) -> Vec<u8> {
    let mut out = vec![0; width * height];
    let (mut x, mut y) = (0, 0);
    let mut put = |x: &mut usize, y: usize, index: u8| {
        // What goes over the end of a row is lost.
        if *x < width && y < height {
            out[y * width + *x] = index;
        }
        *x += 1;
    };
    // Two indices in a byte, the first one in the upper half.
    let index = |bytes: &[u8], i: usize| match (has_halves, i % 2) {
        (false, _) => bytes[i],
        (true, 0) => bytes[i / 2] >> 4,
        (true, _) => bytes[i / 2] & 15,
    };
    let mut at = 0;
    while let Some(&[count, value]) = data.get(at..at + 2) {
        at += 2;
        match (count, value) {
            (0, 0) => (x, y) = (0, y + 1),
            (0, 1) => break,
            (0, 2) => {
                // Go right and up.
                let Some(&[right, up]) = data.get(at..at + 2) else { break };
                at += 2;
                x += usize::from(right);
                y += usize::from(up);
            }
            (0, count) => {
                // So many indices as they are, filled up to two bytes.
                let count = usize::from(count);
                let size = if has_halves { count.div_ceil(2) } else { count };
                let Some(bytes) = data.get(at..at + size) else { break };
                (0..count).for_each(|i| put(&mut x, y, index(bytes, i)));
                at += size.next_multiple_of(2);
            }
            (count, value) => {
                let pair = [value; 2];
                let value = |i| if has_halves { index(&pair, i % 2) } else { value };
                (0..usize::from(count)).for_each(|i| put(&mut x, y, value(i)));
            }
        }
        if y >= height {
            break;
        }
    }
    out
}

/// Encode a picture: RGB and grey with 24 bits a pixel, RGBA and BGRA with 32.
pub fn encode(picture: &Picture) -> Result<Vec<u8>> {
    let (width, height) = (picture.width as usize, picture.height as usize);
    // Blue comes first in the file.
    let (size, order): (usize, &[usize]) = match picture.format {
        PixelFormat::Gray => (1, &[0, 0, 0]),
        PixelFormat::Rgb24 => (3, &[2, 1, 0]),
        PixelFormat::Rgba => (4, &[2, 1, 0, 3]),
        PixelFormat::Bgra => (4, &[0, 1, 2, 3]),
        other => return Err(Error::Encode(format!("BMP is made from RGB or grey, not {other:?}"))),
    };
    let has_alpha = order.len() == 4;
    let stride = (width * order.len()).next_multiple_of(4);
    // Alpha has a place in the headers from version 4 on.
    let header = if has_alpha { V4_HEADER } else { INFO_HEADER };
    let start = FILE_HEADER + header;
    let total = start + stride * height;
    if width == 0 || height == 0 || width.max(height) > i32::MAX as usize {
        return Err(Error::Encode(format!("BMP has no pictures of {width}x{height}")));
    }
    let Ok(length) = u32::try_from(total) else {
        return Err(Error::Encode(format!("a BMP file cannot hold {width}x{height}")));
    };
    let mut out = Vec::with_capacity(total);
    out.extend(b"BM");
    // bfSize, two reserved fields, bfOffBits.
    out.extend([length, 0, start as u32].iter().flat_map(|field| field.to_le_bytes()));
    out.extend([header, width, height].iter().flat_map(|&field| (field as u32).to_le_bytes()));
    // biPlanes and biBitCount.
    out.extend([1, 8 * order.len() as u16].iter().flat_map(|field| field.to_le_bytes()));
    // biCompression, biSizeImage, 72 pixels an inch both ways, biClrUsed and
    // biClrImportant.
    let compression = if has_alpha { 3 } else { 0 };
    let fields = [compression, length - start as u32, 2835, 2835, 0, 0];
    out.extend(fields.iter().flat_map(|field| field.to_le_bytes()));
    if has_alpha {
        // The masks, and LCS_sRGB. Primaries and gamma go unused with it.
        let fields = [0xFF_0000, 0xFF00, 0xFF, 0xFF00_0000, 0x7352_4742_u32];
        out.extend(fields.iter().flat_map(|field| field.to_le_bytes()));
        out.resize(start, 0);
    }
    for y in (0..height).rev() {
        let row = &picture.planes[0][y * picture.strides[0]..][..width * size];
        let end = out.len() + stride;
        out.extend(row.chunks_exact(size).flat_map(|pixel| order.iter().map(|&i| pixel[i])));
        out.resize(end, 0);
    }
    Ok(out)
}
