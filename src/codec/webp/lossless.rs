//! Lossless pictures (section 3): prefix codes, copies of earlier pixels, a
//! cache of colours, and four transforms that are undone at the end.
//!
//! A pixel is a number here, with alpha in the highest byte, then red, green and
//! blue.

use super::bits::{Bits, Code, Codes};
use super::transforms::Transform;
use crate::{Error, Result};

/// The largest width and height.
pub const MOST_SIDE: u32 = 1 << 14;
/// The first byte of the data.
pub const SIGNATURE: u8 = 0x2f;

/// Distances above this count pixels; up to it they mean a pixel close by.
pub const NEAR: usize = 120;

/// How far such a pixel is to the left, and how far above (section 3.6.2.2.1).
#[rustfmt::skip]
pub const NEAR_PLACES: [(i8, i8); NEAR] = [
    (0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (1, 2), (-1, 2), (2, 1), (-2, 1),
    (2, 2), (-2, 2), (0, 3), (3, 0), (1, 3), (-1, 3), (3, 1), (-3, 1), (2, 3), (-2, 3),
    (3, 2), (-3, 2), (0, 4), (4, 0), (1, 4), (-1, 4), (4, 1), (-4, 1), (3, 3), (-3, 3),
    (2, 4), (-2, 4), (4, 2), (-4, 2), (0, 5), (3, 4), (-3, 4), (4, 3), (-4, 3), (5, 0),
    (1, 5), (-1, 5), (5, 1), (-5, 1), (2, 5), (-2, 5), (5, 2), (-5, 2), (4, 4), (-4, 4),
    (3, 5), (-3, 5), (5, 3), (-5, 3), (0, 6), (6, 0), (1, 6), (-1, 6), (6, 1), (-6, 1),
    (2, 6), (-2, 6), (6, 2), (-6, 2), (4, 5), (-4, 5), (5, 4), (-5, 4), (3, 6), (-3, 6),
    (6, 3), (-6, 3), (0, 7), (7, 0), (1, 7), (-1, 7), (5, 5), (-5, 5), (7, 1), (-7, 1),
    (4, 6), (-4, 6), (6, 4), (-6, 4), (2, 7), (-2, 7), (7, 2), (-7, 2), (3, 7), (-3, 7),
    (7, 3), (-7, 3), (5, 6), (-5, 6), (6, 5), (-6, 5), (8, 0), (4, 7), (-4, 7), (7, 4),
    (-7, 4), (8, 1), (8, 2), (6, 6), (-6, 6), (8, 3), (5, 7), (-5, 7), (7, 5), (-7, 5),
    (8, 4), (6, 7), (-6, 7), (7, 6), (-7, 6), (8, 5), (7, 7), (-7, 7), (8, 6), (8, 7),
];

/// A decoded picture.
pub struct Pixels {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
}

/// The size of a picture from its first bytes.
pub fn read_header(data: &[u8]) -> Result<(u32, u32)> {
    let Some((&[SIGNATURE, a, b, c, d], _)) = data.split_first_chunk() else {
        return Err(Error::Decode("no lossless WebP picture".into()));
    };
    let bits = u32::from_le_bytes([a, b, c, d]);
    if bits >> 29 != 0 {
        return Err(Error::Decode("a lossless WebP picture of a later version".into()));
    }
    let side = |bits: u32| (bits & (MOST_SIDE - 1)) + 1;
    Ok((side(bits), side(bits >> 14)))
}

/// Decode a picture with its header.
pub fn decode(data: &[u8]) -> Result<Pixels> {
    let (width, height) = read_header(data)?;
    let pixels = decode_body(&data[5..], width, height)?;
    Ok(Pixels { width, height, pixels })
}

/// Decode what follows the header.
pub fn decode_body(data: &[u8], width: u32, height: u32) -> Result<Vec<u32>> {
    let mut bits = Bits::new(data);
    let (mut inner_width, height) = (width as usize, height as usize);
    let mut transforms: Vec<Transform> = Vec::new();
    while bits.read(1) == 1 {
        let transform = Transform::read(&mut bits, &mut inner_width, height)?;
        if transforms.iter().any(|t| std::mem::discriminant(t) == std::mem::discriminant(&transform)) {
            return Err(Error::Decode("a WebP picture with the same transform twice".into()));
        }
        transforms.push(transform);
    }
    let mut pixels = read_image(&mut bits, inner_width, height, true)?;
    for transform in transforms.iter().rev() {
        transform.undo(&mut pixels, height);
    }
    Ok(pixels)
}

/// The five codes that a part of the picture is written with.
struct Group {
    /// Green, or the length of a copy, or a place in the cache of colours.
    green: Code,
    red: Code,
    blue: Code,
    alpha: Code,
    distance: Code,
    /// All but green, where it is always the same.
    rest: Option<u32>,
}

impl Group {
    fn read(bits: &mut Bits, codes: &mut Codes, cache_size: usize, lengths: &mut Vec<u8>) -> Result<Self> {
        let green = codes.read(bits, 256 + 24 + cache_size, lengths)?;
        let [red, blue, alpha] = {
            let mut code = || codes.read(bits, 256, lengths);
            [code()?, code()?, code()?]
        };
        let distance = codes.read(bits, 40, lengths)?;
        let only = |code| codes.only_symbol(code);
        let rest = match (only(alpha), only(red), only(blue)) {
            (Some(alpha), Some(red), Some(blue)) => Some(alpha << 24 | red << 16 | blue),
            _ => None,
        };
        Ok(Group { green, red, blue, alpha, distance, rest })
    }
}

/// A number that is written as the class it is in, and bits for its place there.
#[inline(always)]
fn number(class: u32, bits: &mut Bits) -> usize {
    if class < 4 {
        return class as usize + 1;
    }
    let more = (class - 2) >> 1;
    let first = (2 + (class & 1)) << more;
    bits.fill();
    (first + bits.take(more)) as usize + 1
}

/// The colours that were there not long ago.
struct Cache {
    colours: Vec<u32>,
    shift: u32,
    /// How many of the pixels are in it.
    seen: usize,
}

impl Cache {
    fn colour(&mut self, place: usize, pixels: &[u32]) -> Option<u32> {
        for &pixel in &pixels[self.seen..] {
            self.colours[cache_place(pixel, self.shift)] = pixel;
        }
        self.seen = pixels.len();
        self.colours.get(place).copied()
    }
}

/// Where a colour goes in a cache with `32 - shift` bits for the place.
#[inline(always)]
pub fn cache_place(pixel: u32, shift: u32) -> usize {
    (pixel.wrapping_mul(0x1e35_a7bd) >> shift) as usize
}

/// Read pixels, of the picture itself if `is_main`, or else of one of the small
/// pictures that say something about its parts.
pub fn read_image(bits: &mut Bits, width: usize, height: usize, is_main: bool) -> Result<Vec<u32>> {
    let wrong = |what: &str| Error::Decode(format!("{what} in a lossless WebP picture"));
    let mut cache = None;
    if bits.read(1) == 1 {
        let size = bits.read(4);
        if !(1..=11).contains(&size) {
            return Err(wrong("a cache of an unknown size"));
        }
        cache = Some(Cache { colours: vec![0; 1 << size], shift: 32 - size, seen: 0 });
    }
    // Which group each block of pixels has, if there is more than one.
    let mut blocks = None;
    let mut count = 1;
    if is_main && bits.read(1) == 1 {
        let shift = bits.read(3) + 2;
        let across = width.div_ceil(1 << shift);
        let mut numbers = read_image(bits, across, height.div_ceil(1 << shift), false)?;
        for number in &mut numbers {
            *number = *number >> 8 & 0xffff;
            count = count.max(*number as usize + 1);
        }
        blocks = Some((shift, across, numbers));
    }
    let mut codes = Codes::default();
    let mut lengths = Vec::new();
    let cache_size = cache.as_ref().map_or(0, |cache| cache.colours.len());
    let mut groups = Vec::new();
    for _ in 0..count {
        groups.push(Group::read(bits, &mut codes, cache_size, &mut lengths)?);
        bits.check()?;
    }

    let total = width * height;
    let mut pixels: Vec<u32> = Vec::with_capacity(total);
    // The pixel at which the group may change.
    let (mut x, mut y, mut change) = (0, 0, 0);
    let mut group = &groups[0];
    while pixels.len() < total {
        if x >= change {
            change = match &blocks {
                Some((shift, across, numbers)) => {
                    group = &groups[numbers[(y >> shift) * across + (x >> shift)] as usize];
                    (((x >> shift) + 1) << shift).min(width)
                }
                None => width,
            };
        }
        bits.fill();
        let green = codes.symbol(group.green, bits);
        if green < 256 {
            let rest = match group.rest {
                Some(rest) => rest,
                None => {
                    let red = codes.symbol(group.red, bits);
                    let blue = codes.symbol(group.blue, bits);
                    bits.fill();
                    let alpha = codes.symbol(group.alpha, bits);
                    alpha << 24 | red << 16 | blue
                }
            };
            pixels.push(rest | green << 8);
            x += 1;
        } else if green < 256 + 24 {
            let length = number(green - 256, bits);
            bits.fill();
            let class = codes.symbol(group.distance, bits);
            let code = number(class, bits);
            let distance = match NEAR_PLACES.get(code - 1) {
                Some(&(left, up)) => (isize::from(up) * width as isize + isize::from(left)).max(1) as usize,
                None => code - NEAR,
            };
            if distance > pixels.len() || length > total - pixels.len() {
                return Err(wrong("a copy from outside"));
            }
            copy(&mut pixels, distance, length);
            x += length;
            // It can end in another block, or in one further down.
            if x >= change {
                change = 0;
            }
        } else {
            let place = (green - 256 - 24) as usize;
            let colour = cache.as_mut().and_then(|cache| cache.colour(place, &pixels));
            pixels.push(colour.ok_or_else(|| wrong("a colour that is not there"))?);
            x += 1;
        }
        if x >= width {
            y += x / width;
            x %= width;
            change = 0;
            bits.check()?;
        }
    }
    bits.check()?;
    Ok(pixels)
}

/// Repeat what starts `distance` back.
#[inline(always)]
fn copy(pixels: &mut Vec<u32>, distance: usize, length: usize) {
    let from = pixels.len() - distance;
    if distance == 1 {
        let last = pixels[from];
        pixels.resize(pixels.len() + length, last);
        return;
    }
    let mut left = length;
    while left > 0 {
        // What was copied is there to be copied again.
        let count = left.min(pixels.len() - from);
        pixels.extend_from_within(from..from + count);
        left -= count;
    }
}
