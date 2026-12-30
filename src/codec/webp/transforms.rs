//! What an encoder does to the pixels so that they take fewer bits, and how it is
//! undone (section 3.5).

use super::bits::Bits;
use super::lossless::read_image;
use crate::Result;

/// Alpha 255, and all else 0.
const BLACK: u32 = 0xff00_0000;
/// Two of the four samples of a pixel.
const EVEN: u32 = 0x00ff_00ff;
const ODD: u32 = 0xff00_ff00;

/// The parts of the picture, all squares of the same size, and a pixel for each
/// that says what holds there.
pub struct Blocks {
    pub shift: u32,
    pub across: usize,
    pub values: Vec<u32>,
}

impl Blocks {
    fn read(bits: &mut Bits, width: usize, height: usize) -> Result<Self> {
        let shift = bits.read(3) + 2;
        let across = width.div_ceil(1 << shift);
        let values = read_image(bits, across, height.div_ceil(1 << shift), false)?;
        Ok(Blocks { shift, across, values })
    }

    /// Those of a row of pixels.
    fn row(&self, y: usize) -> &[u32] {
        &self.values[(y >> self.shift) * self.across..][..self.across]
    }
}

pub enum Transform {
    /// Each pixel is what it differs from a guess by those around it.
    Predict { width: usize, modes: Blocks },
    /// Red and blue are what they differ from a share of green, and blue also of
    /// red.
    Colour { width: usize, shares: Blocks },
    /// Green was taken off red and blue.
    Green,
    /// Green is a place in a table of colours. With few colours, one pixel has
    /// `1 << pack` of these.
    Palette { width: usize, pack: u32, colours: Vec<u32> },
}

impl Transform {
    /// Read one. `width` changes if it makes the picture behind it narrower.
    pub fn read(bits: &mut Bits, width: &mut usize, height: usize) -> Result<Self> {
        let outer = *width;
        Ok(match bits.read(2) {
            0 => Transform::Predict { width: outer, modes: Blocks::read(bits, outer, height)? },
            1 => Transform::Colour { width: outer, shares: Blocks::read(bits, outer, height)? },
            2 => Transform::Green,
            _ => {
                let count = bits.read(8) as usize + 1;
                let mut colours = read_image(bits, count, 1, false)?;
                for n in 1..count {
                    colours[n] = add(colours[n], colours[n - 1]);
                }
                let pack = pack_of(count);
                *width = outer.div_ceil(1 << pack);
                Transform::Palette { width: outer, pack, colours }
            }
        })
    }

    pub fn undo(&self, pixels: &mut Vec<u32>, height: usize) {
        match self {
            Transform::Predict { width, modes } => undo_prediction(pixels, *width, modes),
            Transform::Colour { width, shares } => {
                for (y, row) in pixels.chunks_exact_mut(*width).enumerate() {
                    for (part, &share) in row.chunks_mut(1 << shares.shift).zip(shares.row(y)) {
                        add_shares(part, share);
                    }
                }
            }
            Transform::Green => {
                for pixel in pixels {
                    let green = *pixel >> 8 & 0xff;
                    *pixel = (*pixel & ODD) | ((*pixel & EVEN) + (green << 16 | green)) & EVEN;
                }
            }
            Transform::Palette { width, pack, colours } => {
                *pixels = from_places(pixels, *width, height, *pack, colours);
            }
        }
    }
}

/// How many pixels, as a power of two, share one with a table of `count` colours.
pub fn pack_of(count: usize) -> u32 {
    match count {
        0..=2 => 3,
        3..=4 => 2,
        5..=16 => 1,
        _ => 0,
    }
}

/// The sum of each sample.
#[inline(always)]
pub fn add(a: u32, b: u32) -> u32 {
    ((a & ODD).wrapping_add(b & ODD) & ODD) | (((a & EVEN) + (b & EVEN)) & EVEN)
}

/// The mean of each sample, rounded down.
#[inline(always)]
fn mean(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1) + (a & b)
}

/// Whichever of left and above is closer to left + above - corner.
#[inline(always)]
fn closer(left: u32, above: u32, corner: u32) -> u32 {
    // The guess differs from left by above - corner, and the other way round.
    let distance = |a: u32, b: u32| -> u32 {
        let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
        a.iter().zip(b).map(|(&a, b)| u32::from(a.abs_diff(b))).sum()
    };
    if distance(above, corner) < distance(left, corner) { left } else { above }
}

#[inline(always)]
fn each(guess: impl Fn(i16, i16, i16) -> i16, a: u32, b: u32, c: u32) -> u32 {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    let sample = |n: usize| guess(a[n].into(), b[n].into(), c[n].into()).clamp(0, 255) as u8;
    u32::from_le_bytes([sample(0), sample(1), sample(2), sample(3)])
}

/// A guess at a pixel by the ones to the left, above, above to the right and
/// above to the left.
#[inline(always)]
pub fn guess<const MODE: u32>(left: u32, above: u32, right: u32, corner: u32) -> u32 {
    match MODE {
        1 => left,
        2 => above,
        3 => right,
        4 => corner,
        5 => mean(mean(left, right), above),
        6 => mean(left, corner),
        7 => mean(left, above),
        8 => mean(corner, above),
        9 => mean(above, right),
        10 => mean(mean(left, corner), mean(above, right)),
        11 => closer(left, above, corner),
        12 => each(|left, above, corner| left + above - corner, left, above, corner),
        13 => each(|mean, corner, _| mean + (mean - corner) / 2, mean(left, above), corner, 0),
        _ => BLACK,
    }
}

/// Run `$run::<MODE>` for the mode in green of `$value`.
macro_rules! for_mode {
    ($value:expr, $run:ident($($argument:expr),*)) => {
        match $value >> 8 & 0xf {
            1 => $run::<1>($($argument),*),
            2 => $run::<2>($($argument),*),
            3 => $run::<3>($($argument),*),
            4 => $run::<4>($($argument),*),
            5 => $run::<5>($($argument),*),
            6 => $run::<6>($($argument),*),
            7 => $run::<7>($($argument),*),
            8 => $run::<8>($($argument),*),
            9 => $run::<9>($($argument),*),
            10 => $run::<10>($($argument),*),
            11 => $run::<11>($($argument),*),
            12 => $run::<12>($($argument),*),
            13 => $run::<13>($($argument),*),
            _ => $run::<0>($($argument),*),
        }
    };
}
pub(super) use for_mode;

fn undo_prediction(pixels: &mut [u32], width: usize, modes: &Blocks) {
    let Some((first, _)) = pixels.split_first_mut() else { return };
    *first = add(*first, BLACK);
    for x in 1..width {
        pixels[x] = add(pixels[x], pixels[x - 1]);
    }
    for y in 1..pixels.len() / width {
        let (done, rest) = pixels.split_at_mut(y * width);
        let (row, above) = (&mut rest[..width], &done[(y - 1) * width..]);
        row[0] = add(row[0], above[0]);
        for (block, &mode) in modes.row(y).iter().enumerate() {
            let start = (block << modes.shift).max(1);
            let end = ((block + 1) << modes.shift).min(width);
            for_mode!(mode, add_guesses(row, above, start, end));
        }
    }
}

/// Add the guesses to the pixels from `start` to before `end`, in a row below the
/// row `above`.
fn add_guesses<const MODE: u32>(row: &mut [u32], above: &[u32], start: usize, end: usize) {
    // The last of the row above has the first one of this row to its right.
    let inside = end.min(row.len() - 1);
    if start < inside {
        let mut left = row[start - 1];
        let three = above[start - 1..inside + 1].windows(3);
        for (pixel, three) in row[start..inside].iter_mut().zip(three) {
            left = add(*pixel, guess::<MODE>(left, three[1], three[2], three[0]));
            *pixel = left;
        }
    }
    if start.max(inside) < end {
        let guess = guess::<MODE>(row[inside - 1], above[inside], row[0], above[inside - 1]);
        row[inside] = add(row[inside], guess);
    }
}

/// How much of `sample` a share of it is. Only the lowest 8 bits count.
#[inline(always)]
pub fn share_of(share: i8, sample: u8) -> u32 {
    ((i32::from(share) * i32::from(sample as i8)) >> 5) as u32
}

fn add_shares(pixels: &mut [u32], share: u32) {
    // Green to red, green to blue, red to blue.
    let [to_red, to_blue, red_to_blue, _] = share.to_le_bytes().map(|byte| byte as i8);
    for pixel in pixels {
        let green = (*pixel >> 8) as u8;
        let red = (*pixel >> 16).wrapping_add(share_of(to_red, green)) & 0xff;
        let blue = pixel.wrapping_add(share_of(to_blue, green));
        let blue = blue.wrapping_add(share_of(red_to_blue, red as u8)) & 0xff;
        *pixel = (*pixel & ODD) | red << 16 | blue;
    }
}

/// The colours for places in their table. Behind its end there is nothing.
fn from_places(places: &[u32], width: usize, height: usize, pack: u32, colours: &[u32]) -> Vec<u32> {
    let mut table = [0u32; 256];
    table[..colours.len()].copy_from_slice(colours);
    if pack == 0 {
        return places.iter().map(|place| table[(place >> 8 & 0xff) as usize]).collect();
    }
    let size = 8 >> pack;
    let mut pixels = Vec::with_capacity(width * height);
    for row in places.chunks_exact(width.div_ceil(1 << pack)) {
        for (part, held) in (0..width).step_by(1 << pack).zip(row) {
            let count = (width - part).min(1 << pack) as u32;
            let mask = (1 << size) - 1;
            pixels.extend((0..count).map(|n| table[(held >> (8 + n * size) & mask) as usize]));
        }
    }
    pixels
}
