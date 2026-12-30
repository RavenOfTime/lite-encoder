//! Making lossless pictures (section 3).
//!
//! First the pixels are changed so that they repeat more, or are closer to 0:
//! by a table of all colours if there are few, or else by guessing each pixel
//! from its neighbours ([`changes`]). What is left is written as copies of
//! earlier pixels, colours of the cache and single samples ([`copies`]), with
//! different codes for parts of the picture that differ much ([`groups`]).

use super::bits::{Writer, LENGTH_ORDER, MOST_BITS};
use super::changes::{self, Change};
use super::copies::{self, Token, MOST_LENGTH};
use super::groups::{self, Counts, Groups, SIZES};
use super::lossless::SIGNATURE;
use crate::codec::deflate::lengths::{canonical_codes, code_lengths};
use crate::codec::deflate::Effort;

/// A picture with its header. `pixels` are as in [`super::lossless`], in rows of
/// `width`.
pub fn encode(pixels: &[u32], width: usize, effort: Effort) -> Vec<u8> {
    let height = pixels.len() / width;
    let has_alpha = pixels.iter().any(|pixel| pixel >> 24 != 255);
    let size = (width as u32 - 1) | (height as u32 - 1) << 14 | u32::from(has_alpha) << 28;
    let mut data = vec![SIGNATURE];
    data.extend_from_slice(&size.to_le_bytes());
    data.extend_from_slice(&encode_body(pixels, width, effort));
    data
}

/// The picture alone, whose size somebody else says.
pub fn encode_body(pixels: &[u32], width: usize, effort: Effort) -> Vec<u8> {
    let ways = changes::ways(pixels, width, effort);
    let made = ways.into_iter().map(|way| {
        let mut out = Writer::default();
        let (changed, width) = changes::apply(pixels, width, way, effort, &mut |change| {
            write_change(&change, effort, &mut out);
        });
        out.put(0, 1);
        write_image(&changed, width, true, effort, &mut out);
        out
    });
    made.min_by_key(Writer::len).unwrap_or_default().finish()
}

fn write_change(change: &Change, effort: Effort, out: &mut Writer) {
    out.put(1, 1);
    match change {
        Change::Predict { shift, modes, across } => {
            out.put(0, 2);
            out.put(shift - 2, 3);
            write_image(modes, *across, false, effort, out);
        }
        Change::Colour { shift, shares, across } => {
            out.put(1, 2);
            out.put(shift - 2, 3);
            write_image(shares, *across, false, effort, out);
        }
        Change::Green => out.put(2, 2),
        Change::Palette { colours } => {
            out.put(3, 2);
            out.put(colours.len() as u32 - 1, 8);
            let mut last = 0;
            let steps: Vec<u32> = colours
                .iter()
                .map(|&colour| changes::difference(colour, std::mem::replace(&mut last, colour)))
                .collect();
            write_image(&steps, steps.len(), false, effort, out);
        }
    }
}

/// Write pixels, of the picture itself if `is_main`. Only that may have groups.
fn write_image(pixels: &[u32], width: usize, is_main: bool, effort: Effort, out: &mut Writer) {
    let found = copies::find(pixels, width, is_main, effort);
    let groups = match is_main {
        true => groups::make(&found, pixels.len(), width, effort, |numbers, across| {
            let mut map = Writer::default();
            write_image(&pixels_of(numbers), across, false, effort, &mut map);
            map.len()
        }),
        false => Groups::one(&found),
    };
    if found.cache_bits > 0 {
        out.put(1, 1);
        out.put(found.cache_bits, 4);
    } else {
        out.put(0, 1);
    }
    if is_main {
        if groups.counts.len() > 1 {
            out.put(1, 1);
            out.put(groups.shift - 2, 3);
            write_image(&pixels_of(&groups.numbers), groups.across, false, effort, out);
        } else {
            out.put(0, 1);
        }
    }
    let codes: Vec<[Code; 5]> = groups.counts.iter().map(|counts| write_codes(counts, out)).collect();

    let (mut x, mut y) = (0, 0);
    for token in &found.tokens {
        let [green, red, blue, alpha, distance] = &codes[groups.number(x, y)];
        let count = match *token {
            Token::Pixel(pixel) => {
                green.put(pixel >> 8 & 0xff, out);
                red.put(pixel >> 16 & 0xff, out);
                blue.put(pixel & 0xff, out);
                alpha.put(pixel >> 24, out);
                1
            }
            Token::Cached(place) => {
                green.put(256 + 24 + u32::from(place), out);
                1
            }
            Token::Copy { length, code } => {
                let (class, extra, bits) = class_of(length);
                green.put(256 + class, out);
                out.put(extra, bits);
                let (class, extra, bits) = class_of(code);
                distance.put(class, out);
                out.put(extra, bits);
                length as usize
            }
        };
        x += count;
        if x >= width {
            y += x / width;
            x %= width;
        }
    }
}

/// The numbers of groups as the format has them.
fn pixels_of(numbers: &[u16]) -> Vec<u32> {
    numbers.iter().map(|&number| 0xff00_0000 | u32::from(number) << 8).collect()
}

/// The class of a length or a distance, the number of its place there, and the
/// bits that has (section 3.6.2.2).
#[inline(always)]
pub fn class_of(number: u32) -> (u32, u32, u32) {
    debug_assert!(number > 0);
    let number = number - 1;
    if number < 4 {
        return (number, 0, 0);
    }
    let top = number.ilog2();
    let bits = top - 1;
    (2 * top + (number >> bits & 1), number & ((1 << bits) - 1), bits)
}

const _: () = assert!(MOST_LENGTH == 4096);

/// A prefix code for writing: the bits of each symbol, the first to be read as
/// the lowest, and how many there are.
struct Code {
    symbols: Vec<(u16, u8)>,
}

impl Code {
    fn new(lengths: &[u8]) -> Self {
        let codes = canonical_codes(lengths);
        let turned = codes.iter().zip(lengths).map(|(code, &length)| {
            (code.reverse_bits() >> (16 - u32::from(length)).min(15), length)
        });
        let mut symbols: Vec<_> = turned.collect();
        if lengths.iter().filter(|&&length| length > 0).count() < 2 {
            // One symbol alone takes no bits.
            symbols.fill((0, 0));
        }
        Code { symbols }
    }

    #[inline(always)]
    fn put(&self, symbol: u32, out: &mut Writer) {
        let (code, length) = self.symbols[symbol as usize];
        out.put(code.into(), length.into());
    }
}

/// Write the five codes that fit these counts.
fn write_codes(counts: &Counts, out: &mut Writer) -> [Code; 5] {
    let mut start = 0;
    let mut sizes = SIZES;
    sizes[0] = counts.numbers.len() - SIZES[1..].iter().sum::<usize>();
    sizes.map(|size| {
        let counts = &counts.numbers[start..start + size];
        start += size;
        let lengths = code_lengths(counts, MOST_BITS);
        write_lengths(&lengths, out);
        Code::new(&lengths)
    })
}

/// Write how long the code of each symbol is (section 3.7.2.1).
fn write_lengths(lengths: &[u8], out: &mut Writer) {
    let used: Vec<usize> = (0..lengths.len()).filter(|&symbol| lengths[symbol] > 0).take(3).collect();
    if used.len() <= 2 && used.iter().all(|&symbol| symbol < 256) {
        let first = used.first().copied().unwrap_or(0) as u32;
        out.put(1, 1);
        out.put(u32::from(used.len() == 2), 1);
        let is_long = first > 1;
        out.put(u32::from(is_long), 1);
        out.put(first, if is_long { 8 } else { 1 });
        if let Some(&second) = used.get(1) {
            out.put(second as u32, 8);
        }
        return;
    }
    out.put(0, 1);
    let mut steps = Vec::new();
    in_steps(lengths, &mut steps);
    // Zeros at the end can be left out.
    let mut count = steps.len();
    while count > 0 && matches!(steps[count - 1].0, 0 | 17 | 18) {
        count -= 1;
    }
    let extra = |&(symbol, _): &(u8, _)| [0, 3, 7][usize::from(symbol.saturating_sub(16))];
    let left_out: u32 = steps[count..].iter().map(extra).sum();
    // The number of steps takes this much more.
    let width = (usize::BITS - (count.max(3) - 2).leading_zeros()).div_ceil(2) * 2;
    let is_shorter = count >= 2 && left_out + (steps.len() - count) as u32 > 3 + width;
    if is_shorter {
        steps.truncate(count);
    }
    let mut counts = [0u32; 19];
    for &(symbol, _) in &steps {
        counts[usize::from(symbol)] += 1;
    }
    let own = code_lengths(&counts, 7);
    let last = LENGTH_ORDER.iter().rposition(|&symbol| own[symbol] > 0).unwrap_or(0);
    let number = (last + 1).max(4);
    out.put(number as u32 - 4, 4);
    for &symbol in &LENGTH_ORDER[..number] {
        out.put(own[symbol].into(), 3);
    }
    if is_shorter {
        out.put(1, 1);
        out.put(width / 2 - 1, 3);
        out.put(count as u32 - 2, width);
    } else {
        out.put(0, 1);
    }
    let code = Code::new(&own);
    for (symbol, extra) in steps {
        code.put(symbol.into(), out);
        out.put(extra.into(), [2, 3, 7].get(usize::from(symbol).wrapping_sub(16)).copied().unwrap_or(0));
    }
}

/// Lengths with repeated ones put together, each step with what it has besides.
fn in_steps(lengths: &[u8], steps: &mut Vec<(u8, u8)>) {
    let mut last = 8;
    let mut rest = lengths;
    while let Some(&length) = rest.first() {
        let mut count = rest.iter().take_while(|&&other| other == length).count();
        rest = &rest[count..];
        if length == 0 {
            while count >= 11 {
                let part = count.min(138);
                steps.push((18, part as u8 - 11));
                count -= part;
            }
            if count >= 3 {
                steps.push((17, count as u8 - 3));
                count = 0;
            }
        } else {
            if last != length {
                steps.push((length, 0));
                count -= 1;
                last = length;
            }
            while count >= 3 {
                let part = count.min(6);
                steps.push((16, part as u8 - 3));
                count -= part;
            }
        }
        steps.extend(std::iter::repeat_n((length, 0), count));
    }
}
