//! TGA, from Truevision's "TGA File Format Specification", version 2.0.

use super::{check_length, check_size, finished, narrowed, Pixels};
use crate::filter::Picture;
use crate::{Error, Result};

const HEADER: usize = 18;
/// At the end of files of version 2, behind two offsets that we don't need.
const SIGNATURE: &[u8] = b"TRUEVISION-XFILE.\0";

fn wrong(what: &str) -> Error {
    Error::Decode(format!("TGA: {what}"))
}

struct Header {
    /// What stands between header and colours.
    comment: usize,
    /// Of the colours that indices stand for: the first index, how many there are,
    /// and their bits.
    first: usize,
    count: usize,
    colour_bits: usize,
    /// 1 for indices, 2 for colours, 3 for grey.
    kind: u8,
    is_packed: bool,
    width: u16,
    height: u16,
    bits: usize,
    alpha_bits: u8,
    is_top_down: bool,
    is_right_to_left: bool,
}

impl Header {
    /// Nothing if a field has a value that it cannot have.
    fn read(data: &[u8]) -> Option<Header> {
        let data = data.first_chunk::<HEADER>()?;
        let short = |at: usize| u16::from_le_bytes([data[at], data[at + 1]]);
        let header = Header {
            comment: data[0].into(),
            first: short(3).into(),
            count: short(5).into(),
            colour_bits: data[7].into(),
            kind: data[2] & 7,
            is_packed: data[2] & 8 != 0,
            width: short(12),
            height: short(14),
            bits: data[16].into(),
            alpha_bits: data[17] & 15,
            is_top_down: data[17] & 0x20 != 0,
            is_right_to_left: data[17] & 0x10 != 0,
        };
        let fits = data[2] & 0xF0 == 0
            && data[17] & 0xC0 == 0
            && header.width > 0
            && header.height > 0
            && match header.kind {
                1 => {
                    data[1] == 1
                        && matches!(header.bits, 8 | 15 | 16)
                        && matches!(header.colour_bits, 15 | 16 | 24 | 32)
                        && header.count > 0
                }
                2 => data[1] <= 1 && matches!(header.bits, 15 | 16 | 24 | 32),
                3 => data[1] <= 1 && matches!(header.bits, 8 | 16),
                _ => false,
            };
        fits.then_some(header)
    }
}

/// Whether this looks like the start of a TGA file. There is nothing to know it
/// by, so that the fields without a meaning have to be zero as well.
pub fn is_tga(data: &[u8]) -> bool {
    let Some(header) = Header::read(data) else { return false };
    let has_colours = data[1] == 1;
    let is_usual = matches!(header.alpha_bits, 0 | 1 | 8);
    is_usual && (has_colours || data[3..8].iter().all(|&byte| byte == 0))
}

/// One stored pixel, or colour of a table, as RGBA.
fn colour(stored: &[u8]) -> [u8; 4] {
    match *stored {
        [low, high] => {
            let value = u16::from_le_bytes([low, high]);
            let part = |shift: u16| narrowed((value >> shift & 31).into(), 31);
            [part(10), part(5), part(0), if value >> 15 == 0 { 0 } else { 255 }]
        }
        [blue, green, red] => [red, green, blue, 255],
        [blue, green, red, alpha] => [red, green, blue, alpha],
        _ => [0; 4],
    }
}

pub fn decode(data: &[u8]) -> Result<Picture> {
    let header = Header::read(data).ok_or_else(|| wrong("the header is not that of a picture"))?;
    let (width, height) = check_size("TGA", header.width.into(), header.height.into())?;
    let colour_size = header.colour_bits.div_ceil(8);
    let at = HEADER + header.comment;
    let has_colours = data[1] == 1;
    let pixels = at + if has_colours { header.count * colour_size } else { 0 };
    let stored = data.get(pixels..).ok_or_else(|| wrong("the file ends before its pixels do"))?;
    let size = header.bits.div_ceil(8);
    let length = width * height * size;
    // A run is of at most 128 pixels.
    check_length("TGA", length, stored.len(), if header.is_packed { 128 } else { 1 })?;
    let unpacked;
    let stored = if header.is_packed {
        unpacked = unpack(stored, size, length);
        &unpacked[..]
    } else {
        stored.get(..length).ok_or_else(|| wrong("the file ends before its pixels do"))?
    };
    let has_alpha = match header.kind {
        1 => header.colour_bits == 32,
        2 => (header.bits == 32 && header.alpha_bits != 0) || (header.bits == 16 && header.alpha_bits == 1),
        _ => header.bits == 16,
    };
    // A table may start behind index 0. Those that it leaves out are black.
    let table = if header.kind == 1 { &data[at..pixels] } else { &[] };
    let look_up = |index: usize| {
        let at = index.checked_sub(header.first).map(|index| index * colour_size);
        at.and_then(|at| table.get(at..at + colour_size)).map_or([0, 0, 0, 255], colour)
    };
    let is_grey = header.kind == 3 && !has_alpha;
    let channels = if is_grey { 1 } else if has_alpha { 4 } else { 3 };
    let mut samples = Vec::with_capacity(width * height * channels);
    for y in 0..height {
        let y = if header.is_top_down { y } else { height - 1 - y };
        let row = &stored[y * width * size..][..width * size];
        for x in 0..width {
            let x = if header.is_right_to_left { width - 1 - x } else { x };
            let pixel = &row[x * size..][..size];
            let colour = match (header.kind, pixel) {
                (1, &[index]) => look_up(index.into()),
                (1, &[low, high]) => look_up(u16::from_le_bytes([low, high]).into()),
                (3, &[grey]) => [grey; 4],
                (3, &[grey, alpha]) => [grey, grey, grey, alpha],
                _ => colour(pixel),
            };
            samples.extend_from_slice(&colour[..channels]);
        }
    }
    Ok(finished(width, height, channels, samples))
}

/// Runs: a byte n up to 127 stands in front of n + 1 pixels, and one from 128 on
/// says that the next pixel is there n - 127 times. What is missing is zero.
fn unpack(mut data: &[u8], size: usize, length: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(length);
    while out.len() < length {
        let Some((&code, rest)) = data.split_first() else { break };
        let count = usize::from(code & 127) + 1;
        let taken = if code < 128 { count * size } else { size };
        let (pixels, rest) = rest.split_at(taken.min(rest.len()));
        if code < 128 {
            out.extend_from_slice(pixels);
        } else {
            (0..count).for_each(|_| out.extend_from_slice(pixels));
        }
        data = rest;
    }
    out.resize(length, 0);
    out
}

pub fn encode(pixels: &Pixels) -> Result<Vec<u8>> {
    let Pixels { width, height, channels, .. } = *pixels;
    let [Ok(across), Ok(down)] = [width, height].map(u16::try_from) else {
        return Err(Error::Encode(format!("a TGA file cannot hold {width}x{height}")));
    };
    let kind = if channels == 1 { 11 } else { 10 };
    let mut out = vec![0, 0, kind, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    out.extend([across, down].iter().flat_map(|side| side.to_le_bytes()));
    // From the top down, with 8 bits of alpha or none.
    out.extend([8 * channels as u8, if channels == 4 { 0x28 } else { 0x20 }]);
    let mut stored = Vec::new();
    for row in pixels.rows() {
        // Runs end with the row.
        stored.clear();
        stored.extend(row.chunks_exact(channels).map(|pixel| {
            let mut value = [0; 4];
            value[..channels].copy_from_slice(pixel);
            if channels > 1 {
                value.swap(0, 2);
            }
            value
        }));
        pack(&stored, channels, &mut out);
    }
    // No extension area and no developer directory.
    out.extend([0; 8]);
    out.extend(SIGNATURE);
    Ok(out)
}

fn pack(row: &[[u8; 4]], size: usize, out: &mut Vec<u8>) {
    let is_run = |at: usize| row.get(at + 1) == Some(&row[at]);
    let mut at = 0;
    while at < row.len() {
        let start = at;
        if is_run(at) {
            let run = row[at..].iter().take(128).take_while(|&pixel| *pixel == row[at]).count();
            out.push((run + 127) as u8);
            out.extend_from_slice(&row[at][..size]);
            at += run;
            continue;
        }
        while at < row.len() && at - start < 128 && !is_run(at) {
            at += 1;
        }
        out.push((at - start - 1) as u8);
        row[start..at].iter().for_each(|pixel| out.extend_from_slice(&pixel[..size]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_pixels_can_go_either_way() {
        let file = |flags: u8| {
            let mut file = vec![0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 8, flags];
            file.extend([1, 2, 3, 4]);
            decode(&file).unwrap().planes.remove(0)
        };
        assert_eq!(file(0x20), [1, 2, 3, 4]);
        assert_eq!(file(0), [3, 4, 1, 2]);
        assert_eq!(file(0x30), [2, 1, 4, 3]);
    }

    #[test]
    fn indices_stand_for_colours() {
        // Two colours with 16 bits, the first for index 5, and a comment.
        let mut file = vec![2, 1, 1, 5, 0, 2, 0, 16, 0, 0, 0, 0, 3, 0, 1, 0, 8, 0x20];
        file.extend(b"hi\x00\x7C\x1F\x00\x05\x06\x07");
        assert!(is_tga(&file));
        assert_eq!(decode(&file).unwrap().planes[0], [255, 0, 0, 0, 0, 255, 0, 0, 0]);
    }

    #[test]
    fn runs_are_short() {
        let mut out = Vec::new();
        pack(&[[7; 4]; 300], 1, &mut out);
        assert_eq!(out, [255, 7, 255, 7, 171, 7]);
    }
}
