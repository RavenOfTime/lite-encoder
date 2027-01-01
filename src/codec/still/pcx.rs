//! PCX, from ZSoft's "PCX File Format Technical Reference Manual", revision 5.

use super::{check_length, check_size, finished, run_length, Pixels};
use crate::filter::Picture;
use crate::{Error, Result};

const HEADER: usize = 128;
/// 256 colours at the end of a file, behind a byte that says so.
const TABLE: usize = 769;

/// The 16 colours of files that are older than their tables: those of an EGA.
const EGA: [[u8; 3]; 16] = [
    [0, 0, 0], [0, 0, 170], [0, 170, 0], [0, 170, 170], [170, 0, 0], [170, 0, 170], [170, 85, 0],
    [170, 170, 170], [85, 85, 85], [85, 85, 255], [85, 255, 85], [85, 255, 255], [255, 85, 85],
    [255, 85, 255], [255, 255, 85], [255, 255, 255],
];

fn wrong(what: &str) -> Error {
    Error::Decode(format!("PCX: {what}"))
}

pub fn is_pcx(data: &[u8]) -> bool {
    let Some(header) = data.first_chunk::<HEADER>() else { return false };
    header[0] == 10
        && matches!(header[1], 0 | 2..=5)
        && header[2] <= 1
        && matches!(header[3], 1 | 2 | 4 | 8)
        && header[64] == 0
        && matches!(header[65], 1..=4)
}

pub fn decode(data: &[u8]) -> Result<Picture> {
    if !is_pcx(data) {
        return Err(wrong("the file starts with something else"));
    }
    let short = |at: usize| u16::from_le_bytes([data[at], data[at + 1]]);
    // The first and the last column and row.
    let side = |first: usize, last: usize| u64::from(short(last)) + 1 - u64::from(short(first).min(short(last)));
    let (width, height) = check_size("PCX", side(4, 8), side(6, 10))?;
    let (version, bits, planes) = (data[1], usize::from(data[3]), usize::from(data[65]));
    let line = usize::from(short(66));
    if line < (width * bits).div_ceil(8) {
        return Err(wrong("rows that are shorter than the picture"));
    }
    if !matches!((bits, planes), (1, 1..=4) | (2 | 4, 1) | (8, 1 | 3 | 4)) {
        return Err(wrong(&format!("{planes} planes of {bits} bits")));
    }
    let row = line * planes;
    let stored = &data[HEADER..];
    check_length("PCX", row * height, stored.len(), 63)?;
    let mut rows = Vec::with_capacity(row * height);
    if data[2] == 0 {
        rows.extend_from_slice(&stored[..stored.len().min(row * height)]);
    } else {
        // The two highest bits mark a count, for the byte behind it.
        let mut bytes = stored.iter();
        while rows.len() < row * height {
            let Some(&code) = bytes.next() else { break };
            if code >= 0xC0 {
                let Some(&value) = bytes.next() else { break };
                rows.resize(rows.len() + usize::from(code & 63), value);
            } else {
                rows.push(code);
            }
        }
    }
    if rows.is_empty() {
        return Err(wrong("the file ends before its pixels do"));
    }
    rows.resize(row * height, 0);

    if bits == 8 && planes >= 3 {
        let pixel = |y: usize, x: usize| [0, 1, 2].map(|plane| rows[y * row + plane * line + x]);
        let samples = (0..height).flat_map(|y| (0..width).flat_map(move |x| pixel(y, x)));
        return Ok(finished(width, height, 3, samples.collect()));
    }
    let depth = bits * planes;
    let table: Vec<[u8; 3]> = if depth == 8 {
        let table = data.len().checked_sub(TABLE).map(|at| &data[at..]).filter(|table| table[0] == 12);
        match table {
            Some(table) => table[1..].as_chunks::<3>().0.to_vec(),
            None => (0..=255).map(|grey| [grey; 3]).collect(),
        }
    } else if depth == 1 {
        vec![[0; 3], [255; 3]]
    } else if version == 3 {
        EGA.to_vec()
    } else {
        data[16..64].as_chunks::<3>().0.to_vec()
    };
    let index = |y: usize, x: usize| {
        let shift = 8 - bits - x * bits % 8;
        // Each plane has a bit of the index, the first the lowest.
        let part = |plane: usize| {
            let byte = rows[y * row + plane * line + x * bits / 8];
            usize::from(byte >> shift) & ((1 << bits) - 1)
        };
        (0..planes).fold(0, |sum, plane| sum | part(plane) << plane)
    };
    let is_grey = table.iter().all(|&[red, green, blue]| red == green && green == blue);
    let mut samples = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let colour = table.get(index(y, x)).unwrap_or(&[0; 3]);
            samples.extend_from_slice(if is_grey { &colour[..1] } else { colour });
        }
    }
    Ok(finished(width, height, if is_grey { 1 } else { 3 }, samples))
}

pub fn encode(pixels: &Pixels) -> Result<Vec<u8>> {
    let Pixels { width, height, channels, .. } = *pixels;
    let shorts = |values: &[usize]| -> Result<Vec<u8>> {
        let short = |&value: &usize| u16::try_from(value).map(u16::to_le_bytes);
        let bytes: std::result::Result<Vec<_>, _> = values.iter().map(short).collect();
        let bytes = bytes.map_err(|_| Error::Encode(format!("a PCX file cannot hold {width}x{height}")))?;
        Ok(bytes.concat())
    };
    // Version 3.0, with runs, 8 bits, and as many points to an inch as pixels.
    let mut out = vec![10, 5, 1, 8];
    out.extend(shorts(&[0, 0, width - 1, height - 1, 72, 72])?);
    out.resize(65, 0);
    out.push(channels as u8);
    // Rows have an even length.
    let line = width.next_multiple_of(2);
    // Colours or grey.
    out.extend(shorts(&[line, if channels == 1 { 2 } else { 1 }])?);
    out.resize(HEADER, 0);
    let mut plane = vec![0; line];
    for row in pixels.rows() {
        for channel in 0..channels {
            row.iter().skip(channel).step_by(channels).zip(&mut plane).for_each(|(&from, to)| *to = from);
            // Repeating the last one costs the least.
            plane[line - 1] = if width % 2 == 0 { plane[line - 1] } else { plane[width - 1] };
            let mut at = 0;
            while at < line {
                let run = run_length(&plane[at..], 63);
                if run > 1 || plane[at] >= 0xC0 {
                    out.push(0xC0 | run as u8);
                }
                out.push(plane[at]);
                at += run;
            }
        }
    }
    if channels == 1 {
        out.push(12);
        out.extend((0..=255).flat_map(|grey| [grey; 3]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_make_an_index() {
        let mut file = vec![10, 5, 1, 1, 0, 0, 0, 0, 2, 0, 0, 0];
        file.resize(HEADER, 0);
        // Colour 9 is 27, 28, 29.
        (16..64).for_each(|at| file[at] = at as u8 - 16);
        file[65] = 4;
        file[66] = 2;
        // The pixels 9, 0 and 1.
        file.extend([0b1010_0000, 0, 0, 0, 0, 0, 0b1000_0000, 0]);
        assert_eq!(decode(&file).unwrap().planes[0], [27, 28, 29, 0, 1, 2, 3, 4, 5]);
    }
}
