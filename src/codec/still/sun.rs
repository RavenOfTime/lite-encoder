//! Sun's raster files, from the manual page `rasterfile(5)` of SunOS.

use super::{check_length, check_size, finished, run_length, Pixels};
use crate::filter::Picture;
use crate::{Error, Result};

pub const MAGIC: [u8; 4] = [0x59, 0xA6, 0x6A, 0x95];
const HEADER: usize = 32;
/// Stands in front of a run, and in front of 0 for itself.
const MARK: u8 = 0x80;

fn wrong(what: &str) -> Error {
    Error::Decode(format!("Sun raster: {what}"))
}

pub fn decode(data: &[u8]) -> Result<Picture> {
    if !data.starts_with(&MAGIC) || data.len() < HEADER {
        return Err(wrong("the file starts with something else"));
    }
    let word = |i: usize| u32::from_be_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
    let (width, height) = check_size("Sun raster", word(1).into(), word(2).into())?;
    // Types: old, standard, with runs, and with red first.
    let (bits, kind, map_kind, map_length) = (word(3) as usize, word(5), word(6), word(7) as usize);
    if !matches!(bits, 1 | 8 | 24 | 32) || kind > 3 {
        return Err(wrong(&format!("{bits} bits of type {kind}")));
    }
    let rest = &data[HEADER..];
    let map = rest.get(..map_length).ok_or_else(|| wrong("the file ends in its colours"))?;
    let stored = &rest[map_length..];
    // Rows have an even number of bytes.
    let stride = (width * bits).div_ceil(16) * 2;
    check_length("Sun raster", stride * height, stored.len(), if kind == 2 { 128 } else { 1 })?;
    let unpacked;
    let rows = if kind == 2 {
        unpacked = unpack(stored, stride * height);
        &unpacked[..]
    } else {
        // Some files lack the padding of the last row.
        let least = stride * (height - 1) + (width * bits).div_ceil(8);
        if stored.len() < least {
            return Err(wrong("the file ends before its pixels do"));
        }
        stored
    };
    // First all reds, then all greens.
    let third = map.len() / 3;
    let has_map = map_kind == 1 && third > 0;
    let look_up = |index: usize| [0, 1, 2].map(|i| if index < third { map[i * third + index] } else { 0 });
    let is_grey = !has_map && bits <= 8;
    let mut samples = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let row = &rows[y * stride..];
        for x in 0..width {
            let colour = match bits {
                1 => {
                    let bit = row[x / 8] >> (7 - x % 8) & 1;
                    // Without colours a bit is ink.
                    if has_map { look_up(bit.into()) } else { [255 * (1 - bit); 3] }
                }
                8 => if has_map { look_up(row[x].into()) } else { [row[x]; 3] },
                bits => {
                    // With 32 bits the first byte means nothing.
                    let size = bits / 8;
                    let pixel = &row[x * size + size - 3..][..3];
                    if kind == 3 { [pixel[0], pixel[1], pixel[2]] } else { [pixel[2], pixel[1], pixel[0]] }
                }
            };
            samples.extend_from_slice(if is_grey { &colour[..1] } else { &colour });
        }
    }
    Ok(finished(width, height, if is_grey { 1 } else { 3 }, samples))
}

fn unpack(data: &[u8], length: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(length);
    let mut bytes = data.iter().copied();
    while out.len() < length {
        match bytes.next() {
            Some(MARK) => match (bytes.next(), bytes.next()) {
                (Some(0), next) => {
                    out.push(MARK);
                    // It is no part of this.
                    if let Some(next) = next {
                        bytes = data[data.len() - bytes.len() - 1..].iter().copied();
                        debug_assert_eq!(bytes.clone().next(), Some(next));
                    }
                }
                (Some(count), Some(value)) => out.resize(out.len() + usize::from(count) + 1, value),
                _ => break,
            },
            Some(value) => out.push(value),
            None => break,
        }
    }
    out.resize(length, 0);
    out
}

pub fn encode(pixels: &Pixels) -> Vec<u8> {
    let Pixels { width, height, channels, .. } = *pixels;
    let stride = (width * channels).next_multiple_of(2);
    let mut packed = Vec::new();
    let mut row = vec![0; stride];
    for from in pixels.rows() {
        row[..from.len()].copy_from_slice(from);
        // Blue comes first.
        if channels == 3 {
            row[..from.len()].as_chunks_mut::<3>().0.iter_mut().for_each(|pixel| pixel.swap(0, 2));
        }
        let mut at = 0;
        while at < stride {
            let run = run_length(&row[at..], 256);
            match (run, row[at]) {
                (1 | 2, MARK) => packed.extend([MARK, 0].repeat(run)),
                (1 | 2, value) => packed.resize(packed.len() + run, value),
                (_, value) => packed.extend([MARK, (run - 1) as u8, value]),
            }
            at += run;
        }
    }
    let mut out = MAGIC.to_vec();
    let fields = [width, height, 8 * channels, packed.len(), 2, 0, 0];
    out.extend(fields.iter().flat_map(|&field| (field as u32).to_be_bytes()));
    out.extend(packed);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mark_can_stand_for_itself() {
        assert_eq!(unpack(&[1, 0x80, 0, 5, 0x80, 2, 9, 0x80, 0], 7), [1, 0x80, 5, 9, 9, 9, 0x80]);
    }
}
