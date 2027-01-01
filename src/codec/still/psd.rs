//! Photoshop's files, from Adobe's "Photoshop File Formats Specification". Reads the
//! picture of all layers together, which most files have at their end.

use super::{check_size, finished, from_float, narrowed, unpack_bits};
use crate::codec::deflate::zlib_expand;
use crate::filter::Picture;
use crate::{Error, Result};

fn wrong(what: &str) -> Error {
    Error::Decode(format!("PSD: {what}"))
}

/// Walks through the file, whose numbers have the high byte first.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(count).ok_or_else(|| wrong("the file ends early"))?;
        self.0 = rest;
        Ok(taken)
    }

    fn number(&mut self, size: usize) -> Result<usize> {
        Ok(self.take(size)?.iter().fold(0, |sum, &byte| sum << 8 | usize::from(byte)))
    }

    /// A part with its length in front.
    fn part(&mut self) -> Result<&'a [u8]> {
        let length = self.number(4)?;
        self.take(length)
    }
}

pub fn decode(data: &[u8]) -> Result<Picture> {
    let mut reader = Reader(data);
    if reader.take(6)? != b"8BPS\0\x01" {
        return Err(wrong("the file starts with something else"));
    }
    reader.take(6)?;
    let channels = reader.number(2)?;
    let (height, width) = (reader.number(4)?, reader.number(4)?);
    let (width, height) = check_size("PSD", width as u64, height as u64)?;
    let (bits, mode) = (reader.number(2)?, reader.number(2)?);
    let table = reader.part()?;
    let _resources = reader.part()?;
    let layers = reader.part()?;
    // The number of layers is behind the length of their part. Below zero, the first
    // channel behind the colours says how much each pixel covers.
    let has_layer_alpha = layers.get(4).is_some_and(|byte| byte & 0x80 != 0);
    let colours = match mode {
        0 | 1 | 2 | 8 => 1,
        3 => 3,
        4 => 4,
        other => return Err(wrong(&format!("colours of mode {other} are not supported"))),
    };
    if !matches!(bits, 1 | 8 | 16 | 32) || !(colours..=56).contains(&channels) {
        return Err(wrong(&format!("{channels} channels of {bits} bits")));
    }
    let has_alpha = has_layer_alpha && channels > colours;
    let wanted = colours + usize::from(has_alpha);
    let stride = (width * bits).div_ceil(8);
    let packing = reader.number(2)?;
    // A plane for each channel.
    let mut planes = vec![0; stride * height * wanted];
    match packing {
        0 => {
            let length = planes.len();
            planes.copy_from_slice(reader.take(length)?);
        }
        1 => {
            let lengths = reader.take(height * channels * 2)?.as_chunks::<2>().0;
            for (row, &length) in planes.chunks_exact_mut(stride).zip(lengths) {
                let stored = reader.take(u16::from_be_bytes(length).into())?;
                unpack_bits(stored, row);
            }
        }
        2 | 3 => {
            let expanded = zlib_expand(reader.0, stride * height * channels)?;
            let length = planes.len().min(expanded.len());
            planes[..length].copy_from_slice(&expanded[..length]);
            if packing == 3 {
                undo_prediction(&mut planes, stride, bits);
            }
        }
        other => return Err(wrong(&format!("packing {other} is not known"))),
    }
    let sample = |channel: usize, y: usize, x: usize| {
        let row = &planes[(channel * height + y) * stride..][..stride];
        match bits {
            // A bit is ink.
            1 => 255 * (1 - (row[x / 8] >> (7 - x % 8) & 1)),
            8 => row[x],
            16 => narrowed(u16::from_be_bytes([row[x * 2], row[x * 2 + 1]]).into(), 65_535),
            _ => {
                let at = x * 4;
                from_float(f32::from_be_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]))
            }
        }
    };
    let out_channels = if has_alpha { 4 } else if matches!(mode, 0 | 1 | 8) { 1 } else { 3 };
    let mut out = Vec::with_capacity(width * height * out_channels);
    for y in 0..height {
        for x in 0..width {
            let first = sample(0, y, x);
            let colour = match mode {
                2 => {
                    // All reds, all greens, all blues.
                    let index = usize::from(first);
                    [0, 256, 512].map(|at| table.get(at + index).copied().unwrap_or(0))
                }
                3 => [first, sample(1, y, x), sample(2, y, x)],
                4 => {
                    // 255 is no ink.
                    let light = u32::from(sample(3, y, x));
                    [first, sample(1, y, x), sample(2, y, x)]
                        .map(|value| ((u32::from(value) * light + 127) / 255) as u8)
                }
                _ => [first; 3],
            };
            let alpha = if has_alpha { sample(colours, y, x) } else { 255 };
            let pixel = [colour[0], colour[1], colour[2], alpha];
            out.extend_from_slice(&pixel[..out_channels]);
        }
    }
    Ok(finished(width, height, out_channels, out))
}

/// Differences to the sample on the left.
fn undo_prediction(planes: &mut [u8], stride: usize, bits: usize) {
    for row in planes.chunks_exact_mut(stride) {
        if bits == 16 {
            let mut last = 0_u16;
            for pair in row.as_chunks_mut::<2>().0 {
                last = last.wrapping_add(u16::from_be_bytes(*pair));
                *pair = last.to_be_bytes();
            }
        } else {
            (1..row.len()).for_each(|i| row[i] = row[i].wrapping_add(row[i - 1]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(mode: u8, channels: u8, table: &[u8], layers: &[u8], pixels: &[u8]) -> Vec<u8> {
        let mut out = b"8BPS\0\x01\0\0\0\0\0\0".to_vec();
        out.extend([0, channels, 0, 0, 0, 1, 0, 0, 0, 2, 0, 8, 0, mode]);
        for part in [table, &[], layers] {
            out.extend((part.len() as u32).to_be_bytes());
            out.extend(part);
        }
        out.extend(pixels);
        out
    }

    #[test]
    fn channels_have_planes() {
        let rgb = file(3, 3, &[], &[], &[0, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(decode(&rgb).unwrap().planes[0], [1, 3, 5, 2, 4, 6]);
        // Runs, with a fourth channel that is alpha only if the layers say so.
        let packed = [0, 1, 0, 2, 0, 2, 0, 2, 0, 2, 0xFF, 9, 0xFF, 8, 0xFF, 7, 0xFF, 6];
        let of = |layers: &[u8]| decode(&file(3, 4, &[], layers, &packed)).unwrap().planes.remove(0);
        assert_eq!(of(&[]), [9, 8, 7, 9, 8, 7]);
        assert_eq!(of(&[0, 0, 0, 2, 0xFF, 0xFF]), [9, 8, 7, 6, 9, 8, 7, 6]);
    }

    #[test]
    fn inks_and_tables_become_colours() {
        let inks = file(4, 4, &[], &[], &[0, 0, 255, 0, 255, 0, 255, 0, 255, 255]);
        assert_eq!(decode(&inks).unwrap().planes[0], [255, 255, 255, 0, 0, 0]);
        let mut table = vec![0; 768];
        (table[5], table[261], table[517]) = (1, 2, 3);
        assert_eq!(decode(&file(2, 1, &table, &[], &[0, 0, 5, 0])).unwrap().planes[0], [1, 2, 3, 0, 0, 0]);
    }
}
