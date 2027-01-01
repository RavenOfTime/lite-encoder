//! QOI, the "Quite OK Image Format", from its specification of one page
//! (qoiformat.org, version 1.0, which is in the public domain).

use super::{check_length, check_size, finished, Pixels};
use crate::filter::Picture;
use crate::{Error, Result};

const HEADER: usize = 14;
/// Behind the last pixel.
const END: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 1];
const RGB: u8 = 0xFE;
const RGBA: u8 = 0xFF;
/// The most pixels of a run.
const LONGEST: u8 = 62;

/// Where a colour is kept among the last ones seen.
fn place([red, green, blue, alpha]: [u8; 4]) -> usize {
    let sum = [(red, 3), (green, 5), (blue, 7), (alpha, 11)]
        .iter()
        .fold(0, |sum, &(value, factor)| sum + usize::from(value) * factor);
    sum % 64
}

pub fn decode(data: &[u8]) -> Result<Picture> {
    let cut = || Error::Decode("QOI: the file ends before its pixels do".into());
    let (header, mut data) = data.split_first_chunk::<HEADER>().ok_or_else(cut)?;
    if !header.starts_with(b"qoif") {
        return Err(Error::Decode("QOI: the file starts with something else".into()));
    }
    let side = |at: usize| u32::from_be_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]);
    let (width, height) = check_size("QOI", side(4).into(), side(8).into())?;
    let channels = usize::from(header[12]);
    if !matches!(channels, 3 | 4) {
        return Err(Error::Decode(format!("QOI: {channels} channels")));
    }
    let count = width * height;
    check_length("QOI", count, data.len(), usize::from(LONGEST))?;
    let mut samples = Vec::with_capacity(count * channels);
    let mut seen = [[0; 4]; 64];
    let mut pixel = [0, 0, 0, 255_u8];
    let mut left = count;
    let mut take = |count: usize| {
        let (bytes, rest) = data.split_at_checked(count)?;
        data = rest;
        Some(bytes)
    };
    while left > 0 {
        let code = take(1).ok_or_else(cut)?[0];
        let mut run = 1;
        match code {
            RGB => pixel[..3].copy_from_slice(take(3).ok_or_else(cut)?),
            RGBA => pixel.copy_from_slice(take(4).ok_or_else(cut)?),
            _ => match code >> 6 {
                0 => pixel = seen[usize::from(code)],
                1 => {
                    let steps = [code >> 4 & 3, code >> 2 & 3, code & 3];
                    for (value, step) in pixel.iter_mut().zip(steps) {
                        *value = value.wrapping_add(step).wrapping_sub(2);
                    }
                }
                2 => {
                    let next = take(1).ok_or_else(cut)?[0];
                    let green = (code & 63).wrapping_sub(32);
                    let red = green.wrapping_add(next >> 4).wrapping_sub(8);
                    let blue = green.wrapping_add(next & 15).wrapping_sub(8);
                    for (value, step) in pixel.iter_mut().zip([red, green, blue]) {
                        *value = value.wrapping_add(step);
                    }
                }
                _ => run = usize::from(code & 63) + 1,
            },
        }
        seen[place(pixel)] = pixel;
        let run = run.min(left);
        for _ in 0..run {
            samples.extend_from_slice(&pixel[..channels]);
        }
        left -= run;
    }
    Ok(finished(width, height, channels, samples))
}

pub fn encode(pixels: &Pixels) -> Result<Vec<u8>> {
    let Pixels { width, height, channels, ref samples } = *pixels;
    let mut out = b"qoif".to_vec();
    for side in [width, height] {
        let side = u32::try_from(side).map_err(|_| Error::Encode("QOI: too large a picture".into()))?;
        out.extend(side.to_be_bytes());
    }
    // sRGB, with alpha as it is.
    out.extend([channels as u8, 0]);
    let mut seen = [[0; 4]; 64];
    let mut last = [0, 0, 0, 255_u8];
    let mut run = 0;
    let count = width * height;
    for (i, stored) in samples.chunks_exact(channels).enumerate() {
        let mut pixel = [0, 0, 0, 255];
        pixel[..channels].copy_from_slice(stored);
        if pixel == last {
            run += 1;
            if run < LONGEST && i + 1 < count {
                continue;
            }
        }
        if run > 0 {
            out.push(0xC0 | (run - 1));
            run = 0;
        }
        if pixel == last {
            continue;
        }
        let at = place(pixel);
        let steps = [0, 1, 2].map(|i| pixel[i].wrapping_sub(last[i]));
        let [red, green, blue] = steps;
        // Against that of green.
        let (red_more, blue_more) = (red.wrapping_sub(green).wrapping_add(8), blue.wrapping_sub(green).wrapping_add(8));
        if seen[at] == pixel {
            out.push(at as u8);
        } else if pixel[3] != last[3] {
            out.push(RGBA);
            out.extend(pixel);
        } else if steps.iter().all(|step| step.wrapping_add(2) < 4) {
            let [red, green, blue] = steps.map(|step| step.wrapping_add(2));
            out.push(0x40 | red << 4 | green << 2 | blue);
        } else if green.wrapping_add(32) < 64 && red_more < 16 && blue_more < 16 {
            out.extend([0x80 | green.wrapping_add(32), red_more << 4 | blue_more]);
        } else {
            out.push(RGB);
            out.extend(&pixel[..3]);
        }
        seen[at] = pixel;
        last = pixel;
    }
    out.extend(END);
    Ok(out)
}
