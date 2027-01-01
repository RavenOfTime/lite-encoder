//! SGI's pictures, from Paul Haeberli's "The SGI Image File Format", version 1.00.

use super::{check_length, check_size, finished, narrowed, run_length, Pixels};
use crate::filter::Picture;
use crate::{Error, Result};

const HEADER: usize = 512;
const MAGIC: [u8; 2] = [0x01, 0xDA];

fn wrong(what: &str) -> Error {
    Error::Decode(format!("SGI: {what}"))
}

pub fn is_sgi(data: &[u8]) -> bool {
    data.starts_with(&MAGIC)
        && matches!(data.get(2..4), Some([0 | 1, 1 | 2]))
        && matches!(data.get(4..6), Some([0, 1..=3]))
}

pub fn decode(data: &[u8]) -> Result<Picture> {
    if !is_sgi(data) || data.len() < HEADER {
        return Err(wrong("the file starts with something else"));
    }
    let short = |at: usize| u64::from(u16::from_be_bytes([data[at], data[at + 1]]));
    let (is_packed, size, dimensions) = (data[2] == 1, usize::from(data[3]), data[5]);
    let (width, height) = check_size("SGI", short(6), if dimensions == 1 { 1 } else { short(8) })?;
    let channels = if dimensions == 3 { short(10) as usize } else { 1 };
    if !(1..=4).contains(&channels) {
        return Err(wrong(&format!("{channels} channels")));
    }
    let stored = &data[HEADER..];
    // A row of runs takes up its two numbers at least, and a run is of 127.
    let most = if is_packed { 127 } else { 1 };
    check_length("SGI", width * height * channels * size, stored.len(), most)?;
    let rows = height * channels;
    let number = |at: usize| {
        let bytes = stored.get(at * 4..at * 4 + 4)?;
        Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize)
    };
    // Grey with alpha becomes RGBA.
    let out_channels = if channels == 2 { 4 } else { channels };
    let mut samples = vec![0; width * height * out_channels];
    let mut row = vec![0; width];
    for channel in 0..channels {
        for y in 0..height {
            // All rows of a channel together, the lowest first.
            let at = channel * height + y;
            row.fill(0);
            if is_packed {
                let (Some(start), Some(length)) = (number(at), number(rows + at)) else {
                    return Err(wrong("the file ends in its tables"));
                };
                let end = data.len().min(start.saturating_add(length));
                unpack(data.get(start..end).unwrap_or(&[]), size, &mut row);
            } else {
                let start = at * width * size;
                let bytes = stored.get(start..start + width * size);
                let bytes = bytes.ok_or_else(|| wrong("the file ends before its pixels do"))?;
                row.iter_mut().zip(bytes.chunks_exact(size)).for_each(|(to, from)| *to = sample(from));
            }
            let out = &mut samples[(height - 1 - y) * width * out_channels..][..width * out_channels];
            let places = if channels == 2 && channel == 0 { 0..3 } else if channels == 2 { 3..4 } else { channel..channel + 1 };
            for place in places {
                out[place..].iter_mut().step_by(out_channels).zip(&row).for_each(|(to, &from)| *to = from);
            }
        }
    }
    Ok(finished(width, height, out_channels, samples))
}

fn sample(bytes: &[u8]) -> u8 {
    match *bytes {
        [high, low] => narrowed(u16::from_be_bytes([high, low]).into(), 65_535),
        _ => bytes[0],
    }
}

/// Counts and samples, all of one size: seven bits say how many, and the eighth that
/// so many samples follow, and not one for all. 0 ends the row.
fn unpack(data: &[u8], size: usize, row: &mut [u8]) {
    let mut stored = data.chunks_exact(size);
    let mut at = 0;
    while let Some(code) = stored.next() {
        let code = code[size - 1];
        let count = usize::from(code & 127).min(row.len() - at);
        if count == 0 {
            break;
        }
        let out = &mut row[at..at + count];
        if code & 128 == 0 {
            let Some(value) = stored.next() else { break };
            out.fill(sample(value));
        } else {
            out.iter_mut().zip(&mut stored).for_each(|(to, from)| *to = sample(from));
        }
        at += count;
    }
}

pub fn encode(pixels: &Pixels) -> Result<Vec<u8>> {
    let Pixels { width, height, channels, ref samples } = *pixels;
    let [Ok(across), Ok(down)] = [width, height].map(u16::try_from) else {
        return Err(Error::Encode(format!("an SGI file cannot hold {width}x{height}")));
    };
    // Runs, one byte a sample, and two dimensions or, with channels, three.
    let mut out = MAGIC.to_vec();
    out.extend([1, 1, 0, if channels == 1 { 2 } else { 3 }]);
    out.extend([across, down, channels as u16].iter().flat_map(|side| side.to_be_bytes()));
    out.extend([0, 255].iter().flat_map(|value: &u32| value.to_be_bytes()));
    let rows = height * channels;
    out.resize(HEADER + rows * 8, 0);
    let mut row = vec![0; width];
    for i in 0..rows {
        let (channel, y) = (i / height, height - 1 - i % height);
        let from = samples[y * width * channels + channel..].iter().step_by(channels);
        row.iter_mut().zip(from).for_each(|(to, &from)| *to = from);
        let start = out.len();
        pack(&row, &mut out);
        let length = out.len() - start;
        for (at, value) in [(i, start), (rows + i, length)] {
            let value = u32::try_from(value).map_err(|_| Error::Encode("SGI: too large a picture".into()))?;
            out[HEADER + at * 4..][..4].copy_from_slice(&value.to_be_bytes());
        }
    }
    Ok(out)
}

fn pack(row: &[u8], out: &mut Vec<u8>) {
    let mut at = 0;
    while at < row.len() {
        let run = run_length(&row[at..], 127);
        if run >= 3 {
            out.extend([run as u8, row[at]]);
            at += run;
            continue;
        }
        let start = at;
        while at < row.len() && at - start < 127 && run_length(&row[at..], 3) < 3 {
            at += 1;
        }
        out.push(0x80 | (at - start) as u8);
        out.extend_from_slice(&row[start..at]);
    }
    out.push(0);
}
