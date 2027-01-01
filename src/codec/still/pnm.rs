//! Netpbm's formats, from the manual pages `pbm(5)`, `pgm(5)`, `ppm(5)` and
//! `pam(5)`, and the floats of PFM as Paul Debevec's page describes them.

use super::{check_length, check_size, finished, from_float, narrowed, Pixels, StillKind};
use crate::filter::Picture;
use crate::{Error, Result};

fn wrong(what: &str) -> Error {
    Error::Decode(format!("PNM: {what}"))
}

/// The kind of file that starts so.
pub fn kind(data: &[u8]) -> Option<StillKind> {
    let (&[b'P', digit], rest) = data.split_first_chunk::<2>()? else { return None };
    // Text that starts with P and a digit goes on with something else.
    let mut rest = rest.iter().copied().skip_while(|byte| byte.is_ascii_whitespace());
    if !data.get(2)?.is_ascii_whitespace() && data[2] != b'#' {
        return None;
    }
    let next = rest.next()?;
    let is_header = if digit == b'7' { next.is_ascii_uppercase() } else { next.is_ascii_digit() };
    if !is_header && next != b'#' {
        return None;
    }
    Some(match digit {
        b'1' | b'4' => StillKind::Pbm,
        b'2' | b'5' => StillKind::Pgm,
        b'3' | b'6' => StillKind::Ppm,
        b'7' => StillKind::Pam,
        b'F' | b'f' => StillKind::Pfm,
        _ => return None,
    })
}

/// Walks through the words of a header.
struct Words<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Words<'a> {
    /// The next word, behind white space and comments.
    fn next(&mut self) -> Result<&'a [u8]> {
        loop {
            match self.data.get(self.at) {
                Some(b'#') => self.skip_line(),
                Some(byte) if byte.is_ascii_whitespace() => self.at += 1,
                Some(_) => break,
                None => return Err(wrong("the file ends in its header")),
            }
        }
        let start = self.at;
        let is_word = |byte: &&u8| !byte.is_ascii_whitespace() && **byte != b'#';
        self.at += self.data[start..].iter().take_while(is_word).count();
        Ok(&self.data[start..self.at])
    }

    fn skip_line(&mut self) {
        let rest = &self.data[self.at..];
        self.at += rest.iter().position(|&byte| byte == b'\n').map_or(rest.len(), |at| at + 1);
    }

    fn text(&mut self) -> Result<&'a str> {
        std::str::from_utf8(self.next()?).map_err(|_| wrong("a word that is no text"))
    }

    fn number(&mut self) -> Result<u32> {
        let word = self.text()?;
        word.parse().map_err(|_| wrong(&format!("`{word}` where a number should be")))
    }

    /// What stands behind the one white space at the end of the header.
    fn rest(&self) -> &'a [u8] {
        self.data.get(self.at + 1..).unwrap_or(&[])
    }
}

/// The length of a file by its header, if its samples are bytes.
pub fn length(data: &[u8]) -> Option<usize> {
    let mut words = Words { data, at: 0 };
    let size = |most: usize| if most > 255 { 2 } else { 1 };
    let pixels = match words.next().ok()? {
        b"P7" => {
            let header = Header::read(&mut words).ok()?;
            header.width * header.height * header.channels * size(header.most as usize)
        }
        &[b'P', digit @ (b'4'..=b'6' | b'F' | b'f')] => {
            let [width, height] = [words.number().ok()? as usize, words.number().ok()? as usize];
            if digit == b'4' {
                // Without a third number, so that samples are next.
                return (words.at + 1).checked_add(width.div_ceil(8).checked_mul(height)?);
            }
            let last = words.text().ok()?;
            match digit {
                b'5' => width.checked_mul(height)?.checked_mul(size(last.parse().ok()?))?,
                b'6' => width.checked_mul(height)?.checked_mul(3 * size(last.parse().ok()?))?,
                b'f' => width.checked_mul(height)?.checked_mul(4)?,
                _ => width.checked_mul(height)?.checked_mul(12)?,
            }
        }
        _ => return None,
    };
    (words.at + 1).checked_add(pixels)
}

/// Decode the first picture of a file.
pub fn decode(data: &[u8]) -> Result<Picture> {
    let mut words = Words { data, at: 0 };
    let magic = words.next()?;
    match magic {
        b"P7" => return decode_any(words),
        b"PF" | b"Pf" => return decode_floats(words, if magic == b"PF" { 3 } else { 1 }),
        [b'P', b'1'..=b'6'] => {}
        _ => return Err(wrong("the file starts with something else")),
    }
    let (width, height) = (words.number()?, words.number()?);
    let (width, height) = check_size("PNM", width.into(), height.into())?;
    let digit = magic[1];
    let channels = if matches!(digit, b'3' | b'6') { 3 } else { 1 };
    let count = width * height * channels;
    if matches!(digit, b'1' | b'4') {
        // A bit that is set is black.
        let samples = if digit == b'1' {
            // The digits need nothing between them.
            let bits = words.data[words.at..].iter().filter(|&&byte| matches!(byte, b'0' | b'1'));
            bits.take(count).map(|&bit| if bit == b'1' { 0 } else { 255 }).collect::<Vec<u8>>()
        } else {
            let rows = words.rest().chunks_exact(width.div_ceil(8)).take(height);
            rows.flat_map(|row| (0..width).map(|x| if row[x / 8] << (x % 8) & 128 == 0 { 255 } else { 0 }))
                .collect()
        };
        return complete(width, height, 1, samples);
    }
    let most = most(words.number()?)?;
    let samples = if matches!(digit, b'2' | b'3') {
        check_length("PNM", count, data.len(), 1)?;
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            samples.push(narrowed(words.number()?, most));
        }
        samples
    } else {
        stored(words.rest(), count, most)
    };
    complete(width, height, channels, samples)
}

fn most(value: u32) -> Result<u32> {
    if (1..=65_535).contains(&value) {
        return Ok(value);
    }
    Err(wrong(&format!("samples up to {value}")))
}

/// So many samples of one byte, or of two with the high one first.
fn stored(data: &[u8], count: usize, most: u32) -> Vec<u8> {
    if most == 255 {
        return data[..count.min(data.len())].to_vec();
    }
    if most < 256 {
        return data.iter().take(count).map(|&value| narrowed(value.into(), most)).collect();
    }
    let pairs = data.as_chunks::<2>().0.iter().take(count);
    pairs.map(|&pair| narrowed(u16::from_be_bytes(pair).into(), most)).collect()
}

fn complete(width: usize, height: usize, channels: usize, samples: Vec<u8>) -> Result<Picture> {
    if samples.len() < width * height * channels {
        return Err(wrong("the file ends before its pixels do"));
    }
    Ok(finished(width, height, channels, samples))
}

/// What a PAM file says: lines with a name and a value each, up to `ENDHDR`.
struct Header {
    width: usize,
    height: usize,
    channels: usize,
    most: u32,
}

impl Header {
    fn read(words: &mut Words) -> Result<Header> {
        let [mut width, mut height, mut depth, mut maximum] = [0; 4];
        loop {
            match words.text()? {
                "WIDTH" => width = words.number()?,
                "HEIGHT" => height = words.number()?,
                "DEPTH" => depth = words.number()?,
                "MAXVAL" => maximum = words.number()?,
                // The number of samples says as much.
                "TUPLTYPE" => words.skip_line(),
                "ENDHDR" => break,
                other => return Err(wrong(&format!("a PAM header with `{other}`"))),
            }
        }
        let (width, height) = check_size("PNM", width.into(), height.into())?;
        let channels = depth as usize;
        if !(1..=4).contains(&channels) {
            return Err(wrong(&format!("{depth} samples a pixel")));
        }
        Ok(Header { width, height, channels, most: most(maximum)? })
    }
}

fn decode_any(mut words: Words) -> Result<Picture> {
    let Header { width, height, channels, most } = Header::read(&mut words)?;
    let samples = stored(words.rest(), width * height * channels, most);
    if samples.len() < width * height * channels {
        return Err(wrong("the file ends before its pixels do"));
    }
    if channels == 2 {
        // Grey and alpha.
        let pairs = samples.as_chunks::<2>().0;
        let samples = pairs.iter().flat_map(|&[grey, alpha]| [grey, grey, grey, alpha]);
        return Ok(finished(width, height, 4, samples.collect()));
    }
    Ok(finished(width, height, channels, samples))
}

/// PFM: the sign of the third number says which byte comes first, and the lowest
/// row is the first.
fn decode_floats(mut words: Words, channels: usize) -> Result<Picture> {
    let (width, height) = (words.number()?, words.number()?);
    let (width, height) = check_size("PNM", width.into(), height.into())?;
    let scale: f32 = words.text()?.parse().map_err(|_| wrong("a scale that is no number"))?;
    let row = width * channels;
    let data = words.rest();
    if data.len() < row * height * 4 {
        return Err(wrong("the file ends before its pixels do"));
    }
    let read = if scale < 0.0 { f32::from_le_bytes } else { f32::from_be_bytes };
    let rows = data[..row * height * 4].chunks_exact(row * 4).rev();
    let samples = rows.flat_map(|row| row.as_chunks::<4>().0.iter().map(|&value| from_float(read(value))));
    Ok(finished(width, height, channels, samples.collect()))
}

/// The thresholds of an ordered dither (B. Bayer, "An Optimum Method for Two-Level
/// Rendition of Continuous-Tone Pictures", 1973), 0 to 63.
fn threshold(x: usize, y: usize) -> usize {
    // The bits of x ^ y and of y in turn, the lowest ones first in weight.
    let (mixed, y) = (x ^ y, y);
    (0..3).fold(0, |sum, bit| sum << 2 | (mixed >> bit & 1) << 1 | (y >> bit & 1))
}

pub fn encode(kind: StillKind, pixels: &Pixels) -> Vec<u8> {
    let Pixels { width, height, channels, ref samples } = *pixels;
    match kind {
        StillKind::Pbm => {
            let mut out = format!("P4\n{width} {height}\n").into_bytes();
            for (y, row) in pixels.rows().enumerate() {
                let is_black = |(x, &value): (usize, &u8)| {
                    // 0 is always black and 255 always white.
                    usize::from(value) * 64 <= threshold(x % 8, y % 8) * 255 + 127
                };
                let bits: Vec<bool> = row.iter().enumerate().map(is_black).collect();
                out.extend(bits.chunks(8).map(|bits| {
                    bits.iter().enumerate().fold(0, |byte, (i, &bit)| byte | u8::from(bit) << (7 - i))
                }));
            }
            out
        }
        StillKind::Pam => {
            let name = ["GRAYSCALE", "", "RGB", "RGB_ALPHA"][channels - 1];
            let header = format!(
                "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH {channels}\nMAXVAL 255\n\
                 TUPLTYPE {name}\nENDHDR\n"
            );
            [header.as_bytes(), samples].concat()
        }
        StillKind::Pfm => {
            let magic = if channels == 1 { "Pf" } else { "PF" };
            let mut out = format!("{magic}\n{width} {height}\n-1.0\n").into_bytes();
            for row in pixels.rows().rev() {
                out.extend(row.iter().flat_map(|&value| (f32::from(value) / 255.0).to_le_bytes()));
            }
            out
        }
        _ => {
            let digit = if channels == 1 { 5 } else { 6 };
            [format!("P{digit}\n{width} {height}\n255\n").as_bytes(), samples].concat()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::PixelFormat;

    fn samples(data: &[u8]) -> Vec<u8> {
        decode(data).unwrap().planes.remove(0)
    }

    #[test]
    fn text_and_bytes_say_the_same() {
        // The example of pbm(5), a J.
        let text = b"P1\n# a letter\n6 10\n0 0 0 0 1 0\n0 0 0 0 1 0\n0 0 0 0 1 0\n0 0 0 0 1 0\n\
            0 0 0 0 1 0\n0 0 0 0 1 0\n1 0 0 0 1 0\n0 1 1 1 0 0\n0 0 0 0 0 0\n0 0 0 0 0 0\n";
        let bytes = b"P4 6 10\n\x08\x08\x08\x08\x08\x08\x88\x70\x00\x00";
        assert_eq!(samples(text), samples(bytes));
        assert_eq!(samples(text)[..6], [255, 255, 255, 255, 0, 255]);
        assert_eq!(samples(b"P2 2 2 # 4 steps\n3 0 1\n2 3\n"), [0, 85, 170, 255]);
        assert_eq!(samples(b"P5 2 1 1000\n\x00\x00\x01\xF4"), [0, 128]);
        assert_eq!(samples(b"P3 1 1 15 15 0 3"), [255, 0, 51]);
        assert!(decode(b"P3 1 1 15 15 0").is_err() && decode(b"P5 2 2 255\nabc").is_err());
    }

    #[test]
    fn pam_has_alpha_and_floats_start_at_the_bottom() {
        let file = b"P7\nWIDTH 1\nHEIGHT 2\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n\x05\x06\x07\x08";
        let picture = decode(file).unwrap();
        assert_eq!(picture.format, PixelFormat::Rgba);
        assert_eq!(picture.planes[0], [5, 5, 5, 6, 7, 7, 7, 8]);
        let mut file = b"Pf\n1 2\n1.0\n".to_vec();
        file.extend([0.5_f32, 7.0].iter().flat_map(|value| value.to_be_bytes()));
        assert_eq!(samples(&file), [255, 128]);
    }

    #[test]
    fn text_is_no_picture() {
        assert_eq!(kind(b"P1 of the plan"), None);
        assert_eq!(kind(b"P10 20"), None);
        assert_eq!(kind(b"P6\n# made by hand\n1 1\n"), Some(StillKind::Ppm));
    }

    #[test]
    fn half_grey_is_half_of_the_dots() {
        for (value, black) in [(0, 64), (64, 48), (128, 32), (255, 0)] {
            let pixels = Pixels { width: 8, height: 8, channels: 1, samples: vec![value; 64] };
            let file = encode(StillKind::Pbm, &pixels);
            let count: u32 = file[file.len() - 8..].iter().map(|byte| byte.count_ones()).sum();
            assert_eq!(count, black, "{value}");
        }
    }
}
