//! Icons and cursors of Windows, from Microsoft's description (John Hornick,
//! "Icons", MSDN, 1995): a list of pictures, each a BMP without the header of its
//! file or, from Windows Vista on, a PNG.

use super::Pixels;
use crate::codec::deflate::Effort;
use crate::codec::{bmp, png};
use crate::filter::{Picture, PixelFormat};
use crate::{Error, Result};

const HEADER: usize = 6;
const ENTRY: usize = 16;

fn wrong(what: &str) -> Error {
    Error::Decode(format!("ICO: {what}"))
}

/// The pictures of a file, whole ones only: width, height, bits and data.
fn entries(data: &[u8]) -> impl Iterator<Item = (u32, u32, u16, &[u8])> {
    let (header, list) = data.split_at(HEADER.min(data.len()));
    let count = header.get(4..6).map_or(0, |count| u16::from_le_bytes([count[0], count[1]]));
    // A cursor has a place there, and no bits.
    let is_icon = header.get(2) == Some(&1);
    list.as_chunks::<ENTRY>().0.iter().take(count.into()).filter_map(move |entry| {
        let word = |at: usize| u32::from_le_bytes([entry[at], entry[at + 1], entry[at + 2], entry[at + 3]]);
        let (length, start) = (word(8) as usize, word(12) as usize);
        // 0 stands for 256.
        let side = |side: u8| if side == 0 { 256 } else { u32::from(side) };
        let bits = if is_icon { u16::from_le_bytes([entry[6], entry[7]]) } else { 0 };
        let picture = data.get(start..start.checked_add(length)?)?;
        (length > 0 && start >= HEADER + ENTRY).then_some((side(entry[0]), side(entry[1]), bits, picture))
    })
}

/// Whether this is the start of an icon. The first picture may lie behind what is
/// there, so that only the list counts.
pub fn is_icon(data: &[u8]) -> bool {
    let Some((header, list)) = data.split_first_chunk::<HEADER>() else { return false };
    let count = u16::from_le_bytes([header[4], header[5]]);
    let Some(entry) = list.first_chunk::<ENTRY>() else { return false };
    let start = u32::from_le_bytes([entry[12], entry[13], entry[14], entry[15]]);
    let length = u32::from_le_bytes([entry[8], entry[9], entry[10], entry[11]]);
    matches!(header[..4], [0, 0, 1 | 2, 0])
        && (1..=1024).contains(&count)
        && entry[3] == 0
        && length > 8
        && u64::from(start) >= HEADER as u64 + ENTRY as u64 * u64::from(count)
        && start < 1 << 24
}

/// Decode the largest picture, and of several of one size the one with most colours.
pub fn decode(data: &[u8]) -> Result<Picture> {
    if !is_icon(data) {
        return Err(wrong("the file starts with something else"));
    }
    let best = entries(data).max_by_key(|&(width, height, bits, _)| (width * height, bits));
    let (.., picture) = best.ok_or_else(|| wrong("no picture is whole"))?;
    if picture.starts_with(&png::SIGNATURE) {
        return png::decode(picture)?.picture.into_picture();
    }
    bmp::decode_icon(picture)
}

pub fn encode(pixels: &Pixels) -> Result<Vec<u8>> {
    let Pixels { width, height, channels, ref samples } = *pixels;
    if width > 256 || height > 256 {
        return Err(Error::Encode(format!(
            "an icon has at most 256x256 pixels, not {width}x{height}; make it smaller, as with -vf \
             scale=256:256:force_original_aspect_ratio=decrease"
        )));
    }
    let samples = if channels == 4 {
        samples.clone()
    } else {
        samples.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, 255]).collect()
    };
    // Old programs read no PNG, but they don't know this size either.
    let picture = if width == 256 || height == 256 {
        let (width, height, format) = (width as u32, height as u32, PixelFormat::Rgba);
        let strides = vec![width as usize * 4];
        let picture = Picture { format, width, height, planes: vec![samples], strides };
        png::encode(&picture.try_into()?, &Default::default(), Effort::Normal)?
    } else {
        bmp::encode_icon(width, height, &samples)
    };
    let mut out = vec![0, 0, 1, 0, 1, 0];
    // No table of colours, one plane, 32 bits.
    out.extend([width as u8, height as u8, 0, 0, 1, 0, 32, 0]);
    out.extend((picture.len() as u32).to_le_bytes());
    out.extend(((HEADER + ENTRY) as u32).to_le_bytes());
    out.extend(picture);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_picture_counts() {
        let of = |side: usize, value: u8| {
            let pixels = Pixels { width: side, height: side, channels: 4, samples: vec![value; side * side * 4] };
            encode(&pixels).unwrap()
        };
        let (small, large) = (of(16, 9), of(256, 200));
        let mut file = vec![0, 0, 1, 0, 2, 0];
        for (icon, start) in [(&small, 38), (&large, 38 + small.len() - 22)] {
            file.extend_from_slice(&icon[6..18]);
            file.extend((start as u32).to_le_bytes());
        }
        file.extend_from_slice(&small[22..]);
        file.extend_from_slice(&large[22..]);
        let picture = decode(&file).unwrap();
        assert_eq!((picture.width, picture.planes[0][0]), (256, 200));
    }

    /// Without alpha in the pixels it is the bits behind them that say what is seen.
    #[test]
    fn a_mask_hides_pixels() {
        let mut bitmap = vec![40, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 24, 0];
        bitmap.resize(40, 0);
        bitmap.extend([1, 2, 3, 4, 5, 6, 0, 0]);
        bitmap.extend([0x40, 0, 0, 0]);
        let mut file = vec![0, 0, 1, 0, 1, 0, 2, 1, 0, 0, 1, 0, 24, 0, bitmap.len() as u8, 0, 0, 0, 22, 0, 0, 0];
        file.extend(bitmap);
        assert_eq!(decode(&file).unwrap().planes[0], [3, 2, 1, 255, 6, 5, 4, 0]);
    }

    #[test]
    fn large_ones_are_refused() {
        let pixels = Pixels { width: 300, height: 2, channels: 3, samples: vec![0; 1800] };
        assert!(encode(&pixels).unwrap_err().to_string().contains("256"));
    }
}
