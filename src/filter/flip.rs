//! Mirroring a picture.

use crate::Result;

use super::crop::grid;
use super::Picture;

/// Left becomes right.
pub fn flip_across(picture: &mut Picture) -> Result<()> {
    picture.check()?;
    for plane in 0..picture.planes.len() {
        let (step, ..) = grid(picture.format, plane);
        let (length, _) = picture.format.plane_size(plane, picture.width, picture.height);
        for row in picture.planes[plane].chunks_mut(picture.strides[plane]) {
            let Some(row) = row.get_mut(..length) else {
                break;
            };
            row.reverse();
            // The bytes of a sample keep their order.
            if step > 1 {
                row.chunks_exact_mut(step).for_each(<[u8]>::reverse);
            }
        }
    }
    Ok(())
}

/// Up becomes down.
pub fn flip_down(picture: &mut Picture) -> Result<()> {
    picture.check()?;
    for plane in 0..picture.planes.len() {
        let (length, rows) = picture.format.plane_size(plane, picture.width, picture.height);
        let stride = picture.strides[plane];
        let (upper, lower) = picture.planes[plane].split_at_mut(rows / 2 * stride);
        // The row in the middle of an odd number stays.
        let lower = lower.chunks_mut(stride).skip(rows % 2).take(rows / 2);
        for (above, below) in upper.chunks_mut(stride).rev().zip(lower) {
            above[..length].swap_with_slice(&mut below[..length]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::PixelFormat;

    #[test]
    fn mirrored_pictures_have_their_samples_in_the_opposite_order() {
        // One row of three samples and one below it.
        let picture = |format, bytes: &[u8]| Picture::from_raw(format, 3, 2, bytes).unwrap();
        let mut gray = picture(PixelFormat::Gray, &[1, 2, 3, 4, 5, 6]);
        flip_across(&mut gray).unwrap();
        assert_eq!(gray.planes[0], [3, 2, 1, 6, 5, 4]);
        flip_down(&mut gray).unwrap();
        assert_eq!(gray.planes[0], [6, 5, 4, 3, 2, 1]);
        // Of three rows the one in the middle stays.
        let mut tall = Picture::from_raw(PixelFormat::Gray, 1, 3, &[1, 2, 3]).unwrap();
        flip_down(&mut tall).unwrap();
        assert_eq!(tall.planes[0], [3, 2, 1]);
        let mut rgb = picture(PixelFormat::Rgb24, &(1..=18).collect::<Vec<u8>>());
        flip_across(&mut rgb).unwrap();
        assert_eq!(rgb.planes[0][..9], [7, 8, 9, 4, 5, 6, 1, 2, 3]);
        let mut nv12 = picture(PixelFormat::Nv12, &[1, 2, 3, 4, 5, 6, 10, 20, 11, 21]);
        flip_across(&mut nv12).unwrap();
        assert_eq!(nv12.planes, [vec![3, 2, 1, 6, 5, 4], vec![11, 21, 10, 20]]);
    }

    #[test]
    fn mirroring_twice_gives_the_same_picture() {
        for format in PixelFormat::ALL {
            for (width, height) in [(1, 1), (7, 5), (16, 9), (5, 8)] {
                let size = Picture::raw_size(format, width, height).unwrap();
                let bytes: Vec<u8> = (0..size).map(|n| (n * 37 % 251) as u8).collect();
                let original = Picture::from_raw(format, width, height, &bytes).unwrap();
                // Rows with padding between them, but none behind the last.
                let mut picture = original.clone();
                for plane in 0..picture.planes.len() {
                    let row = picture.strides[plane];
                    let padded = picture.planes[plane].chunks(row).collect::<Vec<_>>();
                    picture.planes[plane] = padded.join(&[9_u8, 9, 9][..]);
                    picture.strides[plane] = row + 3;
                }
                let with_padding = picture.clone();
                flip_across(&mut picture).unwrap();
                assert!(width < 4 || picture != with_padding);
                flip_across(&mut picture).unwrap();
                assert_eq!(picture.to_raw().unwrap(), bytes, "{format:?} {width}x{height}");
                flip_down(&mut picture).unwrap();
                assert!(height < 4 || picture != with_padding);
                flip_down(&mut picture).unwrap();
                assert_eq!(picture, with_padding, "{format:?} {width}x{height}");
            }
        }
    }
}
