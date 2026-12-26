//! Cutting out a part of a picture, and putting a picture on a larger one.

use crate::{Error, Result};

use super::format::{check_size, Family, Picture, PixelFormat};
use super::{Kernel, Matrix, Range, ScaleJob, Scaler};

/// How a plane is laid out: bytes from one of its samples to the next, and how
/// many luma samples each of them spans, across and down.
pub(super) fn grid(format: PixelFormat, plane: usize) -> (usize, usize, usize) {
    let channel = (0..format.channel_count())
        .find(|&channel| format.place(channel).plane == plane)
        .unwrap_or(0);
    let (across, down) = format.subsampling(channel);
    (format.place(channel).step, across as usize, down as usize)
}

/// Refuse a place that is between two chroma samples.
fn check_place(format: PixelFormat, x: u32, y: u32) -> Result<()> {
    let (across, down) = format.subsampling(1);
    if format.family() == Family::Yuv && !(x.is_multiple_of(across) && y.is_multiple_of(down)) {
        return Err(Error::Spec(format!(
            "{x}:{y} is between two chroma samples of {}",
            format.name()
        )));
    }
    Ok(())
}

/// The part of `picture` that is `width` by `height` samples large and starts
/// at `x` and `y`. Both have to be even where chroma is halved.
pub fn crop(picture: &Picture, x: u32, y: u32, width: u32, height: u32) -> Result<Picture> {
    picture.check()?;
    check_place(picture.format, x, y)?;
    let mut part = Picture::new(picture.format, width, height)?;
    let fits = |start: u32, size: u32, whole: u32| {
        start.checked_add(size).is_some_and(|end| end <= whole)
    };
    if !fits(x, width, picture.width) || !fits(y, height, picture.height) {
        return Err(Error::Spec(format!(
            "{width}x{height} at {x}:{y} is not inside of {}x{}",
            picture.width, picture.height
        )));
    }
    for plane in 0..part.planes.len() {
        let (step, across, down) = grid(picture.format, plane);
        let (left, top) = (x as usize / across * step, y as usize / down);
        let stride = part.strides[plane];
        for (row, out) in part.planes[plane].chunks_exact_mut(stride).enumerate() {
            out.copy_from_slice(&picture.row(plane, top + row)[left..left + stride]);
        }
    }
    Ok(part)
}

/// A larger picture of one colour, to put others on.
#[derive(Debug, Clone)]
pub struct Canvas(Picture);

impl Canvas {
    /// `colour` is red, green and blue. `matrix` and `range` are those of the
    /// pictures that go on it.
    pub fn new(
        format: PixelFormat,
        (width, height): (u32, u32),
        colour: [u8; 3],
        matrix: Matrix,
        range: Range,
    ) -> Result<Self> {
        let job = ScaleJob {
            out_width: 2,
            out_height: 2,
            out_format: format,
            kernel: Kernel::Point,
            matrix,
            in_range: Range::Full,
            out_range: range,
        };
        let dot = Picture::from_raw(PixelFormat::Rgb24, 2, 2, &colour.repeat(4))?;
        let dot = Scaler::new(2, 2, PixelFormat::Rgb24, &job)?.run(&dot)?;
        let mut canvas = Picture::new(format, width, height)?;
        for plane in 0..canvas.planes.len() {
            let (step, ..) = grid(format, plane);
            let sample = &dot.planes[plane][..step];
            canvas.planes[plane].chunks_mut(step).for_each(|to| to.copy_from_slice(sample));
        }
        Ok(Canvas(canvas))
    }

    /// `picture` on this colour, with its first sample at `x` and `y`. Both
    /// have to be even where chroma is halved.
    pub fn with(&self, picture: &Picture, x: u32, y: u32) -> Result<Picture> {
        picture.check()?;
        let Canvas(canvas) = self;
        check_place(canvas.format, x, y)?;
        check_size("the picture's corner", x.saturating_add(1), y.saturating_add(1))?;
        let is_inside = x + picture.width <= canvas.width && y + picture.height <= canvas.height;
        if picture.format != canvas.format || !is_inside {
            return Err(Error::Spec(format!(
                "a {}x{} {} picture at {x}:{y} is not inside of {}x{} {}",
                picture.width,
                picture.height,
                picture.format.name(),
                canvas.width,
                canvas.height,
                canvas.format.name()
            )));
        }
        let mut whole = canvas.clone();
        for plane in 0..whole.planes.len() {
            let (step, across, down) = grid(picture.format, plane);
            let (left, top) = (x as usize / across * step, y as usize / down);
            let (length, rows) = picture.format.plane_size(plane, picture.width, picture.height);
            let stride = whole.strides[plane];
            let below = whole.planes[plane].chunks_exact_mut(stride).skip(top).take(rows);
            for (row, out) in below.enumerate() {
                out[left..left + length].copy_from_slice(picture.row(plane, row));
            }
        }
        Ok(whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose bytes are all different from their neighbours, with
    /// padding behind the rows.
    fn sample(format: PixelFormat, width: u32, height: u32) -> Picture {
        let mut picture = Picture::new(format, width, height).unwrap();
        for plane in 0..picture.planes.len() {
            let (row, rows) = format.plane_size(plane, width, height);
            let byte = |at: usize| (at * 7 + plane * 31) as u8;
            picture.strides[plane] = row + 5;
            picture.planes[plane] = (0..(row + 5) * rows).map(byte).collect();
        }
        picture
    }

    /// The bytes of one sample of a channel, by its place in the plane.
    fn at(picture: &Picture, channel: usize, x: usize, y: usize) -> &[u8] {
        let place = picture.format.place(channel);
        let start = x * place.step + place.offset;
        let length = if picture.format.bits() > 8 { 2 } else { 1 };
        &picture.row(place.plane, y)[start..start + length]
    }

    #[test]
    fn a_part_has_the_samples_from_its_place() {
        for format in PixelFormat::ALL {
            let whole = sample(format, 23, 17);
            for (x, y, width, height) in [(0, 0, 23, 17), (4, 6, 9, 11), (2, 2, 6, 4), (22, 16, 1, 1)]
            {
                let part = crop(&whole, x, y, width, height).unwrap();
                assert_eq!((part.width, part.height), (width, height));
                part.check().unwrap();
                for channel in 0..format.channel_count() {
                    let (across, down) = format.subsampling(channel);
                    for v in 0..height.div_ceil(down) {
                        for u in 0..width.div_ceil(across) {
                            let from = ((u + x / across) as usize, (v + y / down) as usize);
                            assert_eq!(
                                at(&part, channel, u as usize, v as usize),
                                at(&whole, channel, from.0, from.1),
                                "{format:?} channel {channel} at {u}:{v}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_part_that_is_not_there_is_refused() {
        let whole = sample(PixelFormat::Yuv420p, 23, 17);
        for (x, y, width, height) in
            [(0, 0, 24, 17), (2, 0, 22, 17), (0, 2, 23, 16), (0, 0, 0, 4), (u32::MAX - 1, 0, 4, 4)]
        {
            assert!(crop(&whole, x, y, width, height).is_err(), "{x} {y} {width} {height}");
        }
        assert!(crop(&whole, 1, 0, 4, 4).is_err() && crop(&whole, 0, 3, 4, 4).is_err());
        assert!(crop(&sample(PixelFormat::Yuv422p, 23, 17), 0, 3, 4, 4).is_ok());
        assert!(crop(&sample(PixelFormat::Rgb24, 23, 17), 1, 3, 4, 4).is_ok());
    }

    #[test]
    fn a_picture_on_a_canvas_can_be_cut_out_again() {
        for format in PixelFormat::ALL {
            let small = sample(format, 9, 7);
            let canvas =
                Canvas::new(format, (31, 20), [0, 0, 0], Matrix::Bt709, Range::Limited).unwrap();
            let whole = canvas.with(&small, 6, 4).unwrap();
            assert_eq!((whole.width, whole.height), (31, 20));
            let back = crop(&whole, 6, 4, 9, 7).unwrap();
            assert_eq!(back.to_raw().unwrap(), small.to_raw().unwrap(), "{format:?}");
            // Around it nothing changed.
            for (x, y, width, height) in [(0, 0, 31, 4), (0, 0, 6, 20), (16, 0, 15, 20)] {
                let edge = |whole| crop(whole, x, y, width, height).unwrap();
                assert_eq!(edge(&whole), edge(&canvas.0), "{format:?} {x}:{y}");
            }
            assert!(canvas.with(&small, 24, 4).is_err() && canvas.with(&small, 6, 14).is_err());
        }
        let canvas = |colour, range| {
            let canvas =
                Canvas::new(PixelFormat::Yuv420p, (4, 4), colour, Matrix::Bt601, range).unwrap();
            [canvas.0.planes[0][5], canvas.0.planes[1][3], canvas.0.planes[2][3]]
        };
        assert_eq!(canvas([0, 0, 0], Range::Limited), [16, 128, 128]);
        assert_eq!(canvas([255, 255, 255], Range::Limited), [235, 128, 128]);
        assert_eq!(canvas([0, 0, 0], Range::Full), [0, 128, 128]);
        // BT.601 red: 16 + 219 * 0.299, 128 - 224 * 0.1687 and 128 + 224 / 2.
        assert_eq!(canvas([255, 0, 0], Range::Limited), [81, 90, 240]);
    }
}
