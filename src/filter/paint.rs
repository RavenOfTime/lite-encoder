//! Drawing plain colours.

use super::format::{Family, Picture, PixelFormat};
use super::tone::check_planar;
use super::{Canvas, Matrix, Range};
use crate::avx2::{self, Kernel};
use crate::Result;

/// The Y, U and V of a colour that is given as red, green and blue.
pub fn yuv_of(colour: [u8; 3], matrix: Matrix, range: Range) -> Result<[u8; 3]> {
    let dot = Canvas::new(PixelFormat::Yuv444p, (1, 1), colour, matrix, range)?.into_picture();
    Ok([0, 1, 2].map(|plane| dot.planes[plane][0]))
}

/// A frame around a part of the picture, or all of the part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawBox {
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
    /// How wide the lines are, inwards from the edge.
    pub line: i64,
    /// Y, U and V, or `None` to turn luma around.
    pub colour: Option<[u8; 3]>,
    /// 255 covers what was there.
    pub opacity: u8,
}

impl DrawBox {
    pub fn run(&self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        let (right, bottom) = (self.x.saturating_add(self.width), self.y.saturating_add(self.height));
        let top = self.y.max(0);
        for y in top..bottom.min(i64::from(picture.height)) {
            let is_line = y - self.y < self.line || bottom - y <= self.line;
            if is_line || self.line.saturating_mul(2) >= self.width {
                self.span(picture, y, self.x, right);
            } else {
                self.span(picture, y, self.x, self.x + self.line);
                self.span(picture, y, right - self.line, right);
            }
        }
        Ok(())
    }

    /// The lines of a grid instead, whose first cell is the box: each has its
    /// line at the left and at the top.
    pub fn run_grid(&self, picture: &mut Picture) -> Result<()> {
        check_planar(picture)?;
        let (width, height) = (self.width.max(1), self.height.max(1));
        let line = self.line.clamp(0, width);
        for y in 0..i64::from(picture.height) {
            if (y - self.y).rem_euclid(height) < self.line || line == width {
                self.span(picture, y, 0, i64::from(picture.width));
                continue;
            }
            let first = self.x.rem_euclid(width) - width;
            for left in (first..i64::from(picture.width)).step_by(width as usize) {
                self.span(picture, y, left, left + line);
            }
        }
        Ok(())
    }

    /// One row of luma, and the chroma that belongs to it.
    ///
    /// Chroma is blended once for every sample of luma that it covers. That is
    /// too often, but it is what ffmpeg does, and so half covered colours look
    /// the same.
    fn span(&self, picture: &mut Picture, y: i64, left: i64, right: i64) {
        let width = i64::from(picture.width);
        let (left, right) = (left.clamp(0, width) as usize, right.clamp(0, width) as usize);
        if left >= right {
            return;
        }
        let (across, down) = match picture.format.family() {
            Family::Gray => (1, 1),
            _ => picture.format.subsampling(1),
        };
        let (across, down) = (across as usize, down as usize);
        for plane in 0..picture.planes.len() {
            let stride = picture.strides[plane];
            let (row, visits) = if plane == 0 { (y as usize, 1) } else { (y as usize / down, across) };
            let whole = &mut picture.planes[plane][row * stride..];
            let opacity = u32::from(self.opacity);
            let Some(colour) = self.colour else {
                if plane == 0 {
                    whole[left..right].iter_mut().for_each(|sample| *sample = 255 - *sample);
                }
                continue;
            };
            for visit in 0..visits {
                // The samples that have at least `visit + 1` of theirs in the row.
                let step = if plane == 0 { 1 } else { across };
                let from = (left + visit) / step;
                let to = (right + step - 1 - visit) / step;
                if from < to {
                    let row = &mut whole[from..to];
                    avx2::run(Cover { row, colour: u32::from(colour[plane]), opacity });
                }
            }
        }
    }
}

struct Cover<'a> {
    row: &'a mut [u8],
    colour: u32,
    /// Of 255.
    opacity: u32,
}

impl Kernel for Cover<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Cover { row, colour, opacity } = self;
        let (rest, add) = (255 - opacity, colour * opacity);
        for sample in row {
            // Division by 255, rounded down, for all that can come up.
            *sample = (((u32::from(*sample) * rest + add) * 0x8081) >> 23) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_are_the_usual_ones() {
        let limited = |colour| yuv_of(colour, Matrix::Bt601, Range::Limited).unwrap();
        assert_eq!(limited([0, 0, 0]), [16, 128, 128]);
        assert_eq!(limited([255, 255, 255]), [235, 128, 128]);
        assert_eq!(limited([255, 0, 0]), [81, 90, 240]);
        assert_eq!(yuv_of([255, 0, 0], Matrix::Bt709, Range::Limited).unwrap(), [63, 102, 240]);
    }

    /// Luma of a 12x8 picture of zeros after a box has been drawn on it.
    fn drawn(draw: DrawBox) -> Vec<String> {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 12, 8).unwrap();
        draw.run(&mut picture).unwrap();
        let row = |y| picture.row(0, y).iter().map(|&s| if s == 0 { '.' } else { '#' }).collect();
        (0..8).map(row).collect()
    }

    #[test]
    fn lines_go_inwards_from_the_edge() {
        let draw = DrawBox {
            x: 1,
            y: 1,
            width: 8,
            height: 6,
            line: 2,
            colour: Some([200, 90, 240]),
            opacity: 255,
        };
        let wanted = [
            "............",
            ".########...",
            ".########...",
            ".##....##...",
            ".##....##...",
            ".########...",
            ".########...",
            "............",
        ];
        assert_eq!(drawn(draw), wanted);
        // What is outside of the picture is left out.
        let outside = DrawBox { x: -4, y: 6, height: 100, ..draw };
        assert_eq!(drawn(outside)[5..], ["............", "####........", "####........"]);
        let far = DrawBox { x: i64::MAX, y: i64::MIN, width: i64::MAX, ..draw };
        assert_eq!(drawn(far), vec!["............"; 8]);
        let full = DrawBox { line: i64::MAX, ..draw };
        assert_eq!(drawn(full)[1..7], [".########..."; 6]);
    }

    /// What ffmpeg makes of red with half the opacity on U of 20.
    #[test]
    fn chroma_is_covered_once_for_every_sample_of_luma() {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 8, 8).unwrap();
        picture.planes[0].fill(100);
        picture.planes[1].fill(20);
        let draw = DrawBox {
            x: 1,
            y: 1,
            width: 4,
            height: 7,
            line: 100,
            colour: Some([81, 90, 240]),
            opacity: 128,
        };
        draw.run(&mut picture).unwrap();
        assert_eq!(picture.row(0, 1)[..6], [100, 90, 90, 90, 90, 100]);
        // One, two, four and none of them are in the box.
        assert_eq!(picture.row(1, 0), [55, 72, 55, 20]);
        assert_eq!(picture.row(1, 1), [72, 85, 72, 20]);
    }
}
