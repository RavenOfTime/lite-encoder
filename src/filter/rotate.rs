//! Turning a picture by any angle.

use super::format::Picture;
use super::tone::check_planar;
use crate::Result;

/// Turns pictures clockwise around their middle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotate {
    /// Of the picture that comes out.
    pub width: u32,
    pub height: u32,
    /// Y, U and V where there is nothing of the picture, or `None` to leave
    /// that at 0.
    pub colour: Option<[u8; 3]>,
    /// Whether to mix the four nearest samples, and not take the one before.
    pub is_smooth: bool,
}

/// Places in a picture count in parts of this.
const ONE: i64 = 1 << 16;

impl Rotate {
    pub fn run(&self, picture: &Picture, angle: f64) -> Result<Picture> {
        check_planar(picture)?;
        let mut turned = Picture::new(picture.format, self.width, self.height)?;
        let angle = if angle.is_finite() { angle } else { 0.0 };
        let (sin, cos) = angle.sin_cos();
        for plane in 0..picture.planes.len() {
            let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
            let (wide, high) = picture.format.plane_size(plane, self.width, self.height);
            let empty = self.colour.map_or(0, |colour| colour[plane]);
            let from = &picture.planes[plane];
            let stride = picture.strides[plane];
            let middle = |size: usize| (size as f64 - 1.0) / 2.0;
            let fixed = |place: f64| (place * ONE as f64).round() as i64;
            let sample = |x: i64, y: i64| {
                let x = x.clamp(0, width as i64 - 1) as usize;
                let y = y.clamp(0, height as i64 - 1) as usize;
                i64::from(from[y * stride + x])
            };
            let right = (width as i64) * ONE;
            let bottom = (height as i64) * ONE;
            for (y, to) in turned.planes[plane].chunks_mut(wide).take(high).enumerate() {
                let (left, down) = (-middle(wide), y as f64 - middle(high));
                let mut at_x = fixed(middle(width) + left * cos + down * sin);
                let mut at_y = fixed(middle(height) - left * sin + down * cos);
                for to in to {
                    let (x, y) = (at_x >> 16, at_y >> 16);
                    let (part_x, part_y) = (at_x & (ONE - 1), at_y & (ONE - 1));
                    let is_inside = at_x > -ONE && at_x < right && at_y > -ONE && at_y < bottom;
                    *to = if !is_inside {
                        empty
                    } else if !self.is_smooth {
                        sample(x, y) as u8
                    } else {
                        let whole = x >= 0 && y >= 0 && x + 1 < width as i64 && y + 1 < height as i64;
                        let [a, b, c, d] = if whole {
                            let at = y as usize * stride + x as usize;
                            let (above, below) = (&from[at..at + 2], &from[at + stride..][..2]);
                            [above[0], above[1], below[0], below[1]].map(i64::from)
                        } else {
                            [sample(x, y), sample(x + 1, y), sample(x, y + 1), sample(x + 1, y + 1)]
                        };
                        let above = a * (ONE - part_x) + b * part_x;
                        let below = c * (ONE - part_x) + d * part_x;
                        ((above * (ONE - part_y) + below * part_y) >> 32) as u8
                    };
                    at_x += fixed(cos);
                    at_y -= fixed(sin);
                }
            }
        }
        Ok(turned)
    }
}

#[cfg(test)]
mod tests {
    use super::super::PixelFormat;
    use super::*;

    /// `4x + 2y + 16`, as the picture that ffmpeg was asked about.
    fn slope() -> Picture {
        let mut picture = Picture::new(PixelFormat::Gray, 32, 32).unwrap();
        for (at, sample) in picture.planes[0].iter_mut().enumerate() {
            *sample = (at % 32 * 4 + at / 32 * 2 + 16) as u8;
        }
        picture
    }

    #[test]
    fn a_quarter_turn_goes_clockwise() {
        let rotate = Rotate { width: 32, height: 32, colour: None, is_smooth: true };
        let turned = rotate.run(&slope(), std::f64::consts::FRAC_PI_2).unwrap();
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(turned.row(0, y)[x], slope().row(0, 31 - x)[y]);
            }
        }
        assert_eq!(rotate.run(&slope(), 0.0).unwrap(), slope());
    }

    #[test]
    fn what_is_not_in_the_picture_gets_the_colour() {
        let rotate = Rotate { width: 32, height: 32, colour: Some([7, 0, 0]), is_smooth: true };
        let turned = rotate.run(&slope(), std::f64::consts::FRAC_PI_6).unwrap();
        assert_eq!(turned.row(0, 0)[..6], [7; 6]);
        // The first two at the edge are not ffmpeg's, which looks further inwards.
        assert_eq!(turned.row(0, 0)[8..14], [32, 35, 37, 40, 42, 44]);
        assert_eq!(turned.row(0, 16)[..8], [72, 75, 77, 80, 82, 84, 87, 89]);
        let larger = Rotate { width: 40, height: 24, ..rotate };
        let turned = larger.run(&slope(), std::f64::consts::FRAC_PI_6).unwrap();
        assert_eq!((turned.row(0, 12)[0], turned.row(0, 12)[3]), (7, 70));
    }
}
