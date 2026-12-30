//! Putting a colour where a mask is.

use super::Mask;
use crate::avx2::{self, Kernel};
use crate::filter::{Picture, PixelFormat};
use crate::{Error, Result};

/// The part of a picture that may be painted: its left, top, right and bottom
/// edge, where the last two are not part of it.
pub type Clip = [i32; 4];

/// What is painted with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ink {
    /// Y, U and V.
    pub colour: [u8; 3],
    /// 255 covers what was there.
    pub opacity: u8,
}

impl Mask {
    /// All of a rectangle.
    pub fn rectangle(x: i32, y: i32, width: usize, height: usize) -> Self {
        Mask { x, y, width, height, samples: vec![255; width * height] }
    }

    /// Mix a colour into a picture in 4:2:0 or grey, by how much is covered, with
    /// the mask moved to the right and down by `by`.
    pub fn paint(&self, picture: &mut Picture, by: [i32; 2], ink: Ink, clip: Option<Clip>) -> Result<()> {
        let Ink { colour, opacity } = ink;
        let (from_x, from_y) = (self.x.saturating_add(by[0]), self.y.saturating_add(by[1]));
        let whole = [0, 0, picture.width as i32, picture.height as i32];
        let clip = clip.map_or(whole, |clip| {
            [clip[0].max(0), clip[1].max(0), clip[2].min(whole[2]), clip[3].min(whole[3])]
        });
        let (left, right) = (clip[0].max(from_x), clip[2].min(from_x.saturating_add(self.width as i32)));
        let (top, bottom) = (clip[1].max(from_y), clip[3].min(from_y.saturating_add(self.height as i32)));
        if self.samples.is_empty() || left >= right || top >= bottom || opacity == 0 {
            return Ok(());
        }
        let row = |y: i32| {
            let start = (y - from_y) as usize * self.width;
            &self.samples[start + (left - from_x) as usize..start + (right - from_x) as usize]
        };
        for y in top..bottom {
            let start = y as usize * picture.strides[0];
            let to = &mut picture.planes[0][start + left as usize..start + right as usize];
            avx2::run(Mix { row: to, mask: row(y), colour: colour[0], opacity });
        }
        if picture.format == PixelFormat::Gray {
            return Ok(());
        }
        if picture.planes.len() != 3 || picture.format.subsampling(1) != (2, 2) {
            return Err(Error::Spec("text can only be drawn on pictures in 4:2:0".into()));
        }
        // Chroma is covered by the mean of the four samples it stands for.
        let (first, end) = (left as usize / 2, (right as usize).div_ceil(2));
        let mut sums = vec![0_u16; end - first];
        let mut means = vec![0_u8; end - first];
        for half in top / 2..(bottom + 1) / 2 {
            sums.fill(0);
            for y in (2 * half).max(top)..(2 * half + 2).min(bottom) {
                for (x, covered) in (left as usize..).zip(row(y)) {
                    sums[x / 2 - first] += u16::from(*covered);
                }
            }
            means.iter_mut().zip(&sums).for_each(|(mean, sum)| *mean = ((sum + 2) / 4) as u8);
            let planes = picture.planes.iter_mut().zip(&picture.strides).zip(colour);
            for ((plane, stride), colour) in planes.skip(1) {
                let start = half as usize * stride;
                avx2::run(Mix { row: &mut plane[start + first..start + end], mask: &means, colour, opacity });
            }
        }
        Ok(())
    }
}

struct Mix<'a> {
    row: &'a mut [u8],
    mask: &'a [u8],
    colour: u8,
    opacity: u8,
}

impl Kernel for Mix<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const ALL: u32 = 255 * 255;
        let (colour, opacity) = (u32::from(self.colour), u32::from(self.opacity));
        for (sample, covered) in self.row.iter_mut().zip(self.mask) {
            let part = u32::from(*covered) * opacity;
            *sample = ((u32::from(*sample) * (ALL - part) + colour * part + ALL / 2) / ALL) as u8;
        }
    }
}
