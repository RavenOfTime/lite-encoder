//! How much changes from one picture to the next.

use super::format::Picture;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// Tells cuts from movement.
///
/// The mean difference of luma alone is high for fast movement too, but then it
/// is high for many pictures in a row. So the lower one counts of that and of
/// its change since the last picture.
#[derive(Debug, Clone, Default)]
pub struct SceneChange {
    before: Option<Picture>,
    difference: f64,
}

impl SceneChange {
    /// From 0 to 1, for the next picture. Above 0.3 or 0.4 it is most likely a
    /// new scene.
    pub fn score(&mut self, picture: &Picture) -> Result<f64> {
        let (mean, change) = self.measure(picture)?;
        Ok((mean.min(change) / 100.0).clamp(0.0, 1.0))
    }

    /// The mean difference of luma to the picture before, and how much more or
    /// less that is than the last time.
    pub fn measure(&mut self, picture: &Picture) -> Result<(f64, f64)> {
        picture.check()?;
        if picture.format.bits() > 8 || picture.format.place(0).step != 1 {
            return Err(Error::Spec("scenes are told by 8-bit luma".into()));
        }
        let (width, rows) = picture.format.plane_size(0, picture.width, picture.height);
        let mut luma = Picture::new(super::PixelFormat::Gray, picture.width, picture.height)?;
        for (y, to) in luma.planes[0].chunks_mut(width).enumerate() {
            to.copy_from_slice(picture.row(0, y));
        }
        let before = self.before.replace(luma);
        let Some(before) = before.filter(|b| (b.width, b.height) == (picture.width, picture.height))
        else {
            self.difference = 0.0;
            return Ok((0.0, 0.0));
        };
        let sum: u64 = (0..rows)
            .map(|y| avx2::run(Difference { a: before.row(0, y), b: picture.row(0, y) }))
            .map(u64::from)
            .sum();
        let mean = sum as f64 / (width * rows) as f64;
        let change = (mean - self.difference).abs();
        self.difference = mean;
        Ok((mean, change))
    }
}

struct Difference<'a> {
    a: &'a [u8],
    b: &'a [u8],
}

impl Kernel for Difference<'_> {
    type Output = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        self.a.iter().zip(self.b).map(|(a, b)| u32::from(a.abs_diff(*b))).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::super::PixelFormat;
    use super::*;

    #[test]
    fn a_cut_scores_and_steady_change_does_not() {
        let mut scene = SceneChange::default();
        let scores = [10, 10, 60, 60, 80, 100, 240].map(|value| {
            let mut picture = Picture::new(PixelFormat::Yuv420p, 40, 30).unwrap();
            picture.planes[0].fill(value);
            scene.score(&picture).unwrap()
        });
        assert_eq!(scores, [0.0, 0.0, 0.5, 0.0, 0.2, 0.0, 1.0]);
        let other = Picture::new(PixelFormat::Yuv420p, 20, 30).unwrap();
        assert_eq!(scene.score(&other).unwrap(), 0.0);
    }
}
