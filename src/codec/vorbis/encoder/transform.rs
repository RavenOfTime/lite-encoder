//! From samples to spectra: the window and the forward MDCT (sections 1.3.2 and
//! 4.3 of the specification).
//!
//! The decoder's transform is a type IV discrete cosine transform with the
//! unfolding left to the joining of blocks. That transform is its own inverse
//! but for a factor, so it serves here as well.

use super::plan::Sizes;
use crate::avx2::{self, Kernel};
use crate::codec::vorbis::mdct::{slope, Transform, Work};

/// What blocks of both sizes are transformed with.
pub(super) struct Analysis {
    transforms: [Transform; 2],
    slopes: [Vec<f32>; 2],
    folded: Vec<f32>,
    work: Work,
}

impl Analysis {
    pub(super) fn new(sizes: Sizes) -> Analysis {
        Analysis {
            transforms: sizes.0.map(Transform::new),
            slopes: sizes.0.map(slope),
            folded: Vec::new(),
            work: Work::default(),
        }
    }

    /// The lines of a block from its samples, twice as many. `slopes` tells
    /// whether the window has long slopes on the left and the right: only between
    /// two long blocks.
    pub(super) fn run(&mut self, samples: &[f32], long: bool, slopes: [bool; 2], lines: &mut [f32]) {
        self.folded.resize(lines.len(), 0.0);
        let [left, right] = slopes.map(|long| &self.slopes[usize::from(long)][..]);
        avx2::run(Fold { samples, left, right, scale: 2.0 / lines.len() as f32, out: &mut self.folded });
        self.transforms[usize::from(long)].run(&self.folded, lines, &mut self.work);
    }
}

/// Windows a block and folds its outer quarters onto the inner ones.
struct Fold<'a> {
    samples: &'a [f32],
    left: &'a [f32],
    right: &'a [f32],
    scale: f32,
    out: &'a mut [f32],
}

impl Kernel for Fold<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Fold { samples, left, right, scale, out } = self;
        let half = out.len() / 2;
        let (first, second) = samples.split_at(2 * half);
        let (low, high) = out.split_at_mut(half);
        // The right half of the block gives the first lines in, the left one the
        // rest.
        falling(second, right, scale, low);
        rising(first, left, scale, high);
    }
}

/// `low[n] = -c[half - 1 - n] - d[n]` of the falling half `c`, `d`.
#[inline(always)]
fn falling(samples: &[f32], slope: &[f32], scale: f32, out: &mut [f32]) {
    let half = out.len();
    let reach = slope.len() / 2;
    let (c, d) = samples.split_at(half);
    // Up to `reach` from the middle of the slope both count, further away only
    // the inner one.
    let (shared, alone) = out.split_at_mut(reach);
    let inner = c[half - reach..].iter().rev();
    let weights = slope[..reach].iter().rev().zip(&slope[reach..]);
    for ((out, (c, d)), (small, large)) in shared.iter_mut().zip(inner.zip(d)).zip(weights) {
        *out = -scale * (c * large + d * small);
    }
    for (out, c) in alone.iter_mut().zip(c[..half - reach].iter().rev()) {
        *out = -scale * c;
    }
}

/// `high[n] = a[n] - b[half - 1 - n]` of the rising half `a`, `b`.
#[inline(always)]
fn rising(samples: &[f32], slope: &[f32], scale: f32, out: &mut [f32]) {
    let half = out.len();
    let reach = slope.len() / 2;
    let (a, b) = samples.split_at(half);
    let (alone, shared) = out.split_at_mut(half - reach);
    for (out, b) in alone.iter_mut().zip(b[reach..].iter().rev()) {
        *out = -scale * b;
    }
    let weights = slope[..reach].iter().zip(slope[reach..].iter().rev());
    let pairs = a[half - reach..].iter().zip(b[..reach].iter().rev());
    for ((out, (a, b)), (small, large)) in shared.iter_mut().zip(pairs).zip(weights) {
        *out = scale * (a * small - b * large);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vorbis::mdct::join;

    /// What the decoder makes of the lines is the sound again, whatever sizes
    /// follow each other.
    #[test]
    fn blocks_of_both_sizes_give_the_sound_back() {
        let sizes = Sizes([256, 2048]);
        let sound: Vec<f32> = (0..20_000u32).map(|n| (n.wrapping_mul(2_654_435_761) >> 16) as f32 / 65536.0 - 0.5).collect();
        let mut analysis = Analysis::new(sizes);
        let order = [true, true, false, false, true, false, true, true, true, false, false, false];
        let mut middle = 2048;
        let mut last: Option<Vec<f32>> = None;
        let mut out = Vec::new();
        for (n, &long) in order.iter().enumerate() {
            let half = sizes.of(long) / 2;
            let mut lines = vec![0.0; half];
            let slopes = [n > 0 && order[n - 1] && long, long && order.get(n + 1).is_none_or(|&next| next)];
            analysis.run(&sound[middle - half..middle + half], long, slopes, &mut lines);
            let mut unfolded = vec![0.0; half];
            Transform::new(2 * half).run(&lines, &mut unfolded, &mut Work::default());
            if let Some(last) = &last {
                join(last, &unfolded, &slope(sizes.of(long && order[n - 1])), &mut out);
                for (x, y) in out.iter().zip(&sound[middle - out.len()..]) {
                    assert!((x - y).abs() < 1e-5, "block {n}: {x} for {y}");
                }
            }
            last = Some(unfolded);
            middle += sizes.distance(long, *order.get(n + 1).unwrap_or(&true));
        }
    }

    #[test]
    fn both_versions_give_the_same_bits() {
        let samples: Vec<f32> = (0..2048u32).map(|n| (n.wrapping_mul(2_654_435_761) >> 16) as f32 / 65536.0 - 0.5).collect();
        let slopes = [256, 2048].map(slope);
        for (left, right) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (mut plain, mut wide) = (vec![0.0; 1024], vec![0.0; 1024]);
            let fold = |out| Fold { samples: &samples, left: &slopes[left], right: &slopes[right], scale: 0.3, out };
            fold(&mut plain).run();
            avx2::run(fold(&mut wide));
            assert_eq!(plain, wide);
        }
    }
}
