//! Rough motion: where each macroblock probably came from in another picture,
//! found on the small copies that [`super::scene`] makes.
//!
//! The search in [`super::motion`] walks only so far from the vectors it
//! begins with, and those around a macroblock say little when the other
//! picture is several away. Here a macroblock is only a 4x4 block, and a step
//! over a whole picture's worth of motion costs next to nothing.

use std::sync::{Arc, OnceLock};

use super::planes::Mv;
use super::scene::{difference, Block4, Small, SIDE};

/// Steps a block's search may take, at each of its three sizes of a step.
const STEPS: usize = 16;

/// A vector in quarters of a small sample, which are whole samples of the
/// picture.
type Step = (i32, i32);

/// The rough motion of one picture against another.
pub(super) struct Guide {
    now: Arc<Small>,
    before: Arc<Small>,
    rows: Vec<OnceLock<Vec<Mv>>>,
}

impl Guide {
    pub(super) fn new(now: Arc<Small>, before: Arc<Small>) -> Self {
        let rows = now.size().1 / SIDE;
        Guide { now, before, rows: std::iter::repeat_with(OnceLock::new).take(rows).collect() }
    }

    /// The vectors of a row of macroblocks. Whoever asks first searches for
    /// them, and for those of the rows above.
    pub(super) fn row(&self, y: usize) -> &[Mv] {
        self.rows[y].get_or_init(|| {
            let above = y.checked_sub(1).map_or(&[][..], |y| self.row(y));
            let above = |x: usize| above.get(x).map_or((0, 0), |mv| (i32::from(mv.x) / 4, i32::from(mv.y) / 4));
            let mut left = (0, 0);
            let blocks = (0..self.now.size().0 / SIDE).map(|x| {
                let (up, right) = (above(x), above(x + 1));
                let median = |a: i32, b: i32, c: i32| a.max(b).min(a.min(b).max(c));
                let middle = (median(left.0, up.0, right.0), median(left.1, up.1, right.1));
                left = self.search((x * SIDE, y * SIDE), [left, up, right, middle]);
                Mv::new(4 * left.0, 4 * left.1)
            });
            blocks.collect()
        })
    }

    /// Walks from the best of these places, and of no motion, to where the
    /// block at (`x`, `y`) fits best.
    fn search(&self, at: (usize, usize), starts: [Step; 4]) -> Step {
        let block: Block4 = self.now.block(at.0, at.1);
        let cost = |mv: Step| self.before.shifted(at, mv).map_or(u32::MAX, |other| difference(&block, &other));
        let mut best = (cost((0, 0)), (0, 0));
        for start in starts {
            if start != best.1 {
                best = best.min((cost(start), start));
            }
        }
        for step in [4, 2, 1] {
            for _ in 0..STEPS {
                let (x, y) = best.1;
                let around = [(x - step, y), (x + step, y), (x, y - step), (x, y + step)];
                let next = around.into_iter().map(|mv| (cost(mv), mv)).min().expect("four places");
                if next.0 >= best.0 {
                    break;
                }
                best = next;
            }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::super::planes::Picture;
    use super::*;

    fn small(sample: impl Fn(i32, i32) -> i32) -> Arc<Small> {
        let mut picture = Picture::new(12, 8);
        for y in 0..128 {
            for x in 0..192 {
                let at = picture.luma.offset(x, y);
                picture.luma.samples[at] = sample(x, y).clamp(0, 255) as u8;
            }
        }
        let rows: Vec<_> = (0..8).map(|y| Small::row(&picture, y)).collect();
        Arc::new(Small::new(rows.iter(), 192))
    }

    /// Hills of different sizes, so that no place looks like another.
    fn hills(x: i32, y: i32) -> i32 {
        let wave = |v: f64, length: f64| (v / length).sin();
        let (x, y) = (f64::from(x), f64::from(y));
        (128.0 + 45.0 * wave(x + 0.3 * y, 17.0) + 35.0 * wave(y - 0.2 * x, 13.0) + 30.0 * wave(x + y, 41.0)) as i32
    }

    #[test]
    fn far_motion_is_found_to_about_a_sample() {
        let before = small(hills);
        for (dx, dy) in [(0, 0), (22, 0), (-9, 14), (31, -18)] {
            let now = small(|x, y| hills(x + dx, y + dy));
            let guide = Guide::new(now, Arc::clone(&before));
            // From the last row on: the others follow by themselves.
            for y in (2..6).rev() {
                for (x, mv) in guide.row(y).iter().enumerate().skip(3).take(6) {
                    let off = (i32::from(mv.x) - 4 * dx).abs().max((i32::from(mv.y) - 4 * dy).abs());
                    assert!(off <= 8, "({dx}, {dy}) at ({x}, {y}): {mv:?}");
                }
            }
        }
    }
}
