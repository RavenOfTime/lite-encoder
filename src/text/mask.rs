//! How much of each sample a shape covers.

use super::outline::{Outline, Point};
use crate::avx2::{self, Kernel};

/// A part of a picture with how much of each sample is covered, 255 for all.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Mask {
    /// Where its corner is in the picture.
    pub x: i32,
    pub y: i32,
    pub width: usize,
    pub height: usize,
    pub samples: Vec<u8>,
}

/// No text is as large as that.
const MAX_SIDE: f32 = 16_384.0;

impl Mask {
    /// What an outline covers. Nothing if it is empty or far too large.
    pub fn new(outline: &Outline) -> Self {
        let Some([left, top, right, bottom]) = outline.bounds() else {
            return Mask::default();
        };
        let size = (right - left).max(bottom - top);
        let far = left.abs().max(top.abs());
        // Not a number compares as false.
        if !(size < MAX_SIDE && far < 1e6) {
            return Mask::default();
        }
        let (x, y) = (left.floor(), top.floor());
        let width = (right.ceil() - x) as usize + 1;
        let height = (bottom.ceil() - y) as usize + 1;
        // For each sample how much more of it is covered than of the one to its
        // left. Every line adds its share to the rows it passes.
        let mut steps = vec![0.0_f32; (width + 1) * height];
        outline.lines(|(x0, y0), (x1, y1)| {
            add_line(&mut steps, width + 1, (x0 - x, y0 - y), (x1 - x, y1 - y));
        });
        let mut samples = Vec::with_capacity(width * height);
        for row in steps.chunks_exact(width + 1) {
            let mut sum = 0.0;
            samples.extend(row[..width].iter().map(|step| {
                sum += step;
                (sum.abs().min(1.0) * 255.0 + 0.5) as u8
            }));
        }
        Mask { x: x as i32, y: y as i32, width, height, samples }
    }

    /// What an outline covers with an edge around it that is so many samples wide.
    pub fn with_edge(outline: &Outline, wide: f32) -> Self {
        let inside = Mask::new(outline);
        if inside.samples.is_empty() || !(wide > 0.0 && wide < MAX_SIDE) {
            return inside;
        }
        let reach = wide.ceil() as i32 + 1;
        let (x, y) = (inside.x - reach, inside.y - reach);
        let (width, height) = (inside.width + 2 * reach as usize, inside.height + 2 * reach as usize);
        // The square of how far the middle of each sample is from the outline.
        let mut far = vec![f32::MAX; width * height];
        outline.lines(|from, to| {
            let shifted = |(px, py): Point| (px - x as f32 - 0.5, py - y as f32 - 0.5);
            avx2::run(Near { far: &mut far, width, from: shifted(from), to: shifted(to), reach: wide + 1.0 });
        });
        // `far` goes the other way inside the outline.
        let covered = |far: f32| ((wide + 0.5 - far).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let samples = far.iter().map(|far| covered(far.sqrt())).collect();
        let mut mask = Mask { x, y, width, height, samples };
        for (n, row) in inside.samples.chunks_exact(inside.width).enumerate() {
            let start = (n + reach as usize) * width + reach as usize;
            let to = mask.samples[start..].iter_mut().zip(&far[start..]);
            for ((to, far), &from) in to.zip(row) {
                let is_inside = from >= 128;
                *to = if is_inside { covered(-far.sqrt()) } else { *to }.max(from);
            }
        }
        mask
    }

    /// Put another one on top.
    pub fn join(&mut self, other: &Mask) {
        if other.samples.is_empty() {
            return;
        }
        if self.samples.is_empty() {
            *self = other.clone();
            return;
        }
        let (x, y) = (self.x.min(other.x), self.y.min(other.y));
        let right = |mask: &Mask| mask.x + mask.width as i32;
        let bottom = |mask: &Mask| mask.y + mask.height as i32;
        let width = (right(self).max(right(other)) - x) as usize;
        let height = (bottom(self).max(bottom(other)) - y) as usize;
        if (x, y, width, height) != (self.x, self.y, self.width, self.height) {
            let mut whole = Mask { x, y, width, height, samples: vec![0; width * height] };
            whole.put(self);
            *self = whole;
        }
        self.put(other);
    }

    /// Another one that is within this one.
    fn put(&mut self, other: &Mask) {
        let (left, top) = ((other.x - self.x) as usize, (other.y - self.y) as usize);
        for (n, row) in other.samples.chunks_exact(other.width).enumerate() {
            let to = &mut self.samples[(top + n) * self.width + left..][..other.width];
            for (to, from) in to.iter_mut().zip(row) {
                // What is covered by both only counts once.
                let rest = u32::from(255 - *to) * u32::from(255 - *from);
                *to = 255 - ((rest + 127) / 255) as u8;
            }
        }
    }
}

/// Notes for all samples around a line how near it is.
struct Near<'a> {
    far: &'a mut [f32],
    width: usize,
    from: Point,
    to: Point,
    /// What is further away does not count.
    reach: f32,
}

impl Kernel for Near<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Near { far, width, from, to, reach } = self;
        let (along, down) = (to.0 - from.0, to.1 - from.1);
        let length = along * along + down * down;
        let per = if length > 0.0 { 1.0 / length } else { 0.0 };
        let start = |a: f32, b: f32| (a.min(b) - reach).ceil().max(0.0) as usize;
        let end = |a: f32, b: f32| (a.max(b) + reach).max(0.0) as usize + 1;
        let (left, right) = (start(from.0, to.0), end(from.0, to.0).min(width));
        if left >= right {
            return;
        }
        for y in start(from.1, to.1)..end(from.1, to.1).min(far.len() / width) {
            let dy = y as f32 - from.1;
            let row = &mut far[y * width + left..y * width + right];
            for (n, far) in row.iter_mut().enumerate() {
                let dx = (left + n) as f32 - from.0;
                let part = ((dx * along + dy * down) * per).clamp(0.0, 1.0);
                let (dx, dy) = (dx - part * along, dy - part * down);
                *far = far.min(dx * dx + dy * dy);
            }
        }
    }
}

/// The share of a line in the rows it passes, by what is to its right.
fn add_line(steps: &mut [f32], stride: usize, from: (f32, f32), to: (f32, f32)) {
    if from.1 == to.1 {
        return;
    }
    let (sign, (x0, y0), (x1, y1)) = if from.1 < to.1 { (1.0, from, to) } else { (-1.0, to, from) };
    let slope = (x1 - x0) / (y1 - y0);
    let mut x = x0;
    for row in y0.max(0.0) as usize..(y1.ceil() as usize).min(steps.len() / stride) {
        let top = y0.max(row as f32);
        let bottom = y1.min((row + 1) as f32);
        let high = bottom - top;
        if high <= 0.0 {
            continue;
        }
        let next = (x + slope * high).clamp(x0.min(x1), x0.max(x1));
        let (left, right) = if x < next { (x, next) } else { (next, x) };
        x = next;
        let share = sign * high;
        let row = &mut steps[row * stride..(row + 1) * stride];
        let first = left.max(0.0) as usize;
        let last = right.max(0.0).ceil() as usize;
        if last <= first + 1 {
            // All of it is in one sample: how much of that is to the right.
            let part = 1.0 - ((left + right) / 2.0 - first as f32);
            row[first] += share * part;
            if let Some(next) = row.get_mut(first + 1) {
                *next += share * (1.0 - part);
            }
            continue;
        }
        // The area to the right of the line up to the end of each sample.
        let slant = share / (right - left);
        let mut before = 0.0;
        let mut total = 0.0;
        for (sample, step) in row.iter_mut().enumerate().take(last + 1).skip(first) {
            let end = (sample + 1) as f32;
            let within = right.min(end) - left.max(sample as f32);
            let area = if within > 0.0 {
                // What it passed before counts for all of this sample.
                let middle = (right.min(end) + left.max(sample as f32)) / 2.0;
                total + slant * within * (end - middle)
            } else {
                share
            };
            total += slant * within.max(0.0);
            *step += area - before;
            before = area;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::outline::{Outline, Step};
    use super::*;

    fn shape(points: &[(f32, f32)]) -> Outline {
        let step = |(n, point): (usize, &(f32, f32))| match n {
            0 => Step::Move(*point),
            _ => Step::Line(*point),
        };
        Outline { steps: points.iter().enumerate().map(step).collect() }
    }

    fn area(mask: &Mask) -> f32 {
        mask.samples.iter().map(|sample| f32::from(*sample)).sum::<f32>() / 255.0
    }

    #[test]
    fn samples_are_covered_as_much_as_the_shape_covers_them() {
        let mask = Mask::new(&shape(&[(1.25, 2.5), (4.0, 2.5), (4.0, 5.0), (1.25, 5.0)]));
        assert_eq!((mask.x, mask.y, mask.width), (1, 2, 4));
        assert_eq!(mask.samples[..4], [96, 128, 128, 0]);
        assert_eq!(mask.samples[4..8], [191, 255, 255, 0]);
        // The same whichever way round, and where it is does not matter.
        let other = Mask::new(&shape(&[(1.25, 5.0), (4.0, 5.0), (4.0, 2.5), (1.25, 2.5)]));
        assert_eq!(mask, other);
        for by in [0.0, 0.3, -7.6] {
            for (a, b, c) in [((0.0, 0.0), (10.0, 1.0), (3.0, 9.0)), ((0.5, 7.0), (0.7, 0.1), (20.0, 4.0))] {
                let place = |(x, y): (f32, f32)| (x + by, y - by);
                let mask = Mask::new(&shape(&[place(a), place(b), place(c)]));
                let wanted = ((b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)).abs() / 2.0;
                assert!((area(&mask) - wanted).abs() < 0.2, "{} for {wanted}", area(&mask));
            }
        }
    }

    #[test]
    fn curves_are_round() {
        // Four of these curves are a circle but for a thousandth.
        let k = 0.552_284_8 * 20.0;
        let steps = vec![
            Step::Move((20.0, 0.0)),
            Step::Curve((20.0, k), (k, 20.0), (0.0, 20.0)),
            Step::Curve((-k, 20.0), (-20.0, k), (-20.0, 0.0)),
            Step::Curve((-20.0, -k), (-k, -20.0), (0.0, -20.0)),
            Step::Curve((k, -20.0), (20.0, -k), (20.0, 0.0)),
        ];
        let outline = Outline { steps };
        let circle = Mask::new(&outline);
        let wanted = std::f32::consts::PI * 400.0;
        assert!((area(&circle) - wanted).abs() < 4.0, "{} for {wanted}", area(&circle));
        // 3 more all around.
        for edge in [0.4, 3.0, 7.7] {
            let wide = Mask::with_edge(&outline, edge);
            let wanted = std::f32::consts::PI * (20.0 + edge) * (20.0 + edge);
            assert!((area(&wide) - wanted).abs() < 6.0, "{} for {wanted}", area(&wide));
        }
        assert_eq!(Mask::with_edge(&outline, 0.0), circle);
        let bend = Outline { steps: vec![Step::Move((0.0, 0.0)), Step::Bend((10.0, 20.0), (20.0, 0.0))] };
        assert!((area(&Mask::new(&bend)) - 400.0 / 3.0).abs() < 1.0);
    }

    #[test]
    fn masks_are_joined_where_they_are() {
        let square = |x: f32| shape(&[(x, 0.0), (x + 2.0, 0.0), (x + 2.0, 2.0), (x, 2.0)]);
        let mut mask = Mask::new(&square(1.0));
        mask.join(&Mask::new(&square(5.0)));
        mask.join(&Mask::default());
        assert_eq!((mask.x, mask.y, mask.width), (1, 0, 7));
        assert_eq!(mask.samples[..7], [255, 255, 0, 0, 255, 255, 0]);
        assert!(Mask::new(&shape(&[(0.0, 0.0), (f32::NAN, 1.0), (1.0, 5.0)])).samples.len() < 100);
        assert_eq!(Mask::new(&shape(&[(0.0, 0.0), (1e9, 1.0), (1.0, 5.0)])), Mask::default());
    }
}
