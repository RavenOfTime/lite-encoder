//! Palettes: at most 256 colours that stand for all those of a picture or of
//! a whole film.
//!
//! The colours are first split into boxes, as in the median cut of
//! P. Heckbert ("Color Image Quantization for Frame Buffer Display", SIGGRAPH
//! 1982), with each cut made where it takes away the most squared error, as
//! X. Wu proposes ("Efficient Statistical Computations for Optimal Color
//! Quantization", Graphics Gems II, 1991). Then every colour moves to the mean
//! of those it stands for, over and over (Y. Linde, A. Buzo and R. Gray, "An
//! Algorithm for Vector Quantizer Design", IEEE Transactions on
//! Communications, 1980).

use std::collections::BTreeSet;

use crate::filter::{Picture, PixelFormat};
use crate::{Error, Result};

/// The most colours a table of the file has room for.
pub(super) const MOST_COLOURS: usize = 256;

/// Colours are counted in bins of 5, 6 and 5 bits.
const BINS: usize = 1 << 16;

/// Rounds of moving the colours to their means. More change little.
const MOST_ROUNDS: usize = 12;

/// The colours that a GIF file or one of its pictures is drawn with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Palette {
    pub(super) colours: Vec<[u8; 3]>,
}

impl Palette {
    /// A palette of these colours, of which there can be 256.
    pub fn new(colours: Vec<[u8; 3]>) -> Result<Self> {
        if colours.len() > MOST_COLOURS {
            return Err(Error::Spec(format!("{} colours are too many for a palette", colours.len())));
        }
        Ok(Palette { colours })
    }

    /// The colours, 256 at most.
    pub fn colours(&self) -> &[[u8; 3]] {
        &self.colours
    }
}

/// Counts the colours of pictures and chooses a palette for them.
pub struct PaletteMaker {
    /// For every bin the sums of red, green and blue, and the pixels.
    bins: Vec<[u64; 4]>,
    /// The very colours, as long as they are few enough to keep them all.
    exact: Option<BTreeSet<[u8; 3]>>,
    pub(super) pictures: usize,
    /// Some pixels are transparent.
    pub(super) has_clear: bool,
    /// A bit for every colour there can be, if somebody asks how many there
    /// were.
    seen: Option<Vec<u64>>,
}

impl Default for PaletteMaker {
    fn default() -> Self {
        Self::new()
    }
}

impl PaletteMaker {
    pub fn new() -> Self {
        let exact = Some(BTreeSet::new());
        Self { bins: vec![[0; 4]; BINS], exact, pictures: 0, has_clear: false, seen: None }
    }

    /// The same, but [`Self::colours`] can be asked for.
    pub fn counting() -> Self {
        Self { seen: Some(vec![0; 1 << 18]), ..Self::new() }
    }

    /// How many different colours there were, if that was counted.
    pub fn colours(&self) -> Option<u32> {
        self.seen.as_ref().map(|seen| seen.iter().map(|bits| bits.count_ones()).sum())
    }

    /// Forget all colours.
    pub fn clear(&mut self) {
        self.bins.fill([0; 4]);
        self.exact = Some(BTreeSet::new());
        if let Some(seen) = &mut self.seen {
            seen.fill(0);
        }
    }

    /// Count the pixels of a gbrp picture that are at least half opaque, and
    /// with `before` those that are another colour than there.
    pub fn add_planar(
        &mut self,
        picture: &Picture,
        alpha: Option<&Picture>,
        before: Option<&Picture>,
    ) -> Result<()> {
        let size = (picture.width, picture.height);
        for (picture, format) in std::iter::once((picture, PixelFormat::Gbrp))
            .chain(before.map(|before| (before, PixelFormat::Gbrp)))
            .chain(alpha.map(|alpha| (alpha, PixelFormat::Gray)))
        {
            picture.check()?;
            if picture.format != format || (picture.width, picture.height) != size {
                return Err(Error::Spec("the pictures of a palette have to be alike".into()));
            }
        }
        for y in 0..picture.height as usize {
            let rgb = |picture: &Picture, x: usize| {
                [2, 0, 1].map(|plane| picture.row(plane, y)[x])
            };
            let columns = 0..picture.width as usize;
            if alpha.is_none() && before.is_none() {
                let [red, green, blue] = [2, 0, 1].map(|plane| picture.row(plane, y));
                let row = red.iter().zip(green).zip(blue);
                self.add(row.map(|((red, green), blue)| [*red, *green, *blue]));
                continue;
            }
            self.add(columns.filter_map(|x| {
                let is_shown = alpha.is_none_or(|alpha| alpha.row(0, y)[x] >= 128);
                let colour = rgb(picture, x);
                let is_new = before.is_none_or(|before| rgb(before, x) != colour);
                (is_shown && is_new).then_some(colour)
            }));
        }
        Ok(())
    }

    /// Count pixels.
    pub(super) fn add(&mut self, pixels: impl Iterator<Item = [u8; 3]>) {
        let mut last = None;
        for colour in pixels {
            let [r, g, b] = colour.map(usize::from);
            let bin = &mut self.bins[(r >> 3 << 11) | (g >> 2 << 5) | (b >> 3)];
            for (sum, value) in bin.iter_mut().zip([r, g, b, 1]) {
                *sum += value as u64;
            }
            if last != Some(colour) {
                last = Some(colour);
                if let Some(seen) = &mut self.seen {
                    seen[r << 10 | g << 2 | b >> 6] |= 1 << (b & 63);
                }
                if let Some(exact) = &mut self.exact {
                    exact.insert(colour);
                    if exact.len() > MOST_COLOURS {
                        self.exact = None;
                    }
                }
            }
        }
    }

    /// Choose at most `most` colours for all that was counted.
    pub fn choose(&self, most: usize) -> Palette {
        if let Some(exact) = self.exact.as_ref().filter(|exact| exact.len() <= most) {
            return Palette { colours: exact.iter().copied().collect() };
        }
        let mut points: Vec<Point> =
            self.bins.iter().filter(|bin| bin[3] > 0).map(Point::new).collect();
        let colours = refine(split(&mut points, most), &points);
        Palette { colours }
    }
}

/// The pixels of one bin.
#[derive(Clone, Copy)]
struct Point {
    /// Sums of red, green and blue, and the pixels.
    sums: [f64; 4],
    /// The mean, rounded.
    colour: [u8; 3],
}

impl Point {
    fn new(bin: &[u64; 4]) -> Self {
        let mean = |sum: u64| ((2 * sum + bin[3]) / (2 * bin[3])) as u8;
        Self {
            sums: bin.map(|sum| sum as f64),
            colour: [mean(bin[0]), mean(bin[1]), mean(bin[2])],
        }
    }
}

fn plus(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    std::array::from_fn(|i| a[i] + b[i])
}

/// The square of the sum by the number of pixels. The larger it is over the
/// parts of a set, the smaller is their squared error.
fn worth(sums: [f64; 4]) -> f64 {
    if sums[3] == 0.0 {
        return 0.0;
    }
    (sums[0] * sums[0] + sums[1] * sums[1] + sums[2] * sums[2]) / sums[3]
}

/// The best cut through a set of points.
struct Cut {
    /// The squared error it takes away.
    gain: f64,
    axis: usize,
    /// Points below this value go to the one side.
    value: u8,
}

impl Cut {
    fn best(points: &[Point]) -> Self {
        let mut best = Self { gain: 0.0, axis: 0, value: 0 };
        let mut levels = [[[0.0; 4]; 256]; 3];
        for point in points {
            for (levels, &value) in levels.iter_mut().zip(&point.colour) {
                let level = &mut levels[usize::from(value)];
                *level = plus(*level, point.sums);
            }
        }
        let all = levels[0].iter().fold([0.0; 4], |sum, &level| plus(sum, level));
        for (axis, levels) in levels.iter().enumerate() {
            let mut below = [0.0; 4];
            for (value, &level) in (0..=255).zip(levels) {
                let above = std::array::from_fn(|i| all[i] - below[i]);
                if level[3] > 0.0 && below[3] > 0.0 {
                    let gain = worth(below) + worth(above) - worth(all);
                    if gain > best.gain {
                        best = Self { gain, axis, value };
                    }
                }
                below = plus(below, level);
            }
        }
        best
    }
}

/// Split the points into at most `most` sets, and give their mean colours.
fn split(points: &mut [Point], most: usize) -> Vec<[u8; 3]> {
    let cut = Cut::best(points);
    let mut sets = vec![(points, cut)];
    while sets.len() < most {
        let widest = (0..sets.len()).max_by(|&a, &b| sets[a].1.gain.total_cmp(&sets[b].1.gain));
        let Some(widest) = widest.filter(|&i| sets[i].1.gain > 0.0) else { break };
        let (points, Cut { axis, value, .. }) = sets.swap_remove(widest);
        points.sort_unstable_by_key(|point| point.colour[axis] >= value);
        let middle = points.partition_point(|point| point.colour[axis] < value);
        let (below, above) = points.split_at_mut(middle);
        for part in [below, above] {
            let cut = Cut::best(part);
            sets.push((part, cut));
        }
    }
    let sum = |points: &[Point]| points.iter().fold([0.0; 4], |sum, p| plus(sum, p.sums));
    sets.iter().map(|(points, _)| mean(sum(points))).collect()
}

fn mean(sums: [f64; 4]) -> [u8; 3] {
    std::array::from_fn(|i| (sums[i] / sums[3]).round() as u8)
}

/// Move each colour to the mean of the points nearest to it, until little
/// changes.
fn refine(mut colours: Vec<[u8; 3]>, points: &[Point]) -> Vec<[u8; 3]> {
    let mut owners = vec![0; points.len()];
    for round in 0..MOST_ROUNDS {
        let matcher = Neighbours::new(&colours);
        let mut sums = vec![[0.0; 4]; colours.len()];
        for (point, owner) in points.iter().zip(&mut owners) {
            let guess = if round == 0 { matcher.nearest_of_all(point.colour) } else { *owner };
            *owner = matcher.nearest(point.colour, guess);
            let sum = &mut sums[usize::from(*owner)];
            *sum = plus(*sum, point.sums);
        }
        let mut has_changed = false;
        for (colour, sum) in colours.iter_mut().zip(sums) {
            if sum[3] > 0.0 && mean(sum) != *colour {
                *colour = mean(sum);
                has_changed = true;
            }
        }
        if !has_changed {
            break;
        }
    }
    colours
}

fn distance(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter().zip(b).map(|(&a, b)| u32::from(a.abs_diff(b)).pow(2)).sum()
}

/// The colours of a palette, each with the others in order of distance.
struct Neighbours {
    colours: Vec<[u8; 3]>,
    /// For each colour all of them, nearest first: squared distance, colour
    /// and index.
    order: Vec<(u32, [u8; 3], u8)>,
}

impl Neighbours {
    fn new(colours: &[[u8; 3]]) -> Self {
        let mut order = Vec::with_capacity(colours.len() * colours.len());
        for &from in colours {
            let start = order.len();
            order.extend((0..=255).zip(colours).map(|(i, &to)| (distance(from, to), to, i)));
            order[start..].sort_unstable();
        }
        Self { colours: colours.to_vec(), order }
    }

    fn nearest_of_all(&self, colour: [u8; 3]) -> u8 {
        let near = (0..=255).zip(&self.colours).min_by_key(|(_, &own)| distance(own, colour));
        near.map_or(0, |(i, _)| i)
    }

    /// The index of the colour nearest to `colour`, found from a guess.
    ///
    /// With the guess at distance d, nothing further than 2d from the guess
    /// can be nearer than the guess is.
    #[inline]
    fn nearest(&self, colour: [u8; 3], guess: u8) -> u8 {
        let count = self.colours.len();
        let from = usize::from(guess);
        let reach = distance(self.colours[from], colour);
        let mut best = (reach, guess);
        for &(apart, own, index) in &self.order[from * count..][..count] {
            if apart >= 4 * reach {
                break;
            }
            let near = distance(own, colour);
            if near < best.0 {
                best = (near, index);
            }
        }
        best.1
    }
}

/// Finds the nearest colour of a palette.
pub(crate) struct Matcher {
    neighbours: Neighbours,
    /// A good guess for every cube of 8 values a side, plus 1; 0 stands for
    /// one not known yet.
    guesses: Vec<u16>,
}

impl Matcher {
    pub(crate) fn new(palette: &Palette) -> Self {
        Self { neighbours: Neighbours::new(&palette.colours), guesses: vec![0; 1 << 15] }
    }

    pub(super) fn has_colours(&self) -> bool {
        !self.neighbours.colours.is_empty()
    }

    /// The colour at `index`.
    #[inline]
    pub(crate) fn colour(&self, index: u8) -> [u8; 3] {
        self.neighbours.colours[usize::from(index)]
    }

    #[inline]
    pub(crate) fn nearest(&mut self, colour: [u8; 3]) -> u8 {
        let [r, g, b] = colour.map(|value| usize::from(value >> 3));
        let guess = &mut self.guesses[(r << 10) | (g << 5) | b];
        if *guess == 0 {
            let middle = colour.map(|value| (value & !7) | 4);
            *guess = u16::from(self.neighbours.nearest_of_all(middle)) + 1;
        }
        self.neighbours.nearest(colour, (*guess - 1) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Colours without a pattern.
    fn noise(count: usize) -> Vec<[u8; 3]> {
        let mut state = 5_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        (0..count).map(|_| [next(), next() / 2, next() / 3]).collect()
    }

    #[test]
    fn few_colours_are_all_kept() {
        let mut colours = noise(256);
        colours.sort_unstable();
        colours.dedup();
        let mut maker = PaletteMaker::new();
        maker.add(colours.iter().chain(&colours).copied());
        assert_eq!(maker.choose(256).colours(), colours);
        assert_eq!(maker.choose(20).colours().len(), 20);
        maker.clear();
        maker.add([[1, 2, 3]].into_iter());
        assert_eq!(maker.choose(256).colours(), [[1, 2, 3]]);
        assert!(PaletteMaker::new().choose(256).colours().is_empty());
    }

    #[test]
    fn separate_colours_are_found() {
        // Three clouds, one of them with few pixels.
        let clouds = [[40, 200, 90], [200, 60, 60], [220, 220, 30]];
        let mut maker = PaletteMaker::new();
        for (cloud, count) in clouds.into_iter().zip([9000, 700, 5000]) {
            let shift = |c: [u8; 3]| std::array::from_fn(|i| cloud[i] - 5 + c[i] % 11);
            maker.add(noise(count).into_iter().map(shift));
        }
        let mut colours = maker.choose(3).colours;
        colours.sort_unstable();
        for (cloud, colour) in clouds.into_iter().zip(colours) {
            assert!(distance(cloud, colour) <= 3, "{cloud:?} {colour:?}");
        }
    }

    #[test]
    fn the_nearest_colour_is_the_nearest() {
        let palette = Palette { colours: noise(200) };
        let mut matcher = Matcher::new(&palette);
        for colour in noise(20_000) {
            let index = matcher.nearest(colour);
            let found = matcher.colour(index);
            let least = palette.colours.iter().map(|&own| distance(own, colour)).min();
            assert_eq!(Some(distance(found, colour)), least);
        }
    }
}
