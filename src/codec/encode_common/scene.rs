//! Finding scene cuts on a small copy of the picture, and seeing how hard it
//! will be to code.
//!
//! After a cut nothing in the picture before helps, so an IDR picture costs
//! no more than a P picture would, and gives a place to start playing from.

use std::sync::OnceLock;

use super::plane::{Picture, Plane};
use crate::avx2::{self, Kernel};

/// A picture at a quarter of the size both ways, each sample the mean of
/// sixteen. Noise mostly averages out, and a macroblock becomes a 4x4 block of
/// luma.
#[derive(Debug, Clone)]
pub(crate) struct Small {
    /// With [`padding`].
    luma: Vec<u8>,
    /// For each sample the three below it as well, so that a block of 4x4
    /// samples is sixteen in a row. Three rows less than the luma.
    columns: Vec<u8>,
    /// See [`Self::fill_between`]. Only pictures that others are predicted
    /// from need it.
    between: OnceLock<[Vec<u8>; 15]>,
    pub(crate) chroma: [Vec<u8>; 2],
    /// Of the luma.
    width: usize,
    height: usize,
}

/// The part of a [`Small`] that one row of macroblocks makes: its luma, and
/// both planes of chroma.
pub(crate) type SmallRow = (Vec<u8>, [Vec<u8>; 2]);

/// Side of a block in small samples.
pub(crate) const SIDE: usize = 4;

/// Steps a block's search may take.
const STEPS: usize = 12;

/// A mean difference below this many levels is never a cut: it is noise, or
/// a slow change of brightness.
const LEAST_CHANGE: usize = 3;

/// How two pictures in a row compare.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Change {
    /// Whether another scene starts.
    pub(crate) is_cut: bool,
    /// The mean difference between a small sample and its best prediction,
    /// from the picture before or from its neighbours. 0 without a picture
    /// before.
    pub(crate) inter: f32,
    /// The same from its neighbours alone.
    pub(crate) intra: f32,
}

/// Sixteen small samples, four columns of four: what is left of a macroblock.
type Block4 = [u8; SIDE * SIDE];

/// How many samples lie behind the luma of a [`Small`], so that those who look
/// at the last block may read a row more, and more of each row, than they use.
const fn padding(width: usize) -> usize {
    width + 16
}

/// Makes rows of small samples from four rows each of a plane.
struct Shrink<'a> {
    plane: &'a Plane,
    /// The first of them, and the first row to make.
    from: usize,
    out: &'a mut [u8],
}

impl Kernel for Shrink<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        // Neighbours are read as one 16-bit number and added within it.
        let pair = |row: &[u8; 16], i: usize| {
            let both = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
            (both & 0xff) + (both >> 8)
        };
        let width = self.plane.width / 4;
        for (y, out) in self.out.chunks_exact_mut(width).enumerate() {
            let rows: [&[u8]; 4] = std::array::from_fn(|r| self.plane.row(self.from + y * 4 + r));
            let [a, b, c, d] = rows.map(|row| row.as_chunks::<16>().0);
            // The last of them only when the width is no multiple of 16.
            let (out, rest) = out.as_chunks_mut::<4>();
            for ((((out, a), b), c), d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                let mut pairs = [0u16; 8];
                for (i, sum) in pairs.iter_mut().enumerate() {
                    *sum = pair(a, i) + pair(b, i) + pair(c, i) + pair(d, i);
                }
                for i in 0..4 {
                    out[i] = ((pairs[2 * i] + pairs[2 * i + 1] + 8) >> 4) as u8;
                }
            }
            for (i, out) in rest.iter_mut().enumerate() {
                let at = width - width % 4 + i;
                let sum: u16 = rows.iter().flat_map(|row| &row[at * 4..][..4]).map(|&sample| u16::from(sample)).sum();
                *out = ((sum + 8) >> 4) as u8;
            }
        }
    }
}

impl Small {
    /// The part of it that row `y` of macroblocks makes. The picture's sizes
    /// are whole macroblocks.
    pub(crate) fn row(picture: &Picture, y: usize) -> SmallRow {
        let shrink = |plane: &Plane, rows: usize| {
            let mut out = vec![0; plane.width / 4 * rows / 4];
            avx2::run(Shrink { plane, from: y * rows, out: &mut out });
            out
        };
        (shrink(&picture.luma, 16), picture.chroma.each_ref().map(|plane| shrink(plane, 8)))
    }

    /// Puts it together from the rows of a picture `width` samples wide.
    pub(crate) fn new<'a>(rows: impl Iterator<Item = &'a SmallRow>, width: usize) -> Self {
        let width = width / 4;
        let mut all = Vec::with_capacity(rows.size_hint().0 * SIDE * width + padding(width));
        let mut both: [Vec<u8>; 2] = Default::default();
        for (luma, chroma) in rows {
            all.extend_from_slice(luma);
            for (all, row) in both.iter_mut().zip(chroma) {
                all.extend_from_slice(row);
            }
        }
        Small::of(all, both, width)
    }

    fn of(mut luma: Vec<u8>, chroma: [Vec<u8>; 2], width: usize) -> Self {
        let height = luma.len() / width;
        let mut columns = vec![0; width * (height + 1 - SIDE) * SIDE];
        for (y, out) in columns.chunks_exact_mut(width * SIDE).enumerate() {
            let [a, b, c, d]: [&[u8]; SIDE] = std::array::from_fn(|r| &luma[(y + r) * width..][..width]);
            for ((((out, a), b), c), d) in out.as_chunks_mut().0.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                *out = [*a, *b, *c, *d];
            }
        }
        luma.resize(width * height + padding(width), 0);
        Small { luma, columns, between: OnceLock::new(), chroma, width, height }
    }

    /// The same picture with other luma, and without chroma.
    pub(crate) fn with_luma(&self, luma: Vec<u8>) -> Self {
        Small::of(luma, Default::default(), self.width)
    }

    /// How many samples of luma it has.
    pub(crate) fn samples(&self) -> usize {
        self.width * self.height
    }

    pub(crate) fn luma(&self) -> &[u8] {
        &self.luma[..self.samples()]
    }

    /// The width and height of its luma.
    pub(crate) fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// The block at column `x` and row `y`.
    #[inline(always)]
    fn block(&self, x: usize, y: usize) -> &Block4 {
        self.columns[(y * self.width + x) * SIDE..].first_chunk().expect("inside the picture")
    }

    /// How far `block`, which is at (`x`, `y`), is from what lies `mv` away
    /// from there. `u32::MAX` if that is not in the picture.
    #[inline(always)]
    fn off(&self, block: &Block4, (x, y): (usize, usize), mv: Step) -> u32 {
        let (x, y) = ((x as i32 + mv.0) as usize, (y as i32 + mv.1) as usize);
        // Less than nothing becomes a very large number.
        if x > self.width - SIDE || y > self.height - SIDE {
            return u32::MAX;
        }
        difference(block, self.block(x, y))
    }

    /// The same with `mv` in quarters of a small sample, which lie on straight
    /// lines between the samples.
    #[inline(always)]
    pub(crate) fn off_by_quarters(&self, block: &Wide4, (x, y): (usize, usize), mv: Step) -> u32 {
        let (across, down) = ((mv.0 & 3) as usize, (mv.1 & 3) as usize);
        if (down, across) == (0, 0) {
            return self.off(&block.columns, (x, y), (mv.0 >> 2, mv.1 >> 2));
        }
        let (x, y) = ((x as i32 + (mv.0 >> 2)) as usize, (y as i32 + (mv.1 >> 2)) as usize);
        // There has to be a column and a row more if anything comes from them.
        let places = |size: usize, part: usize| size + 1 - SIDE - usize::from(part > 0);
        if x >= places(self.width, across) || y >= places(self.height, down) {
            return u32::MAX;
        }
        let samples = &self.between.get_or_init(|| self.fill_between())[down * 4 + across - 1];
        block.off(&samples[y * self.width + x..], self.width)
    }

    /// What lies between the samples, by quarters: `[down * 4 + across - 1]`.
    /// Each place is looked at many times, by one block or another.
    fn fill_between(&self) -> [Vec<u8>; 15] {
        std::array::from_fn(|i| {
            let mut out = vec![0; self.luma.len()];
            let (across, down) = ((i as u16 + 1) % 4, (i as u16 + 1) / 4);
            avx2::run(Between { small: self, across, down, out: &mut out });
            out
        })
    }
}

/// Works out the samples so many quarters to the right of those of a picture,
/// and below them. The last column and the last row come out wrong.
struct Between<'a> {
    small: &'a Small,
    across: u16,
    down: u16,
    out: &'a mut [u8],
}

impl Kernel for Between<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Between { small: &Small { ref luma, width, .. }, across, down, out } = self;
        let weights = [(4 - across) * (4 - down), across * (4 - down), (4 - across) * down, across * down];
        let count = luma.len() - padding(width);
        let out = &mut out[..count];
        let [a, b, c, d] = [0, 1, width, width + 1].map(|further| &luma[further..][..count]);
        for i in 0..count {
            let upper = u16::from(a[i]) * weights[0] + u16::from(b[i]) * weights[1];
            let lower = u16::from(c[i]) * weights[2] + u16::from(d[i]) * weights[3];
            out[i] = ((upper + lower + 8) >> 4) as u8;
        }
    }
}

/// A block of 4x4 samples, laid out to be compared with many places.
pub(crate) struct Wide4 {
    columns: Block4,
    /// Each row, followed by zeros.
    rows: [[u8; 16]; SIDE],
    /// Ones where the samples are, and zeros behind.
    mask: [u8; 16],
}

impl Wide4 {
    /// The block at column `x` and row `y` of a picture.
    #[inline]
    pub(crate) fn new(picture: &Small, (x, y): (usize, usize)) -> Self {
        let columns = *picture.block(x, y);
        let row = |r| std::array::from_fn(|i| if i < SIDE { columns[i * SIDE + r] } else { 0 });
        let mask = std::array::from_fn(|i| if i < SIDE { 255 } else { 0 });
        Wide4 { columns, rows: std::array::from_fn(row), mask }
    }

    /// Sum of absolute differences to the block that `samples` start with.
    ///
    /// Reading sixteen samples of a row and masking most of them out again is
    /// quicker than collecting four rows of four in one register. It has to
    /// be a function of its own: the compiler would see what the mask is, or
    /// move a part of the work to where it cannot make one instruction of a
    /// sum of differences any more.
    #[inline(never)]
    fn off(&self, samples: &[u8], width: usize) -> u32 {
        let mut sum = 0;
        for (r, row) in self.rows.iter().enumerate() {
            let other: &[u8; 16] = samples[r * width..].first_chunk().expect("the padding is there");
            for i in 0..16 {
                sum += u32::from(row[i].abs_diff(other[i] & self.mask[i]));
            }
        }
        sum
    }
}

/// Differences to the best prediction, added up over a part of a picture.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Sums {
    /// From the picture before, from the neighbours, and the smaller of the
    /// two for each block.
    inter: u32,
    intra: u32,
    least: u32,
}

impl Sums {
    /// Row `y` of macroblocks of a picture against another one, or only against
    /// itself if there is none.
    pub(crate) fn of(now: &Small, y: usize, before: Option<&Small>) -> Self {
        let y = y * SIDE;
        let above = y.checked_sub(1).map(|y| &now.luma[y * now.width..][..now.width]);
        let (mut sums, mut mv) = (Sums::default(), (0, 0));
        let mut left = None;
        for x in (0..now.width).step_by(SIDE) {
            let block = now.block(x, y);
            let above = above.map(|above| above[x..].first_chunk().expect("inside the picture"));
            let alone = intra_difference(block, left, above);
            left = Some(block);
            sums.intra += alone;
            if let Some(before) = before {
                let difference;
                (difference, mv) = search(block, before, (x, y), mv);
                sums.inter += difference;
                sums.least += difference.min(alone);
            }
        }
        sums
    }

    /// Whether what is left with these is less than such a part of what is
    /// left with others.
    pub(crate) fn pays_against(&self, other: Sums, part: f64) -> bool {
        f64::from(self.least) < f64::from(other.least) * part
    }

    pub(crate) fn add(&mut self, other: Sums) {
        self.inter += other.inter;
        self.intra += other.intra;
        self.least += other.least;
    }
}

impl Change {
    /// What the sums over a picture of so many small samples say.
    /// `has_before` is whether there is a picture before.
    pub(crate) fn new(sums: Sums, samples: usize, has_before: bool) -> Self {
        let Sums { inter, intra, least } = sums;
        // Predicting from the block's own neighbours working better means
        // that the pictures have little to do with each other.
        let is_cut = has_before && inter > intra && inter as usize > LEAST_CHANGE * samples;
        let mean = |sum: u32| sum as f32 / samples as f32;
        Change { is_cut, inter: mean(least), intra: mean(intra) }
    }
}

/// The least difference to a prediction from the last column of the block to the
/// `left`, the row `above`, or the mean of the block.
fn intra_difference(block: &Block4, left: Option<&Block4>, above: Option<&[u8; SIDE]>) -> u32 {
    let sum: u32 = block.iter().map(|&s| u32::from(s)).sum();
    let mut least = difference(block, &[((sum + 8) / 16) as u8; SIDE * SIDE]);
    if let Some(above) = above {
        let same = std::array::from_fn(|i| above[i / SIDE]);
        least = least.min(difference(block, &same));
    }
    if let Some(left) = left {
        let last = &left[SIDE * (SIDE - 1)..];
        let same = std::array::from_fn(|i| last[i % SIDE]);
        least = least.min(difference(block, &same));
    }
    least
}

/// Never inlined, for the same reason as [`Wide4::off`].
#[inline(never)]
fn difference(a: &Block4, b: &Block4) -> u32 {
    let mut sum = 0;
    for i in 0..SIDE * SIDE {
        sum += u32::from(a[i].abs_diff(b[i]));
    }
    sum
}

/// A place in another picture, or how far away it is.
pub(crate) type Step = (i32, i32);

/// Goes from `best` to the best of the four places so many `apart` around it,
/// again and again until none is better, but at most `steps` times.
#[inline(always)]
pub(crate) fn walk(mut best: (u32, Step), apart: i32, steps: usize, cost: impl Fn(Step) -> u32) -> (u32, Step) {
    let mut from = (i32::MAX, 0);
    for _ in 0..steps {
        let (x, y) = best.1;
        let mut next = best;
        // Of equally good ones it is the first.
        for mv in [(x - apart, y), (x, y - apart), (x, y + apart), (x + apart, y)] {
            // The place it came from was worse.
            if mv != from {
                let cost = cost(mv);
                if cost < next.0 {
                    next = (cost, mv);
                }
            }
        }
        if next == best {
            break;
        }
        (from, best) = (best.1, next);
    }
    best
}

/// Walks from the better of no motion and `start` to where the block fits
/// best in `before`.
fn search(block: &Block4, before: &Small, at: (usize, usize), start: Step) -> (u32, Step) {
    let cost = |mv: Step| before.off(block, at, mv);
    let mut best = (cost((0, 0)), (0, 0));
    if start != (0, 0) {
        best = best.min((cost(start), start));
    }
    walk(best, 1, STEPS, cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(sample: impl Fn(i32, i32) -> i32) -> Small {
        let mut picture = Picture::new(160, 96, 0);
        for y in 0..96 {
            for x in 0..160 {
                let at = picture.luma.offset(x, y);
                picture.luma.samples[at] = sample(x, y).clamp(0, 255) as u8;
            }
        }
        small(&picture)
    }

    fn small(picture: &Picture) -> Small {
        let rows: Vec<_> = (0..picture.luma.height / 16).map(|y| Small::row(picture, y)).collect();
        Small::new(rows.iter(), picture.luma.width)
    }

    impl Small {
        fn change_from(&self, before: Option<&Small>) -> Change {
            let mut sums = Sums::default();
            (0..self.height / SIDE).for_each(|y| sums.add(Sums::of(self, y, before.or(Some(self)))));
            Change::new(sums, self.samples(), before.is_some())
        }
    }

    fn waves(x: i32, y: i32) -> i32 {
        let wave = |v: i32, length: f64| (f64::from(v) / length).sin() * 50.0;
        128 + (wave(x, 9.0) + wave(y, 13.0)) as i32
    }

    /// By the definition: the weighted mean of the four samples around a place,
    /// in every place that has them, and nowhere else.
    #[test]
    fn blocks_are_compared_with_what_lies_between_samples() {
        let noise = |x: i32, y: i32| (x / 4 * 7919 + y / 4 * 104_729) % 251;
        for (width, height) in [(1, 1), (2, 1), (3, 2)] {
            let mut picture = Picture::new(16 * width, 16 * height, 0);
            let (width, height) = (width as i32 * 4, height as i32 * 4);
            for y in 0..height * 4 {
                for x in 0..width * 4 {
                    let at = picture.luma.offset(x, y);
                    picture.luma.samples[at] = noise(x, y) as u8;
                }
            }
            let small = small(&picture);
            let at = |x: i32, y: i32| i32::from(small.luma()[(y * width + x) as usize]);
            let (x, y) = (width - 4, height - 4);
            let block = Wide4::new(&small, (x as usize, y as usize));
            for down in -4 * height - 5..=8 {
                for across in -4 * width - 5..=8 {
                    let (left, top) = (x + (across >> 2), y + (down >> 2));
                    let (a, b) = (across & 3, down & 3);
                    let inside = left >= 0
                        && top >= 0
                        && left + 4 + i32::from(a > 0) <= width
                        && top + 4 + i32::from(b > 0) <= height;
                    let mut sum = 0;
                    for i in (0..16).filter(|_| inside) {
                        let (dx, dy) = (i % 4, i / 4);
                        // A weight of 0 may stand for a sample that is not there.
                        let part = |right: i32, below: i32, weight: i32| match weight {
                            0 => 0,
                            _ => weight * at(left + dx + right, top + dy + below),
                        };
                        let upper = part(0, 0, (4 - a) * (4 - b)) + part(1, 0, a * (4 - b));
                        let lower = part(0, 1, (4 - a) * b) + part(1, 1, a * b);
                        sum += at(x + dx, y + dy).abs_diff((upper + lower + 8) >> 4);
                    }
                    let expected = if inside { sum } else { u32::MAX };
                    let got = small.off_by_quarters(&block, (x as usize, y as usize), (across, down));
                    assert_eq!(got, expected, "{width}x{height}, {across} {down}");
                }
            }
        }
    }

    #[test]
    fn motion_noise_and_fades_are_no_cuts() {
        let first = picture(waves);
        assert!(!first.change_from(Some(&first)).is_cut);
        assert!(!picture(|x, y| waves(x + 13, y - 6)).change_from(Some(&first)).is_cut);
        assert!(!picture(|x, y| waves(x, y) + (x * 7919 + y * 104_729) % 13 - 6).change_from(Some(&first)).is_cut);
        assert!(!picture(|x, y| waves(x, y) + 2).change_from(Some(&first)).is_cut);
        let grey = picture(|_, _| 100);
        assert!(!picture(|_, _| 102).change_from(Some(&grey)).is_cut);
    }

    #[test]
    fn another_scene_is_a_cut() {
        let first = picture(waves);
        let boxes = |x: i32, y: i32| if (x / 20 + y / 12) % 2 == 0 { 30 } else { 90 };
        assert!(picture(boxes).change_from(Some(&first)).is_cut);
        assert!(picture(|_, _| 40).change_from(Some(&first)).is_cut);
    }

    #[test]
    fn small_samples_are_means() {
        let mut picture = Picture::new(16, 16, 0);
        let mut fill = |plane: usize, x: i32, y: i32, value: u8| {
            let Picture { luma, chroma: [u, v] } = &mut picture;
            let plane = [luma, u, v].into_iter().nth(plane).expect("three planes");
            let at = plane.offset(x, y);
            plane.samples[at..at + 4].fill(value);
        };
        fill(0, 4, 0, 255);
        fill(0, 0, 1, 8);
        fill(2, 4, 7, 100);
        let small = small(&picture);
        assert_eq!((small.width, small.height), (4, 4));
        assert_eq!(small.luma[..3], [2, 64, 0]);
        assert_eq!(small.chroma, [[0; 4], [0, 0, 0, 25]]);
    }
}
