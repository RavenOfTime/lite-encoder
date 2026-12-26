//! Finding scene cuts on a small copy of the picture, and seeing how hard it
//! will be to code.
//!
//! After a cut nothing in the picture before helps, so an IDR picture costs
//! no more than a P picture would, and gives a place to start playing from.

use super::planes::{Picture, Plane};

/// A picture at a quarter of the size both ways, each sample the mean of
/// sixteen. Noise mostly averages out, and a macroblock becomes a 4x4 block of
/// luma.
#[derive(Debug, Clone)]
pub(super) struct Small {
    pub(super) luma: Vec<u8>,
    pub(super) chroma: [Vec<u8>; 2],
    /// Of the luma.
    width: usize,
    height: usize,
}

/// The part of a [`Small`] that one row of macroblocks makes: its luma, and
/// both planes of chroma.
pub(super) type SmallRow = (Vec<u8>, [Vec<u8>; 2]);

/// Side of a block in small samples.
pub(super) const SIDE: usize = 4;

/// Steps a block's search may take.
const STEPS: usize = 12;

/// A mean difference below this many levels is never a cut: it is noise, or
/// a slow change of brightness.
const LEAST_CHANGE: usize = 3;

/// How two pictures in a row compare.
#[derive(Debug, Clone, Copy)]
pub(super) struct Change {
    /// Whether another scene starts.
    pub(super) is_cut: bool,
    /// The mean difference between a small sample and its best prediction,
    /// from the picture before or from its neighbours. 0 without a picture
    /// before.
    pub(super) inter: f32,
    /// The same from its neighbours alone.
    pub(super) intra: f32,
}

pub(super) type Block4 = [[u8; SIDE]; SIDE];

/// The means of four blocks of sixteen samples next to each other.
///
/// Never inlined, so that the compiler reliably makes vector instructions of
/// it.
#[inline(never)]
fn quarter_size([a, b, c, d]: [&[u8; 16]; 4]) -> [u8; 4] {
    // Neighbours are read as one 16-bit number and added within it.
    let pair = |row: &[u8; 16], i: usize| {
        let both = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
        (both & 0xff) + (both >> 8)
    };
    let mut pairs = [0u16; 8];
    for (i, sum) in pairs.iter_mut().enumerate() {
        *sum = pair(a, i) + pair(b, i) + pair(c, i) + pair(d, i);
    }
    std::array::from_fn(|i| ((pairs[2 * i] + pairs[2 * i + 1] + 8) >> 4) as u8)
}

impl Small {
    /// The part of it that row `y` of macroblocks makes. The picture's sizes
    /// are whole macroblocks.
    pub(super) fn row(picture: &Picture, y: usize) -> SmallRow {
        let chroma = picture.chroma.each_ref().map(|plane| Self::chroma_row(plane, y));
        (Self::luma_row(&picture.luma, y), chroma)
    }

    fn chroma_row(plane: &Plane, y: usize) -> Vec<u8> {
        let mut samples = Vec::with_capacity(plane.width / 2);
        for y in [y * 8, y * 8 + 4] {
            let mut sums = vec![0u16; plane.width / 4];
            for row in y..y + 4 {
                for (sum, four) in sums.iter_mut().zip(plane.row(row).as_chunks::<4>().0) {
                    *sum += four.iter().map(|&sample| u16::from(sample)).sum::<u16>();
                }
            }
            samples.extend(sums.into_iter().map(|sum| ((sum + 8) >> 4) as u8));
        }
        samples
    }

    fn luma_row(plane: &Plane, y: usize) -> Vec<u8> {
        let mut samples = Vec::with_capacity(plane.width);
        for y in y * SIDE..(y + 1) * SIDE {
            let rows: [&[u8]; 4] = std::array::from_fn(|r| plane.row(y * 4 + r));
            let [a, b, c, d] = rows.map(|row| row.as_chunks::<16>().0);
            for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
                samples.extend_from_slice(&quarter_size([a, b, c, d]));
            }
        }
        samples
    }

    /// Puts it together from the rows of a picture `width` samples wide.
    pub(super) fn new<'a>(rows: impl Iterator<Item = &'a SmallRow>, width: usize) -> Self {
        let width = width / 4;
        let mut small = Small { luma: Vec::new(), chroma: Default::default(), width, height: 0 };
        for (luma, chroma) in rows {
            small.luma.extend_from_slice(luma);
            for (all, row) in small.chroma.iter_mut().zip(chroma) {
                all.extend_from_slice(row);
            }
            small.height += SIDE;
        }
        small
    }

    /// The same picture with other luma, and without chroma.
    pub(super) fn with_luma(&self, luma: Vec<u8>) -> Self {
        Small { luma, chroma: Default::default(), ..*self }
    }

    /// How many samples of luma it has.
    pub(super) fn samples(&self) -> usize {
        self.luma.len()
    }

    /// The width and height of its luma.
    pub(super) fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub(super) fn block(&self, x: usize, y: usize) -> Block4 {
        block(&self.luma[y * self.width..], self.width, x)
    }

    /// The block at (`x`, `y`) moved by `mv`, if it lies in the picture.
    fn moved(&self, (x, y): (usize, usize), mv: (i32, i32)) -> Option<Block4> {
        let x = usize::try_from(x as i32 + mv.0).ok().filter(|x| x + SIDE <= self.width)?;
        let y = usize::try_from(y as i32 + mv.1).ok().filter(|y| y + SIDE <= self.height)?;
        Some(self.block(x, y))
    }

    /// The same with `mv` in quarters of a small sample, which lie on straight
    /// lines between the samples.
    pub(super) fn shifted(&self, (x, y): (usize, usize), mv: (i32, i32)) -> Option<Block4> {
        let part = (mv.0 & 3, mv.1 & 3);
        if part == (0, 0) {
            return self.moved((x, y), (mv.0 >> 2, mv.1 >> 2));
        }
        // How much of the next column and row there is, and whether any.
        let ([across, down], next) = ([part.0 as u16, part.1 as u16], (usize::from(part.0 > 0), usize::from(part.1 > 0)));
        let x = usize::try_from(x as i32 + (mv.0 >> 2)).ok().filter(|x| x + SIDE + next.0 <= self.width)?;
        let y = usize::try_from(y as i32 + (mv.1 >> 2)).ok().filter(|y| y + SIDE + next.1 <= self.height)?;
        let near = block(&self.luma[y * self.width..], self.width, x);
        let right = block(&self.luma[y * self.width..], self.width, x + next.0);
        let below = block(&self.luma[(y + next.1) * self.width..], self.width, x);
        let beyond = block(&self.luma[(y + next.1) * self.width..], self.width, x + next.0);
        let mut out = [[0; SIDE]; SIDE];
        let weights = [(4 - across) * (4 - down), across * (4 - down), (4 - across) * down, across * down];
        for (i, out) in out.as_flattened_mut().iter_mut().enumerate() {
            let samples = [&near, &right, &below, &beyond].map(|block| u16::from(block.as_flattened()[i]));
            let sum: u16 = samples.iter().zip(weights).map(|(sample, weight)| sample * weight).sum();
            *out = ((sum + 8) >> 4) as u8;
        }
        Some(out)
    }
}

/// The block at column `x` of samples in rows of `width`.
fn block(samples: &[u8], width: usize, x: usize) -> Block4 {
    std::array::from_fn(|r| *samples[r * width + x..].first_chunk().expect("inside the picture"))
}

/// Differences to the best prediction, added up over a part of a picture.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Sums {
    /// From the picture before, from the neighbours, and the smaller of the
    /// two for each block.
    inter: u32,
    intra: u32,
    least: u32,
}

impl Sums {
    /// Row `y` of macroblocks. `row` holds its small samples, `above` those of
    /// the row above it.
    pub(super) fn of_row(row: &[u8], above: Option<&[u8]>, y: usize, before: Option<&Small>) -> Self {
        let width = row.len() / SIDE;
        let above = above.map(|above| &above[(SIDE - 1) * width..]);
        let (mut sums, mut mv) = (Sums::default(), (0, 0));
        let mut left = None;
        for x in (0..width).step_by(SIDE) {
            let block = block(row, width, x);
            let above = above.map(|above| *above[x..].first_chunk().expect("inside the picture"));
            let alone = intra_difference(&block, left, above);
            left = Some(block.map(|row| row[SIDE - 1]));
            sums.intra += alone;
            if let Some(before) = before {
                let difference;
                (difference, mv) = search(&block, before, (x, y * SIDE), mv);
                sums.inter += difference;
                sums.least += difference.min(alone);
            }
        }
        sums
    }

    /// A whole picture against another one.
    pub(super) fn between(now: &Small, before: &Small) -> Self {
        let rows: Vec<_> = now.luma.chunks(now.width * SIDE).collect();
        let mut sums = Sums::default();
        for (y, row) in rows.iter().enumerate() {
            sums.add(Sums::of_row(row, y.checked_sub(1).map(|y| rows[y]), y, Some(before)));
        }
        sums
    }

    /// Whether what is left with these is less than such a part of what is
    /// left with others.
    pub(super) fn pays_against(&self, other: Sums, part: f64) -> bool {
        f64::from(self.least) < f64::from(other.least) * part
    }

    pub(super) fn add(&mut self, other: Sums) {
        self.inter += other.inter;
        self.intra += other.intra;
        self.least += other.least;
    }
}

impl Change {
    /// What the sums over a picture of so many small samples say.
    /// `has_before` is whether there is a picture before.
    pub(super) fn new(sums: Sums, samples: usize, has_before: bool) -> Self {
        let Sums { inter, intra, least } = sums;
        // Predicting from the block's own neighbours working better means
        // that the pictures have little to do with each other.
        let is_cut = has_before && inter > intra && inter as usize > LEAST_CHANGE * samples;
        let mean = |sum: u32| sum as f32 / samples as f32;
        Change { is_cut, inter: mean(least), intra: mean(intra) }
    }
}

/// The least difference to a prediction from the column to the left, the row
/// above, or the mean of the block.
fn intra_difference(block: &Block4, left: Option<[u8; SIDE]>, above: Option<[u8; SIDE]>) -> u32 {
    let sum: u32 = block.as_flattened().iter().map(|&s| u32::from(s)).sum();
    let mut least = difference(block, &[[((sum + 8) / 16) as u8; SIDE]; SIDE]);
    if let Some(above) = above {
        least = least.min(difference(block, &[above; SIDE]));
    }
    if let Some(left) = left {
        least = least.min(difference(block, &left.map(|sample| [sample; SIDE])));
    }
    least
}

pub(super) fn difference(a: &Block4, b: &Block4) -> u32 {
    a.as_flattened().iter().zip(b.as_flattened()).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum()
}

/// Walks from the better of no motion and `start` to where the block fits
/// best in `before`.
fn search(block: &Block4, before: &Small, at: (usize, usize), start: (i32, i32)) -> (u32, (i32, i32)) {
    let cost = |mv| before.moved(at, mv).map_or(u32::MAX, |moved| difference(block, &moved));
    let mut best = (cost((0, 0)), (0, 0));
    if start != (0, 0) {
        best = best.min((cost(start), start));
    }
    for _ in 0..STEPS {
        let (x, y) = best.1;
        let around = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
        let next = around.into_iter().map(|mv| (cost(mv), mv)).min().expect("four places");
        if next.0 >= best.0 {
            break;
        }
        best = next;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(sample: impl Fn(i32, i32) -> i32) -> Small {
        let mut picture = Picture::new(10, 6);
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
            Change::new(Sums::between(self, before.unwrap_or(self)), self.samples(), before.is_some())
        }
    }

    fn waves(x: i32, y: i32) -> i32 {
        let wave = |v: i32, length: f64| (f64::from(v) / length).sin() * 50.0;
        128 + (wave(x, 9.0) + wave(y, 13.0)) as i32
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
        let mut picture = Picture::new(1, 1);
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
