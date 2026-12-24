//! Finding scene cuts on a small copy of the picture.
//!
//! After a cut nothing in the picture before helps, so an IDR picture costs
//! no more than a P picture would, and gives a place to start playing from.

use super::planes::Plane;

/// Luma at a quarter of the size both ways, each sample the mean of sixteen.
/// Noise mostly averages out, and a macroblock becomes a 4x4 block.
#[derive(Debug, Clone)]
pub(super) struct Small {
    samples: Vec<u8>,
    width: usize,
    height: usize,
}

/// Side of a block in small samples.
const SIDE: usize = 4;

/// Steps a block's search may take.
const STEPS: usize = 12;

/// A mean difference below this many levels is never a cut: it is noise, or
/// a slow change of brightness.
const LEAST_CHANGE: u32 = 3;

type Block4 = [[u8; SIDE]; SIDE];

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
    /// The plane's sizes are whole macroblocks.
    pub(super) fn new(plane: &Plane) -> Self {
        let (width, height) = (plane.width / 4, plane.height / 4);
        let mut samples = Vec::with_capacity(width * height);
        for y in 0..height {
            let rows: [&[u8]; 4] = std::array::from_fn(|r| plane.row(y * 4 + r));
            let [a, b, c, d] = rows.map(|row| row.as_chunks::<16>().0);
            for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
                samples.extend_from_slice(&quarter_size([a, b, c, d]));
            }
        }
        Small { samples, width, height }
    }

    fn block(&self, x: usize, y: usize) -> Block4 {
        std::array::from_fn(|r| {
            *self.samples[(y + r) * self.width + x..].first_chunk().expect("inside the picture")
        })
    }

    /// The block at (`x`, `y`) moved by `mv`, if it lies in the picture.
    fn moved(&self, (x, y): (usize, usize), mv: (i32, i32)) -> Option<Block4> {
        let x = usize::try_from(x as i32 + mv.0).ok().filter(|x| x + SIDE <= self.width)?;
        let y = usize::try_from(y as i32 + mv.1).ok().filter(|y| y + SIDE <= self.height)?;
        Some(self.block(x, y))
    }

    /// Whether this picture has so little to do with `before` that predicting
    /// it from its own neighbouring samples works better.
    pub(super) fn is_cut_from(&self, before: &Small) -> bool {
        let (mut inter, mut intra) = (0u32, 0u32);
        for y in (0..self.height).step_by(SIDE) {
            let mut left = (0, 0);
            for x in (0..self.width).step_by(SIDE) {
                let block = self.block(x, y);
                let (difference, mv) = search(&block, before, (x, y), left);
                left = mv;
                inter += difference;
                intra += self.intra_difference(&block, x, y);
            }
        }
        let samples = (self.width * self.height) as u32;
        inter > intra && inter > LEAST_CHANGE * samples
    }

    /// The least difference to a prediction from the row above, the column to
    /// the left, or the mean of the block.
    fn intra_difference(&self, block: &Block4, x: usize, y: usize) -> u32 {
        let sum: u32 = block.as_flattened().iter().map(|&s| u32::from(s)).sum();
        let mut least = difference(block, &[[((sum + 8) / 16) as u8; SIDE]; SIDE]);
        if y > 0 {
            least = least.min(difference(block, &[self.block(x, y - SIDE)[SIDE - 1]; SIDE]));
        }
        if x > 0 {
            let before = self.block(x - SIDE, y);
            least = least.min(difference(block, &before.map(|row| [row[SIDE - 1]; SIDE])));
        }
        least
    }
}

fn difference(a: &Block4, b: &Block4) -> u32 {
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
        let mut plane = Plane::new(160, 96, 0);
        for y in 0..96 {
            for x in 0..160 {
                plane.samples[y * 160 + x] = sample(x as i32, y as i32).clamp(0, 255) as u8;
            }
        }
        Small::new(&plane)
    }

    fn waves(x: i32, y: i32) -> i32 {
        let wave = |v: i32, length: f64| (f64::from(v) / length).sin() * 50.0;
        128 + (wave(x, 9.0) + wave(y, 13.0)) as i32
    }

    #[test]
    fn motion_noise_and_fades_are_no_cuts() {
        let first = picture(waves);
        assert!(!first.is_cut_from(&first));
        assert!(!picture(|x, y| waves(x + 13, y - 6)).is_cut_from(&first));
        assert!(!picture(|x, y| waves(x, y) + (x * 7919 + y * 104_729) % 13 - 6).is_cut_from(&first));
        assert!(!picture(|x, y| waves(x, y) + 2).is_cut_from(&first));
        let grey = picture(|_, _| 100);
        assert!(!picture(|_, _| 102).is_cut_from(&grey));
    }

    #[test]
    fn another_scene_is_a_cut() {
        let first = picture(waves);
        let boxes = |x: i32, y: i32| if (x / 20 + y / 12) % 2 == 0 { 30 } else { 90 };
        assert!(picture(boxes).is_cut_from(&first));
        assert!(picture(|_, _| 40).is_cut_from(&first));
    }

    #[test]
    fn small_samples_are_means() {
        let mut plane = Plane::new(16, 16, 0);
        plane.samples[4..8].fill(255);
        plane.samples[16..20].fill(8);
        let small = Small::new(&plane);
        assert_eq!((small.width, small.height), (4, 4));
        assert_eq!(small.samples[..3], [2, 64, 0]);
    }
}
