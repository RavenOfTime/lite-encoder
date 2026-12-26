//! Intra_8x8 prediction, spec 8.3.2: the nine directions of Intra_4x4 over
//! larger blocks, from neighbours that are smoothed first.

use super::cost::WideRows;
use super::intra::MODES_4X4;
use super::planes::Plane;

/// An 8x8 block of samples in raster order.
pub(super) type Samples8x8 = [u8; 64];

/// The mode without a direction.
const DC: u8 = 2;

/// Places in the line of neighbours: the left column from the bottom up ends
/// at 12, then come the corner and the top row up to 29. Below and behind,
/// the last samples repeat.
const CORNER: usize = 13;
const LINE: usize = 32;

/// The neighbours of one block, smoothed as spec 8.3.2.2.1 says, and what the
/// directions make of them.
pub(super) struct Predictions8x8 {
    line: [u8; LINE],
    /// Means of each place and the next one, and of each place with both of
    /// its neighbours, counting twice.
    between: [u8; LINE],
    around: [u8; LINE],
    mean: u8,
    /// Bit `m` is set when mode `m` has the neighbours it needs.
    pub(super) allowed: u16,
}

/// Three samples with weights 1 2 1.
#[inline(always)]
fn smooth(a: u8, b: u8, c: u8) -> u8 {
    ((u16::from(a) + 2 * u16::from(b) + u16::from(c) + 2) >> 2) as u8
}

impl Predictions8x8 {
    /// Reads the neighbours of the block at (`x`, `y`). `right` says whether
    /// the eight samples above and to its right are already coded.
    pub(super) fn read(plane: &Plane, x: usize, y: usize, right: bool) -> Self {
        let at = plane.offset(x as i32, y as i32);
        let top = (y > 0).then(|| {
            let mut top: [u8; 16] =
                *plane.samples[at - plane.stride..].first_chunk().expect("a row above");
            if !right {
                // Spec 8.3.2.2: the last sample above stands in for them.
                let last = top[7];
                top[8..].fill(last);
            }
            top
        });
        let left = (x > 0).then(|| std::array::from_fn(|r| plane.samples[at + r * plane.stride - 1]));
        Self::new(top, left, plane.samples[at - plane.stride - 1])
    }

    fn new(top: Option<[u8; 16]>, left: Option<[u8; 8]>, corner: u8) -> Self {
        // Neighbours that do not exist leave zeros, which only modes that are
        // not allowed read.
        let mut line = [0u8; LINE];
        if let Some(top) = top {
            // A missing corner is as if the first sample stood there.
            let before = if left.is_some() { corner } else { top[0] };
            line[CORNER + 1] = smooth(before, top[0], top[1]);
            for i in 1..15 {
                line[CORNER + 1 + i] = smooth(top[i - 1], top[i], top[i + 1]);
            }
            line[CORNER + 16..].fill(smooth(top[14], top[15], top[15]));
        }
        if let Some(left) = left {
            let before = if top.is_some() { corner } else { left[0] };
            line[CORNER - 1] = smooth(before, left[0], left[1]);
            for i in 1..7 {
                line[CORNER - 1 - i] = smooth(left[i - 1], left[i], left[i + 1]);
            }
            line[..=CORNER - 8].fill(smooth(left[6], left[7], left[7]));
        }
        if let (Some(top), Some(left)) = (top, left) {
            line[CORNER] = smooth(left[0], corner, top[0]);
        }

        let (mut between, mut around) = ([0; LINE], [0; LINE]);
        for i in 1..LINE - 1 {
            between[i] = (u16::from(line[i]) + u16::from(line[i + 1])).div_ceil(2) as u8;
            around[i] = smooth(line[i - 1], line[i], line[i + 1]);
        }
        let sum = |samples: &[u8]| samples.iter().map(|&s| u16::from(s)).sum::<u16>();
        let (above, beside) = (&line[CORNER + 1..CORNER + 9], &line[CORNER - 8..CORNER]);
        let mean = match (top.is_some(), left.is_some()) {
            (true, true) => (sum(above) + sum(beside) + 8) >> 4,
            (true, false) => (sum(above) + 4) >> 3,
            (false, true) => (sum(beside) + 4) >> 3,
            (false, false) => 128,
        } as u8;
        let allowed = match (top.is_some(), left.is_some()) {
            (true, true) => 0b1_1111_1111,
            (true, false) => 0b0_1000_1101,
            (false, true) => 0b1_0000_0110,
            (false, false) => 0b0_0000_0100,
        };
        Predictions8x8 { line, between, around, mean, allowed }
    }

    /// The predictions of all allowed modes side by side.
    pub(super) fn all(&self) -> WideRows {
        let mut all = [[[[0; 4]; 16]; 2]; 8];
        for mode in (0..MODES_4X4).filter(|&mode| self.allowed >> mode & 1 == 1) {
            let mut samples = [0; 64];
            self.predict(mode as u8, &mut samples);
            for (all, row) in all.iter_mut().zip(samples.as_chunks::<8>().0) {
                let halves = row.as_chunks::<4>().0;
                (all[0][mode], all[1][mode]) = (halves[0], halves[1]);
            }
        }
        all
    }

    /// Fills `out` with the prediction of an allowed mode, spec 8.3.2.2.2 to
    /// 8.3.2.2.10.
    #[inline]
    pub(super) fn predict(&self, mode: u8, out: &mut Samples8x8) {
        let rows = out.as_chunks_mut::<8>().0;
        let eight = |values: &[u8], from: usize| -> [u8; 8] {
            *values[from..].first_chunk().expect("the line is long enough")
        };
        match mode {
            0 => rows.fill(eight(&self.line, CORNER + 1)),
            1 => (0..8).for_each(|y| rows[y] = [self.line[CORNER - 1 - y]; 8]),
            DC => rows.fill([self.mean; 8]),
            // Down to the left and down to the right: the smoothed line moves
            // by one sample per row.
            3 => (0..8).for_each(|y| rows[y] = eight(&self.around, CORNER + 2 + y)),
            4 => (0..8).for_each(|y| rows[y] = eight(&self.around, CORNER - y)),
            // Steeply down to the right: every second row moves by one, and
            // what comes in at the left is from the column there.
            5 => {
                rows[0] = eight(&self.between, CORNER);
                rows[1] = eight(&self.around, CORNER);
                for y in 2..8 {
                    let above = rows[y - 2];
                    rows[y][1..].copy_from_slice(&above[..7]);
                    rows[y][0] = self.around[CORNER + 1 - y];
                }
            }
            // The same turned on its side: every row moves by two along a line
            // that takes turns between both means.
            6 => {
                let mut turns = [0; 22];
                for m in 0..8 {
                    turns[2 * m] = self.between[CORNER - 8 + m];
                    turns[2 * m + 1] = self.around[CORNER - 7 + m];
                }
                turns[16..].copy_from_slice(&self.around[CORNER + 1..CORNER + 7]);
                (0..8).for_each(|y| rows[y] = eight(&turns, 14 - 2 * y));
            }
            // Steeply down to the left.
            7 => {
                for (y, row) in rows.iter_mut().enumerate() {
                    *row = match y % 2 {
                        0 => eight(&self.between, CORNER + 1 + y / 2),
                        _ => eight(&self.around, CORNER + 2 + y / 2),
                    };
                }
            }
            // Up to the right, from the left column alone.
            _ => {
                let mut turns = [0; 22];
                for k in 0..11 {
                    turns[2 * k] = self.between[CORNER - 2 - k];
                    turns[2 * k + 1] = self.around[CORNER - 2 - k];
                }
                (0..8).for_each(|y| rows[y] = eight(&turns, 2 * y));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::intra::{predict_8x8, IntraNxNMode, Neighbours};

    struct Random(u32);
    impl Random {
        fn sample(&mut self) -> u8 {
            self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (self.0 >> 16) as u8
        }
    }

    /// With every combination of neighbours that exist, at the places where a
    /// picture has them.
    #[test]
    fn all_8x8_modes_equal_the_decoders() {
        let mut random = Random(3);
        for round in 0..400 {
            let mut plane = Plane::new(32, 32, 32);
            let (x, y) = (8 * (round & 1), 8 * (round >> 1 & 1));
            let right = round & 4 != 0;
            // What lies outside the picture must not matter.
            plane.samples.iter_mut().for_each(|sample| *sample = random.sample());
            let ours = Predictions8x8::read(&plane, x, y, right);
            let at = |x: usize, y: usize| plane.samples[plane.offset(x as i32, y as i32)];
            let top: Vec<u8> = (0..if y == 0 { 0 } else if right { 16 } else { 8 })
                .map(|i| at(x + i, y - 1))
                .collect();
            let left: Vec<u8> = (0..if x == 0 { 0 } else { 8 }).map(|i| at(x - 1, y + i)).collect();
            let neighbours = Neighbours {
                top: (y > 0).then_some(&top),
                left: (x > 0).then_some(&left),
                top_left: (x > 0 && y > 0).then(|| at(x - 1, y - 1)),
            };
            for mode in 0..9 {
                let mut theirs = [0; 64];
                let id = IntraNxNMode::from_id(mode).expect("nine modes");
                let possible = predict_8x8(id, &neighbours, &mut theirs);
                assert_eq!(ours.allowed >> mode & 1 == 1, possible, "mode {mode} round {round}");
                if possible {
                    let mut samples = [0; 64];
                    ours.predict(mode, &mut samples);
                    assert_eq!(samples, theirs, "mode {mode} round {round}");
                }
            }
        }
    }
}
