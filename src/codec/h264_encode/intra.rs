//! Intra prediction, spec 8.3, arranged for trying every mode.
//!
//! The decoder's `h264::intra` predicts one block with one given mode. An
//! encoder wants all of them for the same neighbours, so this computes what
//! the modes share once. The tests compare every mode with the decoder's.

use super::planes::Plane;

/// Mode numbers of Intra_4x4 prediction, spec table 8-2.
pub(super) const DC_4X4: u8 = 2;

/// Mode numbers of Intra_16x16 prediction, spec table 8-4.
const VERTICAL: u8 = 0;
const HORIZONTAL: u8 = 1;
const DC: u8 = 2;

/// The reconstructed samples around a square block of `N` samples, or `None`
/// where there is no macroblock.
#[derive(Debug, Clone, Copy)]
pub(super) struct Edges<const N: usize> {
    pub(super) top: Option<[u8; N]>,
    pub(super) left: Option<[u8; N]>,
    /// Only meaningful when both of the others exist.
    pub(super) corner: u8,
}

impl<const N: usize> Edges<N> {
    /// Reads the samples around the block at column `x` and row `y`. The
    /// block is a whole macroblock, so only the picture's edge can be missing.
    pub(super) fn read(plane: &Plane, x: usize, y: usize) -> Self {
        let at = plane.offset(x as i32, y as i32);
        let (samples, stride) = (&plane.samples, plane.stride);
        Edges {
            top: (y > 0).then(|| *samples[at - stride..].first_chunk().expect("a row above")),
            left: (x > 0).then(|| std::array::from_fn(|r| samples[at + r * stride - 1])),
            corner: samples[at - stride - 1],
        }
    }

    /// The sum of a row or column of samples.
    fn sum(samples: &[u8]) -> u32 {
        samples.iter().map(|&s| u32::from(s)).sum()
    }

    /// Fills `out` with the plane that fits the edges, spec 8.3.3.4 and
    /// 8.3.4.4. `slope` is the factor for this block size.
    fn plane(&self, slope: i32, out: &mut [u8]) {
        let (Some(top), Some(left)) = (self.top, self.left) else {
            unreachable!("the plane mode needs all neighbours")
        };
        let half = N / 2;
        // How the samples right of the middle differ from those as far left.
        let gradient = |edge: &[u8; N]| -> i32 {
            let far = |i: usize| if i < half - 1 { edge[half - 2 - i] } else { self.corner };
            (0..half).map(|i| (i as i32 + 1) * (i32::from(edge[half + i]) - i32::from(far(i)))).sum()
        };
        let b = (slope * gradient(&top) + 32) >> 6;
        let c = (slope * gradient(&left) + 32) >> 6;
        let middle = half as i32 - 1;
        let start = 16 * (i32::from(left[N - 1]) + i32::from(top[N - 1])) + 16 - middle * (b + c);
        for (y, row) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            let first = (start + y as i32 * c) as i16;
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = ((first + x as i16 * b as i16) >> 5).clamp(0, 255) as u8;
            }
        }
    }
}

impl Edges<16> {
    /// Whether a mode's neighbours exist.
    pub(super) fn allows(&self, mode: u8) -> bool {
        match mode {
            VERTICAL => self.top.is_some(),
            HORIZONTAL => self.left.is_some(),
            DC => true,
            _ => self.top.is_some() && self.left.is_some(),
        }
    }

    /// Intra_16x16 prediction, spec 8.3.3.
    pub(super) fn predict(&self, mode: u8, out: &mut [u8; 256]) {
        let rows = out.as_chunks_mut::<16>().0;
        match (mode, self.top, self.left) {
            (VERTICAL, Some(top), _) => rows.fill(top),
            (HORIZONTAL, _, Some(left)) => {
                for (row, sample) in rows.iter_mut().zip(left) {
                    *row = [sample; 16];
                }
            }
            (DC, top, left) => {
                let value = match (top, left) {
                    (Some(top), Some(left)) => (Self::sum(&top) + Self::sum(&left) + 16) >> 5,
                    (Some(edge), None) | (None, Some(edge)) => (Self::sum(&edge) + 8) >> 4,
                    (None, None) => 128,
                };
                out.fill(value as u8);
            }
            _ => self.plane(5, out),
        }
    }
}

/// Mode numbers of chroma prediction, spec table 8-5. They are not those of
/// luma.
const CHROMA_DC: u8 = 0;
const CHROMA_HORIZONTAL: u8 = 1;
const CHROMA_VERTICAL: u8 = 2;

impl Edges<8> {
    /// Whether a mode's neighbours exist.
    pub(super) fn allows(&self, mode: u8) -> bool {
        match mode {
            CHROMA_DC => true,
            CHROMA_HORIZONTAL => self.left.is_some(),
            CHROMA_VERTICAL => self.top.is_some(),
            _ => self.top.is_some() && self.left.is_some(),
        }
    }

    /// Chroma prediction of one component, spec 8.3.4.
    pub(super) fn predict(&self, mode: u8, out: &mut [u8; 64]) {
        let rows = out.as_chunks_mut::<8>().0;
        match (mode, self.top, self.left) {
            (CHROMA_DC, top, left) => {
                for (blk, (x, y)) in [(0, 0), (4, 0), (0, 4), (4, 4)].into_iter().enumerate() {
                    let above = top.map(|top| Self::sum(&top[x..x + 4]));
                    let beside = left.map(|left| Self::sum(&left[y..y + 4]));
                    // The two blocks off the diagonal touch only one edge of
                    // the macroblock and prefer that one.
                    let value = match (blk, above, beside) {
                        (1, Some(sum), _) | (2, _, Some(sum)) => (sum + 2) >> 2,
                        (_, Some(above), Some(beside)) => (above + beside + 4) >> 3,
                        (_, Some(sum), None) | (_, None, Some(sum)) => (sum + 2) >> 2,
                        (_, None, None) => 128,
                    };
                    for row in &mut rows[y..y + 4] {
                        row[x..x + 4].fill(value as u8);
                    }
                }
            }
            (CHROMA_HORIZONTAL, _, Some(left)) => {
                for (row, sample) in rows.iter_mut().zip(left) {
                    *row = [sample; 8];
                }
            }
            (CHROMA_VERTICAL, Some(top), _) => rows.fill(top),
            _ => self.plane(34, out),
        }
    }
}

/// How many Intra_4x4 modes there are.
pub(super) const MODES_4X4: usize = 9;

/// All nine Intra_4x4 predictions of one block, spec 8.3.1.2.
///
/// The samples from the bottom of the left column over the corner to the end
/// of the top row form one line, and every directional mode reads that line
/// smoothed: with weights 1 1 between two samples, or 1 2 1 around one. Most
/// rows of a prediction are four such values in a row.
pub(super) struct Predictions4x4 {
    /// `[row][mode]`. There is room for sixteen modes, which fills whole
    /// registers.
    pub(super) rows: [[[u8; 4]; 16]; 4],
    /// Bit `m` is set when mode `m` has the neighbours it needs.
    pub(super) allowed: u16,
}

/// Places in the line: the left column from the bottom up at 1 to 4, the
/// corner, and the top row at 6 to 13. Both ends repeat once.
const LEFT: usize = 4;
const CORNER: usize = 5;
const TOP: usize = 6;

/// Four samples as one number, the first one in the lowest bits.
#[inline(always)]
fn four(line: &[u8; 16], at: usize) -> u32 {
    u32::from_le_bytes([line[at], line[at + 1], line[at + 2], line[at + 3]])
}

/// Puts the samples of `b` between those of `a`.
#[inline(always)]
fn in_turn(a: u32, b: u32) -> u64 {
    let spread = |four: u32| {
        let two = (u64::from(four) | u64::from(four) << 16) & 0x0000_ffff_0000_ffff;
        (two | two << 8) & 0x00ff_00ff_00ff_00ff
    };
    spread(a) | spread(b) << 8
}

impl Predictions4x4 {
    /// `top` holds eight samples when it exists; where the four to the right
    /// are not available, the caller repeats the last of the first four, as
    /// spec 8.3.1.2 says.
    pub(super) fn new(top: Option<[u8; 8]>, left: Option<[u8; 4]>, corner: u8) -> Self {
        // Neighbours that do not exist leave zeros, which only modes that are
        // not allowed read.
        let above = top.unwrap_or_default();
        let beside = left.unwrap_or_default();
        // The line, put together as a number: written in parts and read back
        // whole it would make the processor wait.
        let upwards = u32::from_le_bytes(beside).swap_bytes();
        let line = u128::from(beside[3])
            | u128::from(upwards) << 8
            | u128::from(corner) << (8 * CORNER)
            | u128::from(u64::from_le_bytes(above)) << (8 * TOP)
            | u128::from(above[7]) << (8 * (TOP + 8));
        let before = (line << 8 | u128::from(beside[3])).to_le_bytes();
        let after = (line >> 8).to_le_bytes();
        let line = line.to_le_bytes();
        // Between each sample and the next one, and around each sample.
        let (mut between, mut around) = ([0; 16], [0; 16]);
        for i in 0..16 {
            let (a, b, c) = (u16::from(before[i]), u16::from(line[i]), u16::from(after[i]));
            between[i] = ((b + c + 1) >> 1) as u8;
            around[i] = ((a + 2 * b + c + 2) >> 2) as u8;
        }
        let sum = |samples: &[u8]| samples.iter().map(|&s| u32::from(s)).sum::<u32>();
        let mean = match (top, left) {
            (Some(_), Some(_)) => (sum(&above[..4]) + sum(&beside) + 4) >> 3,
            (Some(_), None) => (sum(&above[..4]) + 2) >> 2,
            (None, Some(_)) => (sum(&beside) + 2) >> 2,
            (None, None) => 128,
        };

        // The formulas in spec 8.3.1.2.1 to 8.3.1.2.9, by rows.
        const EACH: u32 = 0x0101_0101;
        let vertical = four(&line, TOP);
        // Modes 6 and 8 take their values from the left column, one between
        // two samples and one around a sample in turn, down and up.
        let down = in_turn(four(&between, LEFT - 3), four(&around, CORNER - 3));
        let up = in_turn(four(&between, LEFT - 4).swap_bytes(), four(&around, LEFT - 4).swap_bytes());
        let lowest = u32::from(beside[3]) * EACH;
        let by_mode: [[u32; 4]; MODES_4X4] = [
            [vertical; 4],
            beside.map(|sample| u32::from(sample) * EACH),
            [mean * EACH; 4],
            [0, 1, 2, 3].map(|y| four(&around, TOP + 1 + y)),
            [0, 1, 2, 3].map(|y| four(&around, CORNER - y)),
            [
                four(&between, CORNER),
                four(&around, CORNER),
                four(&between, CORNER) << 8 | u32::from(around[CORNER - 1]),
                four(&around, CORNER) << 8 | u32::from(around[CORNER - 2]),
            ],
            [
                four(&around, CORNER) << 8 | u32::from(between[LEFT]),
                (down >> 32) as u32,
                (down >> 16) as u32,
                down as u32,
            ],
            [four(&between, TOP), four(&around, TOP + 1), four(&between, TOP + 1), four(&around, TOP + 2)],
            [
                up as u32,
                (up >> 16) as u32,
                (up >> 32) as u32 & 0xffff | lowest << 16,
                lowest,
            ],
        ];
        let mut rows = [[[0; 4]; 16]; 4];
        for (mode, words) in by_mode.iter().enumerate() {
            for (row, word) in rows.iter_mut().zip(words) {
                row[mode] = word.to_le_bytes();
            }
        }
        let allowed = match (top, left) {
            (Some(_), Some(_)) => 0b1_1111_1111,
            (Some(_), None) => 0b0_1000_1101,
            (None, Some(_)) => 0b1_0000_0110,
            (None, None) => 0b0_0000_0100,
        };
        Predictions4x4 { rows, allowed }
    }

    /// Row `y` of the prediction in one mode, as one number.
    #[inline(always)]
    pub(super) fn row(&self, mode: usize, y: usize) -> u32 {
        u32::from_le_bytes(self.rows[y][mode])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::intra::{
        predict_16x16, predict_4x4, predict_chroma_8x8, Intra16x16Mode, IntraChromaMode,
        IntraNxNMode, Neighbours,
    };

    struct Random(u32);
    impl Random {
        fn sample(&mut self) -> u8 {
            self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (self.0 >> 16) as u8
        }
        fn samples<const N: usize>(&mut self) -> [u8; N] {
            std::array::from_fn(|_| self.sample())
        }
    }

    #[test]
    fn all_4x4_modes_equal_the_decoders() {
        let mut random = Random(1);
        for round in 0..400 {
            let (has_top, has_left, has_right) = (round & 1 != 0, round & 2 != 0, round & 4 != 0);
            let mut top: [u8; 8] = random.samples();
            if !has_right {
                let last = top[3];
                top[4..].fill(last);
            }
            let (left, corner): ([u8; 4], u8) = (random.samples(), random.sample());
            let ours = Predictions4x4::new(has_top.then_some(top), has_left.then_some(left), corner);
            let neighbours = Neighbours {
                top: has_top.then_some(&top[..if has_right { 8 } else { 4 }]),
                left: has_left.then_some(&left),
                top_left: (has_top && has_left).then_some(corner),
            };
            for mode in 0..9 {
                let mut theirs = [0; 16];
                let possible = predict_4x4(IntraNxNMode::from_id(mode).unwrap(), &neighbours, &mut theirs);
                assert_eq!(ours.allowed >> mode & 1 == 1, possible, "mode {mode} round {round}");
                if possible {
                    let ours: [u8; 16] = std::array::from_fn(|p| ours.rows[p / 4][usize::from(mode)][p % 4]);
                    assert_eq!(ours, theirs, "mode {mode} round {round}");
                }
            }
        }
    }

    #[test]
    fn all_whole_block_modes_equal_the_decoders() {
        let mut random = Random(2);
        for round in 0..400 {
            let edges = Edges::<16> {
                top: (round & 1 != 0).then(|| random.samples()),
                left: (round & 2 != 0).then(|| random.samples()),
                corner: random.sample(),
            };
            let neighbours = Neighbours {
                top: edges.top.as_ref().map(|t| &t[..]),
                left: edges.left.as_ref().map(|l| &l[..]),
                top_left: (round & 3 == 3).then_some(edges.corner),
            };
            use Intra16x16Mode as M;
            for (id, mode) in [M::Vertical, M::Horizontal, M::Dc, M::Plane].into_iter().enumerate() {
                let mut theirs = [0; 256];
                let possible = predict_16x16(mode, &neighbours, &mut theirs);
                assert_eq!(edges.allows(id as u8), possible, "{mode:?}");
                if possible {
                    let mut ours = [0; 256];
                    edges.predict(id as u8, &mut ours);
                    assert_eq!(ours, theirs, "{mode:?}");
                }
            }

            let edges = Edges::<8> {
                top: edges.top.map(|t| *t.first_chunk().unwrap()),
                left: edges.left.map(|l| *l.first_chunk().unwrap()),
                corner: edges.corner,
            };
            let neighbours = Neighbours {
                top: edges.top.as_ref().map(|t| &t[..]),
                left: edges.left.as_ref().map(|l| &l[..]),
                top_left: (round & 3 == 3).then_some(edges.corner),
            };
            for id in 0..4 {
                let mode = IntraChromaMode::from_id(id).unwrap();
                let mut theirs = [0; 64];
                let possible = predict_chroma_8x8(mode, &neighbours, &mut theirs);
                assert_eq!(edges.allows(id), possible, "{mode:?}");
                if possible {
                    let mut ours = [0; 64];
                    edges.predict(id, &mut ours);
                    assert_eq!(ours, theirs, "{mode:?}");
                }
            }
        }
    }

    #[test]
    fn edges_are_read_around_the_block() {
        let mut plane = Plane::new(32, 32, 8);
        for y in 0..32 {
            for x in 0..32 {
                let at = plane.offset(x, y);
                plane.samples[at] = (y * 7 + x) as u8;
            }
        }
        let edges = Edges::<16>::read(&plane, 16, 16);
        assert_eq!(edges.top.unwrap(), std::array::from_fn(|i| (15 * 7 + 16 + i) as u8));
        assert_eq!(edges.left.unwrap(), std::array::from_fn(|i| ((16 + i) * 7 + 15) as u8));
        assert_eq!(edges.corner, 15 * 7 + 15);
        let edges = Edges::<16>::read(&plane, 0, 16);
        assert!(edges.left.is_none() && edges.top.is_some());
        let edges = Edges::<16>::read(&plane, 16, 0);
        assert!(edges.left.is_some() && edges.top.is_none());
    }
}
