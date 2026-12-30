//! Predicting a macroblock from the samples around it (RFC 6386, section 12).
//!
//! The samples lie in a [`Window`](super::window::Window), whose lines have a
//! margin. Outside the picture the RFC has 127 above it and 129 to its left, and
//! the window has those in place. So the only mode that needs to know about the
//! edges is the mean, which leaves out samples that do not exist.

use super::modes::{BlockMode, WholeMode};

/// Predicts the `N` by `N` samples at `at`. `inside` says whether there are
/// samples above and to the left.
pub fn predict_whole<const N: usize>(plane: &mut [u8], stride: usize, at: usize, mode: WholeMode, inside: (bool, bool)) {
    let above: [u8; N] = *plane[at - stride..].first_chunk().expect("a line of samples");
    let corner = i16::from(plane[at - stride - 1]);
    // The macroblock, and the column before it.
    let lines = plane[at - 1..].chunks_mut(stride).take(N);
    match mode {
        WholeMode::Mean => {
            let left = |plane: &[u8]| (0..N).map(|y| u32::from(plane[at + y * stride - 1])).sum::<u32>();
            let above = above.iter().map(|&sample| u32::from(sample)).sum::<u32>();
            let n = N as u32;
            let mean = match inside {
                (true, true) => (above + left(plane) + n) / (2 * n),
                (true, false) => (above + n / 2) / n,
                (false, true) => (left(plane) + n / 2) / n,
                (false, false) => 128,
            };
            for line in plane[at..].chunks_mut(stride).take(N) {
                line[..N].fill(mean as u8);
            }
        }
        WholeMode::Vertical => {
            for line in lines {
                line[1..=N].copy_from_slice(&above);
            }
        }
        WholeMode::Horizontal => {
            for line in lines {
                let left = line[0];
                line[1..=N].fill(left);
            }
        }
        WholeMode::Gradient => {
            for line in lines {
                let step = i16::from(line[0]) - corner;
                for (sample, &above) in line[1..=N].iter_mut().zip(&above) {
                    *sample = (i16::from(above) + step).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Predicts the 4x4 luma samples at `at` (12.3). It reads the eight samples from
/// there on in the line above, whether they are above the block's own macroblock
/// or not.
pub fn predict_block(plane: &mut [u8], stride: usize, at: usize, mode: BlockMode) {
    let above: [u8; 9] = *plane[at - stride - 1..].first_chunk().expect("a line of samples");
    let left: [u8; 4] = std::array::from_fn(|y| plane[at + y * stride - 1]);
    let block = block_prediction(&above, &left, mode);
    for (line, row) in plane[at..].chunks_mut(stride).zip(&block) {
        line[..4].copy_from_slice(row);
    }
}

/// The same from the nine samples above, from the corner on, and the four to the
/// left.
#[inline(always)]
pub fn block_prediction(above: &[u8; 9], left: &[u8; 4], mode: BlockMode) -> [[u8; 4]; 4] {
    let [p, a, b, c, d, e, f, g, h] = *above;
    let [i, j, k, l] = *left;
    match mode {
        BlockMode::Mean => {
            let sum: u32 = above[1..5].iter().chain(left).map(|&sample| u32::from(sample)).sum();
            [[((sum + 4) >> 3) as u8; 4]; 4]
        }
        BlockMode::Gradient => left.map(|left| {
            let step = i16::from(left) - i16::from(p);
            [a, b, c, d].map(|above| (i16::from(above) + step).clamp(0, 255) as u8)
        }),
        BlockMode::Vertical => [[mean3(p, a, b), mean3(a, b, c), mean3(b, c, d), mean3(c, d, e)]; 4],
        BlockMode::Horizontal => {
            [mean3(p, i, j), mean3(i, j, k), mean3(j, k, l), mean3(k, l, l)].map(|sample| [sample; 4])
        }
        BlockMode::LeftDown => {
            let s = [
                mean3(a, b, c),
                mean3(b, c, d),
                mean3(c, d, e),
                mean3(d, e, f),
                mean3(e, f, g),
                mean3(f, g, h),
                mean3(g, h, h),
            ];
            std::array::from_fn(|y| [s[y], s[y + 1], s[y + 2], s[y + 3]])
        }
        BlockMode::RightDown => {
            // From the bottom left corner to the top right one.
            let s = [
                mean3(l, k, j),
                mean3(k, j, i),
                mean3(j, i, p),
                mean3(i, p, a),
                mean3(p, a, b),
                mean3(a, b, c),
                mean3(b, c, d),
            ];
            std::array::from_fn(|y| [s[3 - y], s[4 - y], s[5 - y], s[6 - y]])
        }
        BlockMode::VerticalRight => {
            let halves = [mean2(p, a), mean2(a, b), mean2(b, c), mean2(c, d)];
            let wholes = [mean3(i, p, a), mean3(p, a, b), mean3(a, b, c), mean3(b, c, d)];
            let (third, fourth) = (mean3(j, i, p), mean3(k, j, i));
            [
                halves,
                wholes,
                [third, halves[0], halves[1], halves[2]],
                [fourth, wholes[0], wholes[1], wholes[2]],
            ]
        }
        BlockMode::VerticalLeft => {
            let halves = [mean2(a, b), mean2(b, c), mean2(c, d), mean2(d, e)];
            let wholes = [mean3(a, b, c), mean3(b, c, d), mean3(c, d, e), mean3(d, e, f)];
            // The last sample of the two lower rows does not go on as the others
            // do.
            [
                halves,
                wholes,
                [halves[1], halves[2], halves[3], mean3(e, f, g)],
                [wholes[1], wholes[2], wholes[3], mean3(f, g, h)],
            ]
        }
        BlockMode::HorizontalDown => {
            // From the bottom left corner to the top right one, halves and wholes
            // in turn.
            let s = [
                mean2(l, k),
                mean3(l, k, j),
                mean2(k, j),
                mean3(k, j, i),
                mean2(j, i),
                mean3(j, i, p),
                mean2(i, p),
                mean3(i, p, a),
                mean3(p, a, b),
                mean3(a, b, c),
            ];
            std::array::from_fn(|y| std::array::from_fn(|x| s[6 - 2 * y + x]))
        }
        BlockMode::HorizontalUp => {
            let s = [
                mean2(i, j),
                mean3(i, j, k),
                mean2(j, k),
                mean3(j, k, l),
                mean2(k, l),
                mean3(k, l, l),
                l,
                l,
                l,
                l,
            ];
            std::array::from_fn(|y| std::array::from_fn(|x| s[2 * y + x]))
        }
    }
}

/// The mean of two samples, rounded up.
#[inline(always)]
fn mean2(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

/// The mean of three with twice the weight on the middle one.
#[inline(always)]
fn mean3(a: u8, b: u8, c: u8) -> u8 {
    ((u16::from(a) + 2 * u16::from(b) + u16::from(c) + 2) >> 2) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    const STRIDE: usize = 24;
    const AT: usize = STRIDE + 1;

    /// A line above, a corner and a column to the left for a block of 4x4.
    fn plane(above: [u8; 8], corner: u8, left: [u8; 4]) -> Vec<u8> {
        let mut plane = vec![0; 5 * STRIDE];
        plane[0] = corner;
        plane[1..9].copy_from_slice(&above);
        for (y, left) in left.into_iter().enumerate() {
            plane[(y + 1) * STRIDE] = left;
        }
        plane
    }

    /// On a slope each mode goes on with it, as long as it looks along the right
    /// edge. The numbers follow section 12.3 by hand, with `A` to `H` above from
    /// 10 to 80, the corner 100 and `I` to `L` to the left from 110 to 140.
    #[test]
    fn blocks_follow_their_direction() {
        let block = |mode| {
            let mut plane = plane([10, 20, 30, 40, 50, 60, 70, 80], 100, [110, 120, 130, 140]);
            predict_block(&mut plane, STRIDE, AT, mode);
            [0, 1, 2, 3].map(|y| [0, 1, 2, 3].map(|x| plane[AT + y * STRIDE + x]))
        };
        assert_eq!(block(BlockMode::Mean), [[75; 4]; 4]);
        assert_eq!(block(BlockMode::Gradient)[0], [20, 30, 40, 50]);
        assert_eq!(block(BlockMode::Gradient)[3], [50, 60, 70, 80]);
        assert_eq!(block(BlockMode::Vertical), [[35, 20, 30, 40]; 4]);
        assert_eq!(block(BlockMode::Horizontal), [[110; 4], [120; 4], [130; 4], [138; 4]]);
        assert_eq!(
            block(BlockMode::LeftDown),
            [[20, 30, 40, 50], [30, 40, 50, 60], [40, 50, 60, 70], [50, 60, 70, 78]]
        );
        assert_eq!(
            block(BlockMode::RightDown),
            [[80, 35, 20, 30], [110, 80, 35, 20], [120, 110, 80, 35], [130, 120, 110, 80]]
        );
        assert_eq!(
            block(BlockMode::VerticalRight),
            [[55, 15, 25, 35], [80, 35, 20, 30], [110, 55, 15, 25], [120, 80, 35, 20]]
        );
        assert_eq!(
            block(BlockMode::VerticalLeft),
            [[15, 25, 35, 45], [20, 30, 40, 50], [25, 35, 45, 60], [30, 40, 50, 70]]
        );
        assert_eq!(
            block(BlockMode::HorizontalDown),
            [[105, 80, 35, 20], [115, 110, 105, 80], [125, 120, 115, 110], [135, 130, 125, 120]]
        );
        assert_eq!(
            block(BlockMode::HorizontalUp),
            [[115, 120, 125, 130], [125, 130, 135, 138], [135, 138, 140, 140], [140; 4]]
        );
    }

    #[test]
    fn whole_macroblocks_leave_out_what_does_not_exist() {
        let mut start = vec![0u8; 9 * STRIDE];
        start[0] = 50;
        start[1..9].copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 255]);
        (1..9).for_each(|y| start[y * STRIDE] = 100 + y as u8);
        let predicted = |mode, inside| {
            let mut plane = start.clone();
            predict_whole::<8>(&mut plane, STRIDE, AT, mode, inside);
            [0, 7].map(|y| <[u8; 8]>::try_from(&plane[AT + y * STRIDE..][..8]).unwrap())
        };
        // 535 above and 836 to the left.
        assert_eq!(predicted(WholeMode::Mean, (true, true)), [[86; 8]; 2]);
        assert_eq!(predicted(WholeMode::Mean, (true, false)), [[67; 8]; 2]);
        assert_eq!(predicted(WholeMode::Mean, (false, true)), [[105; 8]; 2]);
        assert_eq!(predicted(WholeMode::Mean, (false, false)), [[128; 8]; 2]);
        assert_eq!(predicted(WholeMode::Vertical, (true, true)), [[10, 20, 30, 40, 50, 60, 70, 255]; 2]);
        assert_eq!(predicted(WholeMode::Horizontal, (true, true)), [[101; 8], [108; 8]]);
        let [first, last] = predicted(WholeMode::Gradient, (true, true));
        assert_eq!(first, [61, 71, 81, 91, 101, 111, 121, 255]);
        assert_eq!(last, [68, 78, 88, 98, 108, 118, 128, 255]);
    }
}
