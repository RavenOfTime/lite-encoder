//! The deblocking filter, spec 8.7.2.
//!
//! The encoder knows its pictures by rows of coding tree blocks. When a row
//! comes in, its upright edges are filtered, then the level ones, the one at
//! its top included. That changes three lines of the row above, whose upright
//! edges were done before: the same order as in the standard, which goes over
//! the whole picture twice.

use super::plane::Plane;
use super::quant::chroma_qp;
use super::strip::Strip;

/// Table 8-12, by the mean quantizer.
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, //
    26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];
const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, //
    3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

/// Filters the edges of a row of coding tree blocks that begins at luma row
/// `top` of the picture. `above` has the quantizers of the lowest 8x8 blocks
/// of the row before.
pub(super) fn deblock(luma: &mut Plane, chroma: &mut [Plane; 2], strip: &Strip, above: &[u8], top: usize) {
    let columns = above.len();
    let rows = (luma.height - top).min(strip.picture.luma.height) / 8;
    let quantizer = |x: usize, y: usize| usize::from(strip.quantizers[y * columns + x]);

    for y in 0..rows * 2 {
        for x in 1..columns {
            let strength = strip.upright[y * columns + x];
            if strength == 0 {
                continue;
            }
            let qp = (quantizer(x, y / 2) + quantizer(x - 1, y / 2)).div_ceil(2);
            let at = luma.offset(8 * x as i32, (top + 4 * y) as i32);
            filter_luma(&mut luma.samples, at, 1, luma.stride, qp, strength);
            if strength == 2 && x % 2 == 0 {
                for plane in chroma.iter_mut() {
                    let at = plane.offset(4 * x as i32, (top / 2 + 2 * y) as i32);
                    filter_chroma(&mut plane.samples, at, 1, plane.stride, qp);
                }
            }
        }
    }
    for y in 0..rows {
        for x in 0..columns * 2 {
            let strength = strip.level[y * columns * 2 + x];
            if strength == 0 {
                continue;
            }
            let before = if y == 0 { usize::from(above[x / 2]) } else { quantizer(x / 2, y - 1) };
            let qp = (quantizer(x / 2, y) + before).div_ceil(2);
            let at = luma.offset(4 * x as i32, (top + 8 * y) as i32);
            filter_luma(&mut luma.samples, at, luma.stride, 1, qp, strength);
            // Chroma has edges every 8 of its own samples.
            if strength == 2 && (top / 8 + y).is_multiple_of(2) {
                for plane in chroma.iter_mut() {
                    let at = plane.offset(2 * x as i32, (top / 2 + 4 * y) as i32);
                    filter_chroma(&mut plane.samples, at, plane.stride, 1, qp);
                }
            }
        }
    }
}

/// `tC`: how far samples may be moved, spec 8.7.2.5.3.
fn most_change(qp: usize, strength: u8) -> i32 {
    TC[(qp + 2 * (usize::from(strength) - 1)).min(53)].into()
}

/// Filters four lines across an edge, spec 8.7.2.5.3, 8.7.2.5.6 and
/// 8.7.2.5.7. The first sample behind the edge is at `at`, `across` leads from
/// sample to sample over the edge, and `along` from line to line.
fn filter_luma(samples: &mut [u8], at: usize, across: usize, along: usize, qp: usize, strength: u8) {
    let beta = i32::from(BETA[qp.min(51)]);
    let tc = most_change(qp, strength);
    let samples = &mut samples[at - 4 * across..][..3 * along + 7 * across + 1];
    let sample = |samples: &[u8], line: usize, i: usize| i32::from(samples[line * along + i * across]);
    let line = |samples: &[u8], line: usize| -> [i32; 8] { std::array::from_fn(|i| sample(samples, line, i)) };
    let (first, last) = (line(samples, 0), line(samples, 3));
    // How much the lines bend on each side: `dp` and `dq`.
    let bend = |l: &[i32; 8]| [(l[1] - 2 * l[2] + l[3]).abs(), (l[6] - 2 * l[5] + l[4]).abs()];
    let (bends, bends_last) = (bend(&first), bend(&last));
    let [before, after] = [bends[0] + bends_last[0], bends[1] + bends_last[1]];
    if before + after >= beta {
        return;
    }
    let is_smooth = |l: &[i32; 8], bends: [i32; 2]| {
        2 * (bends[0] + bends[1]) < beta >> 2
            && (l[0] - l[3]).abs() + (l[4] - l[7]).abs() < beta >> 3
            && (l[3] - l[4]).abs() < (5 * tc + 1) >> 1
    };
    let strong = is_smooth(&first, bends) && is_smooth(&last, bends_last);
    let side = (beta + (beta >> 1)) >> 3;
    for row in 0..4 {
        let l = line(samples, row);
        let [p3, p2, p1, p0, q0, q1, q2, q3] = l;
        let mut new = l;
        if strong {
            let near = |old: i32, new: i32| new.clamp(old - 2 * tc, old + 2 * tc);
            new[1] = near(p2, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
            new[2] = near(p1, (p2 + p1 + p0 + q0 + 2) >> 2);
            new[3] = near(p0, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            new[4] = near(q0, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            new[5] = near(q1, (p0 + q0 + q1 + q2 + 2) >> 2);
            new[6] = near(q2, (p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3);
        } else {
            let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() >= 10 * tc {
                continue;
            }
            let delta = delta.clamp(-tc, tc);
            new[3] = p0 + delta;
            new[4] = q0 - delta;
            let half = tc >> 1;
            if before < side {
                new[2] = p1 + ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-half, half);
            }
            if after < side {
                new[5] = q1 + ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-half, half);
            }
        }
        for i in 1..7 {
            samples[row * along + i * across] = new[i].clamp(0, 255) as u8;
        }
    }
}

/// Filters two lines of chroma across an edge between intra blocks, spec
/// 8.7.2.5.5 and 8.7.2.5.8. `qp` is the mean of the luma quantizers.
fn filter_chroma(samples: &mut [u8], at: usize, across: usize, along: usize, qp: usize) {
    let tc = most_change(chroma_qp(qp as u8).into(), 2);
    let samples = &mut samples[at - 2 * across..][..along + 3 * across + 1];
    for line in 0..2 {
        let [p1, p0, q0, q1]: [i32; 4] = std::array::from_fn(|i| i32::from(samples[line * along + i * across]));
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        samples[line * along + across] = (p0 + delta).clamp(0, 255) as u8;
        samples[line * along + 2 * across] = (q0 - delta).clamp(0, 255) as u8;
    }
}
