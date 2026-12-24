//! VP9 intra prediction (spec 8.5.1): the edge arrays with their
//! availability and frame-edge rules, and the ten prediction modes.

/// Intra modes (7.4.5).
pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const D45_PRED: u8 = 3;
pub const D135_PRED: u8 = 4;
pub const D117_PRED: u8 = 5;
pub const D153_PRED: u8 = 6;
pub const D207_PRED: u8 = 7;
pub const D63_PRED: u8 = 8;
pub const TM_PRED: u8 = 9;

/// The `notOnRight` input of 8.5.1 as the residual syntax (6.4.21) derives
/// it: the transform block starting at 4x4 column `x4` of a block `num4x4w`
/// columns wide has more of its own block to its right. Above-right samples
/// are only ever used inside the block, so a block whose right edge is a
/// superblock edge gets none.
pub fn not_on_right(x4: usize, step: usize, num4x4w: usize) -> bool {
    x4 + step < num4x4w
}

/// Where a transform block sits and what is around it.
pub struct Edges {
    pub have_left: bool,
    pub have_above: bool,
    pub not_on_right: bool,
    /// Largest column and row of the plane that may be read: the plane's
    /// decoded area, which is a multiple of 8 luma samples.
    pub max_x: usize,
    pub max_y: usize,
}

fn round2(x: u32, n: u32) -> u8 {
    ((x + (1 << (n - 1))) >> n) as u8
}

/// Predicts the `1 << log2_size` square block at (`x`, `y`) of `plane` with
/// `mode` and writes it into the plane.
pub fn predict(plane: &mut [u8], stride: usize, x: usize, y: usize, log2_size: u32, mode: u8, edges: &Edges) {
    let size = 1usize << log2_size;
    // above[0] is aboveRow[ -1 ]; above[1 + i] is aboveRow[ i ].
    let mut above = [0u8; 65];
    let mut left = [0u8; 32];
    let base = 1u8 << 7;

    if edges.have_above {
        let row = &plane[(y - 1) * stride..y * stride];
        for i in 0..size {
            above[1 + i] = row[edges.max_x.min(x + i)];
        }
        if edges.not_on_right && log2_size == 2 {
            for i in size..2 * size {
                above[1 + i] = row[edges.max_x.min(x + i)];
            }
        } else {
            for i in size..2 * size {
                above[1 + i] = above[size];
            }
        }
        above[0] = if edges.have_left {
            row[edges.max_x.min(x - 1)]
        } else {
            base + 1
        };
    } else {
        for value in above.iter_mut().take(2 * size + 1).skip(1) {
            *value = base - 1;
        }
        above[0] = base - 1;
    }
    if edges.have_left {
        for (i, value) in left.iter_mut().take(size).enumerate() {
            *value = plane[edges.max_y.min(y + i) * stride + x - 1];
        }
    } else {
        for value in left.iter_mut().take(size) {
            *value = base + 1;
        }
    }

    let a = |i: isize| -> u32 { u32::from(above[(i + 1) as usize]) };
    let l = |i: usize| -> u32 { u32::from(left[i]) };
    let mut pred = [0u8; 32 * 32];
    let p = |i: usize, j: usize| i * size + j;

    match mode {
        V_PRED => {
            for i in 0..size {
                pred[p(i, 0)..p(i, 0) + size].copy_from_slice(&above[1..1 + size]);
            }
        }
        H_PRED => {
            for i in 0..size {
                pred[p(i, 0)..p(i, 0) + size].fill(left[i]);
            }
        }
        D207_PRED => {
            for j in 0..size {
                pred[p(size - 1, j)] = left[size - 1];
            }
            for i in 0..size - 1 {
                pred[p(i, 0)] = round2(l(i) + l(i + 1), 1);
            }
            for i in 0..size.saturating_sub(2) {
                pred[p(i, 1)] = round2(l(i) + 2 * l(i + 1) + l(i + 2), 2);
            }
            pred[p(size - 2, 1)] = round2(l(size - 2) + 3 * l(size - 1), 2);
            for i in (0..size - 1).rev() {
                for j in 2..size {
                    pred[p(i, j)] = pred[p(i + 1, j - 2)];
                }
            }
        }
        D45_PRED => {
            for i in 0..size {
                for j in 0..size {
                    let k = (i + j) as isize;
                    pred[p(i, j)] = if i + j + 2 < size * 2 {
                        round2(a(k) + a(k + 1) * 2 + a(k + 2), 2)
                    } else {
                        above[2 * size]
                    };
                }
            }
        }
        D63_PRED => {
            for i in 0..size {
                for j in 0..size {
                    let k = (i / 2 + j) as isize;
                    pred[p(i, j)] = if i & 1 == 1 {
                        round2(a(k) + a(k + 1) * 2 + a(k + 2), 2)
                    } else {
                        round2(a(k) + a(k + 1), 1)
                    };
                }
            }
        }
        D117_PRED => {
            for j in 0..size {
                let j = j as isize;
                pred[p(0, j as usize)] = round2(a(j - 1) + a(j), 1);
            }
            pred[p(1, 0)] = round2(l(0) + 2 * a(-1) + a(0), 2);
            for j in 1..size {
                let k = j as isize;
                pred[p(1, j)] = round2(a(k - 2) + 2 * a(k - 1) + a(k), 2);
            }
            pred[p(2, 0)] = round2(a(-1) + 2 * l(0) + l(1), 2);
            for i in 3..size {
                pred[p(i, 0)] = round2(l(i - 3) + 2 * l(i - 2) + l(i - 1), 2);
            }
            for i in 2..size {
                for j in 1..size {
                    pred[p(i, j)] = pred[p(i - 2, j - 1)];
                }
            }
        }
        D135_PRED => {
            pred[p(0, 0)] = round2(l(0) + 2 * a(-1) + a(0), 2);
            for j in 1..size {
                let k = j as isize;
                pred[p(0, j)] = round2(a(k - 2) + 2 * a(k - 1) + a(k), 2);
            }
            pred[p(1, 0)] = round2(a(-1) + 2 * l(0) + l(1), 2);
            for i in 2..size {
                pred[p(i, 0)] = round2(l(i - 2) + 2 * l(i - 1) + l(i), 2);
            }
            for i in 1..size {
                for j in 1..size {
                    pred[p(i, j)] = pred[p(i - 1, j - 1)];
                }
            }
        }
        D153_PRED => {
            pred[p(0, 0)] = round2(l(0) + a(-1), 1);
            for i in 1..size {
                pred[p(i, 0)] = round2(l(i - 1) + l(i), 1);
            }
            pred[p(0, 1)] = round2(l(0) + 2 * a(-1) + a(0), 2);
            pred[p(1, 1)] = round2(a(-1) + 2 * l(0) + l(1), 2);
            for i in 2..size {
                pred[p(i, 1)] = round2(l(i - 2) + 2 * l(i - 1) + l(i), 2);
            }
            for j in 2..size {
                let k = j as isize;
                pred[p(0, j)] = round2(a(k - 3) + 2 * a(k - 2) + a(k - 1), 2);
            }
            for i in 1..size {
                for j in 2..size {
                    pred[p(i, j)] = pred[p(i - 1, j - 2)];
                }
            }
        }
        TM_PRED => {
            for i in 0..size {
                for j in 0..size {
                    let value = a(j as isize) as i32 + l(i) as i32 - a(-1) as i32;
                    pred[p(i, j)] = value.clamp(0, 255) as u8;
                }
            }
        }
        _ => {
            // DC_PRED with its four edge cases.
            let value = match (edges.have_left, edges.have_above) {
                (true, true) => {
                    let sum: u32 = (0..size).map(|k| l(k) + a(k as isize)).sum();
                    ((sum + size as u32) >> (log2_size + 1)) as u8
                }
                (true, false) => {
                    let sum: u32 = (0..size).map(l).sum();
                    ((sum + (1 << (log2_size - 1))) >> log2_size) as u8
                }
                (false, true) => {
                    let sum: u32 = (0..size).map(|k| a(k as isize)).sum();
                    ((sum + (1 << (log2_size - 1))) >> log2_size) as u8
                }
                (false, false) => base,
            };
            pred[..size * size].fill(value);
        }
    }

    for i in 0..size {
        let start = (y + i) * stride + x;
        plane[start..start + size].copy_from_slice(&pred[p(i, 0)..p(i, 0) + size]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn above_right_stops_at_the_block_edge() {
        // A 4x4 transform block in the last column of a 64x64 block (16
        // columns of 4x4) has nothing of its own block to its right, even
        // though the next superblock's samples above may exist.
        assert!(!not_on_right(15, 1, 16));
        assert!(not_on_right(14, 1, 16));
        // A 32x32 transform on the left half of a 64x64 block.
        assert!(not_on_right(0, 8, 16));
        assert!(!not_on_right(8, 8, 16));
    }

    fn plane_with_edges() -> Vec<u8> {
        // 16 x 16 plane: row 3 holds 10, 20, ... and column 3 holds 100 + y.
        let mut plane = vec![0u8; 256];
        for x in 0..16 {
            plane[3 * 16 + x] = 10 * (x as u8 + 1);
        }
        for y in 0..16 {
            plane[y * 16 + 3] = 100 + y as u8;
        }
        plane
    }

    #[test]
    fn d45_uses_above_right_only_for_4x4_and_replicates_the_last() {
        let edges = Edges {
            have_left: true,
            have_above: true,
            not_on_right: true,
            max_x: 15,
            max_y: 15,
        };
        let mut plane = plane_with_edges();
        predict(&mut plane, 16, 4, 4, 2, D45_PRED, &edges);
        // aboveRow = 50, 60, ..., 120 (samples 4 to 11 of row 3).
        // pred[0][0] = Round2(50 + 120 + 70, 2) = 60.
        assert_eq!(plane[4 * 16 + 4], 60);
        // pred[3][3]: i + j + 2 = 8 = 2 * size, so aboveRow[7] = 120.
        assert_eq!(plane[7 * 16 + 7], 120);
        // Without the above-right samples, aboveRow[4..8] repeats 80.
        let mut plane = plane_with_edges();
        let edges = Edges { not_on_right: false, ..edges };
        predict(&mut plane, 16, 4, 4, 2, D45_PRED, &edges);
        assert_eq!(plane[7 * 16 + 7], 80);
        // pred[2][2] = Round2(aboveRow[4] + 2 * aboveRow[5] + aboveRow[6], 2).
        assert_eq!(plane[6 * 16 + 6], 80);
    }

    #[test]
    fn dc_edge_cases() {
        let mut plane = plane_with_edges();
        let both = Edges {
            have_left: true,
            have_above: true,
            not_on_right: false,
            max_x: 15,
            max_y: 15,
        };
        predict(&mut plane, 16, 4, 4, 2, DC_PRED, &both);
        // above 50..80 sum 260, left 104..107 sum 422: (682 + 4) >> 3 = 85.
        assert_eq!(plane[4 * 16 + 4], 85);
        let mut plane = plane_with_edges();
        let left_only = Edges { have_above: false, ..both };
        predict(&mut plane, 16, 4, 4, 2, DC_PRED, &left_only);
        // (422 + 2) >> 2 = 106.
        assert_eq!(plane[4 * 16 + 4], 106);
        let mut plane = plane_with_edges();
        let above_only = Edges { have_left: false, ..both };
        predict(&mut plane, 16, 4, 4, 2, DC_PRED, &above_only);
        // (260 + 2) >> 2 = 65.
        assert_eq!(plane[4 * 16 + 4], 65);
        let mut plane = plane_with_edges();
        let neither = Edges { have_left: false, have_above: false, ..both };
        predict(&mut plane, 16, 4, 4, 2, DC_PRED, &neither);
        assert_eq!(plane[4 * 16 + 4], 128);
    }

    #[test]
    fn missing_edges_use_127_and_129() {
        let mut plane = plane_with_edges();
        let edges = Edges {
            have_left: false,
            have_above: false,
            not_on_right: false,
            max_x: 15,
            max_y: 15,
        };
        predict(&mut plane, 16, 4, 4, 2, TM_PRED, &edges);
        // 127 + 129 - 127.
        assert_eq!(plane[4 * 16 + 4], 129);
        predict(&mut plane, 16, 4, 4, 2, V_PRED, &edges);
        assert_eq!(plane[5 * 16 + 5], 127);
        predict(&mut plane, 16, 4, 4, 2, H_PRED, &edges);
        assert_eq!(plane[5 * 16 + 5], 129);
    }

    #[test]
    fn frame_edge_replicates_the_last_column() {
        let mut plane = plane_with_edges();
        let edges = Edges {
            have_left: true,
            have_above: true,
            not_on_right: false,
            max_x: 5,
            max_y: 15,
        };
        predict(&mut plane, 16, 4, 4, 2, V_PRED, &edges);
        // Columns past max_x read column 5 (60).
        assert_eq!(&plane[4 * 16 + 4..4 * 16 + 8], &[50, 60, 60, 60]);
    }
}
