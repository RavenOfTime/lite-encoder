//! The orders in which coefficients are coded: up-right diagonal,
//! horizontal and vertical.
//!
//! Written from ITU-T H.265 (09/2023), clauses 6.5.3 to 6.5.5. `ScanOrder`
//! is worked out when the code is compiled.

/// `ScanOrder[log2][scanIdx]` for the blocks of 2x2, 4x4 and 8x8 entries
/// that residual coding needs: 4x4 coefficients to a sub-block, and up to
/// 8x8 sub-blocks to a transform block.
pub struct ScanOrder<const N: usize> {
    /// Column and row of each scan position.
    pub at: [[u8; 2]; N],
    /// The scan position of the entry at column `x` and row `y`, at
    /// `y * side + x`.
    pub position: [u8; N],
}

/// `scanIdx` 0, 1 and 2 (7.4.9.11).
pub const DIAGONAL: usize = 0;
pub const HORIZONTAL: usize = 1;
pub const VERTICAL: usize = 2;

pub static SCAN_1X1: ScanOrder<1> = scan_order(DIAGONAL);
/// By `scanIdx`.
pub static SCAN_2X2: [ScanOrder<4>; 3] =
    [scan_order(DIAGONAL), scan_order(HORIZONTAL), scan_order(VERTICAL)];
/// By `scanIdx`.
pub static SCAN_4X4: [ScanOrder<16>; 3] =
    [scan_order(DIAGONAL), scan_order(HORIZONTAL), scan_order(VERTICAL)];
/// Only the diagonal order: the others are for blocks up to 8x8 samples.
pub static SCAN_8X8: ScanOrder<64> = scan_order(DIAGONAL);

const fn scan_order<const N: usize>(scan_idx: usize) -> ScanOrder<N> {
    let side = N.isqrt();
    let mut order = ScanOrder { at: [[0; 2]; N], position: [0; N] };
    let mut i = 0;
    // For the diagonal order `a` counts the diagonals, from the lower left
    // end of which `b` steps up. For the others it is the row or column.
    let mut a = 0;
    while i < N {
        let mut b = 0;
        while b <= a || (scan_idx != DIAGONAL && b < side) {
            let (x, y) = match scan_idx {
                DIAGONAL => (b, a - b),
                HORIZONTAL => (b, a),
                _ => (a, b),
            };
            if x < side && y < side {
                order.at[i] = [x as u8, y as u8];
                order.position[y * side + x] = i as u8;
                i += 1;
            }
            b += 1;
        }
        a += 1;
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The loops of 6.5.3 as they stand there.
    fn diagonal_as_written(blk_size: i32) -> Vec<[u8; 2]> {
        let mut scan = Vec::new();
        let (mut x, mut y) = (0, 0);
        while scan.len() < (blk_size * blk_size) as usize {
            while y >= 0 {
                if x < blk_size && y < blk_size {
                    scan.push([x as u8, y as u8]);
                }
                y -= 1;
                x += 1;
            }
            y = x;
            x = 0;
        }
        scan
    }

    fn check<const N: usize>(order: &ScanOrder<N>) {
        let side = N.isqrt();
        for (i, &[x, y]) in order.at.iter().enumerate() {
            assert_eq!(usize::from(order.position[usize::from(y) * side + usize::from(x)]), i);
        }
    }

    #[test]
    fn scans_visit_every_entry_in_the_order_of_the_clauses() {
        assert_eq!(SCAN_1X1.at.to_vec(), diagonal_as_written(1));
        assert_eq!(SCAN_2X2[DIAGONAL].at.to_vec(), diagonal_as_written(2));
        assert_eq!(SCAN_4X4[DIAGONAL].at.to_vec(), diagonal_as_written(4));
        assert_eq!(SCAN_8X8.at.to_vec(), diagonal_as_written(8));
        check(&SCAN_8X8);
        for scan_idx in 0..3 {
            check(&SCAN_2X2[scan_idx]);
            check(&SCAN_4X4[scan_idx]);
        }
        for i in 0..16u8 {
            assert_eq!(SCAN_4X4[HORIZONTAL].at[usize::from(i)], [i % 4, i / 4]);
            assert_eq!(SCAN_4X4[VERTICAL].at[usize::from(i)], [i / 4, i % 4]);
        }
        assert_eq!(SCAN_2X2[VERTICAL].at, [[0, 0], [0, 1], [1, 0], [1, 1]]);
    }
}
