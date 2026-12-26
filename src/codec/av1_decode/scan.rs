//! The scan orders of transform coefficients (5.11.41, 9.3).
//!
//! The specification prints one table for each order and size. All of them
//! follow three rules, which build the tables here: by diagonals, by rows,
//! and by columns.

use super::tables::*;

/// Which neighbours predict a coefficient: `get_tx_class()` (8.3.2). The
/// vertical class is for transforms of columns only, the horizontal one for
/// transforms of rows only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxClass {
    TwoD,
    Horizontal,
    Vertical,
}

impl TxClass {
    pub fn of(tx_type: u8) -> TxClass {
        match tx_type {
            V_DCT | V_ADST | V_FLIPADST => TxClass::Vertical,
            H_DCT | H_ADST | H_FLIPADST => TxClass::Horizontal,
            _ => TxClass::TwoD,
        }
    }
}

/// The diagonals x + y = 0, 1, 2 … of a block. Tall blocks walk each of them
/// from its top right end, wide blocks from its bottom left end, and square
/// blocks change direction with each diagonal.
const fn diagonal<const N: usize>(w: usize, h: usize) -> [u16; N] {
    let mut scan = [0; N];
    let (mut n, mut d) = (0, 0);
    while d < w + h - 1 {
        let rightwards = w > h || w == h && d % 2 == 0;
        let mut k = 0;
        while k <= d {
            let x = if rightwards { k } else { d - k };
            let y = d - x;
            if x < w && y < h {
                scan[n] = (y * w + x) as u16;
                n += 1;
            }
            k += 1;
        }
        d += 1;
    }
    scan
}

/// Row after row.
const fn rows<const N: usize>() -> [u16; N] {
    let mut scan = [0; N];
    let mut n = 0;
    while n < N {
        scan[n] = n as u16;
        n += 1;
    }
    scan
}

/// Column after column.
const fn columns<const N: usize>(w: usize) -> [u16; N] {
    let mut scan = [0; N];
    let mut n = 0;
    while n < N {
        let h = N / w;
        scan[n] = ((n % h) * w + n / h) as u16;
        n += 1;
    }
    scan
}

static DIAGONAL_4X4: [u16; 16] = diagonal(4, 4);
static DIAGONAL_8X8: [u16; 64] = diagonal(8, 8);
static DIAGONAL_16X16: [u16; 256] = diagonal(16, 16);
static DIAGONAL_32X32: [u16; 1024] = diagonal(32, 32);
static DIAGONAL_4X8: [u16; 32] = diagonal(4, 8);
static DIAGONAL_8X4: [u16; 32] = diagonal(8, 4);
static DIAGONAL_8X16: [u16; 128] = diagonal(8, 16);
static DIAGONAL_16X8: [u16; 128] = diagonal(16, 8);
static DIAGONAL_16X32: [u16; 512] = diagonal(16, 32);
static DIAGONAL_32X16: [u16; 512] = diagonal(32, 16);
static DIAGONAL_4X16: [u16; 64] = diagonal(4, 16);
static DIAGONAL_16X4: [u16; 64] = diagonal(16, 4);
static DIAGONAL_8X32: [u16; 256] = diagonal(8, 32);
static DIAGONAL_32X8: [u16; 256] = diagonal(32, 8);

static ROWS: [u16; 256] = rows();

static COLUMNS_4X4: [u16; 16] = columns(4);
static COLUMNS_8X8: [u16; 64] = columns(8);
static COLUMNS_16X16: [u16; 256] = columns(16);
static COLUMNS_4X8: [u16; 32] = columns(4);
static COLUMNS_8X4: [u16; 32] = columns(8);
static COLUMNS_8X16: [u16; 128] = columns(8);
static COLUMNS_16X8: [u16; 128] = columns(16);
static COLUMNS_4X16: [u16; 64] = columns(4);
static COLUMNS_16X4: [u16; 64] = columns(16);

/// `get_scan()` (5.11.41): positions as `row * width + column`, where
/// neither side counts more than 32.
pub fn scan(tx: usize, class: TxClass) -> &'static [u16] {
    match class {
        TxClass::TwoD => match tx {
            TX_4X4 => &DIAGONAL_4X4,
            TX_8X8 => &DIAGONAL_8X8,
            TX_16X16 => &DIAGONAL_16X16,
            TX_4X8 => &DIAGONAL_4X8,
            TX_8X4 => &DIAGONAL_8X4,
            TX_8X16 => &DIAGONAL_8X16,
            TX_16X8 => &DIAGONAL_16X8,
            TX_16X32 | TX_16X64 => &DIAGONAL_16X32,
            TX_32X16 | TX_64X16 => &DIAGONAL_32X16,
            TX_4X16 => &DIAGONAL_4X16,
            TX_16X4 => &DIAGONAL_16X4,
            TX_8X32 => &DIAGONAL_8X32,
            TX_32X8 => &DIAGONAL_32X8,
            _ => &DIAGONAL_32X32,
        },
        // These transforms have no side over 16.
        TxClass::Vertical => &ROWS[..16 << (TX_WIDTH_LOG2[tx] + TX_HEIGHT_LOG2[tx] - 4)],
        TxClass::Horizontal => match tx {
            TX_4X4 => &COLUMNS_4X4,
            TX_8X8 => &COLUMNS_8X8,
            TX_4X8 => &COLUMNS_4X8,
            TX_8X4 => &COLUMNS_8X4,
            TX_8X16 => &COLUMNS_8X16,
            TX_16X8 => &COLUMNS_16X8,
            TX_4X16 => &COLUMNS_4X16,
            TX_16X4 => &COLUMNS_16X4,
            _ => &COLUMNS_16X16,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_scans_match_the_printed_tables() {
        // Default_Scan_4x4, _4x8 and _8x4, Mrow_Scan_4x4, Mcol_Scan_4x8 (9.3).
        assert_eq!(
            scan(TX_4X4, TxClass::TwoD),
            [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15]
        );
        assert_eq!(scan(TX_4X8, TxClass::TwoD)[..10], [0, 1, 4, 2, 5, 8, 3, 6, 9, 12]);
        assert_eq!(scan(TX_8X4, TxClass::TwoD)[..10], [0, 8, 1, 16, 9, 2, 24, 17, 10, 3]);
        assert_eq!(scan(TX_4X4, TxClass::Vertical)[..5], [0, 1, 2, 3, 4]);
        assert_eq!(scan(TX_4X8, TxClass::Horizontal)[..10], [0, 4, 8, 12, 16, 20, 24, 28, 1, 5]);
    }

    #[test]
    fn every_scan_visits_every_position_once() {
        for tx in 0..TX_SIZES_ALL {
            let area = 1usize << (TX_WIDTH_LOG2[tx].min(5) + TX_HEIGHT_LOG2[tx].min(5));
            for class in [TxClass::TwoD, TxClass::Vertical, TxClass::Horizontal] {
                if class != TxClass::TwoD && tx_size_sqr_up(tx) > TX_16X16 {
                    continue;
                }
                let mut seen: Vec<u16> = scan(tx, class).to_vec();
                seen.sort_unstable();
                assert!(seen.iter().enumerate().all(|(i, &p)| i == usize::from(p)));
                assert_eq!(seen.len(), area, "size {tx}, {class:?}");
            }
        }
    }
}
