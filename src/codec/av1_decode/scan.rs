//! The scan orders of transform coefficients (5.11.41, 9.3).
//!
//! The specification prints one table for each order and size. All of them
//! follow three rules, which build the tables here: by diagonals, by rows,
//! and by columns.

use super::tables::*;
use super::tile::LEVEL_STRIDE;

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

/// `Coeff_Base_Ctx_Offset` (8.3.2) for square, tall and wide transforms, by
/// row and column, both up to 4.
const COEFF_BASE_CTX_OFFSET: [[[u8; 5]; 5]; 3] = [
    [[0, 1, 6, 6, 21], [1, 6, 6, 21, 21], [6, 6, 21, 21, 21], [6, 21, 21, 21, 21], [21; 5]],
    [[0, 11, 11, 11, 11], [11; 5], [6, 6, 21, 21, 21], [6, 21, 21, 21, 21], [21; 5]],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
];
/// `SIG_COEF_CONTEXTS_2D` (3).
const SIG_COEF_CONTEXTS_2D: usize = 26;

/// One coefficient of a scan with everything that follows from its place.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    /// `column * height + row`: the transforms take one column after the other.
    pub pos: u16,
    /// Its place in the levels, which have `LEVEL_STRIDE` in a row.
    pub level_at: u16,
    /// The contexts of `coeff_base` and of `coeff_br` when all levels around it
    /// are 0 (8.3.2).
    pub base_ctx: u8,
    pub br_ctx: u8,
}

/// The steps of a scan through a transform block of `w` columns. Whether it is
/// square, tall or wide is not seen from that: sides of 64 count as 32.
const fn steps<const N: usize>(
    scan: [u16; N],
    w: usize,
    shape: Shape,
    class: TxClass,
) -> [Step; N] {
    const fn min(a: usize, b: usize) -> usize {
        if a < b { a } else { b }
    }
    let mut steps = [Step { pos: 0, level_at: 0, base_ctx: 0, br_ctx: 0 }; N];
    let mut n = 0;
    while n < N {
        let pos = scan[n] as usize;
        let (row, col) = (pos / w, pos % w);
        let (base, is_first) = match class {
            TxClass::TwoD => {
                let offsets = &COEFF_BASE_CTX_OFFSET[shape as usize];
                (offsets[min(row, 4)][min(col, 4)] as usize, row < 2 && col < 2)
            }
            TxClass::Horizontal => (SIG_COEF_CONTEXTS_2D + 5 * min(col, 2), col == 0),
            TxClass::Vertical => (SIG_COEF_CONTEXTS_2D + 5 * min(row, 2), row == 0),
        };
        steps[n] = Step {
            pos: (col * (N / w) + row) as u16,
            level_at: (row * LEVEL_STRIDE + col) as u16,
            base_ctx: base as u8,
            br_ctx: if pos == 0 { 0 } else if is_first { 7 } else { 14 },
        };
        n += 1;
    }
    steps
}

/// How the sides of a transform block compare.
#[derive(Clone, Copy)]
enum Shape {
    Square,
    Tall,
    Wide,
}

/// The table for one size and class. Sides count up to 32 here.
macro_rules! table {
    ($class:ident, $w:literal x $h:literal, $shape:ident, $scan:expr) => {{
        static STEPS: [Step; $w * $h] = steps($scan, $w, Shape::$shape, TxClass::$class);
        &STEPS
    }};
}

/// `get_scan()` (5.11.41), where neither side counts more than 32.
pub fn scan(tx: usize, class: TxClass) -> &'static [Step] {
    match class {
        TxClass::TwoD => match tx {
            TX_4X4 => table!(TwoD, 4 x 4, Square, diagonal(4, 4)),
            TX_8X8 => table!(TwoD, 8 x 8, Square, diagonal(8, 8)),
            TX_16X16 => table!(TwoD, 16 x 16, Square, diagonal(16, 16)),
            TX_4X8 => table!(TwoD, 4 x 8, Tall, diagonal(4, 8)),
            TX_8X4 => table!(TwoD, 8 x 4, Wide, diagonal(8, 4)),
            TX_8X16 => table!(TwoD, 8 x 16, Tall, diagonal(8, 16)),
            TX_16X8 => table!(TwoD, 16 x 8, Wide, diagonal(16, 8)),
            TX_16X32 | TX_16X64 => table!(TwoD, 16 x 32, Tall, diagonal(16, 32)),
            TX_32X16 | TX_64X16 => table!(TwoD, 32 x 16, Wide, diagonal(32, 16)),
            TX_4X16 => table!(TwoD, 4 x 16, Tall, diagonal(4, 16)),
            TX_16X4 => table!(TwoD, 16 x 4, Wide, diagonal(16, 4)),
            TX_8X32 => table!(TwoD, 8 x 32, Tall, diagonal(8, 32)),
            TX_32X8 => table!(TwoD, 32 x 8, Wide, diagonal(32, 8)),
            TX_32X64 => table!(TwoD, 32 x 32, Tall, diagonal(32, 32)),
            TX_64X32 => table!(TwoD, 32 x 32, Wide, diagonal(32, 32)),
            _ => table!(TwoD, 32 x 32, Square, diagonal(32, 32)),
        },
        // These transforms have no side over 16.
        TxClass::Vertical => match tx {
            TX_4X4 => table!(Vertical, 4 x 4, Square, rows()),
            TX_8X8 => table!(Vertical, 8 x 8, Square, rows()),
            TX_4X8 => table!(Vertical, 4 x 8, Tall, rows()),
            TX_8X4 => table!(Vertical, 8 x 4, Wide, rows()),
            TX_8X16 => table!(Vertical, 8 x 16, Tall, rows()),
            TX_16X8 => table!(Vertical, 16 x 8, Wide, rows()),
            TX_4X16 => table!(Vertical, 4 x 16, Tall, rows()),
            TX_16X4 => table!(Vertical, 16 x 4, Wide, rows()),
            _ => table!(Vertical, 16 x 16, Square, rows()),
        },
        TxClass::Horizontal => match tx {
            TX_4X4 => table!(Horizontal, 4 x 4, Square, columns(4)),
            TX_8X8 => table!(Horizontal, 8 x 8, Square, columns(8)),
            TX_4X8 => table!(Horizontal, 4 x 8, Tall, columns(4)),
            TX_8X4 => table!(Horizontal, 8 x 4, Wide, columns(8)),
            TX_8X16 => table!(Horizontal, 8 x 16, Tall, columns(8)),
            TX_16X8 => table!(Horizontal, 16 x 8, Wide, columns(16)),
            TX_4X16 => table!(Horizontal, 4 x 16, Tall, columns(4)),
            TX_16X4 => table!(Horizontal, 16 x 4, Wide, columns(16)),
            _ => table!(Horizontal, 16 x 16, Square, columns(16)),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `row * width + column` for a place in a block.
    fn by_rows(tx: usize, pos: u16) -> u16 {
        let (w, h) = (1 << TX_WIDTH_LOG2[tx].min(5), 1 << TX_HEIGHT_LOG2[tx].min(5));
        pos % h * w + pos / h
    }

    #[test]
    fn small_scans_match_the_printed_tables() {
        // Default_Scan_4x4, _4x8 and _8x4, Mrow_Scan_4x4, Mcol_Scan_4x8 (9.3).
        let first = |tx, class| -> [u16; 10] {
            std::array::from_fn(|n| by_rows(tx, scan(tx, class)[n].pos))
        };
        assert_eq!(first(TX_4X4, TxClass::TwoD), [0, 1, 4, 8, 5, 2, 3, 6, 9, 12]);
        assert_eq!(first(TX_4X8, TxClass::TwoD), [0, 1, 4, 2, 5, 8, 3, 6, 9, 12]);
        assert_eq!(first(TX_8X4, TxClass::TwoD), [0, 8, 1, 16, 9, 2, 24, 17, 10, 3]);
        assert_eq!(first(TX_4X4, TxClass::Vertical), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(first(TX_4X8, TxClass::Horizontal), [0, 4, 8, 12, 16, 20, 24, 28, 1, 5]);
    }

    #[test]
    fn steps_know_their_contexts() {
        let step = |tx, class, pos| {
            let is_there = |step: &&Step| by_rows(tx, step.pos) == pos;
            let step = *scan(tx, class).iter().find(is_there).unwrap();
            (step.level_at, step.base_ctx, step.br_ctx)
        };
        // Row 1, column 2 of a wide, a tall and a square block.
        assert_eq!(step(TX_64X32, TxClass::TwoD, 34), (38, 6, 14));
        assert_eq!(step(TX_32X64, TxClass::TwoD, 34), (38, 11, 14));
        assert_eq!(step(TX_64X64, TxClass::TwoD, 34), (38, 6, 14));
        assert_eq!(step(TX_32X8, TxClass::TwoD, 1), (1, 16, 7));
        // One direction: only the place along it counts.
        assert_eq!(step(TX_16X8, TxClass::Horizontal, 48), (108, 26, 7));
        assert_eq!(step(TX_16X8, TxClass::Horizontal, 51), (111, 36, 14));
        assert_eq!(step(TX_16X8, TxClass::Vertical, 51), (111, 36, 14));
        assert_eq!(step(TX_16X8, TxClass::Vertical, 3), (3, 26, 7));
        for class in [TxClass::TwoD, TxClass::Horizontal, TxClass::Vertical] {
            assert_eq!(step(TX_8X8, class, 0).2, 0);
        }
    }

    #[test]
    fn every_scan_visits_every_position_once() {
        for tx in 0..TX_SIZES_ALL {
            let area = 1usize << (TX_WIDTH_LOG2[tx].min(5) + TX_HEIGHT_LOG2[tx].min(5));
            for class in [TxClass::TwoD, TxClass::Vertical, TxClass::Horizontal] {
                if class != TxClass::TwoD && tx_size_sqr_up(tx) > TX_16X16 {
                    continue;
                }
                let mut seen: Vec<u16> = scan(tx, class).iter().map(|step| step.pos).collect();
                seen.sort_unstable();
                assert!(seen.iter().enumerate().all(|(i, &p)| i == usize::from(p)));
                assert_eq!(seen.len(), area, "size {tx}, {class:?}");
            }
        }
    }
}
