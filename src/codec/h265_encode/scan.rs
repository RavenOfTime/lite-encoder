//! The orders in which levels are coded, spec 6.5.3 to 6.5.5, and the contexts
//! that follow from a level's place.

/// `scanIdx`, spec 7.4.9.11.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Scan {
    /// Up and to the right.
    Diagonal = 0,
    Across = 1,
    Down = 2,
}

impl Scan {
    /// The order for a block predicted in this direction. Only small blocks
    /// have a choice: what remains then lies along one side. `log2_size` is
    /// that of the luma that the block belongs to.
    pub(super) fn after(mode: u8, log2_size: u32, luma: bool) -> Self {
        let small = if luma { log2_size <= 3 } else { log2_size == 3 };
        match mode {
            6..=14 if small => Scan::Down,
            22..=30 if small => Scan::Across,
            _ => Scan::Diagonal,
        }
    }
}

/// The places of a square of `N` entries in one of the orders, as column and
/// row.
const fn order<const N: usize>(scan: Scan) -> [[u8; 2]; N] {
    let side = N.isqrt();
    let mut places = [[0; 2]; N];
    let mut count = 0;
    // Lines are diagonals, rows or columns.
    let mut line = 0;
    while count < N {
        let mut step = 0;
        while step <= line || (!matches!(scan, Scan::Diagonal) && step < side) {
            let (x, y) = match scan {
                Scan::Diagonal => (step, line - step),
                Scan::Across => (step, line),
                Scan::Down => (line, step),
            };
            if x < side && y < side && count < N {
                places[count] = [x as u8, y as u8];
                count += 1;
            }
            step += 1;
        }
        line += 1;
    }
    places
}

static GROUPS_1: [[u8; 2]; 1] = [[0, 0]];
static GROUPS_4: [[[u8; 2]; 4]; 3] = [order(Scan::Diagonal), order(Scan::Across), order(Scan::Down)];
static GROUPS_16: [[u8; 2]; 16] = order(Scan::Diagonal);
static GROUPS_64: [[u8; 2]; 64] = order(Scan::Diagonal);

/// Column and row of each level within its group of 4x4.
pub(super) static WITHIN: [[[u8; 2]; 16]; 3] = [order(Scan::Diagonal), order(Scan::Across), order(Scan::Down)];

/// The same as places in 16 levels that lie row by row.
pub(super) static PLACES: [[u8; 16]; 3] = {
    let mut all = [[0; 16]; 3];
    let mut i = 0;
    while i < 3 * 16 {
        let [x, y] = WITHIN_CONST[i / 16][i % 16];
        all[i / 16][i % 16] = 4 * y + x;
        i += 1;
    }
    all
};

/// Column and row of each group of 4x4 levels in a block.
#[inline]
pub(super) fn groups(log2_size: u32, scan: Scan) -> &'static [[u8; 2]] {
    match log2_size {
        2 => &GROUPS_1,
        3 => &GROUPS_4[scan as usize],
        4 => &GROUPS_16,
        _ => &GROUPS_64,
    }
}

/// `sigCtx` of a block of 4x4 levels, spec table 9-50, by order and place in
/// it. The last place is never coded.
pub(super) static SMALL: [[u8; 16]; 3] = {
    let table = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];
    let mut all = [[0; 16]; 3];
    let mut scan = 0;
    while scan < 3 {
        let mut n = 0;
        while n < 16 {
            let [x, y] = WITHIN_CONST[scan][n];
            all[scan][n] = table[y as usize * 4 + x as usize];
            n += 1;
        }
        scan += 1;
    }
    all
};

const WITHIN_CONST: [[[u8; 2]; 16]; 3] = [order(Scan::Diagonal), order(Scan::Across), order(Scan::Down)];

/// `sigCtx` of larger blocks before what depends on the group is added, spec
/// 9-43 to 9-46: by whether the group to the right (1) and the one below (2)
/// have levels, order, and place in it.
pub(super) static LARGE: [[[u8; 16]; 3]; 4] = {
    let mut all = [[[0; 16]; 3]; 4];
    let mut beside = 0;
    while beside < 4 {
        let mut scan = 0;
        while scan < 3 {
            let mut n = 0;
            while n < 16 {
                let [x, y] = WITHIN_CONST[scan][n];
                all[beside][scan][n] = match beside {
                    0 => {
                        if x + y == 0 {
                            2
                        } else if x + y < 3 {
                            1
                        } else {
                            0
                        }
                    }
                    1 => along(y),
                    2 => along(x),
                    _ => 2,
                };
                n += 1;
            }
            scan += 1;
        }
        beside += 1;
    }
    all
};

const fn along(v: u8) -> u8 {
    match v {
        0 => 2,
        1 => 1,
        _ => 0,
    }
}

/// What is added to that, by the size of the block and whether it is luma. In
/// luma all groups but the first add 3 more.
#[inline]
pub(super) fn large_offset(log2_size: u32, luma: bool, scan: Scan) -> usize {
    match (luma, log2_size) {
        (true, 3) if scan == Scan::Diagonal => 9,
        (true, 3) => 15,
        (true, _) => 21,
        (false, 3) => 9,
        (false, _) => 12,
    }
}
