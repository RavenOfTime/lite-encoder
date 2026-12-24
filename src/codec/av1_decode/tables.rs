//! Block sizes, transform sizes, prediction modes and transform types with
//! their numbers in the bitstream (6.10.4, 6.10.16, 3), and the conversion
//! tables between them (9.3, 5.11.15, 5.11.38, 5.11.47, 5.11.48, 8.3.2).

/// Block sizes (6.10.4).
pub const BLOCK_4X4: usize = 0;
pub const BLOCK_4X8: usize = 1;
pub const BLOCK_8X4: usize = 2;
pub const BLOCK_8X8: usize = 3;
pub const BLOCK_8X16: usize = 4;
pub const BLOCK_16X8: usize = 5;
pub const BLOCK_16X16: usize = 6;
pub const BLOCK_16X32: usize = 7;
pub const BLOCK_32X16: usize = 8;
pub const BLOCK_32X32: usize = 9;
pub const BLOCK_32X64: usize = 10;
pub const BLOCK_64X32: usize = 11;
pub const BLOCK_64X64: usize = 12;
pub const BLOCK_64X128: usize = 13;
pub const BLOCK_128X64: usize = 14;
pub const BLOCK_128X128: usize = 15;
pub const BLOCK_4X16: usize = 16;
pub const BLOCK_16X4: usize = 17;
pub const BLOCK_8X32: usize = 18;
pub const BLOCK_32X8: usize = 19;
pub const BLOCK_16X64: usize = 20;
pub const BLOCK_64X16: usize = 21;
/// A partition or a chroma size that does not exist.
pub const BLOCK_INVALID: usize = 22;

/// `Mi_Width_Log2` (9.3).
pub const MI_WIDTH_LOG2: [u8; 22] =
    [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 0, 2, 1, 3, 2, 4];
/// `Mi_Height_Log2` (9.3).
pub const MI_HEIGHT_LOG2: [u8; 22] =
    [0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 2, 0, 3, 1, 4, 2];

/// `Num_4x4_Blocks_Wide` and `Num_4x4_Blocks_High` (9.3).
pub fn block_size4(size: usize) -> (usize, usize) {
    (1 << MI_WIDTH_LOG2[size], 1 << MI_HEIGHT_LOG2[size])
}

/// Partition types (6.10.4).
pub const PARTITION_NONE: usize = 0;
pub const PARTITION_HORZ: usize = 1;
pub const PARTITION_VERT: usize = 2;
pub const PARTITION_SPLIT: usize = 3;
pub const PARTITION_HORZ_A: usize = 4;
pub const PARTITION_HORZ_B: usize = 5;
pub const PARTITION_VERT_A: usize = 6;
pub const PARTITION_VERT_B: usize = 7;
pub const PARTITION_HORZ_4: usize = 8;
pub const PARTITION_VERT_4: usize = 9;

/// `Partition_Subsize` (9.3), without the rows and columns of A and B
/// partitions, which are those of the plain ones, and without the block
/// sizes that are not square. Columns: 4x4, 8x8, 16x16, 32x32, 64x64,
/// 128x128.
const PARTITION_SUBSIZE: [[usize; 6]; 6] = [
    [BLOCK_4X4, BLOCK_8X8, BLOCK_16X16, BLOCK_32X32, BLOCK_64X64, BLOCK_128X128],
    [BLOCK_INVALID, BLOCK_8X4, BLOCK_16X8, BLOCK_32X16, BLOCK_64X32, BLOCK_128X64],
    [BLOCK_INVALID, BLOCK_4X8, BLOCK_8X16, BLOCK_16X32, BLOCK_32X64, BLOCK_64X128],
    [BLOCK_INVALID, BLOCK_4X4, BLOCK_8X8, BLOCK_16X16, BLOCK_32X32, BLOCK_64X64],
    [BLOCK_INVALID, BLOCK_INVALID, BLOCK_16X4, BLOCK_32X8, BLOCK_64X16, BLOCK_INVALID],
    [BLOCK_INVALID, BLOCK_INVALID, BLOCK_4X16, BLOCK_8X32, BLOCK_16X64, BLOCK_INVALID],
];

/// `Partition_Subsize` for a square block of `4 << log2` samples a side.
pub fn partition_subsize(partition: usize, log2: usize) -> usize {
    let row = match partition {
        PARTITION_HORZ_A | PARTITION_HORZ_B => PARTITION_HORZ,
        PARTITION_VERT_A | PARTITION_VERT_B => PARTITION_VERT,
        PARTITION_HORZ_4 => 4,
        PARTITION_VERT_4 => 5,
        plain => plain,
    };
    PARTITION_SUBSIZE[row][log2]
}

/// `Subsampled_Size` (5.11.38): the size of the chroma part of a block, or
/// `BLOCK_INVALID`.
pub fn subsampled_size(size: usize, sub_x: bool, sub_y: bool) -> usize {
    // Rows: 4:4:4 needs none; 4:2:2 halves the width; 4:2:0 halves both.
    const HALF_WIDTH: [usize; 22] = [
        BLOCK_4X4, BLOCK_INVALID, BLOCK_4X4, BLOCK_4X8, BLOCK_INVALID, BLOCK_8X8, BLOCK_8X16,
        BLOCK_INVALID, BLOCK_16X16, BLOCK_16X32, BLOCK_INVALID, BLOCK_32X32, BLOCK_32X64,
        BLOCK_INVALID, BLOCK_64X64, BLOCK_64X128, BLOCK_INVALID, BLOCK_8X4, BLOCK_INVALID,
        BLOCK_16X8, BLOCK_INVALID, BLOCK_32X16,
    ];
    const HALF_BOTH: [usize; 22] = [
        BLOCK_4X4, BLOCK_4X4, BLOCK_4X4, BLOCK_4X4, BLOCK_4X8, BLOCK_8X4, BLOCK_8X8, BLOCK_8X16,
        BLOCK_16X8, BLOCK_16X16, BLOCK_16X32, BLOCK_32X16, BLOCK_32X32, BLOCK_32X64, BLOCK_64X32,
        BLOCK_64X64, BLOCK_4X8, BLOCK_8X4, BLOCK_4X16, BLOCK_16X4, BLOCK_8X32, BLOCK_32X8,
    ];
    match (sub_x, sub_y) {
        (false, _) => size,
        (true, false) => HALF_WIDTH[size],
        (true, true) => HALF_BOTH[size],
    }
}

/// Transform sizes (6.10.16).
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_64X64: usize = 4;
pub const TX_4X8: usize = 5;
pub const TX_8X4: usize = 6;
pub const TX_8X16: usize = 7;
pub const TX_16X8: usize = 8;
pub const TX_16X32: usize = 9;
pub const TX_32X16: usize = 10;
pub const TX_32X64: usize = 11;
pub const TX_64X32: usize = 12;
pub const TX_4X16: usize = 13;
pub const TX_16X4: usize = 14;
pub const TX_8X32: usize = 15;
pub const TX_32X8: usize = 16;
pub const TX_16X64: usize = 17;
pub const TX_64X16: usize = 18;
pub const TX_SIZES_ALL: usize = 19;

/// `Tx_Width_Log2` (9.3).
pub const TX_WIDTH_LOG2: [u8; TX_SIZES_ALL] =
    [2, 3, 4, 5, 6, 2, 3, 3, 4, 4, 5, 5, 6, 2, 4, 3, 5, 4, 6];
/// `Tx_Height_Log2` (9.3).
pub const TX_HEIGHT_LOG2: [u8; TX_SIZES_ALL] =
    [2, 3, 4, 5, 6, 3, 2, 4, 3, 5, 4, 6, 5, 4, 2, 5, 3, 6, 4];

/// `Tx_Width` and `Tx_Height` in units of 4 samples.
pub fn tx_size4(tx: usize) -> (usize, usize) {
    (1 << (TX_WIDTH_LOG2[tx] - 2), 1 << (TX_HEIGHT_LOG2[tx] - 2))
}

/// `Tx_Size_Sqr` (9.3): the square size of the shorter side.
pub fn tx_size_sqr(tx: usize) -> usize {
    usize::from(TX_WIDTH_LOG2[tx].min(TX_HEIGHT_LOG2[tx])) - 2
}

/// `Tx_Size_Sqr_Up` (9.3): the square size of the longer side.
pub fn tx_size_sqr_up(tx: usize) -> usize {
    usize::from(TX_WIDTH_LOG2[tx].max(TX_HEIGHT_LOG2[tx])) - 2
}

/// `Split_Tx_Size` (9.3).
pub const SPLIT_TX_SIZE: [usize; TX_SIZES_ALL] = [
    TX_4X4, TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_16X16, TX_16X16,
    TX_32X32, TX_32X32, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32, TX_32X16,
];

/// `Max_Tx_Size_Rect` (9.3).
pub const MAX_TX_SIZE_RECT: [usize; 22] = [
    TX_4X4, TX_4X8, TX_8X4, TX_8X8, TX_8X16, TX_16X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
    TX_32X64, TX_64X32, TX_64X64, TX_64X64, TX_64X64, TX_64X64, TX_4X16, TX_16X4, TX_8X32,
    TX_32X8, TX_16X64, TX_64X16,
];

/// `Max_Tx_Depth` (5.11.15).
pub const MAX_TX_DEPTH: [u8; 22] =
    [0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 2, 2, 3, 3, 4, 4];

/// `find_tx_size()` (5.11.36) for sides of `4 << w` and `4 << h` samples.
pub fn find_tx_size(w: u8, h: u8) -> usize {
    (0..TX_SIZES_ALL)
        .find(|&tx| (TX_WIDTH_LOG2[tx], TX_HEIGHT_LOG2[tx]) == (w + 2, h + 2))
        .unwrap_or(TX_64X64)
}

/// `get_tx_size()` (5.11.37) for a chroma block of the given size: the
/// largest transform, but none of 64 samples.
pub fn chroma_tx_size(size: usize) -> usize {
    match MAX_TX_SIZE_RECT[size] {
        TX_16X64 => TX_16X32,
        TX_64X16 => TX_32X16,
        TX_64X64 | TX_32X64 | TX_64X32 => TX_32X32,
        tx => tx,
    }
}

/// Intra prediction modes (6.10.6). The directional ones that no code names
/// are `D45_PRED` 3, `D135_PRED` 4, `D113_PRED` 5 and `D203_PRED` 7.
pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const D157_PRED: u8 = 6;
pub const D67_PRED: u8 = 8;
pub const SMOOTH_PRED: u8 = 9;
pub const SMOOTH_V_PRED: u8 = 10;
pub const SMOOTH_H_PRED: u8 = 11;
pub const PAETH_PRED: u8 = 12;
pub const UV_CFL_PRED: u8 = 13;

/// Inter prediction modes (6.10.22). `y_mode` holds them after the intra
/// modes, the first six for one vector and one `GLOBALMV` for each list.
pub const NEARESTMV: u8 = 14;
pub const NEARMV: u8 = 15;
pub const GLOBALMV: u8 = 16;
pub const NEWMV: u8 = 17;
pub const NEAREST_NEARESTMV: u8 = 18;
pub const NEAR_NEARMV: u8 = 19;
pub const NEAREST_NEWMV: u8 = 20;
pub const NEW_NEARESTMV: u8 = 21;
pub const NEAR_NEWMV: u8 = 22;
pub const NEW_NEARMV: u8 = 23;
pub const GLOBAL_GLOBALMV: u8 = 24;
pub const NEW_NEWMV: u8 = 25;

/// `get_mode()` (5.11.30): how each vector of a block is coded, as one of
/// the four modes for a single vector.
pub fn mode_of_list(y_mode: u8, list: usize) -> u8 {
    match y_mode {
        NEAREST_NEARESTMV => [NEARESTMV, NEARESTMV][list],
        NEAR_NEARMV => [NEARMV, NEARMV][list],
        NEAREST_NEWMV => [NEARESTMV, NEWMV][list],
        NEW_NEARESTMV => [NEWMV, NEARESTMV][list],
        NEAR_NEWMV => [NEARMV, NEWMV][list],
        NEW_NEARMV => [NEWMV, NEARMV][list],
        GLOBAL_GLOBALMV => [GLOBALMV, GLOBALMV][list],
        NEW_NEWMV => [NEWMV, NEWMV][list],
        single => single,
    }
}

/// `has_newmv()` (7.10.2.9): whether a vector of the block is coded with a
/// difference.
pub fn has_newmv(y_mode: u8) -> bool {
    matches!(
        y_mode,
        NEWMV | NEAREST_NEWMV | NEW_NEARESTMV | NEAR_NEWMV | NEW_NEARMV | NEW_NEWMV
    )
}

/// Interpolation filters (6.8.9), `SWITCHABLE` only in a frame header.
pub const EIGHTTAP: u8 = 0;
pub const EIGHTTAP_SHARP: u8 = 2;
pub const BILINEAR: u8 = 3;
pub const SWITCHABLE: u32 = 4;

/// `is_directional_mode()` (5.11.44).
pub fn is_directional_mode(mode: u8) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

/// `Mode_To_Angle` (9.3).
pub const MODE_TO_ANGLE: [i32; 13] = [0, 90, 180, 45, 135, 113, 157, 203, 67, 0, 0, 0, 0];

/// `Intra_Mode_Context` (8.3.2).
pub const INTRA_MODE_CONTEXT: [u8; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];

/// Transform types (3). The first name is that of the columns.
pub const DCT_DCT: u8 = 0;
pub const ADST_DCT: u8 = 1;
pub const DCT_ADST: u8 = 2;
pub const ADST_ADST: u8 = 3;
pub const FLIPADST_DCT: u8 = 4;
pub const DCT_FLIPADST: u8 = 5;
pub const FLIPADST_FLIPADST: u8 = 6;
pub const ADST_FLIPADST: u8 = 7;
pub const FLIPADST_ADST: u8 = 8;
pub const IDTX: u8 = 9;
pub const V_DCT: u8 = 10;
pub const H_DCT: u8 = 11;
pub const V_ADST: u8 = 12;
pub const H_ADST: u8 = 13;
pub const V_FLIPADST: u8 = 14;
pub const H_FLIPADST: u8 = 15;

/// `Mode_To_Txfm` (9.3), by chroma mode.
pub const MODE_TO_TXFM: [u8; 14] = [
    DCT_DCT, ADST_DCT, DCT_ADST, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST, DCT_ADST, ADST_DCT,
    ADST_ADST, ADST_DCT, DCT_ADST, ADST_ADST, DCT_DCT,
];

/// `Filter_Intra_Mode_To_Intra_Dir` (8.3.2).
pub const FILTER_INTRA_MODE_TO_INTRA_DIR: [u8; 5] = [DC_PRED, V_PRED, H_PRED, D157_PRED, DC_PRED];

/// `Tx_Type_Intra_Inv_Set1` and `_Set2` (5.11.47).
pub const TX_TYPE_INTRA_INV_SET1: [u8; 7] =
    [IDTX, DCT_DCT, V_DCT, H_DCT, ADST_ADST, ADST_DCT, DCT_ADST];
pub const TX_TYPE_INTRA_INV_SET2: [u8; 5] = [IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST];
/// `Tx_Type_Inter_Inv_Set1` to `_Set3` (5.11.47).
pub const TX_TYPE_INTER_INV_SET1: [u8; 16] = [
    IDTX, V_DCT, H_DCT, V_ADST, H_ADST, V_FLIPADST, H_FLIPADST, DCT_DCT, ADST_DCT, DCT_ADST,
    FLIPADST_DCT, DCT_FLIPADST, ADST_ADST, FLIPADST_FLIPADST, ADST_FLIPADST, FLIPADST_ADST,
];
pub const TX_TYPE_INTER_INV_SET2: [u8; 12] = [
    IDTX, V_DCT, H_DCT, DCT_DCT, ADST_DCT, DCT_ADST, FLIPADST_DCT, DCT_FLIPADST, ADST_ADST,
    FLIPADST_FLIPADST, ADST_FLIPADST, FLIPADST_ADST,
];
pub const TX_TYPE_INTER_INV_SET3: [u8; 2] = [IDTX, DCT_DCT];

/// The transform types a transform size can have: `get_tx_set()` (5.11.48).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxSet {
    DctOnly,
    Intra1,
    Intra2,
    Inter1,
    Inter2,
    Inter3,
}

impl TxSet {
    pub fn of(tx: usize, is_inter: bool, reduced: bool) -> TxSet {
        let (small, large) = (tx_size_sqr(tx), tx_size_sqr_up(tx));
        match (is_inter, large) {
            (_, TX_64X64) => TxSet::DctOnly,
            (true, _) if reduced || large == TX_32X32 => TxSet::Inter3,
            (true, _) if small == TX_16X16 => TxSet::Inter2,
            (true, _) => TxSet::Inter1,
            (false, TX_32X32) => TxSet::DctOnly,
            (false, _) if reduced || small == TX_16X16 => TxSet::Intra2,
            (false, _) => TxSet::Intra1,
        }
    }

    /// `is_tx_type_in_set()` (5.11.40).
    pub fn has(self, tx_type: u8) -> bool {
        match self {
            TxSet::DctOnly => tx_type == DCT_DCT,
            TxSet::Intra1 => tx_type <= ADST_ADST || (IDTX..=H_DCT).contains(&tx_type),
            TxSet::Intra2 => tx_type <= ADST_ADST || tx_type == IDTX,
            TxSet::Inter1 => true,
            TxSet::Inter2 => tx_type <= H_DCT,
            TxSet::Inter3 => tx_type == DCT_DCT || tx_type == IDTX,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_sizes_are_the_halves_that_exist() {
        for size in 0..BLOCK_INVALID {
            let (w, h) = block_size4(size);
            assert_eq!(subsampled_size(size, false, false), size);
            let both = subsampled_size(size, true, true);
            assert_eq!(block_size4(both), ((w / 2).max(1), (h / 2).max(1)), "size {size}");
            let half = subsampled_size(size, true, false);
            // Half the width of a tall block is a shape AV1 does not have.
            if half == BLOCK_INVALID {
                assert!(h > w, "size {size}");
            } else {
                assert_eq!(block_size4(half), ((w / 2).max(1), h), "size {size}");
            }
        }
    }

    #[test]
    fn transform_splits_halve_the_longer_side() {
        for (tx, &split) in SPLIT_TX_SIZE.iter().enumerate().skip(1) {
            let (w, h) = tx_size4(tx);
            let half = if w == h { (w / 2, h / 2) } else { (w.min(2 * h), h.min(2 * w)) };
            let half = match half {
                (a, b) if (a, b) == (w, h) => (w.min(h), w.min(h)),
                other => other,
            };
            assert_eq!(tx_size4(split), half, "size {tx}");
        }
    }

    #[test]
    fn transform_sets_follow_size_and_prediction() {
        assert_eq!(TxSet::of(TX_64X16, true, false), TxSet::DctOnly);
        assert_eq!(TxSet::of(TX_8X32, false, false), TxSet::DctOnly);
        assert_eq!(TxSet::of(TX_8X32, true, false), TxSet::Inter3);
        assert_eq!(TxSet::of(TX_16X16, false, false), TxSet::Intra2);
        assert_eq!(TxSet::of(TX_16X8, false, false), TxSet::Intra1);
        assert_eq!(TxSet::of(TX_16X8, false, true), TxSet::Intra2);
        assert_eq!(TxSet::of(TX_16X16, true, false), TxSet::Inter2);
        assert_eq!(TxSet::of(TX_4X16, true, false), TxSet::Inter1);
        assert_eq!(TxSet::of(TX_4X4, true, true), TxSet::Inter3);
    }
}
