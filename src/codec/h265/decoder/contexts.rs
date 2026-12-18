//! H.265 CABAC context tables and initialisation, spec 9.3.1 and 9.3.2.2.
//!
//! The arithmetic engine and the [`Context`] state itself come from H.264's
//! CABAC module unchanged. Only the context counts, the per-element context
//! bases and the initialisation values (spec table 9-6, typed in from
//! ffmpeg's `cabac.c` in our own layout) are H.265's own.

use crate::codec::h264::cabac::Context;

/// Width of the context arrays; the context bases use 0 to 178 and the rest
/// match ffmpeg's array width and are never addressed.
pub const NUM_CONTEXTS: usize = 199;

/// ctxIdx base for `sao_merge_flag`.
pub const SAO_MERGE_FLAG: usize = 0;
/// ctxIdx base for `sao_type_idx`.
pub const SAO_TYPE_IDX: usize = 1;
/// ctxIdx base for `sao_eo_class`.
pub const SAO_EO_CLASS: usize = 2;
/// ctxIdx base for `sao_band_position`.
pub const SAO_BAND_POSITION: usize = 2;
/// ctxIdx base for `sao_offset_abs`.
pub const SAO_OFFSET_ABS: usize = 2;
/// ctxIdx base for `sao_offset_sign`.
pub const SAO_OFFSET_SIGN: usize = 2;
/// ctxIdx base for `end_of_slice_flag`.
pub const END_OF_SLICE_FLAG: usize = 2;
/// ctxIdx base for `split_coding_unit_flag`.
pub const SPLIT_CODING_UNIT_FLAG: usize = 2;
/// ctxIdx base for `cu_transquant_bypass_flag`.
pub const CU_TRANSQUANT_BYPASS_FLAG: usize = 5;
/// ctxIdx base for `skip_flag`.
pub const SKIP_FLAG: usize = 6;
/// ctxIdx base for `cu_qp_delta`.
pub const CU_QP_DELTA: usize = 9;
/// ctxIdx base for `pred_mode_flag`.
pub const PRED_MODE_FLAG: usize = 12;
/// ctxIdx base for `part_mode`.
pub const PART_MODE: usize = 13;
/// ctxIdx base for `pcm_flag`.
pub const PCM_FLAG: usize = 17;
/// ctxIdx base for `prev_intra_luma_pred_flag`.
pub const PREV_INTRA_LUMA_PRED_FLAG: usize = 17;
/// ctxIdx base for `mpm_idx`.
pub const MPM_IDX: usize = 18;
/// ctxIdx base for `rem_intra_luma_pred_mode`.
pub const REM_INTRA_LUMA_PRED_MODE: usize = 18;
/// ctxIdx base for `intra_chroma_pred_mode`.
pub const INTRA_CHROMA_PRED_MODE: usize = 18;
/// ctxIdx base for `merge_flag`.
pub const MERGE_FLAG: usize = 20;
/// ctxIdx base for `merge_idx`.
pub const MERGE_IDX: usize = 21;
/// ctxIdx base for `inter_pred_idc`.
pub const INTER_PRED_IDC: usize = 22;
/// ctxIdx base for `ref_idx_l0`.
pub const REF_IDX_L0: usize = 27;
/// ctxIdx base for `ref_idx_l1`.
pub const REF_IDX_L1: usize = 29;
/// ctxIdx base for `abs_mvd_greater0_flag`.
pub const ABS_MVD_GREATER0_FLAG: usize = 31;
/// ctxIdx base for `abs_mvd_greater1_flag`.
pub const ABS_MVD_GREATER1_FLAG: usize = 33;
/// ctxIdx base for `abs_mvd_minus2`.
pub const ABS_MVD_MINUS2: usize = 35;
/// ctxIdx base for `mvd_sign_flag`.
pub const MVD_SIGN_FLAG: usize = 35;
/// ctxIdx base for `mvp_lx_flag`.
pub const MVP_LX_FLAG: usize = 35;
/// ctxIdx base for `no_residual_data_flag`.
pub const NO_RESIDUAL_DATA_FLAG: usize = 36;
/// ctxIdx base for `split_transform_flag`.
pub const SPLIT_TRANSFORM_FLAG: usize = 37;
/// ctxIdx base for `cbf_luma`.
pub const CBF_LUMA: usize = 40;
/// ctxIdx base for `cbf_cb_cr`.
pub const CBF_CB_CR: usize = 42;
/// ctxIdx base for `transform_skip_flag`.
pub const TRANSFORM_SKIP_FLAG: usize = 47;
/// ctxIdx base for `explicit_rdpcm_flag`.
pub const EXPLICIT_RDPCM_FLAG: usize = 49;
/// ctxIdx base for `explicit_rdpcm_dir_flag`.
pub const EXPLICIT_RDPCM_DIR_FLAG: usize = 51;
/// ctxIdx base for `last_significant_coeff_x_prefix`.
pub const LAST_SIGNIFICANT_COEFF_X_PREFIX: usize = 53;
/// ctxIdx base for `last_significant_coeff_y_prefix`.
pub const LAST_SIGNIFICANT_COEFF_Y_PREFIX: usize = 71;
/// ctxIdx base for `last_significant_coeff_x_suffix`.
pub const LAST_SIGNIFICANT_COEFF_X_SUFFIX: usize = 89;
/// ctxIdx base for `last_significant_coeff_y_suffix`.
pub const LAST_SIGNIFICANT_COEFF_Y_SUFFIX: usize = 89;
/// ctxIdx base for `significant_coeff_group_flag`.
pub const SIGNIFICANT_COEFF_GROUP_FLAG: usize = 89;
/// ctxIdx base for `significant_coeff_flag`.
pub const SIGNIFICANT_COEFF_FLAG: usize = 93;
/// ctxIdx base for `coeff_abs_level_greater1_flag`.
pub const COEFF_ABS_LEVEL_GREATER1_FLAG: usize = 137;
/// ctxIdx base for `coeff_abs_level_greater2_flag`.
pub const COEFF_ABS_LEVEL_GREATER2_FLAG: usize = 161;
/// ctxIdx base for `coeff_abs_level_remaining`.
pub const COEFF_ABS_LEVEL_REMAINING: usize = 167;
/// ctxIdx base for `coeff_sign_flag`.
pub const COEFF_SIGN_FLAG: usize = 167;
/// ctxIdx base for `log2_res_scale_abs`.
pub const LOG2_RES_SCALE_ABS: usize = 167;
/// ctxIdx base for `res_scale_sign_flag`.
pub const RES_SCALE_SIGN_FLAG: usize = 175;
/// ctxIdx base for `cu_chroma_qp_offset_flag`.
pub const CU_CHROMA_QP_OFFSET_FLAG: usize = 177;
/// ctxIdx base for `cu_chroma_qp_offset_idx`.
pub const CU_CHROMA_QP_OFFSET_IDX: usize = 178;
/// Context initialisation values for I slices (`init_type` 0), spec table 9-6.
const INIT_VALUES_INTRA: [u16; NUM_CONTEXTS] = [
    153, 200, 139, 141, 157, 154, 154, 154, 154, 154, 154, 154, 154, 184, 154, 154,
    154, 184, 63, 139, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154,
    154, 154, 154, 154, 154, 153, 138, 138, 111, 141, 94, 138, 182, 154, 154, 139,
    139, 139, 139, 139, 139, 110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111,
    143, 127, 111, 79, 108, 123, 63, 110, 110, 124, 125, 140, 153, 125, 127, 140,
    109, 111, 143, 127, 111, 79, 108, 123, 63, 91, 171, 134, 141, 111, 111, 125,
    110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179,
    153, 125, 107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136,
    153, 136, 139, 111, 136, 139, 111, 141, 111, 140, 92, 137, 138, 140, 152, 138,
    139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122,
    197, 138, 153, 136, 167, 152, 152, 154, 154, 154, 154, 154, 154, 154, 154, 154,
    154, 154, 154, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];

/// Context initialisation values for P slices (`init_type` 1).
const INIT_VALUES_P: [u16; NUM_CONTEXTS] = [
    153, 185, 107, 139, 126, 154, 197, 185, 201, 154, 154, 154, 149, 154, 139, 154,
    154, 154, 152, 139, 110, 122, 95, 79, 63, 31, 31, 153, 153, 153, 153, 140,
    198, 140, 198, 168, 79, 124, 138, 94, 153, 111, 149, 107, 167, 154, 154, 139,
    139, 139, 139, 139, 139, 125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110,
    111, 111, 95, 94, 108, 123, 108, 125, 110, 94, 110, 95, 79, 125, 111, 110,
    78, 110, 111, 111, 95, 94, 108, 123, 108, 121, 140, 61, 154, 155, 154, 139,
    153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136,
    153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121,
    167, 151, 183, 140, 151, 183, 140, 140, 140, 154, 196, 196, 167, 154, 152, 167,
    182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137,
    182, 107, 167, 91, 122, 107, 167, 154, 154, 154, 154, 154, 154, 154, 154, 154,
    154, 154, 154, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];

/// Context initialisation values for B slices (`init_type` 2).
const INIT_VALUES_B: [u16; NUM_CONTEXTS] = [
    153, 160, 107, 139, 126, 154, 197, 185, 201, 154, 154, 154, 134, 154, 139, 154,
    154, 183, 152, 139, 154, 137, 95, 79, 63, 31, 31, 153, 153, 153, 153, 169,
    198, 169, 198, 168, 79, 224, 167, 122, 153, 111, 149, 92, 167, 154, 154, 139,
    139, 139, 139, 139, 139, 125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125,
    126, 111, 111, 79, 108, 123, 93, 125, 110, 124, 110, 95, 94, 125, 111, 111,
    79, 125, 126, 111, 111, 79, 108, 123, 93, 121, 140, 61, 154, 170, 154, 139,
    153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136,
    153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121,
    167, 151, 183, 140, 151, 183, 140, 140, 140, 154, 196, 167, 167, 154, 152, 167,
    182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167,
    182, 107, 167, 91, 107, 107, 167, 154, 154, 154, 154, 154, 154, 154, 154, 154,
    154, 154, 154, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
];

/// All adaptive context models for one slice segment.
#[derive(Clone, Copy)]
pub struct Contexts {
    slots: [Context; NUM_CONTEXTS],
}

impl Contexts {
    /// Initialise every context for an I slice at `slice_qp`.
    ///
    /// Spec 9.3.2.2: each value packs `m` and `n` as
    /// `((m + 45) / 5) << 4 | ((n + 16) >> 3)`. Unpack as ffmpeg's
    /// `cabac_init_state` does, then convert to the same
    /// `(pStateIdx, valMPS)` pair the H.264 initialiser produces.
    pub fn new_intra(slice_qp: i32) -> Self {
        Self::init(1, slice_qp)
    }

    fn init(init_type: usize, slice_qp: i32) -> Self {
        let table = match init_type {
            0 => &INIT_VALUES_P,
            2 => &INIT_VALUES_B,
            _ => &INIT_VALUES_INTRA,
        };
        let qp = slice_qp.clamp(0, 51);
        let mut slots = [Context { state: 0, mps: 0 }; NUM_CONTEXTS];
        for (slot, &init_value) in slots.iter_mut().zip(table.iter()) {
            let m = i32::from(init_value >> 4) * 5 - 45;
            let n = (i32::from(init_value & 15) << 3) - 16;
            let pre = (((m * qp) >> 4) + n).clamp(1, 126);
            *slot = if pre <= 63 {
                Context {
                    state: (63 - pre) as u8,
                    mps: 0,
                }
            } else {
                Context {
                    state: (pre - 64) as u8,
                    mps: 1,
                }
            };
        }
        Contexts { slots }
    }

    /// The context at `index`; callers pass a base offset plus its derived
    /// increment.
    #[inline]
    pub fn ctx(&mut self, index: usize) -> &mut Context {
        &mut self.slots[index.min(NUM_CONTEXTS - 1)]
    }
}
