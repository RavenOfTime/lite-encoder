//! The context variables of slice data and their start values.
//!
//! Written from ITU-T H.265 (09/2023), clause 9.3.2.2 and tables 9-4 to
//! 9-37. Elements that only screen content coding uses (tables 9-38 to 9-42)
//! are left out, because pictures with those tools are refused.
//!
//! The elements of the range extension have a structure of their own,
//! [`ExtendedContexts`], which is part of [`Extended`].

use crate::codec::h264::cabac::Context;
use crate::codec::h265::slice::{SLICE_B, SLICE_P};

/// `initType` (equation 9-7).
pub fn init_type(slice_type: u8, cabac_init_flag: u8) -> usize {
    match (slice_type, cabac_init_flag) {
        (SLICE_P, 0) | (SLICE_B, 1..) => 1,
        (SLICE_P, _) | (SLICE_B, _) => 2,
        _ => 0,
    }
}

/// `pStateIdx` and `valMps` for an `initValue` (equations 9-4 to 9-6).
fn start_state(init_value: u8, slice_qp_y: i32) -> Context {
    let (slope_idx, offset_idx) = (i32::from(init_value >> 4), i32::from(init_value & 15));
    let m = slope_idx * 5 - 45;
    let n = (offset_idx << 3) - 16;
    let pre_ctx_state = (((m * slice_qp_y.clamp(0, 51)) >> 4) + n).clamp(1, 126);
    if pre_ctx_state <= 63 {
        Context { state: (63 - pre_ctx_state) as u8, mps: 0 }
    } else {
        Context { state: (pre_ctx_state - 64) as u8, mps: 1 }
    }
}

/// Declares [`Contexts`] or [`ExtendedContexts`]: for each syntax element its number of context
/// variables per `initType`, and their `initValue`s for `initType` 0, 1
/// and 2, split up as table 9-4 says.
macro_rules! contexts {
    (
        $(#[$struct_doc:meta])* $struct:ident:
        $($(#[$doc:meta])* $name:ident: $count:literal = [$($values:expr),* $(,)?];)*
    ) => {
        $(#[$struct_doc])*
        #[derive(Clone)]
        pub struct $struct {
            $($(#[$doc])* pub $name: [Context; $count],)*
        }

        impl $struct {
            /// The start values for one `initType` and `SliceQpY`.
            pub fn new(init_type: usize, slice_qp_y: i32) -> $struct {
                $struct {
                    $($name: {
                        const VALUES: [[u8; $count]; 3] = [$($values),*];
                        VALUES[init_type].map(|value| start_state(value, slice_qp_y))
                    },)*
                }
            }

            /// Name and `initValue`s of every element.
            #[cfg(test)]
            fn tables() -> Vec<(&'static str, [Vec<u8>; 3])> {
                vec![$((stringify!($name), [$($values.to_vec()),*]),)*]
            }
        }
    };
}

/// Stands where table 9-4 has no entry: the element does not occur in I
/// slices.
const NONE: u8 = 154;

contexts! {
    /// All context variables of a slice, one array per syntax element. `ctxInc`
    /// indexes the array.
    Contexts:
    /// `sao_merge_left_flag` and `sao_merge_up_flag`, table 9-5.
    sao_merge_flag: 1 = [[153], [153], [153]];
    /// `sao_type_idx_luma` and `sao_type_idx_chroma`, table 9-6.
    sao_type_idx: 1 = [[200], [185], [160]];
    /// Table 9-7.
    split_cu_flag: 3 = [[139, 141, 157], [107, 139, 126], [107, 139, 126]];
    /// Table 9-8.
    cu_transquant_bypass_flag: 1 = [[154], [154], [154]];
    /// Table 9-9.
    cu_skip_flag: 3 = [[NONE; 3], [197, 185, 201], [197, 185, 201]];
    /// Table 9-10.
    pred_mode_flag: 1 = [[NONE], [149], [134]];
    /// Table 9-11. I slices have only the first.
    part_mode: 4 = [[184, NONE, NONE, NONE], [154, 139, 154, 154], [154, 139, 154, 154]];
    /// Table 9-12.
    prev_intra_luma_pred_flag: 1 = [[184], [154], [183]];
    /// Table 9-13.
    intra_chroma_pred_mode: 1 = [[63], [152], [152]];
    /// Table 9-14.
    rqt_root_cbf: 1 = [[NONE], [79], [79]];
    /// Table 9-15.
    merge_flag: 1 = [[NONE], [110], [154]];
    /// Table 9-16.
    merge_idx: 1 = [[NONE], [122], [137]];
    /// Table 9-17.
    inter_pred_idc: 5 = [[NONE; 5], [95, 79, 63, 31, 31], [95, 79, 63, 31, 31]];
    /// `ref_idx_l0` and `ref_idx_l1`, table 9-18.
    ref_idx: 2 = [[NONE; 2], [153, 153], [153, 153]];
    /// `mvp_l0_flag` and `mvp_l1_flag`, table 9-19.
    mvp_flag: 1 = [[NONE], [168], [168]];
    /// Table 9-20.
    split_transform_flag: 3 = [[153, 138, 138], [124, 138, 94], [224, 167, 122]];
    /// Table 9-21.
    cbf_luma: 2 = [[111, 141], [153, 111], [153, 111]];
    /// `cbf_cb` and `cbf_cr`, table 9-22: entries 0 to 11, and 12 to 14 as
    /// the fifth of each type.
    cbf_chroma: 5 = [[94, 138, 182, 154, 154], [149, 107, 167, 154, 154], [149, 92, 167, 154, 154]];
    /// Table 9-23, entries 0 and 2.
    abs_mvd_greater0_flag: 1 = [[NONE], [140], [169]];
    /// Table 9-23, entries 1 and 3.
    abs_mvd_greater1_flag: 1 = [[NONE], [198], [198]];
    /// Table 9-24.
    cu_qp_delta_abs: 2 = [[154, 154], [154, 154], [154, 154]];
    /// Table 9-25: luma, then both chroma components.
    transform_skip_flag: 2 = [[139, 139], [139, 139], [139, 139]];
    /// Table 9-26: 15 for luma, then 3 for chroma.
    last_sig_coeff_x_prefix: 18 = [LAST_PREFIX[0], LAST_PREFIX[1], LAST_PREFIX[2]];
    /// Table 9-27, which has the same values as table 9-26.
    last_sig_coeff_y_prefix: 18 = [LAST_PREFIX[0], LAST_PREFIX[1], LAST_PREFIX[2]];
    /// Table 9-28: 2 for luma, then 2 for chroma.
    coded_sub_block_flag: 4 = [[91, 171, 134, 141], [121, 140, 61, 154], [121, 140, 61, 154]];
    /// Table 9-29: 27 for luma, then 15 for chroma.
    sig_coeff_flag: 42 = [SIG_COEFF[0], SIG_COEFF[1], SIG_COEFF[2]];
    /// Table 9-30: 16 for luma, then 8 for chroma.
    coeff_abs_level_greater1_flag: 24 = [GREATER1[0], GREATER1[1], GREATER1[2]];
    /// Table 9-31: 4 for luma, then 2 for chroma.
    coeff_abs_level_greater2_flag: 6 = [
        [138, 153, 136, 167, 152, 152],
        [107, 167, 91, 122, 107, 167],
        [107, 167, 91, 107, 107, 167],
    ];
}

contexts! {
    /// The context variables that only pictures with tools of the range
    /// extension have besides.
    ExtendedContexts:
    /// Table 9-29, entries 126 to 131: `sigCtx` of blocks without a transform,
    /// for luma and for chroma (equation 9-44).
    sig_coeff_flag: 2 = [[141, 111], [140, 140], [140, 140]];
    /// Table 9-32: luma, then both chroma components.
    explicit_rdpcm_flag: 2 = [[NONE; 2], [139, 139], [139, 139]];
    /// Table 9-33, the same way.
    explicit_rdpcm_dir_flag: 2 = [[NONE; 2], [139, 139], [139, 139]];
    /// Table 9-34.
    cu_chroma_qp_offset_flag: 1 = [[154], [154], [154]];
    /// Table 9-35.
    cu_chroma_qp_offset_idx: 1 = [[154], [154], [154]];
    /// Table 9-36: 4 for Cb, then 4 for Cr.
    log2_res_scale_abs_plus1: 8 = [[154; 8], [154; 8], [154; 8]];
    /// Table 9-37: Cb, then Cr.
    res_scale_sign_flag: 2 = [[154; 2], [154; 2], [154; 2]];
}

/// What the arithmetic decoder remembers besides [`Contexts`] in pictures with
/// tools of the range extension.
#[derive(Clone)]
pub struct Extended {
    pub contexts: ExtendedContexts,
    /// `StatCoeff` (9.3.4.2.6).
    pub stat_coeff: [u8; 4],
}

impl Extended {
    pub fn new(init_type: usize, slice_qp_y: i32) -> Extended {
        Extended { contexts: ExtendedContexts::new(init_type, slice_qp_y), stat_coeff: [0; 4] }
    }
}

/// Tables 9-26 and 9-27.
const LAST_PREFIX: [[u8; 18]; 3] = [
    [110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63],
    [125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108],
    [125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93],
];

/// Table 9-29, entries 0 to 125.
const SIG_COEFF: [[u8; 42]; 3] = [
    [
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, //
        125, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125, 140, //
        139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
    ],
    [
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, //
        154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 170, //
        153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140,
    ],
    [
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, //
        154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 170, //
        153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
    ],
];

/// Table 9-30.
const GREATER1: [[u8; 24]; 3] = [
    [
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, //
        139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
    ],
    [
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, //
        153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182,
    ],
    [
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, //
        153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
    ],
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::slice::SLICE_I;

    /// Puts the values back into the order of the standard's tables and
    /// compares three figures per table: how many values, their sum, and
    /// the sum of each value times its place (from 1). The figures were
    /// worked out from the text of the standard, not from the constants,
    /// so a wrong, missing or exchanged value shows.
    #[test]
    fn values_add_up_as_in_the_standard() {
        let elements = Contexts::tables();
        let of = |name: &str| -> [Vec<u8>; 3] {
            elements.iter().find(|(n, _)| *n == name).unwrap().1.clone()
        };
        // The whole table: every type in turn, from type `first` on.
        let whole = |name: &str, first: usize| of(name)[first..].concat();
        let part_mode = [of("part_mode")[0][..1].to_vec(), whole("part_mode", 1)].concat();
        let cbf_chroma = [0..4, 4..5]
            .map(|range| of("cbf_chroma").map(|v| v[range.clone()].to_vec()).concat())
            .concat();
        let [greater0, greater1] = ["abs_mvd_greater0_flag", "abs_mvd_greater1_flag"].map(of);
        let abs_mvd = [&greater0[1], &greater1[1], &greater0[2], &greater1[2]].map(|v| v[0]);
        let transform_skip = [0, 1].map(|c| of("transform_skip_flag").map(|v| v[c])).concat();
        let more = ExtendedContexts::tables();
        let of_more = |name: &str| more.iter().find(|(n, _)| *n == name).unwrap().1.concat();
        let sig_coeff = [whole("sig_coeff_flag", 0), of_more("sig_coeff_flag")].concat();
        let expected = [
            ("9-5", whole("sao_merge_flag", 0), 3, 459, 918),
            ("9-6", whole("sao_type_idx", 0), 3, 545, 1050),
            ("9-7", whole("split_cu_flag", 0), 9, 1181, 5766),
            ("9-8", whole("cu_transquant_bypass_flag", 0), 3, 462, 924),
            ("9-9", whole("cu_skip_flag", 1), 6, 1166, 4089),
            ("9-10", whole("pred_mode_flag", 1), 2, 283, 417),
            ("9-11", part_mode, 9, 1386, 6810),
            ("9-12", whole("prev_intra_luma_pred_flag", 0), 3, 521, 1041),
            ("9-13", whole("intra_chroma_pred_mode", 0), 3, 367, 823),
            ("9-14", whole("rqt_root_cbf", 1), 2, 158, 237),
            ("9-15", whole("merge_flag", 1), 2, 264, 418),
            ("9-16", whole("merge_idx", 1), 2, 259, 396),
            ("9-17", whole("inter_pred_idc", 1), 10, 598, 2937),
            ("9-18", whole("ref_idx", 1), 4, 612, 1530),
            ("9-19", whole("mvp_flag", 1), 2, 336, 504),
            ("9-20", whole("split_transform_flag", 0), 9, 1298, 6595),
            ("9-21", whole("cbf_luma", 0), 6, 780, 2727),
            ("9-22", cbf_chroma, 15, 2169, 17734),
            ("9-23", abs_mvd.to_vec(), 4, 705, 1835),
            ("9-24", whole("cu_qp_delta_abs", 0), 6, 924, 3234),
            ("9-25", transform_skip, 6, 834, 2919),
            ("9-26", whole("last_sig_coeff_x_prefix", 0), 54, 5985, 160394),
            ("9-27", whole("last_sig_coeff_y_prefix", 0), 54, 5985, 160394),
            ("9-28", whole("coded_sub_block_flag", 0), 12, 1489, 9511),
            ("9-29", sig_coeff, 132, 18785, 1275060),
            ("9-30", whole("coeff_abs_level_greater1_flag", 0), 72, 11106, 417295),
            ("9-31", whole("coeff_abs_level_greater2_flag", 0), 18, 2405, 22128),
        ];
        // Table 9-23 is two elements.
        assert_eq!(expected.len() + 1, elements.len());
        // All values of these tables are the same.
        for (name, count, value) in [
            ("explicit_rdpcm_flag", 2, 139),
            ("explicit_rdpcm_dir_flag", 2, 139),
            ("cu_chroma_qp_offset_flag", 1, 154),
            ("cu_chroma_qp_offset_idx", 1, 154),
            ("log2_res_scale_abs_plus1", 8, 154),
            ("res_scale_sign_flag", 2, 154),
        ] {
            assert!(of_more(name)[2 * count..].iter().all(|&v| v == value), "{name}");
            assert_eq!(of_more(name).len(), 3 * count, "{name}");
        }
        for (table, values, count, sum, weighted) in expected {
            let values: Vec<usize> = values.into_iter().map(usize::from).collect();
            assert_eq!(values.len(), count, "table {table}");
            assert_eq!(values.iter().sum::<usize>(), sum, "table {table}");
            let by_place = values.iter().enumerate().map(|(i, v)| (i + 1) * v).sum::<usize>();
            assert_eq!(by_place, weighted, "table {table}");
        }
    }

    #[test]
    fn start_states_follow_the_equations() {
        // initValue 154: slopeIdx 9 and offsetIdx 10, so m is 0, n is 64:
        // the most uncertain state at every QP.
        for qp in [-5, 0, 26, 51, 60] {
            assert_eq!(start_state(154, qp), Context { state: 0, mps: 1 });
        }
        // initValue 63: m = 3 * 5 - 45 = -30, n = 15 * 8 - 16 = 104. At QP
        // 32 that is 104 - 60 = 44, and at QP 51 104 - 96 = 8.
        assert_eq!(start_state(63, 32), Context { state: 19, mps: 0 });
        assert_eq!(start_state(63, 51), Context { state: 55, mps: 0 });
        assert_eq!(start_state(63, 63), start_state(63, 51));
        // initValue 227: m = 25, n = 8; at QP 0 that is 8, below 64.
        assert_eq!(start_state(227, 0), Context { state: 55, mps: 0 });
        assert_eq!(start_state(227, 51), Context { state: 23, mps: 1 });
        // Clipped at 126: initValue 0xFF at QP 51 is 95 + 104.
        assert_eq!(start_state(0xFF, 51), Context { state: 62, mps: 1 });
    }

    #[test]
    fn cabac_init_flag_exchanges_the_p_and_b_tables() {
        assert_eq!(init_type(SLICE_I, 0), 0);
        assert_eq!(init_type(SLICE_I, 1), 0);
        assert_eq!((init_type(SLICE_P, 0), init_type(SLICE_P, 1)), (1, 2));
        assert_eq!((init_type(SLICE_B, 0), init_type(SLICE_B, 1)), (2, 1));
    }
}
