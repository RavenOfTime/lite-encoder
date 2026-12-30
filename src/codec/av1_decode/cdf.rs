//! The CDF arrays a frame adapts: which there are, their first values and the
//! clearing of their counters (`init_non_coeff_cdfs`, `init_coeff_cdfs`,
//! `load_cdfs`, 6.8.2).

use std::hint::black_box;

use super::cdf_tables::*;

/// One CDF array: M - 1 rising values that end with 32768, and how often a
/// symbol was read with it, up to 32 (8.2.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cdf<const M: usize>(pub [u16; M]);

/// Sets the counters of one CDF array, or of every one in an array of them,
/// to zero.
trait ClearCounters {
    fn clear_counters(&mut self);
}

impl Default for Cdfs {
    fn default() -> Self {
        *Cdfs::new(0)
    }
}

impl<const M: usize> ClearCounters for Cdf<M> {
    fn clear_counters(&mut self) {
        self.0[M - 1] = 0;
    }
}

/// The CDF array of four symbols that the most coefficients are read with, in a
/// form that is adapted in one go.
///
/// The first four values are how much is left to 32768 after each symbol, which
/// is 0 for the last one. The fifth one stands for the counter: it moves like
/// the values of the symbols before the one that was read, from
/// [`Fours::UNUSED`] on, and always by something, so it says how often that
/// happened. The rest stays 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(align(16))]
pub struct Fours(pub [u16; 8]);

/// What the values move towards, for each symbol of an array that is new, in use
/// for a while and for long.
#[repr(align(64))]
pub struct Targets([[[i16; 8]; 4]; 3]);

pub static TARGETS: Targets = {
    let mut all = [[[0; 8]; 4]; 3];
    let mut i = 0;
    while i < 3 * 4 * 8 {
        let (stage, symbol, place) = (i / 32, i / 8 % 4, i % 8);
        all[stage][symbol][place] = if place < symbol || place == 4 {
            i16::MIN
        } else {
            (1 << (Fours::RATE + stage as u32)) - 1
        };
        i += 1;
    }
    Targets(all)
};

impl Fours {
    /// The fifth value of an array that no symbol was read with.
    const UNUSED: u16 = 1;
    /// Its values after the symbols from which on the array changes more slowly.
    const SLOWER: [u16; 2] = [Fours::counter(16), Fours::counter(32)];

    /// `rate` for an array that is in use only a short time.
    const RATE: u32 = 5;

    /// The fifth value after `count` symbols.
    const fn counter(count: usize) -> u16 {
        let (mut value, mut i) = (Fours::UNUSED, 0);
        while i < count {
            let stage = if i < 32 { i as u32 / 16 } else { 2 };
            value += (32768 - value) >> (Fours::RATE + stage);
            i += 1;
        }
        value
    }

    fn new(cdf: &Cdf<5>) -> Fours {
        // None of the others is 0, and they stay above it.
        debug_assert!(cdf.0[..3].iter().all(|&value| (1..32768).contains(&value)));
        let [a, b, c, ..] = cdf.0.map(|value| 32768u16.wrapping_sub(value));
        Fours([a, b, c, 0, Fours::UNUSED, 0, 0, 0])
    }

    /// The adaptation at the end of `read_symbol()` (8.2.6). The values of the
    /// symbols before this one move up towards 32768, the others down towards 0,
    /// each by a part of the way that is rounded down.
    ///
    /// Down is `value - (value >> rate)`, which is the same as
    /// `value + ((target - value) >> rate)` with `(1 << rate) - 1` for a target:
    /// a shift rounds numbers below 0 away from it. So all values go the same
    /// way. The differences fit in 16 bits with the sign, since no value that
    /// moves up is 0.
    #[inline(always)]
    pub fn adapt(&mut self, symbol: usize, targets: &Targets) {
        let values = &mut self.0;
        let stage = usize::from(values[4] >= Fours::SLOWER[0])
            + usize::from(values[4] >= Fours::SLOWER[1]);
        let rate = Fours::RATE + stage as u32;
        let targets = &targets.0[stage][symbol & 3];
        // The values were just read one by one. If the compiler could use that,
        // it would go on one by one instead of taking them all at once.
        black_box(());
        let old = *values;
        let mut new = [0; 8];
        for i in 0..8 {
            let way = targets[i].wrapping_sub(old[i] as i16) >> (rate & 15);
            new[i] = old[i].wrapping_add(way as u16);
        }
        *values = new;
    }
}

impl ClearCounters for Fours {
    fn clear_counters(&mut self) {
        self.0[4] = Fours::UNUSED;
    }
}

impl<T: ClearCounters, const N: usize> ClearCounters for [T; N] {
    fn clear_counters(&mut self) {
        self.iter_mut().for_each(T::clear_counters);
    }
}

fn fours<const A: usize, const B: usize, const C: usize>(
    table: &[[[Cdf<5>; A]; B]; C],
) -> [[[Fours; A]; B]; C] {
    table.each_ref().map(|rows| rows.each_ref().map(|row| row.each_ref().map(Fours::new)))
}

/// Defines [`Cdfs`] with a value for each field: the default table, or the
/// default table of the frame's quantizer for the coefficient CDFs.
macro_rules! cdfs {
    (
        $q:ident;
        $( $name:ident: $kind:ty = $value:expr, )*
    ) => {
        /// All CDF arrays of a frame or tile, named after the
        /// specification's arrays.
        #[derive(Clone, PartialEq, Eq)]
        pub struct Cdfs {
            $( pub $name: $kind, )*
        }

        impl Cdfs {
            /// `init_non_coeff_cdfs()` and `init_coeff_cdfs()`.
            pub fn new(base_q_idx: u8) -> Box<Cdfs> {
                let $q = match base_q_idx {
                    0..=20 => 0,
                    21..=60 => 1,
                    61..=120 => 2,
                    _ => 3,
                };
                Box::new(Cdfs { $( $name: $value, )* })
            }

            /// What `load_cdfs()` does after it has copied the arrays.
            pub fn clear_counters(&mut self) {
                $( self.$name.clear_counters(); )*
            }
        }
    };
}

cdfs! {
    q;
    intra_frame_y_mode: [[Cdf<14>; 5]; 5] = DEFAULT_INTRA_FRAME_Y_MODE_CDF,
    y_mode: [Cdf<14>; 4] = DEFAULT_Y_MODE_CDF,
    uv_mode_cfl_not_allowed: [Cdf<14>; 13] = DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
    uv_mode_cfl_allowed: [Cdf<15>; 13] = DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
    angle_delta: [Cdf<8>; 8] = DEFAULT_ANGLE_DELTA_CDF,
    intrabc: Cdf<3> = DEFAULT_INTRABC_CDF,
    partition_w8: [Cdf<5>; 4] = DEFAULT_PARTITION_W8_CDF,
    partition_w16: [Cdf<11>; 4] = DEFAULT_PARTITION_W16_CDF,
    partition_w32: [Cdf<11>; 4] = DEFAULT_PARTITION_W32_CDF,
    partition_w64: [Cdf<11>; 4] = DEFAULT_PARTITION_W64_CDF,
    partition_w128: [Cdf<9>; 4] = DEFAULT_PARTITION_W128_CDF,
    segment_id: [Cdf<9>; 3] = DEFAULT_SEGMENT_ID_CDF,
    segment_id_predicted: [Cdf<3>; 3] = DEFAULT_SEGMENT_ID_PREDICTED_CDF,
    tx_8x8: [Cdf<3>; 3] = DEFAULT_TX_8X8_CDF,
    tx_16x16: [Cdf<4>; 3] = DEFAULT_TX_16X16_CDF,
    tx_32x32: [Cdf<4>; 3] = DEFAULT_TX_32X32_CDF,
    tx_64x64: [Cdf<4>; 3] = DEFAULT_TX_64X64_CDF,
    txfm_split: [Cdf<3>; 21] = DEFAULT_TXFM_SPLIT_CDF,
    filter_intra_mode: Cdf<6> = DEFAULT_FILTER_INTRA_MODE_CDF,
    filter_intra: [Cdf<3>; 22] = DEFAULT_FILTER_INTRA_CDF,
    interp_filter: [Cdf<4>; 16] = DEFAULT_INTERP_FILTER_CDF,
    motion_mode: [Cdf<4>; 22] = DEFAULT_MOTION_MODE_CDF,
    new_mv: [Cdf<3>; 6] = DEFAULT_NEW_MV_CDF,
    zero_mv: [Cdf<3>; 2] = DEFAULT_ZERO_MV_CDF,
    ref_mv: [Cdf<3>; 6] = DEFAULT_REF_MV_CDF,
    compound_mode: [Cdf<9>; 8] = DEFAULT_COMPOUND_MODE_CDF,
    drl_mode: [Cdf<3>; 3] = DEFAULT_DRL_MODE_CDF,
    is_inter: [Cdf<3>; 4] = DEFAULT_IS_INTER_CDF,
    comp_mode: [Cdf<3>; 5] = DEFAULT_COMP_MODE_CDF,
    skip_mode: [Cdf<3>; 3] = DEFAULT_SKIP_MODE_CDF,
    skip: [Cdf<3>; 3] = DEFAULT_SKIP_CDF,
    comp_ref: [[Cdf<3>; 3]; 3] = DEFAULT_COMP_REF_CDF,
    comp_bwd_ref: [[Cdf<3>; 2]; 3] = DEFAULT_COMP_BWD_REF_CDF,
    single_ref: [[Cdf<3>; 6]; 3] = DEFAULT_SINGLE_REF_CDF,
    // The motion vector arrays start with the context: 0 for inter blocks,
    // 1 for intra block copy.
    mv_joint: [Cdf<5>; 2] = [DEFAULT_MV_JOINT_CDF; 2],
    mv_class: [[Cdf<12>; 2]; 2] = [DEFAULT_MV_CLASS_CDF; 2],
    mv_class0_bit: [[Cdf<3>; 2]; 2] = [[DEFAULT_MV_CLASS0_BIT_CDF; 2]; 2],
    mv_fr: [[Cdf<5>; 2]; 2] = [DEFAULT_MV_FR_CDF; 2],
    mv_class0_fr: [[[Cdf<5>; 2]; 2]; 2] = [DEFAULT_MV_CLASS0_FR_CDF; 2],
    mv_class0_hp: [[Cdf<3>; 2]; 2] = [[DEFAULT_MV_CLASS0_HP_CDF; 2]; 2],
    mv_sign: [[Cdf<3>; 2]; 2] = [[DEFAULT_MV_SIGN_CDF; 2]; 2],
    mv_bit: [[[Cdf<3>; 10]; 2]; 2] = [[DEFAULT_MV_BIT_CDF; 2]; 2],
    mv_hp: [[Cdf<3>; 2]; 2] = [[DEFAULT_MV_HP_CDF; 2]; 2],
    palette_y_mode: [[Cdf<3>; 3]; 7] = DEFAULT_PALETTE_Y_MODE_CDF,
    palette_uv_mode: [Cdf<3>; 2] = DEFAULT_PALETTE_UV_MODE_CDF,
    palette_y_size: [Cdf<8>; 7] = DEFAULT_PALETTE_Y_SIZE_CDF,
    palette_uv_size: [Cdf<8>; 7] = DEFAULT_PALETTE_UV_SIZE_CDF,
    palette_size_2_color: [[Cdf<3>; 5]; 2] =
        [DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF, DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF],
    palette_size_3_color: [[Cdf<4>; 5]; 2] =
        [DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF, DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF],
    palette_size_4_color: [[Cdf<5>; 5]; 2] =
        [DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF, DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF],
    palette_size_5_color: [[Cdf<6>; 5]; 2] =
        [DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF, DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF],
    palette_size_6_color: [[Cdf<7>; 5]; 2] =
        [DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF, DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF],
    palette_size_7_color: [[Cdf<8>; 5]; 2] =
        [DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF, DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF],
    palette_size_8_color: [[Cdf<9>; 5]; 2] =
        [DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF, DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF],
    delta_q: Cdf<5> = DEFAULT_DELTA_Q_CDF,
    delta_lf: Cdf<5> = DEFAULT_DELTA_LF_CDF,
    delta_lf_multi: [Cdf<5>; 4] = [DEFAULT_DELTA_LF_CDF; 4],
    intra_tx_type_set1: [[Cdf<8>; 13]; 2] = DEFAULT_INTRA_TX_TYPE_SET1_CDF,
    intra_tx_type_set2: [[Cdf<6>; 13]; 3] = DEFAULT_INTRA_TX_TYPE_SET2_CDF,
    inter_tx_type_set1: [Cdf<17>; 2] = DEFAULT_INTER_TX_TYPE_SET1_CDF,
    inter_tx_type_set2: Cdf<13> = DEFAULT_INTER_TX_TYPE_SET2_CDF,
    inter_tx_type_set3: [Cdf<3>; 4] = DEFAULT_INTER_TX_TYPE_SET3_CDF,
    use_obmc: [Cdf<3>; 22] = DEFAULT_USE_OBMC_CDF,
    inter_intra: [Cdf<3>; 3] = DEFAULT_INTER_INTRA_CDF,
    comp_ref_type: [Cdf<3>; 5] = DEFAULT_COMP_REF_TYPE_CDF,
    cfl_sign: Cdf<9> = DEFAULT_CFL_SIGN_CDF,
    uni_comp_ref: [[Cdf<3>; 3]; 3] = DEFAULT_UNI_COMP_REF_CDF,
    wedge_inter_intra: [Cdf<3>; 22] = DEFAULT_WEDGE_INTER_INTRA_CDF,
    comp_group_idx: [Cdf<3>; 6] = DEFAULT_COMP_GROUP_IDX_CDF,
    compound_idx: [Cdf<3>; 6] = DEFAULT_COMPOUND_IDX_CDF,
    compound_type: [Cdf<3>; 22] = DEFAULT_COMPOUND_TYPE_CDF,
    inter_intra_mode: [Cdf<5>; 3] = DEFAULT_INTER_INTRA_MODE_CDF,
    wedge_index: [Cdf<17>; 22] = DEFAULT_WEDGE_INDEX_CDF,
    cfl_alpha: [Cdf<17>; 6] = DEFAULT_CFL_ALPHA_CDF,
    use_wiener: Cdf<3> = DEFAULT_USE_WIENER_CDF,
    use_sgrproj: Cdf<3> = DEFAULT_USE_SGRPROJ_CDF,
    restoration_type: Cdf<4> = DEFAULT_RESTORATION_TYPE_CDF,
    // The coefficient arrays (init_coeff_cdfs).
    txb_skip: [[Cdf<3>; 13]; 5] = DEFAULT_TXB_SKIP_CDF[q],
    eob_pt_16: [[Cdf<6>; 2]; 2] = DEFAULT_EOB_PT_16_CDF[q],
    eob_pt_32: [[Cdf<7>; 2]; 2] = DEFAULT_EOB_PT_32_CDF[q],
    eob_pt_64: [[Cdf<8>; 2]; 2] = DEFAULT_EOB_PT_64_CDF[q],
    eob_pt_128: [[Cdf<9>; 2]; 2] = DEFAULT_EOB_PT_128_CDF[q],
    eob_pt_256: [[Cdf<10>; 2]; 2] = DEFAULT_EOB_PT_256_CDF[q],
    eob_pt_512: [Cdf<11>; 2] = DEFAULT_EOB_PT_512_CDF[q],
    eob_pt_1024: [Cdf<12>; 2] = DEFAULT_EOB_PT_1024_CDF[q],
    eob_extra: [[[Cdf<3>; 9]; 2]; 5] = DEFAULT_EOB_EXTRA_CDF[q],
    dc_sign: [[Cdf<3>; 3]; 2] = DEFAULT_DC_SIGN_CDF[q],
    coeff_base_eob: [[[Cdf<4>; 4]; 2]; 5] = DEFAULT_COEFF_BASE_EOB_CDF[q],
    coeff_base: [[[Fours; 42]; 2]; 5] = fours(&DEFAULT_COEFF_BASE_CDF[q]),
    coeff_br: [[[Fours; 21]; 2]; 5] = fours(&DEFAULT_COEFF_BR_CDF[q]),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficient_cdfs_follow_the_quantizer() {
        let first = |q| Cdfs::new(q).txb_skip;
        for (q, table) in [(0, 0), (20, 0), (21, 1), (60, 1), (61, 2), (120, 2), (121, 3), (255, 3)]
        {
            assert!(first(q) == DEFAULT_TXB_SKIP_CDF[table], "base_q_idx {q}");
        }
    }

    /// Against the adaptation in the words of the specification, for every array
    /// of the tables and for some that are as extreme as they get.
    #[test]
    fn four_symbols_are_adapted_like_any_others() {
        let mut arrays = vec![Cdf([1, 2, 3, 32768, 0]), Cdf([32765, 32766, 32767, 32768, 0])];
        arrays.extend(DEFAULT_COEFF_BASE_CDF.as_flattened().as_flattened().as_flattened());
        arrays.extend(DEFAULT_COEFF_BR_CDF.as_flattened().as_flattened().as_flattened());
        let mut seed = 1u32;
        for (i, mut plain) in arrays.into_iter().enumerate() {
            let mut fours = Fours::new(&plain);
            for n in 0..100 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                // Some arrays only see the first or the last symbol.
                let symbol = match i % 4 {
                    0 => 0,
                    1 => 3,
                    _ => (seed >> 16) as usize & 3,
                };
                let rate = 5 + usize::from(n > 15) + usize::from(n > 31);
                for (k, value) in plain.0[..3].iter_mut().enumerate() {
                    if k < symbol {
                        *value -= *value >> rate;
                    } else {
                        *value += (32768 - *value) >> rate;
                    }
                }
                fours.adapt(symbol, &TARGETS);
                let left = [0, 1, 2, 3].map(|k| 32768 - plain.0[k]);
                assert_eq!(fours.0[..4], left, "array {i}, symbol {n}");
                assert_eq!(fours.0[4], Fours::counter(n + 1));
                assert_eq!(fours.0[5..], [0; 3]);
            }
        }
    }

    #[test]
    fn loading_clears_every_counter_and_no_probability() {
        let mut cdfs = Cdfs::new(100);
        cdfs.skip[2] = Cdf([100, 32768, 7]);
        cdfs.coeff_br[4][1][20].0[4] = 32;
        cdfs.clear_counters();
        assert_eq!(cdfs.skip[2], Cdf([100, 32768, 0]));
        cdfs.skip[2] = DEFAULT_SKIP_CDF[2];
        assert!(cdfs == Cdfs::new(100));
    }
}
