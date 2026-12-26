//! VP9 probability tables and their adaptation: the frame context saved and
//! loaded by `save_probs`, `load_probs` and `load_probs2` (spec 7.1.2, 7.2),
//! its defaults (10.5), the symbol counts (8.3) and backward adaptation of
//! the coefficient (8.4.1 to 8.4.3) and all other probabilities (8.4.4).

use super::tables::*;

/// Coefficient probabilities: `[txSz][plane > 0][is_inter][band][ctx][node]`.
pub type CoefProbs = CoefTable<u8, 3>;

/// One full set of probabilities (a frame context).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProbContext {
    /// `tx_probs[ maxTxSize ][ ctx ][ node ]`; row 0 is unused.
    pub tx: [[[u8; 3]; 2]; 4],
    pub skip: [u8; 3],
    pub coef: CoefProbs,
    pub partition: [[u8; 3]; 16],
    pub y_mode: [[u8; 9]; 4],
    pub uv_mode: [[u8; 9]; 10],
    pub is_inter: [u8; 4],
    pub comp_mode: [u8; 5],
    pub comp_ref: [u8; 5],
    pub single_ref: [[u8; 2]; 5],
    pub inter_mode: [[u8; 3]; 7],
    pub interp_filter: [[u8; 2]; 4],
    pub mv_joint: [u8; 3],
    pub mv_sign: [u8; 2],
    pub mv_class: [[u8; 10]; 2],
    pub mv_class0_bit: [u8; 2],
    pub mv_bits: [[u8; 10]; 2],
    pub mv_class0_fr: [[[u8; 3]; 2]; 2],
    pub mv_fr: [[u8; 3]; 2],
    pub mv_class0_hp: [u8; 2],
    pub mv_hp: [u8; 2],
}

impl Default for ProbContext {
    /// The default probabilities of spec 10.5.
    fn default() -> Self {
        ProbContext {
            tx: DEFAULT_TX_PROBS,
            skip: DEFAULT_SKIP_PROB,
            coef: DEFAULT_COEF_PROBS,
            partition: DEFAULT_PARTITION_PROBS,
            y_mode: DEFAULT_Y_MODE_PROBS,
            uv_mode: DEFAULT_UV_MODE_PROBS,
            is_inter: DEFAULT_IS_INTER_PROB,
            comp_mode: DEFAULT_COMP_MODE_PROB,
            comp_ref: DEFAULT_COMP_REF_PROB,
            single_ref: DEFAULT_SINGLE_REF_PROB,
            inter_mode: DEFAULT_INTER_MODE_PROBS,
            interp_filter: DEFAULT_INTERP_FILTER_PROBS,
            mv_joint: DEFAULT_MV_JOINT_PROBS,
            mv_sign: DEFAULT_MV_SIGN_PROB,
            mv_class: DEFAULT_MV_CLASS_PROBS,
            mv_class0_bit: DEFAULT_MV_CLASS0_BIT_PROB,
            mv_bits: DEFAULT_MV_BITS_PROB,
            mv_class0_fr: DEFAULT_MV_CLASS0_FR_PROBS,
            mv_fr: DEFAULT_MV_FR_PROBS,
            mv_class0_hp: DEFAULT_MV_CLASS0_HP_PROB,
            mv_hp: DEFAULT_MV_HP_PROB,
        }
    }
}

impl ProbContext {
    /// `load_probs( ctx )`: every table but `tx_probs` and `skip_prob` from
    /// `saved` (spec 7.1.2).
    pub fn load_probs(&mut self, saved: &ProbContext) {
        let (tx, skip) = (self.tx, self.skip);
        *self = saved.clone();
        self.tx = tx;
        self.skip = skip;
    }

    /// `load_probs2( ctx )`: only `tx_probs` and `skip_prob` from `saved`.
    pub fn load_probs2(&mut self, saved: &ProbContext) {
        self.tx = saved.tx;
        self.skip = saved.skip;
    }
}

/// Symbol counts for one motion vector component (spec 8.3).
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct MvComponentCounts {
    pub sign: [u32; 2],
    pub class: [u32; 11],
    pub class0_bit: [u32; 2],
    pub bits: [[u32; 2]; 10],
    pub class0_fr: [[u32; 4]; 2],
    pub fr: [u32; 4],
    pub class0_hp: [u32; 2],
    pub hp: [u32; 2],
}

/// Symbol counts for one frame (spec 8.3).
#[derive(Clone)]
pub struct Counts {
    /// `counts_token[txSz][plane > 0][is_inter][band][ctx][Min(2, token)]`.
    pub token: CoefTable<u32, 3>,
    /// `counts_more_coefs[txSz][plane > 0][is_inter][band][ctx][more_coefs]`.
    pub more_coefs: CoefTable<u32, 2>,
    /// `counts_intra_mode[sizeGroup][intra_mode]`.
    pub y_mode: [[u32; 10]; 4],
    /// `counts_uv_mode[y_mode][uv_mode]`.
    pub uv_mode: [[u32; 10]; 10],
    pub partition: [[u32; 4]; 16],
    pub interp_filter: [[u32; 3]; 4],
    pub inter_mode: [[u32; 4]; 7],
    /// `counts_tx_size[maxTxSize][ctx][tx_size]`.
    pub tx: [[[u32; 4]; 2]; 4],
    pub is_inter: [[u32; 2]; 4],
    pub comp_mode: [[u32; 2]; 5],
    /// `counts_single_ref[ctx][p1 or p2][value]`.
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub skip: [[u32; 2]; 3],
    pub mv_joint: [u32; 4],
    /// Row, then column.
    pub mv: [MvComponentCounts; 2],
}

impl Counts {
    /// All counts zero (`clear_counts`, spec 8.3).
    pub fn new() -> Box<Counts> {
        Box::new(Counts {
            token: [[[[[[0; 3]; 6]; 6]; 2]; 2]; 4],
            more_coefs: [[[[[[0; 2]; 6]; 6]; 2]; 2]; 4],
            y_mode: [[0; 10]; 4],
            uv_mode: [[0; 10]; 10],
            partition: [[0; 4]; 16],
            interp_filter: [[0; 3]; 4],
            inter_mode: [[0; 4]; 7],
            tx: [[[0; 4]; 2]; 4],
            is_inter: [[0; 2]; 4],
            comp_mode: [[0; 2]; 5],
            single_ref: [[[0; 2]; 2]; 5],
            comp_ref: [[0; 2]; 5],
            skip: [[0; 2]; 3],
            mv_joint: [0; 4],
            mv: Default::default(),
        })
    }
}

impl Counts {
    /// Adds the counts of another part of the picture.
    pub fn add(&mut self, other: &Counts) {
        fn add<'a>(to: impl Iterator<Item = &'a mut u32>, from: impl Iterator<Item = &'a u32>) {
            for (to, from) in to.zip(from) {
                *to += from;
            }
        }
        macro_rules! add_all {
            ($to:expr, $from:expr; $($field:ident $($flat:ident)*),*) => {
                $(add(
                    $to.$field.iter_mut()$(.$flat())*,
                    $from.$field.iter()$(.$flat())*,
                );)*
            };
        }
        add_all!(self, other;
            token flatten flatten flatten flatten flatten,
            more_coefs flatten flatten flatten flatten flatten,
            y_mode flatten, uv_mode flatten, partition flatten, interp_filter flatten, inter_mode flatten,
            tx flatten flatten, is_inter flatten, comp_mode flatten, single_ref flatten flatten,
            comp_ref flatten, skip flatten, mv_joint
        );
        for (to, from) in self.mv.iter_mut().zip(&other.mv) {
            add_all!(to, from;
                sign, class, class0_bit, bits flatten, class0_fr flatten, fr, class0_hp, hp
            );
        }
    }
}

/// merge_prob, spec 8.4.1.
pub fn merge_prob(pre_prob: u8, ct0: u32, ct1: u32, count_sat: u32, max_update_factor: u32) -> u8 {
    let den = u64::from(ct0) + u64::from(ct1);
    let prob = (u64::from(ct0) * 256 + (den >> 1))
        .checked_div(den)
        .map_or(128, |prob| prob.clamp(1, 255));
    let count = den.min(u64::from(count_sat));
    let factor = u64::from(max_update_factor) * count / u64::from(count_sat);
    let merged = u64::from(pre_prob) * (256 - factor) + prob * factor;
    ((merged + 128) >> 8) as u8
}

/// COUNT_SAT and MAX_UPDATE_FACTOR (section 3), for everything but the
/// coefficients.
const COUNT_SAT: u32 = 20;
const MAX_UPDATE_FACTOR: u32 = 128;

/// merge_probs, spec 8.4.2: merges the probability of every node of `tree`
/// from node `i` down, and returns how often node `i` was reached.
fn merge_probs(tree: &[i8], i: usize, probs: &mut [u8], counts: &[u32]) -> u32 {
    let mut branch = |next: i8| {
        if next <= 0 {
            counts[usize::from(next.unsigned_abs())]
        } else {
            merge_probs(tree, next as usize, probs, counts)
        }
    };
    let left = branch(tree[i]);
    let right = branch(tree[i + 1]);
    probs[i >> 1] = merge_prob(probs[i >> 1], left, right, COUNT_SAT, MAX_UPDATE_FACTOR);
    left + right
}

/// adapt_probs, spec 8.4.4.
fn adapt_probs(tree: &[i8], probs: &mut [u8], counts: &[u32]) {
    merge_probs(tree, 0, probs, counts);
}

/// adapt_prob, spec 8.4.4.
fn adapt_prob(prob: &mut u8, counts: &[u32; 2]) {
    *prob = merge_prob(*prob, counts[0], counts[1], COUNT_SAT, MAX_UPDATE_FACTOR);
}

/// Non coefficient probability adaptation, spec 8.4.4. `probs` holds the
/// saved probabilities (`load_probs` and `load_probs2` have run) and gets
/// the adapted ones.
pub fn adapt_noncoef_probs(
    probs: &mut ProbContext,
    counts: &Counts,
    switchable_filter: bool,
    tx_mode_select: bool,
    allow_high_precision_mv: bool,
) {
    for (prob, count) in probs.is_inter.iter_mut().zip(&counts.is_inter) {
        adapt_prob(prob, count);
    }
    for (prob, count) in probs.comp_mode.iter_mut().zip(&counts.comp_mode) {
        adapt_prob(prob, count);
    }
    for (prob, count) in probs.comp_ref.iter_mut().zip(&counts.comp_ref) {
        adapt_prob(prob, count);
    }
    for (pair, count) in probs.single_ref.iter_mut().zip(&counts.single_ref) {
        adapt_prob(&mut pair[0], &count[0]);
        adapt_prob(&mut pair[1], &count[1]);
    }
    for (row, count) in probs.inter_mode.iter_mut().zip(&counts.inter_mode) {
        adapt_probs(&INTER_MODE_TREE, row, count);
    }
    for (row, count) in probs.y_mode.iter_mut().zip(&counts.y_mode) {
        adapt_probs(&INTRA_MODE_TREE, row, count);
    }
    for (row, count) in probs.uv_mode.iter_mut().zip(&counts.uv_mode) {
        adapt_probs(&INTRA_MODE_TREE, row, count);
    }
    for (row, count) in probs.partition.iter_mut().zip(&counts.partition) {
        adapt_probs(&PARTITION_TREE, row, count);
    }
    for (prob, count) in probs.skip.iter_mut().zip(&counts.skip) {
        adapt_prob(prob, count);
    }
    if switchable_filter {
        for (row, count) in probs.interp_filter.iter_mut().zip(&counts.interp_filter) {
            adapt_probs(&INTERP_FILTER_TREE, row, count);
        }
    }
    if tx_mode_select {
        let trees: [&[i8]; 3] = [&TX_SIZE_8_TREE, &TX_SIZE_16_TREE, &TX_SIZE_32_TREE];
        for (max_tx, tree) in (1..4).zip(trees) {
            for ctx in 0..2 {
                adapt_probs(tree, &mut probs.tx[max_tx][ctx], &counts.tx[max_tx][ctx]);
            }
        }
    }
    adapt_probs(&MV_JOINT_TREE, &mut probs.mv_joint, &counts.mv_joint);
    for (comp, count) in counts.mv.iter().enumerate() {
        adapt_prob(&mut probs.mv_sign[comp], &count.sign);
        adapt_probs(&MV_CLASS_TREE, &mut probs.mv_class[comp], &count.class);
        adapt_prob(&mut probs.mv_class0_bit[comp], &count.class0_bit);
        for (prob, bit_count) in probs.mv_bits[comp].iter_mut().zip(&count.bits) {
            adapt_prob(prob, bit_count);
        }
        for (row, fr_count) in probs.mv_class0_fr[comp].iter_mut().zip(&count.class0_fr) {
            adapt_probs(&MV_FR_TREE, row, fr_count);
        }
        adapt_probs(&MV_FR_TREE, &mut probs.mv_fr[comp], &count.fr);
        if allow_high_precision_mv {
            adapt_prob(&mut probs.mv_class0_hp[comp], &count.class0_hp);
            adapt_prob(&mut probs.mv_hp[comp], &count.hp);
        }
    }
}

/// `updateFactor` of the coefficient adaptation (8.4.3): faster in the
/// first inter frame after a key frame.
pub fn coef_update_factor(frame_is_intra: bool, last_frame_was_key: bool) -> u32 {
    if !frame_is_intra && last_frame_was_key {
        128
    } else {
        112
    }
}

/// Coefficient probability adaptation, spec 8.4.3: each probability is
/// merged from `pre` (the saved context) with this frame's counts. The
/// token probabilities follow `small_token_tree` and node 0 is the
/// `more_coefs` probability.
pub fn adapt_coef_probs(coef: &mut CoefProbs, pre: &CoefProbs, counts: &Counts, update_factor: u32) {
    const COUNT_SAT: u32 = 24;
    for t in 0..4 {
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..6 {
                    let max_l = if k == 0 { 3 } else { 6 };
                    for l in 0..max_l {
                        let pre_probs = &pre[t][i][j][k][l];
                        let tokens = &counts.token[t][i][j][k][l];
                        let more = &counts.more_coefs[t][i][j][k][l];
                        let probs = &mut coef[t][i][j][k][l];
                        // small_token_tree: node 1 splits ZERO from the rest,
                        // node 2 splits ONE from TWO and above.
                        probs[2] = merge_prob(pre_probs[2], tokens[1], tokens[2], COUNT_SAT, update_factor);
                        probs[1] = merge_prob(
                            pre_probs[1],
                            tokens[0],
                            tokens[1] + tokens[2],
                            COUNT_SAT,
                            update_factor,
                        );
                        // binary_tree on more_coefs.
                        probs[0] = merge_prob(pre_probs[0], more[0], more[1], COUNT_SAT, update_factor);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_prob_saturates_the_count() {
        // 24 or more observations give the full update factor.
        let full = merge_prob(128, 24, 0, 24, 112);
        assert_eq!(merge_prob(128, 240, 0, 24, 112), full);
        // prob = 255 (clipped), factor 112: (128 * 144 + 255 * 112 + 128) >> 8.
        assert_eq!(full, ((128 * 144 + 255 * 112 + 128) >> 8) as u8);
        // 12 observations give half the factor.
        assert_eq!(
            merge_prob(128, 12, 0, 24, 112),
            ((128 * 200 + 255 * 56 + 128) >> 8) as u8
        );
        // No observations keep the probability.
        assert_eq!(merge_prob(77, 0, 0, 24, 112), 77);
    }

    #[test]
    fn coefficient_adaptation_uses_counts_and_factor() {
        let pre = DEFAULT_COEF_PROBS;
        let mut coef = [[[[[[1u8; 3]; 6]; 6]; 2]; 2]; 4];
        let mut counts = Counts::new();
        counts.more_coefs[1][0][0][2][3] = [6, 18];
        counts.token[1][0][0][2][3] = [30, 10, 0];
        adapt_coef_probs(&mut coef, &pre, &counts, 128);
        let p = pre[1][0][0][2][3];
        let got = coef[1][0][0][2][3];
        // more_coefs: 24 observations, 6 zeros: prob 64, full factor 128.
        assert_eq!(got[0], ((u32::from(p[0]) * 128 + 64 * 128 + 128) >> 8) as u8);
        // ZERO against the rest: 40 observations (saturated), 30 zeros.
        assert_eq!(got[1], ((u32::from(p[1]) * 128 + 192 * 128 + 128) >> 8) as u8);
        // ONE against TWO: 10 ones only, factor 128 * 10 / 24 = 53.
        assert_eq!(got[2], ((u32::from(p[2]) * 203 + 255 * 53 + 128) >> 8) as u8);
        // An untouched context comes back as the saved value, not as `coef`.
        assert_eq!(coef[0][0][0][0][0], pre[0][0][0][0][0]);
        // Unused band 0 contexts 3 to 5 are left alone.
        assert_eq!(coef[0][0][0][0][4], [1, 1, 1]);
        // With the intra factor of 112 the result differs.
        let mut intra = coef;
        adapt_coef_probs(&mut intra, &pre, &counts, 112);
        assert_ne!(intra[1][0][0][2][3][0], got[0]);
    }

    #[test]
    fn vector_probabilities_adapt_as_worked_out_by_hand() {
        let mut probs = ProbContext::default();
        let mut counts = Counts::new();
        // Joints: [32, 64, 96] with counts 10, 0, 5, 5.
        // Node 2: 5 and 5 give 128, 10 of 20 counts a factor of 64:
        //   (96 * 192 + 128 * 64 + 128) >> 8 = 104.
        // Node 1: 0 and 10 give 0, clipped to 1:
        //   (64 * 192 + 1 * 64 + 128) >> 8 = 48.
        // Node 0: 10 and 10 give 128, 20 counts the whole factor of 128:
        //   (32 * 128 + 128 * 128 + 128) >> 8 = 80.
        probs.mv_joint = [32, 64, 96];
        counts.mv_joint = [10, 0, 5, 5];
        // Class 0 of the column: 8 counts give a factor of 128 * 8 / 20 = 51.
        // Bit: 6 and 2 give 192: (216 * 205 + 192 * 51 + 128) >> 8 = 211.
        probs.mv_class0_bit[1] = 216;
        counts.mv[1].class0_bit = [6, 2];
        // Fraction of whole sample 1, probabilities [128, 128, 64], counts
        // 2, 0, 0, 6. Node 2: 0 and 6 give 1, factor 38:
        //   (64 * 218 + 1 * 38 + 128) >> 8 = 55.
        // Node 1 the same: (128 * 218 + 38 + 128) >> 8 = 109.
        // Node 0: 2 and 6 give 64: (128 * 205 + 64 * 51 + 128) >> 8 = 115.
        probs.mv_class0_fr[1][1] = [128, 128, 64];
        counts.mv[1].class0_fr[1] = [2, 0, 0, 6];
        // Eighth: 4 and 4 give 128: (160 * 205 + 128 * 51 + 128) >> 8 = 154.
        probs.mv_class0_hp[1] = 160;
        counts.mv[1].class0_hp = [4, 4];
        // The same numbers for the other classes.
        probs.mv_hp[1] = 160;
        counts.mv[1].hp = [4, 4];
        probs.mv_bits[1][9] = 216;
        counts.mv[1].bits[9] = [6, 2];
        probs.mv_sign[1] = 216;
        counts.mv[1].sign = [6, 2];
        let before = probs.clone();

        adapt_noncoef_probs(&mut probs, &counts, false, false, true);
        assert_eq!(probs.mv_joint, [80, 48, 104]);
        assert_eq!(probs.mv_class0_bit[1], 211);
        assert_eq!(probs.mv_class0_fr[1][1], [115, 109, 55]);
        assert_eq!(probs.mv_class0_hp[1], 154);
        assert_eq!(probs.mv_hp[1], 154);
        assert_eq!(probs.mv_bits[1][9], 211);
        assert_eq!(probs.mv_sign[1], 211);
        // Nothing was counted for the row.
        assert_eq!(probs.mv_class0_bit[0], before.mv_class0_bit[0]);
        assert_eq!(probs.mv_class0_fr[0], before.mv_class0_fr[0]);
        assert_eq!(probs.mv_class, before.mv_class);

        // Without high precision its probabilities stay.
        let mut coarse = before.clone();
        adapt_noncoef_probs(&mut coarse, &counts, false, false, false);
        assert_eq!(coarse.mv_joint, [80, 48, 104]);
        assert_eq!(coarse.mv_class0_hp, before.mv_class0_hp);
        assert_eq!(coarse.mv_hp, before.mv_hp);
    }

    #[test]
    fn mode_probabilities_adapt_as_worked_out_by_hand() {
        let mut probs = ProbContext::default();
        let mut counts = Counts::new();
        // The tree asks for ZERO first, then NEAREST, then NEAR or NEW.
        // Counts: 4 NEAREST, 1 NEAR, 0 ZERO, 3 NEW.
        // Node 2: 1 and 3 give (256 + 2) / 4 = 64, factor 128 * 4 / 20 = 25:
        //   (34 * 231 + 64 * 25 + 128) >> 8 = 37.
        // Node 1: 4 and 4 give 128, factor 51:
        //   (173 * 205 + 128 * 51 + 128) >> 8 = 164.
        // Node 0: 0 and 8 give 1: (2 * 205 + 1 * 51 + 128) >> 8 = 2.
        probs.inter_mode[3] = [2, 173, 34];
        counts.inter_mode[3] = [4, 1, 0, 3];
        // A transform size table: 32x32 blocks, 8 4x4 and 8 32x32 of 16.
        // Node 2: 0 and 8 give 1, factor 51: (100 * 205 + 51 + 128) >> 8.
        // Node 1 the same. Node 0: 8 and 8 give 128, factor 102:
        //   (100 * 154 + 128 * 102 + 128) >> 8 = 111.
        probs.tx[3][1] = [100, 100, 100];
        counts.tx[3][1] = [8, 0, 0, 8];
        // A filter table: 0, 4, 4. Node 1: 128, factor 51. Node 0: 1.
        probs.interp_filter[2] = [200, 200];
        counts.interp_filter[2] = [0, 4, 4];
        let before = probs.clone();
        adapt_noncoef_probs(&mut probs, &counts, true, true, true);
        assert_eq!(probs.inter_mode[3], [2, 164, 37]);
        assert_eq!(probs.tx[3][1], [111, 80, 80]);
        assert_eq!(probs.interp_filter[2], [160, 186]);
        assert_eq!(probs.inter_mode[2], before.inter_mode[2]);

        // Filters and transform sizes only adapt when blocks choose them.
        let mut fixed = before.clone();
        adapt_noncoef_probs(&mut fixed, &counts, false, false, true);
        assert_eq!(fixed.inter_mode[3], [2, 164, 37]);
        assert_eq!(fixed.tx, before.tx);
        assert_eq!(fixed.interp_filter, before.interp_filter);
    }

    #[test]
    fn coefficients_adapt_faster_after_a_key_frame() {
        assert_eq!(coef_update_factor(true, false), 112);
        assert_eq!(coef_update_factor(true, true), 112);
        assert_eq!(coef_update_factor(false, true), 128);
        assert_eq!(coef_update_factor(false, false), 112);
    }
}
