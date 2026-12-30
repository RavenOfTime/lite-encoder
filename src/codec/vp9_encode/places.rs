//! Numbers for all the probabilities a frame is coded with, in one row.
//!
//! What a frame says is decided long before the probabilities that it is
//! written with: those follow from what is said how often. So a decision is
//! first kept as the *place* of its probability in this row, and becomes bits
//! once the row is filled in.

use crate::codec::vp9::header::Segmentation;
use crate::codec::vp9::parse::pareto_probs;
use crate::codec::vp9::probs::ProbContext;
use crate::codec::vp9::tables::{CAT_PROBS, KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};

/// Contexts of coefficients: by transform size, chroma, inter, band and what
/// is around.
pub(super) const COEF_CONTEXTS: usize = 4 * 2 * 2 * 6 * 6;
/// The nodes of the token tree for one of them: three with a probability of
/// their own, and eight that follow from the third.
pub(super) const COEF_NODES: usize = 11;

macro_rules! places {
    ($($name:ident: $count:expr;)*) => { places!(@ 0; $($name: $count;)*); };
    (@ $from:expr; $name:ident: $count:expr; $($rest:tt)*) => {
        pub(super) const $name: usize = $from;
        places!(@ $from + $count; $($rest)*);
    };
    (@ $from:expr;) => { pub(super) const ALL: usize = $from; };
}

places! {
    COEF: COEF_CONTEXTS * COEF_NODES;
    TX: 4 * 2 * 3;
    SKIP: 3;
    PARTITION: 16 * 3;
    Y_MODE: 4 * 9;
    UV_MODE: 10 * 9;
    IS_INTER: 4;
    COMP_MODE: 5;
    COMP_REF: 5;
    SINGLE_REF: 5 * 2;
    INTER_MODE: 7 * 3;
    INTERP_FILTER: 4 * 2;
    MV_JOINT: 3;
    MV_SIGN: 2;
    MV_CLASS: 2 * 10;
    MV_CLASS0_BIT: 2;
    MV_BITS: 2 * 10;
    MV_CLASS0_FR: 2 * 2 * 3;
    MV_FR: 2 * 3;
    MV_CLASS0_HP: 2;
    MV_HP: 2;
    KF_PARTITION: 16 * 3;
    KF_Y_MODE: 10 * 10 * 9;
    KF_UV_MODE: 10 * 9;
    SEGMENT_TREE: 7;
    EVEN: 1;
    EXTRA_BITS: 7 * 14;
}

/// The number of a context of coefficients.
#[inline(always)]
pub(super) fn coef_context(tx_size: usize, chroma: usize, inter: usize, band: usize, around: usize) -> usize {
    (((tx_size * 2 + chroma) * 2 + inter) * 6 + band) * 6 + around
}

/// The probabilities of a frame by their places.
pub(super) struct Row(Vec<u8>);

impl Row {
    pub(super) fn new(probs: &ProbContext, segmentation: &Segmentation) -> Self {
        let mut row = Vec::with_capacity(ALL);
        let pareto = pareto_probs();
        for nodes in probs.coef.as_flattened().as_flattened().as_flattened().as_flattened() {
            row.extend_from_slice(nodes);
            row.extend_from_slice(&pareto[usize::from(nodes[2])]);
        }
        row.extend_from_slice(probs.tx.as_flattened().as_flattened());
        row.extend_from_slice(&probs.skip);
        row.extend_from_slice(probs.partition.as_flattened());
        row.extend_from_slice(probs.y_mode.as_flattened());
        row.extend_from_slice(probs.uv_mode.as_flattened());
        row.extend_from_slice(&probs.is_inter);
        row.extend_from_slice(&probs.comp_mode);
        row.extend_from_slice(&probs.comp_ref);
        row.extend_from_slice(probs.single_ref.as_flattened());
        row.extend_from_slice(probs.inter_mode.as_flattened());
        row.extend_from_slice(probs.interp_filter.as_flattened());
        row.extend_from_slice(&probs.mv_joint);
        row.extend_from_slice(&probs.mv_sign);
        row.extend_from_slice(probs.mv_class.as_flattened());
        row.extend_from_slice(&probs.mv_class0_bit);
        row.extend_from_slice(probs.mv_bits.as_flattened());
        row.extend_from_slice(probs.mv_class0_fr.as_flattened().as_flattened());
        row.extend_from_slice(probs.mv_fr.as_flattened());
        row.extend_from_slice(&probs.mv_class0_hp);
        row.extend_from_slice(&probs.mv_hp);
        row.extend_from_slice(KF_PARTITION_PROBS.as_flattened());
        row.extend_from_slice(KF_Y_MODE_PROBS.as_flattened().as_flattened());
        row.extend_from_slice(KF_UV_MODE_PROBS.as_flattened());
        row.extend_from_slice(&segmentation.tree_probs);
        row.push(128);
        row.extend_from_slice(CAT_PROBS.as_flattened());
        debug_assert_eq!(row.len(), ALL);
        Row(row)
    }

    #[inline(always)]
    pub(super) fn get(&self, place: usize) -> u8 {
        self.0[place]
    }
}

/// How often each probability was used, for `false` and for `true`.
#[derive(Clone)]
pub(super) struct Uses(Vec<[u32; 2]>);

impl Uses {
    pub(super) fn new() -> Self {
        Uses(vec![[0; 2]; ALL])
    }

    pub(super) fn clear(&mut self) {
        self.0.fill([0; 2]);
    }

    #[inline(always)]
    pub(super) fn count(&mut self, place: usize, value: usize) {
        self.0[place][value & 1] += 1;
    }

    pub(super) fn get(&self, place: usize) -> [u32; 2] {
        self.0[place]
    }

    pub(super) fn add(&mut self, other: &Uses) {
        for (to, from) in self.0.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *to += from;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_probability_is_at_its_place() {
        let mut probs = ProbContext::default();
        probs.coef[3][1][0][5][4][2] = 77;
        probs.mv_hp = [201, 202];
        probs.single_ref[4][1] = 99;
        let segmentation = Segmentation { tree_probs: [1, 2, 3, 4, 5, 6, 7], ..Segmentation::default() };
        let row = Row::new(&probs, &segmentation);
        let at = COEF + coef_context(3, 1, 0, 5, 4) * COEF_NODES;
        assert_eq!(row.get(at + 2), 77);
        assert_eq!(row.get(at + 3), pareto_probs()[77][0]);
        assert_eq!(row.get(MV_HP + 1), 202);
        assert_eq!(row.get(SINGLE_REF + 4 * 2 + 1), 99);
        assert_eq!(row.get(KF_Y_MODE + (3 * 10 + 7) * 9 + 8), KF_Y_MODE_PROBS[3][7][8]);
        assert_eq!(row.get(SEGMENT_TREE + 6), 7);
        assert_eq!(row.get(EVEN), 128);
        assert_eq!(row.get(EXTRA_BITS + 6 * 14 + 13), CAT_PROBS[6][13]);
    }
}
