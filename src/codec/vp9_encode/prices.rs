//! What each decision costs with the probabilities a frame begins with.
//!
//! The search compares ways to code a block by their size and their error, and
//! this is where the sizes come from. What a frame is finally written with fits
//! it a little better, but by then everything is decided.

use super::headers::{cost, BIT};
use super::places::COEF_CONTEXTS;
use crate::codec::vp9::mode_info::Mv;
use crate::codec::vp9::parse::pareto_probs;
use crate::codec::vp9::probs::ProbContext;
use crate::codec::vp9::tables::*;

/// What a decision between several things costs, for each of them, when it is
/// read from a tree with one probability for each node.
fn tree<const N: usize>(tree: &[i8], probs: &[u8]) -> [u16; N] {
    fn walk(tree: &[i8], probs: &[u8], at: usize, so_far: u32, out: &mut [u16]) {
        for bit in [false, true] {
            let cost = so_far + cost(bit, probs[at >> 1]);
            let next = tree[at + usize::from(bit)];
            if next > 0 {
                walk(tree, probs, next as usize, cost, out);
            } else {
                out[usize::from(next.unsigned_abs())] = cost as u16;
            }
        }
    }
    let mut out = [0; N];
    walk(tree, probs, 0, 0, &mut out);
    out
}

/// The kinds of tokens: 0 to 4 as such, and six for ranges.
pub(super) const TOKENS: usize = 11;

/// Which token stands for a coefficient of this size.
#[inline(always)]
pub(super) fn token(level: u32) -> usize {
    match level {
        0..5 => level as usize,
        5..7 => 5,
        7..11 => 6,
        11..19 => 7,
        19..35 => 8,
        35..67 => 9,
        _ => 10,
    }
}

/// Coefficients up to this size have what comes after their token in a table.
pub(super) const TABLED: usize = 128;

/// What the sign and the bits after the token cost.
pub(super) fn rest_of(level: u32) -> u32 {
    let [category, count, base] = EXTRA_BITS[token(level)].map(u32::from);
    let extra = level - base;
    let bits = CAT_PROBS[category as usize].iter().take(count as usize).enumerate();
    BIT + bits.map(|(i, &p)| cost(extra >> (count - 1 - i as u32) & 1 == 1, p)).sum::<u32>()
}

/// The costs of what comes next among the coefficients of a transform block.
#[derive(Clone, Copy, Default)]
pub(super) struct Tokens {
    /// That none comes any more, and that there are more.
    pub(super) end: u16,
    pub(super) more: u16,
    /// Each token, once it is known that there are more.
    pub(super) token: [u16; TOKENS],
}

/// The costs of the parts of a vector, for rows or columns.
struct Component {
    sign: [u16; 2],
    /// By the number of whole samples: the class and the bits after it.
    whole: Vec<u16>,
    /// By the quarters, for no whole sample, one, and more.
    quarters: [[u16; 4]; 3],
    /// By the eighth, for less than two samples and for more.
    eighths: [[u16; 2]; 2],
}

impl Component {
    fn new(probs: &ProbContext, comp: usize) -> Self {
        let sign = [false, true].map(|bit| cost(bit, probs.mv_sign[comp]) as u16);
        let class: [u16; 11] = tree(&MV_CLASS_TREE, &probs.mv_class[comp]);
        let mut whole = Vec::with_capacity(2048);
        for bit in [false, true] {
            whole.push(class[0] + cost(bit, probs.mv_class0_bit[comp]) as u16);
        }
        for (class, &cost_of_class) in class.iter().enumerate().skip(1) {
            for d in 0..1u32 << class {
                let bits = probs.mv_bits[comp].iter().take(class).enumerate();
                let bits: u32 = bits.map(|(i, &p)| cost(d >> i & 1 == 1, p)).sum();
                whole.push(cost_of_class + bits as u16);
            }
        }
        let [none, one] = probs.mv_class0_fr[comp];
        let quarters = [none, one, probs.mv_fr[comp]].map(|probs| tree(&MV_FR_TREE, &probs));
        let eighths = [probs.mv_class0_hp[comp], probs.mv_hp[comp]];
        let eighths = eighths.map(|p| [false, true].map(|bit| cost(bit, p) as u16));
        Component { sign, whole, quarters, eighths }
    }

    /// The cost of a difference, which is not 0.
    #[inline(always)]
    fn cost(&self, difference: i32, high_precision: bool) -> u32 {
        let rest = difference.unsigned_abs() as usize - 1;
        let whole = (rest >> 3).min(self.whole.len() - 1);
        let mut sum = self.sign[usize::from(difference < 0)] + self.whole[whole];
        sum += self.quarters[whole.min(2)][rest >> 1 & 3];
        if high_precision {
            sum += self.eighths[usize::from(whole > 1)][rest & 1];
        }
        sum.into()
    }
}

/// All of a frame's prices, in parts of a bit (see [`BIT`]).
pub(super) struct Prices {
    /// See [`super::places::coef_context`].
    pub(super) coefs: Vec<Tokens>,
    pub(super) rest: [u16; TABLED],
    pub(super) skip: [[u16; 2]; 3],
    /// By the largest size there is and the context.
    pub(super) tx: [[[u16; 4]; 2]; 4],
    pub(super) partition: [[u16; 4]; 16],
    /// Where one half lies outside the picture: the price of the other half on
    /// its own and of a split. First for the bottom edge, then for the right.
    pub(super) partition_at_edge: [[[u16; 2]; 2]; 16],
    /// In key pictures, by the modes above and to the left.
    pub(super) key_mode: Box<[[[u16; 10]; 10]; 10]>,
    pub(super) mode: [[u16; 10]; 4],
    pub(super) uv_mode: [[u16; 10]; 10],
    pub(super) is_inter: [[u16; 2]; 4],
    pub(super) comp_mode: [[u16; 2]; 5],
    pub(super) comp_ref: [[u16; 2]; 5],
    pub(super) single_ref: [[[u16; 2]; 2]; 5],
    /// The modes count from NEARESTMV.
    pub(super) inter_mode: [[u16; 4]; 7],
    pub(super) filter: [[u16; 3]; 4],
    joint: [u16; 4],
    vector: [Component; 2],
}

impl Prices {
    /// `intra` is for a picture that has nothing else, where modes and
    /// partitions have probabilities of their own.
    pub(super) fn new(probs: &ProbContext, intra: bool) -> Self {
        let both = |p: u8| [false, true].map(|bit| cost(bit, p) as u16);
        let pareto = pareto_probs();
        let nodes = probs.coef.as_flattened().as_flattened().as_flattened().as_flattened();
        debug_assert_eq!(nodes.len(), COEF_CONTEXTS);
        let coefs = nodes.iter().map(|nodes| {
            let mut all = [0; 10];
            all[0] = nodes[1];
            all[1] = nodes[2];
            all[2..].copy_from_slice(&pareto[usize::from(nodes[2])]);
            // The first node of the spec's tree is the one without a token.
            Tokens { end: cost(false, nodes[0]) as u16, more: cost(true, nodes[0]) as u16, token: tree(&TOKEN_TREE, &all) }
        });
        let partition = if intra { &KF_PARTITION_PROBS } else { &probs.partition };
        let uv_mode = if intra { &KF_UV_MODE_PROBS } else { &probs.uv_mode };
        let mut key_mode = Box::new([[[0; 10]; 10]; 10]);
        for (out, probs) in key_mode.as_flattened_mut().iter_mut().zip(KF_Y_MODE_PROBS.as_flattened()) {
            *out = tree(&INTRA_MODE_TREE, probs);
        }
        let mut tx = [[[0; 4]; 2]; 4];
        for (max, trees) in [&TX_SIZE_8_TREE[..], &TX_SIZE_16_TREE, &TX_SIZE_32_TREE].into_iter().enumerate() {
            tx[max + 1] = probs.tx[max + 1].map(|probs| tree(trees, &probs));
        }
        Prices {
            coefs: coefs.collect(),
            rest: std::array::from_fn(|level| if level == 0 { 0 } else { rest_of(level as u32) as u16 }),
            skip: probs.skip.map(both),
            tx,
            partition: partition.map(|probs| tree(&PARTITION_TREE, &probs)),
            partition_at_edge: partition.map(|probs| [both(probs[1]), both(probs[2])]),
            key_mode,
            mode: probs.y_mode.map(|probs| tree(&INTRA_MODE_TREE, &probs)),
            uv_mode: uv_mode.map(|probs| tree(&INTRA_MODE_TREE, &probs)),
            is_inter: probs.is_inter.map(both),
            comp_mode: probs.comp_mode.map(both),
            comp_ref: probs.comp_ref.map(both),
            single_ref: probs.single_ref.map(|pair| pair.map(both)),
            inter_mode: probs.inter_mode.map(|probs| tree(&INTER_MODE_TREE, &probs)),
            filter: probs.interp_filter.map(|probs| tree(&INTERP_FILTER_TREE, &probs)),
            joint: tree(&MV_JOINT_TREE, &probs.mv_joint),
            vector: [0, 1].map(|comp| Component::new(probs, comp)),
        }
    }

    /// What a vector costs that is this far from the predicted one, in eighths
    /// of a sample. Without `high_precision` its last bit is not coded.
    #[inline]
    pub(super) fn vector(&self, row: i32, col: i32, high_precision: bool) -> u32 {
        let mut sum = u32::from(self.joint[usize::from(row != 0) * 2 + usize::from(col != 0)]);
        for (difference, component) in [row, col].into_iter().zip(&self.vector) {
            if difference != 0 {
                sum += component.cost(difference, high_precision);
            }
        }
        sum
    }

    /// The same for a vector and the predicted one.
    #[inline]
    pub(super) fn vector_from(&self, mv: Mv, best: Mv, high_precision: bool) -> u32 {
        let apart = |a: i16, b: i16| i32::from(a) - i32::from(b);
        self.vector(apart(mv.row, best.row), apart(mv.col, best.col), high_precision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_costs_what_its_bits_do() {
        let costs: [u16; 4] = tree(&PARTITION_TREE, &[128, 64, 192]);
        assert_eq!(costs[0], 256);
        assert_eq!(costs[1], 256 + 512);
        assert_eq!(costs[2], 256 + cost(true, 64) as u16 + cost(false, 192) as u16);
        assert_eq!(costs[3], 256 + cost(true, 64) as u16 + cost(true, 192) as u16);
    }

    #[test]
    fn tokens_follow_the_table_of_the_standard() {
        for level in 1..300 {
            let base = u32::from(EXTRA_BITS[token(level)][2]);
            let next = EXTRA_BITS.get(token(level) + 1).map_or(u32::MAX, |next| next[2].into());
            assert!((base..next).contains(&level), "{level}");
        }
        assert_eq!(rest_of(1), BIT);
        assert_eq!(rest_of(6), BIT + cost(true, 159));
        assert_eq!(rest_of(9), BIT + cost(true, 165) + cost(false, 145));
    }

    #[test]
    fn longer_vectors_cost_more() {
        let prices = Prices::new(&ProbContext::default(), false);
        let costs = [0, 2, 40, 400, 4000, 16000].map(|along| prices.vector(along, 0, true));
        assert!(costs.is_sorted(), "{costs:?}");
        let coded = prices.vector(3, -5, true);
        assert_eq!(coded - prices.vector(3, -5, false), 2 * cost(false, 160));
    }
}
