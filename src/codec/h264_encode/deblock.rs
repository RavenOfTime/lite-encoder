//! Deblocking the finished picture, spec 8.7: which edges, how strongly and
//! in which order. The filters themselves are the decoder's.

use super::macroblock::{Kind, Moves, Record, Shape};
use super::planes::Picture;
use crate::codec::h264::deblock::{
    filter_chroma_edges, filter_luma_edge, Edge, EdgeKind, Thresholds,
};
use crate::codec::h264::mb::chroma_qp;

/// Thresholds for luma and for chroma.
type Pair = [Thresholds; 2];

/// Filters the edges of one row of macroblocks, one macroblock after the
/// other: upright edges from the left, then level edges from the top, spec
/// 8.7. The row above must be done.
///
/// It changes up to three rows of luma and one of chroma above its own. The
/// quantizers are those of the row above and of this one. Raw macroblocks
/// count as quantised at 0, spec 8.7.2.2.
pub(super) fn deblock_row<'a>(
    picture: &mut Picture,
    y: usize,
    record: impl Fn(usize, usize) -> &'a Record,
    [quantizers_above, quantizers]: [&[u8]; 2],
    thresholds: &[Thresholds; 52],
) {
    // The mean of both sides decides, for chroma that of its own quantizers.
    let thresholds = |p: u8, q: u8| -> Pair {
        let mean = |a: u8, b: u8| thresholds[usize::from((a + b + 1) >> 1).min(51)];
        [mean(p, q), mean(chroma_qp(p, 0), chroma_qp(q, 0))]
    };
    let width = picture.luma.width / 16;
    for x in 0..width {
        let here = record(x, y);
        let qp = quantizers[x];
        let left = (x > 0).then(|| (record(x - 1, y), quantizers[x - 1]));
        let above = (y > 0).then(|| (record(x, y - 1), quantizers_above[x]));
        for (kind, outer) in [(EdgeKind::Vertical, left), (EdgeKind::Horizontal, above)] {
            if let Some((other, other_qp)) = outer {
                let strengths = outer_strengths(here, other, kind);
                filter(picture, kind, (x, y), 0, strengths, &thresholds(other_qp, qp));
            }
            if inside_is_smooth(here) {
                continue;
            }
            // The 8x8 transform leaves only the edge in the middle.
            let own = thresholds(qp, qp);
            for edge in (1..4).filter(|edge| !here.wide || edge % 2 == 0) {
                let strengths = inner_strengths(here, kind, edge);
                filter(picture, kind, (x, y), edge, strengths, &own);
            }
        }
    }
}

/// Whether nothing inside the macroblock can make an edge: it moves as a whole
/// and has no coefficients.
fn inside_is_smooth(record: &Record) -> bool {
    record.filled == 0
        && match record.kind {
            Kind::Inter(Shape::Whole) => true,
            Kind::Skip | Kind::Direct => record.moves.iter().all(Moves::is_uniform),
            _ => false,
        }
}

/// Raster position of the block `along` an edge that lies `across` blocks
/// into the macroblock.
fn block(kind: EdgeKind, across: usize, along: usize) -> usize {
    match kind {
        EdgeKind::Vertical => along * 4 + across,
        EdgeKind::Horizontal => across * 4 + along,
    }
}

/// How strongly to filter between two inter blocks, spec 8.7.2.1. No picture
/// is in both lists, so each list can be compared by itself.
fn strength(p: (&Record, usize), q: (&Record, usize)) -> u8 {
    if p.0.filled >> p.1 & 1 == 1 || q.0.filled >> q.1 & 1 == 1 {
        return 2;
    }
    // A whole sample apart, counted in quarters.
    let far = |a: i16, b: i16| (i32::from(a) - i32::from(b)).abs() >= 4;
    let differ = p.0.moves.iter().zip(&q.0.moves).any(|(a, b)| match (a.of(p.1), b.of(q.1)) {
        (Some((from, a)), Some((other, b))) => from != other || far(a.x, b.x) || far(a.y, b.y),
        (a, b) => a.is_some() != b.is_some(),
    });
    differ.into()
}

/// Strengths along the edge to the macroblock before this one.
fn outer_strengths(record: &Record, other: &Record, kind: EdgeKind) -> [u8; 4] {
    if record.kind.is_intra() || other.kind.is_intra() {
        return [4; 4];
    }
    std::array::from_fn(|along| {
        strength((other, block(kind, 3, along)), (record, block(kind, 0, along)))
    })
}

/// Strengths along an edge inside the macroblock.
fn inner_strengths(record: &Record, kind: EdgeKind, edge: usize) -> [u8; 4] {
    if record.kind.is_intra() {
        return [3; 4];
    }
    std::array::from_fn(|along| {
        strength((record, block(kind, edge - 1, along)), (record, block(kind, edge, along)))
    })
}

/// Filters one edge in all three planes.
fn filter(
    picture: &mut Picture,
    kind: EdgeKind,
    (x, y): (usize, usize),
    edge: usize,
    strengths: [u8; 4],
    [luma, chroma]: &Pair,
) {
    if strengths == [0; 4] {
        return;
    }
    // Where the macroblock starts, counting the margin, and then the edge.
    let place = |size: usize, margin: usize, inside: usize| {
        let (x, y) = (x * size + margin, y * size + margin);
        match kind {
            EdgeKind::Vertical => (x + inside, y),
            EdgeKind::Horizontal => (x, y + inside),
        }
    };
    if luma.alpha > 0 && luma.beta > 0 {
        let plane = &mut picture.luma;
        let (x, y) = place(16, plane.margin, edge * 4);
        let edge = Edge { kind, x, y, length: 16, bs: &strengths };
        filter_luma_edge(&mut plane.samples, plane.stride, &edge, luma);
    }
    // Chroma has half the edges: those of its own 4x4 blocks.
    if edge.is_multiple_of(2) && chroma.alpha > 0 && chroma.beta > 0 {
        let [u, v] = &mut picture.chroma;
        let (x, y) = place(8, u.margin, edge * 2);
        let edge = Edge { kind, x, y, length: 8, bs: &strengths };
        filter_chroma_edges([&mut u.samples, &mut v.samples], u.stride, &edge, [chroma, chroma]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::macroblock::Moves;
    use super::super::planes::Mv;
    use super::*;

    fn moving(x: i16, y: i16, count: u8) -> Record {
        Record {
            kind: Kind::Inter(Shape::Whole),
            filled: if count > 0 { 0xffff } else { 0 },
            moves: [Moves::whole(0, Mv { x, y }), Moves::NONE],
            ..Record::EMPTY
        }
    }

    #[test]
    fn strengths_follow_coefficients_and_vectors() {
        let still = moving(0, 0, 0);
        let across = |other: &Record| outer_strengths(&still, other, EdgeKind::Vertical);
        assert_eq!(across(&still), [0; 4]);
        assert_eq!(across(&moving(3, -3, 0)), [0; 4]);
        assert_eq!(across(&moving(4, 0, 0)), [1; 4]);
        assert_eq!(across(&moving(0, -4, 0)), [1; 4]);
        assert_eq!(across(&moving(0, 0, 1)), [2; 4]);
        assert_eq!(across(&Record { kind: Kind::Intra4x4, ..still }), [4; 4]);
        assert_eq!(across(&Record { kind: Kind::Pcm, ..still }), [4; 4]);

        // The same vector, but from another picture, or from another list.
        let other = Record { moves: [Moves::whole(1, Mv::ZERO), Moves::NONE], ..still };
        assert_eq!(across(&other), [1; 4]);
        let mut half = other;
        half.moves[0].references = [0, 0, 0, 1];
        assert_eq!(across(&half), [0, 0, 1, 1]);
        assert_eq!(across(&Record { moves: [Moves::NONE, still.moves[0]], ..still }), [1; 4]);

        // With one from each list, both vectors have to be near.
        let both = |first, second| Record { moves: [first, second].map(|mv| Moves::whole(0, mv)), ..still };
        let (near, far) = (Mv { x: 3, y: 0 }, Mv { x: 4, y: 0 });
        assert_eq!(across(&both(Mv::ZERO, Mv::ZERO)), [1; 4]);
        let pair = |second| outer_strengths(&both(Mv::ZERO, Mv::ZERO), &both(near, second), EdgeKind::Vertical);
        assert_eq!(pair(near), [0; 4]);
        assert_eq!(pair(far), [1; 4]);
        // A direct macroblock can have quarters that stand still.
        let mut direct = Record { kind: Kind::Direct, ..both(far, near) };
        assert!(inside_is_smooth(&direct));
        direct.moves[0].set((2, 0), (2, 2), (0, Mv::ZERO));
        assert!(!inside_is_smooth(&direct));
        assert_eq!(inner_strengths(&direct, EdgeKind::Vertical, 2), [1, 1, 0, 0]);

        // Only the lower right block has coefficients.
        let mut record = still;
        record.filled = 1 << 15;
        assert!(!inside_is_smooth(&record));
        assert_eq!(inner_strengths(&record, EdgeKind::Vertical, 3), [0, 0, 0, 2]);
        assert_eq!(inner_strengths(&record, EdgeKind::Vertical, 2), [0; 4]);
        assert_eq!(outer_strengths(&still, &record, EdgeKind::Vertical), [0, 0, 0, 2]);
        assert_eq!(outer_strengths(&still, &record, EdgeKind::Horizontal), [0, 0, 0, 2]);
        // The upper half moves on its own.
        let mut record = Record { kind: Kind::Inter(Shape::Rows), ..still };
        record.moves[0].vectors[..8].fill(Mv { x: 0, y: 8 });
        assert_eq!(inner_strengths(&record, EdgeKind::Horizontal, 2), [1; 4]);
        assert_eq!(inner_strengths(&record, EdgeKind::Vertical, 2), [0; 4]);
        assert_eq!(inner_strengths(&Record { kind: Kind::Pcm, ..still }, EdgeKind::Vertical, 1), [3; 4]);
    }
}
