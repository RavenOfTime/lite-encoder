//! Deblocking the finished picture, spec 8.7: which edges, how strongly and
//! in which order. The filters themselves are the decoder's.

use super::macroblock::{Kind, Record, Shape};
use super::planes::{Mv, Picture};
use crate::codec::h264::deblock::{
    filter_chroma_edges, filter_luma_edge, Edge, EdgeKind, Thresholds,
};
use crate::codec::h264::mb::chroma_qp;

/// Thresholds for luma and for chroma.
type Pair = [Thresholds; 2];

/// Filters every edge of the picture, one macroblock after the other: upright
/// edges from the left, then level edges from the top, spec 8.7.
pub(super) fn deblock(picture: &mut Picture, records: &[Record], qp: u8) {
    // Raw macroblocks count as quantised at 0, spec 8.7.2.2. All others share
    // one quantizer, so there are only three mixtures.
    let thresholds = |p: u8, q: u8| -> Pair {
        let mean = |a: u8, b: u8| (i32::from(a) + i32::from(b) + 1) >> 1;
        [
            Thresholds::new(mean(p, q), 0, 0),
            Thresholds::new(mean(chroma_qp(p, 0), chroma_qp(q, 0)), 0, 0),
        ]
    };
    let mixtures = [thresholds(qp, qp), thresholds(qp, 0), thresholds(0, 0)];
    let raw = |record: &Record| usize::from(record.kind == Kind::Pcm);
    let width = picture.luma.width / 16;
    for (address, record) in records.iter().enumerate() {
        let (x, y) = (address % width, address / width);
        let left = (x > 0).then(|| &records[address - 1]);
        let above = (y > 0).then(|| &records[address - width]);
        for (kind, outer) in [(EdgeKind::Vertical, left), (EdgeKind::Horizontal, above)] {
            if let Some(other) = outer {
                let strengths = outer_strengths(record, other, kind);
                filter(picture, kind, (x, y), 0, strengths, &mixtures[raw(record) + raw(other)]);
            }
            if inside_is_smooth(record) {
                continue;
            }
            for edge in 1..4 {
                let strengths = inner_strengths(record, kind, edge);
                filter(picture, kind, (x, y), edge, strengths, &mixtures[2 * raw(record)]);
            }
        }
    }
}

/// Whether nothing inside the macroblock can make an edge: one vector and no
/// coefficients.
fn inside_is_smooth(record: &Record) -> bool {
    matches!(record.kind, Kind::Skip | Kind::Inter(Shape::Whole))
        && record.counts[..16] == [0; 16]
}

/// Raster position of the block `along` an edge that lies `across` blocks
/// into the macroblock.
fn block(kind: EdgeKind, across: usize, along: usize) -> usize {
    match kind {
        EdgeKind::Vertical => along * 4 + across,
        EdgeKind::Horizontal => across * 4 + along,
    }
}

/// How strongly to filter between two inter blocks, spec 8.7.2.1. Both use
/// the only reference picture.
fn strength(p: (&Record, usize), q: (&Record, usize)) -> u8 {
    if p.0.counts[p.1] != 0 || q.0.counts[q.1] != 0 {
        return 2;
    }
    let (a, b): (Mv, Mv) = (p.0.motion[p.1], q.0.motion[q.1]);
    // A whole sample apart, counted in quarters.
    let far = |a: i16, b: i16| (i32::from(a) - i32::from(b)).abs() >= 4;
    u8::from(far(a.x, b.x) || far(a.y, b.y))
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
    use super::*;

    fn moving(x: i16, y: i16, count: u8) -> Record {
        Record {
            kind: Kind::Inter(Shape::Whole),
            counts: [count; 24],
            motion: [Mv { x, y }; 16],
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

        // Only the lower right block has coefficients.
        let mut record = still;
        record.counts[15] = 1;
        assert!(!inside_is_smooth(&record));
        assert_eq!(inner_strengths(&record, EdgeKind::Vertical, 3), [0, 0, 0, 2]);
        assert_eq!(inner_strengths(&record, EdgeKind::Vertical, 2), [0; 4]);
        assert_eq!(outer_strengths(&still, &record, EdgeKind::Vertical), [0, 0, 0, 2]);
        assert_eq!(outer_strengths(&still, &record, EdgeKind::Horizontal), [0, 0, 0, 2]);
        // The upper half moves on its own.
        let mut record = Record { kind: Kind::Inter(Shape::Rows), ..still };
        record.motion[..8].fill(Mv { x: 0, y: 8 });
        assert_eq!(inner_strengths(&record, EdgeKind::Horizontal, 2), [1; 4]);
        assert_eq!(inner_strengths(&record, EdgeKind::Vertical, 2), [0; 4]);
        assert_eq!(inner_strengths(&Record { kind: Kind::Pcm, ..still }, EdgeKind::Vertical, 1), [3; 4]);
    }
}
