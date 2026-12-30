//! Quantizers that differ from place to place: finer ones where errors are easy
//! to see, see [`encode_common::adaptive`].
//!
//! A block belongs to one of eight segments, each of which has its own distance
//! from the quantizer of the picture. Saying which one takes bits for every
//! block, so only the pictures that others are built on do it. The rest of them
//! go by the map that was told last, as 6.4.12 has it, which costs nothing.
//!
//! [`encode_common::adaptive`]: crate::codec::encode_common::adaptive

use std::sync::Arc;

use super::decide::Spot;
use super::headers::cost;
use super::places::{self, Uses};
use super::rate::{index_of, level_at};
use crate::codec::vp9::header::Segmentation;
use crate::codec::vp9::modes::ModeRow;

/// Which part of what [`encode_common::adaptive`] wishes is done. It was made for
/// H.264. Here all of it cost 7 % more bits at the same PSNR over eight clips, and
/// gained nothing by structural similarity; this much costs 2 % and keeps skies
/// and dark corners clean.
///
/// [`encode_common::adaptive`]: crate::codec::encode_common::adaptive
const PART: f64 = 0.35;

/// How much coarser the first segment is than the picture, and how much coarser
/// each one is than the one before, in levels as in [`super::rate`].
const FIRST: f64 = -4.0;
const STEP: f64 = 1.0;

/// How far the quantizer of a segment may be off, in steps of the tables, before
/// the distances are told again.
const TOLERANCE: i16 = 2;

/// The segment for something that should be this much coarser than the picture.
fn segment_for(coarser: f64) -> u8 {
    ((coarser - FIRST) / STEP).round().clamp(0.0, 7.0) as u8
}

/// The distances of all segments from a picture's quantizer.
fn distances(index: u8) -> [i16; 8] {
    std::array::from_fn(|segment| {
        let level = level_at(index) + FIRST + STEP * segment as f64;
        i16::from(index_of(level)) - i16::from(index)
    })
}

/// The segment of every position of 8x8 samples, by rows, as a decoder keeps it.
pub(super) type Map = Arc<Vec<u8>>;

/// What a picture knows of its segments.
pub(super) struct Segments {
    cols: usize,
    rows: usize,
    from: From,
}

enum From {
    /// A new map is told: how much coarser every 16x16 samples should be, by
    /// rows, and what it costs to name each segment.
    Wishes(Arc<Vec<i8>>, [u16; 8]),
    Map(Map),
}

impl Segments {
    /// The segments of a picture that tells a new map.
    pub(super) fn told(wishes: Arc<Vec<i8>>, (rows, cols): (usize, usize)) -> Self {
        let mut segments = Segments { cols, rows, from: From::Wishes(wishes, [0; 8]) };
        // As if all blocks were of 32x32 samples, to have something to go by.
        let mut uses = Uses::new();
        for row in (0..rows).step_by(4) {
            for col in (0..cols).step_by(4) {
                say(segments.of(Spot { row, col, size: 9 }), |node, bit| uses.count(places::SEGMENT_TREE + node, bit.into()));
            }
        }
        let probs = tree_probs(&uses);
        if let From::Wishes(_, prices) = &mut segments.from {
            *prices = std::array::from_fn(|segment| {
                let mut bits = 0;
                say(segment as u8, |node, bit| bits += cost(bit, probs[node]) as u16);
                bits
            });
        }
        segments
    }

    /// Those of one that goes by the last map.
    pub(super) fn kept(map: Map, (rows, cols): (usize, usize)) -> Self {
        Segments { cols, rows, from: From::Map(map) }
    }

    /// The segment of a block.
    pub(super) fn of(&self, spot: Spot) -> u8 {
        let area = spot.area();
        let (down, right) = ((spot.row + area.high / 8).min(self.rows), (spot.col + area.wide / 8).min(self.cols));
        match &self.from {
            From::Wishes(wishes, _) => {
                let wide = self.cols.div_ceil(2);
                let (mut sum, mut count) = (0, 0);
                for row in spot.row / 2..down.div_ceil(2) {
                    for &wish in &wishes[row * wide..][spot.col / 2..right.div_ceil(2)] {
                        sum += i32::from(wish);
                        count += 1;
                    }
                }
                segment_for(PART * f64::from(sum) / f64::from(count.max(1)))
            }
            From::Map(map) => {
                let rows = map.chunks_exact(self.cols).take(down).skip(spot.row);
                rows.flat_map(|row| &row[spot.col..right]).copied().min().unwrap_or(0)
            }
        }
    }

    /// What it costs to name a segment.
    pub(super) fn price(&self, segment: u8) -> u16 {
        match &self.from {
            From::Wishes(_, prices) => prices[usize::from(segment)],
            From::Map(_) => 0,
        }
    }
}

/// Calls `f` for every step down the tree to a segment, with the number of the
/// probability. Each bit of the number is one step.
fn say(segment: u8, mut f: impl FnMut(usize, bool)) {
    let segment = usize::from(segment);
    f(0, segment & 4 != 0);
    f(1 + (segment >> 2), segment & 2 != 0);
    f(3 + (segment >> 1), segment & 1 != 0);
}

/// The probabilities that suit a map of blocks.
pub(super) fn tree_probs(uses: &Uses) -> [u8; 7] {
    std::array::from_fn(|node| {
        let [zeros, ones] = uses.get(places::SEGMENT_TREE + node);
        match zeros + ones {
            // That is what it is when nothing is said.
            0 => 255,
            all => ((256 * u64::from(zeros) + u64::from(all) / 2) / u64::from(all)).clamp(1, 255) as u8,
        }
    })
}

/// The map of a picture that is coded.
pub(super) fn map(modes: &[Vec<ModeRow>], (rows, cols): (usize, usize)) -> Map {
    let mut map = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for modes in &modes[row / 8] {
            map.extend(modes.cols().map(|col| modes.block(row, col).segment_id));
        }
    }
    Arc::new(map)
}

/// What the header says of the segments. `last` is what a decoder knows, if
/// there has been anything since the last key picture.
pub(super) fn header(index: u8, tells_map: bool, last: Option<&Segmentation>) -> Segmentation {
    let wanted = distances(index);
    let mut segmentation = Segmentation {
        enabled: true,
        update_map: tells_map,
        update_data: false,
        temporal_update: false,
        tree_probs: [255; 7],
        pred_probs: [255; 3],
        ..last.cloned().unwrap_or_default()
    };
    let is_off = |segment: usize| (segmentation.feature_data[segment][0] - wanted[segment]).abs() > TOLERANCE;
    if last.is_none() || (0..8).any(is_off) {
        segmentation.update_data = true;
        segmentation.abs_or_delta_update = false;
        for (segment, &distance) in wanted.iter().enumerate() {
            segmentation.feature_enabled[segment][0] = distance != 0;
            segmentation.feature_data[segment][0] = distance;
        }
    }
    segmentation
}

/// The index of a segment's quantizer in the tables.
pub(super) fn index_in(segmentation: &Segmentation, index: u8, segment: usize) -> u8 {
    if !segmentation.enabled {
        return index;
    }
    (i16::from(index) + segmentation.feature_data[segment][0]).clamp(0, 255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_are_finer_and_coarser_than_the_picture() {
        for index in 1..=255 {
            let distances = distances(index);
            assert!(distances.is_sorted(), "{index}: {distances:?}");
            assert_eq!(distances[4], 0, "{index}");
            assert!(distances.iter().all(|distance| (1..=255).contains(&(i16::from(index) + distance))));
        }
        assert_eq!([-9.0, -4.0, -0.6, -0.4, 0.4, 3.0, 9.0].map(segment_for), [0, 0, 3, 4, 4, 7, 7]);
    }

    #[test]
    fn a_block_takes_the_mean_of_its_wishes_or_the_finest_of_the_map() {
        // 5x3 positions, which are 3x2 blocks of 16x16 samples.
        let told = Segments::told(Arc::new(vec![-8, 0, 6, 0, 0, 6]), (3, 5));
        let spot = |row, col, size| Spot { row, col, size };
        assert_eq!(told.of(spot(0, 0, 3)), 1);
        assert_eq!(told.of(spot(1, 1, 6)), 3, "half of it wants to be finer by 8");
        assert_eq!(told.of(spot(0, 0, 12)), 4);
        assert_eq!(told.of(spot(2, 4, 3)), 6);
        assert!(told.price(3) < told.price(0), "nothing is that fine");
        let kept = Segments::kept(Arc::new((0..15).map(|i| 7 - i / 2).collect()), (3, 5));
        assert_eq!(kept.of(spot(0, 0, 3)), 7);
        assert_eq!(kept.of(spot(0, 0, 12)), 0);
        assert_eq!(kept.of(spot(0, 2, 6)), 3);
        assert_eq!(kept.price(0), 0);
    }

    #[test]
    fn distances_are_only_told_when_they_have_changed() {
        let first = header(120, true, None);
        assert!(first.update_data && first.update_map);
        let second = header(121, false, Some(&first));
        assert!(!second.update_data && !second.update_map);
        assert_eq!(second.feature_data, first.feature_data);
        let third = header(20, false, Some(&second));
        assert!(third.update_data);
        assert!((0..8).all(|segment| index_in(&third, 20, segment) > 0));
    }
}
