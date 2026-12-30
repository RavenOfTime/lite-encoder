//! Quantizers that differ from place to place in a film: finer ones where errors
//! are easy to see, see [`encode_common::adaptive`]. (For single pictures
//! [`super::segments`] has its own way.)
//!
//! A macroblock belongs to one of four segments (RFC 6386, 9.3), each with its own
//! distance from the quantizer of the picture. To say which one takes bits for every
//! macroblock, so only those pictures do it that others are built on. The rest go by
//! the map that was told last, which costs nothing.
//!
//! [`encode_common::adaptive`]: crate::codec::encode_common::adaptive

use std::sync::Arc;

use super::rate::{index_of, level_at};
use super::syntax::Extras;
use crate::codec::encode_common::adaptive::Texture;

/// Which part of what [`encode_common::adaptive`] wishes is done. It was made for
/// H.264, and all of it costs more here than it gains.
///
/// [`encode_common::adaptive`]: crate::codec::encode_common::adaptive
const PART: f64 = 0.35;

/// How much coarser each segment is than the picture, in levels as in
/// [`super::rate`].
const COARSER: [f64; 4] = [-2.4, -1.0, 0.0, 1.0];

/// How far the quantizer of a segment may be off, in steps of the tables, before
/// the distances are told again.
const TOLERANCE: i16 = 2;

/// The segment of every macroblock, by rows.
pub type Map = Arc<Vec<u8>>;

/// The map that suits a picture with this texture.
pub fn map(texture: &Texture) -> Map {
    // Any quantizer that is far enough from both ends.
    const MIDDLE: u8 = 26;
    let segment_for = |wish: u8| {
        let coarser = PART * (f64::from(wish) - f64::from(MIDDLE));
        let distance = |segment: usize| (COARSER[segment] - coarser).abs();
        (1..4).fold(0, |best, segment| if distance(segment) < distance(best) { segment } else { best }) as u8
    };
    Arc::new(texture.quantizers(MIDDLE.into()).into_iter().map(segment_for).collect())
}

/// The distances of the segments from a picture's quantizer and from the level of its
/// loop filter. `last` is what a decoder knows, if there has been anything since the
/// last key picture.
pub fn extras(index: u8, last: Option<Extras>, filter_level: impl Fn(u8) -> i32) -> Extras {
    let wanted = COARSER.map(|coarser| i16::from(index_of(level_at(index) + coarser)) - i16::from(index));
    let is_near = |last: &Extras| {
        last.quantizers.iter().zip(wanted).all(|(&told, wanted)| (i16::from(told) - wanted).abs() <= TOLERANCE)
    };
    last.filter(is_near).unwrap_or_else(|| Extras {
        quantizers: wanted.map(|distance| distance as i8),
        levels: wanted.map(|distance| (filter_level(moved(index, distance)) - filter_level(index)) as i8),
    })
}

fn moved(index: u8, distance: i16) -> u8 {
    (i16::from(index) + distance).clamp(0, 127) as u8
}

/// The quantizers of all segments.
pub fn quantizers(index: u8, extras: &Extras) -> [u8; 4] {
    extras.quantizers.map(|distance| moved(index, distance.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_are_told_again_only_if_they_are_off() {
        let level = |index: u8| i32::from(index) / 2;
        for index in 0..=127 {
            let new = extras(index, None, level);
            assert!(new.quantizers.is_sorted() && new.levels.is_sorted(), "{index} {new:?}");
            assert_eq!((new.quantizers[2], new.levels[2]), (0, 0));
            assert!(quantizers(index, &new).iter().all(|&index| index <= 127));
            assert_eq!(extras(index, Some(new), level), new);
        }
        let old = extras(100, None, level);
        assert_ne!(extras(20, Some(old), level), old);
    }
}
