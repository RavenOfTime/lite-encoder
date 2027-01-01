//! Undoing the prediction of DC (7.8).
//!
//! The mean of a block is close to those of the blocks around it that are
//! predicted from the same picture. The rows go from below up, not in coded
//! order.

use super::layout::Blocks;

/// The last DC of a block that is predicted from each picture, in this plane.
pub type Last = [i16; 3];

/// The prediction for the block at `at` of the kind `source`.
#[inline(always)]
pub fn predicted(values: &Blocks<i16>, sources: &Blocks<u8>, at: usize, source: u8, last: &Last) -> i16 {
    let below = at - sources.stride;
    let places = [at - 1, below - 1, below, below + 1];
    let mut known = 0;
    for (number, &place) in places.iter().enumerate() {
        known |= usize::from(sources.values[place] == source) << number;
    }
    let [left, below_left, below, below_right] = places.map(|place| i32::from(values.values[place]));
    // Table 7.47. The divisions round towards 0.
    let sum = match known {
        0 => return last[usize::from(source)],
        1 | 3 => left,
        2 => below_left,
        4 | 6 | 12 => below,
        5 => (left + below) / 2,
        8 => below_right,
        9 | 11 | 13 => (75 * left + 53 * below_right) / 128,
        10 => (below_left + below_right) / 2,
        14 => (3 * (below_left + below_right) + 10 * below) / 16,
        _ => {
            // 7 and 15.
            let sum = (29 * (left + below) - 26 * below_left) / 32;
            let is_far = |value: i32| (sum - value).abs() > 128;
            if is_far(below) {
                below
            } else if is_far(left) {
                left
            } else if is_far(below_left) {
                below_left
            } else {
                sum
            }
        }
    };
    sum as i16
}
