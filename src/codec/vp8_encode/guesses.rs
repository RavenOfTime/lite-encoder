//! All ten predictions of a 4x4 block at once (RFC 6386, 12.3).
//!
//! The samples to the left, from the lowest up, the corner and those above are one
//! line of thirteen. All modes but the first four take the means of neighbours in
//! it, so these are made once.

/// By line and by mode, in the order of [`BlockMode`](crate::codec::vp8::modes::BlockMode).
/// There is room for sixteen modes, since loops over sixteen are the fastest.
pub type Guesses = [[[u8; 4]; 16]; 4];

/// `above` starts with the corner.
#[inline(always)]
pub fn all_guesses(above: &[u8; 9], left: &[u8; 4]) -> Guesses {
    let mut edge = [0u8; 18];
    for (to, &from) in edge.iter_mut().zip(left.iter().rev().chain(above)) {
        *to = from;
    }
    edge[13] = above[8];
    // Of each sample and the next one, and of each sample and both beside it.
    let mut twos = [0u8; 16];
    let mut threes = [0u8; 16];
    for i in 0..16 {
        let (one, two) = (u16::from(edge[i]), u16::from(edge[i + 1]));
        twos[i] = ((one + two + 1) >> 1) as u8;
        threes[i] = ((one + 2 * two + u16::from(edge[i + 2]) + 2) >> 2) as u8;
    }
    let four = |line: &[u8; 16], from: usize| [line[from], line[from + 1], line[from + 2], line[from + 3]];
    // The one before the first is the mean of three with the lowest one twice.
    let lowest = ((3 * u16::from(left[3]) + u16::from(left[2]) + 2) >> 2) as u8;
    let sum: u16 = above[1..5].iter().chain(left).map(|&sample| u16::from(sample)).sum();
    let mean = ((sum + 4) >> 3) as u8;
    let corner = i16::from(above[0]);
    let mut out = [[[0; 4]; 16]; 4];
    for (y, line) in out.iter_mut().enumerate() {
        let step = i16::from(left[y]) - corner;
        line[0] = [mean; 4];
        line[1] = std::array::from_fn(|x| (i16::from(above[1 + x]) + step).clamp(0, 255) as u8);
        line[2] = four(&threes, 4);
        line[3] = [if y == 3 { lowest } else { threes[2 - y] }; 4];
        line[4] = four(&threes, 5 + y);
        line[5] = four(&threes, 3 - y);
    }
    // To the right of vertical, and to the left of it: the last sample of the two
    // lower rows does not go on as the others do.
    let (half, whole) = (four(&twos, 4), four(&threes, 3));
    out[0][6] = half;
    out[1][6] = whole;
    out[2][6] = [threes[2], half[0], half[1], half[2]];
    out[3][6] = [threes[1], whole[0], whole[1], whole[2]];
    out[0][7] = four(&twos, 5);
    out[1][7] = four(&threes, 5);
    out[2][7] = [twos[6], twos[7], twos[8], threes[9]];
    out[3][7] = [threes[6], threes[7], threes[8], threes[10]];
    // Below horizontal: from the lowest on, twos and threes in turn.
    let turns = [
        twos[0], threes[0], twos[1], threes[1], twos[2], threes[2], twos[3], threes[3], threes[4], threes[5],
    ];
    // Above it.
    let last = left[3];
    let ups = [twos[2], threes[1], twos[1], threes[0], twos[0], lowest, last, last, last, last];
    for (y, line) in out.iter_mut().enumerate() {
        line[8] = std::array::from_fn(|x| turns[6 - 2 * y + x]);
        line[9] = std::array::from_fn(|x| ups[2 * y + x]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vp8::intra::block_prediction;
    use crate::codec::vp8::modes::BlockMode;

    #[test]
    fn they_are_those_of_the_decoder() {
        let mut state = 5u32;
        for round in 0..500 {
            let mut edge = [0u8; 13];
            for sample in &mut edge {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *sample = if round % 3 == 0 { (state >> 31) as u8 * 255 } else { (state >> 24) as u8 };
            }
            let (above, left) = (edge[..9].try_into().unwrap(), edge[9..].try_into().unwrap());
            let all = all_guesses(&above, &left);
            for mode in BlockMode::ALL {
                let guess = all.map(|line| line[mode as usize]);
                assert_eq!(guess, block_prediction(&above, &left, mode), "{mode:?} of {edge:?}");
            }
        }
    }
}
