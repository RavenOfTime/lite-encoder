//! Coding the levels of a transform block, spec 7.3.8.11 and 9.3.4.2.3 to
//! 9.3.4.2.7.

use super::bins::{at, Bins};
use super::scan::{groups, large_offset, Scan, LARGE, PLACES, SMALL, WITHIN};

/// What kind of transform block it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Kind {
    pub(super) log2_size: u32,
    pub(super) luma: bool,
    pub(super) scan: Scan,
}

/// The levels of one group in the order they are coded, the last first, and
/// a bit for each that is not 0.
pub(super) type Group = [i16; 16];

/// Takes a group out of a block of levels that lie row by row.
#[inline(always)]
pub(super) fn gather(levels: &[i16], size: usize, [x, y]: [u8; 2], scan: Scan) -> Group {
    let start = usize::from(y) * 4 * size + usize::from(x) * 4;
    let mut square = [0; 16];
    for (row, line) in square.as_chunks_mut::<4>().0.iter_mut().zip(levels[start..].chunks(size)) {
        row.copy_from_slice(&line[..4]);
    }
    let mut group = [0; 16];
    for (to, &from) in group.iter_mut().zip(&PLACES[scan as usize]) {
        *to = square[usize::from(from & 15)];
    }
    group
}

/// Which groups have any level that is not 0: a bit for each column of groups.
pub(super) fn busy(levels: &[i16], size: usize) -> [u32; 8] {
    match size {
        4 => busy_of::<4>(levels),
        8 => busy_of::<8>(levels),
        16 => busy_of::<16>(levels),
        _ => busy_of::<32>(levels),
    }
}

#[inline(always)]
fn busy_of<const N: usize>(levels: &[i16]) -> [u32; 8] {
    let mut rows = [0; 8];
    for (row, lines) in rows.iter_mut().zip(levels.as_chunks::<N>().0.as_chunks::<4>().0) {
        let [a, b, c, d] = lines;
        let any: [i16; N] = std::array::from_fn(|x| a[x] | b[x] | c[x] | d[x]);
        for (x, any) in any.as_chunks::<4>().0.iter().enumerate() {
            *row |= u32::from(*any != [0; 4]) << x;
        }
    }
    rows
}

#[inline(always)]
pub(super) fn mask_of(group: &Group) -> u32 {
    group.iter().enumerate().fold(0, |mask, (n, &level)| mask | u32::from(level != 0) << n)
}

/// `last_sig_coeff_x_prefix` or `last_sig_coeff_y_prefix`, and how many bits
/// come after it with which value, spec 7-74 to 7-77.
#[inline(always)]
pub(super) fn last_parts(position: u32) -> (u32, u32, u32) {
    if position < 4 {
        return (position, 0, 0);
    }
    let bits = position.ilog2() - 1;
    let upper = position >> bits & 1;
    (2 * (bits + 1) + upper, bits, position & ((1 << bits) - 1))
}

/// The first context of the prefix, and by how many decisions it moves on, spec
/// 9.3.4.2.3.
#[inline(always)]
pub(super) fn last_contexts(kind: Kind) -> (usize, u32) {
    let log2 = kind.log2_size;
    if kind.luma {
        ((3 * (log2 - 2) + ((log2 - 1) >> 2)) as usize, (log2 + 1) >> 2)
    } else {
        (15, log2 - 2)
    }
}

/// The first of the four contexts of `coeff_abs_level_greater1_flag`, and
/// that of `coeff_abs_level_greater2_flag`, for a group. `after_large` is
/// whether the last flag of the group coded before left `greater1Ctx` at 0.
#[inline(always)]
pub(super) fn size_contexts(luma: bool, first_group: bool, after_large: bool) -> (usize, usize) {
    let set = if luma && !first_group { 2 } else { 0 } + usize::from(after_large);
    if luma {
        (at::GREATER1 + 4 * set, at::GREATER2 + set)
    } else {
        (at::GREATER1 + 16 + 4 * set, at::GREATER2 + 4 + set)
    }
}

/// The first context of `sig_coeff_flag` in a group and what each place adds.
/// The very first level of a block has the first one of all, see
/// [`first_context`].
#[inline(always)]
pub(super) fn used_contexts(kind: Kind, first_group: bool, beside: usize) -> (usize, &'static [u8; 16]) {
    let base = at::SIG + if kind.luma { 0 } else { 27 };
    if kind.log2_size == 2 {
        return (base, &SMALL[kind.scan as usize]);
    }
    let later = if kind.luma && !first_group { 3 } else { 0 };
    let offset = large_offset(kind.log2_size, kind.luma, kind.scan);
    (base + offset + later, &LARGE[beside & 3][kind.scan as usize])
}

/// The context of `sig_coeff_flag` for the level of the mean.
#[inline(always)]
pub(super) fn first_context(luma: bool) -> usize {
    at::SIG + if luma { 0 } else { 27 }
}

/// How many bits `coeff_abs_level_remaining` takes, spec 9.3.3.11.
#[inline(always)]
pub(super) fn remaining_length(value: u32, rice: u32) -> u32 {
    if value < 4 << rice {
        (value >> rice) + 1 + rice
    } else {
        let value = value - (4 << rice);
        // Each step doubles the range that `k` more bits tell apart.
        let doubled = ((value >> (rice + 1)) + 1).ilog2();
        4 + doubled + 1 + rice + 1 + doubled
    }
}

#[inline(always)]
fn write_remaining<B: Bins>(bins: &mut B, value: u32, rice: u32) {
    if value < 4 << rice {
        let ones = value >> rice;
        bins.even((1 << (ones + 1)) - 2, ones + 1);
        bins.even(value & ((1 << rice) - 1), rice);
    } else {
        let value = value - (4 << rice);
        let doubled = ((value >> (rice + 1)) + 1).ilog2();
        let bits = rice + 1 + doubled;
        let ones = 4 + doubled;
        bins.even((1 << (ones + 1)) - 2, ones + 1);
        bins.even(value - (((1 << doubled) - 1) << (rice + 1)), bits);
    }
}

/// Which groups to the right (1) and below (2) have levels. `rows` has a bit
/// for each column of groups.
#[inline(always)]
pub(super) fn beside(rows: &[u32; 9], [x, y]: [u8; 2]) -> usize {
    let (x, y) = (usize::from(x & 7), usize::from(y & 7));
    (rows[y] >> (x + 1) & 1 | (rows[y + 1] >> x & 1) << 1) as usize
}

/// `residual_coding`, spec 7.3.8.11, of a block that has a level which is not
/// 0. A sign that is hidden is not checked here.
pub(super) fn write<B: Bins>(bins: &mut B, levels: &[i16], kind: Kind) {
    let Kind { log2_size, luma, scan } = kind;
    let size = 1usize << log2_size;
    let order = groups(log2_size, scan);
    let busy = busy(levels, size);
    let is_busy = |[x, y]: [u8; 2]| busy[usize::from(y & 7)] >> x & 1 != 0;
    let last_group = order.iter().rposition(|&place| is_busy(place));
    let Some(last_group) = last_group else {
        debug_assert!(false, "an empty block is not coded");
        return;
    };
    let mut group = gather(levels, size, order[last_group], scan);
    let mut mask = mask_of(&group);
    let last = 31 - mask.leading_zeros();

    let [x, y] = order[last_group];
    let [x_in, y_in] = WITHIN[scan as usize][last as usize & 15];
    write_last(bins, u32::from(x * 4 + x_in), u32::from(y * 4 + y_in), kind);

    let mut rows = [0u32; 9];
    let mut after_large = false;
    for g in (0..=last_group).rev() {
        let place = order[g];
        let beside = beside(&rows, place);
        if g != last_group {
            let any = is_busy(place);
            if g > 0 {
                let context = at::CODED_GROUP + if luma { 0 } else { 2 } + usize::from(beside != 0);
                bins.bin(context, any.into());
                if !any {
                    continue;
                }
            }
            group = gather(levels, size, place, scan);
            mask = mask_of(&group);
        }
        rows[usize::from(place[1] & 7)] |= 1 << place[0];

        let (base, adds) = used_contexts(kind, g == 0, beside);
        let end = if g == last_group { last } else { 16 };
        for n in (1..end).rev() {
            bins.bin(base + usize::from(adds[n as usize & 15]), mask >> n & 1);
        }
        // With no other level in a group that has some, it must be this one.
        let known = g > 0 && g != last_group && mask == 1;
        if end > 0 && !known {
            let context = if g == 0 { first_context(luma) } else { base + usize::from(adds[0]) };
            bins.bin(context, mask & 1);
        }
        if mask != 0 {
            after_large = write_sizes(bins, &group, mask, size_contexts(luma, g == 0, after_large));
        }
    }
}

/// The place of the last level, spec 7.3.8.11. For the order that goes down,
/// row and column change places.
fn write_last<B: Bins>(bins: &mut B, x: u32, y: u32, kind: Kind) {
    let (x, y) = if kind.scan == Scan::Down { (y, x) } else { (x, y) };
    let (offset, shift) = last_contexts(kind);
    let most = 2 * kind.log2_size - 1;
    let parts = [last_parts(x), last_parts(y)];
    for (contexts, (prefix, ..)) in [at::LAST_X, at::LAST_Y].into_iter().zip(parts) {
        for i in 0..prefix {
            bins.bin(contexts + offset + (i >> shift) as usize, 1);
        }
        if prefix < most {
            bins.bin(contexts + offset + (prefix >> shift) as usize, 0);
        }
    }
    for (_, bits, value) in parts {
        bins.even(value, bits);
    }
}

/// How large the levels of a group are, and their signs. Returns whether that
/// leaves `greater1Ctx` at 0.
#[inline(always)]
fn write_sizes<B: Bins>(bins: &mut B, group: &Group, mask: u32, (ones, twos): (usize, usize)) -> bool {
    let mut sizes = [0u16; 16];
    let (mut count, mut signs) = (0, 0);
    let mut rest = mask;
    while rest != 0 {
        let n = 31 - rest.leading_zeros();
        rest ^= 1 << n;
        let level = group[n as usize & 15];
        sizes[count & 15] = level.unsigned_abs();
        signs = signs << 1 | u32::from(level < 0);
        count += 1;
    }
    let sizes = &sizes[..count.min(16)];
    // Only the first eight say whether they are above 1, and only the first of
    // those whether it is above 2.
    let mut state = 1;
    let mut first_large = usize::MAX;
    for (i, &size) in sizes.iter().take(8).enumerate() {
        let large = size > 1;
        bins.bin(ones + state, large.into());
        if large {
            state = 0;
            first_large = first_large.min(i);
        } else if state > 0 {
            state = (state + 1).min(3);
        }
    }
    if let Some(&size) = sizes.get(first_large) {
        bins.bin(twos, (size > 2).into());
    }
    let hidden = u32::from(hides_sign(mask));
    bins.even(signs >> hidden, count as u32 - hidden);
    let mut rice = 0;
    for (i, &size) in sizes.iter().enumerate() {
        let known = known_size(i, first_large);
        let size = u32::from(size);
        if size >= known {
            write_remaining(bins, size - known, rice);
            rice = next_rice(size, rice);
        }
    }
    state == 0
}

/// Up to what size a level is known without `coeff_abs_level_remaining`: the
/// smallest size that has it.
#[inline(always)]
pub(super) fn known_size(place: usize, first_large: usize) -> u32 {
    match place {
        8.. => 1,
        _ if place == first_large => 3,
        _ => 2,
    }
}

/// `cRiceParam` for the next level, spec 9-20.
#[inline(always)]
pub(super) fn next_rice(size: u32, rice: u32) -> u32 {
    if size > 3 << rice { (rice + 1).min(4) } else { rice }
}

/// Whether the sign of the first level of a group, which is the last one coded,
/// is not written but hidden in whether the sum of the sizes is odd: when it is
/// four or more places from the last level.
#[inline(always)]
pub(super) fn hides_sign(mask: u32) -> bool {
    31 - mask.leading_zeros() - mask.trailing_zeros() > 3
}

#[cfg(test)]
mod tests {
    use super::super::bins::BIT;
    use super::*;

    /// Takes down which decisions were made.
    #[derive(Default)]
    struct Heard {
        contexts: Vec<(usize, u32)>,
        bits: Vec<u32>,
    }

    impl Bins for Heard {
        fn bin(&mut self, context: usize, value: u32) {
            self.contexts.push((context, value));
        }

        fn even(&mut self, value: u32, count: u32) {
            assert!(count == 32 || value >> count == 0, "{value} in {count} bits");
            self.bits.extend((0..count).rev().map(|i| value >> i & 1));
        }

        fn raw(&mut self, _: Option<[&[i16]; 3]>) {
            unreachable!("levels are not raw");
        }
    }

    /// Spec 9.3.3.11, read back bit by bit.
    #[test]
    fn remaining_sizes_come_back() {
        for rice in 0..=4 {
            for value in (0..600).chain([5000, 32_000, 32_767]) {
                let mut heard = Heard::default();
                write_remaining(&mut heard, value, rice);
                assert_eq!(heard.bits.len() as u32, remaining_length(value, rice), "length of {value}, {rice}");
                let ones = heard.bits.iter().take_while(|&&bit| bit == 1).count() as u32;
                let rest = &heard.bits[ones as usize + 1..];
                let suffix = rest.iter().fold(0, |sum, bit| sum << 1 | bit);
                let read = if ones <= 3 {
                    assert_eq!(rest.len() as u32, rice);
                    (ones << rice) + suffix
                } else {
                    assert_eq!(rest.len() as u32, ones - 3 + rice);
                    (((1 << (ones - 3)) + 3 - 1) << rice) + suffix
                };
                assert_eq!(read, value);
            }
        }
    }

    /// Spec 7-74 to 7-77.
    #[test]
    fn last_places_come_back() {
        for position in 0..32 {
            let (prefix, bits, value) = last_parts(position);
            let read = match prefix {
                0..=3 => prefix,
                _ => {
                    assert_eq!(bits, (prefix >> 1) - 1);
                    (1 << bits) * (2 + (prefix & 1)) + value
                }
            };
            assert_eq!((read, value >> bits), (position, 0));
        }
    }

    #[test]
    fn groups_with_levels_are_found() {
        for log2_size in 2..=5 {
            let size = 1usize << log2_size;
            for place in (0..size * size).step_by(7) {
                let mut levels = vec![0; size * size];
                levels[place] = -3;
                let mut expected = [0; 8];
                expected[place / size / 4] = 1 << (place % size / 4);
                assert_eq!(busy(&levels, size), expected);
                let mut heard = Heard::default();
                write(&mut heard, &levels, Kind { log2_size, luma: true, scan: Scan::Diagonal });
                // One level: its place, that it is above 1, above 2, its sign
                // and nothing that remains.
                let sizes = heard.contexts.iter().filter(|(context, _)| (at::GREATER1..at::GREATER2 + 6).contains(context));
                assert_eq!(sizes.map(|&(_, value)| value).collect::<Vec<_>>(), [1, 1]);
                assert!(heard.bits.ends_with(&[1, 0]), "sign, and a rest of 0");
            }
        }
        assert_eq!(BIT, 256);
    }
}
