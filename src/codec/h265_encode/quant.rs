//! From coefficients to levels and back, spec 8.6.3, and the choice of levels
//! that are worth their bits.
//!
//! [`optimise`] does what became known as rate-distortion optimized
//! quantization (Karczewicz, Ye and Chong, VCEG-AH21, 2008): it goes through a
//! block in the order of coding, and with what CABAC has learnt so far weighs
//! for each level whether one less would be better, for each group whether it
//! had better be empty, and at the end where to stop.

use super::bins::{at, price_table, Contexts, BIT};
use super::levels::{
    beside, busy, first_context, gather, hides_sign, known_size, last_contexts, last_parts, mask_of, next_rice,
    remaining_length, size_contexts, used_contexts, Group, Kind,
};
use super::scan::{groups, Scan, PLACES, WITHIN};
use crate::avx2::{self, Kernel};

/// `levelScale`, spec 8.6.3, and 2^20 over it.
const BACK: [i32; 6] = [40, 45, 51, 57, 64, 72];
const FORTH: [i32; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// Errors are weighed against bits in units of the squared coefficient over
/// 2^12, and bits come in parts of [`BIT`].
const FINE: u32 = 12;

/// The arithmetic of one quantizer.
#[derive(Debug, Clone, Copy)]
pub(super) struct Quantizer {
    scale: i32,
    back: i32,
    /// How many times 6 goes into the quantizer.
    sixths: u32,
}

/// `QpC` for 4:2:0, spec table 8-10.
pub(super) fn chroma_qp(qp: u8) -> u8 {
    match qp {
        0..30 => qp,
        30..43 => [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37][usize::from(qp) - 30],
        _ => qp - 6,
    }
}

impl Quantizer {
    pub(super) fn new(qp: u8) -> Self {
        let rest = usize::from(qp % 6);
        Quantizer { scale: FORTH[rest], back: BACK[rest], sixths: (qp / 6).into() }
    }

    /// By how much a coefficient times `scale` is shifted down.
    #[inline(always)]
    fn shift(&self, log2_size: u32) -> u32 {
        21 + self.sixths - log2_size
    }

    /// What a level of this size becomes again.
    #[inline(always)]
    fn rebuilt(&self, log2_size: u32, size: i32) -> i32 {
        // Levels are at most as large as the coefficients that they come from,
        // so this cannot overflow.
        let (scaled, down) = ((size * self.back) << self.sixths, log2_size - 1);
        ((scaled + ((1 << down) >> 1)) >> down).min(32767)
    }

    /// The levels nearest to the coefficients, or a little below: `dead` is
    /// the part of a step, in 512ths, that is added before cutting off.
    /// Returns whether there is any but 0.
    fn cut(&self, log2_size: u32, coefficients: &[i16], levels: &mut [i16], dead: i32) -> bool {
        let shift = self.shift(log2_size);
        avx2::run(Cut { coefficients, levels, scale: self.scale, add: dead << (shift - 9), shift })
    }

    /// Scales levels for the way back, and gives the number of columns and
    /// rows that hold them all.
    pub(super) fn scale(&self, log2_size: u32, levels: &[i16], out: &mut [i16]) -> (usize, usize) {
        let extent = match log2_size {
            2 => (4, 4),
            _ => extent(levels, 1 << log2_size),
        };
        let down = log2_size - 1;
        avx2::run(Scale {
            levels,
            out,
            // Even with the largest quantizer this has at most 16 bits.
            factor: self.back << self.sixths,
            add: (1 << down) >> 1,
            down,
        });
        extent
    }
}

/// How many columns and rows, in steps of four, hold all levels.
fn extent(levels: &[i16], size: usize) -> (usize, usize) {
    let (mut columns, mut rows) = (0, 0);
    for (y, lines) in levels.chunks_exact(4 * size).enumerate() {
        let mut any = [0; 32];
        for line in lines.chunks_exact(size) {
            for (any, level) in any.iter_mut().zip(line) {
                *any |= level;
            }
        }
        if let Some(last) = any[..size].iter().rposition(|&any| any != 0) {
            columns = columns.max(last + 1);
            rows = 4 * y + 4;
        }
    }
    (columns.next_multiple_of(4), rows)
}

struct Cut<'a> {
    coefficients: &'a [i16],
    levels: &'a mut [i16],
    scale: i32,
    add: i32,
    shift: u32,
}

impl Kernel for Cut<'_> {
    type Output = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let Cut { coefficients, levels, scale, add, shift } = self;
        let mut any = 0;
        for (level, &coefficient) in levels.iter_mut().zip(coefficients) {
            let cut = ((i32::from(coefficient).abs() * scale + add) >> shift) as i16;
            let sign = coefficient >> 15;
            *level = (cut ^ sign) - sign;
            any |= cut;
        }
        any != 0
    }
}

struct Scale<'a> {
    levels: &'a [i16],
    out: &'a mut [i16],
    factor: i32,
    add: i32,
    down: u32,
}

impl Kernel for Scale<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Scale { levels, out, factor, add, down } = self;
        for (out, &level) in out.iter_mut().zip(levels) {
            let scaled = (i32::from(level) * factor + add) >> down;
            *out = scaled.clamp(i16::MIN.into(), i16::MAX.into()) as i16;
        }
    }
}

/// The squared differences between a block and what it becomes, measured on
/// coefficients but in units of samples.
pub(super) fn error(log2_size: u32, coefficients: &[i16], scaled: &[i16]) -> u32 {
    let sum = avx2::run(Error { a: coefficients, b: scaled });
    (sum >> (14 - 2 * log2_size)).min(u32::MAX.into()) as u32
}

struct Error<'a> {
    a: &'a [i16],
    b: &'a [i16],
}

impl Kernel for Error<'_> {
    type Output = u64;

    #[inline(always)]
    fn run(self) -> u64 {
        let mut sum = 0;
        for (a, b) in self.a.as_chunks::<16>().0.iter().zip(self.b.as_chunks::<16>().0) {
            for (a, b) in a.iter().zip(b) {
                let difference = u64::from(a.abs_diff(*b));
                sum += difference * difference;
            }
        }
        sum
    }
}

/// What a level is weighed against.
#[derive(Clone, Copy)]
pub(super) struct Weigh<'a> {
    pub(super) contexts: &'a Contexts,
    /// How much squared error in samples a bit is worth.
    pub(super) lambda: f32,
    /// What it costs to say that the block is empty, and that it is not.
    pub(super) flags: [u32; 2],
}

/// What was coded before a level in its group, which decides what it costs.
#[derive(Debug, Clone, Copy, Default)]
struct Stand {
    /// `greater1Ctx`.
    state: u8,
    /// Whether it says itself whether it is above 1, and whether it would be
    /// the first that is.
    asked: bool,
    first: bool,
    rice: u8,
}

/// A group while it is weighed. All in the order of coding.
#[derive(Debug, Clone, Copy)]
struct Weighed {
    /// The coefficients without their signs, and the levels.
    exact: [i32; 16],
    sizes: Group,
    signs: u32,
    stands: [Stand; 16],
    /// What `sig_coeff_flag` costs with each value.
    used: [[u16; 2]; 16],
    /// What each level costs.
    costs: [i64; 16],
    /// The first contexts for sizes.
    ones: usize,
    twos: usize,
    /// How many places are counted in `cost`, from the first one on: not those
    /// above the last level.
    counted: usize,
    /// What the group costs, without the flag that says it is there, and that
    /// flag.
    cost: i64,
    flag: i64,
}

const EMPTY: Weighed = Weighed {
    exact: [0; 16],
    sizes: [0; 16],
    signs: 0,
    stands: [Stand { state: 1, asked: true, first: true, rice: 0 }; 16],
    used: [[0; 2]; 16],
    costs: [0; 16],
    ones: 0,
    twos: 0,
    counted: 0,
    cost: 0,
    flag: 0,
};

/// Where a block is weighed.
pub(super) struct Room {
    groups: Box<[Weighed; 64]>,
}

impl Default for Room {
    fn default() -> Self {
        Room { groups: Box::new([EMPTY; 64]) }
    }
}

/// Prices of levels, and what their errors are worth.
struct Judge<'a> {
    contexts: &'a Contexts,
    prices: &'static [u16; 128],
    quantizer: Quantizer,
    log2_size: u32,
    /// What a part of a bit costs.
    rate: i64,
}

impl Judge<'_> {
    #[inline(always)]
    fn bin(&self, context: usize, value: bool) -> u32 {
        self.contexts.price(self.prices, context, value.into())
    }

    /// What a flag costs with each value.
    #[inline(always)]
    fn both(&self, context: usize) -> [u16; 2] {
        [self.bin(context, false) as u16, self.bin(context, true) as u16]
    }

    /// The bits of a level that is not 0, after the flag that says so.
    #[inline(always)]
    fn size(&self, group: &Weighed, stand: Stand, size: u32) -> u32 {
        let mut bits = BIT;
        let mut known = 1;
        if stand.asked {
            let large = size > 1;
            bits += self.bin(group.ones + usize::from(stand.state & 3), large);
            if !large {
                return bits;
            }
            known = 2;
            if stand.first {
                bits += self.bin(group.twos, size > 2);
                if size == 2 {
                    return bits;
                }
                known = 3;
            }
        }
        bits + remaining_length(size - known, stand.rice.into()) * BIT
    }

    /// What a level of a group costs, compared with one of 0 that costs nothing.
    #[inline(always)]
    fn cost(&self, group: &Weighed, n: usize, stand: Stand, size: u32) -> i64 {
        if size == 0 {
            return i64::from(group.used[n][0]) * self.rate;
        }
        let bits = u32::from(group.used[n][1]) + self.size(group, stand, size);
        let rebuilt = i64::from(self.quantizer.rebuilt(self.log2_size, size as i32));
        let gain = rebuilt * (2 * i64::from(group.exact[n]) - rebuilt);
        i64::from(bits) * self.rate - (gain << FINE)
    }
}

/// How levels are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Choice {
    /// By their size alone, with this much added in 512ths of a step.
    Plain(i32),
    /// By their error and their bits together.
    Weighed,
}

/// Picks the levels of a block, with the signs that have to be hidden in them.
/// Returns whether there are any levels.
pub(super) fn choose(
    room: &mut Room,
    coefficients: &[i16],
    levels: &mut [i16],
    kind: Kind,
    quantizer: Quantizer,
    choice: Choice,
    weigh: Weigh,
) -> bool {
    let dead = match choice {
        Choice::Plain(dead) => dead,
        Choice::Weighed => 256,
    };
    if !quantizer.cut(kind.log2_size, coefficients, levels, dead) {
        return false;
    }
    match choice {
        Choice::Plain(_) => hide_plainly(coefficients, levels, kind, quantizer),
        Choice::Weighed => optimise(room, coefficients, levels, kind, quantizer, weigh),
    }
}

/// Hides signs in levels that are not weighed. Returns whether there are any
/// levels in the end.
fn hide_plainly(coefficients: &[i16], levels: &mut [i16], kind: Kind, quantizer: Quantizer) -> bool {
    /// About how much more a level of 1 costs than one of 0, in 256ths of the
    /// squared step.
    const FIRST: i32 = 100;
    let size = 1usize << kind.log2_size;
    let down = quantizer.shift(kind.log2_size) - 8;
    let busy = busy(levels, size);
    let mut any = false;
    let mut is_top = true;
    for &place in groups(kind.log2_size, kind.scan).iter().rev() {
        let [x, y] = place.map(usize::from);
        if busy[y & 7] >> x & 1 == 0 {
            continue;
        }
        let group = gather(levels, size, place, kind.scan);
        let mask = mask_of(&group);
        let highest = if is_top { 31 - mask.leading_zeros() } else { 15 } as usize;
        (any, is_top) = (true, false);
        if !hides_sign(mask) {
            continue;
        }
        let sign = group[mask.trailing_zeros() as usize & 15] < 0;
        if group.iter().fold(0, |sum, level| sum ^ level) & 1 == i16::from(sign) {
            continue;
        }
        let exact = gather(coefficients, size, place, kind.scan);
        let last = 31 - mask.leading_zeros() as usize;
        // This is always possible.
        let mut best = (i32::MAX, last, group[last & 15].unsigned_abs() + 1);
        for n in 0..=highest.min(15) {
            let level = group[n].unsigned_abs();
            // How far the coefficient is above its level, in 256ths of a step.
            let above = ((i32::from(exact[n]).abs() * quantizer.scale) >> down) - (i32::from(level) << 8);
            let mut cost = 256 - 2 * above.abs();
            let next = if above > 0 {
                cost += if level == 0 { FIRST } else { 0 };
                level + 1
            } else if level > 0 {
                cost -= if level == 1 { FIRST } else { 0 };
                level - 1
            } else {
                continue;
            };
            // The sign that is hidden may become that of another level, which
            // then has to be the same, and there must still be one hidden.
            let after = mask & !(1 << n) | u32::from(next != 0) << n;
            if cost < best.0 && after != 0 && hides_sign(after) && (exact[after.trailing_zeros() as usize & 15] < 0) == sign {
                best = (cost, n, next);
            }
        }
        let (_, n, next) = best;
        let [x_in, y_in] = WITHIN[kind.scan as usize][n & 15].map(usize::from);
        let level = next.min(32767) as i16;
        levels[(4 * y + y_in) * size + 4 * x + x_in] = if exact[n & 15] < 0 { -level } else { level };
    }
    any
}

/// See [the module](self). The levels are the nearest ones at first. Returns
/// whether any are left.
fn optimise(
    room: &mut Room,
    coefficients: &[i16],
    levels: &mut [i16],
    kind: Kind,
    quantizer: Quantizer,
    weigh: Weigh,
) -> bool {
    let log2_size = kind.log2_size;
    let size = 1usize << log2_size;
    let order = groups(log2_size, kind.scan);
    let busy = busy(levels, size);
    let is_busy = |[x, y]: [u8; 2]| busy[usize::from(y & 7)] >> x & 1 != 0;
    let Some(top) = order.iter().rposition(|&place| is_busy(place)) else {
        return false;
    };
    // The coefficients are `128 / size` times as large as the samples.
    let gain = f32::from(1u16 << (14 - 2 * log2_size));
    let rate = weigh.lambda * gain * (1 << FINE) as f32 / BIT as f32;
    let judge = Judge {
        contexts: weigh.contexts,
        prices: price_table(),
        quantizer,
        log2_size,
        rate: (rate as i64).max(1),
    };
    let weighed = &mut room.groups[..order.len().min(64)];
    // Which groups have levels.
    let mut full = 0u64;
    let mut rows = [0u32; 9];
    let mut after_large = false;
    let mut total = 0;
    let context = at::CODED_GROUP + if kind.luma { 0 } else { 2 };
    let coded = [judge.both(context), judge.both(context + 1)].map(|both| both.map(|bits| i64::from(bits) * judge.rate));
    for g in (0..=top).rev() {
        let place = order[g];
        let beside = beside(&rows, place);
        let coded = if g == 0 || g == top { [0; 2] } else { coded[usize::from(beside != 0)] };
        let group = &mut weighed[g];
        if g > 0 && !is_busy(place) {
            (group.cost, group.flag) = (0, coded[0]);
            total += group.flag;
            continue;
        }
        take(group, coefficients, levels, size, place, kind.scan);
        let (base, adds) = used_contexts(kind, g == 0, beside);
        // Each place adds at most 8 in the smallest blocks, and 2 in others.
        let mut used = [[0; 2]; 9];
        for (add, used) in used[..if log2_size == 2 { 9 } else { 3 }].iter_mut().enumerate() {
            *used = judge.both(base + add);
        }
        for (to, &add) in group.used.iter_mut().zip(adds) {
            *to = used[usize::from(add).min(8)];
        }
        if g == 0 {
            group.used[0] = judge.both(first_context(kind.luma));
        }
        (group.ones, group.twos) = size_contexts(kind.luma, g == 0, after_large);
        let (any, large) = settle(&judge, group, g == top);
        if g > 0 && (!any || g < top && group.cost + coded[1] > coded[0]) {
            (group.cost, group.flag) = (0, coded[0]);
        } else {
            group.flag = coded[1];
            full |= u64::from(any) << g;
            rows[usize::from(place[1] & 7)] |= 1 << place[0];
            after_large = large;
        }
        total += group.cost + group.flag;
    }
    let Some((last_group, last)) = stop(&judge, weighed, order, kind, top, full, total, weigh.flags) else {
        levels.fill(0);
        return false;
    };
    let mut any = false;
    for (g, (group, &place)) in weighed.iter_mut().zip(order).enumerate().take(top + 1) {
        if full >> g & 1 == 0 || g > last_group {
            if g == 0 || is_busy(place) {
                group.sizes = [0; 16];
                put(group, levels, size, place, kind.scan);
            }
            continue;
        }
        if g == last_group {
            for size in &mut group.sizes[last + 1..] {
                *size = 0;
            }
        }
        hide(&judge, group, g == last_group);
        any |= group.sizes != [0; 16];
        put(group, levels, size, place, kind.scan);
    }
    any
}

/// Fills in the coefficients and levels of a group.
#[inline(always)]
fn take(group: &mut Weighed, coefficients: &[i16], levels: &[i16], size: usize, place: [u8; 2], scan: Scan) {
    let signed = gather(coefficients, size, place, scan);
    let levels = gather(levels, size, place, scan);
    let mut signs = 0;
    for n in 0..16 {
        group.exact[n] = i32::from(signed[n]).abs();
        group.sizes[n] = levels[n].wrapping_abs();
        signs |= u32::from(signed[n] < 0) << n;
    }
    group.signs = signs;
}

/// Writes the levels back into the block, with their signs.
#[inline(always)]
fn put(group: &Weighed, levels: &mut [i16], size: usize, [x, y]: [u8; 2], scan: Scan) {
    let mut square = [0i16; 16];
    for (n, &place) in PLACES[scan as usize].iter().enumerate() {
        let level = group.sizes[n];
        square[usize::from(place & 15)] = if group.signs >> n & 1 != 0 { -level } else { level };
    }
    let start = usize::from(y) * 4 * size + usize::from(x) * 4;
    for (row, line) in square.as_chunks::<4>().0.iter().zip(levels[start..].chunks_mut(size)) {
        line[..4].copy_from_slice(row);
    }
}

/// Decides the levels of a group one after the other, each with what the ones
/// before it leave behind, and adds up its cost. Returns whether there are any
/// levels, and whether the last flag left `greater1Ctx` at 0.
#[inline(always)]
fn settle(judge: &Judge, group: &mut Weighed, is_top: bool) -> (bool, bool) {
    let mut stand = Stand { state: 1, asked: true, first: true, rice: 0 };
    let (mut count, mut first_large) = (0, usize::MAX);
    let mut cost = 0;
    // Above the last level nothing is coded.
    group.counted = if is_top { 0 } else { 16 };
    for n in (0..16).rev() {
        let rounded = u32::from(group.sizes[n] as u16);
        if rounded == 0 && n >= group.counted {
            continue;
        }
        group.stands[n] = stand;
        group.counted = group.counted.max(n + 1);
        let nothing = judge.cost(group, n, stand, 0);
        let (mut best, mut size) = (nothing, 0);
        if rounded > 0 {
            (best, size) = (judge.cost(group, n, stand, rounded), rounded);
            if rounded > 1 {
                let less = judge.cost(group, n, stand, rounded - 1);
                if less < best {
                    (best, size) = (less, rounded - 1);
                }
            }
            if rounded <= 2 && nothing < best {
                (best, size) = (nothing, 0);
            }
            group.sizes[n] = size as i16;
        }
        group.costs[n] = best;
        cost += best;
        if size == 0 {
            continue;
        }
        if stand.asked && size > 1 {
            first_large = first_large.min(count);
        }
        if size >= known_size(count, first_large) {
            stand.rice = next_rice(size, stand.rice.into()) as u8;
        }
        if stand.asked {
            if size > 1 {
                (stand.state, stand.first) = (0, false);
            } else if stand.state > 0 {
                stand.state = (stand.state + 1).min(3);
            }
        }
        count += 1;
        stand.asked = count < 8;
    }
    group.cost = cost;
    (count > 0, stand.state == 0)
}

/// Where the block had better end: the number of the last group that stays, and
/// of its last level, or `None` if nothing stays. `full` has a bit for each
/// group with levels, and `total` is the cost of all groups up to `top`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn stop(
    judge: &Judge,
    groups: &[Weighed],
    order: &[[u8; 2]],
    kind: Kind,
    top: usize,
    full: u64,
    total: i64,
    flags: [u32; 2],
) -> Option<(usize, usize)> {
    // What it costs to say where the last level is, for each column and row.
    let (offset, shift) = last_contexts(kind);
    let most = 2 * kind.log2_size - 1;
    let price = |first: usize, position: u32| {
        let (prefix, bits, _) = last_parts(position);
        let ones: u32 = (0..prefix).map(|i| judge.bin(first + offset + (i >> shift) as usize, true)).sum();
        let end = if prefix < most { judge.bin(first + offset + (prefix >> shift) as usize, false) } else { 0 };
        ones + end + bits * BIT
    };
    let empty = i64::from(flags[0]) * judge.rate;
    let mut best = (empty, None);
    // What is left when all above is gone.
    let mut left = total + i64::from(flags[1]) * judge.rate;
    'all: for g in (0..=top).rev() {
        let group = &groups[g];
        left -= group.flag;
        if full >> g & 1 == 0 {
            left -= group.cost;
            continue;
        }
        let [x, y] = order[g];
        // The group that the block ends in needs no flag.
        let mut here = left;
        for n in (0..group.counted.min(16)).rev() {
            let size = group.sizes[n];
            if size == 0 {
                here -= group.costs[n];
                continue;
            }
            let [x_in, y_in] = WITHIN[kind.scan as usize][n];
            let (x, y) = (u32::from(x * 4 + x_in), u32::from(y * 4 + y_in));
            let (x, y) = if kind.scan == Scan::Down { (y, x) } else { (x, y) };
            let place = i64::from(price(at::LAST_X, x) + price(at::LAST_Y, y)) * judge.rate;
            let cost = here - i64::from(group.used[n][1]) * judge.rate + place;
            if cost < best.0 {
                best = (cost, Some((g, n)));
            }
            if size > 1 {
                break 'all;
            }
            here -= group.costs[n];
        }
        left -= group.cost;
    }
    best.1
}

/// If the sign of the first level of a group is hidden, changes one level by 1
/// where the sum of the sizes would say the wrong sign, choosing the one where
/// that costs least.
#[inline(always)]
fn hide(judge: &Judge, group: &mut Weighed, is_top: bool) {
    let mask = mask_of(&group.sizes);
    if mask == 0 || !hides_sign(mask) {
        return;
    }
    let sum = group.sizes.iter().fold(0, |sum, size| sum ^ size) & 1;
    let sign = group.signs >> mask.trailing_zeros() & 1;
    if sum as u32 == sign {
        return;
    }
    let last = 31 - mask.leading_zeros() as usize;
    let highest = if is_top { last } else { 15 };
    let step = judge.quantizer.rebuilt(judge.log2_size, 1);
    // This is always possible.
    let mut best = (i64::MAX, last, group.sizes[last & 15].saturating_add(1));
    for n in 0..=highest.min(15) {
        let size = group.sizes[n];
        let exact = group.exact[n];
        let above = exact - if size > 0 { judge.quantizer.rebuilt(judge.log2_size, size.into()) } else { 0 };
        // Up if it is nearer, or else down. A level of 1 may go either way.
        let up = if size > 0 { above > 0 } else { 4 * exact > step };
        let down = size == 1 || size > 1 && above <= 0;
        for (wanted, next) in [(up, size.wrapping_add(1)), (down, size.wrapping_sub(1))] {
            if !wanted || next < 0 {
                continue;
            }
            // The sign that is hidden may become that of another level, which
            // then has to be the same, and there must still be one hidden.
            let after = mask & !(1 << n) | u32::from(next != 0) << n;
            if after == 0 || !hides_sign(after) || group.signs >> after.trailing_zeros() & 1 != sign {
                continue;
            }
            let cost = judge.cost(group, n, group.stands[n], next as u32) - group.costs[n];
            if cost < best.0 {
                best = (cost, n, next);
            }
        }
    }
    group.sizes[best.1 & 15] = best.2;
}

#[cfg(test)]
mod tests {
    use super::super::bins::{Start, Tally};
    use super::super::levels;
    use super::super::price::Price;
    use super::*;

    /// Coefficients as real blocks have them: large at the top left, and more
    /// or less nothing at the other end.
    fn coefficients(next: &mut impl FnMut() -> u32, size: usize, strength: i32) -> Vec<i16> {
        (0..size * size)
            .map(|i| {
                let (x, y) = (i % size, i / size);
                let most = strength / (1 + (x + y) as i32 * (x + y) as i32 / 4) + 1;
                (next() as i32 % (2 * most + 1) - most) as i16
            })
            .collect()
    }

    fn random() -> impl FnMut() -> u32 {
        let mut state = 77u32;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state >> 4
        }
    }

    const SCANS: [Scan; 3] = [Scan::Diagonal, Scan::Across, Scan::Down];

    /// The sum of the sizes in a group says the sign of its first level, spec
    /// 7.3.8.11, and levels stay close to what they stand for.
    #[test]
    fn hidden_signs_can_be_read() {
        let mut next = random();
        let contexts = Contexts::new(Start::Inter, 30);
        let mut hidden = 0;
        for round in 0..3000 {
            let log2_size = 2 + next() % 4;
            let scan = if log2_size <= 3 { SCANS[next() as usize % 3] } else { Scan::Diagonal };
            let kind = Kind { log2_size, luma: next().is_multiple_of(2), scan };
            let qp = (next() % 52) as u8;
            let quantizer = Quantizer::new(qp);
            let step = 2f64.powf((f64::from(qp) - 4.0) / 6.0) * f64::from(1 << (7 - log2_size));
            let size = 1usize << log2_size;
            let strength = (step * f64::from(1 + next() % 40)).min(30_000.0) as i32;
            let exact = coefficients(&mut next, size, strength);
            let mut found = vec![0; size * size];
            let choice = if round % 2 == 0 { Choice::Weighed } else { Choice::Plain(171) };
            let lambda = Price::new(qp, 0.6).lambda;
            let weigh = Weigh { contexts: &contexts, lambda, flags: [100, 300] };
            let any = choose(&mut Room::default(), &exact, &mut found, kind, quantizer, choice, weigh);
            assert_eq!(any, found.iter().any(|&level| level != 0));
            for &place in groups(log2_size, scan) {
                let group = gather(&found, size, place, scan);
                let mask = mask_of(&group);
                if mask != 0 && hides_sign(mask) {
                    let sum: i32 = group.iter().map(|&level| i32::from(level).abs()).sum();
                    let first = group[mask.trailing_zeros() as usize];
                    assert_eq!(sum % 2 == 1, first < 0, "{group:?}");
                    hidden += 1;
                }
            }
            for (&exact, &level) in exact.iter().zip(&found) {
                let off = f64::from(exact).abs() / step - f64::from(level).abs();
                assert!(off > -1.51 && (off < 2.51), "{exact} became {level} at a step of {step:.1}");
                assert!(i32::from(exact) * i32::from(level) >= 0, "{exact} became {level}");
            }
        }
        assert!(hidden > 3000, "{hidden}");
    }

    /// Levels that are weighed cost less than those that are only rounded, in
    /// bits and errors together.
    #[test]
    fn weighing_saves() {
        let mut next = random();
        let mut costs = [0u64; 3];
        for _ in 0..2000 {
            let log2_size = 2 + next() % 4;
            let size = 1usize << log2_size;
            let kind = Kind { log2_size, luma: true, scan: Scan::Diagonal };
            let price = Price::new(30, 0.6);
            let contexts = Contexts::new(Start::Inter, 30);
            let exact = coefficients(&mut next, size, 40 << (8 - log2_size));
            let mut scaled = vec![0; size * size];
            let choices = [Choice::Plain(256), Choice::Plain(171), Choice::Weighed];
            for (cost, choice) in costs.iter_mut().zip(choices) {
                let mut found = vec![0; size * size];
                let weigh = Weigh { contexts: &contexts, lambda: price.lambda, flags: [256, 256] };
                let any = choose(&mut Room::default(), &exact, &mut found, kind, price.luma, choice, weigh);
                scaled.fill(0);
                if any {
                    price.luma.scale(log2_size, &found, &mut scaled);
                    let mut contexts = contexts.clone();
                    let mut tally = Tally::new(&mut contexts);
                    levels::write(&mut tally, &found, kind);
                    *cost += u64::from(tally.price);
                }
                *cost += price.errors(0, error(log2_size, &exact, &scaled));
            }
        }
        let [nearest, lower, weighed] = costs;
        assert!(lower < nearest && weighed * 100 < lower * 99, "{costs:?}");
    }
}
