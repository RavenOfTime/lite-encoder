//! The bit allocation (RFC 6716, section 4.3.3): how many bits each band gets for
//! its shape and for its fine energy.
//!
//! Encoder and decoder must come to exactly the same numbers, so these are the
//! integer steps of the RFC's `celt/rate.c`. Amounts are in 1/8 bit unless a
//! name says otherwise. The three choices that are coded rather than computed go
//! through [`AllocationChoices`], so that an encoder can use the same code.

use std::array;
use std::hint::black_box;

use super::tables::{
    BAND_ALLOCATION, BAND_CAPS, BAND_EDGES, LOG_WIDTH, PULSE_COSTS, PULSE_COST_INDEX,
};
use super::{Shape, BANDS};
use crate::avx2::{self, Kernel};
use crate::codec::opus::range::{RangeDecoder, FRAC_BITS};

/// One bit.
const BIT: i32 = 1 << FRAC_BITS;
/// The most bits per channel for a band's fine energy.
pub(crate) const MAX_FINE_BITS: i32 = 8;
/// How much less than its share the fine energy gets, in 1/8 bit per bin.
const FINE_OFFSET: i32 = 21;
/// Steps between two rows of `BAND_ALLOCATION`.
const INTERPOLATION_BITS: u32 = 6;

/// Log2 of 1 to 24, rounded up, in 1/8 bit: what naming one of so many bands
/// costs.
static LOG2_FRAC: [u8; 24] = [
    0, 8, 13, 16, 19, 21, 23, 24, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37,
];

/// What the allocation starts from, apart from the frame's shape.
pub(crate) struct Request<'a> {
    /// Bits left for bands.
    pub(crate) total: i32,
    /// Extra bits asked for by band (section 4.3.3, "boost").
    pub(crate) boosts: &'a [i32; BANDS],
    /// 0 to 10: whether low or high bands are favoured, 5 being neither.
    pub(crate) trim: i32,
    /// The most each band can use, from `band_caps`.
    pub(crate) caps: &'a [i32; BANDS],
}

/// The result, by band.
pub(crate) struct Allocation {
    /// For the band's shape.
    pub(crate) shape: [i32; BANDS],
    /// Whole bits per channel for the fine energy.
    pub(crate) fine: [i32; BANDS],
    /// Bands that come last when bits left at the end go to the energies.
    pub(crate) low_priority: [bool; BANDS],
    /// Bands from here on have no bits for their shape.
    pub(crate) coded_end: usize,
    /// Bits left over, which the bands share as they go.
    pub(crate) balance: i32,
    /// Bands from here on are intensity stereo.
    pub(crate) intensity: usize,
    /// Left and right are coded apart, not as mid and side.
    pub(crate) dual_stereo: bool,
}

/// What the encoder decides during the allocation and the decoder reads.
pub(crate) trait AllocationChoices {
    /// Whether the bands end after `band`, which could have `bits`.
    fn stop_at(&mut self, band: usize, bits: i32) -> bool;
    /// The first intensity stereo band, from `start` to `coded_end`.
    fn intensity(&mut self, start: usize, coded_end: usize) -> usize;
    fn dual_stereo(&mut self) -> bool;
}

impl AllocationChoices for RangeDecoder<'_> {
    fn stop_at(&mut self, _band: usize, _bits: i32) -> bool {
        self.bit(1)
    }

    fn intensity(&mut self, start: usize, coded_end: usize) -> usize {
        start + self.uniform((coded_end + 1 - start) as u32) as usize
    }

    fn dual_stereo(&mut self) -> bool {
        self.bit(1)
    }
}

fn width(band: usize) -> i32 {
    (BAND_EDGES[band + 1] - BAND_EDGES[band]) as i32
}

/// The most bits worth giving each band.
pub(crate) fn band_caps(shape: Shape) -> [i32; BANDS] {
    let row = &BAND_CAPS[2 * shape.lm + shape.channels - 1];
    std::array::from_fn(|band| {
        ((i32::from(row[band]) + 64) * shape.channels as i32 * (width(band) << shape.lm)) >> 2
    })
}

/// Numbers by band in whole vectors. The places behind the last band, and those of
/// bands that a frame does not have, get nothing.
type Bands = [Row; ROWS];
type Row = [i32; LANES];
const LANES: usize = 8;
const ROWS: usize = BANDS.div_ceil(LANES);

fn in_rows(bands: &[i32; BANDS]) -> Bands {
    let mut rows = [[0; LANES]; ROWS];
    rows.as_flattened_mut()[..BANDS].copy_from_slice(bands);
    rows
}

/// What the allocation is worked out from, for one kind of frame and one trim:
/// the rows of `BAND_ALLOCATION` with their tilt, here called levels.
pub(crate) struct Table {
    shape: Shape,
    floor: i32,
    thresholds: Bands,
    caps: Bands,
    /// The last one is what the caps are, instead of a row of the table.
    levels: [Bands; LEVELS + 1],
}

const LEVELS: usize = BAND_ALLOCATION.len();

impl Table {
    pub(crate) fn new(shape: Shape, trim: i32, caps: &[i32; BANDS]) -> Self {
        let Shape { start, end, lm, channels } = shape;
        let channels = channels as i32;
        let floor = channels * BIT;
        let mut thresholds = [[i32::MAX; LANES]; ROWS];
        let mut levels = [[[0; LANES]; ROWS]; LEVELS + 1];
        for band in start..end {
            let bins = width(band) << lm;
            let (row, lane) = (band / LANES, band % LANES);
            thresholds[row][lane] = floor.max((3 * bins * BIT) >> 4);
            let mut tilt = (channels
                * width(band)
                * (trim - 5 - lm as i32)
                * (end - band - 1) as i32
                * (1 << (lm as u32 + FRAC_BITS)))
                >> 6;
            if bins == 1 {
                tilt -= floor;
            }
            for (level, amounts) in levels.iter_mut().zip(&BAND_ALLOCATION) {
                let bits = (channels * width(band) * i32::from(amounts[band])) << lm >> 2;
                if bits > 0 {
                    level[row][lane] = (bits + tilt).max(0);
                }
            }
            if caps[band] > 0 {
                levels[LEVELS][row][lane] = (caps[band] + tilt).max(0);
            }
        }
        Table { shape, floor, thresholds, caps: in_rows(caps), levels }
    }
}

/// Finds the best level that fits into `total`, then the best step on the way to the
/// next one. Gives what each band gets, and the sum.
struct Fill<'a> {
    table: &'a Table,
    boosts: &'a Bands,
    total: i32,
}

/// A trial allocation. Bands below their threshold at the top get nothing but, at
/// most, `floor`; once one is above it, all of the lower ones count in full.
#[inline(always)]
fn settle(table: &Table, trial: &Bands, given: &mut Bands) -> i32 {
    const PLACES: Bands = [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21, 22, 23]];
    let mut highest = [-1; LANES];
    for row in 0..ROWS {
        let (trial, limits) = (trial[row], table.thresholds[row]);
        let reached: Row = array::from_fn(|i| if trial[i] >= limits[i] { PLACES[row][i] } else { -1 });
        highest = array::from_fn(|i| highest[i].max(reached[i]));
    }
    let highest = highest.into_iter().fold(-1, i32::max);
    let floor = table.floor;
    let mut sums = [0; LANES];
    for row in 0..ROWS {
        let (trial, caps) = (trial[row], table.caps[row]);
        let least: Row = array::from_fn(|i| if trial[i] >= floor { floor } else { 0 });
        let bits: Row = array::from_fn(|i| if PLACES[row][i] <= highest { trial[i] } else { least[i] });
        let bits: Row = array::from_fn(|i| bits[i].min(caps[i]));
        sums = array::from_fn(|i| sums[i] + bits[i]);
        given[row] = bits;
    }
    sums.iter().sum()
}

#[inline(always)]
fn add(sums: &mut Bands, a: &Bands, b: &Bands) {
    for row in 0..ROWS {
        let (a, b) = (a[row], b[row]);
        sums[row] = array::from_fn(|i| a[i] + b[i]);
    }
}

/// `base` and so many 64ths of `extra`.
#[inline(always)]
fn step(trial: &mut Bands, base: &Bands, extra: &Bands, fraction: i32) {
    for row in 0..ROWS {
        let (base, extra) = (base[row], extra[row]);
        trial[row] = array::from_fn(|i| base[i] + ((fraction * extra[i]) >> INTERPOLATION_BITS));
    }
}

impl Kernel for Fill<'_> {
    type Output = (Bands, i32);

    #[inline(always)]
    fn run(self) -> (Bands, i32) {
        // Behind a `black_box`, or the compiler would keep every number of these on
        // its own and collect them one by one for each vector.
        let mut memory = [[[0; LANES]; ROWS]; 4];
        let [trial, given, base, extra] = black_box(&mut memory);
        let Fill { table, boosts, total } = self;
        let (mut low, mut high) = (1, LEVELS - 1);
        while low <= high {
            let middle = (low + high) / 2;
            add(trial, &table.levels[middle], boosts);
            if settle(table, trial, given) > total {
                high = middle - 1;
            } else {
                low = middle + 1;
            }
        }
        // The first level is nothing at all, not even the boosts.
        if low > 1 {
            add(base, &table.levels[low - 1], boosts);
        }
        add(extra, &table.levels[low], boosts);
        for row in 0..ROWS {
            let (next, base) = (extra[row], base[row]);
            extra[row] = array::from_fn(|i| (next[i] - base[i]).max(0));
        }
        let (mut low, mut high) = (0, 1 << INTERPOLATION_BITS);
        for _ in 0..INTERPOLATION_BITS {
            let middle = (low + high) / 2;
            step(trial, base, extra, middle);
            if settle(table, trial, given) > total {
                high = middle;
            } else {
                low = middle;
            }
        }
        step(trial, base, extra, low);
        let sum = settle(table, trial, given);
        (*given, sum)
    }
}

pub(crate) fn allocate(
    shape: Shape,
    request: &Request,
    choices: &mut impl AllocationChoices,
) -> Allocation {
    let table = Table::new(shape, request.trim, request.caps);
    allocate_from(&table, request.total, request.boosts, choices)
}

/// [`allocate`] with the part done that `total` and `boosts` have no influence on.
pub(crate) fn allocate_from(
    table: &Table,
    total: i32,
    boosts: &[i32; BANDS],
    choices: &mut impl AllocationChoices,
) -> Allocation {
    let shape = table.shape;
    let Shape { start, end, channels, .. } = shape;
    let channels = channels as i32;
    let floor = table.floor;
    let (thresholds, caps) = (table.thresholds.as_flattened(), table.caps.as_flattened());

    // Set bits aside for the choices: one to end the bands early, one band
    // number for intensity stereo, one bit for dual stereo.
    let mut total = total.max(0);
    let skip_reserve = if total >= BIT { BIT } else { 0 };
    total -= skip_reserve;
    let mut intensity_reserve = 0;
    let mut dual_reserve = 0;
    if channels == 2 {
        let cost = i32::from(LOG2_FRAC[end - start]);
        if cost <= total {
            intensity_reserve = cost;
            total -= cost;
            dual_reserve = if total >= BIT { BIT } else { 0 };
            total -= dual_reserve;
        }
    }

    let (filled, mut sum) = avx2::run(Fill { table, boosts: &in_rows(boosts), total });
    let mut bits = [0; BANDS];
    bits.copy_from_slice(&filled.as_flattened()[..BANDS]);
    // Bands up to the last boosted one are never skipped.
    let always_coded = (start..end).rev().find(|&band| boosts[band] > 0).unwrap_or(start);

    // Leave bands out from the top, as long as the choice says so.
    let mut coded_end = end;
    loop {
        let band = coded_end - 1;
        if band <= always_coded {
            // Nothing left to leave out, so the bit for it is free.
            total += skip_reserve;
            break;
        }
        let spread_over = (BAND_EDGES[coded_end] - BAND_EDGES[start]) as i32;
        let left = total - sum;
        let per_bin = left / spread_over;
        let rest = left - spread_over * per_bin;
        let below = (BAND_EDGES[band] - BAND_EDGES[start]) as i32;
        let mut band_bits = bits[band] + per_bin * width(band) + (rest - below).max(0);
        if band_bits >= thresholds[band].max(floor + BIT) {
            if choices.stop_at(band, band_bits) {
                break;
            }
            sum += BIT;
            band_bits -= BIT;
        }
        // Give the band's bits back. Fewer bands also make it cheaper to name
        // the first intensity stereo band.
        sum -= bits[band] + intensity_reserve;
        if intensity_reserve > 0 {
            intensity_reserve = i32::from(LOG2_FRAC[band - start]);
        }
        sum += intensity_reserve;
        bits[band] = if band_bits >= floor { floor } else { 0 };
        sum += bits[band];
        coded_end -= 1;
    }

    let intensity = if intensity_reserve > 0 {
        choices.intensity(start, coded_end)
    } else {
        0
    };
    if intensity <= start {
        // Every band is intensity stereo, so dual stereo has no meaning.
        total += dual_reserve;
        dual_reserve = 0;
    }
    let dual_stereo = dual_reserve > 0 && choices.dual_stereo();

    // Spread what is left over all coded bins, and what is left of that from the
    // lowest band up.
    let spread_over = (BAND_EDGES[coded_end] - BAND_EDGES[start]) as i32;
    let left = total - sum;
    let per_bin = left / spread_over;
    let mut rest = left - spread_over * per_bin;
    for (band, bits) in (start..).zip(&mut bits[start..coded_end]) {
        let more = rest.min(width(band));
        *bits += per_bin * width(band) + more;
        rest -= more;
    }

    let mut result = Allocation {
        shape: bits,
        fine: [0; BANDS],
        low_priority: [false; BANDS],
        coded_end,
        balance: 0,
        intensity,
        dual_stereo,
    };
    for (band, &cap) in (start..).zip(&caps[start..coded_end]) {
        split_fine(shape, band, cap, &mut result);
    }
    // Bands left out keep only fine energy.
    for band in coded_end..end {
        result.fine[band] = result.shape[band] / floor;
        result.shape[band] = 0;
        result.low_priority[band] = result.fine[band] < 1;
    }
    result
}

/// Divides one band's bits between its fine energy and its shape, and passes on
/// what neither can use.
#[inline(always)]
fn split_fine(shape: Shape, band: usize, cap: i32, result: &mut Allocation) {
    let channels = shape.channels as i32;
    let bins = width(band) << shape.lm;
    let mut bits = result.shape[band] + result.balance;
    let mut excess;
    let mut fine = 0;
    let mut low_priority = true;
    if bins > 1 {
        excess = (bits - cap).max(0);
        bits -= excess;
        // Degrees of freedom: a joint stereo band has one more, its angle.
        let joint = channels == 2 && bins > 2 && !result.dual_stereo && band < result.intensity;
        let freedom = channels * bins + i32::from(joint);
        let log_width = freedom * (LOG_WIDTH[band] + ((shape.lm as i32) << FRAC_BITS));
        // How far the fine energy's share is from an even split.
        let mut offset = (log_width >> 1) - freedom * FINE_OFFSET;
        if bins == 2 {
            offset += (freedom * BIT) >> 2;
        }
        // Only a few bits per bin: better spent on the energy.
        if bits + offset < freedom * 2 * BIT {
            offset += log_width >> 2;
        } else if bits + offset < freedom * 3 * BIT {
            offset += log_width >> 3;
        }
        // Dividing floats is quicker, and exact for the whole part of numbers this
        // small.
        let (above, below) = (bits + offset + freedom * (BIT / 2), freedom * BIT);
        debug_assert!(above.unsigned_abs() < 1 << 24);
        fine = ((above as f32 / below as f32) as i32).max(0);
        if channels * fine > bits >> FRAC_BITS {
            fine = (bits >> (channels - 1)) >> FRAC_BITS;
        }
        fine = fine.clamp(0, MAX_FINE_BITS);
        // It was rounded down, or stopped at its limit: this band comes first
        // when bits are left at the end.
        low_priority = fine * (freedom * BIT) >= bits + offset;
        bits -= (channels * fine) << FRAC_BITS;
    } else {
        // One bin needs only its sign.
        excess = (bits - channels * BIT).max(0);
        bits -= excess;
    }
    // What the shape cannot use goes to the fine energy first, then onwards.
    if excess > 0 {
        let more = (excess >> (channels - 1 + FRAC_BITS as i32)).min(MAX_FINE_BITS - fine);
        fine += more;
        let more_bits = (more * channels) << FRAC_BITS;
        low_priority = more_bits >= excess - result.balance;
        excess -= more_bits;
    }
    result.balance = excess;
    result.shape[band] = bits;
    result.fine[band] = fine;
    result.low_priority[band] = low_priority;
}

/// What each number of pulses costs in one band, for blocks of a given size.
#[derive(Clone, Copy)]
pub(crate) struct PulseCosts(&'static [u8]);

impl PulseCosts {
    /// `size` is the block size as `lm + 1`: 0 is half of a 2.5 ms block.
    pub(crate) fn new(band: usize, size: usize) -> Self {
        // A band of one bin has no row of its own at size 0, and none is asked
        // for: such a band is never split.
        let start = usize::try_from(PULSE_COST_INDEX[size][band]).unwrap_or(0);
        PulseCosts(&PULSE_COSTS[start..=start + usize::from(PULSE_COSTS[start])])
    }

    /// The most a band of this size can use.
    pub(crate) fn most(self) -> i32 {
        i32::from(self.0[self.0.len() - 1])
    }

    /// The index of the pulse count whose cost is nearest to `bits`.
    pub(crate) fn nearest(self, bits: i32) -> usize {
        let bits = bits - 1;
        let cost = |index: usize| i32::from(self.0[index]);
        let mut low = 0;
        let mut high = self.0.len() - 1;
        while high - low > 1 {
            let middle = (low + high).div_ceil(2);
            if cost(middle) >= bits {
                high = middle;
            } else {
                low = middle;
            }
        }
        let below = if low == 0 { -1 } else { cost(low) };
        if bits - below <= cost(high) - bits {
            low
        } else {
            high
        }
    }

    pub(crate) fn cost(self, index: usize) -> i32 {
        if index == 0 {
            0
        } else {
            i32::from(self.0[index]) + 1
        }
    }
}

/// The number of pulses an index stands for: up to 8 one by one, then eight
/// steps for each doubling.
pub(crate) fn pulses(index: usize) -> usize {
    if index < 8 {
        index
    } else {
        (8 + (index & 7)) << ((index >> 3) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Case<'a> {
        shape: Shape,
        total: i32,
        /// Whether bands 3 and 8 are boosted.
        boosted: bool,
        trim: i32,
        /// What the choices are read from.
        data: &'a [u8],
        bits: [i32; BANDS],
        fine: [i32; BANDS],
        /// As numbers, 0 or 1.
        low_priority: [i32; BANDS],
        /// The end of the coded bands, where intensity stereo starts, and dual
        /// stereo.
        choices: (usize, usize, bool),
        tell: u32,
    }

    /// The expected numbers are those of `compute_allocation` in the RFC's
    /// `celt/rate.c`, given the same data.
    #[test]
    fn matches_the_reference() {
        let first: [u8; 64] = std::array::from_fn(|i| (i * 37 + 11) as u8);
        let second: [u8; 64] = std::array::from_fn(|i| (200 + 256 * 14 - i * 53) as u8);
        let cases = [
            Case {
                shape: Shape { start: 0, end: 21, lm: 3, channels: 2 },
                total: 1200,
                boosted: false,
                trim: 5,
                data: &first[..40],
                bits: [
                    173, 149, 139, 126, 113, 96, 96, 74, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                fine: [
                    1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                low_priority: [
                    0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                ],
                choices: (8, 3, true),
                tell: 11,
            },
            Case {
                shape: Shape { start: 0, end: 21, lm: 3, channels: 2 },
                total: 1200,
                boosted: false,
                trim: 8,
                data: &second[..40],
                bits: [
                    120, 105, 97, 104, 95, 85, 74, 61, 87, 71, 44, 38, 44, 0, 0, 0, 0, 0, 0, 0,
                    0,
                ],
                fine: [
                    1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                low_priority: [
                    1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                ],
                choices: (13, 7, true),
                tell: 7,
            },
            Case {
                shape: Shape { start: 0, end: 21, lm: 3, channels: 2 },
                total: 700,
                boosted: true,
                trim: 2,
                data: &first[..40],
                bits: [
                    109, 84, 77, 136, 56, 42, 27, 6, 104, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                fine: [
                    0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                low_priority: [
                    0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                ],
                choices: (9, 0, false),
                tell: 5,
            },
            Case {
                shape: Shape { start: 0, end: 21, lm: 3, channels: 1 },
                total: 320,
                boosted: false,
                trim: 5,
                data: &second[..40],
                bits: [
                    50, 43, 40, 36, 32, 28, 23, 17, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                fine: [
                    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                low_priority: [
                    0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                ],
                choices: (9, 0, false),
                tell: 2,
            },
            Case {
                shape: Shape { start: 17, end: 21, lm: 3, channels: 2 },
                total: 500,
                boosted: false,
                trim: 5,
                data: &second[..40],
                bits: [
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 404, 0, 0, 0,
                ],
                fine: [
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 1,
                ],
                low_priority: [
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
                choices: (18, 18, true),
                tell: 3,
            },
            Case {
                shape: Shape { start: 0, end: 21, lm: 0, channels: 2 },
                total: 3000,
                boosted: false,
                trim: 6,
                data: &first[..64],
                bits: [
                    16, 16, 16, 16, 16, 16, 16, 16, 109, 115, 109, 102, 241, 226, 213, 320, 299,
                    0, 0, 0, 0,
                ],
                fine: [
                    5, 4, 5, 5, 4, 4, 3, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1,
                ],
                low_priority: [
                    0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0,
                ],
                choices: (17, 7, false),
                tell: 12,
            },
            Case {
                shape: Shape { start: 0, end: 21, lm: 3, channels: 2 },
                total: 9000,
                boosted: false,
                trim: 5,
                data: &first[..64],
                bits: [
                    428, 406, 384, 381, 328, 326, 308, 290, 553, 517, 495, 459, 861, 772, 698,
                    961, 0, 0, 0, 0, 0,
                ],
                fine: [
                    3, 3, 3, 2, 3, 2, 2, 2, 3, 3, 2, 2, 3, 3, 3, 3, 1, 1, 1, 1, 1,
                ],
                low_priority: [
                    1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0,
                ],
                choices: (16, 6, true),
                tell: 12,
            },
        ];
        for (number, case) in cases.iter().enumerate() {
            let mut boosts = [0; BANDS];
            if case.boosted {
                (boosts[3], boosts[8]) = (96, 128);
            }
            let request = Request {
                total: case.total,
                boosts: &boosts,
                trim: case.trim,
                caps: &band_caps(case.shape),
            };
            let mut range = RangeDecoder::new(case.data);
            let result = allocate(case.shape, &request, &mut range);
            assert_eq!(result.shape, case.bits, "case {number}");
            assert_eq!(result.fine, case.fine, "case {number}");
            assert_eq!(result.low_priority.map(i32::from), case.low_priority, "case {number}");
            let choices = (result.coded_end, result.intensity, result.dual_stereo);
            assert_eq!(choices, case.choices, "case {number}");
            assert_eq!(range.tell(), case.tell, "case {number}");
            assert_eq!(result.balance, 0, "case {number}");
        }
    }

    #[test]
    fn pulse_counts_grow_by_an_eighth_at_most() {
        let counts: Vec<usize> = (0..=40).map(pulses).collect();
        assert_eq!(counts[..17], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(counts[17..26], [18, 20, 22, 24, 26, 28, 30, 32, 36]);
        assert_eq!(counts[40], 128);
    }

    #[test]
    fn picks_the_nearest_pulse_count() {
        // Band 8 has two bins, or 16 in the largest blocks.
        let costs = PulseCosts::new(8, 4);
        assert_eq!(costs.nearest(0), 0);
        assert_eq!(costs.cost(0), 0);
        for index in 1..costs.0.len() {
            let cost = costs.cost(index);
            assert_eq!(costs.nearest(cost), index);
            // One 1/8 bit less than half way to the next is still this one.
            if index + 1 < costs.0.len() {
                let half = (costs.cost(index + 1) - cost) / 2;
                assert_eq!(costs.nearest(cost + half), index);
                assert_eq!(costs.nearest(cost + half + 1), index + 1);
            }
        }
        assert_eq!(costs.nearest(10_000), costs.0.len() - 1);
        assert_eq!(costs.most() + 1, costs.cost(costs.0.len() - 1));
    }

    /// A trial with whole vectors against one that goes from band to band, from the
    /// top down, as the RFC does.
    #[test]
    fn trials_are_settled_band_by_band() {
        let mut seed = 9u32;
        let mut next = |count: i32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as i32 % count
        };
        for round in 0..400 {
            let shape = Shape { start: 0, end: BANDS, lm: round % 4, channels: 1 + round / 4 % 2 };
            let table = Table::new(shape, 5, &band_caps(shape));
            // Mostly small numbers, so that any band can be the highest that counts.
            let most = 1 + next(400);
            let trial: [i32; BANDS] = std::array::from_fn(|_| next(most));
            let mut expected = [0; BANDS];
            let mut reached = false;
            for band in (0..BANDS).rev() {
                let threshold = table.floor.max((3 * (width(band) << shape.lm) * BIT) >> 4);
                reached |= trial[band] >= threshold;
                expected[band] = if reached {
                    trial[band].min(band_caps(shape)[band])
                } else if trial[band] >= table.floor {
                    table.floor
                } else {
                    0
                };
            }
            let mut given = [[0; LANES]; ROWS];
            let sum = settle(&table, &in_rows(&trial), &mut given);
            assert_eq!(given.as_flattened()[..BANDS], expected, "{round}");
            assert_eq!(sum, expected.iter().sum::<i32>(), "{round}");
        }
    }
}
