//! The residual of a quarter of a macroblock, 8x8 samples: from the levels as
//! they are read to the samples they change.
//!
//! The standard takes a list of levels through one array after another: the
//! inverse scan (8.5.6 and 8.5.7), scaling (8.5.12.1 and 8.5.13.1), rows,
//! columns, and the sum with the prediction (8.5.14). [`transform`] spells
//! those steps out. Most levels are zero, though, so here the ones that are not
//! are scaled and put in their final place the moment they are read
//! ([`Scale::put`]), and what is left to do works on whole registers.
//!
//! # Arrangement
//!
//! A quarter of the luma is either one 8x8 block or four 4x4 blocks, and all of
//! a chroma component is four 4x4 blocks as well. All of them are a
//! [`Quarter`], 64 coefficients. The transform of a row takes the coefficients
//! of a *column number* together, so the arrangement starts with that: the
//! coefficient in row `i` and column `j` is at
//!
//! - `8 * j + i` in an 8x8 block,
//! - `16 * j + 4 * i + b` in block `b` of four, which go through the transform
//!   side by side ([`WOVEN_SCANS`]),
//! - `16 * b + 4 * j + i` in block `b` of four that have to be added one at a
//!   time, because each is predicted from the one before it
//!   ([`SEPARATE_SCANS`]).
//!
//! From there to an array that starts with the row number takes a few rounds of
//! interleaving its halves, see [`interleave`].

use super::mb::MbType;
use super::recon::{Place, ScalingLists};
use super::residual::{FIELD_SCAN_4X4, FIELD_SCAN_8X8, ZIGZAG_4X4, ZIGZAG_8X8};
use super::state::MbInfo;
use super::transform::{self, round, transform_4, transform_8};
use crate::avx2::{self, Kernel};

/// The coefficients of 8x8 samples, in one of the arrangements above.
pub type Quarter = [i16; 64];

/// Where the coefficient at one position of a scan belongs.
#[derive(Debug, Clone, Copy)]
struct Spot {
    /// Row and column, as the scaling factors are numbered.
    raster: u8,
    /// Its place in a [`Quarter`].
    place: u8,
}

/// A scan of `N` coefficients whose sides are `side` long, with the column
/// number of the coefficient at `columns` times its value and the row number at
/// `rows` times its value.
const fn spots<const N: usize>(scan: &[usize; N], side: usize, columns: usize, rows: usize) -> [Spot; N] {
    let mut spots = [Spot { raster: 0, place: 0 }; N];
    let mut position = 0;
    while position < N {
        let raster = scan[position];
        let place = raster % side * columns + raster / side * rows;
        spots[position] = Spot { raster: raster as u8, place: place as u8 };
        position += 1;
    }
    spots
}

/// The scans of a frame and of a field macroblock, for one 8x8 block.
static LARGE_SCANS: [[Spot; 64]; 2] = [spots(&ZIGZAG_8X8, 8, 8, 1), spots(&FIELD_SCAN_8X8, 8, 8, 1)];

/// The same for four 4x4 blocks side by side. Block `b` is `b` further on.
static WOVEN_SCANS: [[Spot; 16]; 2] = [spots(&ZIGZAG_4X4, 4, 16, 4), spots(&FIELD_SCAN_4X4, 4, 16, 4)];

/// The same for four 4x4 blocks one after the other. Block `b` is `16 * b`
/// further on.
static SEPARATE_SCANS: [[Spot; 16]; 2] = [spots(&ZIGZAG_4X4, 4, 4, 1), spots(&FIELD_SCAN_4X4, 4, 4, 1)];

/// `LevelScale4x4` and `LevelScale8x8` of 8.5.9 for every list and `qP % 6`,
/// worked out once for a slice.
#[derive(Debug, Clone)]
pub struct LevelScales {
    lists: ScalingLists,
    small: [[[i16; 16]; 6]; 6],
    large: [[[i16; 64]; 6]; 2],
    /// Whether the macroblocks are read with the scans for fields.
    field: bool,
}

impl LevelScales {
    pub fn new(lists: &ScalingLists, field: bool) -> Self {
        let small = lists.weight_4x4.each_ref().map(|weights| {
            std::array::from_fn(|m| transform::level_scale_4x4(m, weights))
        });
        let large = lists.weight_8x8.each_ref().map(|weights| {
            std::array::from_fn(|m| transform::level_scale_8x8(m, weights))
        });
        Self { lists: lists.clone(), small, large, field }
    }

    /// The scaling list of 4x4 blocks for a plane, in the order of table 7-2.
    fn small_list(intra: bool, plane: usize) -> usize {
        if intra { plane } else { 3 + plane }
    }

    /// The weights that the DC coefficients of a plane are scaled with.
    #[inline]
    pub fn weights(&self, intra: bool, plane: usize) -> &[u8; 16] {
        &self.lists.weight_4x4[Self::small_list(intra, plane)]
    }

    /// For 4x4 blocks that are added four at a time. They start next to each
    /// other.
    #[inline]
    pub fn woven(&self, intra: bool, plane: usize, qp: u8) -> Scale<'_, 16> {
        self.small(&WOVEN_SCANS, intra, plane, qp)
    }

    /// For the 4x4 luma blocks of a macroblock, and how far apart the four
    /// blocks of a quarter start.
    #[inline]
    pub fn luma_4x4(&self, info: &MbInfo) -> (Scale<'_, 16>, usize) {
        if info.mb_type == MbType::IntraNxN {
            (self.small(&SEPARATE_SCANS, true, 0, info.qp), 16)
        } else {
            (self.woven(info.is_intra(), 0, info.qp), 1)
        }
    }

    #[inline]
    fn small(&self, scans: &'static [[Spot; 16]; 2], intra: bool, plane: usize, qp: u8) -> Scale<'_, 16> {
        Scale {
            level_scale: &self.small[Self::small_list(intra, plane)][usize::from(qp % 6)],
            spots: &scans[usize::from(self.field)],
            doublings: u32::from(qp / 6),
        }
    }

    /// For 8x8 blocks.
    #[inline]
    pub fn large(&self, intra: bool, qp: u8) -> Scale<'_, 64> {
        Scale {
            level_scale: &self.large[usize::from(!intra)][usize::from(qp % 6)],
            spots: &LARGE_SCANS[usize::from(self.field)],
            doublings: u32::from(qp / 6),
        }
    }
}

/// What turns the levels of a block of `N` into coefficients.
#[derive(Debug, Clone, Copy)]
pub struct Scale<'a, const N: usize> {
    level_scale: &'a [i16; N],
    spots: &'static [Spot; N],
    /// `qP / 6`: every six steps the coefficients double.
    doublings: u32,
}

impl<const N: usize> Scale<'_, N> {
    /// Puts the coefficient for `level`, at `position` of the scan, into the
    /// block that starts at `first`.
    ///
    /// The standard has an equation for large `qP`, which only shifts left, and
    /// one for small `qP`, which rounds and shifts right (8-336 and 8-337 for
    /// 4x4 blocks, 8-356 and 8-357 for 8x8). Doubling first and always shifting
    /// right by the most, 4 or 6, is the same: with a large `qP` the bits shifted
    /// out are zero.
    #[inline(always)]
    pub fn put(&self, quarter: &mut Quarter, first: usize, position: usize, level: i16) {
        let shift = if N == 64 { 6 } else { 4 };
        let Spot { raster, place } = self.spots[position % N];
        let product = i64::from(level) * i64::from(self.level_scale[usize::from(raster) % N]);
        let scaled = ((product << self.doublings) + (1 << (shift - 1))) >> shift;
        // The standard allows no more than 16 bits. A coefficient that a faulty
        // stream makes larger becomes the nearest value.
        let scaled = scaled.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
        quarter[(first + usize::from(place)) % 64] = scaled as i16;
    }
}

/// Adds quarters of a macroblock to the prediction: all four of them, or the
/// first of `quarters` alone.
pub(super) struct AddQuarters<'a> {
    pub plane: &'a mut [u8],
    /// Of the first quarter.
    pub to: Place,
    pub quarters: &'a [Quarter],
    /// Bit `q` is set if quarter `q` has coefficients.
    pub coded: u8,
    /// Bit `q` is set if none of them is anything but the first one of a block.
    /// Then no others are looked at.
    pub flat: u8,
    /// Whether they are 8x8 blocks, or four 4x4 blocks side by side.
    pub large: bool,
}

impl AddQuarters<'_> {
    pub fn add(self) {
        if self.coded != 0 {
            avx2::run(self);
        }
    }
}

impl Kernel for AddQuarters<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (q, quarter) in self.quarters.iter().enumerate() {
            if self.coded >> q & 1 == 0 {
                continue;
            }
            let (plane, to) = (&mut *self.plane, self.to.from(q % 2 * 8, q / 2 * 8));
            if self.flat >> q & 1 == 1 {
                let [a, b, c, d] = match self.large {
                    true => [quarter[0]; 4],
                    false => [quarter[0], quarter[1], quarter[2], quarter[3]],
                };
                let rows = [[a, a, a, a, b, b, b, b], [c, c, c, c, d, d, d, d]];
                add_rows(plane, to, |y| &rows[y / 4]);
            } else if self.large {
                let mut block = [0; 64];
                side_by_side::<8, 8>(quarter, &mut block, transform_8);
                let mut turned = [0; 64];
                interleave(&block, &mut turned);
                interleave(&turned, &mut block);
                interleave(&block, &mut turned);
                side_by_side::<8, 8>(&turned, &mut block, transform_8);
                add_rows(plane, to, |y| &block.as_chunks::<8>().0[y]);
            } else {
                let mut blocks = [0; 64];
                side_by_side::<4, 16>(quarter, &mut blocks, transform_4);
                let mut turned = [0; 64];
                interleave(&blocks, &mut turned);
                interleave(&turned, &mut blocks);
                side_by_side::<4, 16>(&blocks, &mut turned, transform_4);
                // A row of all four blocks: two are above the other two.
                add_rows(plane, to, |y| &turned.as_chunks::<8>().0[y % 4 * 2 + y / 4]);
            }
        }
    }
}

/// Adds block `b` of four that are one after the other to the prediction.
pub(super) fn add_separate(plane: &mut [u8], to: Place, quarter: &Quarter, b: usize) {
    let coefficients = &quarter.as_chunks::<16>().0[b];
    let mut block = [0; 16];
    side_by_side::<4, 4>(coefficients, &mut block, transform_4);
    let mut turned = [0; 16];
    interleave(&block, &mut turned);
    interleave(&turned, &mut block);
    side_by_side::<4, 4>(&block, &mut turned, transform_4);
    add_rows(plane, to, |y| &turned.as_chunks::<4>().0[y]);
}

/// Runs a transform of `N` values on `LANES` of them at once. Value `n` of lane
/// `l` is at `n * LANES + l`.
#[inline(always)]
fn side_by_side<const N: usize, const LANES: usize>(
    from: &[i16],
    to: &mut [i16],
    transform: impl Fn([i16; N]) -> [i16; N],
) {
    let (from, to) = (&from[..N * LANES], &mut to[..N * LANES]);
    for lane in 0..LANES {
        let transformed = transform(std::array::from_fn(|n| from[n * LANES + lane]));
        for (n, value) in transformed.into_iter().enumerate() {
            to[n * LANES + lane] = value;
        }
    }
}

/// Takes one element of the first half, one of the second half, and so on.
///
/// A place is a number in binary, and this moves its top bit to the bottom. The
/// transform of the rows leaves column, row and block, two bits each. Two rounds
/// make it row, block and column: what the transform of the columns needs, and
/// what is a row of samples after it. For an 8x8 block, three rounds exchange
/// three bits of column and row.
#[inline(always)]
fn interleave<const AREA: usize>(from: &[i16; AREA], to: &mut [i16; AREA]) {
    let (first, second) = from.split_at(AREA / 2);
    let halves = first.as_chunks::<4>().0.iter().zip(second.as_chunks::<4>().0);
    for (to, (first, second)) in to.as_chunks_mut::<8>().0.iter_mut().zip(halves) {
        for i in 0..4 {
            to[2 * i] = first[i];
            to[2 * i + 1] = second[i];
        }
    }
    // Hides from the compiler what is where. If it knows, it sees that several
    // rounds only rename places, and moves the elements one by one, which takes
    // longer. A round by itself is two instructions for eight pairs.
    std::hint::black_box(to);
}

/// Rounds the rows of the transformed 8x8 samples (or 4x4) and adds them to the
/// samples that start at `to`, with the clipping of `Clip1`.
///
/// Blocks lie in the picture at multiples of their width, which is what makes
/// one check per row enough.
#[inline(always)]
fn add_rows<'r, const N: usize>(plane: &mut [u8], to: Place, row: impl Fn(usize) -> &'r [i16; N]) {
    let Place { first, stride } = to;
    debug_assert!(first.is_multiple_of(N) && stride.is_multiple_of(N));
    let places = plane.as_chunks_mut::<N>().0;
    for y in 0..N {
        let samples = &mut places[first / N + y * (stride / N)];
        // A copy, or the compiler has to make sure that no sum changes a value
        // still to come.
        let row: [i16; N] = *row(y);
        for (sample, value) in samples.iter_mut().zip(row) {
            // A rounded value is an `i16` shifted right by 6.
            *sample = (i16::from(*sample) + round(value)).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::mb::Partitioning;
    use super::*;

    const STRIDE: usize = 24;

    /// Lists in which every weight is different from its neighbours, so that
    /// rows taken for columns show.
    fn uneven_lists() -> ScalingLists {
        ScalingLists {
            weight_4x4: std::array::from_fn(|list| {
                std::array::from_fn(|i| (17 + 13 * i + 5 * list) as u8)
            }),
            weight_8x8: std::array::from_fn(|list| {
                std::array::from_fn(|i| (11 + 3 * i + 7 * list) as u8)
            }),
            ..ScalingLists::default()
        }
    }

    /// The levels of a block in scan order through every step of the standard,
    /// one after the other.
    fn step_by_step<const N: usize>(
        plane: &mut [u8],
        first: usize,
        levels: &[i16; N],
        scan: &[usize; N],
        weights: &[u8; N],
        qp: u8,
    ) {
        let mut block = [0i16; N];
        for (&place, &level) in scan.iter().zip(levels) {
            block[place] = level;
        }
        if N == 64 {
            let block: &mut [i16; 64] = block.as_mut_slice().try_into().unwrap();
            transform::dequant_8x8(block, qp, weights.as_slice().try_into().unwrap());
            transform::inverse_8x8(block);
            transform::add_residual_8x8(plane, first, STRIDE, block);
        } else {
            let block: &mut [i16; 16] = block.as_mut_slice().try_into().unwrap();
            transform::dequant_4x4(block, qp, weights.as_slice().try_into().unwrap(), false);
            transform::inverse_4x4(block);
            transform::add_residual_4x4(plane, first, STRIDE, block);
        }
    }

    /// The first sample of block `b` of four.
    fn block_at(b: usize) -> usize {
        b / 2 * 4 * STRIDE + b % 2 * 4
    }

    /// For every quantiser, scan and arrangement, with many levels and with
    /// few, the shortcut has to give the samples the standard describes.
    #[test]
    fn coefficients_put_in_place_give_what_the_steps_one_by_one_give() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) % n
        };
        let lists = uneven_lists();
        for qp in 0..=51u8 {
            for (round, field) in (0..12).flat_map(|round| [(round, false), (round, true)]) {
                let scales = LevelScales::new(&lists, field);
                let intra = round % 2 == 0;
                // The larger the quantiser, the smaller the levels of a stream.
                let most = 1 + (2000 >> (qp / 6)) as u64;
                let levels: [i16; 64] = std::array::from_fn(|position| {
                    let wanted = match round / 2 {
                        0 => position % 16 == 0,
                        1 => next(8) == 0,
                        _ => true,
                    };
                    if wanted { next(2 * most + 1) as i16 - most as i16 } else { 0 }
                });
                let before: Vec<u8> = (0..STRIDE * 10).map(|_| next(256) as u8).collect();
                let to = Place { first: STRIDE + 8, stride: STRIDE };

                // One 8x8 block.
                let mut want = before.clone();
                let (scan, list) = (if field { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 }, usize::from(!intra));
                step_by_step(&mut want, to.first, &levels, scan, &lists.weight_8x8[list], qp);
                let mut quarter = [0; 64];
                let scale = scales.large(intra, qp);
                for (position, &level) in levels.iter().enumerate() {
                    scale.put(&mut quarter, 0, position, level);
                }
                let flat = levels[1..].iter().all(|&level| level == 0);
                check(&before, to, &quarter, true, flat, &want);

                // Four 4x4 blocks, for Cb.
                let small = levels.as_chunks::<16>().0;
                let scan = if field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
                let mut want = before.clone();
                let mut quarter = [0; 64];
                let scale = scales.woven(intra, 1, qp);
                for (b, levels) in small.iter().enumerate() {
                    let weights = &lists.weight_4x4[if intra { 1 } else { 4 }];
                    step_by_step(&mut want, to.first + block_at(b), levels, scan, weights, qp);
                    for (position, &level) in levels.iter().enumerate() {
                        scale.put(&mut quarter, b, position, level);
                    }
                }
                check(&before, to, &quarter, false, round / 2 == 0, &want);

                // The same one at a time, for luma.
                for (ty, distance) in [(MbType::IntraNxN, 16), (MbType::Inter(Partitioning::P16x16), 1)] {
                    let info = MbInfo::new(ty, qp);
                    assert_eq!(scales.luma_4x4(&info).1, distance);
                }
                let mut found = before.clone();
                let mut want = before.clone();
                let mut quarter = [0; 64];
                let (scale, distance) = scales.luma_4x4(&MbInfo::new(MbType::IntraNxN, qp));
                for (b, levels) in small.iter().enumerate() {
                    step_by_step(&mut want, to.first + block_at(b), levels, scan, &lists.weight_4x4[0], qp);
                    for (position, &level) in levels.iter().enumerate() {
                        scale.put(&mut quarter, b * distance, position, level);
                    }
                    let to = Place { first: to.first + block_at(b), ..to };
                    add_separate(&mut found, to, &quarter, b);
                }
                assert!(found == want, "separate, qp {qp}, round {round}");
            }
        }
    }

    /// Adds a quarter with the version for every processor and the one for
    /// this, and as flat too if it is.
    fn check(before: &[u8], to: Place, quarter: &Quarter, large: bool, flat: bool, want: &[u8]) {
        for flat in [0, u8::from(flat)] {
            let quarters = std::slice::from_ref(quarter);
            let (mut plain, mut wide) = (before.to_vec(), before.to_vec());
            AddQuarters { plane: &mut plain, to, quarters, coded: 1, flat, large }.run();
            AddQuarters { plane: &mut wide, to, quarters, coded: 1, flat, large }.add();
            assert!(plain == want, "large {large}, flat {flat}");
            assert!(wide == want, "large {large}, flat {flat}, vectors");
        }
    }

    /// The four quarters of a macroblock, each only if it is coded.
    #[test]
    fn a_quarter_is_added_only_if_it_is_coded() {
        let quarters: [Quarter; 4] = std::array::from_fn(|q| {
            let mut quarter = [0; 64];
            quarter[..4].fill(64 * (q as i16 + 1));
            quarter
        });
        for coded in 0..16u8 {
            for flat in [0, 0x0f] {
                let mut plane = vec![10; 17 * STRIDE];
                let to = Place { first: 8, stride: STRIDE };
                AddQuarters { plane: &mut plane, to, quarters: &quarters, coded, flat, large: false }.add();
                for (at, &sample) in plane.iter().enumerate() {
                    let (x, y) = (at % STRIDE, at / STRIDE);
                    let mut want = 10;
                    if x >= 8 && y < 16 {
                        let q = y / 8 * 2 + x / 8 - 1;
                        want += u8::from(coded >> q & 1 == 1) * (q as u8 + 1);
                    }
                    assert_eq!(sample, want, "coded {coded:04b}, flat {flat}, ({x}, {y})");
                }
            }
        }
    }

    /// The scaling list selection follows table 7-2: intra lists first, then
    /// inter, luma before the chroma planes.
    #[test]
    fn scaling_lists_are_selected_by_prediction_mode_and_plane() {
        let lists = uneven_lists();
        let scales = LevelScales::new(&lists, false);
        for (list, (intra, plane)) in
            [(true, 0), (true, 1), (true, 2), (false, 0), (false, 1), (false, 2)].into_iter().enumerate()
        {
            let weight = lists.weight_4x4[list][0];
            assert_eq!(scales.weights(intra, plane)[0], weight);
            // Norm 10 at `qP % 6` of 0 (equation 8-315).
            assert_eq!(scales.woven(intra, plane, 6).level_scale[0], 10 * i16::from(weight));
        }
        for (intra, list) in [(true, 0), (false, 1)] {
            let weight = lists.weight_8x8[list][0];
            assert_eq!(scales.large(intra, 0).level_scale[0], 20 * i16::from(weight));
        }
    }

    /// A damaged stream can hold levels far past what the standard allows. They
    /// become the nearest coefficient there is, and go through without a panic
    /// (tests are built with overflow checks).
    #[test]
    fn impossible_levels_do_not_overflow() {
        let lists = ScalingLists { weight_4x4: [[255; 16]; 6], weight_8x8: [[255; 64]; 2], ..Default::default() };
        let scales = LevelScales::new(&lists, false);
        for level in [i16::MIN, -(1 << 14) - 1, 1 << 14, i16::MAX] {
            for qp in 0..=51 {
                let mut large = [0; 64];
                let mut small = [0; 64];
                for position in 0..64 {
                    let level = if position % 3 == 0 { level } else { !level };
                    scales.large(true, qp).put(&mut large, 0, position, level);
                    scales.woven(true, 0, qp).put(&mut small, position / 16, position % 16, level);
                }
                if qp >= 36 {
                    let nearest = if level < 0 { i16::MIN } else { i16::MAX };
                    assert_eq!((large[0], small[0]), (nearest, nearest), "qp {qp}");
                }
                let mut plane = [0u8; 9 * 8];
                let to = Place { first: 0, stride: 8 };
                for (quarter, large) in [(&large, true), (&small, false)] {
                    let quarters = std::slice::from_ref(quarter);
                    AddQuarters { plane: &mut plane, to, quarters, coded: 1, flat: 0, large }.add();
                    AddQuarters { plane: &mut plane, to, quarters, coded: 1, flat: 1, large }.add();
                }
                add_separate(&mut plane, to, &small, 3);
            }
        }
    }
}
