//! The shape of each band (RFC 6716, section 4.3.4): how a band is split until
//! its pulses fit in 32 bits, stereo, folding, changes of the time-frequency
//! resolution, and the noise that keeps a short block from collapsing (4.3.5).
//!
//! The integer steps are those of the RFC's `celt/bands.c`: every one of them
//! decides how many bits are read next. A band's shape has a norm of 1.

use super::allocation::{pulses, Allocation, PulseCosts};
use super::energy::Energies;
use super::pvq::{decode_shape, Spread, MAX_BAND};
use super::tables::{BAND_EDGES, LOG_WIDTH};
use super::{Shape, BANDS, MAX_FRAME};
use crate::codec::opus::range::{bit_length, RangeDecoder, FRAC_BITS};

/// One bit, in the 1/8 bits that all amounts here are in.
const BIT: i32 = 1 << FRAC_BITS;
/// An angle of 90 degrees between mid and side, or the two halves of a band.
pub(crate) const RIGHT_ANGLE: i32 = 16384;

/// The end of the last band in the largest frame.
const MAX_BINS: usize = 100 << 3;

/// What a band's folding source keeps from band to band.
pub(crate) struct Folding {
    /// The shapes decoded so far, by channel, scaled so that each bin is about 1.
    shapes: [[f32; MAX_BINS]; 2],
}

impl Folding {
    pub(crate) fn new() -> Self {
        Folding {
            shapes: [[0.0; MAX_BINS]; 2],
        }
    }
}

/// The random numbers of the RFC, which are part of the format.
pub(crate) fn next_random(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed
}

/// Scales `shape` to a norm of `gain`.
pub(crate) fn normalise(shape: &mut [f32], gain: f32) {
    let energy: f32 = shape.iter().map(|value| value * value).sum::<f32>() + 1e-15;
    let scale = gain / energy.sqrt();
    for value in shape {
        *value *= scale;
    }
}

/// One frame's settings for its bands.
pub(crate) struct Settings<'a> {
    pub(crate) shape: Shape,
    pub(crate) allocation: &'a Allocation,
    /// Blocks in the frame: `1 << lm` if it is transient, else 1.
    pub(crate) blocks: usize,
    pub(crate) spread: Spread,
    /// The change of time-frequency resolution, by band.
    pub(crate) resolution: &'a [i32; BANDS],
    /// Bits in the frame, in 1/8, less what is kept for the anti-collapse flag.
    pub(crate) total_bits: i32,
}

/// Which of a band's blocks got any energy, by band and channel.
pub(crate) type CollapseMasks = [[u8; 2]; BANDS];

/// Reads the shapes of all bands into `spectra`, one per channel.
pub(crate) fn read_shapes(
    range: &mut RangeDecoder,
    settings: &Settings,
    seed: &mut u32,
    folding: &mut Folding,
    spectra: &mut [[f32; MAX_FRAME]; 2],
) -> CollapseMasks {
    let Shape { start, end, lm, channels } = settings.shape;
    let allocation = settings.allocation;
    let blocks = settings.blocks;
    let all_blocks = (1u32 << blocks) - 1;
    let first_bin = BAND_EDGES[start] << lm;
    let [left, right] = spectra;
    let [left_shapes, right_shapes] = &mut folding.shapes;

    let mut masks: CollapseMasks = [[0; 2]; BANDS];
    let mut dual_stereo = allocation.dual_stereo;
    let mut balance = allocation.balance;
    // The band below which there is something to fold from. It stays put while
    // bands get too few bits to be worth copying.
    let mut fold_below = 0;
    let mut update_fold = true;

    let mut reader = BandReader {
        range,
        seed,
        remaining: 0,
        band: start,
        spread: settings.spread,
        resolution: 0,
        intensity: allocation.intensity,
    };
    for band in start..end {
        let bins = BAND_EDGES[band] << lm..BAND_EDGES[band + 1] << lm;
        let size = bins.len();

        let tell = reader.range.tell_frac() as i32;
        if band != start {
            balance -= tell;
        }
        reader.remaining = settings.total_bits - tell - 1;
        let bits = if band < allocation.coded_end {
            let share = balance / (allocation.coded_end - band).min(3) as i32;
            (allocation.shape[band] + share)
                .min(reader.remaining + 1)
                .clamp(0, 16383)
        } else {
            0
        };

        // RFC 8251, section 9: the second band of a hybrid frame may fold from the
        // first even though that one is narrower.
        let second = band == start + 1;
        if (bins.start >= first_bin + size || second) && (update_fold || fold_below == 0) {
            fold_below = band;
        }
        if second {
            extend_first_band(left_shapes, start, lm);
            if channels == 2 {
                extend_first_band(right_shapes, start, lm);
            }
        }

        reader.band = band;
        reader.resolution = settings.resolution[band];
        // Where to fold from, and which blocks have something there.
        let mut source = None;
        let mut fill = [all_blocks; 2];
        if fold_below != 0
            && (settings.spread != Spread::Aggressive || blocks > 1 || reader.resolution < 0)
        {
            let from = (BAND_EDGES[fold_below] << lm)
                .saturating_sub(size)
                .max(first_bin);
            source = Some(from);
            let mut first = fold_below - 1;
            while BAND_EDGES[first] << lm > from {
                first -= 1;
            }
            let mut last = fold_below;
            while last < band && BAND_EDGES[last] << lm < from + size {
                last += 1;
            }
            fill = [0; 2];
            for mask in &masks[first..last] {
                fill[0] |= u32::from(mask[0]);
                fill[1] |= u32::from(mask[1]);
            }
        }

        if dual_stereo && band == allocation.intensity {
            // From here on the channels are joined, and so is the source.
            dual_stereo = false;
            let decoded = first_bin..bins.start;
            for (a, &b) in left_shapes[decoded.clone()]
                .iter_mut()
                .zip(&right_shapes[decoded])
            {
                *a = 0.5 * (*a + b);
            }
        }

        // The source is changed along the way, so each reader gets a copy.
        let mut copies = [[0.0f32; MAX_BAND]; 2];
        let [left_copy, right_copy] = &mut copies;
        let copy = |shapes: &[f32], copy: &mut [f32; MAX_BAND]| {
            if let Some(from) = source {
                copy[..size].copy_from_slice(&shapes[from..from + size]);
            }
        };
        copy(left_shapes, left_copy);
        let left_source = source.is_some().then_some(&mut left_copy[..size]);
        let x = &mut left[bins.clone()];
        let found = if channels == 2 {
            let y = &mut right[bins.clone()];
            if dual_stereo {
                copy(right_shapes, right_copy);
                let right_source = source.is_some().then_some(&mut right_copy[..size]);
                let out = Some(&mut left_shapes[bins.clone()]);
                let x_found = reader.mono(x, bits / 2, blocks, lm, left_source, out, 1.0, fill[0]);
                let out = Some(&mut right_shapes[bins]);
                let y_found = reader.mono(y, bits / 2, blocks, lm, right_source, out, 1.0, fill[1]);
                [x_found, y_found]
            } else {
                let out = &mut left_shapes[bins];
                let found =
                    reader.stereo(x, y, bits, blocks, lm, left_source, out, fill[0] | fill[1]);
                [found; 2]
            }
        } else {
            let out = Some(&mut left_shapes[bins]);
            let fill = fill[0] | fill[1];
            [reader.mono(x, bits, blocks, lm, left_source, out, 1.0, fill); 2]
        };
        masks[band] = found.map(|mask| mask as u8);
        balance += allocation.shape[band] + tell;
        update_fold = bits > (size as i32) << FRAC_BITS;
    }
    masks
}

/// RFC 8251, section 9: makes the first band's shape long enough for the second
/// to fold from, by repeating its end. Only in hybrid frames is the second wider.
fn extend_first_band(shapes: &mut [f32; MAX_BINS], start: usize, lm: usize) {
    let first = BAND_EDGES[start] << lm;
    let second = BAND_EDGES[start + 1] << lm;
    let end = BAND_EDGES[start + 2] << lm;
    let missing = (end - second).saturating_sub(second - first);
    shapes.copy_within(second - missing..second, second);
}

/// The angle between the two halves of a split band.
struct Angle {
    /// 0 to `RIGHT_ANGLE`.
    theta: i32,
    /// How much more the first half gets than the second.
    delta: i32,
    /// The gains of the two halves.
    first: f32,
    second: f32,
    /// The second channel has the opposite sign.
    inverted: bool,
    /// Bits the angle took.
    cost: i32,
}

/// State shared by all the pieces of one band.
struct BandReader<'a, 'b> {
    range: &'a mut RangeDecoder<'b>,
    seed: &'a mut u32,
    /// Bits left in the frame.
    remaining: i32,
    band: usize,
    spread: Spread,
    resolution: i32,
    intensity: usize,
}

impl BandReader<'_, '_> {
    /// A band of two channels coded as mid and side. Returns the blocks that got
    /// energy.
    #[allow(clippy::too_many_arguments)]
    fn stereo(
        &mut self,
        x: &mut [f32],
        y: &mut [f32],
        mut bits: i32,
        blocks: usize,
        lm: usize,
        source: Option<&mut [f32]>,
        keep: &mut [f32],
        fill: u32,
    ) -> u32 {
        let size = x.len();
        if size == 1 {
            self.sign_only(x);
            self.sign_only(y);
            keep[0] = x[0];
            return 1;
        }
        let angle = self.read_angle(size, bits, blocks, lm as i32, true);
        bits -= angle.cost;
        let one = angle.theta == 0 || angle.theta == RIGHT_ANGLE;
        let found;
        if size == 2 {
            // Two bins: the side is at a right angle to the mid, so only its sign
            // is needed.
            let sign_bits = if one { 0 } else { BIT };
            self.remaining -= angle.cost + sign_bits;
            let swap = angle.theta > RIGHT_ANGLE / 2;
            let (major, minor) = if swap { (&mut *y, &mut *x) } else { (&mut *x, &mut *y) };
            let sign = if sign_bits > 0 && self.range.raw_bits(1) == 1 {
                -1.0
            } else {
                1.0
            };
            let bits = bits - sign_bits;
            found = self.mono(major, bits, blocks, lm, source, Some(keep), 1.0, fill);
            minor[0] = -sign * major[1];
            minor[1] = sign * major[0];
            for (a, b) in x.iter_mut().zip(y.iter_mut()) {
                let (mid, side) = (angle.first * *a, angle.second * *b);
                *a = mid - side;
                *b = mid + side;
            }
        } else {
            let fill = angle.fill(fill, blocks);
            let (mut mid_bits, mut side_bits) = angle.divide(bits, angle.delta);
            self.remaining -= angle.cost;
            let before = self.remaining;
            // The one with more bits goes first, and passes on what it could not
            // use.
            if mid_bits >= side_bits {
                let mid = self.mono(x, mid_bits, blocks, lm, source, Some(keep), 1.0, fill);
                let unused = mid_bits - (before - self.remaining);
                if unused > 3 * BIT && angle.theta != 0 {
                    side_bits += unused - 3 * BIT;
                }
                let above = fill >> blocks;
                let gain = angle.second;
                found = mid | self.mono(y, side_bits, blocks, lm, None, None, gain, above);
            } else {
                let above = fill >> blocks;
                let gain = angle.second;
                let side = self.mono(y, side_bits, blocks, lm, None, None, gain, above);
                let unused = side_bits - (before - self.remaining);
                if unused > 3 * BIT && angle.theta != RIGHT_ANGLE {
                    mid_bits += unused - 3 * BIT;
                }
                found = side | self.mono(x, mid_bits, blocks, lm, source, Some(keep), 1.0, fill);
            }
            join_stereo(x, y, angle.first);
        }
        if angle.inverted {
            for value in y {
                *value = -*value;
            }
        }
        found
    }

    /// A band of one bin is only a sign.
    fn sign_only(&mut self, x: &mut [f32]) {
        let mut negative = false;
        if self.remaining >= BIT {
            negative = self.range.raw_bits(1) == 1;
            self.remaining -= BIT;
        }
        x[0] = if negative { -1.0 } else { 1.0 };
    }

    /// One channel's band, or the mid or the side of a stereo one: changes its
    /// time-frequency resolution, if asked for, around reading it. `source` is
    /// what to fold from; `keep` takes the result for later bands to fold from.
    #[allow(clippy::too_many_arguments)]
    fn mono(
        &mut self,
        x: &mut [f32],
        bits: i32,
        blocks: usize,
        lm: usize,
        mut source: Option<&mut [f32]>,
        keep: Option<&mut [f32]>,
        gain: f32,
        mut fill: u32,
    ) -> u32 {
        let size = x.len();
        if size == 1 {
            self.sign_only(x);
            if let Some(keep) = keep {
                keep[0] = x[0];
            }
            return 1;
        }
        // Joining: neighbouring blocks (or bins of a long one) become one with
        // finer frequency steps. Splitting: the other way.
        let join = self.resolution.max(0) as u32;
        for level in 0..join {
            if let Some(source) = source.as_deref_mut() {
                haar(source, 1 << level);
            }
            // Pairs of blocks: either one having energy is enough.
            fill = (0..4).fold(0, |all, pair| {
                all | u32::from(fill >> (2 * pair) & 3 != 0) << pair
            });
        }
        let long = blocks == 1;
        let mut parts = blocks >> join;
        let mut part_size = (size / blocks) << join;
        let mut splits = 0;
        while part_size & 1 == 0 && self.resolution + splits < 0 {
            if let Some(source) = source.as_deref_mut() {
                haar(source, parts);
            }
            fill |= fill << parts;
            parts <<= 1;
            part_size >>= 1;
            splits += 1;
        }
        if parts > 1 {
            if let Some(source) = source.as_deref_mut() {
                separate_blocks(source, parts << join, long);
            }
        }

        let found = self.part(x, bits, parts, lm as i32, source.as_deref(), gain, fill);

        if parts > 1 {
            interleave_blocks(x, parts << join, long);
        }
        let mut found = found;
        let mut undone = parts;
        for _ in 0..splits {
            undone >>= 1;
            found |= found >> undone;
            haar(x, undone);
        }
        for level in 0..join {
            // Each block with energy gives it to the two it is split into.
            found = (0..4).fold(0, |all, block| {
                all | ((found >> block & 1) * 3) << (2 * block)
            });
            haar(x, 1 << level);
        }
        if let Some(keep) = keep {
            let scale = (size as f32).sqrt();
            for (kept, &value) in keep.iter_mut().zip(x.iter()) {
                *kept = scale * value;
            }
        }
        found & ((1 << blocks) - 1)
    }

    /// Reads one piece, or splits it in two (section 4.3.4.4) if it has more bits
    /// than pulses in 32 bits could use. `lm` is -1 for half a 2.5 ms block.
    #[allow(clippy::too_many_arguments)]
    fn part(
        &mut self,
        x: &mut [f32],
        mut bits: i32,
        blocks: usize,
        lm: i32,
        source: Option<&[f32]>,
        gain: f32,
        fill: u32,
    ) -> u32 {
        let costs = PulseCosts::new(self.band, (lm + 1) as usize);
        if lm == -1 || bits <= costs.most() + 12 || x.len() <= 2 {
            return self.leaf(x, bits, blocks, costs, source, gain, fill);
        }

        let half = x.len() / 2;
        let lm = lm - 1;
        let fill = if blocks == 1 { fill & 1 | fill << 1 } else { fill };
        let half_blocks = blocks.div_ceil(2);
        let angle = self.read_angle(half, bits, blocks, lm, false);
        bits -= angle.cost;
        let fill = angle.fill(fill, half_blocks);
        let mut delta = angle.delta;
        if blocks > 1 && angle.theta & (RIGHT_ANGLE - 1) != 0 {
            // The halves are different times. The later one's pre-echo is hidden
            // by the first, so it needs less.
            if angle.theta > RIGHT_ANGLE / 2 {
                delta -= delta >> (4 - lm);
            } else {
                delta = (delta + (((half as i32) << FRAC_BITS) >> (5 - lm))).min(0);
            }
        }
        let (mut first_bits, mut second_bits) = angle.divide(bits, delta);
        self.remaining -= angle.cost;
        let before = self.remaining;

        let (x, y) = x.split_at_mut(half);
        let (source, second_source) = match source {
            Some(source) => {
                let (first, second) = source.split_at(half);
                (Some(first), Some(second))
            }
            None => (None, None),
        };
        let (first_gain, second_gain) = (gain * angle.first, gain * angle.second);
        let second_fill = fill >> half_blocks;
        let shift = blocks >> 1;
        if first_bits >= second_bits {
            let first = self.part(x, first_bits, half_blocks, lm, source, first_gain, fill);
            let unused = first_bits - (before - self.remaining);
            if unused > 3 * BIT && angle.theta != 0 {
                second_bits += unused - 3 * BIT;
            }
            let second =
                self.part(y, second_bits, half_blocks, lm, second_source, second_gain, second_fill);
            first | second << shift
        } else {
            let second =
                self.part(y, second_bits, half_blocks, lm, second_source, second_gain, second_fill);
            let unused = second_bits - (before - self.remaining);
            if unused > 3 * BIT && angle.theta != RIGHT_ANGLE {
                first_bits += unused - 3 * BIT;
            }
            let first = self.part(x, first_bits, half_blocks, lm, source, first_gain, fill);
            first | second << shift
        }
    }

    /// A piece that is not split any more: its pulses, or if it has none, a copy
    /// of lower bands or noise.
    #[allow(clippy::too_many_arguments)]
    fn leaf(
        &mut self,
        x: &mut [f32],
        bits: i32,
        blocks: usize,
        costs: PulseCosts,
        source: Option<&[f32]>,
        gain: f32,
        fill: u32,
    ) -> u32 {
        let mut index = costs.nearest(bits);
        let mut cost = costs.cost(index);
        self.remaining -= cost;
        // Never read past the end of the frame.
        while self.remaining < 0 && index > 0 {
            self.remaining += cost;
            index -= 1;
            cost = costs.cost(index);
            self.remaining -= cost;
        }
        if index > 0 {
            return decode_shape(self.range, x, pulses(index), self.spread, blocks, gain);
        }

        let all = (1u32 << blocks) - 1;
        let fill = fill & all;
        if fill == 0 {
            x.fill(0.0);
            return 0;
        }
        let found = match source {
            Some(source) => {
                // A little noise, so that a folded band is never exactly zero.
                for (value, &from) in x.iter_mut().zip(source) {
                    let positive = next_random(self.seed) & 0x8000 != 0;
                    *value = from + if positive { 1.0 / 256.0 } else { -1.0 / 256.0 };
                }
                fill
            }
            None => {
                for value in x.iter_mut() {
                    *value = (next_random(self.seed) as i32 >> 20) as f32;
                }
                all
            }
        };
        normalise(x, gain);
        found
    }

    /// Reads the angle between two halves of `size` bins each. `blocks` is the
    /// number of blocks before the split.
    fn read_angle(
        &mut self,
        size: usize,
        bits: i32,
        blocks: usize,
        lm: i32,
        stereo: bool,
    ) -> Angle {
        let pulse_cap = LOG_WIDTH[self.band] + lm * BIT;
        let offset = (pulse_cap >> 1) - if stereo && size == 2 { 16 } else { 4 };
        let steps = if stereo && self.band >= self.intensity {
            1
        } else {
            angle_steps(size as i32, bits, offset, pulse_cap, stereo)
        };
        let tell = self.range.tell_frac();
        let mut theta = 0;
        let mut inverted = false;
        if steps != 1 {
            let index = if stereo && size > 2 {
                self.read_step_angle(steps)
            } else if blocks > 1 || stereo {
                self.range.uniform(steps + 1)
            } else {
                self.read_triangle_angle(steps)
            };
            theta = (index * RIGHT_ANGLE as u32 / steps) as i32;
        } else if stereo && bits > 2 * BIT && self.remaining > 2 * BIT {
            // Intensity stereo has no angle, but the second channel may have the
            // opposite sign.
            inverted = self.range.bit(2);
        }
        let cost = (self.range.tell_frac() - tell) as i32;

        let (first, second, delta) = match theta {
            0 => (32767, 0, -RIGHT_ANGLE),
            RIGHT_ANGLE => (0, 32767, RIGHT_ANGLE),
            _ => {
                let first = exact_cos(theta);
                let second = exact_cos(RIGHT_ANGLE - theta);
                let delta = mul_q15((size as i32 - 1) << 7, exact_log2_tan(second, first));
                (first, second, delta)
            }
        };
        Angle {
            theta,
            delta,
            first: first as f32 / 32768.0,
            second: second as f32 / 32768.0,
            inverted,
            cost,
        }
    }

    /// Stereo: angles up to 45 degrees are three times as likely as the others.
    fn read_step_angle(&mut self, steps: u32) -> u32 {
        let half = steps / 2;
        let common = 3 * (half + 1);
        let total = common + half;
        let target = self.range.cumulative(total);
        if target < common {
            let index = target / 3;
            self.range.update(3 * index, 3 * index + 3, total);
            index
        } else {
            self.range.update(target, target + 1, total);
            target - common + half + 1
        }
    }

    /// One long block: the chance falls off in a straight line from 45 degrees to
    /// both sides.
    fn read_triangle_angle(&mut self, steps: u32) -> u32 {
        let half = steps / 2;
        let total = (half + 1) * (half + 1);
        let target = self.range.cumulative(total);
        let (index, size, low);
        if target < half * (half + 1) / 2 {
            index = ((8 * target + 1).isqrt() - 1) / 2;
            size = index + 1;
            low = index * (index + 1) / 2;
        } else {
            index = (2 * (steps + 1) - (8 * (total - target - 1) + 1).isqrt()) / 2;
            size = steps + 1 - index;
            low = total - size * (size + 1) / 2;
        }
        self.range.update(low, low + size, total);
        index
    }
}

impl Angle {
    /// Leaves out the blocks of a half that gets no energy.
    fn fill(&self, fill: u32, blocks: usize) -> u32 {
        let first = (1 << blocks) - 1;
        match self.theta {
            0 => fill & first,
            RIGHT_ANGLE => fill & first << blocks,
            _ => fill,
        }
    }

    /// Divides `bits` between the halves.
    fn divide(&self, bits: i32, delta: i32) -> (i32, i32) {
        let first = ((bits - delta) / 2).min(bits).max(0);
        (first, bits - first)
    }
}

/// How finely the angle is coded: a number of steps, 1 meaning not at all.
pub(crate) fn angle_steps(size: i32, bits: i32, offset: i32, pulse_cap: i32, stereo: bool) -> u32 {
    /// 2^(i/8) in Q14.
    const POWERS: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let freedom = 2 * size - 1 - i32::from(stereo && size == 2);
    let share = ((bits + freedom * offset) / freedom)
        .min(bits - pulse_cap - 4 * BIT)
        .min(8 * BIT);
    if share < BIT / 2 {
        1
    } else {
        let steps = POWERS[(share & 7) as usize] >> (14 - (share >> FRAC_BITS));
        ((steps + 1) >> 1 << 1) as u32
    }
}

/// `a * b` in Q15, rounded, of 16-bit numbers.
pub(crate) fn mul_q15(a: i32, b: i32) -> i32 {
    (16384 + a * b) >> 15
}

/// The cosine in Q15 of an angle in `1..RIGHT_ANGLE`, the same on every machine.
pub(crate) fn exact_cos(angle: i32) -> i32 {
    let square = (4096 + angle * angle) >> 13;
    let series = mul_q15(-626, square) + 8277;
    1 + 32767 - square + mul_q15(square, mul_q15(square, series) - 7651)
}

/// Log2 of `sin / cos` in Q11, the same on every machine.
pub(crate) fn exact_log2_tan(sin: i32, cos: i32) -> i32 {
    let length = |x: i32| bit_length(x as u32) as i32;
    let (sin_length, cos_length) = (length(sin), length(cos));
    let fraction = |x: i32, length: i32| {
        let x = x << (15 - length);
        mul_q15(x, mul_q15(x, -2597) + 7932)
    };
    (sin_length - cos_length) * (1 << 11) + fraction(sin, sin_length) - fraction(cos, cos_length)
}

/// From mid (scaled by `mid_gain`) and side to left and right, each with a norm
/// of 1.
fn join_stereo(x: &mut [f32], y: &mut [f32], mid_gain: f32) {
    let mut cross = 0.0;
    let mut side = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        cross += a * b;
        side += b * b;
    }
    cross *= mid_gain;
    let both = mid_gain * mid_gain + side;
    let (left, right) = (both - 2.0 * cross, both + 2.0 * cross);
    if left < 6e-4 || right < 6e-4 {
        y.copy_from_slice(x);
        return;
    }
    let (left_gain, right_gain) = (1.0 / left.sqrt(), 1.0 / right.sqrt());
    for (a, b) in x.iter_mut().zip(y.iter_mut()) {
        let (mid, side) = (mid_gain * *a, *b);
        *a = left_gain * (mid - side);
        *b = right_gain * (mid + side);
    }
}

/// One step of a Haar transform on `stride` interleaved blocks: every two
/// neighbouring bins of a block become their sum and difference. It undoes itself.
#[inline(always)]
pub(crate) fn haar(x: &mut [f32], stride: usize) {
    // With a constant number of blocks the loops become vector instructions.
    match stride {
        1 => haar_of(x, 1),
        2 => haar_of(x, 2),
        4 => haar_of(x, 4),
        8 => haar_of(x, 8),
        _ => haar_of(x, stride),
    }
}

#[inline(always)]
fn haar_of(x: &mut [f32], stride: usize) {
    use std::f32::consts::FRAC_1_SQRT_2;
    for pair in x.chunks_exact_mut(2 * stride) {
        let (low, high) = pair.split_at_mut(stride);
        for (a, b) in low.iter_mut().zip(high) {
            let (first, second) = (FRAC_1_SQRT_2 * *a, FRAC_1_SQRT_2 * *b);
            *a = first + second;
            *b = first - second;
        }
    }
}

/// The order of blocks that came from splitting one long block, for 2, 4, 8 and
/// 16 of them: neighbours in frequency end up next to each other.
fn block_order(blocks: usize, long: bool) -> impl Fn(usize) -> usize {
    static ORDER: [u8; 30] = [
        1, 0, //
        3, 0, 2, 1, //
        7, 0, 4, 3, 6, 1, 5, 2, //
        15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
    ];
    move |block| {
        if long {
            usize::from(ORDER[blocks - 2 + block])
        } else {
            block
        }
    }
}

/// From bins of all blocks taken in turn to one block after the other.
pub(crate) fn separate_blocks(x: &mut [f32], blocks: usize, long: bool) {
    let mut copy = [0.0f32; MAX_BAND];
    let copy = &mut copy[..x.len()];
    copy.copy_from_slice(x);
    let size = x.len() / blocks;
    let order = block_order(blocks, long);
    for block in 0..blocks {
        let place = order(block) * size;
        let from = copy[block..].iter().step_by(blocks);
        for (value, &source) in x[place..place + size].iter_mut().zip(from) {
            *value = source;
        }
    }
}

/// The reverse of `separate_blocks`.
fn interleave_blocks(x: &mut [f32], blocks: usize, long: bool) {
    let mut copy = [0.0f32; MAX_BAND];
    let copy = &mut copy[..x.len()];
    copy.copy_from_slice(x);
    let size = x.len() / blocks;
    let order = block_order(blocks, long);
    for block in 0..blocks {
        let place = order(block) * size;
        let to = x[block..].iter_mut().step_by(blocks);
        for (value, &source) in to.zip(&copy[place..place + size]) {
            *value = source;
        }
    }
}

/// Section 4.3.5: gives a block of a transient frame that got no pulses in a band
/// some noise, about as loud as the band was in the two frames before.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_collapsed(
    shape: Shape,
    allocation: &Allocation,
    masks: &CollapseMasks,
    energies: &Energies,
    last: &Energies,
    before_last: &Energies,
    mut seed: u32,
    spectra: &mut [[f32; MAX_FRAME]; 2],
) {
    let blocks = 1 << shape.lm;
    for band in shape.start..shape.end {
        let width = BAND_EDGES[band + 1] - BAND_EDGES[band];
        let size = width << shape.lm;
        let depth = (1 + allocation.shape[band]) / size as i32;
        let limit = 0.5 * (-0.125 * depth as f32).exp2();
        for channel in 0..shape.channels {
            let mask = masks[band][channel];
            let loudest = |history: &Energies| {
                if shape.channels == 1 {
                    history[0][band].max(history[1][band])
                } else {
                    history[channel][band]
                }
            };
            let before = loudest(last).min(loudest(before_last));
            let drop = (energies[channel][band] - before).max(0.0);
            let mut level = 2.0 * (-drop).exp2();
            if shape.lm == 3 {
                level *= std::f32::consts::SQRT_2;
            }
            let level = level.min(limit) / (size as f32).sqrt();
            let start = BAND_EDGES[band] << shape.lm;
            let x = &mut spectra[channel][start..start + size];
            let mut changed = false;
            for block in 0..blocks {
                if mask >> block & 1 != 0 {
                    continue;
                }
                for value in x[block..].iter_mut().step_by(blocks) {
                    let positive = next_random(&mut seed) & 0x8000 != 0;
                    *value = if positive { level } else { -level };
                }
                changed = true;
            }
            if changed {
                normalise(x, 1.0);
            }
        }
    }
}
