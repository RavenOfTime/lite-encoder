//! Writing the shapes of all bands (RFC 6716, section 4.3.4): the mirror image of
//! the decoder's `bands`, which says why each step is as it is.
//!
//! The integer steps are those of the RFC's `celt/bands.c`; every one of them
//! decides how many bits come next.

use super::pvq::encode_shape;
use super::range::RangeEncoder;
use crate::codec::opus::celt::allocation::{pulses, PulseCosts};
use crate::codec::opus::celt::bands::{
    angle_steps, exact_cos, exact_log2_tan, haar, mul_q15, separate_blocks, Settings, RIGHT_ANGLE,
};
use crate::codec::opus::celt::pvq::Spread;
use crate::codec::opus::celt::tables::{BAND_EDGES, LOG_WIDTH};
use crate::codec::opus::celt::{Shape, BANDS, BIT, MAX_FRAME};
use crate::codec::opus::range::FRAC_BITS;

/// Writes the shapes of all bands of `spectra`, one per channel, which are used
/// up. Every band has a norm of 1; `norms` has what they were.
pub(super) fn write_shapes(
    range: &mut RangeEncoder,
    settings: &Settings,
    norms: &[[f32; BANDS]; 2],
    spectra: &mut [[f32; MAX_FRAME]; 2],
) {
    let Shape { start, end, lm, channels } = settings.shape;
    let allocation = settings.allocation;
    let blocks = settings.blocks;
    let [left, right] = spectra;
    let mut balance = allocation.balance;
    let mut writer = BandWriter {
        range,
        remaining: 0,
        band: start,
        spread: settings.spread,
        resolution: 0,
        intensity: allocation.intensity,
        weights: [1.0; 2],
    };
    for band in start..end {
        let bins = BAND_EDGES[band] << lm..BAND_EDGES[band + 1] << lm;
        let tell = writer.range.tell_frac();
        if band != start {
            balance -= tell;
        }
        writer.remaining = settings.total_bits - tell - 1;
        let bits = if band < allocation.coded_end {
            let share = balance / (allocation.coded_end - band).min(3) as i32;
            (allocation.shape[band] + share)
                .min(writer.remaining + 1)
                .clamp(0, 16383)
        } else {
            0
        };
        writer.band = band;
        writer.resolution = settings.resolution[band];
        writer.weights = [norms[0][band], norms[1][band]];
        let x = &mut left[bins.clone()];
        if channels == 1 {
            writer.mono(x, bits, blocks, lm);
        } else {
            let y = &mut right[bins];
            if allocation.dual_stereo && band < allocation.intensity {
                writer.mono(x, bits / 2, blocks, lm);
                writer.mono(y, bits / 2, blocks, lm);
            } else {
                writer.stereo(x, y, bits, blocks, lm);
            }
        }
        balance += allocation.shape[band] + tell;
    }
}

/// The angle between two halves, as the decoder will have it.
struct Angle {
    theta: i32,
    delta: i32,
    cost: i32,
}

impl Angle {
    fn divide(&self, bits: i32, delta: i32) -> (i32, i32) {
        let first = ((bits - delta) / 2).min(bits).max(0);
        (first, bits - first)
    }
}

struct BandWriter<'a> {
    range: &'a mut RangeEncoder,
    /// Bits left in the frame, in 1/8.
    remaining: i32,
    band: usize,
    spread: Spread,
    resolution: i32,
    intensity: usize,
    /// How loud the band is in each channel.
    weights: [f32; 2],
}

impl BandWriter<'_> {
    fn stereo(&mut self, x: &mut [f32], y: &mut [f32], mut bits: i32, blocks: usize, lm: usize) {
        let size = x.len();
        if size == 1 {
            self.sign_only(x);
            self.sign_only(y);
            return;
        }
        let angle = self.write_stereo_angle(x, y, bits, lm as i32);
        bits -= angle.cost;
        if size == 2 {
            let one = angle.theta == 0 || angle.theta == RIGHT_ANGLE;
            let sign_bits = if one { 0 } else { BIT };
            self.remaining -= angle.cost + sign_bits;
            let swap = angle.theta > RIGHT_ANGLE / 2;
            let (major, minor) = if swap { (y, x) } else { (x, y) };
            if sign_bits > 0 {
                let negative = major[0] * minor[1] < major[1] * minor[0];
                self.range.raw_bits(u32::from(negative), 1);
            }
            self.mono(major, bits - sign_bits, blocks, lm);
            return;
        }
        let (mut mid_bits, mut side_bits) = angle.divide(bits, angle.delta);
        self.remaining -= angle.cost;
        let before = self.remaining;
        if mid_bits >= side_bits {
            self.mono(x, mid_bits, blocks, lm);
            let unused = mid_bits - (before - self.remaining);
            if unused > 3 * BIT && angle.theta != 0 {
                side_bits += unused - 3 * BIT;
            }
            self.mono(y, side_bits, blocks, lm);
        } else {
            self.mono(y, side_bits, blocks, lm);
            let unused = side_bits - (before - self.remaining);
            if unused > 3 * BIT && angle.theta != RIGHT_ANGLE {
                mid_bits += unused - 3 * BIT;
            }
            self.mono(x, mid_bits, blocks, lm);
        }
    }

    fn sign_only(&mut self, x: &[f32]) {
        if self.remaining >= BIT {
            self.range.raw_bits(u32::from(x[0] < 0.0), 1);
            self.remaining -= BIT;
        }
    }

    /// Changes the band's time-frequency resolution, if asked for, and writes it.
    fn mono(&mut self, x: &mut [f32], bits: i32, blocks: usize, lm: usize) {
        let size = x.len();
        if size == 1 {
            self.sign_only(x);
            return;
        }
        let join = self.resolution.max(0) as u32;
        let parts = change_resolution(x, blocks, 0, self.resolution);
        if parts > 1 {
            separate_blocks(x, parts << join, blocks == 1);
        }
        self.part(x, bits, parts, lm as i32);
    }

    fn part(&mut self, x: &mut [f32], mut bits: i32, blocks: usize, lm: i32) {
        let costs = PulseCosts::new(self.band, (lm + 1) as usize);
        if lm == -1 || bits <= costs.most() + 12 || x.len() <= 2 {
            self.leaf(x, bits, blocks, costs);
            return;
        }
        let half = x.len() / 2;
        let lm = lm - 1;
        let (x, y) = x.split_at_mut(half);
        let half_blocks = blocks.div_ceil(2);
        let angle = self.write_half_angle(x, y, bits, blocks, lm);
        bits -= angle.cost;
        let mut delta = angle.delta;
        if blocks > 1 && angle.theta & (RIGHT_ANGLE - 1) != 0 {
            if angle.theta > RIGHT_ANGLE / 2 {
                delta -= delta >> (4 - lm);
            } else {
                delta = (delta + (((half as i32) << FRAC_BITS) >> (5 - lm))).min(0);
            }
        }
        let (mut first_bits, mut second_bits) = angle.divide(bits, delta);
        self.remaining -= angle.cost;
        let before = self.remaining;
        if first_bits >= second_bits {
            self.part(x, first_bits, half_blocks, lm);
            let unused = first_bits - (before - self.remaining);
            if unused > 3 * BIT && angle.theta != 0 {
                second_bits += unused - 3 * BIT;
            }
            self.part(y, second_bits, half_blocks, lm);
        } else {
            self.part(y, second_bits, half_blocks, lm);
            let unused = second_bits - (before - self.remaining);
            if unused > 3 * BIT && angle.theta != RIGHT_ANGLE {
                first_bits += unused - 3 * BIT;
            }
            self.part(x, first_bits, half_blocks, lm);
        }
    }

    fn leaf(&mut self, x: &mut [f32], bits: i32, blocks: usize, costs: PulseCosts) {
        let mut index = costs.nearest(bits);
        let mut cost = costs.cost(index);
        self.remaining -= cost;
        while self.remaining < 0 && index > 0 {
            self.remaining += cost;
            index -= 1;
            cost = costs.cost(index);
            self.remaining -= cost;
        }
        if index > 0 {
            encode_shape(self.range, x, pulses(index), self.spread, blocks);
        }
    }

    /// The steps the angle has: 1 means that it is not sent.
    fn steps(&self, size: usize, bits: i32, lm: i32, stereo: bool) -> u32 {
        let pulse_cap = LOG_WIDTH[self.band] + lm * BIT;
        let offset = (pulse_cap >> 1) - if stereo && size == 2 { 16 } else { 4 };
        if stereo && self.band >= self.intensity {
            1
        } else {
            angle_steps(size as i32, bits, offset, pulse_cap, stereo)
        }
    }

    /// Writes how the energy divides between two halves of a band.
    fn write_half_angle(
        &mut self,
        x: &[f32],
        y: &[f32],
        bits: i32,
        blocks: usize,
        lm: i32,
    ) -> Angle {
        let steps = self.steps(x.len(), bits, lm, false);
        let tell = self.range.tell_frac();
        let mut theta = 0;
        if steps != 1 {
            let wanted = fraction_of_right_angle(square_sum(y), square_sum(x));
            let index = (wanted * steps as f32).round() as u32;
            if blocks > 1 {
                self.range.uniform(index, steps + 1);
            } else {
                self.write_triangle_angle(index, steps);
            }
            theta = (index * RIGHT_ANGLE as u32 / steps) as i32;
        }
        angle(theta, x.len(), self.range.tell_frac() - tell)
    }

    /// Writes the angle between mid and side, and turns left and right into them.
    fn write_stereo_angle(&mut self, x: &mut [f32], y: &mut [f32], bits: i32, lm: i32) -> Angle {
        let size = x.len();
        let steps = self.steps(size, bits, lm, true);
        let tell = self.range.tell_frac();
        // Both have a norm of 1, so their product gives mid's and side's energy.
        let product: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        let mut index = 0;
        if steps != 1 {
            let wanted = fraction_of_right_angle(1.0 - product, 1.0 + product);
            index = (wanted * steps as f32).round() as u32;
            if size > 2 {
                self.write_step_angle(index, steps);
            } else {
                self.range.uniform(index, steps + 1);
            }
        } else if bits > 2 * BIT && self.remaining > 2 * BIT {
            let inverted = product < 0.0;
            self.range.bit(inverted, 2);
            if inverted {
                for value in y.iter_mut() {
                    *value = -*value;
                }
            }
        }
        if index == 0 {
            // Both channels get this shape: the louder one has more say.
            let [left, right] = self.weights;
            for (a, &b) in x.iter_mut().zip(y.iter()) {
                *a = left * *a + right * b;
            }
        } else {
            for (a, b) in x.iter_mut().zip(y.iter_mut()) {
                (*a, *b) = (*a + *b, *b - *a);
            }
        }
        let theta = (index * RIGHT_ANGLE as u32 / steps) as i32;
        angle(theta, size, self.range.tell_frac() - tell)
    }

    /// Stereo: angles up to 45 degrees are three times as likely as the others.
    fn write_step_angle(&mut self, index: u32, steps: u32) {
        let half = steps / 2;
        let common = 3 * (half + 1);
        let total = common + half;
        if index <= half {
            self.range.encode(3 * index, 3 * index + 3, total);
        } else {
            let low = index - half - 1 + common;
            self.range.encode(low, low + 1, total);
        }
    }

    /// One long block: the chance falls off in a straight line from 45 degrees to
    /// both sides.
    fn write_triangle_angle(&mut self, index: u32, steps: u32) {
        let half = steps / 2;
        let total = (half + 1) * (half + 1);
        let (low, size) = if index <= half {
            (index * (index + 1) / 2, index + 1)
        } else {
            let size = steps + 1 - index;
            (total - size * (size + 1) / 2, size)
        };
        self.range.encode(low, low + size, total);
    }
}

/// Turns the bins of a band with the resolution `from` into those with the
/// resolution `to`, which is further away from 0 on the same side, as the decoder
/// will turn them back. Returns how many blocks they are in then.
#[inline(always)]
pub(super) fn change_resolution(x: &mut [f32], blocks: usize, from: i32, to: i32) -> usize {
    for level in from.max(0)..to.max(0) {
        haar(x, 1 << level);
    }
    let mut parts = blocks >> to.max(0);
    for split in 0..-to {
        // Blocks with an odd number of bins stay as they are.
        if !x.len().is_multiple_of(2 * parts) {
            break;
        }
        if split >= -from {
            haar(x, parts);
        }
        parts *= 2;
    }
    parts
}

fn angle(theta: i32, size: usize, cost: i32) -> Angle {
    let delta = match theta {
        0 => -RIGHT_ANGLE,
        RIGHT_ANGLE => RIGHT_ANGLE,
        _ => {
            let (first, second) = (exact_cos(theta), exact_cos(RIGHT_ANGLE - theta));
            mul_q15((size as i32 - 1) << 7, exact_log2_tan(second, first))
        }
    };
    Angle { theta, delta, cost }
}

/// The angle whose tangent is the square root of `opposite / adjacent`, from 0 to
/// 1 for 90 degrees.
fn fraction_of_right_angle(opposite: f32, adjacent: f32) -> f32 {
    let angle = opposite.max(0.0).sqrt().atan2(adjacent.max(0.0).sqrt());
    (angle * std::f32::consts::FRAC_2_PI).clamp(0.0, 1.0)
}

fn square_sum(x: &[f32]) -> f32 {
    let (groups, rest) = x.as_chunks::<8>();
    let mut sums = [0.0f32; 8];
    for group in groups {
        for (sum, value) in sums.iter_mut().zip(group) {
            *sum += value * value;
        }
    }
    sums.iter().sum::<f32>() + rest.iter().map(|value| value * value).sum::<f32>()
}
