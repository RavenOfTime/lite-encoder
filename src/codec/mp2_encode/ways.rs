//! What a subband can be coded with: how fine the levels are, the scale factors,
//! and what noise that leaves.

use std::sync::OnceLock;

use super::listen::Audibility;
use super::{PARTS, SLOTS};
use crate::avx2::Kernel;
use crate::codec::sound_coding::cost::audible;

/// Samples that share a scale factor.
pub const PART: usize = SLOTS / PARTS;
/// The smallest scale factor.
const LAST_FACTOR: usize = 62;

/// Table B.1: `2^(1 - i/3)`.
pub fn factors() -> &'static [f32; LAST_FACTOR + 1] {
    static FACTORS: OnceLock<[f32; LAST_FACTOR + 1]> = OnceLock::new();
    FACTORS.get_or_init(|| std::array::from_fn(|i| (1.0 - i as f64 / 3.0).exp2() as f32))
}

/// The smallest scale factor that is not below `size`.
fn above(size: f32) -> usize {
    factors().partition_point(|&factor| factor >= size).saturating_sub(1)
}

/// One way to code a subband.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Way {
    /// Its audible noise.
    pub cost: f32,
    /// What it takes, but for its place in the bit allocation.
    pub bits: u32,
    /// Its number in the row of the allocation table, and the levels that stands
    /// for. 0 is nothing at all.
    pub code: u8,
    pub steps: u32,
    /// Which parts share their scale factors.
    pub sharing: u8,
    pub factors: [u8; PARTS],
}

impl Way {
    /// Sending nothing.
    const NOTHING: Self = Self { cost: 0.0, bits: 0, code: 0, steps: 0, sharing: 0, factors: [0; PARTS] };
}

/// The bits of all samples of a subband with so many levels.
pub fn sample_bits(steps: u32) -> u32 {
    let triplets = SLOTS as u32 / 3;
    match steps {
        3 => 5 * triplets,
        5 => 7 * triplets,
        9 => 10 * triplets,
        _ => (32 - steps.leading_zeros()) * SLOTS as u32,
    }
}

/// The number of the level that is nearest to a sample.
#[inline(always)]
pub fn level(sample: f32, factor: f32, steps: u32) -> u32 {
    let most = (steps - 1) as f32;
    // The levels lie evenly around 0, two apart over `steps`.
    let place = (sample / factor * steps as f32 + most) * 0.5 + 0.5;
    place.clamp(0.0, most + 0.5) as u32
}

/// How many scale factors are tried for a part: from two above the one that covers
/// all samples to five below it.
const TRIES: usize = 8;
const LARGER: usize = 2;
/// With so many levels noise is nearly the same everywhere, and the smallest scale
/// factor that covers all samples is the best.
const EVEN: u32 = 31;

/// The nearest whole number, for numbers that are not negative and below some
/// millions: where a float has no bits left for fractions.
#[inline(always)]
fn whole(number: f32) -> f32 {
    const LARGE: f32 = (1 << 23) as f32;
    (number + LARGE) - LARGE
}

/// The squares of what the samples of a part are off with these levels, for each of
/// the scale factors from `first` on.
#[inline(always)]
fn errors(samples: &[f32; PART], steps: u32, first: usize) -> [f32; TRIES] {
    let tried: [f32; TRIES] = std::array::from_fn(|i| factors()[(first + i).min(LAST_FACTOR)]);
    let half = steps as f32 * 0.5;
    let last = (steps - 1) as f32 * 0.5;
    let to = tried.map(|factor| half / factor);
    let back = tried.map(|factor| factor / half);
    let mut sums = [0.0; TRIES];
    for sample in samples {
        let sample = sample.abs();
        for i in 0..TRIES {
            // All numbers of levels are odd, so that 0 is one of them, and
            // rounding is the same on both sides.
            let level = whole(sample * to[i]).min(last);
            let off = sample - level * back[i];
            sums[i] += off * off;
        }
    }
    sums
}

/// Finds the ways to code a subband that are worth it: each one takes more bits than
/// the one before it, and less noise for a bit than that one did.
pub struct Find<'a> {
    pub samples: &'a [f32; SLOTS],
    pub audibility: &'a [f32; PARTS],
    /// How many partitions of the ear the subband spans.
    pub partitions: f32,
    /// The numbers of levels there are.
    pub row: &'a [u32],
    /// Room for all ways.
    pub all: &'a mut Vec<Way>,
    pub out: &'a mut Vec<Way>,
}

/// The groups of parts that can share a scale factor: from one to before the other.
const GROUPS: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)];
/// Which of them each code for sharing (`scfsi`) means, and how many there are.
const SHARES: [(&[usize], u32); 4] = [(&[0, 1, 2], 3), (&[3, 2], 2), (&[5], 1), (&[0, 4], 2)];

impl Kernel for Find<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { samples, audibility, partitions, row, all, out } = self;
        let parts: &[[f32; PART]; PARTS] = samples.as_chunks().0.try_into().expect("three times twelve");
        let weights = audibility.map(|audible| audible / SLOTS as f32);
        let mut covering = [0; PARTS];
        let mut silent = 0.0;
        for i in 0..PARTS {
            let largest = parts[i].iter().fold(0.0, |most: f32, sample| most.max(sample.abs()));
            covering[i] = above(largest);
            silent += weights[i] * parts[i].iter().map(|sample| sample * sample).sum::<f32>();
        }
        all.clear();
        all.push(Way { cost: audible(silent, partitions), ..Way::NOTHING });
        for (code, &steps) in row.iter().enumerate().skip(1) {
            // The best factor and its weighted error for each group.
            let mut best = [(0.0f32, 0u8); GROUPS.len()];
            let mut own = [[0.0f32; TRIES]; PARTS];
            for (group, &(from, to)) in GROUPS.iter().enumerate() {
                let cover = *covering[from..to].iter().min().expect("no group is empty");
                if steps >= EVEN {
                    let factor = factors()[cover] / steps as f32;
                    let weight: f32 = weights[from..to].iter().sum();
                    best[group] = (weight * factor * factor * (PART as f32 / 3.0), cover as u8);
                    continue;
                }
                let first = cover.saturating_sub(LARGER);
                let mut sums = [0.0; TRIES];
                for part in from..to {
                    let errors = if to - from > 1 && covering[part] == cover {
                        own[part]
                    } else {
                        errors(&parts[part], steps, first)
                    };
                    if to - from == 1 {
                        own[part] = errors;
                    }
                    for i in 0..TRIES {
                        sums[i] += weights[part] * errors[i];
                    }
                }
                let mut least = 0;
                for i in 1..TRIES {
                    if sums[i] < sums[least] {
                        least = i;
                    }
                }
                best[group] = (sums[least], (first + least).min(LAST_FACTOR) as u8);
            }
            for (sharing, (groups, count)) in SHARES.iter().enumerate() {
                let mut noise = 0.0;
                let mut chosen = [0; PARTS];
                for &group in *groups {
                    noise += best[group].0;
                    chosen[GROUPS[group].0..GROUPS[group].1].fill(best[group].1);
                }
                all.push(Way {
                    cost: audible(noise, partitions),
                    bits: sample_bits(steps) + 2 + 6 * count,
                    code: code as u8,
                    steps,
                    sharing: sharing as u8,
                    factors: chosen,
                });
            }
        }
        keep_the_best(all, out);
    }
}

/// Leaves out what costs more than something between two others.
#[inline(always)]
fn keep_the_best(all: &mut [Way], out: &mut Vec<Way>) {
    all.sort_unstable_by(|a, b| a.bits.cmp(&b.bits).then(a.cost.total_cmp(&b.cost)));
    out.clear();
    for &way in all.iter() {
        if out.last().is_some_and(|last| way.cost >= last.cost) {
            continue;
        }
        while let [.., before, last] = out[..] {
            let gain = |a: &Way, b: &Way| (a.cost - b.cost) / (b.bits - a.bits) as f32;
            if gain(&before, &last) > gain(&last, &way) {
                break;
            }
            out.pop();
        }
        out.push(way);
    }
}

/// Two channels of a subband that are sent as one.
pub struct Pair<'a> {
    pub samples: [&'a [f32; SLOTS]; 2],
    pub audibility: [&'a [f32; PARTS]; 2],
}

impl Pair<'_> {
    #[inline(always)]
    fn part(&self, channel: usize, part: usize) -> &[f32; PART] {
        &self.samples[channel].as_chunks::<PART>().0[part]
    }

    /// What to send for both channels with these scale factors: the samples that
    /// come nearest to both, for a factor of 1.
    #[inline(always)]
    pub fn joined(&self, part: usize, factors: [f32; 2]) -> [f32; PART] {
        let weights: [f32; 2] = std::array::from_fn(|i| self.audibility[i][part] * factors[i]);
        let all = 1.0 / (weights[0] * factors[0] + weights[1] * factors[1]);
        let (left, right) = (self.part(0, part), self.part(1, part));
        std::array::from_fn(|i| (weights[0] * left[i] + weights[1] * right[i]) * all)
    }

    /// How large the common sound of a part is in each channel: the direction in
    /// which the pair moves the most.
    #[inline(always)]
    fn sizes(&self, part: usize) -> [f32; 2] {
        let (left, right) = (self.part(0, part), self.part(1, part));
        let weights = self.audibility.map(|audibility| audibility[part].sqrt());
        let mut sums = [0.0f32; 3];
        for (l, r) in left.iter().zip(right) {
            let (l, r) = (l * weights[0], r * weights[1]);
            sums[0] += l * l;
            sums[1] += r * r;
            sums[2] += l * r;
        }
        let (cosine, sine) = if sums[2] > 0.0 {
            // Half the angle whose tangent is twice the last over the difference of
            // the others.
            let (across, along) = (2.0 * sums[2], sums[0] - sums[1]);
            let cosine = along / (across * across + along * along).sqrt();
            ((0.5 * (1.0 + cosine)).max(0.0).sqrt(), (0.5 * (1.0 - cosine)).max(0.0).sqrt())
        } else if sums[0] > sums[1] {
            // Factors have no sign, so one of them is left out.
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        let most = left.iter().zip(right).fold(0.0f32, |most, (l, r)| {
            most.max((l * weights[0] * cosine + r * weights[1] * sine).abs())
        });
        [most * cosine / weights[0], most * sine / weights[1]]
    }

    /// The weighted squares of what both channels are off.
    #[inline(always)]
    fn error(&self, part: usize, factors: [f32; 2], joined: &[f32; PART], steps: u32) -> f32 {
        let half = steps as f32 * 0.5;
        let last = (steps - 1) as f32 * 0.5;
        let mut sent = *joined;
        if steps < EVEN {
            for sample in &mut sent {
                let level = whole(sample.abs() * half).min(last);
                *sample = (level / half).copysign(*sample);
            }
        }
        let mut sum = 0.0;
        for (channel, factor) in factors.into_iter().enumerate() {
            let mut off = 0.0;
            for (sample, sent) in self.part(channel, part).iter().zip(&sent) {
                let error = sample - sent * factor;
                off += error * error;
            }
            sum += off * self.audibility[channel][part];
        }
        sum
    }
}

/// Finds the ways to send two channels as one that are worth it.
pub struct FindJoint<'a> {
    pub pair: Pair<'a>,
    pub partitions: f32,
    pub row: &'a [u32],
    pub all: &'a mut Vec<Way>,
    pub out: &'a mut Vec<Way>,
    /// The scale factors of the second channel for each of them.
    pub seconds: &'a mut Vec<[u8; PARTS]>,
}

impl Kernel for FindJoint<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { pair, partitions, row, all, out, seconds } = self;
        let partitions = 2.0 * partitions;
        let mut silent = 0.0;
        for part in 0..PARTS {
            for channel in 0..2 {
                let energy: f32 = pair.part(channel, part).iter().map(|sample| sample * sample).sum();
                silent += energy * pair.audibility[channel][part];
            }
        }
        all.clear();
        all.push(Way { cost: audible(silent / SLOTS as f32, partitions), ..Way::NOTHING });
        let sizes: [[f32; 2]; PARTS] = std::array::from_fn(|part| pair.sizes(part));
        let shared: [f32; 2] = std::array::from_fn(|i| sizes.iter().fold(0.0f32, |most, size| most.max(size[i])));
        // By whether all parts share their factors.
        let places = [false, true]
            .map(|is_shared| sizes.map(|size| if is_shared { shared } else { size }.map(above)));
        for (is_shared, places) in places.iter().enumerate() {
            let sizes = places.map(|places| places.map(|place| factors()[place]));
            let joined: [[f32; PART]; PARTS] = std::array::from_fn(|part| pair.joined(part, sizes[part]));
            // What is off even with the finest levels, and how much more it is with one
            // that is as large as the factor.
            let mut least = 0.0;
            let mut more = 0.0;
            for part in 0..PARTS {
                least += pair.error(part, sizes[part], &joined[part], EVEN);
                for (factor, audibility) in sizes[part].iter().zip(pair.audibility) {
                    more += factor * factor * audibility[part] * (PART as f32 / 3.0);
                }
            }
            for (code, &steps) in row.iter().enumerate().skip(1) {
                let noise = if steps < EVEN {
                    (0..PARTS).map(|part| pair.error(part, sizes[part], &joined[part], steps)).sum()
                } else {
                    least + more / (steps as f32 * steps as f32)
                };
                all.push(Way {
                    cost: audible(noise / SLOTS as f32, partitions),
                    bits: sample_bits(steps) + 2 * [2 + 18, 2 + 6][is_shared],
                    code: code as u8,
                    steps,
                    sharing: [0, 2][is_shared],
                    factors: places.map(|places| places[0] as u8),
                });
            }
        }
        keep_the_best(all, out);
        seconds.clear();
        seconds.extend(out.iter().map(|way| places[usize::from(way.sharing == 2)].map(|places| places[1] as u8)));
    }
}

/// The audibility of one subband in both channels.
pub fn of_both(audibility: &[Audibility], subband: usize) -> [&[f32; PARTS]; 2] {
    [&audibility[0][subband], &audibility[1][subband]]
}
