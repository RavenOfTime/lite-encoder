//! From lossless frames to samples: what the segments have is put together,
//! the core is added, and mixing is undone (clauses 8.5 and 8.6).

use super::channels::{clip, Damage};
use super::joining::join;
use super::lossless::{factor, inverse_scale, Band, Frame, FrameHeader, Mixing, Set};
use super::prediction::{undo_adaptive, undo_fixed, undo_pair};
use super::segments::{Codings, Out, HISTORY};
use super::speakers::Mask;
use super::substream::LosslessSync;

/// The most bytes that wait for their frames. A frame has at most 24 bits for
/// each sample, and few streams come near to that.
const WAITING: usize = 1 << 22;

/// Lossless sound of one frame.
pub(super) struct Sound {
    /// The channels with the bits of their speakers, in units of 2^-23.
    pub(super) planes: Vec<(u32, Vec<i32>)>,
    pub(super) sample_rate: u32,
}

/// The numbers of a band.
#[derive(Default)]
struct Numbers {
    /// By channel, all of the frame.
    high: Vec<Vec<i32>>,
    /// The low bits, if they are apart.
    low: Vec<Vec<i32>>,
    history: Vec<[i32; HISTORY]>,
}

/// Lossless decoding over many frames.
#[derive(Default)]
pub(super) struct Master {
    /// Data whose frame did not end yet, or did not start: a frame can be
    /// spread over packets before its own.
    buffer: Vec<u8>,
    /// Whether `buffer` starts with a frame.
    is_synced: bool,
    /// How many packets to wait before the first frame is taken out.
    delay: u32,
    stream: u8,
    codings: Codings,
}

impl Master {
    /// Forgets all data, as after a jump to another place.
    pub(super) fn forget(&mut self) {
        self.buffer.clear();
        self.is_synced = false;
        self.delay = 0;
    }

    /// Takes the lossless part of a packet, and gives the next frame. `None` if
    /// the stream starts and no frame is there yet.
    pub(super) fn take(
        &mut self,
        data: &[u8],
        sync: Option<LosslessSync>,
        stream: u8,
    ) -> Result<Option<Vec<u8>>, Damage> {
        if stream != self.stream {
            self.forget();
            self.stream = stream;
        }
        if self.is_synced {
            self.buffer.extend(data);
        } else {
            // Without one this is the middle of a frame.
            let Some(sync) = sync else { return Ok(None) };
            self.delay = sync.delay;
            self.buffer.clear();
            self.buffer.extend(data.get(sync.offset..).ok_or("lossless sound starts nowhere")?);
            self.is_synced = true;
        }
        if self.delay > 0 {
            self.delay -= 1;
            return Ok(None);
        }
        let length = FrameHeader::read(&self.buffer).map(|header| header.length);
        let length = length.filter(|&length| length <= self.buffer.len());
        let Some(length) = length.filter(|_| self.buffer.len() <= WAITING) else {
            self.forget();
            return Err("the header of a lossless frame is damaged");
        };
        Ok(Some(self.buffer.drain(..length).collect()))
    }

    /// Decodes a frame whose headers have been read from `data`. `core` is the
    /// sound below it, with the same rate.
    pub(super) fn read(
        &mut self,
        data: &[u8],
        frame: &Frame,
        core: &[(u32, Vec<i32>)],
    ) -> Result<Sound, Damage> {
        let of_core = |speaker| {
            let find = |wanted| core.iter().find(|(speaker, _)| *speaker == wanted);
            find(speaker).or_else(|| find(core_speaker(speaker))).map(|(_, plane)| plane)
        };
        let fixed_low_bits = frame.header.fixed_low_bits();
        let mut sets = Vec::new();
        for (index, set) in frame.sets.iter().enumerate() {
            let mut bands = if set.is_replaced { Vec::new() } else { self.read_set(data, frame, index)? };
            for (band, (details, numbers)) in set.bands.iter().zip(&mut bands).enumerate() {
                numbers.high = undo_predictions(set, details, &mut numbers.high);
                for (channel, plane) in numbers.high.iter_mut().enumerate() {
                    let shift = low_shift(details, channel, fixed_low_bits);
                    if band == 0 && set.is_difference(channel) {
                        let speaker = set.speaker(channel).ok_or("a lossless channel has no speaker")?;
                        let core = of_core(speaker).ok_or("a lossless channel has no core")?;
                        if core.len() != plane.len() {
                            return Err("the core has another length than the lossless sound");
                        }
                        // It is as coarse as the numbers without their low bits.
                        add_core(plane, core, core_scale(&frame.sets, index, channel)?, 24 - set.bits + shift);
                    }
                    if shift > 0 {
                        plane.iter_mut().for_each(|sample| *sample = sample.wrapping_shl(shift));
                    }
                    if let Some(low) = numbers.low.get(channel) {
                        for (sample, low) in plane.iter_mut().zip(low) {
                            *sample = sample.wrapping_add(low << details.missing_bits[channel]);
                        }
                    }
                }
            }
            sets.push(bands);
        }
        // The sets in front of each one are what it was mixed into.
        for index in 1..sets.len() {
            let Some(mixing) = undone(&frame.sets[index]) else { continue };
            let (before, rest) = sets.split_at_mut(index);
            for (band, from) in rest[0].iter().enumerate() {
                if !frame.sets[index].bands[band].is_mixed {
                    continue;
                }
                let targets = before.iter_mut().zip(&frame.sets).filter(|(_, set)| set.is_hierarchical);
                let targets = targets.flat_map(|(bands, set)| {
                    let planes = bands.get_mut(band).map(|numbers| (&mut numbers.high, &mut numbers.history));
                    let mut planes = planes.into_iter().flat_map(|(high, history)| high.iter_mut().zip(history));
                    (0..set.channels).map(move |_| planes.next())
                });
                for (place, (target, codes)) in targets.zip(&mixing.codes).enumerate() {
                    let Some((target, history)) = target else { continue };
                    for (channel, (plane, before)) in from.high.iter().zip(&from.history).enumerate() {
                        let part = part(&frame.sets, index, channel, codes, place)?;
                        if part == 0 {
                            continue;
                        }
                        let all = target.iter_mut().chain(history.iter_mut());
                        for (out, &sample) in all.zip(plane.iter().chain(before)) {
                            *out = out.wrapping_sub(times(sample, part, 15));
                        }
                    }
                }
            }
        }
        let mut sound = Sound { planes: Vec::new(), sample_rate: frame.sets[0].sample_rate };
        for (set, bands) in frame.sets.iter().zip(sets) {
            let mut bands = bands.into_iter();
            let Some(low) = bands.next() else { continue };
            let mut planes = low.high;
            if let Some(high) = bands.next() {
                let highs = high.high.into_iter().zip(&high.history);
                planes = planes.into_iter().zip(highs).map(|(low, (high, history))| join(low, high, history)).collect();
            }
            for (channel, mut plane) in planes.into_iter().enumerate() {
                let speaker = set.speaker(channel).unwrap_or(1 + channel as u32);
                plane.iter_mut().for_each(|sample| *sample <<= 24 - set.bits);
                sound.planes.push((speaker, plane));
            }
        }
        Ok(sound)
    }

    /// Reads all bands of a set.
    fn read_set(&mut self, data: &[u8], frame: &Frame, index: usize) -> Result<Vec<Numbers>, Damage> {
        let set = &frame.sets[index];
        let samples = set.segment * frame.header.segments;
        let mut all = Vec::new();
        for (band, details) in set.bands.iter().enumerate() {
            let empty = || vec![vec![0; samples]; set.channels];
            let mut numbers = Numbers {
                high: empty(),
                low: if details.low_size > 0 { empty() } else { Vec::new() },
                history: vec![[0; HISTORY]; set.channels],
            };
            for segment in 0..frame.header.segments {
                let place = frame.places[band][segment][index].clone();
                let mut out = Out {
                    high: &mut numbers.high,
                    low: &mut numbers.low,
                    history: &mut numbers.history,
                };
                let checksums = frame.header.checksums;
                self.codings.read_segment(&data[place], set, band, segment, checksums, &mut out)?;
            }
            all.push(numbers);
        }
        Ok(all)
    }
}

/// Adds a channel of the core, times a scale in units of 2^-16, in units of 2 to
/// the `shift` times its own. What the scale makes too loud for 24 bits is cut
/// off, which the standard does not say.
fn add_core(plane: &mut [i32], core: &[i32], scale: i32, shift: u32) {
    for (out, &core) in plane.iter_mut().zip(core) {
        let core = times(core, scale, 16);
        let core = (i64::from(core) + (1 << shift >> 1)) >> shift;
        *out = out.wrapping_add(clip(core));
    }
}

/// The product of numbers of which one has `bits` bits behind the point.
fn times(a: i32, b: i32, bits: u32) -> i32 {
    ((i64::from(a) * i64::from(b) + (1 << (bits - 1))) >> bits) as i32
}

/// How a set was mixed into those before, if that has to be undone.
fn undone(set: &Set) -> Option<&Mixing> {
    set.mixing.as_ref().filter(|mixing| mixing.is_done && !set.is_primary)
}

/// The number of a channel among those that later sets are mixed into.
fn place(sets: &[Set], index: usize, channel: usize) -> usize {
    let before = sets[..index].iter().filter(|set| set.is_hierarchical);
    before.map(|set| set.channels).sum::<usize>() + channel
}

/// The code of the scale that the channel at a place has in a set that was
/// mixed into it.
fn scale_code(mixing: &Mixing, place: usize) -> Result<u16, Damage> {
    let code = mixing.codes.get(place).and_then(|codes| codes.first());
    code.copied().ok_or("a channel has no scale for mixing")
}

/// What the core of a channel has to be multiplied with, in units of 2^-16:
/// one over the scales that it had when later sets were mixed into it. The
/// lossless numbers belong to channels that were not made less loud.
fn core_scale(sets: &[Set], index: usize, channel: usize) -> Result<i32, Damage> {
    let place = place(sets, index, channel);
    let mut later = sets[index + 1..].iter().filter_map(undone);
    later.try_fold(1 << 16, |all, mixing| Ok(times(all, inverse_scale(scale_code(mixing, place)?)?, 16)))
}

/// How much of a channel of the set at `index` is in the lossless numbers of
/// the one at `place`, in units of 2^-15.
fn part(
    sets: &[Set],
    index: usize,
    channel: usize,
    codes: &[u16],
    place: usize,
) -> Result<i32, Damage> {
    // What is halfway between two numbers is rounded away from zero here, but
    // up further down, as in the streams that other decoders were tried with.
    let own = factor(codes[1 + channel])?;
    let mut part = times(own.abs(), inverse_scale(codes[0])?, 16) * own.signum();
    if part == 0 {
        return Ok(0);
    }
    // Later sets had been mixed in before this one was. That made both less
    // loud, and the numbers of both are as if it had not. The standard does not
    // say so; this is how the samples of a file with three sets come out right,
    // to the last bit only if both factors are rounded in this order.
    let from = self::place(sets, index, channel);
    for mixing in sets[index + 1..].iter().filter_map(undone) {
        part = times(part, inverse_scale(scale_code(mixing, place)?)?, 16);
        part = times(part, factor(scale_code(mixing, from)?)?.abs(), 15);
    }
    Ok(part)
}

/// Undoes the predictions of a band, over time and from channel to channel, and
/// gives the channels in the order of the set.
fn undo_predictions(set: &Set, band: &Band, numbers: &mut Vec<Vec<i32>>) -> Vec<Vec<i32>> {
    let mut all = std::mem::take(numbers);
    for (channel, samples) in all.iter_mut().enumerate() {
        if band.reflections[channel].is_empty() {
            undo_fixed(samples, band.fixed[channel]);
        } else {
            undo_adaptive(samples, &band.reflections[channel]);
        }
    }
    let Some(order) = &band.order else { return all };
    for (pair, &factor) in all.as_chunks_mut::<2>().0.iter_mut().zip(&band.pairs) {
        let [first, second] = pair;
        if factor != 0 {
            undo_pair(first, second, factor);
        }
    }
    let mut sorted = vec![Vec::new(); set.channels];
    for (samples, &place) in all.into_iter().zip(order) {
        sorted[place] = samples;
    }
    sorted
}

/// How far the numbers of a channel have to be shifted to make room for the low
/// bits that are apart from them, or were left out.
fn low_shift(band: &Band, channel: usize, fixed_low_bits: u32) -> u32 {
    let (bits, missing) = (band.low_bits[channel], band.missing_bits[channel]);
    match fixed_low_bits {
        0 if missing > 0 && bits > 0 => bits - 1 + missing,
        0 => bits + missing,
        fixed => fixed,
    }
}

/// The core's name for a speaker at the side, if the core does not know of
/// such ones.
pub(super) fn core_speaker(speaker: u32) -> u32 {
    match speaker {
        9 => Mask::LEFT_SURROUND,
        10 => Mask::RIGHT_SURROUND,
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::super::made::{frame, Plan};
    use super::super::random::Random;
    use super::*;

    #[test]
    fn frames_can_be_spread_over_packets() {
        let random = &mut Random::new(1);
        let plan = Plan { kilohertz: 48, bits: 16, sets: 1, has_core: false, level: 3 };
        let frames: Vec<Vec<u8>> = (0..6).map(|_| frame(random, plan, 512)).collect();
        // Each packet has the end of the frame before, and the first half of its
        // own.
        let mut master = Master::default();
        let mut found = Vec::new();
        let mut end = &[0xff; 100][..];
        for (index, frame) in frames.iter().enumerate() {
            let (first, second) = frame.split_at(frame.len() / 2);
            let data = &[end, first].concat();
            end = second;
            let sync = (index == 0).then_some(LosslessSync { delay: 1, offset: 100 });
            found.extend(master.take(data, sync, 0).unwrap());
        }
        assert_eq!(found.len(), 5);
        assert!(found[..] == frames[..5]);

        // After a jump it waits for a packet that says where a frame starts.
        master.forget();
        assert!(master.take(&frames[0], None, 0).unwrap().is_none());
        let sync = Some(LosslessSync { delay: 0, offset: 0 });
        assert!(master.take(&frames[0], sync, 0).unwrap().unwrap() == frames[0]);
        // Another stream has nothing to do with this one.
        assert!(master.take(&frames[1], None, 1).unwrap().is_none());
    }
}
