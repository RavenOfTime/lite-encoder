//! Edit lists that play parts of a track in another order, several times, or not at
//! all, as programs leave them that cut without writing the film anew.
//!
//! Packets get the times that they have on the timeline of the film, and a part that
//! is played twice is there twice. A part of the pictures often starts between key
//! pictures. Then the packets from the key picture on are there as well, with the time
//! of the last picture before the part: a picture that isn't later than another one is
//! not shown.

use crate::Error;

use super::{ticks_to_ns, Sample};

/// More packets than this don't come from cutting a film.
const MOST: usize = 1 << 22;

/// A part of the track that is played in one go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Part {
    /// When it starts in the film, in nanoseconds.
    pub(super) start: i128,
    /// Where it starts in the track and where it ends, in ticks. The end is
    /// [`i64::MAX`] for one that goes on to the end of the track.
    pub(super) from: i64,
    pub(super) to: i64,
    /// One picture stands still for all of the part.
    pub(super) is_still: bool,
}

/// A sample on the timeline of the film.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Placed {
    pub(super) sample: usize,
    /// In nanoseconds, and before 0 for sound that is there to be decoded only.
    pub(super) time: i128,
    /// What it is sorted by among those of other tracks.
    pub(super) key: i128,
}

/// The entries of an edit list as parts: how many ticks of the film each lasts, where it
/// starts in the track or -1 for nothing at all, and whether it moves. `film` and `track`
/// are how many ticks a second has.
pub(super) fn parts(entries: &[(u64, i64, bool)], film: u64, track: u64) -> Result<Vec<Part>, Error> {
    let mut parts = Vec::new();
    let mut now = 0_i128;
    for (n, &(length, from, moves)) in entries.iter().enumerate() {
        let start = ticks_to_ns(now, film)?;
        now += i128::from(length);
        let is_last = n + 1 == entries.len();
        if from < 0 || length == 0 && !is_last {
            continue;
        }
        let ticks = (u128::from(length) * u128::from(track)).div_ceil(u128::from(film));
        let to = from.saturating_add(i64::try_from(ticks).unwrap_or(i64::MAX));
        // Without a length it goes on to the end.
        let to = if length == 0 { i64::MAX } else { to };
        parts.push(Part { start, from, to, is_still: !moves });
    }
    Ok(parts)
}

/// Where the samples of a track of pictures are in the film, in the order in which they
/// have to be decoded.
pub(super) fn pictures(samples: &[Sample], timescale: u64, parts: &[Part]) -> Result<Vec<Placed>, Error> {
    let times: Vec<i64> = samples.iter().map(shown).collect();
    let mut out = Out::new(samples, parts)?;
    // The time of the last picture that is seen.
    let mut last = None;
    for part in parts {
        // The one that is there when it starts may have come a while before.
        let first = times.iter().copied().filter(|&time| time <= part.from).max();
        let first = first.or(times.iter().copied().min()).unwrap_or(0);
        let is_seen = |time: i64| time == first || !part.is_still && time > first && time < part.to;
        let Some(start) = times.iter().position(|&time| is_seen(time)) else {
            continue;
        };
        let end = times.iter().rposition(|&time| is_seen(time)).unwrap_or(start);
        let key = samples[..=start].iter().rposition(|sample| sample.keyframe).unwrap_or(0);
        let mut latest = last;
        for (n, &shown) in times.iter().enumerate().take(end + 1).skip(key) {
            let apart = ticks_to_ns(i128::from(shown) - i128::from(part.from), timescale)?;
            if is_seen(shown) {
                let time = part.start + apart.max(0);
                latest = latest.max(Some(time));
                out.add(n, time)?;
            } else if shown > first {
                // Behind the end, and only there for others.
                out.add(n, latest.unwrap_or(part.start))?;
            } else {
                // Before the start. If no part comes before this one, it has its own
                // time, and is hidden because the film says when the first one is seen.
                out.add(n, last.unwrap_or(part.start + apart))?;
            }
        }
        last = latest;
    }
    Ok(out.placed)
}

/// The same for sound, whose packets are not cut in the middle: each is in the part that
/// has more than half of it. Only at the start and the end of the film they are there if
/// any of it is, and one more at the start for the decoder.
pub(super) fn sound(
    samples: &[Sample],
    end: u64,
    timescale: u64,
    parts: &[Part],
) -> Result<Vec<Placed>, Error> {
    let start = |n: usize| samples.get(n).map_or(end, |sample| sample.decode);
    let mut out = Out::new(samples, parts)?;
    for (n, part) in parts.iter().enumerate() {
        let from = u64::try_from(part.from).unwrap_or(0);
        let to = u64::try_from(part.to).unwrap_or(0);
        let middle = |at: usize| start(at).midpoint(start(at + 1));
        let (is_first, is_last) = (n == 0, n + 1 == parts.len());
        let range = 0..samples.len();
        let first = if is_first {
            let first = range.clone().position(|at| start(at + 1) > from);
            first.map(|first| first.saturating_sub(1))
        } else {
            range.clone().position(|at| middle(at) >= from)
        };
        let last = range.rev().find(|&at| if is_last { start(at) < to } else { middle(at) < to });
        let (Some(first), Some(last)) = (first, last) else { continue };
        for at in first..=last {
            let apart = i128::from(start(at)) - i128::from(part.from);
            let time = part.start + ticks_to_ns(apart, timescale)?;
            out.add(at, if is_first { time } else { time.max(0) })?;
        }
    }
    Ok(out.placed)
}

/// When a sample is shown, in ticks.
fn shown(sample: &Sample) -> i64 {
    i64::try_from(sample.decode).unwrap_or(i64::MAX).saturating_add(sample.composition)
}

struct Out {
    placed: Vec<Placed>,
}

impl Out {
    fn new(samples: &[Sample], parts: &[Part]) -> Result<Out, Error> {
        // Every part has to look for its samples.
        if samples.len().saturating_mul(parts.len()) > 1 << 28 {
            return Err(Error::Demux("the edit list has too many parts".into()));
        }
        Ok(Out { placed: Vec::new() })
    }

    fn add(&mut self, sample: usize, time: i128) -> Result<(), Error> {
        if self.placed.len() >= MOST {
            return Err(Error::Demux("the edit list plays parts of the film over and over".into()));
        }
        // Packets stay in the order in which they are decoded.
        let key = self.placed.last().map_or(time, |last| last.key.max(time));
        self.placed.push(Placed { sample, time, key });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(decode: u64, composition: i64, keyframe: bool) -> Sample {
        Sample { offset: 0, size: 1, decode, composition, keyframe }
    }

    /// The numbers of the samples with their times in milliseconds.
    fn told(placed: &[Placed]) -> Vec<(usize, i128)> {
        assert!(placed.is_sorted_by_key(|placed| placed.key));
        placed.iter().map(|placed| (placed.sample, placed.time.div_euclid(1_000_000))).collect()
    }

    #[test]
    fn a_part_that_starts_between_key_pictures() {
        // Each lasts 10 ms, and every fourth is a key picture.
        let samples: Vec<Sample> = (0..8).map(|n| sample(n * 10, 0, n % 4 == 0)).collect();
        let entries = [(20, 0, true), (30, 50, true), (10, -1, true), (20, 20, true)];
        let parts = parts(&entries, 1000, 1000).unwrap();
        assert_eq!(parts.iter().map(|part| part.start / 1_000_000).collect::<Vec<_>>(), [0, 20, 60]);
        let placed = pictures(&samples, 1000, &parts).unwrap();
        // Number 4, and later 0 and 1, have the time of the picture before.
        let expected =
            [(0, 0), (1, 10), (4, 10), (5, 20), (6, 30), (7, 40), (0, 40), (1, 40), (2, 60), (3, 70)];
        assert_eq!(told(&placed), expected);
    }

    #[test]
    fn pictures_that_are_decoded_in_another_order() {
        // I P B B, shown as I B B P.
        let samples = [sample(0, 10, true), sample(10, 30, false), sample(20, 0, false), sample(30, 0, false)];
        // The first three pictures, which need the fourth, and then the last one twice as long.
        let parts = parts(&[(30, 10, true), (20, 40, false)], 1000, 1000).unwrap();
        let placed = pictures(&samples, 1000, &parts).unwrap();
        assert_eq!(told(&placed), [(0, 0), (1, 0), (2, 10), (3, 20), (0, 20), (1, 30)]);
    }

    #[test]
    fn packets_of_sound_belong_to_one_part() {
        let samples: Vec<Sample> = (0..6).map(|n| sample(n * 10, 0, true)).collect();
        let parts = parts(&[(14, 13, true), (10, 34, true), (6, 0, true)], 1000, 1000).unwrap();
        let placed = sound(&samples, 60, 1000, &parts).unwrap();
        assert_eq!(told(&placed), [(0, -13), (1, -3), (2, 7), (3, 10), (0, 24)]);
    }

    #[test]
    fn numbers_without_sense() {
        let far = i64::MAX;
        let parts = parts(&[(u64::MAX, far, true), (0, 5, true), (0, 1, false)], 1, u64::MAX).unwrap();
        assert_eq!(parts.len(), 2);
        let samples = [sample(u64::MAX, i64::MIN, true), sample(0, far, false)];
        assert!(pictures(&samples, 1, &parts).is_ok());
        assert!(sound(&samples, 0, 1, &parts).is_ok());
        assert!(pictures(&[], 1, &parts).unwrap().is_empty());
        assert!(sound(&[], 0, 1, &parts).unwrap().is_empty());
    }
}
