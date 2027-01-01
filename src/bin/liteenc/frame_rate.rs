//! A track's frame rate as a fraction, from what its parameter sets state and
//! from its packets' times.

use std::ops::Range;
use std::time::Duration;

use lite_encoder::media::PixelAspect;

use crate::args::DEFAULT_FRAME_RATE;

/// The highest frame rate believed when only the parameter sets state one.
/// Some encoders write the clock of an uneven source there instead.
const MAX_STATED_RATE: f64 = 300.0;

/// How far a rate can be from a usual one and still mean it. 30 and 29.97
/// are twenty times further apart.
const RATE_SLACK: f64 = 5e-5;

/// The highest rate that is made out of uneven times.
const MAX_FIXED_RATE: f64 = 240.0;

/// How far such a rate can be from a usual one: times in whole milliseconds
/// don't show it better.
const FIXED_SLACK: f64 = 0.01;

/// The times of a track's packets, for its average frame rate.
#[derive(Default)]
pub struct Times {
    count: u64,
    /// The earliest and the latest.
    span: Option<(Duration, Duration)>,
    /// All of them, in the order they came in.
    all: Vec<Duration>,
}

impl Times {
    pub fn add(&mut self, time: Duration) {
        let (first, last) = self.span.unwrap_or((time, time));
        self.span = Some((first.min(time), last.max(time)));
        self.count += 1;
        self.all.push(time);
    }

    /// Frames per second for a file in which pictures only have a place every
    /// so often. That is the average rate, unless the pictures come so unevenly
    /// that many would then be late: in that case it is the rate of those that
    /// follow each other closely.
    pub fn fixed_rate(&self, stated: Option<(u32, u32)>) -> (u32, u32) {
        let average = self.frame_rate(stated);
        let times = self.sorted();
        if is_even(&times, average, 0.75) {
            return average;
        }
        close_rate(&times, stated).unwrap_or(average)
    }

    /// For a file that has no times at all: the rate at which the pictures have to
    /// come, if they don't come at an even one by themselves. Some are then shown
    /// twice, or not at all, so that the others come in time.
    pub fn rate_to_fill(&self, stated: Option<(u32, u32)>) -> Option<(u32, u32)> {
        let times = self.sorted();
        // One that is missing in the middle moves the others by half a picture.
        if times.len() < 3 || is_even(&times, self.frame_rate(stated), 0.25) {
            return None;
        }
        // The usual one will do unless too many would come at the same time.
        let usual = rate_of_gaps(&times, stated, |gaps| {
            let middle = gaps[gaps.len() / 2];
            middle * 0.5..middle * 1.9
        });
        let fits = |&(frames, units): &(u32, u32)| {
            let rate = f64::from(frames) / f64::from(units);
            let place = |time: Duration| ((time - times[0]).as_secs_f64() * rate).round() as u64;
            let lost = times.windows(2).filter(|pair| place(pair[0]) == place(pair[1])).count();
            lost * 100 <= times.len()
        };
        usual.filter(fits).or_else(|| close_rate(&times, stated))
    }

    fn sorted(&self) -> Vec<Duration> {
        let mut times = self.all.clone();
        times.sort_unstable();
        times
    }

    /// Frames per second as a fraction. `stated` is what the parameter sets
    /// say, and wins where the times agree with it.
    pub fn frame_rate(&self, stated: Option<(u32, u32)>) -> (u32, u32) {
        let seconds = self
            .span
            .map_or(0.0, |(first, last)| (last - first).as_secs_f64());
        if self.count < 2 || seconds <= 0.0 {
            return stated_rate(stated);
        }
        // `n` packets span `n - 1` frames.
        let average = (self.count - 1) as f64 / seconds;
        // Matroska rounds each time to a millisecond, so a short file fits
        // more than one usual rate.
        let slack = RATE_SLACK + 0.001 / seconds;
        if let Some((frames, units)) = stated {
            if is_near(average, f64::from(frames) / f64::from(units), slack) {
                return stated_rate(stated);
            }
        }
        usual_rate(average, slack)
            .or_else(|| self.rate_between_pauses(stated))
            .or_else(|| thousandths(average))
            .unwrap_or_else(|| stated_rate(stated))
    }

    /// The rate of a film whose pictures come evenly but for a few pauses, and maybe
    /// some that share their time with another one because they aren't shown.
    fn rate_between_pauses(&self, stated: Option<(u32, u32)>) -> Option<(u32, u32)> {
        let mut times = self.sorted();
        times.dedup();
        let mut gaps: Vec<f64> = times.windows(2).map(|t| (t[1] - t[0]).as_secs_f64()).collect();
        gaps.sort_unstable_by(f64::total_cmp);
        let middle = *gaps.get(gaps.len() / 2)?;
        // Matroska's times are whole milliseconds.
        let is_usual = |gap: &&f64| (**gap - middle).abs() <= 0.001 + middle * 0.01;
        let even = gaps.iter().filter(is_usual).count();
        let has_pause = gaps.last().is_some_and(|&gap| gap > middle * 1.5) || times.len() < self.all.len();
        if !has_pause || gaps.len() < 10 || even * 10 < gaps.len() * 9 {
            return None;
        }
        rate_of_gaps(&times, stated, |_| middle * 0.5..middle * 1.5)
    }
}

/// Whether each of these times is less than `slack` pictures away from its place at
/// this rate.
fn is_even(times: &[Duration], (frames, units): (u32, u32), slack: f64) -> bool {
    let each = f64::from(units) / f64::from(frames);
    times.iter().enumerate().all(|(place, &time)| {
        ((time - times[0]).as_secs_f64() - place as f64 * each).abs() < each * slack
    })
}

/// The rate of those pictures that follow each other closely.
fn close_rate(times: &[Duration], stated: Option<(u32, u32)>) -> Option<(u32, u32)> {
    rate_of_gaps(times, stated, |gaps| {
        // A few may be shorter by mistake.
        let short = gaps[gaps.len() / 20].max(1.0 / MAX_FIXED_RATE);
        0.0..short * 1.5
    })
}

/// The rate at which the pictures would come if all the gaps between them were as
/// those that `choose` takes. It gets all of them, the shortest first.
fn rate_of_gaps(
    times: &[Duration],
    stated: Option<(u32, u32)>,
    choose: impl Fn(&[f64]) -> Range<f64>,
) -> Option<(u32, u32)> {
    let mut gaps: Vec<f64> = times.windows(2).map(|t| (t[1] - t[0]).as_secs_f64()).collect();
    gaps.retain(|gap| *gap > 0.0);
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_unstable_by(f64::total_cmp);
    let chosen = choose(&gaps);
    gaps.retain(|gap| chosen.contains(gap));
    let rate = (gaps.len() as f64 / gaps.iter().sum::<f64>()).min(MAX_FIXED_RATE);
    if let Some((frames, units)) = stated {
        if is_near(rate, f64::from(frames) / f64::from(units), FIXED_SLACK) {
            return Some(stated_rate(stated));
        }
    }
    usual_rate(rate, FIXED_SLACK).or_else(|| thousandths(rate))
}

fn is_near(rate: f64, other: f64, slack: f64) -> bool {
    (rate - other).abs() <= other * slack
}

/// The rate the parameter sets state, or the default when they state none
/// that can be one.
pub fn stated_rate(stated: Option<(u32, u32)>) -> (u32, u32) {
    let Some((frames, units)) = stated else {
        return (DEFAULT_FRAME_RATE, 1);
    };
    let rate = f64::from(frames) / f64::from(units);
    if !(1.0..=MAX_STATED_RATE).contains(&rate.round()) {
        return (DEFAULT_FRAME_RATE, 1);
    }
    usual_rate(rate, RATE_SLACK)
        .or_else(|| reduced(frames, units))
        .or_else(|| thousandths(rate))
        .unwrap_or((DEFAULT_FRAME_RATE, 1))
}

/// The whole rate or the 1000/1001 rate (such as 29.97) closest to `rate`,
/// when one is within `slack` of it.
fn usual_rate(rate: f64, slack: f64) -> Option<(u32, u32)> {
    /// Whole rates that have a common 1000/1001 form.
    const SLOWED: [u32; 5] = [24, 30, 48, 60, 120];

    let whole = (rate.round() as u32).max(1);
    let slowed = SLOWED.iter().map(|&fps| (fps * 1000, 1001));
    std::iter::once((whole, 1))
        .chain(slowed)
        .map(|(frames, units)| (f64::from(frames) / f64::from(units), (frames, units)))
        .filter(|&(usual, _)| is_near(rate, usual, slack))
        .min_by(|(a, _), (b, _)| (rate - a).abs().total_cmp(&(rate - b).abs()))
        .map(|(_, fraction)| fraction)
}

/// `rate` as a fraction, to a thousandth of a frame per second.
fn thousandths(rate: f64) -> Option<(u32, u32)> {
    reduced((rate * 1000.0).round() as u32, 1000)
}

/// The fraction in lowest terms, or `None` when it is 0 or a reader that
/// takes signed 32-bit numbers could not hold it.
fn reduced(frames: u32, units: u32) -> Option<(u32, u32)> {
    let fraction = PixelAspect::new(u64::from(frames), u64::from(units))?;
    let (frames, units) = (fraction.width(), fraction.height());
    (frames <= i32::MAX as u32 && units <= i32::MAX as u32).then_some((frames, units))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at_seconds(all: impl IntoIterator<Item = f64>) -> Times {
        let mut times = Times::default();
        for time in all {
            times.add(Duration::from_secs_f64((time * 1000.0).round() / 1000.0));
        }
        times
    }

    #[test]
    fn a_pause_does_not_change_the_rate() {
        let paused = |n: &i32| !(90..120).contains(n);
        let film = at_seconds((0..300).filter(paused).map(|n| f64::from(n) * 1.001 / 30.0));
        assert_eq!(film.frame_rate(None), (30000, 1001));
        // Some that aren't shown have the time of another one.
        let hidden = at_seconds((0..100).map(|n| f64::from(n.max(9)) / 25.0));
        assert_eq!(hidden.frame_rate(None), (25, 1));
        // These really come at no even rate.
        let uneven = at_seconds((0..100).map(|n| f64::from(n * n) / 1000.0));
        assert_eq!(uneven.frame_rate(None), uneven.frame_rate(Some((25, 1))));
        assert_ne!(uneven.frame_rate(None), (25, 1));
    }

    #[test]
    fn a_fixed_rate_has_a_place_for_uneven_pictures() {
        let even = at_seconds((0..300).map(|n| f64::from(n) * 1.001 / 30.0));
        assert_eq!(even.fixed_rate(None), (30000, 1001));
        // A second is missing, or most pictures are.
        let gap = at_seconds((0..300).filter(|n| !(90..120).contains(n)).map(|n| f64::from(n) / 25.0));
        assert_eq!(gap.fixed_rate(None), (25, 1));
        let still = at_seconds((0..600).filter(|n| n % 100 < 20).map(|n| f64::from(n) / 60.0));
        assert_eq!(still.fixed_rate(None), (60, 1));
        assert_eq!(still.fixed_rate(Some((60000, 1001))), (60000, 1001));
        // Nothing to go by.
        assert_eq!(at_seconds([]).fixed_rate(None), (DEFAULT_FRAME_RATE, 1));
        assert_eq!(at_seconds([0.0, 0.0, 0.0]).fixed_rate(None), (DEFAULT_FRAME_RATE, 1));
    }

    #[test]
    fn what_is_missing_is_filled_in_where_there_are_no_times() {
        let even = at_seconds((0..300).map(|n| f64::from(n) * 1.001 / 30.0));
        assert_eq!(even.rate_to_fill(None), None);
        // A constant rate that is nobody's has nothing to fill in.
        assert_eq!(at_seconds((0..5000).map(|n| f64::from(n) / 29.8)).rate_to_fill(None), None);
        for missing in [1, 2, 150, 298] {
            let gap = at_seconds((0..300).filter(|n| *n != missing).map(|n| f64::from(n) / 25.0));
            assert_eq!(gap.rate_to_fill(None), Some((25, 1)), "without {missing}");
        }
        // A telephone takes them when it can.
        let shaken = (0..900).map(|n| (f64::from(n) + f64::from(n * 7 % 11) / 25.0) / 30.0);
        assert_eq!(at_seconds(shaken).rate_to_fill(None), Some((30, 1)));
        // A third of it has twice as many pictures, and none of them are lost.
        let mixed = (0..900).filter(|n| (300..600).contains(n) || n % 2 == 0);
        assert_eq!(at_seconds(mixed.map(|n| f64::from(n) / 50.0)).rate_to_fill(None), Some((50, 1)));
        assert_eq!(at_seconds([0.0, 4.0]).rate_to_fill(None), None);
        assert_eq!(at_seconds([]).rate_to_fill(None), None);
    }

    /// `count` packets at `frames / units` a second from `start_ms`, each
    /// time rounded down to `rounding` nanoseconds.
    fn times(count: u64, (frames, units): (u64, u64), start_ms: u64, rounding: u64) -> Times {
        let mut times = Times::default();
        for i in 0..count {
            let ns = i * units * 1_000_000_000 / frames;
            let ns = ns / rounding * rounding;
            times.add(Duration::from_millis(start_ms) + Duration::from_nanos(ns));
        }
        times
    }

    #[test]
    fn exact_times_give_the_usual_rates() {
        for rate in [
            (25, 1),
            (30, 1),
            (24_000, 1001),
            (30_000, 1001),
            (60_000, 1001),
            (15, 1),
            (50, 1),
        ] {
            let wide = (u64::from(rate.0), u64::from(rate.1));
            // Two seconds, not starting at zero, in 90 kHz ticks.
            let count = 2 * wide.0 / wide.1 + 1;
            assert_eq!(times(count, wide, 1480, 11_111).frame_rate(None), rate);
        }
    }

    #[test]
    fn a_short_matroska_file_takes_the_stated_rate_its_times_allow() {
        // Ten pictures at 29.97, to the millisecond, look the same at 30.
        let short = times(10, (30_000, 1001), 0, 1_000_000);
        assert_eq!(short.frame_rate(Some((30_000, 1001))), (30_000, 1001));
        assert_eq!(short.frame_rate(None), (30, 1));
        // A stated rate the times contradict loses.
        assert_eq!(short.frame_rate(Some((60, 1))), (30, 1));
        let long = times(300, (30_000, 1001), 0, 1_000_000);
        assert_eq!(long.frame_rate(Some((30, 1))), (30_000, 1001));
    }

    #[test]
    fn the_order_of_the_times_does_not_matter() {
        let mut times = Times::default();
        for ms in [0, 160, 80, 40, 120] {
            times.add(Duration::from_millis(ms));
        }
        assert_eq!(times.frame_rate(None), (25, 1));
    }

    #[test]
    fn uneven_times_give_their_average() {
        let mut times = Times::default();
        for ms in [0, 40, 80, 400, 440, 700, 1000] {
            times.add(Duration::from_millis(ms));
        }
        assert_eq!(times.frame_rate(Some((25, 1))), (6, 1));
        times.add(Duration::from_millis(1130));
        // 7 frames in 1.13 seconds are 6.195.
        assert_eq!(times.frame_rate(None), (1239, 200));
    }

    #[test]
    fn times_that_give_no_rate_fall_back_to_the_stated_one_and_then_25() {
        assert_eq!(Times::default().frame_rate(None), (25, 1));
        assert_eq!(times(1, (30, 1), 0, 1).frame_rate(Some((50, 1))), (50, 1));
        let mut same = Times::default();
        same.add(Duration::from_secs(1));
        same.add(Duration::from_secs(1));
        assert_eq!(same.frame_rate(None), (25, 1));
        // A damaged file's times: too slow and too fast for a fraction.
        let mut slow = Times::default();
        slow.add(Duration::ZERO);
        slow.add(Duration::from_secs(u64::MAX / 1_000_000_000));
        assert_eq!(slow.frame_rate(None), (25, 1));
        let mut fast = Times::default();
        fast.add(Duration::ZERO);
        fast.add(Duration::from_nanos(1));
        fast.add(Duration::from_nanos(1));
        let (frames, units) = fast.frame_rate(None);
        assert!(frames > 0 && units > 0 && frames <= i32::MAX as u32);
    }

    #[test]
    fn stated_rates_are_tidied() {
        assert_eq!(stated_rate(None), (25, 1));
        assert_eq!(stated_rate(Some((50, 2))), (25, 1));
        assert_eq!(stated_rate(Some((2997, 100))), (30_000, 1001));
        assert_eq!(stated_rate(Some((23_976, 1000))), (24_000, 1001));
        assert_eq!(stated_rate(Some((60_000, 1001))), (60_000, 1001));
        assert_eq!(stated_rate(Some((25, 2))), (25, 2));
        // The clock of an uneven source, not a rate.
        assert_eq!(stated_rate(Some((2_000_000, 2))), (25, 1));
        assert_eq!(stated_rate(Some((1, 90_000))), (25, 1));
    }
}
