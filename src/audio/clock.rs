//! Placing packets of sound by counting their samples.
//!
//! A container's times are too coarse for sound: Matroska's are whole
//! milliseconds, which is 48 samples at 48 kHz. So only the first packet's
//! time is taken as it is, and from there the samples are counted. A packet
//! whose time is far from the count is another matter: there sound is
//! missing, or there twice.

use std::time::Duration;

use super::frames_to_time;

/// How far a packet's time may be from the sample count before it counts as
/// a jump. Anything less is the container's rounding, or a file whose clock
/// runs a little fast or slow.
pub const MAX_JITTER: Duration = Duration::from_millis(20);

/// Where a packet goes, seen from the end of the sound before it. The
/// amounts are in samples per channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// Right behind it.
    Next,
    /// This much later: sound is missing.
    Gap(u64),
    /// This much earlier: the packet starts with sound that was there before.
    Overlap(u64),
}

/// Counts the samples of one track from the time of its first packet.
#[derive(Debug, Clone)]
pub struct SampleClock {
    rate: u32,
    start: Duration,
    count: u64,
}

impl SampleClock {
    /// For a track at `rate`, which must not be 0, whose first packet starts
    /// at `start`.
    pub fn new(rate: u32, start: Duration) -> Self {
        SampleClock {
            rate: rate.max(1),
            start,
            count: 0,
        }
    }

    /// Samples per channel counted so far.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// The time of a sample, by its number.
    pub fn time(&self, sample: u64) -> Duration {
        self.start.saturating_add(frames_to_time(sample, self.rate))
    }

    /// The number of the sample nearest to `time`, negative before the first.
    pub fn sample_at(&self, time: Duration) -> i64 {
        let samples = |time: Duration| {
            let nanos = time.as_nanos() * u128::from(self.rate);
            i64::try_from((nanos + 500_000_000) / 1_000_000_000).unwrap_or(i64::MAX)
        };
        match time.checked_sub(self.start) {
            Some(after) => samples(after),
            None => -samples(self.start - time),
        }
    }

    /// Where a packet that starts at `time` goes.
    pub fn step(&self, time: Duration) -> Step {
        let count = i64::try_from(self.count).unwrap_or(i64::MAX);
        let ahead = self.sample_at(time).saturating_sub(count);
        let distance = ahead.unsigned_abs();
        if frames_to_time(distance, self.rate) <= MAX_JITTER {
            Step::Next
        } else if ahead > 0 {
            Step::Gap(distance)
        } else {
            Step::Overlap(distance)
        }
    }

    /// Count `samples` more.
    pub fn advance(&mut self, samples: u64) {
        self.count = self.count.saturating_add(samples);
    }

    /// Count a packet of `samples` samples that starts at `time`: a gap in
    /// front of it counts, and what it repeats does not.
    pub fn take(&mut self, time: Duration, samples: u64) {
        match self.step(time) {
            Step::Next => self.advance(samples),
            Step::Gap(missing) => self.advance(missing.saturating_add(samples)),
            Step::Overlap(repeated) => self.advance(samples.saturating_sub(repeated)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn whole_milliseconds_do_not_move_the_count() {
        // Packets of 1024 samples at 44.1 kHz, 23.22 ms, in a file that
        // rounds them to whole milliseconds.
        let mut clock = SampleClock::new(44_100, MS(5));
        for n in 0..1000u64 {
            let exact = 5_000_000 + n * 1024 * 1_000_000_000 / 44_100;
            let rounded = MS((exact + 500_000) / 1_000_000);
            assert_eq!(clock.step(rounded), Step::Next, "packet {n}");
            clock.take(rounded, 1024);
        }
        assert_eq!(clock.count(), 1_024_000);
        assert_eq!(clock.time(44_100), MS(1005));
    }

    #[test]
    fn more_than_20_ms_is_a_jump() {
        let mut clock = SampleClock::new(48_000, MS(100));
        clock.advance(4_800);
        assert_eq!(clock.step(MS(200)), Step::Next);
        assert_eq!(clock.step(MS(220)), Step::Next);
        assert_eq!(clock.step(MS(180)), Step::Next);
        assert_eq!(clock.step(MS(221)), Step::Gap(1_008));
        assert_eq!(clock.step(MS(179)), Step::Overlap(1_008));
        // Before the first packet, too.
        assert_eq!(clock.step(MS(50)), Step::Overlap(7_200));

        clock.take(MS(221), 480);
        assert_eq!(clock.count(), 4_800 + 1_008 + 480);
        clock.take(clock.time(clock.count() - 1_000), 1_200);
        assert_eq!(clock.count(), 4_800 + 1_008 + 480 + 200);
        // A packet that is all repeated adds nothing.
        clock.take(MS(100), 1_024);
        assert_eq!(clock.count(), 4_800 + 1_008 + 480 + 200);
    }

    #[test]
    fn samples_are_found_by_rounding_from_the_first_packet() {
        // 1105 samples at 44.1 kHz is 25.056689... ms. From 5 ms, which is
        // 220.5 samples, both ends would round on their own to 1104 apart.
        let clock = SampleClock::new(44_100, MS(5));
        assert_eq!(clock.sample_at(MS(5) + Duration::from_nanos(25_056_689)), 1105);
        assert_eq!(clock.sample_at(clock.time(1105)), 1105);
        assert_eq!(clock.sample_at(Duration::ZERO), -221);
        for sample in [0, 1, 2, 1023, 264_600, 1 << 40] {
            assert_eq!(clock.sample_at(clock.time(sample)), sample as i64);
        }
        // The largest times are far away, but no overflow.
        assert_eq!(clock.sample_at(Duration::MAX), i64::MAX);
    }
}
