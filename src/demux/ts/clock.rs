//! One timeline for all streams, out of time stamps that start again every
//! 26.5 hours and may jump.

use crate::mux::ts::packet::CLOCK_BITS;
use crate::mux::ts::timing::CLOCK;

/// A time stamp this much later than all others is a jump, not a pause. So is
/// one this much later than its own stream's last one right after the stream
/// said that its clock starts anew.
const MAX_PAUSE: i64 = 10 * CLOCK;
const MAX_MARKED_PAUSE: i64 = CLOCK;

/// Time stamps may go back this far without being a jump: some writers leave
/// out decode times, and presentation times go up and down.
const MAX_STEP_BACK: i64 = CLOCK;

/// How many clocks are remembered. After a jump the streams change over one
/// by one, as each has its own packets on the way.
const MAX_CLOCKS: usize = 4;

/// `time`, which only has 33 bits, as close as it can be to `near`.
fn unwrap(time: i64, near: i64) -> i64 {
    let shift = i64::BITS - CLOCK_BITS;
    near + ((time - near) << shift >> shift)
}

/// The times of one stream.
#[derive(Debug, Clone, Copy, Default)]
struct Stream {
    last: Option<i64>,
    /// The one before the last.
    before: Option<i64>,
    /// How long the last unit lasts.
    length: i64,
    /// How many clock changes it knows of.
    marks: u64,
}

#[derive(Debug, Clone, Copy)]
struct Base {
    /// What to add to a time stamp to get a time.
    offset: i64,
    /// The time from which it was used.
    since: i64,
}

#[derive(Debug, Clone)]
pub(in crate::demux) struct Clock {
    streams: Vec<Stream>,
    /// The newest comes last.
    bases: Vec<Base>,
    /// The last clock time, as it was sent, and how far the clock went since
    /// the last time stamp.
    sent: Option<i64>,
    elapsed: i64,
    /// How many times the stream said that its clock starts anew.
    marks: u64,
}

impl Clock {
    pub(super) fn new(streams: usize) -> Self {
        Clock {
            streams: vec![Stream::default(); streams],
            bases: Vec::new(),
            sent: None,
            elapsed: 0,
            marks: 0,
        }
    }

    /// The stream's clock was sent.
    pub(in crate::demux) fn tick(&mut self, time: i64, is_discontinuous: bool) {
        let step = self.sent.map_or(0, |last| unwrap(time, last) - last);
        self.sent = Some(time);
        if is_discontinuous {
            self.marks += 1;
        } else if (0..=MAX_PAUSE).contains(&step) {
            self.elapsed += step;
        }
    }

    /// Where all streams have come to.
    pub(super) fn end(&self) -> i64 {
        let ends = self.streams.iter().filter_map(|stream| Some(stream.last? + stream.length));
        ends.max().unwrap_or(0)
    }

    /// The time that a time stamp of `stream` stands for.
    pub(super) fn place(&mut self, stream: usize, stamp: i64) -> i64 {
        let latest = self.streams.iter().filter_map(|stream| stream.last).max();
        let own = self.streams[stream];
        let expected = own.last.map(|last| last + own.length);
        let near = expected.or(latest).unwrap_or(stamp);
        let is_marked = own.marks != self.marks;

        let is_usual = |time: i64| {
            let (Some(latest), Some(last)) = (latest, own.last) else {
                // The first of its stream, or of all.
                return (time - near).abs() <= MAX_PAUSE;
            };
            if is_marked {
                return (time - near).abs() <= MAX_MARKED_PAUSE;
            }
            // After one wrong time stamp, going back is right.
            let earliest = own.before.unwrap_or(last).min(last) - MAX_STEP_BACK;
            let returns = time >= earliest && time <= earliest + 2 * MAX_STEP_BACK;
            (time >= last - MAX_STEP_BACK || returns) && time <= latest + self.elapsed + MAX_PAUSE
        };
        let times = self.bases.iter().rev().map(|base| unwrap(stamp + base.offset, near));
        let time = match times.filter(|&time| is_usual(time)).min_by_key(|&time| (time - near).abs())
        {
            Some(time) => time,
            // Go on from where all streams have come to.
            None => {
                let time = latest.map_or(stamp, |_| self.end());
                if self.bases.len() == MAX_CLOCKS {
                    self.bases.remove(0);
                }
                self.bases.push(Base {
                    offset: time - stamp,
                    since: time,
                });
                time
            }
        };
        // No stream is that far behind the others.
        let now = latest.map_or(time, |latest| latest.max(time));
        while self.bases.get(1).is_some_and(|next| now > next.since + MAX_PAUSE) {
            self.bases.remove(0);
        }
        self.elapsed = 0;
        self.streams[stream] = Stream {
            before: own.last,
            last: Some(time),
            // Pictures last until the next one. Sound says how long it is.
            length: match own.last.map(|last| time - last) {
                Some(step) if (1..=MAX_MARKED_PAUSE).contains(&step) => step,
                _ => own.length,
            },
            marks: self.marks,
        };
        time
    }

    /// What came with the last time stamp of `stream` lasts until `end`.
    pub(super) fn set_end(&mut self, stream: usize, end: i64) {
        let stream = &mut self.streams[stream];
        stream.length = stream.last.map_or(0, |last| (end - last).max(0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = CLOCK;
    const FRAME: i64 = CLOCK / 25;
    const WRAP: i64 = 1 << CLOCK_BITS;

    /// The times of two streams whose units come in turns. The second stream
    /// comes `late` units after the first.
    fn run(stamps: &[i64], late: usize) -> [Vec<i64>; 2] {
        let mut clock = Clock::new(2);
        let mut times = [vec![], vec![]];
        for i in 0..stamps.len() + late {
            for (stream, i) in [(0, Some(i)), (1, i.checked_sub(late))] {
                if let Some(&stamp) = i.and_then(|i| stamps.get(i)) {
                    times[stream].push(clock.place(stream, stamp & (WRAP - 1)));
                }
            }
        }
        times
    }

    fn frames(from: i64, count: i64) -> Vec<i64> {
        (0..count).map(|i| from + i * FRAME).collect()
    }

    #[test]
    fn a_clock_that_starts_again_goes_on() {
        let stamps = frames(WRAP - 2 * S, 100);
        for late in [0, 1, 20] {
            let times = run(&stamps, late);
            assert_eq!(times, [stamps.clone(), stamps.clone()]);
        }
        // Three times around.
        let stamps: Vec<i64> = (0..70_000).map(|i| i * 4 * S).collect();
        assert_eq!(run(&stamps, 0)[0], stamps);
        assert!(stamps[69_999] > 2 * WRAP);
    }

    #[test]
    fn streams_jump_together() {
        let whole = frames(500 * S, 200);
        for jump in [100 * S, 11 * S, -11 * S, -300 * S, -2 * S, 9000 * S] {
            let mut stamps = whole.clone();
            for stamp in &mut stamps[100..] {
                *stamp += jump;
            }
            for late in [0, 1, 3, 12] {
                assert_eq!(run(&stamps, late), [whole.clone(), whole.clone()], "{jump}, {late}");
            }
        }
        // A pause is no jump.
        let mut stamps = whole.clone();
        for stamp in &mut stamps[100..] {
            *stamp += 9 * S;
        }
        assert_eq!(run(&stamps, 0)[0], stamps);
    }

    #[test]
    fn a_jump_that_is_marked_may_be_short() {
        for (jump, is_closed) in [(3 * S, true), (-FRAME * 30, true), (S / 2, false)] {
            let mut clock = Clock::new(1);
            for stamp in frames(500 * S, 50) {
                clock.tick(stamp - S, false);
                clock.place(0, stamp);
            }
            let next = 500 * S + 50 * FRAME;
            clock.tick(next + jump - S, true);
            let expected = if is_closed { next } else { next + jump };
            assert_eq!(clock.place(0, next + jump), expected);
            assert_eq!(clock.place(0, next + jump + FRAME), expected + FRAME);
        }
    }

    #[test]
    fn a_long_pause_is_none_while_the_clock_goes_on() {
        let mut clock = Clock::new(1);
        for i in 0..5 {
            assert_eq!(clock.place(0, i * 30 * S), i * 30 * S);
            for step in 0..750 {
                clock.tick(i * 30 * S + step * FRAME, false);
            }
        }
    }

    #[test]
    fn one_wrong_time_stamp_changes_nothing_for_the_others() {
        for wrong in [5 * S, -5 * S, 1000 * S, WRAP / 2] {
            let mut stamps = frames(500 * S, 100);
            let whole = stamps.clone();
            stamps[50] += wrong;
            let [times, _] = run(&stamps, 2);
            assert_eq!(times[..50], whole[..50], "{wrong}");
            assert_eq!(times[51..], whole[51..], "{wrong}");
        }
    }

    #[test]
    fn a_stream_may_start_late_or_far_away() {
        let mut clock = Clock::new(2);
        for stamp in frames(500 * S, 100) {
            clock.place(0, stamp);
        }
        assert_eq!(clock.place(1, 503 * S), 503 * S);
        let mut clock = Clock::new(2);
        clock.place(0, 500 * S);
        assert_eq!(clock.place(1, 9 * S), 500 * S, "it has a clock of its own");
        assert_eq!(clock.place(0, 501 * S), 501 * S);
        assert_eq!(clock.place(1, 10 * S), 501 * S);
    }
}
