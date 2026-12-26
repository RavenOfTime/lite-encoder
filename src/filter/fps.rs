//! Making the rate of pictures constant, by leaving some out and showing
//! others more than once.

use std::ops::Range;
use std::time::Duration;

const SECOND: u128 = 1_000_000_000;

/// Files count time in fractions that a [`Duration`] cuts off. This is far more
/// than what is lost, and far less than a step.
const SLACK: Duration = Duration::from_micros(1);

/// Gives a picture for each step of a constant rate.
///
/// Every picture's time is rounded to the nearest step. A step shows the last
/// picture that is not after it. This is what ffmpeg's `fps` filter does.
pub struct Fps<T> {
    /// Pictures in so many seconds.
    rate: (u32, u32),
    /// Where step 0 is.
    origin: Duration,
    held: Option<T>,
    /// The first step that no picture has been given for.
    next: u64,
    has_given: bool,
}

/// A picture, and the steps that show it.
#[derive(Debug, PartialEq, Eq)]
pub struct Repeated<T> {
    pub picture: T,
    pub steps: Range<u64>,
}

impl<T> Fps<T> {
    /// `rate` is a number of pictures in a number of seconds. A 0 counts as 1.
    pub fn new((pictures, seconds): (u32, u32), origin: Duration) -> Self {
        Fps {
            rate: (pictures.max(1), seconds.max(1)),
            origin,
            held: None,
            next: 0,
            has_given: false,
        }
    }

    /// Take the next picture in the order of their times. Returns the one
    /// before it, unless that has no step of its own.
    pub fn push(&mut self, time: Duration, picture: T) -> Option<Repeated<T>> {
        let step = self.step(time);
        match self.held.replace(picture) {
            Some(before) => self.repeat(before, step),
            None => {
                self.next = step;
                None
            }
        }
    }

    /// The last picture, when all is over at `end`. It gets a step if no other
    /// picture has one.
    pub fn finish(&mut self, end: Duration) -> Option<Repeated<T>> {
        let last = self.held.take()?;
        let least = self.next + u64::from(!self.has_given);
        self.repeat(last, self.step(end).max(least))
    }

    /// When a step is.
    pub fn time(&self, step: u64) -> Duration {
        let (pictures, seconds) = self.rate;
        let nanos = u128::from(step) * u128::from(seconds) * SECOND / u128::from(pictures);
        let whole = u64::try_from(nanos / SECOND).unwrap_or(u64::MAX);
        self.origin.saturating_add(Duration::new(whole, (nanos % SECOND) as u32))
    }

    fn step(&self, time: Duration) -> u64 {
        let (pictures, seconds) = self.rate;
        let time = time.saturating_add(SLACK).saturating_sub(self.origin).as_nanos();
        let unit = u128::from(seconds) * SECOND;
        let step = (time * u128::from(pictures) * 2 + unit) / (unit * 2);
        u64::try_from(step).unwrap_or(u64::MAX)
    }

    /// Give `picture` all steps before `end` that are still free.
    fn repeat(&mut self, picture: T, end: u64) -> Option<Repeated<T>> {
        let steps = self.next..end;
        if steps.is_empty() {
            return None;
        }
        self.next = end;
        self.has_given = true;
        Some(Repeated { picture, steps })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number of the picture at each step from the first on.
    fn steps(rate: (u32, u32), times: &[Duration], end: Duration) -> (u64, Vec<usize>) {
        let mut fps = Fps::new(rate, Duration::ZERO);
        let mut given: Vec<_> =
            times.iter().enumerate().filter_map(|(n, &time)| fps.push(time, n)).collect();
        given.extend(fps.finish(end));
        assert_eq!(fps.finish(end), None);
        for pair in given.windows(2) {
            assert_eq!(pair[0].steps.end, pair[1].steps.start);
        }
        let first = given[0].steps.start;
        (first, given.into_iter().flat_map(|g| g.steps.map(move |_| g.picture)).collect())
    }

    /// Two seconds at 25 pictures per second.
    fn times() -> Vec<Duration> {
        (0..50).map(|n| Duration::from_millis(n * 40)).collect()
    }

    /// The numbers are those of ffmpeg 8.1 for the same pictures.
    #[test]
    fn steps_show_the_pictures_that_ffmpeg_shows() {
        let two = Duration::from_secs(2);
        let ten = [
            1, 3, 6, 8, 11, 13, 16, 18, 21, 23, 26, 28, 31, 33, 36, 38, 41, 43, 46, 48,
        ];
        assert_eq!(steps((10, 1), &times(), two), (0, ten.to_vec()));
        assert_eq!(steps((1, 1), &times(), two), (0, vec![12, 37]));
        assert_eq!(steps((2, 5), &times(), two), (0, vec![31]));
        let every_other: Vec<usize> = (0..50).step_by(2).collect();
        assert_eq!(steps((25, 2), &times(), two), (0, every_other));
        let twice: Vec<usize> = (0..100).map(|n| n / 2).collect();
        assert_eq!(steps((50, 1), &times(), two), (0, twice));
        assert_eq!(steps((25, 1), &times(), two), (0, (0..50).collect()));
        // 30 to a second, whose times are not whole nanoseconds. Every other
        // one is half way between two steps.
        let thirds: Vec<Duration> = (0..60).map(|n| Duration::from_secs(n) / 30).collect();
        let every_other: Vec<usize> = (0..60).step_by(2).collect();
        assert_eq!(steps((15, 1), &thirds, two), (0, every_other));
        // From 0.53 s on, for half a second.
        let part: Vec<Duration> = (14..27).map(|n| Duration::from_millis(n * 40 - 530)).collect();
        let shown: Vec<usize> = [14, 16, 19, 21, 24, 26].iter().map(|n| n - 14).collect();
        assert_eq!(steps((10, 1), &part, Duration::from_millis(550)), (0, shown));
    }

    #[test]
    fn a_pause_repeats_the_picture_before_it() {
        let times = [100, 200, 900, 1_000].map(Duration::from_millis);
        let shown = vec![0, 1, 1, 1, 1, 1, 1, 1, 2, 3];
        assert_eq!(steps((10, 1), &times, Duration::from_millis(1_100)), (1, shown));
        // Two at the same step: the later one counts.
        let times = [0, 98, 102, 200].map(Duration::from_millis);
        assert_eq!(steps((10, 1), &times, Duration::from_millis(300)), (0, vec![0, 2, 3]));
    }

    #[test]
    fn there_is_always_a_picture() {
        let short = Duration::from_millis(40);
        assert_eq!(steps((10, 1), &[Duration::ZERO], short), (0, vec![0]));
        assert_eq!(steps((1, 100), &[Duration::ZERO, short], short * 2), (0, vec![1]));
        assert_eq!(Fps::<()>::new((10, 1), Duration::ZERO).finish(short), None);
    }

    #[test]
    fn steps_count_from_the_origin() {
        let origin = Duration::from_nanos(23_219_954);
        let mut fps = Fps::new((30_000, 1_001), origin);
        assert_eq!(fps.time(0), origin);
        assert_eq!(fps.time(30_000), origin + Duration::from_secs(1_001));
        assert_eq!(fps.time(1), origin + Duration::from_nanos(33_366_666));
        for step in [0, 1, 2, 77, 1_000_000_007] {
            assert_eq!(fps.step(fps.time(step)), step);
        }
        // What is before it belongs to it.
        assert_eq!(fps.push(Duration::ZERO, 'a'), None);
        let last = fps.finish(origin + Duration::from_millis(100)).unwrap();
        assert_eq!((last.picture, last.steps), ('a', 0..3));
        // The end of time is not a problem.
        assert!(fps.step(Duration::MAX) > 0 && fps.time(u64::MAX) > origin);
    }
}
