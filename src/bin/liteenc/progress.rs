//! How far a job is: `-stats` for people, `-progress` for programs. Both say it
//! twice a second, with the names and numbers that ffmpeg has.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use lite_encoder::Error;

use crate::args::{TranscodeArgs, STDOUT};
use crate::say;

const PERIOD: Duration = Duration::from_millis(500);

pub struct Progress {
    /// Whether to say it on stderr.
    is_shown: bool,
    /// Whether even a short job says it once.
    is_wanted: bool,
    report: Option<Box<dyn Write>>,
    start: Instant,
    next: Instant,
    /// `None` without pictures.
    pictures: Option<u64>,
    bytes: u64,
    time: Duration,
}

impl Progress {
    pub fn new(args: &TranscodeArgs, has_pictures: bool) -> Result<Self, Error> {
        let report: Option<Box<dyn Write>> = match args.progress.as_deref() {
            None => None,
            // Not opened anew, which would write over what stands there.
            Some(path) if path == Path::new(STDOUT) => Some(Box::new(io::stdout())),
            Some(path) if path == Path::new("/dev/stderr") => Some(Box::new(io::stderr())),
            Some(path) => Some(Box::new(File::create(path)?)),
        };
        let now = Instant::now();
        Ok(Progress {
            is_shown: args.stats != Some(false) && say::says(say::Level::Everything),
            is_wanted: args.stats == Some(true),
            report,
            start: now,
            next: now + PERIOD,
            pictures: has_pictures.then_some(0),
            bytes: 0,
            time: Duration::ZERO,
        })
    }

    /// Something that is shown or heard at `time` was written.
    pub fn add(&mut self, is_picture: bool, time: Duration, bytes: u64) -> Result<(), Error> {
        if let (true, Some(count)) = (is_picture, &mut self.pictures) {
            *count += 1;
        }
        self.bytes += bytes;
        self.time = self.time.max(time);
        if !self.is_shown && self.report.is_none() {
            return Ok(());
        }
        let now = Instant::now();
        if now >= self.next {
            self.next = now + PERIOD;
            self.is_wanted = true;
            self.say(false)?;
        }
        Ok(())
    }

    /// All of it was written, and the file has so many bytes.
    pub fn end(&mut self, bytes: u64) -> Result<(), Error> {
        self.bytes = bytes;
        self.say(true)
    }

    fn say(&mut self, is_over: bool) -> Result<(), Error> {
        let elapsed = self.start.elapsed().as_secs_f64().max(1e-6);
        let time = self.time.as_secs_f64();
        let rate = match time > 0.0 {
            true => format!("{:6.1}kbits/s", self.bytes as f64 * 8.0 / time / 1000.0),
            false => "N/A".to_string(),
        };
        let speed = time / elapsed;
        let per_second = self.pictures.map(|count| count as f64 / elapsed);
        if self.is_shown && self.is_wanted {
            let mut line = String::new();
            if let (Some(count), Some(rate)) = (self.pictures, per_second) {
                let places = usize::from(rate < 9.95);
                line = format!("frame={count:5} fps={rate:3.places$} q=-1.0 ");
            }
            let name = if is_over { "Lsize" } else { "size" };
            line += &format!(
                "{name}={:8}KiB time={} bitrate={rate} speed={speed:4.3}x    ",
                self.bytes / 1024,
                clock(self.time, 2)
            );
            say::status(&line, is_over);
        }
        if let Some(report) = &mut self.report {
            let mut text = String::new();
            if let (Some(count), Some(rate)) = (self.pictures, per_second) {
                text = format!("frame={count}\nfps={rate:.2}\nstream_0_0_q=-1.0\n");
            }
            let micros = self.time.as_micros();
            text += &format!(
                "bitrate={rate}\ntotal_size={}\nout_time_us={micros}\nout_time_ms={micros}\n\
                 out_time={}\ndup_frames=0\ndrop_frames=0\nspeed={speed:4.3}x\nprogress={}\n",
                self.bytes,
                clock(self.time, 6),
                if is_over { "end" } else { "continue" }
            );
            report.write_all(text.as_bytes())?;
            report.flush()?;
        }
        Ok(())
    }
}

/// `HH:MM:SS` with so many places behind the point.
fn clock(time: Duration, places: usize) -> String {
    let seconds = time.as_secs();
    let fraction = format!("{:09}", time.subsec_nanos());
    let (minutes, hours) = (seconds / 60 % 60, seconds / 3600);
    format!("{hours:02}:{minutes:02}:{:02}.{}", seconds % 60, &fraction[..places])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_cut_and_not_rounded() {
        let time = Duration::new(3_723, 456_789_000);
        assert_eq!(clock(time, 2), "01:02:03.45");
        assert_eq!(clock(time, 6), "01:02:03.456789");
    }
}
