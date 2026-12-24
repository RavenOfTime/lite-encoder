//! `-c:v rawvideo`: decoded pictures into a `.y4m` file.

use std::fs::File;
use std::io::BufWriter;
use std::time::Duration;

use lite_encoder::demux::Demuxer;
use lite_encoder::media::{Display, Frame, PixelAspect, Track, TrackKind};
use lite_encoder::mux::y4m::{Y4mFormat, Y4mWriter};

use crate::args::{TranscodeArgs, DEFAULT_FRAME_RATE};
use crate::run::{create_output, format_size, warn_unsupported_rotation, Failure};
use crate::video::{Stated, VideoDecoder};

/// Decode the video track and write every picture once.
///
/// `open` opens the input again. The frame rate stands at the front of the
/// output, so an input that has times of its own is read once for them
/// before anything is decoded.
pub fn transcode_to_raw(
    mut demuxer: Box<dyn Demuxer>,
    open: impl Fn() -> Result<Box<dyn Demuxer>, Failure>,
    has_times: bool,
    tracks: &[Track],
    args: &TranscodeArgs,
) -> Result<(), Failure> {
    if tracks.iter().any(|t| matches!(t.kind, TrackKind::Audio { .. })) {
        return Err(Failure::unsupported(
            "a .y4m file cannot hold sound; add -an to leave it out",
        ));
    }
    let [video] = tracks else {
        return Err(Failure::unsupported(format!(
            "a .y4m file holds one video track; the input has {}",
            tracks.len()
        )));
    };
    let TrackKind::Video {
        width,
        height,
        display,
    } = video.kind
    else {
        unreachable!("sound was refused above")
    };
    let mut decoder = VideoDecoder::new(video)?;
    warn_unsupported_rotation(video);

    let stated = Stated::of(video);
    let frame_rate = match args.output_frame_rate.or(args.input_frame_rate) {
        Some(fps) => (fps, 1),
        None if has_times => {
            let mut times = Times::default();
            while let Some(pkt) = demuxer.read_packet()? {
                if pkt.track == video.id {
                    times.add(pkt.pts);
                }
            }
            // The old demuxer goes before the new one comes: either can
            // hold its own copy of every packet.
            drop(demuxer);
            demuxer = open()?;
            times.frame_rate(stated.frame_rate)
        }
        None => stated_rate(stated.frame_rate),
    };

    let mut output = Output {
        file: Some(BufWriter::new(create_output(args)?)),
        writer: None,
        format: Y4mFormat {
            width: 0,
            height: 0,
            frame_rate,
            pixel_aspect: known_shape(display, stated.pixel_aspect),
            full_range: display.colour.full_range,
        },
    };
    let mut frames = 0u64;
    while let Some(pkt) = demuxer.read_packet()? {
        if pkt.track != video.id {
            continue;
        }
        for frame in decoder.decode(&pkt)? {
            output.write(&frame.rotated(display.rotation))?;
            frames += 1;
        }
    }
    for frame in decoder.flush()? {
        output.write(&frame.rotated(display.rotation))?;
        frames += 1;
    }
    let bytes = output.finalize(display.rotation.turned_size(width, height))?;
    eprintln!(
        "Output #0, y4m, to '{}': {frames} frames, {}",
        args.output.display(),
        format_size(bytes)
    );
    Ok(())
}

/// The output file. Its header waits for the first picture, whose size is
/// the real one: a container can state another.
struct Output {
    /// Taken by `writer` when the header is written.
    file: Option<BufWriter<File>>,
    writer: Option<Y4mWriter<BufWriter<File>>>,
    /// The header, but for the size.
    format: Y4mFormat,
}

impl Output {
    /// The writer, after writing the header if that is still to be done.
    fn writer(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<&mut Y4mWriter<BufWriter<File>>, Failure> {
        if let Some(file) = self.file.take() {
            let format = Y4mFormat {
                width,
                height,
                ..self.format
            };
            self.writer = Some(Y4mWriter::new(file, format)?);
        }
        Ok(self.writer.as_mut().expect("made when the file was taken"))
    }

    fn write(&mut self, frame: &Frame) -> Result<(), Failure> {
        Ok(self.writer(frame.width, frame.height)?.write_frame(frame)?)
    }

    /// Finish the file and report its size. `size` goes into the header when
    /// there was no picture.
    fn finalize(mut self, (width, height): (u32, u32)) -> Result<u64, Failure> {
        self.writer(width, height)?;
        let writer = self.writer.expect("made above");
        Ok(writer.finalize()?)
    }
}

/// The pixel shape after the pictures are turned, or `None` when neither the
/// container nor the parameter sets state one: a track then says square.
fn known_shape(display: Display, stated: Option<PixelAspect>) -> Option<PixelAspect> {
    if display.pixel_aspect.is_square() && stated.is_none() {
        return None;
    }
    Some(display.pixel_aspect.turned(display.rotation))
}

/// The highest frame rate believed when only the parameter sets state one.
/// Some encoders write the clock of an uneven source there instead.
const MAX_STATED_RATE: f64 = 300.0;

/// How far a rate can be from a usual one and still mean it. 30 and 29.97
/// are twenty times further apart.
const RATE_SLACK: f64 = 5e-5;

/// The times of a track's packets, for its average frame rate.
#[derive(Default)]
struct Times {
    count: u64,
    /// The earliest and the latest.
    span: Option<(Duration, Duration)>,
}

impl Times {
    fn add(&mut self, time: Duration) {
        let (first, last) = self.span.unwrap_or((time, time));
        self.span = Some((first.min(time), last.max(time)));
        self.count += 1;
    }

    /// Frames per second as a fraction. `stated` is what the parameter sets
    /// say, and wins where the times agree with it.
    fn frame_rate(&self, stated: Option<(u32, u32)>) -> (u32, u32) {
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
            .or_else(|| thousandths(average))
            .unwrap_or_else(|| stated_rate(stated))
    }
}

fn is_near(rate: f64, other: f64, slack: f64) -> bool {
    (rate - other).abs() <= other * slack
}

/// The rate the parameter sets state, or the default when they state none
/// that can be one.
fn stated_rate(stated: Option<(u32, u32)>) -> (u32, u32) {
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
    use lite_encoder::media::Rotation;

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

    #[test]
    fn a_square_shape_nobody_stated_is_unknown() {
        let display = |shape, rotation| Display {
            pixel_aspect: shape,
            rotation,
            ..Display::default()
        };
        let wide = PixelAspect::new(16, 11).unwrap();
        let square = display(PixelAspect::SQUARE, Rotation::None);
        assert_eq!(known_shape(square, None), None);
        assert_eq!(
            known_shape(square, Some(PixelAspect::SQUARE)),
            Some(PixelAspect::SQUARE)
        );
        // The container's shape counts, and it turns with the picture.
        assert_eq!(
            known_shape(display(wide, Rotation::Clockwise90), None),
            PixelAspect::new(11, 16)
        );
    }
}
