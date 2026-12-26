//! Segment-parallel AV1 encoding for file transcodes.
//!
//! A single rav1e encoder keeps only about four cores busy at 1080p, so this
//! encoder splits the video into 2-second segments and encodes several of them
//! at once, each with its own fresh encoder, then returns their packets in
//! stream order.
//!
//! Cutting at the keyframe interval is safe because the encoder already puts
//! a keyframe every `fps * 2` frames and nowhere else (`min_key_frame_interval`
//! equals `max_key_frame_interval`), so each segment already starts on a
//! keyframe.
//!
//! Rate control restarts in every segment, so size and quality differ
//! slightly from one continuous encode. On one 10-second 1080p clip, it
//! measured 3.3% more bytes and 0.24 dB higher luma PSNR.
//!
//! Every segment holds its decoded frames and its own encoder in memory. Four
//! 1080p30 segments at once peaked at about 2.1 GB, and the peak did not grow
//! with the length of the clip.
//!
//! This is for files only: a live recorder cannot wait for a 2-second
//! segment to fill before starting to encode.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::media::{Codec, Encoder, Frame, Packet, TrackId};
use crate::Error;

use super::{keyframe_interval, Av1Encoder, Av1Settings};

/// Encodes frames in 2-second segments concurrently while returning packets
/// in stream order.
pub struct SegmentEncoder {
    stream: Stream,
    /// Most segments encoded at once.
    jobs: usize,
    /// Frames per segment: the encoder's keyframe interval.
    segment_frames: usize,
    extra_data: Vec<u8>,
    /// Frames of the segment still being filled.
    current: Vec<Frame>,
    /// Segments being encoded, oldest first.
    running: VecDeque<JoinHandle<Result<Vec<Packet>, Error>>>,
    /// Tells the workers to stop once nobody will read their packets.
    cancelled: Arc<AtomicBool>,
}

/// What the encoder of every segment is made from.
#[derive(Clone, Copy)]
struct Stream {
    track: TrackId,
    width: u32,
    height: u32,
    fps: u32,
    bitrate: i32,
    settings: Av1Settings,
}

impl Stream {
    fn encoder(self) -> Result<Av1Encoder, Error> {
        Av1Encoder::with_settings(
            self.track,
            self.width,
            self.height,
            self.fps,
            self.bitrate,
            self.settings,
        )
    }
}

impl SegmentEncoder {
    /// Creates an encoder, checking the AV1 configuration immediately.
    ///
    /// `jobs` is clamped to at least one.
    pub fn new(
        track: TrackId,
        width: u32,
        height: u32,
        fps: u32,
        bitrate: i32,
        settings: Av1Settings,
        jobs: usize,
    ) -> Result<Self, Error> {
        let stream = Stream {
            track,
            width,
            height,
            fps,
            bitrate,
            settings,
        };
        Ok(Self {
            stream,
            jobs: jobs.max(1),
            segment_frames: keyframe_interval(fps) as usize,
            extra_data: stream.encoder()?.extra_data(),
            current: Vec::new(),
            running: VecDeque::new(),
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Collects finished segments in stream order, then starts encoding the
    /// segment that just filled.
    fn dispatch(&mut self) -> Result<Vec<Packet>, Error> {
        let mut out = Vec::new();
        while let Some(front) = self.running.front() {
            if !front.is_finished() && self.running.len() < self.jobs {
                break;
            }
            let handle = self.running.pop_front().expect("front exists");
            out.extend(join_segment(handle)?);
        }

        let frames = std::mem::take(&mut self.current);
        let stream = self.stream;
        let cancelled = Arc::clone(&self.cancelled);
        let handle = std::thread::Builder::new()
            .name("av1-segment".into())
            .spawn(move || encode_segment(stream, frames, cancelled))
            .map_err(Error::Io)?;
        self.running.push_back(handle);
        Ok(out)
    }
}

impl Encoder for SegmentEncoder {
    fn codec(&self) -> Codec {
        Codec::Av1
    }

    fn extra_data(&self) -> Vec<u8> {
        self.extra_data.clone()
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.current.push(frame.clone());
        if self.current.len() < self.segment_frames {
            return Ok(Vec::new());
        }
        self.dispatch()
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        let mut out = if self.current.is_empty() {
            Vec::new()
        } else {
            self.dispatch()?
        };
        while let Some(handle) = self.running.pop_front() {
            out.extend(join_segment(handle)?);
        }
        Ok(out)
    }
}

impl Drop for SegmentEncoder {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

/// Joins one segment worker, turning a panic into an encode error.
fn join_segment(
    handle: JoinHandle<Result<Vec<Packet>, Error>>,
) -> Result<Vec<Packet>, Error> {
    handle
        .join()
        .unwrap_or_else(|_| Err(Error::Encode("AV1 segment worker panicked".into())))
}

/// Encodes one segment with a fresh rav1e context.
fn encode_segment(
    stream: Stream,
    frames: Vec<Frame>,
    cancelled: Arc<AtomicBool>,
) -> Result<Vec<Packet>, Error> {
    let mut encoder = stream.encoder()?;
    let mut out = Vec::new();
    // Take the frames by value so each frame's memory is freed as soon as it
    // has been encoded.
    for frame in frames {
        if cancelled.load(Ordering::Relaxed) {
            return Err(Error::Encode("AV1 segment encode cancelled".into()));
        }
        out.extend(encoder.encode(&frame)?);
    }
    out.extend(encoder.flush()?);
    Ok(out)
}

/// How many segments to encode at once when the caller does not say.
fn segment_jobs(cores: usize, width: u32, height: u32, segment_frames: usize) -> usize {
    // One encoder at the shipping settings keeps about four cores busy at
    // 1080p.
    const CORES_PER_ENCODER: usize = 4;
    // Limit on decoded frames held in memory, across the segments being
    // encoded and the one being filled. Each encoder's own working memory
    // comes on top of this.
    const MAX_BUFFERED_BYTES: u64 = 2 << 30;

    let width = u64::from(width);
    let height = u64::from(height);
    let frame_bytes = width
        .saturating_mul(height)
        .saturating_add(
            2u64.saturating_mul(
                width
                    .div_ceil(2)
                    .saturating_mul(height.div_ceil(2)),
            ),
        );
    let segment_bytes = frame_bytes.saturating_mul(segment_frames as u64);

    let core_jobs = cores.div_ceil(CORES_PER_ENCODER);
    if segment_bytes == 0 {
        return core_jobs.max(1);
    }
    let affordable = MAX_BUFFERED_BYTES / segment_bytes;
    // One segment's worth is kept for the segment still being filled.
    let affordable = affordable.saturating_sub(1);
    let jobs = affordable.min(core_jobs as u64) as usize;
    jobs.max(1)
}

/// The encoder `liteenc` uses for file transcodes.
///
/// `jobs` is how many segments to encode at once. `None` picks a number from
/// the CPU count and frame size; an explicit number is used as given, without
/// the memory limit. One job means one plain encoder for the whole video, with
/// no segments and no buffered frames.
pub fn file_encoder(
    track: TrackId,
    width: u32,
    height: u32,
    fps: u32,
    bitrate: i32,
    settings: Av1Settings,
    jobs: Option<NonZeroUsize>,
) -> Result<Box<dyn Encoder>, Error> {
    let jobs = jobs.map(NonZeroUsize::get).unwrap_or_else(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        segment_jobs(cores, width, height, keyframe_interval(fps) as usize)
    });
    if jobs == 1 {
        let stream = Stream {
            track,
            width,
            height,
            fps,
            bitrate,
            settings,
        };
        Ok(Box::new(stream.encoder()?))
    } else {
        Ok(Box::new(SegmentEncoder::new(
            track, width, height, fps, bitrate, settings, jobs,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::Colour;
    use std::time::Duration;

    /// Builds a 64x64 frame whose content varies with pixel position and
    /// frame number.
    fn synthetic_frame(width: u32, height: u32, pts: Duration, n: u8) -> Frame {
        let (w, h) = (width as usize, height as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let y: Vec<u8> = (0..w * h)
            .map(|i| {
                (i as u8)
                    .wrapping_mul(3)
                    .wrapping_add(n.wrapping_mul(17))
            })
            .collect();
        let u: Vec<u8> = (0..cw * ch)
            .map(|i| {
                (i as u8)
                    .wrapping_mul(5)
                    .wrapping_add(128)
                    .wrapping_add(n.wrapping_mul(11))
            })
            .collect();
        let v: Vec<u8> = (0..cw * ch)
            .map(|i| {
                (i as u8)
                    .wrapping_mul(7)
                    .wrapping_sub(n.wrapping_mul(13))
            })
            .collect();
        Frame {
            pts,
            width,
            height,
            planes: [y, u, v],
            strides: [w, cw, cw],
            concealed_macroblocks: 0,
        }
    }

    fn frames(count: usize) -> Vec<Frame> {
        (0..count)
            .map(|n| {
                synthetic_frame(
                    64,
                    64,
                    Duration::from_millis(n as u64 * 500),
                    n as u8,
                )
            })
            .collect()
    }

    /// Low enough that the rate controller has to choose quantizers for
    /// [`frames`]. At a higher rate every frame gets the best quality allowed,
    /// and one encoder and a segmented one then write the same bytes.
    const BITRATE: i32 = 12_000;

    /// An encoder for [`frames`], with four of them in a segment.
    fn segment_encoder(colour: Colour, jobs: usize) -> SegmentEncoder {
        let settings = Av1Settings { colour, ..Default::default() };
        SegmentEncoder::new(TrackId(0), 64, 64, 2, BITRATE, settings, jobs).unwrap()
    }

    fn assert_same_packets(actual: &[Packet], expected: &[Packet]) {
        assert_eq!(actual.len(), expected.len(), "packet count");
        for (got, want) in actual.iter().zip(expected) {
            assert_eq!(got.pts, want.pts, "pts");
            assert_eq!(got.keyframe, want.keyframe, "keyframe at {:?}", got.pts);
            assert_eq!(got.data, want.data, "data at {:?}", got.pts);
        }
    }

    #[test]
    fn packets_match_encoding_each_segment_on_its_own() {
        let input = frames(10);
        for jobs in 1..=3 {
            let mut enc = segment_encoder(Colour::default(), jobs);
            let mut actual = Vec::new();
            for frame in &input {
                actual.extend(enc.encode(frame).unwrap());
            }
            actual.extend(enc.flush().unwrap());

            let mut expected = Vec::new();
            for chunk in input.chunks(4) {
                let mut reference =
                    Av1Encoder::new(TrackId(0), 64, 64, 2, BITRATE).unwrap();
                for frame in chunk {
                    expected.extend(reference.encode(frame).unwrap());
                }
                expected.extend(reference.flush().unwrap());
            }
            assert_same_packets(&actual, &expected);
        }
    }

    #[test]
    fn keyframes_fall_only_on_segment_starts() {
        let input = frames(10);
        let mut enc = segment_encoder(Colour::default(), 2);
        let mut packets = Vec::new();
        for frame in &input {
            packets.extend(enc.encode(frame).unwrap());
        }
        packets.extend(enc.flush().unwrap());

        let pts: Vec<_> = packets.iter().map(|p| p.pts).collect();
        let expected_pts: Vec<_> = input.iter().map(|f| f.pts).collect();
        assert_eq!(pts, expected_pts, "each frame's pts once, in order");

        let keyframes: Vec<_> = packets
            .iter()
            .filter(|p| p.keyframe)
            .map(|p| p.pts)
            .collect();
        assert_eq!(
            keyframes,
            vec![
                Duration::ZERO,
                Duration::from_millis(2000),
                Duration::from_millis(4000),
            ]
        );
    }

    #[test]
    fn a_clip_within_one_segment_matches_a_continuous_encode() {
        let input = frames(3);
        let mut enc = segment_encoder(Colour::default(), 2);
        let mut actual = Vec::new();
        for frame in &input {
            actual.extend(enc.encode(frame).unwrap());
        }
        actual.extend(enc.flush().unwrap());

        let mut reference = Av1Encoder::new(TrackId(0), 64, 64, 2, BITRATE).unwrap();
        let mut expected = Vec::new();
        for frame in &input {
            expected.extend(reference.encode(frame).unwrap());
        }
        expected.extend(reference.flush().unwrap());
        assert_same_packets(&actual, &expected);
    }

    #[test]
    fn running_segments_never_exceed_the_job_limit() {
        let input = frames(20);
        let mut enc = segment_encoder(Colour::default(), 2);
        let mut returned = 0usize;
        for frame in &input {
            returned += enc.encode(frame).unwrap().len();
            assert!(enc.running.len() <= 2, "{} running", enc.running.len());
        }
        assert!(returned > 0, "no packets were returned before flush");
        assert!(!enc.flush().unwrap().is_empty());
    }

    #[test]
    fn a_worker_error_reaches_the_caller() {
        let mut enc = segment_encoder(Colour::default(), 2);
        for n in 0..4u8 {
            let frame = if n == 2 {
                synthetic_frame(32, 64, Duration::from_millis(u64::from(n) * 500), n)
            } else {
                synthetic_frame(64, 64, Duration::from_millis(u64::from(n) * 500), n)
            };
            enc.encode(&frame).unwrap();
        }
        let error = enc.flush().unwrap_err();
        assert!(
            error.to_string().contains("encoder configured for"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_cancelled_segment_stops_without_packets() {
        let cancelled = Arc::new(AtomicBool::new(true));
        let error = encode_segment(
            Stream {
                track: TrackId(0),
                width: 64,
                height: 64,
                fps: 2,
                bitrate: BITRATE,
                settings: Av1Settings::default(),
            },
            frames(4),
            cancelled,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("cancelled"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn an_explicit_job_count_chooses_whole_or_segmented_encoding() {
        let input = frames(10);
        let run = |encoder: &mut dyn Encoder| {
            let mut packets = Vec::new();
            for frame in &input {
                packets.extend(encoder.encode(frame).unwrap());
            }
            packets.extend(encoder.flush().unwrap());
            packets
        };
        let chosen = |jobs| {
            let jobs = NonZeroUsize::new(jobs);
            let settings = Av1Settings::default();
            run(&mut *file_encoder(TrackId(0), 64, 64, 2, BITRATE, settings, jobs).unwrap())
        };
        let whole = run(&mut Av1Encoder::new(TrackId(0), 64, 64, 2, BITRATE).unwrap());
        let segmented = run(&mut segment_encoder(Colour::default(), 2));
        assert!(
            whole.iter().zip(&segmented).any(|(a, b)| a.data != b.data),
            "the two encodes must differ for this test to tell them apart"
        );

        assert_same_packets(&chosen(1), &whole);
        assert_same_packets(&chosen(2), &segmented);
    }

    #[test]
    fn every_segment_carries_the_colour() {
        let colour = Colour {
            primaries: 1,
            transfer: 18,
            matrix: 9,
            full_range: Some(true),
        };
        let keyframes = |colour| {
            let mut enc = segment_encoder(colour, 2);
            let mut packets = Vec::new();
            for frame in &frames(10) {
                packets.extend(enc.encode(frame).unwrap());
            }
            packets.extend(enc.flush().unwrap());
            packets.retain(|packet| packet.keyframe);
            packets
        };
        // Every keyframe comes with its own sequence header.
        let (plain, labelled) = (keyframes(Colour::default()), keyframes(colour));
        assert_eq!((plain.len(), labelled.len()), (3, 3));
        for (plain, labelled) in plain.iter().zip(&labelled) {
            assert_ne!(plain.data, labelled.data, "at {:?}", plain.pts);
        }
    }

    #[test]
    fn flushing_without_frames_yields_nothing() {
        let mut enc = segment_encoder(Colour::default(), 2);
        assert!(enc.flush().unwrap().is_empty());
    }

    #[test]
    fn job_count_follows_cores_and_frame_memory() {
        let cases = [
            ((1, 1920, 1080, 60), 1),
            ((4, 1920, 1080, 60), 1),
            ((8, 1920, 1080, 60), 2),
            ((15, 1920, 1080, 60), 4),
            ((64, 1920, 1080, 60), 10),
            ((64, 1920, 1080, 120), 4),
            ((15, 3840, 2160, 60), 1),
        ];
        for ((cores, width, height, segment_frames), expected) in cases {
            assert_eq!(
                segment_jobs(cores, width, height, segment_frames),
                expected,
                "{cores} cores, {width}x{height}, {segment_frames} frames"
            );
        }
    }
}
