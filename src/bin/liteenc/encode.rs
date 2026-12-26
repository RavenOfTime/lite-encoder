//! Encoding the video track.
//!
//! This is the only place in `liteenc` that knows which video encoders there
//! are. A new one is an entry in [`VideoStage::CODECS`] and an arm in
//! [`encoder`].

use std::time::Duration;

use lite_encoder::codec::h264_encode::{H264Encoder, H264Settings, Limit, RateControl};
use lite_encoder::media::{
    Codec, Display, Encoder, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::TranscodeArgs;
use crate::cut::Window;
use crate::filters::{Resizer, BICUBIC};
use crate::run::{check_writable, Failure};
use crate::video::{Pictures, VideoDecoder};

/// The first video track on its way from packets to packets.
pub struct VideoStage {
    track: Track,
    pictures: Pictures,
    /// Keeps all pictures at the size the output has. A stream may change its
    /// size on the way, as recorded video calls do.
    size: Resizer,
    encoder: Box<dyn Encoder>,
}

impl VideoStage {
    /// The codecs [`VideoStage::new`] can make.
    pub const CODECS: &'static [Codec] = if cfg!(feature = "av1") {
        &[Codec::H264, Codec::Av1]
    } else {
        &[Codec::H264]
    };

    /// Refuse what cannot be done, before any packet is read.
    pub fn check(
        video: &Track,
        codec: Codec,
        container: Container,
        args: &TranscodeArgs,
    ) -> Result<(), Failure> {
        if codec == Codec::Av1 && !Self::CODECS.contains(&codec) {
            return Err(Failure::unsupported(
                "this build has no AV1 encoder; rebuild with `cargo build --release --features av1`",
            ));
        }
        if let (Some(flag), true) = (args.h264.first(), codec != Codec::H264) {
            return Err(Failure::usage(format!("`{flag}` is for H.264, not {}", codec.name())));
        }
        VideoDecoder::check(video)?;
        check_writable(container, codec)
    }

    /// `frame_rate` is in pictures per second, as a fraction. A filter may set
    /// another one.
    pub fn new(
        video: &Track,
        codec: Codec,
        args: &TranscodeArgs,
        frame_rate: (u32, u32),
        window: &Window,
    ) -> Result<Self, Failure> {
        let mut pictures = Pictures::new(video, args, window)?;
        pictures.limit(args.pictures.count);
        let shape = pictures.shape();
        let (width, height) = shape.size;
        let display = Display {
            // The pictures themselves are turned, so players must not.
            rotation: Rotation::None,
            colour: VideoDecoder::colour(video),
            pixel_aspect: shape.pixels.unwrap_or(PixelAspect::SQUARE),
        };
        let target = Target {
            track: video.id,
            size: shape.size,
            frame_rate: pictures.rate().unwrap_or(frame_rate),
            display,
            shape: shape.pixels,
        };
        let encoder = encoder(codec, target, args).map_err(|error| match error {
            Error::Encode(reason) => Failure::unsupported(reason),
            other => other.into(),
        })?;
        Ok(VideoStage {
            track: Track {
                id: video.id,
                codec,
                kind: TrackKind::Video {
                    width,
                    height,
                    display,
                },
                extra_data: encoder.extra_data(),
            },
            pictures,
            size: Resizer::new(shape.size, BICUBIC),
            encoder,
        })
    }

    /// The track as it goes into the output.
    pub fn output_track(&self) -> Track {
        self.track.clone()
    }

    /// Say that the packets will come with times later by `room` than they have
    /// in the input. Call it before the first one.
    pub fn move_back(&mut self, room: Duration) -> Result<(), Failure> {
        self.pictures.move_back(room)
    }

    pub fn push(&mut self, packet: &Packet) -> Result<Vec<Packet>, Failure> {
        let mut packets = Vec::new();
        self.pictures.push(packet, &mut |frame| {
            packets.extend(self.encoder.encode(&self.size.fit_frame(frame)?)?);
            Ok(())
        })?;
        Ok(packets)
    }

    /// The packets that are left after the last one was given.
    pub fn finish(&mut self) -> Result<Vec<Packet>, Failure> {
        let mut packets = Vec::new();
        self.pictures.finish(&mut |frame| {
            packets.extend(self.encoder.encode(&self.size.fit_frame(frame)?)?);
            Ok(())
        })?;
        if let Some(warning) = self.pictures.warning() {
            eprintln!("{warning}");
        }
        packets.extend(self.encoder.flush()?);
        Ok(packets)
    }
}

/// What the pictures are that go into an encoder.
struct Target {
    track: TrackId,
    size: (u32, u32),
    frame_rate: (u32, u32),
    display: Display,
    /// The pixel shape, if the input states one.
    shape: Option<PixelAspect>,
}

fn encoder(
    codec: Codec,
    target: Target,
    args: &TranscodeArgs,
) -> Result<Box<dyn Encoder>, Error> {
    if codec == Codec::Av1 {
        return av1(target, args);
    }
    let settings = H264Settings {
        colour: target.display.colour,
        pixel_aspect: target.shape,
        ..h264_settings(args)
    };
    let (width, height) = target.size;
    let mut encoder = H264Encoder::new(width, height, target.frame_rate, settings)?;
    encoder.set_track(target.track);
    Ok(Box::new(encoder))
}

#[cfg(feature = "av1")]
fn av1(target: Target, args: &TranscodeArgs) -> Result<Box<dyn Encoder>, Error> {
    let (frames, units) = target.frame_rate;
    lite_encoder::codec::av1::segment::file_encoder(
        target.track,
        target.size.0,
        target.size.1,
        ((f64::from(frames) / f64::from(units)).round() as u32).max(1),
        args.video_bitrate.unwrap_or(crate::args::DEFAULT_VIDEO_BITRATE),
        target.display.colour,
        args.jobs,
    )
}

#[cfg(not(feature = "av1"))]
fn av1(_: Target, _: &TranscodeArgs) -> Result<Box<dyn Encoder>, Error> {
    unreachable!("refused by VideoStage::check")
}

/// The options as our H.264 encoder takes them; what isn't given is up to it.
fn h264_settings(args: &TranscodeArgs) -> H264Settings {
    let options = &args.h264;
    let usual = H264Settings::default();
    let limit = match (options.max_rate, options.buffer) {
        (Some(max_rate), Some(buffer)) => Some(Limit { max_rate, buffer }),
        _ => None,
    };
    let rate = match (options.quantizer, args.video_bitrate) {
        (Some(qp), _) => RateControl::Quantizer(qp),
        (None, Some(rate)) => RateControl::Bitrate {
            average: u64::from(rate.unsigned_abs()),
            limit,
        },
        (None, None) => match (options.quality, usual.rate) {
            (Some(number), _) | (None, RateControl::Quality { number, .. }) => {
                RateControl::Quality { number, limit }
            }
            (None, other) => other,
        },
    };
    H264Settings {
        rate,
        effort: options.effort.unwrap_or(usual.effort),
        profile: options.profile.unwrap_or(usual.profile),
        keyframe_interval: options.keyframe_interval.unwrap_or(usual.keyframe_interval),
        threads: args.threads,
        ..usual
    }
}

#[cfg(test)]
mod tests {
    use lite_encoder::codec::h264_encode::{Effort, Profile};

    use super::*;
    use crate::args::{parse, Command};

    fn settings(options: &[&str]) -> H264Settings {
        let line = [&["-i", "in.mp4", "-c:v", "h264"], options, &["out.mp4"]].concat();
        let line: Vec<String> = line.into_iter().map(String::from).collect();
        match parse(&line) {
            Ok(Command::Transcode(args)) => h264_settings(&args),
            other => panic!("{options:?}: {other:?}"),
        }
    }

    #[test]
    fn options_reach_the_h264_encoder() {
        let quality = |number, limit| RateControl::Quality { number, limit };
        assert_eq!(settings(&[]).rate, quality(23.0, None));
        assert_eq!(settings(&["-crf", "18.5"]).rate, quality(18.5, None));
        assert_eq!(settings(&["-qp", "30"]).rate, RateControl::Quantizer(30));
        assert_eq!((settings(&[]).threads, settings(&["-threads", "3"]).threads), (0, 3));
        let limit = Some(Limit {
            max_rate: 2_000_000,
            buffer: 4_000_000,
        });
        let line = ["-maxrate", "2M", "-bufsize", "4M"];
        assert_eq!(settings(&line).rate, quality(23.0, limit));
        let line = [&line[..], &["-b:v", "1500k"]].concat();
        let average = 1_500_000;
        assert_eq!(settings(&line).rate, RateControl::Bitrate { average, limit });

        let usual = settings(&[]);
        assert_eq!(usual.effort, Effort::Normal);
        assert_eq!((usual.profile, usual.keyframe_interval), (Profile::High, 250));
        let line = ["-preset", "veryfast", "-g", "50", "-profile:v", "main"];
        let given = settings(&line);
        assert_eq!(given.effort, Effort::Fast);
        assert_eq!((given.profile, given.keyframe_interval), (Profile::Main, 50));
    }
}
