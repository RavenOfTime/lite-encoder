//! Encoding the video track.
//!
//! This is the only place in `liteenc` that knows which video encoders there
//! are. A new one is an entry in [`VideoStage::CODECS`] and an arm in
//! [`encoder`].

use std::time::Duration;

#[cfg(feature = "av1")]
use lite_encoder::codec::av1::Av1Settings;
use lite_encoder::codec::h264_encode::{H264Encoder, H264Settings, Limit, RateControl};
use lite_encoder::filter::{Picture, PixelFormat};
use lite_encoder::media::{
    Codec, Colour, Display, Encoder, Frame, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::{H264Options, KeyTimes, TranscodeArgs};
use crate::colours;
use crate::cut::Window;
use crate::filters::{Resizer, BICUBIC};
use crate::run::{check_writable, output_container, Failure};
use crate::say::caution;
use crate::stills::Stills;
use crate::video::{Pictures, VideoDecoder};

/// The first video track on its way from packets to packets.
pub struct VideoStage {
    track: Track,
    pictures: Pictures,
    /// Keeps all pictures at the size the output has. A stream may change its
    /// size on the way, as recorded video calls do.
    size: Resizer,
    encoder: Box<dyn Encoder>,
    keys: Keys,
    frame_rate: (u32, u32),
}

/// Which pictures have to be key pictures.
struct Keys {
    times: Option<KeyTimes>,
    /// How many of them were reached.
    reached: u32,
    /// How much later everything is than in the output.
    room: Duration,
}

impl Keys {
    /// Whether the picture with this time is the first at or after one of them.
    fn is_next(&mut self, time: Duration) -> bool {
        let time = time.saturating_sub(self.room);
        let is_due = |reached: u32| match &self.times {
            None => false,
            Some(KeyTimes::At(times)) => times.get(reached as usize).is_some_and(|key| *key <= time),
            Some(KeyTimes::Every(every)) => every.checked_mul(reached).is_some_and(|key| key <= time),
        };
        let is_next = is_due(self.reached);
        while is_due(self.reached) {
            self.reached += 1;
        }
        is_next
    }
}

impl VideoStage {
    /// The codecs [`VideoStage::new`] can make.
    pub const CODECS: &'static [Codec] = if cfg!(feature = "av1") {
        &[Codec::H264, Codec::Av1, Codec::Mjpeg, Codec::Png]
    } else {
        &[Codec::H264, Codec::Mjpeg, Codec::Png]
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
        if codec == Codec::Av1 {
            let others = H264Options { quality: None, ..args.h264 };
            let flag = others.first().or(args.key_times.as_ref().map(|_| "-force_key_frames"));
            if let Some(flag) = flag {
                caution!("`{flag}` is for H.264 and changes nothing in {}", codec.name());
            }
        }
        if Stills::CODECS.contains(&codec) {
            let flag = args.h264.first().or(args.video_bitrate.map(|_| "-b:v"));
            if let Some(flag) = flag {
                caution!("`{flag}` changes nothing in {}; its quality is `-q:v`", codec.name());
            }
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
        let colour = colours::settle(VideoDecoder::colour(video), args.colour);
        let colour = colour.map_err(Failure::unsupported)?;
        let is_still = Stills::CODECS.contains(&codec);
        let display = Display {
            // The pictures themselves are turned, so players must not.
            rotation: Rotation::None,
            colour: if is_still { Stills::colour(codec, colour) } else { colour },
            pixel_aspect: shape.pixels.unwrap_or(PixelAspect::SQUARE),
        };
        let frame_rate = pictures.rate().unwrap_or(frame_rate);
        let target = Target {
            track: video.id,
            size: shape.size,
            frame_rate,
            display,
            colour,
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
            frame_rate,
            keys: Keys { times: args.key_times.clone(), reached: 0, room: window.from },
        })
    }

    /// Pictures, and the seconds they take.
    pub fn frame_rate(&self) -> (u32, u32) {
        self.frame_rate
    }

    /// The track as it goes into the output.
    pub fn output_track(&self) -> Track {
        self.track.clone()
    }

    /// Say that the packets will come with times later by `room` than they have
    /// in the input. Call it before the first one.
    pub fn move_back(&mut self, room: Duration) -> Result<(), Failure> {
        self.keys.room += room;
        self.pictures.move_back(room)
    }

    pub fn push(&mut self, packet: &Packet) -> Result<Vec<Packet>, Failure> {
        let mut packets = Vec::new();
        self.pictures.push(packet, &mut |frame| {
            let is_key = self.keys.is_next(frame.pts) && self.track.codec != Codec::Av1;
            let frame = self.size.fit_frame(frame)?;
            packets.extend(match is_key {
                true => self.encoder.encode_keyframe(&frame)?,
                false => self.encoder.encode(&frame)?,
            });
            Ok(())
        })?;
        Ok(packets)
    }

    /// The packets that are left after the last one was given.
    pub fn finish(&mut self) -> Result<Vec<Packet>, Failure> {
        let mut packets = Vec::new();
        self.pictures.finish(&mut |frame| {
            let is_key = self.keys.is_next(frame.pts) && self.track.codec != Codec::Av1;
            let frame = self.size.fit_frame(frame)?;
            packets.extend(match is_key {
                true => self.encoder.encode_keyframe(&frame)?,
                false => self.encoder.encode(&frame)?,
            });
            Ok(())
        })?;
        if let Some(warning) = self.pictures.warning() {
            caution!("{warning}");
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
    /// That of the pictures. JPEG makes another one of it.
    colour: Colour,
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
    if Stills::CODECS.contains(&codec) {
        let Target { track, colour, shape, .. } = target;
        let quality = args.pictures.scale;
        return Ok(Box::new(Stills::new(track, codec, colour, shape, quality, args.threads)));
    }
    if matches!(codec, Codec::RawVideo(_)) {
        let track = target.track;
        return Ok(match output_container(args).map_err(|error| Error::Encode(error.message))? {
            Container::Checksum(_) => Box::new(Samples { track }),
            _ => Box::new(Nothing { track }),
        });
    }
    let settings = H264Settings {
        colour: target.display.colour,
        pixel_aspect: target.shape,
        ..h264_settings(args)
    };
    let (width, height) = target.size;
    let mut encoder = H264Encoder::new(width, height, target.frame_rate, settings)?;
    encoder.set_track(target.track);
    // The lowest level that the pictures and the options go with.
    let written = encoder.extra_data().get(3).copied().unwrap_or(0);
    if let Some(level) = args.h264.level.filter(|&level| level < written) {
        let name = |level: u8| format!("{}.{}", level / 10, level % 10);
        caution!("these pictures need level {}, so -level {} is not kept", name(written), name(level));
    }
    Ok(Box::new(encoder))
}

/// For checksums: every picture becomes a packet with its samples.
struct Samples {
    track: TrackId,
}

impl Encoder for Samples {
    fn codec(&self) -> Codec {
        Codec::RawVideo(PixelFormat::Yuv420p)
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        let data = Picture::from(frame.clone()).to_raw()?.into();
        Ok(vec![Packet { track: self.track, pts: frame.pts, keyframe: true, data }])
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode(frame)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        Ok(Vec::new())
    }

    fn extra_data(&self) -> Vec<u8> {
        Vec::new()
    }
}

/// For `-f null`: every picture becomes a packet without bytes.
struct Nothing {
    track: TrackId,
}

impl Encoder for Nothing {
    fn codec(&self) -> Codec {
        Codec::RawVideo(PixelFormat::Yuv420p)
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        let data = Default::default();
        Ok(vec![Packet { track: self.track, pts: frame.pts, keyframe: true, data }])
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode(frame)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        Ok(Vec::new())
    }

    fn extra_data(&self) -> Vec<u8> {
        Vec::new()
    }
}

#[cfg(feature = "av1")]
fn av1(target: Target, args: &TranscodeArgs) -> Result<Box<dyn Encoder>, Error> {
    let (frames, units) = target.frame_rate;
    // The scale of libaom and SVT-AV1 goes from 0 to 63, the quantizer index to
    // 255.
    let quantizer = args.h264.quality.map(|quality| (quality * 4.0).round().min(255.0) as u8);
    let bitrate = match (args.video_bitrate, quantizer) {
        (Some(bitrate), _) => bitrate,
        (None, Some(_)) => 0,
        (None, None) => crate::args::DEFAULT_VIDEO_BITRATE,
    };
    let usual = Av1Settings::default();
    let settings = Av1Settings {
        colour: target.display.colour,
        quantizer: quantizer.unwrap_or(usual.quantizer),
        ..usual
    };
    lite_encoder::codec::av1::segment::file_encoder(
        target.track,
        target.size.0,
        target.size.1,
        ((f64::from(frames) / f64::from(units)).round() as u32).max(1),
        bitrate,
        settings,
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
        scene_distance: options.scene_distance.unwrap_or(usual.scene_distance),
        threads: args.threads,
        b_pictures: options.b_pictures,
        references: options.references,
        cabac: !options.no_cabac,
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
