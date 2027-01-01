//! Encoding the video track.
//!
//! This is the only place in `liteenc` that knows which video encoders there
//! are. A new one is an entry in [`VideoStage::CODECS`] and an arm in
//! [`encoder`].

use std::time::Duration;

#[cfg(feature = "av1")]
use lite_encoder::codec::av1::Av1Settings;
use lite_encoder::codec::{ffv1, prores};
use lite_encoder::codec::h264_encode::{Effort, H264Encoder, H264Settings, Limit, Profile, RateControl};
use lite_encoder::codec::h265_encode::{self, H265Encoder, H265Settings};
use lite_encoder::codec::mpeg2_encode::{self as mpeg2, Mpeg2Encoder, Mpeg2Settings};
use lite_encoder::codec::mpeg4::encoder::{self as mpeg4, Mpeg4Encoder, Mpeg4Settings};
use lite_encoder::codec::vp8_encode::{self, Vp8Encoder, Vp8Settings};
use lite_encoder::codec::vp9_encode::{self, Vp9Encoder, Vp9Settings};
use lite_encoder::filter::{Picture, PixelFormat};
use lite_encoder::media::{
    Codec, Colour, Display, Encoder, Frame, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::{Deadline, H264Options, KeyTimes, StudioOptions, TranscodeArgs};
use crate::colours;
use crate::cut::Window;
use crate::filters::{Resizer, BICUBIC};
use crate::mpeg2::Mpeg2Pictures;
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
        &[Codec::H264, Codec::H265, Codec::Vp9, Codec::Vp8, Codec::Mpeg4, Codec::Av1, Codec::Mjpeg, Codec::Png, Codec::FFV1, Codec::ProRes, Codec::Mpeg2Video, Codec::Mpeg1Video]
    } else {
        &[Codec::H264, Codec::H265, Codec::Vp9, Codec::Vp8, Codec::Mpeg4, Codec::Mjpeg, Codec::Png, Codec::FFV1, Codec::ProRes, Codec::Mpeg2Video, Codec::Mpeg1Video]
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
                caution!("`{flag}` is for H.264 and H.265 and changes nothing in {}", codec.name());
            }
        }
        let is_vpx = matches!(codec, Codec::Vp9 | Codec::Vp8);
        if let Some(flag) = args.vp9.first().filter(|_| !is_vpx) {
            caution!("`{flag}` is for VP9 and VP8 and changes nothing in {}", codec.name());
        }
        if let Some(flag) = args.vp9.first_of_vp8().filter(|_| codec != Codec::Vp8) {
            caution!("`{flag}` changes nothing in {}", codec.name());
        }
        if codec == Codec::Vp8 && args.vp9.tile_columns.is_some() {
            caution!("`-tile-columns` changes nothing in vp8, which has `-slices`");
        }
        if is_vpx {
            // What is left are those it does not have.
            let others = H264Options {
                quality: None,
                quantizer: None,
                max_rate: None,
                buffer: None,
                effort: None,
                keyframe_interval: None,
                scene_distance: None,
                ..args.h264
            };
            if let Some(flag) = others.first() {
                caution!("`{flag}` is for H.264 and H.265 and changes nothing in {}", codec.name());
            }
        }
        if codec == Codec::H265 && args.h264.profile.is_some_and(|profile| profile != Profile::Main) {
            caution!("our H.265 always has the main profile, whatever `-profile:v` says");
        }
        if matches!(codec, Codec::Mpeg4 | Codec::Mpeg2Video | Codec::Mpeg1Video) {
            let options = &args.h264;
            // These four it has as well.
            let has_rate = args.video_bitrate.is_some();
            let kept = |given: Option<u64>| given.filter(|_| !has_rate);
            let others = H264Options {
                keyframe_interval: None,
                b_pictures: None,
                max_rate: kept(options.max_rate),
                buffer: kept(options.buffer),
                ..*options
            };
            if let Some(flag) = others.first() {
                let name = codec.name();
                caution!("`{flag}` changes nothing in {name}; its quality is `-q:v` or `-b:v`");
            }
            if has_rate && args.pictures.scale.is_some() {
                caution!("`-q:v` changes nothing next to `-b:v`");
            }
        } else if args.h264.is_like_xvid {
            caution!("`-vtag xvid` is for MPEG-4 and changes nothing in {}", codec.name());
        }
        if Stills::CODECS.contains(&codec) {
            let flag = args.h264.first().or(args.video_bitrate.map(|_| "-b:v"));
            if let Some(flag) = flag {
                caution!("`{flag}` changes nothing in {}; its quality is `-q:v`", codec.name());
            }
        }
        check_studio(codec, args)?;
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
            colour: match codec {
                _ if is_still => Stills::colour(codec, colour),
                // Its files always have the range of video.
                Codec::ProRes if colour.full_range == Some(true) => Colour { full_range: Some(false), ..colour },
                _ => colour,
            },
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
            Container::Checksum(_) | Container::Avi => Box::new(Samples { track }),
            _ => Box::new(Nothing { track }),
        });
    }
    let (width, height) = target.size;
    if codec == Codec::FFV1 {
        let shape = target.shape.unwrap_or_default();
        let mut encoder = ffv1::Ffv1Encoder::new(width, height, ffv1_settings(args, shape))?;
        encoder.set_track(target.track);
        return Ok(Box::new(encoder));
    }
    if codec == Codec::ProRes {
        let settings = prores_settings(args, target.colour);
        let mut encoder = prores::ProResEncoder::new(width, height, settings)?;
        encoder.set_track(target.track);
        return Ok(Box::new(encoder));
    }
    if codec == Codec::H265 {
        let settings = H265Settings {
            colour: target.display.colour,
            pixel_aspect: target.shape,
            ..h265_settings(args)
        };
        let mut encoder = H265Encoder::new(width, height, target.frame_rate, settings)?;
        encoder.set_track(target.track);
        // The record has thirty times the level.
        say_level(args, encoder.extra_data().get(12).map(|level| level / 3));
        return Ok(Box::new(encoder));
    }
    if codec == Codec::Mpeg4 {
        let settings = Mpeg4Settings {
            colour: target.display.colour,
            pixel_aspect: target.shape.unwrap_or(PixelAspect::SQUARE),
            ..mpeg4_settings(args)
        };
        let mut encoder = Mpeg4Encoder::new(width, height, target.frame_rate, settings)?;
        encoder.set_track(target.track);
        return Ok(Box::new(encoder));
    }
    if let Codec::Mpeg1Video | Codec::Mpeg2Video = codec {
        let is_mpeg1 = codec == Codec::Mpeg1Video;
        let mut rate = target.frame_rate;
        if mpeg2::FrameRate::exactly(rate, is_mpeg1).is_none() {
            let (pictures, seconds) = mpeg2::FrameRate::nearest(rate, true);
            caution!(
                "{} has no {} pictures a second, so it says that it has {pictures}/{seconds}; -r \
                 {pictures}/{seconds} makes it true",
                codec.name(),
                (f64::from(rate.0) / f64::from(rate.1) * 1000.0).round() / 1000.0
            );
            rate = (pictures, seconds);
        }
        let settings = args.mpeg2.settings(Mpeg2Settings {
            is_mpeg1,
            colour: target.display.colour,
            pixel_aspect: target.shape.unwrap_or(PixelAspect::SQUARE),
            ..mpeg2_settings(args)
        });
        args.mpeg2.warn(args, &settings);
        let mut encoder = Mpeg2Encoder::new(width, height, rate, settings.clone())?;
        encoder.set_track(target.track);
        return Ok(Box::new(Mpeg2Pictures::new(encoder, &settings)));
    }
    if codec == Codec::Vp9 {
        let settings = Vp9Settings { colour: target.display.colour, ..vp9_settings(args) };
        let mut encoder = Vp9Encoder::new(width, height, target.frame_rate, settings)?;
        encoder.set_track(target.track);
        return Ok(Box::new(encoder));
    }
    if codec == Codec::Vp8 {
        let mut encoder = Vp8Encoder::new(width, height, target.frame_rate, vp8_settings(args))?;
        encoder.set_track(target.track);
        return Ok(Box::new(encoder));
    }
    let settings = H264Settings {
        colour: target.display.colour,
        pixel_aspect: target.shape,
        ..h264_settings(args)
    };
    let mut encoder = H264Encoder::new(width, height, target.frame_rate, settings)?;
    encoder.set_track(target.track);
    say_level(args, encoder.extra_data().get(3).copied());
    Ok(Box::new(encoder))
}

/// Say so if the level that was asked for is lower than the one `written`, the
/// lowest that the pictures and the options go with.
fn say_level(args: &TranscodeArgs, written: Option<u8>) {
    let written = written.unwrap_or(0);
    if let Some(level) = args.h264.level.filter(|&level| level < written) {
        let name = |level: u8| format!("{}.{}", level / 10, level % 10);
        caution!("these pictures need level {}, so -level {} is not kept", name(written), name(level));
    }
}

/// For checksums and AVI: every picture becomes a packet with its samples.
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

/// What decides how large the video becomes; `usual` if nothing was said.
fn rate_control(args: &TranscodeArgs, usual: RateControl) -> RateControl {
    let options = &args.h264;
    let limit = match (options.max_rate, options.buffer) {
        (Some(max_rate), Some(buffer)) => Some(Limit { max_rate, buffer }),
        _ => None,
    };
    match (options.quantizer, args.video_bitrate) {
        (Some(qp), _) => RateControl::Quantizer(qp),
        (None, Some(rate)) => RateControl::Bitrate {
            average: u64::from(rate.unsigned_abs()),
            limit,
        },
        (None, None) => match (options.quality, usual) {
            (Some(number), _) | (None, RateControl::Quality { number, .. }) => {
                RateControl::Quality { number, limit }
            }
            (None, other) => other,
        },
    }
}

/// The options as our H.264 encoder takes them; what isn't given is up to it.
fn h264_settings(args: &TranscodeArgs) -> H264Settings {
    let options = &args.h264;
    let usual = H264Settings::default();
    H264Settings {
        rate: rate_control(args, usual.rate),
        effort: options.effort.unwrap_or(usual.effort),
        profile: options.profile.unwrap_or(usual.profile),
        keyframe_interval: options.keyframe_interval.unwrap_or(usual.keyframe_interval),
        scene_distance: options.scene_distance.unwrap_or(usual.scene_distance),
        threads: args.threads,
        // It is at its best with 3, so more than that is as many as there can
        // be.
        b_pictures: options.b_pictures.map(|count| count.min(3)),
        references: options.references,
        cabac: !options.no_cabac,
        ..usual
    }
}

/// The same for H.265.
fn h265_settings(args: &TranscodeArgs) -> H265Settings {
    let options = &args.h264;
    let usual = H265Settings::default();
    H265Settings {
        rate: rate_control(args, usual.rate),
        effort: match options.effort {
            Some(Effort::Fast) => h265_encode::Effort::Fast,
            Some(Effort::Normal) => h265_encode::Effort::Normal,
            Some(Effort::Slow) => h265_encode::Effort::Slow,
            None => usual.effort,
        },
        keyframe_interval: options.keyframe_interval.unwrap_or(usual.keyframe_interval),
        scene_distance: options.scene_distance.unwrap_or(usual.scene_distance),
        threads: args.threads,
        b_pictures: options.b_pictures.map(|count| count.min(7)),
        references: options.references,
        // Every container has them in front of the pictures, or its writer
        // puts them there. MP4 files are only `hvc1` without more of them.
        repeats_parameter_sets: false,
        ..usual
    }
}

/// The same for MPEG-4 Part 2.
fn mpeg4_settings(args: &TranscodeArgs) -> Mpeg4Settings {
    let options = &args.h264;
    let usual = Mpeg4Settings::default();
    let limit = match (options.max_rate, options.buffer) {
        (Some(max_rate), Some(buffer)) => Some(Limit { max_rate, buffer }),
        _ => None,
    };
    Mpeg4Settings {
        rate: match (args.video_bitrate, args.pictures.scale) {
            (Some(rate), _) => mpeg4::Rate::Average { bits: rate.unsigned_abs().into(), limit },
            (None, Some(scale)) => mpeg4::Rate::Scale(scale),
            (None, None) => usual.rate,
        },
        keyframe_interval: options.keyframe_interval.unwrap_or(usual.keyframe_interval),
        // As in ffmpeg. Many of the old players that need this codec cannot play
        // them.
        b_pictures: options.b_pictures.map_or(0, |count| count.min(4)),
        threads: args.threads,
        has_quarter_samples: options.has_quarter_samples,
        is_like_xvid: options.is_like_xvid,
        ..usual
    }
}

/// The same for MPEG-2 and MPEG-1.
fn mpeg2_settings(args: &TranscodeArgs) -> Mpeg2Settings {
    let options = &args.h264;
    let usual = Mpeg2Settings::default();
    let limit = match (options.max_rate, options.buffer) {
        (Some(max_rate), Some(buffer)) => Some(mpeg2::Limit { max_rate, buffer }),
        _ => None,
    };
    Mpeg2Settings {
        rate: match (args.video_bitrate, args.pictures.scale) {
            (Some(rate), _) => mpeg2::Rate::Average { bits: rate.unsigned_abs().into(), limit },
            (None, Some(scale)) => mpeg2::Rate::Scale(scale),
            // As much as there is room for.
            (None, None) => limit.map_or(usual.rate, |limit| mpeg2::Rate::Average {
                bits: limit.max_rate,
                limit: Some(limit),
            }),
        },
        keyframe_interval: options.keyframe_interval.unwrap_or(usual.keyframe_interval),
        // Every player can show them.
        b_pictures: options.b_pictures.map_or(2, |count| count.min(4)),
        threads: args.threads,
        ..usual
    }
}

/// The same for VP9, which has libvpx's names for some of them.
fn vp9_settings(args: &TranscodeArgs) -> Vp9Settings {
    use vp9_encode::{Effort as Vp9Effort, Limit, RateControl};
    let (options, own) = (&args.h264, &args.vp9);
    let usual = Vp9Settings::default();
    let limit = match (options.max_rate, options.buffer) {
        (Some(max_rate), Some(buffer)) => Some(Limit { max_rate, buffer }),
        _ => None,
    };
    let average = args.video_bitrate.map(|rate| u64::from(rate.unsigned_abs()));
    let rate = match (options.quantizer, options.quality, average) {
        (Some(quantizer), ..) => RateControl::Quantizer(quantizer),
        (_, Some(number), most) => RateControl::Quality { number, most, limit },
        (_, None, Some(average)) => RateControl::Bitrate { average, limit },
        (_, None, None) => match usual.rate {
            RateControl::Quality { number, most, .. } => RateControl::Quality { number, most, limit },
            other => other,
        },
    };
    let is_live = own.deadline == Some(Deadline::Realtime);
    let effort = match (options.effort, own.deadline, own.speed) {
        (Some(Effort::Fast), ..) | (_, Some(Deadline::Realtime), _) => Vp9Effort::Fast,
        (Some(Effort::Normal), ..) => Vp9Effort::Normal,
        (Some(Effort::Slow), ..) | (_, Some(Deadline::Best), _) | (_, _, Some(0 | 1)) => Vp9Effort::Slow,
        (_, _, Some(2 | 3)) => Vp9Effort::Normal,
        (_, _, Some(_)) => Vp9Effort::Fast,
        (_, _, None) => usual.effort,
    };
    Vp9Settings {
        rate,
        effort,
        keyframe_interval: options.keyframe_interval.unwrap_or(usual.keyframe_interval),
        scene_distance: options.scene_distance.unwrap_or(usual.scene_distance),
        group: own.lag.or(is_live.then_some(0)).map(|lag| lag.clamp(1, 16) as u8).or(usual.group),
        tile_columns: own.tile_columns.or(usual.tile_columns),
        threads: args.threads,
        ..usual
    }
}

/// The same for VP8.
fn vp8_settings(args: &TranscodeArgs) -> Vp8Settings {
    use vp8_encode::{Effort as Vp8Effort, Limit, RateControl};
    // It takes nearly the same options, and both have the same scales for them.
    let own = args.vp9;
    let vp9 = vp9_settings(args);
    let limit = |limit: Option<vp9_encode::Limit>| {
        limit.map(|vp9_encode::Limit { max_rate, buffer }| Limit { max_rate, buffer })
    };
    let usual = Vp8Settings::default();
    // A file of this kind has one time for each packet and no other, so there is no
    // place for a picture that is not shown.
    let is_avi = output_container(args).is_ok_and(|container| container == Container::Avi);
    let has_hidden = own.hidden != Some(false) && !is_avi;
    Vp8Settings {
        rate: match vp9.rate {
            vp9_encode::RateControl::Quantizer(quantizer) => RateControl::Quantizer(quantizer),
            vp9_encode::RateControl::Quality { number, most, limit: buffer } => {
                RateControl::Quality { number, most, limit: limit(buffer) }
            }
            vp9_encode::RateControl::Bitrate { average, limit: buffer } => {
                RateControl::Bitrate { average, limit: limit(buffer) }
            }
        },
        quantizers: (own.finest.unwrap_or(usual.quantizers.0), own.coarsest.unwrap_or(usual.quantizers.1)),
        effort: match vp9.effort {
            vp9_encode::Effort::Fast => Vp8Effort::Fast,
            vp9_encode::Effort::Normal => Vp8Effort::Normal,
            vp9_encode::Effort::Slow => Vp8Effort::Slow,
        },
        keyframe_interval: vp9.keyframe_interval,
        scene_distance: vp9.scene_distance,
        group: if has_hidden { vp9.group.or(usual.group) } else { Some(1) },
        partitions: args.studio.slices.map(|slices| slices.ilog2().min(3) as u8).or(usual.partitions),
        threads: args.threads,
    }
}

/// Say which options do not matter to FFV1 and ProRes, and which of theirs do not
/// matter to other codecs.
fn check_studio(codec: Codec, args: &TranscodeArgs) -> Result<(), Failure> {
    let name = codec.name();
    let StudioOptions { profile, bits_per_mb, .. } = args.studio;
    // VP8 has a use for the slices too.
    let slices = args.studio.slices.filter(|_| codec != Codec::Vp8);
    let for_ffv1 = StudioOptions { bits_per_mb: None, slices, ..args.studio };
    if let Some(flag) = for_ffv1.first().filter(|_| codec != Codec::FFV1) {
        caution!("`{flag}` is for FFV1 and changes nothing in {name}");
    }
    if bits_per_mb.is_some() && codec != Codec::ProRes {
        caution!("`-bits_per_mb` is for ProRes and changes nothing in {name}");
    }
    match codec {
        Codec::H264 | Codec::H265 if profile.is_some() => {
            return Err(Failure::unsupported("this `-profile:v` is one of ProRes; here it is baseline, main or high"));
        }
        Codec::Vp9 if profile.is_some_and(|profile| profile != prores::Profile::Proxy) => {
            return Err(Failure::unsupported("our VP9 has 8 bits, which is `-profile:v 0`"));
        }
        Codec::ProRes if args.h264.profile.is_some() => {
            return Err(Failure::unsupported("`-profile:v` is proxy, lt, standard or hq in prores"));
        }
        _ => {}
    }

    let mut others = H264Options { profile: None, ..args.h264 };
    let rate = args.video_bitrate.map(|_| "-b:v");
    if codec == Codec::FFV1 {
        (others.keyframe_interval, others.level) = (None, None);
        if let Some(flag) = others.first().or(rate).or(args.pictures.scale.map(|_| "-q:v")) {
            caution!("`{flag}` changes nothing in ffv1, which keeps every sample as it is");
        }
        if args.h264.level.is_some_and(|level| level != 30) {
            caution!("our FFV1 always has version 3, whatever `-level` says");
        }
        if args.studio.has_plain_coder == Some(true) {
            caution!("our FFV1 always has the range coder, as with `-coder 1`");
        }
    }
    if codec == Codec::ProRes {
        // All its pictures are key pictures, whatever these say.
        (others.keyframe_interval, others.b_pictures, others.scene_distance) = (None, None, None);
        if let Some(flag) = others.first().or(rate) {
            caution!("`{flag}` changes nothing in prores; its size goes with `-profile:v`");
        }
    }
    Ok(())
}

/// `colour` is that of the pictures.
fn prores_settings(args: &TranscodeArgs, colour: Colour) -> prores::Settings {
    prores::Settings {
        profile: args.studio.profile.unwrap_or_default(),
        bits_per_mb: args.studio.bits_per_mb,
        quantizer: args.pictures.scale.map(|scale| scale.max(1)),
        colour,
        threads: args.threads,
    }
}

fn ffv1_settings(args: &TranscodeArgs, pixel_aspect: PixelAspect) -> ffv1::Settings {
    let usual = ffv1::Settings::default();
    ffv1::Settings {
        wide_context: args.studio.has_wide_context.unwrap_or(usual.wide_context),
        keyframe_interval: args.h264.keyframe_interval.unwrap_or(usual.keyframe_interval),
        slices: args.studio.slices,
        has_crc: args.studio.has_crc.unwrap_or(usual.has_crc),
        pixel_aspect,
        threads: args.threads,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{parse, Command};

    fn arguments(codec: &str, options: &[&str]) -> TranscodeArgs {
        let line = [&["-i", "in.mp4", "-c:v", codec], options, &["out.mp4"]].concat();
        let line: Vec<String> = line.into_iter().map(String::from).collect();
        match parse(&line) {
            Ok(Command::Transcode(args)) => args,
            other => panic!("{options:?}: {other:?}"),
        }
    }

    fn settings(options: &[&str]) -> H264Settings {
        h264_settings(&arguments("h264", options))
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

    #[test]
    fn options_reach_the_h265_encoder() {
        let settings = |options: &[&str]| h265_settings(&arguments("libx265", options));
        let usual = settings(&[]);
        assert_eq!(usual.rate, RateControl::Quality { number: 28.0, limit: None });
        assert_eq!((usual.effort, usual.keyframe_interval), (h265_encode::Effort::Normal, 250));
        assert_eq!((usual.b_pictures, usual.references), (None, None));
        let given = settings(&["-preset", "slow", "-g", "50", "-bf", "5", "-refs", "2", "-threads", "3"]);
        assert_eq!((given.effort, given.keyframe_interval), (h265_encode::Effort::Slow, 50));
        assert_eq!((given.b_pictures, given.references, given.threads), (Some(5), Some(2), 3));
        let limit = Some(Limit { max_rate: 2_000_000, buffer: 4_000_000 });
        let given = settings(&["-b:v", "1500k", "-maxrate", "2M", "-bufsize", "4M"]);
        assert_eq!(given.rate, RateControl::Bitrate { average: 1_500_000, limit });

        // As many as each of them makes.
        assert_eq!(settings(&["-bf", "16"]).b_pictures, Some(7));
        assert_eq!(h264_settings(&arguments("h264", &["-bf", "16"])).b_pictures, Some(3));
    }

    #[test]
    fn options_reach_the_mpeg4_encoder() {
        let settings = |options: &[&str]| mpeg4_settings(&arguments("mpeg4", options));
        let usual = settings(&[]);
        assert_eq!((usual.rate, usual.b_pictures), (mpeg4::Rate::Scale(4), 0));
        assert_eq!((usual.keyframe_interval, usual.is_like_xvid), (250, false));
        let given = settings(&["-q:v", "7", "-g", "50", "-bf", "2", "-threads", "3", "-vtag", "xvid"]);
        assert_eq!((given.rate, given.b_pictures), (mpeg4::Rate::Scale(7), 2));
        assert_eq!((given.keyframe_interval, given.threads, given.is_like_xvid), (50, 3, true));
        let limit = Some(Limit { max_rate: 2_000_000, buffer: 4_000_000 });
        let given = settings(&["-b:v", "1500k", "-maxrate", "2M", "-bufsize", "4M", "-bf", "16"]);
        assert_eq!(given.rate, mpeg4::Rate::Average { bits: 1_500_000, limit });
        // As many as it makes.
        assert_eq!(given.b_pictures, 4);
        assert!(settings(&["-flags", "+mv4+qpel"]).has_quarter_samples);
        assert!(!settings(&["-flags", "+qpel", "-flags", "-qpel"]).has_quarter_samples);
        assert!(!given.has_quarter_samples && !given.is_like_xvid);
        assert!(mpeg4_settings(&arguments("libxvid", &[])).is_like_xvid);
    }

    #[test]
    fn options_reach_the_vp9_encoder() {
        use vp9_encode::{Effort, Limit, RateControl};
        let settings = |options: &[&str]| vp9_settings(&arguments("libvpx-vp9", options));
        let usual = settings(&[]);
        assert_eq!(usual.rate, RateControl::Quality { number: 32.0, most: None, limit: None });
        assert_eq!((usual.effort, usual.keyframe_interval, usual.group), (Effort::Normal, 250, None));

        // The command that is recommended for libvpx.
        let given = settings(&[
            "-b:v", "1024k", "-minrate", "512k", "-maxrate", "1485k", "-tile-columns", "2", "-g", "240", "-threads", "8",
            "-quality", "good", "-crf", "32", "-speed", "4",
        ]);
        let limit = Some(Limit { max_rate: 1_485_000, buffer: 6 * 1_485_000 });
        assert_eq!(given.rate, RateControl::Quality { number: 32.0, most: Some(1_024_000), limit });
        assert_eq!((given.effort, given.keyframe_interval, given.threads), (Effort::Fast, 240, 8));
        assert_eq!((given.tile_columns, given.group), (Some(2), None));

        let rate = |options: &[&str]| settings(options).rate;
        assert_eq!(rate(&["-crf", "60", "-b:v", "0"]), RateControl::Quality { number: 60.0, most: None, limit: None });
        assert_eq!(rate(&["-b:v", "2M"]), RateControl::Bitrate { average: 2_000_000, limit: None });
        assert_eq!(rate(&["-qp", "40"]), RateControl::Quantizer(40));

        let effort = |options: &[&str]| settings(options).effort;
        for (options, wanted) in [
            (&["-cpu-used", "0"][..], Effort::Slow),
            (&["-deadline", "good", "-cpu-used", "-2"], Effort::Normal),
            (&["-speed", "5"], Effort::Fast),
            (&["-deadline", "best"], Effort::Slow),
            (&["-preset", "slow", "-cpu-used", "8"], Effort::Slow),
        ] {
            assert_eq!(effort(options), wanted, "{options:?}");
        }
        let live = settings(&["-deadline", "realtime"]);
        assert_eq!((live.effort, live.group), (Effort::Fast, Some(1)));
        let group = |lag| settings(&["-lag-in-frames", lag]).group;
        assert_eq!([group("0"), group("7"), group("25")], [Some(1), Some(7), Some(16)]);
    }

    #[test]
    fn options_reach_the_vp8_encoder() {
        use vp8_encode::{Effort, Limit, RateControl};
        let settings = |options: &[&str]| vp8_settings(&arguments("libvpx", options));
        let usual = settings(&[]);
        assert_eq!(usual.rate, RateControl::Quality { number: 32.0, most: None, limit: None });
        assert_eq!((usual.effort, usual.quantizers, usual.group), (Effort::Normal, (0, 63), None));

        let given = settings(&[
            "-crf", "10", "-b:v", "1M", "-maxrate", "2M", "-bufsize", "4M", "-qmin", "4", "-qmax", "50", "-g", "120",
            "-deadline", "good", "-cpu-used", "4", "-auto-alt-ref", "1", "-lag-in-frames", "25", "-slices", "4",
        ]);
        let limit = Some(Limit { max_rate: 2_000_000, buffer: 4_000_000 });
        assert_eq!(given.rate, RateControl::Quality { number: 10.0, most: Some(1_000_000), limit });
        assert_eq!((given.quantizers, given.keyframe_interval, given.effort), ((4, 50), 120, Effort::Fast));
        assert_eq!((given.group, given.partitions), (Some(16), Some(2)));
        assert_eq!(settings(&["-auto-alt-ref", "0", "-lag-in-frames", "25"]).group, Some(1));
        assert_eq!(settings(&["-f", "avi"]).group, Some(1));
        assert_eq!(settings(&["-b:v", "2M"]).rate, RateControl::Bitrate { average: 2_000_000, limit: None });
    }

    #[test]
    fn options_reach_the_ffv1_encoder() {
        let settings = |options: &[&str]| {
            ffv1_settings(&arguments("ffv1", options), PixelAspect::SQUARE)
        };
        assert_eq!(settings(&[]), ffv1::Settings::default());
        // What archives take.
        let line = ["-level", "3", "-coder", "1", "-context", "1", "-g", "1", "-slices", "24", "-slicecrc", "1"];
        let expected = ffv1::Settings {
            wide_context: true,
            keyframe_interval: 1,
            slices: Some(24),
            ..ffv1::Settings::default()
        };
        assert_eq!(settings(&line), expected);
        assert!(!settings(&["-slicecrc", "0"]).has_crc);
        assert!(!h264_settings(&arguments("h264", &["-coder", "0"])).cabac);
    }

    #[test]
    fn options_reach_the_prores_encoder() {
        let settings = |options: &[&str]| {
            prores_settings(&arguments("prores_ks", options), Colour::default())
        };
        assert_eq!(settings(&[]), prores::Settings::default());
        // As one finds it everywhere.
        let line = ["-profile:v", "3", "-vendor", "apl0", "-bits_per_mb", "8000", "-pix_fmt", "yuv422p10le"];
        let expected = prores::Settings {
            profile: prores::Profile::High,
            bits_per_mb: Some(8000),
            ..prores::Settings::default()
        };
        assert_eq!(settings(&line), expected);
        for (name, number, profile) in [("proxy", "0", 0), ("lt", "1", 1), ("standard", "2", 2), ("hq", "3", 3)] {
            for name in [name, number] {
                assert_eq!(settings(&["-profile:v", name]).profile, prores::Profile::ALL[profile]);
            }
        }
        assert_eq!(settings(&["-q:v", "9", "-threads", "3"]).quantizer, Some(9));

        let check = |codec, options: &[&str]| check_studio(codec, &arguments("h264", options)).is_ok();
        assert!(check(Codec::ProRes, &["-profile:v", "hq"]) && check(Codec::Vp9, &["-profile:v", "0"]));
        assert!(!check(Codec::Vp9, &["-profile:v", "2"]) && !check(Codec::H264, &["-profile:v", "2"]));
        assert!(!check(Codec::ProRes, &["-profile:v", "main"]) && check(Codec::H264, &["-profile:v", "main"]));
    }
}
