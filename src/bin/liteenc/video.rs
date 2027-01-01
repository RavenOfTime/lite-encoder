//! Decoding a video track, whatever its codec and framing.
//!
//! This is the only place in `liteenc` that knows which codecs can be
//! decoded. A new decoder is one more [`VideoDecoder`] variant and its arms.

use std::collections::VecDeque;
use std::ops::Range;
use std::time::Duration;

use h264_reader::nal::sps::SeqParameterSet;
use h264_reader::nal::{Nal, RefNal};

use bytes::Bytes;

use lite_encoder::codec::av1_decode::sequence::SequenceHeader;
use lite_encoder::codec::av1_decode::{Av1Decoder, Av1Frame, ChromaFormat, HeaderWalker, Planes};
use lite_encoder::codec::h264::{annexb, avcc, decoder, info as h264_info};
use lite_encoder::codec::h265::frontend::{self, AnyFrame};
use lite_encoder::codec::h265::nal::NalHeader;
use lite_encoder::codec::h265::{hvcc, info as hevc_info};
use lite_encoder::codec::jpeg::{MjpegDecoder, YuvKind};
use lite_encoder::codec::mpeg2::{self, header::Sequence};
use lite_encoder::codec::still::StillKind;
use lite_encoder::codec::{ffv1, mpeg4, prores, theora, vp8, vp9};
use lite_encoder::demux::images::{StillImage, FRAME_COLOUR};
use lite_encoder::filter::{self, Picture, PixelFormat, ScaleJob, Scaler};
use lite_encoder::media::{
    Codec, Colour, Decoder, Display, Frame, Packet, PixelAspect, Rotation, Track, TrackKind,
};
use lite_encoder::Error;

use crate::args::TranscodeArgs;
use crate::cut::Window;
use crate::filters::{self, Chain, Filter, Shape, Take, BICUBIC};
use crate::run::Failure;

/// The decoder for one video track. Takes the track's packets as the demuxer
/// returns them and gives back pictures in display order, each with the time
/// of the packet it came from.
pub enum VideoDecoder {
    H264(Box<decoder::Frontend>, SourceFraming),
    H265(Box<frontend::Frontend>, SourceFraming),
    /// VP8 and Theora.
    Lenient(Box<Lenient>),
    Vp9(Box<vp9::frontend::Frontend>),
    Mpeg4(Box<mpeg4::decoder::Frontend>),
    /// MPEG-1 too.
    Mpeg2(Box<mpeg2::decoder::Frontend>),
    Av1(Box<Av1Decoder>),
    Ffv1(Box<ffv1::Frontend>),
    ProRes(Box<prores::Frontend>),
    /// Pictures as they are, and what makes 8-bit 4:2:0 of any others.
    Raw(PixelFormat, (u32, u32), Option<Box<Scaler>>),
    /// Each packet is a picture. There is a decoder for JPEG only, which can
    /// need what an earlier packet had.
    Still(Option<Box<MjpegDecoder>>, Repeated),
}

/// A decoder without the frames that cannot be decoded. Recorded calls and
/// broadcasts often lack some or have damaged ones; the decoder then goes on from
/// the last good one, as players do.
pub struct Lenient {
    frontend: Frontend,
    has_pictures: bool,
    /// How many frames were left out, and what was wrong with the first.
    lost: u64,
    reason: Option<Error>,
}

enum Frontend {
    Vp8(vp8::frontend::Frontend),
    Theora(theora::Frontend),
}

impl Frontend {
    fn decode(&mut self, pkt: &Packet) -> Result<Vec<Frame>, Error> {
        match self {
            Frontend::Vp8(frontend) => frontend.decode_packet(&pkt.data, pkt.pts),
            Frontend::Theora(frontend) => Decoder::decode(frontend, pkt),
        }
    }

    fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        match self {
            Frontend::Vp8(frontend) => frontend.flush(),
            Frontend::Theora(frontend) => Decoder::flush(frontend),
        }
    }
}

impl Lenient {
    fn new(frontend: Frontend) -> Self {
        Lenient { frontend, has_pictures: false, lost: 0, reason: None }
    }

    fn decode(&mut self, pkt: &Packet) -> Vec<Frame> {
        let result = self.frontend.decode(pkt);
        self.good(result).unwrap_or_default()
    }

    /// An error if there was not a single good frame.
    fn flush(&mut self) -> Result<Vec<Frame>, Failure> {
        let frames = loop {
            let result = self.frontend.flush();
            if let Some(frames) = self.good(result) {
                break frames;
            }
        };
        match self.reason.take() {
            Some(reason) if !self.has_pictures => Err(reason.into()),
            reason => {
                self.reason = reason;
                Ok(frames)
            }
        }
    }

    fn good(&mut self, result: Result<Vec<Frame>, Error>) -> Option<Vec<Frame>> {
        match result {
            Ok(frames) => {
                self.has_pictures |= !frames.is_empty();
                Some(frames)
            }
            Err(error) => {
                self.lost += 1;
                self.reason.get_or_insert(error);
                None
            }
        }
    }

    fn warning(&self) -> Option<String> {
        let reason = self.reason.as_ref()?;
        Some(match self.lost {
            1 => format!("1 picture could not be decoded and was left out: {reason}"),
            lost => format!(
                "{lost} pictures could not be decoded and were left out, the first of them: {reason}"
            ),
        })
    }
}

/// The last packet that was a picture of its own. A still picture under music
/// comes as the same packet thousands of times.
#[derive(Default)]
pub struct Repeated {
    data: Bytes,
    /// Kept once the packet has come twice.
    frame: Option<Frame>,
}

impl Repeated {
    fn frame(
        &mut self,
        pkt: &Packet,
        decode: impl FnOnce() -> Result<Frame, Failure>,
    ) -> Result<Frame, Failure> {
        let is_same = !pkt.data.is_empty() && self.data == pkt.data;
        if let (true, Some(frame)) = (is_same, &self.frame) {
            return Ok(Frame { pts: pkt.pts, ..frame.clone() });
        }
        let frame = decode()?;
        self.data = pkt.data.clone();
        self.frame = is_same.then(|| frame.clone());
        Ok(frame)
    }
}

impl VideoDecoder {
    /// The codecs [`VideoDecoder::new`] takes.
    pub const CODECS: &'static [Codec] = &[
        Codec::H264,
        Codec::H265,
        Codec::Vp8,
        Codec::Vp9,
        Codec::Mpeg1Video,
        Codec::Mpeg2Video,
        Codec::Mpeg4,
        Codec::Av1,
        Codec::THEORA,
        Codec::FFV1,
        Codec::ProRes,
        Codec::Mjpeg,
        Codec::Png,
        Codec::Gif,
        Codec::Bmp,
        Codec::Webp,
        Codec::Still(StillKind::Ppm),
        Codec::Still(StillKind::Pgm),
        Codec::Still(StillKind::Pbm),
        Codec::Still(StillKind::Pam),
        Codec::Still(StillKind::Pfm),
        Codec::Still(StillKind::Tga),
        Codec::Still(StillKind::Tiff),
        Codec::Still(StillKind::Qoi),
        Codec::Still(StillKind::Icon),
        Codec::Still(StillKind::Pcx),
        Codec::Still(StillKind::Sgi),
        Codec::Still(StillKind::Sun),
        Codec::Still(StillKind::Psd),
        Codec::Still(StillKind::Heif),
    ];

    /// Refuse a track that cannot be decoded, going by its codec and its
    /// parameter sets.
    pub fn check(track: &Track) -> Result<(), Failure> {
        match track.codec {
            Codec::H264 | Codec::Vp8 | Codec::Vp9 | Codec::ProRes | Codec::RawVideo(_) => Ok(()),
            Codec::Mpeg1Video | Codec::Mpeg2Video => Ok(()),
            // Before version 3 the first packet has the setup record.
            Codec::FFV1 if track.extra_data.is_empty() => Ok(()),
            Codec::FFV1 => match ffv1::Config::from_record(&track.extra_data) {
                Ok(_) => Ok(()),
                Err(error) => Err(Failure::unsupported(format!("cannot decode ffv1: {error}"))),
            },
            Codec::THEORA => match theora::Headers::from_setup_data(&track.extra_data) {
                Ok(_) => Ok(()),
                Err(error) => Err(Failure::unsupported(format!("cannot decode theora: {error}"))),
            },
            Codec::Mpeg4 => match mpeg4::stream::unsupported(&track.extra_data) {
                Some(what) => Err(Failure::unsupported(format!("cannot decode mpeg4 with {what}"))),
                None => Ok(()),
            },
            codec if codec.is_picture() => Ok(()),
            Codec::Av1 => match av1_sequence(track) {
                // What the file leaves out shows with the first picture.
                None => Ok(()),
                Some(sequence) => check_av1_format(match sequence {
                    s if s.mono_chrome => ChromaFormat::Monochrome,
                    s if !s.subsampling_x => ChromaFormat::Yuv444,
                    s if !s.subsampling_y => ChromaFormat::Yuv422,
                    _ => ChromaFormat::Yuv420,
                }),
            },
            Codec::H265 => hevc_info::check_decodable(&track.extra_data).map_err(|e| {
                let reason = match e {
                    Error::Decode(reason) => reason,
                    other => other.to_string(),
                };
                let format = hevc_info::from_extra_data(&track.extra_data)
                    .map(|info| format!(" ({}, {})", info.profile, info.pixel_format))
                    .unwrap_or_default();
                Failure::unsupported(format!("cannot decode hevc{format}: {reason}"))
            }),
            other => Err(Failure::unsupported(format!(
                "cannot decode {}; this build decodes h264, h265, vp8, vp9, av1, mpeg1video, \
                 mpeg2video, mpeg4, theora, mjpeg, ffv1 and prores",
                other.name()
            ))),
        }
    }

    /// `threads` is how many pictures to decode at once where the codec's
    /// decoder can, 0 for all CPU cores. It does not change the pictures.
    pub fn new(track: &Track, threads: usize) -> Result<Self, Failure> {
        Self::check(track)?;
        let extra_data = &track.extra_data;
        Ok(match track.codec {
            Codec::H265 => {
                let TrackKind::Video { height, .. } = track.kind else {
                    unreachable!("only video tracks have pictures")
                };
                let mut decoder = frontend::Frontend::with_threads(threads);
                decoder.set_form(ffv1::Form::Eight, YuvKind::of_video(Self::colour(track), height));
                VideoDecoder::H265(Box::new(decoder), SourceFraming::h265(extra_data)?)
            }
            Codec::Vp8 => {
                let decoder = Frontend::Vp8(vp8::frontend::Frontend::with_threads(threads));
                VideoDecoder::Lenient(Box::new(Lenient::new(decoder)))
            }
            Codec::THEORA => {
                let mut decoder = theora::Frontend::with_threads(threads);
                decoder.configure(extra_data)?;
                VideoDecoder::Lenient(Box::new(Lenient::new(Frontend::Theora(decoder))))
            }
            Codec::Vp9 => {
                VideoDecoder::Vp9(Box::new(vp9::frontend::Frontend::with_threads(threads)))
            }
            Codec::Mpeg1Video | Codec::Mpeg2Video => {
                let mut decoder = mpeg2::decoder::Frontend::with_threads(threads);
                decoder.configure(extra_data);
                VideoDecoder::Mpeg2(Box::new(decoder))
            }
            Codec::Mpeg4 => {
                let mut decoder = mpeg4::decoder::Frontend::with_threads(threads);
                decoder.configure(extra_data);
                VideoDecoder::Mpeg4(Box::new(decoder))
            }
            Codec::Av1 => {
                let mut decoder = Av1Decoder::with_threads(threads);
                // A file may leave out the setup data; every key frame has it.
                if !extra_data.is_empty() {
                    decoder.configure(extra_data)?;
                }
                VideoDecoder::Av1(Box::new(decoder))
            }
            Codec::FFV1 => {
                let TrackKind::Video { width, height, .. } = track.kind else {
                    unreachable!("only video tracks have pictures")
                };
                let mut decoder = ffv1::Frontend::new((width, height), threads)?;
                if !extra_data.is_empty() {
                    decoder.configure(extra_data)?;
                }
                decoder.set_form(ffv1::Form::Eight, YuvKind::of_video(Self::colour(track), height));
                VideoDecoder::Ffv1(Box::new(decoder))
            }
            Codec::ProRes => VideoDecoder::ProRes(Box::new(prores::Frontend::new(threads))),
            Codec::Mjpeg => {
                let height = match track.kind {
                    TrackKind::Video { height, .. } if height > 0 => Some(height),
                    _ => None,
                };
                VideoDecoder::Still(Some(Box::new(MjpegDecoder::new(height))), Repeated::default())
            }
            codec if codec.is_picture() => VideoDecoder::Still(None, Repeated::default()),
            Codec::RawVideo(format) => {
                let TrackKind::Video { width, height, .. } = track.kind else {
                    unreachable!("only video tracks have pictures")
                };
                let scaler = match raw_job(format, (width, height), Self::colour(track)) {
                    Some(job) => Some(Box::new(Scaler::new(width, height, format, &job)?)),
                    None => None,
                };
                VideoDecoder::Raw(format, (width, height), scaler)
            }
            _ => {
                let TrackKind::Video { height, .. } = track.kind else {
                    unreachable!("only video tracks have pictures")
                };
                let mut decoder = decoder::Frontend::with_threads(threads);
                decoder.set_form(ffv1::Form::Eight, YuvKind::of_video(Self::colour(track), height));
                VideoDecoder::H264(Box::new(decoder), SourceFraming::h264(extra_data)?)
            }
        })
    }

    /// The pictures that are ready. With several threads that can be pictures
    /// of earlier packets, and so can an error.
    pub fn decode(&mut self, pkt: &Packet) -> Result<Vec<Frame>, Failure> {
        Ok(match self {
            VideoDecoder::H264(frontend, framing) => {
                frontend.decode_access_unit(&framing.annexb(pkt)?, pkt.pts)?
            }
            VideoDecoder::H265(frontend, framing) => {
                let frames = frontend.decode_any_depth(&framing.annexb(pkt)?, pkt.pts)?;
                frames.into_iter().map(hevc_eight_bits).collect()
            }
            VideoDecoder::Lenient(decoder) => decoder.decode(pkt),
            VideoDecoder::Vp9(frontend) => frontend.decode_packet(&pkt.data, pkt.pts)?,
            VideoDecoder::Mpeg2(frontend) => frontend.decode_packet(&pkt.data, pkt.pts)?,
            VideoDecoder::Mpeg4(frontend) => frontend.decode_packet(&pkt.data, pkt.pts)?,
            VideoDecoder::Ffv1(decoder) => Decoder::decode(&mut **decoder, pkt)?,
            VideoDecoder::ProRes(decoder) => Decoder::decode(&mut **decoder, pkt)?,
            VideoDecoder::Av1(decoder) => {
                let frames = decoder.decode_packet(&pkt.data, pkt.pts)?;
                frames.into_iter().map(av1_eight_bits).collect::<Result<_, _>>()?
            }
            VideoDecoder::Raw(format, (width, height), scaler) => {
                let mut picture = Picture::from_raw(*format, *width, *height, &pkt.data)?;
                if let Some(scaler) = scaler {
                    picture = scaler.run(&picture)?;
                }
                vec![Frame { pts: pkt.pts, ..Frame::try_from(picture)? }]
            }
            VideoDecoder::Still(decoder, last) => vec![last.frame(pkt, || {
                let Some(decoder) = decoder else {
                    return Ok(StillImage::decode(&pkt.data)?.to_frame(pkt.pts)?);
                };
                let picture = decoder.decode_picture(&pkt.data)?.picture;
                let kind = YuvKind::of_video(FRAME_COLOUR, picture.height);
                Ok(Frame { pts: pkt.pts, ..Frame::try_from(picture.to_video(kind)?)? })
            })?],
        })
    }

    /// What the samples of the decoded pictures mean. JPEG, PNG and the others
    /// become what every player shows as it should, and so do raw RGB and grey.
    pub fn colour(track: &Track) -> Colour {
        match track.kind {
            _ if matches!(track.codec, Codec::RawVideo(format) if !is_yuv(format)) => FRAME_COLOUR,
            TrackKind::Video { display, .. } if is_rgb(track, display.colour) => FRAME_COLOUR,
            TrackKind::Video { display, .. } if !track.codec.is_picture() => {
                display.colour.or(Stated::of(track).colour.unwrap_or_default())
            }
            _ => FRAME_COLOUR,
        }
    }

    /// The pictures still waiting at the end of the track. Call it until it
    /// returns none: when one of the last pictures fails, those before it come
    /// out first and the error from the next call.
    pub fn flush(&mut self) -> Result<Vec<Frame>, Failure> {
        Ok(match self {
            VideoDecoder::H264(frontend, _) => frontend.flush()?,
            VideoDecoder::H265(frontend, _) => {
                frontend.flush_any_depth()?.into_iter().map(hevc_eight_bits).collect()
            }
            VideoDecoder::Lenient(decoder) => decoder.flush()?,
            VideoDecoder::Vp9(frontend) => frontend.flush()?,
            VideoDecoder::Mpeg2(frontend) => frontend.flush()?,
            VideoDecoder::Mpeg4(frontend) => frontend.flush()?,
            VideoDecoder::Ffv1(decoder) => Decoder::flush(&mut **decoder)?,
            VideoDecoder::ProRes(decoder) => Decoder::flush(&mut **decoder)?,
            VideoDecoder::Av1(decoder) => {
                decoder.flush()?.into_iter().map(av1_eight_bits).collect::<Result<_, _>>()?
            }
            // Every picture comes out with the packet that shows it.
            VideoDecoder::Raw(..) | VideoDecoder::Still(..) => Vec::new(),
        })
    }
}

/// Whether a track of a codec that can have RGB as well as YUV has RGB.
fn is_rgb(track: &Track, colour: Colour) -> bool {
    let is_rgb = |record| ffv1::Config::from_record(record).is_ok_and(|c| c.layout.colours == ffv1::Colours::Rgb);
    match track.codec {
        // The first versions only say so in the first packet, but the file often
        // does as well: 0 is the matrix of RGB.
        Codec::FFV1 => colour.matrix == 0 || is_rgb(&track.extra_data),
        Codec::H264 => h264_info::from_extra_data(&track.extra_data).is_some_and(|info| info.format.rgb),
        Codec::H265 => hevc_info::from_extra_data(&track.extra_data).is_some_and(|info| info.rgb),
        _ => false,
    }
}

/// Whether samples are those of YUV, not of RGB or grey.
pub fn is_yuv(format: PixelFormat) -> bool {
    match format {
        PixelFormat::Yuv420p
        | PixelFormat::Yuv422p
        | PixelFormat::Yuv444p
        | PixelFormat::Nv12
        | PixelFormat::Yuv420p10 => true,
        PixelFormat::Gray
        | PixelFormat::Rgb24
        | PixelFormat::Bgr24
        | PixelFormat::Rgba
        | PixelFormat::Bgra
        | PixelFormat::Gbrp => false,
    }
}

/// What to do to raw pictures to get 8-bit 4:2:0 with samples as `colour`
/// says, or `None` if they are that. YUV keeps its matrix and range.
fn raw_job(format: PixelFormat, (width, height): (u32, u32), colour: Colour) -> Option<ScaleJob> {
    let kind = YuvKind::of_video(colour, height);
    (format != PixelFormat::Yuv420p).then_some(ScaleJob {
        out_width: width,
        out_height: height,
        out_format: PixelFormat::Yuv420p,
        kernel: BICUBIC,
        matrix: kind.matrix,
        in_range: if is_yuv(format) { kind.range } else { filter::Range::Full },
        out_range: kind.range,
    })
}

/// A video track on its way to the pictures that the output gets: decoded, the
/// right way up, only those of the part that was asked for, and filtered.
///
/// Damaged or badly cut files can have pictures whose times do not grow. Such
/// a picture is left out, or it would be played out of order. But if the times
/// grow in the order of the file, somebody took those of decoding for those of
/// showing. Then it gets the next one of them.
pub struct Pictures {
    decoder: VideoDecoder,
    /// For the filters, 0 for all cores.
    threads: usize,
    rotation: Rotation,
    shown: Range<Duration>,
    /// Without filters there is none.
    chain: Option<Chain>,
    filters: Vec<Filter>,
    /// What the pictures look like before the filters.
    source: (Shape, Colour),
    /// Pictures per second in the input, as far as it is known.
    known_rate: Option<(u32, u32)>,
    /// Where the output starts, and how much of the input it leaves out there.
    start: Duration,
    skipped: Duration,
    /// Until when the last picture is shown, at least and at most.
    held_to: Range<Duration>,
    /// How many are still wanted.
    left: u64,
    /// The time of the last one that was not left out.
    last: Option<Duration>,
    /// The times of packets after `last`, as long as they grow in the order of
    /// the file.
    ahead: VecDeque<Duration>,
    /// The time of the last packet, or `None` when they do not grow.
    packet_time: Option<Duration>,
    /// How many were left out because they were not after the last one.
    late: u64,
}

impl Pictures {
    pub fn new(track: &Track, args: &TranscodeArgs, window: &Window) -> Result<Self, Failure> {
        let TrackKind::Video { width, height, display } = track.kind else {
            unreachable!("only video tracks have pictures")
        };
        let stated = Stated::of(track);
        let source = Shape {
            size: display.rotation.turned_size(width, height),
            pixels: known_shape(display, stated.pixel_aspect),
        };
        let mut pictures = Pictures {
            decoder: VideoDecoder::new(track, args.threads)?,
            threads: args.threads,
            rotation: display.rotation,
            shown: window.shown(track.id),
            chain: None,
            filters: args.filters.clone(),
            source: (source, VideoDecoder::colour(track)),
            known_rate: window.times(track.id).map(|times| times.frame_rate(stated.frame_rate)),
            start: window.from,
            skipped: args.output_part.range().start,
            held_to: window.held_to(track.id),
            left: u64::MAX,
            last: None,
            ahead: VecDeque::new(),
            packet_time: Some(Duration::ZERO),
            late: 0,
        };
        pictures.set_up()?;
        Ok(pictures)
    }

    fn set_up(&mut self) -> Result<(), Failure> {
        let (shape, colour) = self.source;
        if !self.filters.is_empty() {
            // The filters count from the start of the input, where that is known.
            let times = (self.start, self.start.saturating_sub(self.skipped));
            let mut chain =
                Chain::new(&self.filters, shape, colour, self.known_rate, times, self.threads)?;
            chain.hold_to(self.held_to.start, self.held_to.end);
            self.chain = Some(chain);
        }
        Ok(())
    }

    /// Give no more pictures than `count`.
    pub fn limit(&mut self, count: Option<u64>) {
        self.left = count.unwrap_or(u64::MAX);
    }

    /// What the pictures look like, going by what the input says about them.
    pub fn shape(&self) -> Shape {
        self.chain.as_ref().map_or(self.source.0, Chain::shape)
    }

    /// What the samples of the input's pictures mean.
    pub fn colour(&self) -> Colour {
        self.source.1
    }

    /// The pictures per second in the input, as far as they are known.
    pub fn known_rate(&self) -> Option<(u32, u32)> {
        self.known_rate
    }

    /// The pictures per second as a fraction, if a filter sets them.
    pub fn rate(&self) -> Option<(u32, u32)> {
        filters::rate_of(&self.filters)
    }

    /// Say that the packets will come with times later by `room` than they have
    /// in the input. Call it before the first one.
    pub fn move_back(&mut self, room: Duration) -> Result<(), Failure> {
        let Range { start, end } = self.shown;
        self.shown = start.saturating_add(room)..end.saturating_add(room);
        self.start = self.start.saturating_add(room);
        let Range { start, end } = self.held_to;
        self.held_to = start.saturating_add(room)..end.saturating_add(room);
        self.set_up()
    }

    /// Give `take` the pictures that are ready, in the order they are shown.
    /// They can be those of earlier packets.
    pub fn push(&mut self, packet: &Packet, take: &mut Take) -> Result<(), Failure> {
        let is_first = self.last.is_none() && self.ahead.is_empty();
        self.packet_time =
            self.packet_time.filter(|&before| is_first || before < packet.pts).map(|_| packet.pts);
        match self.packet_time {
            Some(time) => self.ahead.push_back(time),
            None => self.ahead.clear(),
        }
        let frames = self.decoder.decode(packet)?;
        self.pass(frames, take)
    }

    /// Give `take` the pictures still waiting at the end of the track.
    pub fn finish(&mut self, take: &mut Take) -> Result<(), Failure> {
        loop {
            let frames = self.decoder.flush()?;
            if frames.is_empty() {
                break;
            }
            self.pass(frames, take)?;
        }
        match &mut self.chain {
            Some(chain) => chain.finish(&mut counted(&mut self.left, take)),
            None => Ok(()),
        }
    }

    /// What to say about pictures that were left out, once at the end.
    pub fn warning(&self) -> Option<String> {
        let lost = match &self.decoder {
            VideoDecoder::Lenient(decoder) => decoder.warning(),
            _ => None,
        };
        let late = match self.late {
            0 => None,
            1 => Some("1 picture was left out: its time is not after the one before".into()),
            late => Some(format!(
                "{late} pictures were left out: their times are not after those before them"
            )),
        };
        match (lost, late) {
            (Some(lost), Some(late)) => Some(format!("{lost}\n{late}")),
            (lost, late) => lost.or(late),
        }
    }

    fn pass(&mut self, frames: Vec<Frame>, take: &mut Take) -> Result<(), Failure> {
        for mut frame in frames {
            if !self.shown.contains(&frame.pts) {
                continue;
            }
            if self.last.is_some_and(|last| frame.pts <= last) {
                let Some(&next) = self.ahead.front().filter(|time| self.shown.contains(time))
                else {
                    self.late += 1;
                    continue;
                };
                frame.pts = next;
            }
            self.last = Some(frame.pts);
            while self.ahead.front().is_some_and(|&time| time <= frame.pts) {
                self.ahead.pop_front();
            }
            let frame = frame.rotated(self.rotation);
            let mut take = counted(&mut self.left, take);
            match &mut self.chain {
                Some(chain) => chain.push(frame, &mut take)?,
                None => take(frame)?,
            }
        }
        Ok(())
    }
}

/// Give `take` pictures while there are any `left`.
fn counted<'a, 'b>(
    left: &'a mut u64,
    take: &'a mut Take<'b>,
) -> impl FnMut(Frame) -> Result<(), Failure> + use<'a, 'b> {
    move |frame| {
        if *left == 0 {
            return Ok(());
        }
        *left -= 1;
        take(frame)
    }
}

fn check_av1_format(format: ChromaFormat) -> Result<(), Failure> {
    let name = match format {
        ChromaFormat::Yuv420 | ChromaFormat::Monochrome => return Ok(()),
        ChromaFormat::Yuv422 => "4:2:2",
        ChromaFormat::Yuv444 => "4:4:4",
    };
    Err(Failure::unsupported(format!("cannot convert av1 with {name} chroma, only with 4:2:0")))
}

/// The picture as 8-bit 4:2:0, the only kind that is encoded and written.
fn av1_eight_bits(frame: Av1Frame) -> Result<Frame, Failure> {
    check_av1_format(frame.format)?;
    let Av1Frame { pts, width, height, bit_depth, mut strides, .. } = frame;
    let mut planes = match frame.planes {
        Planes::Eight(planes) => planes,
        Planes::Deep(planes) => {
            let samples = planes.each_ref().map(Vec::as_slice);
            return Ok(eight_bits(pts, (width, height), [bit_depth; 2], samples, strides));
        }
    };
    if frame.format == ChromaFormat::Monochrome {
        let chroma_width = width.div_ceil(2) as usize;
        let chroma_height = height.div_ceil(2) as usize;
        for plane in 1..3 {
            strides[plane] = chroma_width;
            planes[plane] = vec![128; chroma_width * chroma_height];
        }
    }
    Ok(Frame { pts, width, height, planes, strides, concealed_macroblocks: 0 })
}

/// The same for H.265, where luma and chroma can have different depths.
fn hevc_eight_bits(frame: AnyFrame) -> Frame {
    match frame {
        AnyFrame::Eight(frame) => frame,
        AnyFrame::Deep(frame) => {
            let samples = frame.planes.each_ref().map(Vec::as_slice);
            eight_bits(frame.pts, (frame.width, frame.height), frame.bit_depths, samples, frame.strides)
        }
    }
}

/// The 4:2:0 picture of these samples with 8 bits each. `depths` are those of
/// luma and of chroma.
///
/// Finer samples are dithered: the part that is lost decides how many of a
/// small square of samples are rounded up. A sky then keeps its smooth
/// gradient and gets no steps.
fn eight_bits(
    pts: Duration,
    (width, height): (u32, u32),
    depths: [u8; 2],
    samples: [&[u16]; 3],
    strides: [usize; 3],
) -> Frame {
    /// The order in which the samples of a 4x4 square are rounded up.
    const ORDER: [[u16; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

    let luma = (width as usize, height as usize);
    let chroma = (luma.0.div_ceil(2), luma.1.div_ceil(2));
    let plane = |plane: usize| {
        let ((width, height), depth) =
            if plane == 0 { (luma, depths[0]) } else { (chroma, depths[1]) };
        let (samples, stride, shift) = (samples[plane], strides[plane], depth - 8);
        if samples.is_empty() {
            // A picture without colour.
            return vec![128; width * height];
        }
        let mut out = Vec::with_capacity(width * height);
        for (row, order) in samples.chunks(stride).take(height).zip(ORDER.iter().cycle()) {
            let up = order.map(|place| (place << shift) >> 4);
            let row = row[..width].iter().enumerate();
            out.extend(row.map(|(x, &sample)| ((sample + up[x % 4]) >> shift).min(255) as u8));
        }
        out
    };
    Frame {
        pts,
        width,
        height,
        planes: [plane(0), plane(1), plane(2)],
        strides: [luma.0, chroma.0, chroma.0],
        concealed_macroblocks: 0,
    }
}

/// The sequence header in an AV1 track's setup data.
fn av1_sequence(track: &Track) -> Option<SequenceHeader> {
    let mut headers = HeaderWalker::new();
    headers.read(track.extra_data.get(4..)?).ok()?;
    headers.sequence().cloned()
}

/// Rewrites a sample whose NAL units each follow a length of the given size
/// as Annex B.
type ToAnnexb = fn(&[u8], usize) -> Result<Vec<u8>, Error>;

/// How a track's packets are framed, and how to get Annex B, the only
/// framing the decoders accept, back out of them.
pub struct SourceFraming {
    /// The size of the length in front of each NAL unit, and what rewrites
    /// it. `None` when the packets carry start codes already.
    lengths: Option<(usize, ToAnnexb)>,
    /// The track's own parameter sets, as Annex B.
    parameter_sets: Vec<u8>,
    /// Whether the decoder still has to be given `parameter_sets` once, even
    /// if the first packet is not marked as a keyframe.
    first: bool,
}

impl SourceFraming {
    fn h264(extra_data: &[u8]) -> Result<Self, Failure> {
        if !avcc::is_avcc_record(extra_data) {
            return Ok(SourceFraming {
                lengths: None,
                parameter_sets: Vec::new(),
                first: false,
            });
        }
        Ok(SourceFraming {
            lengths: Some((avcc::nal_length_size(extra_data)?, avcc::access_unit_to_annexb)),
            parameter_sets: avcc::annexb_parameter_sets(extra_data)?,
            first: false,
        })
    }

    fn h265(extra_data: &[u8]) -> Result<Self, Failure> {
        if !hvcc::is_record(extra_data) {
            return Ok(SourceFraming {
                lengths: None,
                parameter_sets: extra_data.to_vec(),
                first: true,
            });
        }
        // An `hev1` track may keep every parameter set in its samples and
        // leave the record without any.
        let record = hvcc::parse_record(extra_data)?;
        let has_sets = record
            .arrays
            .iter()
            .any(|array| matches!(array.nal_unit_type, 32..=34) && !array.nals.is_empty());
        Ok(SourceFraming {
            lengths: Some((hvcc::nal_length_size(extra_data)?, hvcc::access_unit_to_annexb)),
            parameter_sets: if has_sets {
                hvcc::annexb_parameter_sets(extra_data)?
            } else {
                Vec::new()
            },
            first: true,
        })
    }

    /// One packet as Annex B.
    ///
    /// A record's parameter sets go in front of every keyframe: a sample
    /// before it may have replaced them. They go in front of the sample's
    /// own sets, so where the two differ the sample's own win.
    ///
    /// Packets with start codes normally carry their own sets, and the
    /// track's copy may hold later versions of them. It is used only for a
    /// first keyframe that has none, as a Matroska file can hold.
    fn annexb(&mut self, pkt: &Packet) -> Result<Vec<u8>, Error> {
        let first = std::mem::take(&mut self.first);
        let with_sets = match self.lengths {
            Some(_) => pkt.keyframe || first,
            None => pkt.keyframe && first && !has_h265_sps(&pkt.data),
        };
        let mut unit = Vec::with_capacity(pkt.data.len() + self.parameter_sets.len() + 16);
        if with_sets {
            unit.extend_from_slice(&self.parameter_sets);
        }
        match self.lengths {
            Some((size, rewrite)) => unit.extend_from_slice(&rewrite(&pkt.data, size)?),
            None => unit.extend_from_slice(&pkt.data),
        }
        Ok(unit)
    }
}

fn has_h265_sps(unit: &[u8]) -> bool {
    annexb::nal_units(unit).any(|nal| {
        NalHeader::parse(nal).is_some_and(|h| h.nuh_layer_id == 0 && h.nal_unit_type == 33)
    })
}

/// What a track's parameter sets state about its pictures, where the track
/// itself only holds a default or nothing at all.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Stated {
    /// Frames per second as a fraction.
    pub frame_rate: Option<(u32, u32)>,
    pub pixel_aspect: Option<PixelAspect>,
    /// Only where the demuxers don't look for it themselves.
    pub colour: Option<Colour>,
}

impl Stated {
    pub fn of(track: &Track) -> Stated {
        let extra_data = &track.extra_data;
        match track.codec {
            Codec::H265 => Stated {
                frame_rate: hevc_info::frame_timing_from_extra_data(extra_data),
                pixel_aspect: hevc_info::pixel_aspect_from_extra_data(extra_data),
                colour: None,
            },
            Codec::Av1 => Stated {
                colour: av1_sequence(track).map(|sequence| sequence.colour),
                ..Stated::default()
            },
            Codec::H264 => {
                let sets = if avcc::is_avcc_record(extra_data) {
                    avcc::annexb_parameter_sets(extra_data).unwrap_or_default()
                } else {
                    extra_data.clone()
                };
                Stated {
                    frame_rate: h264_frame_rate(&sets),
                    pixel_aspect: annexb::sps_pixel_aspect(&sets),
                    colour: None,
                }
            }
            Codec::Mpeg1Video | Codec::Mpeg2Video => match Sequence::find(extra_data) {
                Some(sequence) => Stated {
                    frame_rate: sequence.frame_rate(),
                    pixel_aspect: Some(sequence.pixel_aspect()),
                    colour: Some(sequence.colour),
                },
                None => Stated::default(),
            },
            _ => Stated::default(),
        }
    }
}

/// The pixel shape after the pictures are turned, or `None` when neither the
/// container nor the parameter sets state one: a track then says square.
pub fn known_shape(display: Display, stated: Option<PixelAspect>) -> Option<PixelAspect> {
    if display.pixel_aspect.is_square() && stated.is_none() {
        return None;
    }
    Some(display.pixel_aspect.turned(display.rotation))
}

/// Frames per second from the first H.264 SPS that has VUI timing. One
/// picture lasts two ticks (spec E.2.1).
pub fn h264_frame_rate(parameter_sets: &[u8]) -> Option<(u32, u32)> {
    annexb::nal_units(parameter_sets).find_map(|nal| {
        if nal.first()? & 0x1f != 7 {
            return None;
        }
        let sps = SeqParameterSet::from_bits(RefNal::new(nal, &[], true).rbsp_bits()).ok()?;
        let timing = sps.vui_parameters?.timing_info?;
        Some((timing.time_scale, timing.num_units_in_tick.checked_mul(2)?))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finer_samples_keep_their_mean() {
        // A quarter above 25 in 10-bit luma, a half above 60 in 9-bit chroma,
        // and samples at the very top. The strides are longer than the rows.
        let luma = [101; 10 * 8];
        let (cb, cr) = ([121; 6 * 4], [511; 6 * 4]);
        let frame = eight_bits(Duration::ZERO, (8, 8), [10, 9], [&luma, &cb, &cr], [10, 6, 6]);
        assert_eq!(frame.strides, [8, 4, 4]);
        let count = |plane: usize, value| frame.planes[plane].iter().filter(|&&s| s == value).count();
        assert_eq!((count(0, 25), count(0, 26)), (48, 16));
        assert_eq!((count(1, 60), count(1, 61)), (8, 8));
        assert_eq!(count(2, 255), 16);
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
