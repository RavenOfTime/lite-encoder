//! Picture files: single and numbered ones as input and output, and GIF and
//! animated WebP.
//!
//! As input they are a demuxer whose packets are whole picture files, so that
//! every other part of `liteenc` treats them as it does a video.

use std::cell::RefCell;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::codec::bmp;
use lite_encoder::codec::gif::{
    GifFrame, GifOptions, GifReader, GifWriter, Palette, PaletteMaker,
};
use lite_encoder::codec::jpeg::{MjpegDecoder, Quality, YuvKind};
use lite_encoder::codec::webp::{self, WebpFrame, WebpOptions, WebpReader, WebpWriter};
use lite_encoder::demux::images::{
    ImageFile, ImageFormat, ImageReader, ImageReaderOptions, NamePattern, StillImage,
};
use lite_encoder::demux::Demuxer;
use lite_encoder::filter::{Kernel, Picture, PixelFormat, Range, ScaleJob, Scaler};
use lite_encoder::media::{
    Codec, Colour, Display, Frame, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use lite_encoder::mux::images::{encode_image, full_range, ImageOptions, ImageWriter};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::{InputArgs, TranscodeArgs, DEFAULT_FRAME_RATE};
use crate::cut::Window;
use crate::filters::crew::Row;
use crate::filters::{self, Resizer, BICUBIC};
use crate::glob;
use crate::graph::maker;
use crate::run::{
    cannot_read, create_output, format_size, warn_unsupported_rotation, Failure, EXIT_ERROR,
};
use crate::say::{caution, note};
use crate::video::{is_yuv, Pictures, VideoDecoder};

/// Whether a path stands for numbered files.
pub fn is_numbered(path: &Path) -> bool {
    let pattern = path.to_str().map(NamePattern::new);
    !path.exists() && matches!(pattern, Some(Ok(pattern)) if pattern.is_numbered())
}

/// What reads the picture files of an input, at most `count` of them.
pub fn open(input: &InputArgs, count: Option<u64>) -> Result<PictureDemuxer, Failure> {
    let options = ImageReaderOptions {
        start_number: input.start_number.unwrap_or(0),
        frame_rate: input.frame_rate.unwrap_or((DEFAULT_FRAME_RATE, 1)),
        is_looped: input.is_looped,
    };
    let reader = if input.is_glob {
        ImageReader::of_files(glob_files(input)?, &options)
    } else {
        let name = input.path.to_str();
        let name = name.ok_or_else(|| Error::Demux("the name is not UTF-8".into()))?;
        ImageReader::open(name, &options)?
    };
    Ok(PictureDemuxer::new(reader, count)?)
}

/// The files that the pattern goes with, at least one.
pub fn glob_files(input: &InputArgs) -> Result<Vec<PathBuf>, Failure> {
    let pattern = input.path.to_string_lossy();
    let files = glob::files(&pattern).map_err(|error| cannot_read(&input.path, &error))?;
    if files.is_empty() {
        return Err(Failure::new(EXIT_ERROR, format!("no file goes with '{pattern}'")));
    }
    Ok(files)
}

/// Pictures per second.
fn rate_of(input: &InputArgs) -> f64 {
    let (pictures, seconds) = input.frame_rate.unwrap_or((DEFAULT_FRAME_RATE, 1));
    f64::from(pictures) / f64::from(seconds)
}

/// How many picture files are read to have one at `time` as well.
pub fn until(time: Duration, input: &InputArgs) -> u64 {
    let rate = rate_of(input);
    ((time.as_secs_f64() * rate).ceil() as u64).saturating_add(1)
}

/// How many picture files are read at most.
pub fn count(args: &TranscodeArgs, input: &InputArgs) -> Option<u64> {
    let rate = rate_of(input);
    let cut = args.part_of(input);
    let end = (cut.end < Duration::MAX).then(|| until(cut.end, input));
    let wanted = args.pictures.count.map(|count| match filters::rate_of(&args.filters) {
        None => count,
        // A filter makes more or fewer of them.
        Some((pictures, seconds)) => {
            let time = count as f64 * f64::from(seconds) / f64::from(pictures);
            ((time * rate).ceil() as u64).saturating_add(1)
        }
    });
    let count = wanted.map(|count| until(cut.start, input).saturating_add(count));
    end.into_iter().chain(count).min()
}

/// Reads picture files. Every one is a packet.
pub struct PictureDemuxer {
    tracks: [Track; 1],
    reader: ImageReader,
    first: Option<ImageFile>,
    /// How many are still wanted.
    left: u64,
}

impl PictureDemuxer {
    /// The size and the shape of all pictures is that of the first.
    fn new(mut reader: ImageReader, count: Option<u64>) -> Result<Self, Error> {
        let first = reader.next_file()?;
        let data = first.as_ref().map_or(&[][..], |file| &file.data);
        let image = StillImage::decode(data)?;
        let codec = match ImageFormat::from_bytes(data) {
            Some(ImageFormat::Png) => Codec::Png,
            Some(ImageFormat::Bmp) => Codec::Bmp,
            Some(ImageFormat::Gif) => Codec::Gif,
            Some(ImageFormat::Webp) => Codec::Webp,
            _ => Codec::Mjpeg,
        };
        let display = Display {
            rotation: image.rotation,
            pixel_aspect: image.pixel_aspect.unwrap_or(PixelAspect::SQUARE),
            ..Display::default()
        };
        let tracks = [track(codec, image.size(), display)];
        Ok(Self { tracks, reader, first, left: count.unwrap_or(u64::MAX) })
    }
}

fn track(codec: Codec, (width, height): (u32, u32), display: Display) -> Track {
    let kind = TrackKind::Video { width, height, display };
    Track { id: TrackId(1), codec, kind, extra_data: Vec::new() }
}

impl Demuxer for PictureDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        if self.left == 0 {
            return Ok(None);
        }
        self.left -= 1;
        let file = match self.first.take() {
            Some(file) => Some(file),
            None => self.reader.next_file()?,
        };
        Ok(file.map(|file| Packet {
            track: self.tracks[0].id,
            pts: file.start,
            keyframe: true,
            data: file.data.into(),
        }))
    }
}

/// Reads the pictures of a GIF file. A packet has the whole canvas as a BMP
/// file, since the pictures of the file itself build on each other.
pub struct GifDemuxer {
    tracks: [Track; 1],
    pictures: std::vec::IntoIter<(Duration, Bytes)>,
}

impl GifDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        let mut reader = GifReader::new(data)?;
        let mut pictures = Vec::new();
        while let Some(GifFrame { picture, start, .. }) = reader.next_frame()? {
            pictures.push((start, bmp::encode(&picture)?.into()));
        }
        let display = Display {
            pixel_aspect: reader.pixel_aspect().unwrap_or(PixelAspect::SQUARE),
            ..Display::default()
        };
        let tracks = [track(Codec::Gif, (reader.width(), reader.height()), display)];
        Ok(Self { tracks, pictures: pictures.into_iter() })
    }
}

impl Demuxer for GifDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let track = self.tracks[0].id;
        let next = self.pictures.next();
        Ok(next.map(|(pts, data)| Packet { track, pts, keyframe: true, data }))
    }
}

/// Reads the pictures of a WebP file in the same way.
pub struct WebpDemuxer {
    tracks: [Track; 1],
    reader: WebpReader<'static>,
}

impl WebpDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        let reader = WebpReader::new(data.to_vec())?;
        let tracks = [track(Codec::Webp, (reader.width(), reader.height()), Display::default())];
        Ok(Self { tracks, reader })
    }
}

impl Demuxer for WebpDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let track = self.tracks[0].id;
        let Some(WebpFrame { picture, start, .. }) = self.reader.next_frame()? else {
            return Ok(None);
        };
        Ok(Some(Packet { track, pts: start, keyframe: true, data: bmp::encode(&picture)?.into() }))
    }
}

/// The pictures that the output gets, by their times from its start.
///
/// With `-r` after the input there is one for each of its steps of time: the
/// first picture that is not before it.
struct Choice {
    rate: Option<(u32, u32)>,
    from: Duration,
    left: u64,
    steps: u32,
}

impl Choice {
    fn new(args: &TranscodeArgs, window: &Window) -> Self {
        let left = args.pictures.count.unwrap_or(u64::MAX);
        Choice { rate: args.output_frame_rate, from: window.from, left, steps: 0 }
    }

    /// The time that a picture has in the output, if it goes there.
    fn time(&mut self, pts: Duration) -> Option<Duration> {
        if self.left == 0 {
            return None;
        }
        let pts = pts.saturating_sub(self.from);
        if let Some((rate, seconds)) = self.rate {
            // Half a millisecond for files that count in milliseconds.
            let time = pts + Duration::from_micros(500);
            if time < Duration::from_secs(u64::from(self.steps) * u64::from(seconds)) / rate {
                return None;
            }
            self.steps = (time.as_secs_f64() * f64::from(rate) / f64::from(seconds)) as u32 + 1;
        }
        self.left -= 1;
        Some(pts)
    }
}

/// Hand on the pictures of a track in RGBA that filters have made, with the
/// palettes of those that are drawn with one.
fn each_rgba(
    mut demuxer: Box<dyn Demuxer>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
    mut take: impl FnMut(Picture, Option<Arc<Palette>>, Duration) -> Result<(), Failure>,
) -> Result<Made, Failure> {
    let TrackKind::Video { width, height, .. } = video.kind else {
        return Err(Failure::unsupported("the input has no pictures"));
    };
    let size = Picture::raw_size(PixelFormat::Rgba, width, height)?;
    let mut choice = Choice::new(args, window);
    let (mut count, mut last) = (0, None::<Arc<Palette>>);
    while choice.left > 0 {
        let Some(packet) = demuxer.read_packet()? else { break };
        let time = if packet.track == video.id { choice.time(packet.pts) } else { None };
        let (Some(time), Some((raw, colours))) = (time, packet.data.split_at_checked(size)) else {
            continue;
        };
        let picture = Picture::from_raw(PixelFormat::Rgba, width, height, raw)?;
        let has_palette = !video.extra_data.is_empty();
        if has_palette && last.as_ref().is_none_or(|last| last.colours().as_flattened() != colours) {
            last = Some(Arc::new(Palette::new(colours.as_chunks().0.to_vec())?));
        }
        count += 1;
        take(picture, last.clone(), time)?;
    }
    Ok(Made { count, warning: None })
}

/// Hand on the pictures of a track as the input has them: those of picture files
/// and raw ones, which would lose colours and transparency as a [`Frame`]. With
/// `is_rgb` the output has nothing else.
fn each_own(
    mut demuxer: Box<dyn Demuxer>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
    is_rgb: bool,
    mut take: impl FnMut(Picture, YuvKind, Duration) -> Result<(), Failure>,
) -> Result<Made, Failure> {
    let TrackKind::Video { width, height, .. } = video.kind else {
        return Err(Failure::unsupported("the input has no pictures"));
    };
    let mut choice = Choice::new(args, window);
    let shown = window.shown(video.id);
    let mut motion = MjpegDecoder::new((height > 0).then_some(height));
    let mut resizer = Resizer::new((width, height), BICUBIC);
    let mut count = 0;
    while choice.left > 0 {
        let Some(packet) = demuxer.read_packet()? else { break };
        if packet.track != video.id || !shown.contains(&packet.pts) {
            continue;
        }
        let Some(time) = choice.time(packet.pts) else {
            continue;
        };
        let (mut picture, kind) = match video.codec {
            Codec::RawVideo(format) => {
                let mut picture = Picture::from_raw(format, width, height, &packet.data)?;
                if matches!(format, PixelFormat::Bgr24 | PixelFormat::Gbrp) {
                    picture = reordered(picture, PixelFormat::Rgb24)?;
                }
                (picture, YuvKind::of_video(VideoDecoder::colour(video), height))
            }
            Codec::Mjpeg => {
                let picture = motion.decode_picture(&packet.data)?.picture;
                (if is_rgb { picture.to_rgb()? } else { picture.into_picture()? }, YuvKind::JPEG)
            }
            _ => (StillImage::decode(&packet.data)?.into_picture()?, YuvKind::JPEG),
        };
        // The first one says how large all are.
        resizer.fit(&mut picture)?;
        count += 1;
        take(picture, kind, time)?;
    }
    Ok(Made { count, warning: None })
}

/// Where the pictures of a track come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    /// Filters, which have made RGBA of them.
    Filters,
    /// The input, where they are more than those of a video.
    Own,
    Video,
}

impl Origin {
    fn of(video: &Track, args: &TranscodeArgs) -> Self {
        let TrackKind::Video { display, .. } = video.kind else {
            return Origin::Video;
        };
        match video.codec {
            Codec::RawVideo(PixelFormat::Rgba) if maker(video.id).is_some() => Origin::Filters,
            // These have to be turned, or go through filters.
            _ if display.rotation != Rotation::None || !args.filters.is_empty() => Origin::Video,
            Codec::RawVideo(PixelFormat::Yuv420p) => Origin::Video,
            Codec::RawVideo(
                PixelFormat::Gray
                | PixelFormat::Rgb24
                | PixelFormat::Bgr24
                | PixelFormat::Rgba
                | PixelFormat::Bgra
                | PixelFormat::Gbrp
                | PixelFormat::Yuv422p
                | PixelFormat::Yuv444p,
            ) => Origin::Own,
            codec if codec.is_picture() => Origin::Own,
            _ => Origin::Video,
        }
    }
}

/// Whether the pictures of a track have to go through [`each_in`] to come out in
/// `format` as they are in the input: as frames of a video they would lose colours.
pub fn keeps_more(video: &Track, args: &TranscodeArgs, format: PixelFormat) -> bool {
    !is_yuv(format) && Origin::of(video, args) != Origin::Video
}

/// Hand on the pictures of a track in this format, for raw video.
pub fn each_in(
    format: PixelFormat,
    demuxer: Box<dyn Demuxer>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
    mut take: impl FnMut(Picture) -> Result<(), Failure>,
) -> Result<(), Failure> {
    each_rgb(demuxer, video, args, window, |picture, _, _| take(reordered(picture, format)?))?;
    Ok(())
}

/// A picture in RGB or grey with its samples in another order, or as grey. Alpha is
/// dropped where there is no place for it.
fn reordered(picture: Picture, format: PixelFormat) -> Result<Picture, Error> {
    if picture.format == format {
        return Ok(picture);
    }
    let (width, height) = (picture.width, picture.height);
    if format == PixelFormat::Gray {
        let job = ScaleJob {
            out_width: width,
            out_height: height,
            out_format: format,
            kernel: BICUBIC,
            matrix: YuvKind::JPEG.matrix,
            in_range: Range::Full,
            out_range: Range::Full,
        };
        return Scaler::new(width, height, picture.format, &job)?.run(&picture);
    }
    let raw = picture.to_raw()?;
    let pixels: Vec<[u8; 4]> = match picture.format {
        PixelFormat::Gray => raw.iter().map(|&gray| [gray, gray, gray, 255]).collect(),
        PixelFormat::Rgb24 => raw.as_chunks().0.iter().map(|&[r, g, b]| [r, g, b, 255]).collect(),
        PixelFormat::Rgba => raw.as_chunks().0.to_vec(),
        PixelFormat::Bgr24 => raw.as_chunks().0.iter().map(|&[b, g, r]| [r, g, b, 255]).collect(),
        PixelFormat::Bgra => raw.as_chunks().0.iter().map(|&[b, g, r, a]| [r, g, b, a]).collect(),
        PixelFormat::Gbrp => {
            let (green, others) = raw.split_at(raw.len() / 3);
            let (blue, red) = others.split_at(green.len());
            red.iter().zip(green).zip(blue).map(|((&r, &g), &b)| [r, g, b, 255]).collect()
        }
        other => return Err(Error::Encode(format!("{} as {}", other.name(), format.name()))),
    };
    let pick = |order: &[usize]| -> Vec<u8> {
        pixels.iter().flat_map(|pixel| order.iter().map(|&channel| pixel[channel])).collect()
    };
    let samples = match format {
        PixelFormat::Rgb24 => pick(&[0, 1, 2]),
        PixelFormat::Bgr24 => pick(&[2, 1, 0]),
        PixelFormat::Rgba => pick(&[0, 1, 2, 3]),
        PixelFormat::Bgra => pick(&[2, 1, 0, 3]),
        PixelFormat::Gbrp => [pick(&[1]), pick(&[2]), pick(&[0])].concat(),
        other => return Err(Error::Encode(format!("RGB as {}", other.name()))),
    };
    Picture::from_raw(format, width, height, &samples)
}

/// Hand on the pictures of a track in RGB or RGBA, wherever they come from, with
/// the palettes of those that are drawn with one.
fn each_rgb(
    demuxer: Box<dyn Demuxer>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
    mut take: impl FnMut(Picture, Option<Arc<Palette>>, Duration) -> Result<(), Failure>,
) -> Result<Made, Failure> {
    let colour = VideoDecoder::colour(video);
    match Origin::of(video, args) {
        Origin::Filters => each_rgba(demuxer, video, args, window, take),
        Origin::Own => each_own(demuxer, video, args, window, true, |picture, kind, time| {
            take(full_range(&picture, kind)?, None, time)
        }),
        Origin::Video => {
            let mut row = Row::new(args.threads);
            let mut take = |made: Result<(Picture, Duration), Error>| {
                let (picture, time) = made?;
                take(picture, None, time)
            };
            let made = each_picture(demuxer, video, args, window, |frame| {
                // Three bytes for each pixel.
                let weight = 3 * u64::from(frame.width) * u64::from(frame.height);
                let time = frame.pts;
                let made = row.push(weight, move || Ok((rgb(frame, colour)?, time)))?;
                made.map_or(Ok(()), &mut take)
            })?;
            while let Some(made) = row.next()? {
                take(made)?;
            }
            Ok(made)
        }
    }
}

/// Decode the video track into picture files, or a GIF or WebP file.
///
/// `open` opens the input again: a GIF file has its palette in front, which is
/// made for all pictures.
pub fn transcode_to_pictures(
    demuxer: Box<dyn Demuxer>,
    open: impl Fn() -> Result<Box<dyn Demuxer>, Failure>,
    tracks: &[Track],
    container: Container,
    args: &TranscodeArgs,
    window: &Window,
) -> Result<(), Failure> {
    let mut videos = tracks.iter().filter(|track| matches!(track.kind, TrackKind::Video { .. }));
    let video = videos.next().ok_or_else(|| Failure::unsupported("the input has no pictures"))?;
    warn_unsupported_rotation(video);
    let path = args.output.to_str().ok_or_else(|| Failure::usage("the name is not UTF-8"))?;
    let made = match container {
        Container::Gif => write_gif(demuxer, open, video, args, window)?,
        Container::Webp => write_webp(demuxer, video, args, window)?,
        _ => {
            let (made, bytes) = write_files(demuxer, video, path, args, window)?;
            return report(args, container, made, bytes);
        }
    };
    report(args, container, made, std::fs::metadata(path).map_or(0, |file| file.len()))
}

/// The time of the last picture, and how long one is shown.
struct Pace {
    last: Duration,
    step: Duration,
}

impl Pace {
    /// `usual` is how long a picture is shown that is the only one.
    fn new(usual: Duration) -> Self {
        Pace { last: Duration::ZERO, step: usual }
    }

    fn see(&mut self, time: Duration) {
        if time > self.last {
            self.step = time - self.last;
        }
        self.last = time;
    }

    /// The last picture is shown for as long as the one before it.
    fn end(&self) -> Duration {
        self.last + self.step
    }
}

/// How many bytes of pictures are kept while the palette of a GIF is made. More
/// are decoded again for the file itself.
const MOST_KEPT: usize = 512 << 20;

/// A GIF file that begins with its first picture.
struct GifOutput<'a> {
    args: &'a TranscodeArgs,
    options: GifOptions,
    writer: Option<GifWriter<BufWriter<File>>>,
    pace: Pace,
}

impl GifOutput<'_> {
    /// Add a picture, which can be one that is drawn with a palette already.
    fn take(
        &mut self,
        picture: &Picture,
        palette: Option<Arc<Palette>>,
        time: Duration,
    ) -> Result<(), Failure> {
        if self.writer.is_none() {
            let out = BufWriter::new(create_output(self.args)?);
            if let Some(palette) = &palette {
                self.options.palette = Some(Palette::clone(palette));
            }
            let options = self.options.clone();
            self.writer = Some(GifWriter::new(out, picture.width, picture.height, options)?);
        }
        self.pace.see(time);
        Ok(self.writer.as_mut().map_or(Ok(()), |writer| match palette {
            Some(palette) => writer.write_drawn(picture, time, palette),
            None => writer.write(picture, time),
        })?)
    }
}

fn write_gif(
    demuxer: Box<dyn Demuxer>,
    open: impl Fn() -> Result<Box<dyn Demuxer>, Failure>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
) -> Result<Made, Failure> {
    let repeats = args.pictures.repeats.unwrap_or(0);
    // The file counts how often it plays, and 0 is for without end.
    let plays = if repeats == 0 { 0 } else { (repeats + 1).unsigned_abs().max(1) };
    let options = GifOptions { plays, threads: args.threads, ..GifOptions::default() };
    let pace = Pace::new(Duration::from_millis(100));
    let mut output = GifOutput { args, options, writer: None, pace };
    let has_palettes = Origin::of(video, args) == Origin::Filters && !video.extra_data.is_empty();
    let made = if has_palettes {
        each_rgb(demuxer, video, args, window, |picture, palette, time| {
            output.take(&picture, palette, time)
        })?
    } else {
        // The palette stands in front of all pictures, and is made of them.
        let mut maker = PaletteMaker::new();
        let mut kept = Some(Vec::new());
        let mut bytes = 0;
        let made = each_rgb(demuxer, video, args, window, |picture, _, time| {
            maker.add_picture(&picture)?;
            bytes += picture.planes.iter().map(|plane| plane.len()).sum::<usize>();
            kept = kept.take().filter(|_| bytes <= MOST_KEPT);
            if let Some(kept) = &mut kept {
                kept.push((picture, time));
            }
            Ok(())
        })?;
        output.options.palette = Some(maker.finish());
        if let Some(kept) = kept {
            for (picture, time) in kept {
                output.take(&picture, None, time)?;
            }
            made
        } else {
            each_rgb(open()?, video, args, window, |picture, _, time| {
                output.take(&picture, None, time)
            })?
        }
    };
    let GifOutput { writer, pace, .. } = output;
    let writer = writer.ok_or_else(|| Failure::unsupported("the input has no pictures"))?;
    writer.finish(pace.end())?;
    Ok(made)
}

fn write_webp(
    demuxer: Box<dyn Demuxer>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
) -> Result<Made, Failure> {
    // Here ffmpeg counts how often the file plays, and once is usual.
    let plays = args.pictures.repeats.map_or(1, |plays| plays.unsigned_abs().min(65_535) as u16);
    let quality = args.pictures.webp_quality();
    let options = WebpOptions { quality, effort: args.pictures.effort(6), plays, threads: args.threads };
    let mut writer = None;
    let mut pace = Pace::new(Duration::from_millis(100));
    let mut take = |picture: Picture, kind: YuvKind, time| {
        let can_stay = quality.is_some() && webp::can_take(picture.format, kind);
        let picture = if can_stay { picture } else { full_range(&picture, kind)? };
        if writer.is_none() {
            let out = BufWriter::new(create_output(args)?);
            writer = Some(WebpWriter::new(out, picture.width, picture.height, options.clone())?);
        }
        pace.see(time);
        Ok(writer.as_mut().map_or(Ok(()), |writer| writer.write(&picture, kind, time))?)
    };
    let colour = VideoDecoder::colour(video);
    let made = match Origin::of(video, args) {
        Origin::Filters => each_rgba(demuxer, video, args, window, |picture, _, time| {
            take(picture, YuvKind::JPEG, time)
        })?,
        // Lossy files have 4:2:0, as most JPEG files do.
        Origin::Own => each_own(demuxer, video, args, window, quality.is_none(), take)?,
        Origin::Video => each_picture(demuxer, video, args, window, |frame| {
            let (kind, time) = (YuvKind::of_video(colour, frame.height), frame.pts);
            take(frame.into(), kind, time)
        })?,
    };
    let writer = writer.ok_or_else(|| Failure::unsupported("the input has no pictures"))?;
    writer.finish(pace.end())?;
    Ok(made)
}

/// One file for each picture. Returns how large they are together as well.
fn write_files(
    demuxer: Box<dyn Demuxer>,
    video: &Track,
    path: &str,
    args: &TranscodeArgs,
    window: &Window,
) -> Result<(Made, u64), Failure> {
    let shape = Pictures::new(video, args, window)?.shape().pixels;
    let format = ImageFormat::from_path(Path::new(path));
    let is_rgb = format != Some(ImageFormat::Jpeg);
    let options = ImageOptions {
        quality: Quality::Scale(args.pictures.scale.unwrap_or(2)),
        webp_quality: args.pictures.webp_quality(),
        pixel_aspect: shape.filter(|shape| !shape.is_square()),
        effort: args.pictures.effort(if format == Some(ImageFormat::Webp) { 6 } else { 9 }),
    };
    let format = format.ok_or_else(|| Failure::usage(format!("`{path}` is not a picture file")))?;
    let start = args.pictures.output_start.unwrap_or(1);
    let mut writer = ImageWriter::new(path, start, options)?;
    let mut bytes = 0;
    let mut write = |file: Result<Vec<u8>, Error>| {
        let next = writer.next_path();
        if !args.overwrite && next.exists() {
            return Err(Failure::output_exists(&next));
        }
        bytes += writer.write_file(&file?)?;
        Ok(())
    };
    // The files are written in their order, but none has to do with another one.
    // Those of WebP use all threads for one picture.
    let mut row = Row::new(if format == ImageFormat::Webp { 1 } else { args.threads });
    let mut encode = |picture: Picture, kind: YuvKind| {
        let weight = picture.planes.iter().map(|plane| 2 * plane.len() as u64).sum();
        let file = row.push(weight, move || {
            let picture = match picture.format {
                PixelFormat::Rgba => without_alpha(picture)?,
                _ => picture,
            };
            encode_image(&picture, kind, format, &options)
        })?;
        file.map_or(Ok(()), &mut write)
    };
    let colour = VideoDecoder::colour(video);
    let made = match Origin::of(video, args) {
        Origin::Filters => each_rgba(demuxer, video, args, window, |picture, _, _| {
            encode(picture, YuvKind::JPEG)
        })?,
        Origin::Own => each_own(demuxer, video, args, window, is_rgb, |picture, kind, _| {
            encode(picture, kind)
        })?,
        Origin::Video => each_picture(demuxer, video, args, window, |frame| {
            let kind = YuvKind::of_video(colour, frame.height);
            encode(frame.into(), kind)
        })?,
    };
    while let Some(file) = row.next()? {
        write(file)?;
    }
    Ok((made, bytes))
}

fn report(args: &TranscodeArgs, container: Container, made: Made, bytes: u64) -> Result<(), Failure> {
    let Made { count, warning } = made;
    if let Some(warning) = warning {
        caution!("{warning}");
    }
    let (path, size) = (args.output.display(), format_size(bytes));
    note!("Output #0, {container}, to '{path}': {count} frames, {size}");
    Ok(())
}

/// What came of a track's pictures.
struct Made {
    count: u64,
    /// About those that were left out.
    warning: Option<String>,
}

/// Decode a track and hand on the pictures that the output gets, with times
/// from its start.
fn each_picture(
    mut demuxer: Box<dyn Demuxer>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
    mut take: impl FnMut(Frame) -> Result<(), Failure>,
) -> Result<Made, Failure> {
    let mut pictures = Pictures::new(video, args, window)?;
    let choice = RefCell::new(Choice::new(args, window));
    let mut count = 0;
    let mut take = |mut frame: Frame| {
        let Some(pts) = choice.borrow_mut().time(frame.pts) else {
            return Ok(());
        };
        frame.pts = pts;
        count += 1;
        take(frame)
    };
    while choice.borrow().left > 0 {
        match demuxer.read_packet()? {
            Some(packet) if packet.track != video.id => {}
            Some(packet) => pictures.push(&packet, &mut take)?,
            None => {
                pictures.finish(&mut take)?;
                break;
            }
        }
    }
    Ok(Made { count, warning: pictures.warning() })
}

/// A picture in RGBA as RGB, if none of it is transparent.
fn without_alpha(picture: Picture) -> Result<Picture, Error> {
    let (pixels, _) = picture.planes[0].as_chunks::<4>();
    if pixels.iter().any(|pixel| pixel[3] != 255) {
        return Ok(picture);
    }
    let raw: Vec<u8> = pixels.iter().flat_map(|&[red, green, blue, _]| [red, green, blue]).collect();
    Picture::from_raw(PixelFormat::Rgb24, picture.width, picture.height, &raw)
}

/// A decoded picture in RGB, for a GIF file.
fn rgb(frame: Frame, colour: Colour) -> Result<Picture, Error> {
    let kind = YuvKind::of_video(colour, frame.height);
    let job = ScaleJob {
        out_width: frame.width,
        out_height: frame.height,
        out_format: PixelFormat::Rgb24,
        kernel: Kernel::Bilinear,
        matrix: kind.matrix,
        in_range: kind.range,
        out_range: Range::Full,
    };
    Scaler::new(frame.width, frame.height, PixelFormat::Yuv420p, &job)?.run(&Picture::from(frame))
}
