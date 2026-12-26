//! Picture files: single and numbered ones as input and output, and GIF.
//!
//! As input they are a demuxer whose packets are whole picture files, so that
//! every other part of `liteenc` treats them as it does a video.

use std::cell::Cell;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::codec::bmp;
use lite_encoder::codec::gif::{GifFrame, GifOptions, GifReader, GifWriter, PaletteMaker};
use lite_encoder::codec::jpeg::{Quality, YuvKind};
use lite_encoder::demux::images::{
    ImageFile, ImageFormat, ImageReader, ImageReaderOptions, NamePattern, StillImage,
};
use lite_encoder::demux::Demuxer;
use lite_encoder::filter::{Kernel, Picture, PixelFormat, Range, ScaleJob, Scaler};
use lite_encoder::media::{
    Codec, Colour, Display, Frame, Packet, PixelAspect, Track, TrackId, TrackKind,
};
use lite_encoder::mux::images::{ImageOptions, ImageWriter};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::{InputArgs, TranscodeArgs, DEFAULT_FRAME_RATE};
use crate::cut::Window;
use crate::filters;
use crate::glob;
use crate::run::{
    cannot_read, create_output, format_size, warn_unsupported_rotation, Failure, EXIT_ERROR,
};
use crate::say::{caution, note};
use crate::video::{Pictures, VideoDecoder};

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

/// Decode the video track into picture files or a GIF file.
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
    let colour = VideoDecoder::colour(video);
    let path = args.output.to_str().ok_or_else(|| Failure::usage("the name is not UTF-8"))?;
    if container == Container::Gif {
        let mut maker = PaletteMaker::new();
        each_picture(demuxer, video, args, window, |frame| Ok(maker.add_picture(&rgb(frame, colour)?)?))?;
        let repeats = args.pictures.repeats.unwrap_or(0);
        let options = GifOptions {
            palette: Some(maker.finish()),
            // The file counts how often it plays, and 0 is for without end.
            plays: if repeats == 0 { 0 } else { (repeats + 1).unsigned_abs().max(1) },
            ..GifOptions::default()
        };
        let mut writer = None;
        let (mut last, mut step) = (Duration::ZERO, Duration::from_millis(100));
        let made = each_picture(open()?, video, args, window, |frame| {
            if writer.is_none() {
                let out = BufWriter::new(create_output(args)?);
                writer = Some(GifWriter::new(out, frame.width, frame.height, options.clone())?);
            }
            if frame.pts > last {
                step = frame.pts - last;
            }
            last = frame.pts;
            let picture = rgb(frame, colour)?;
            Ok(writer.as_mut().map_or(Ok(()), |writer| writer.write(&picture, last))?)
        })?;
        let writer = writer.ok_or_else(|| Failure::unsupported("the input has no pictures"))?;
        writer.finish(last + step)?;
        return report(args, container, made, std::fs::metadata(path).map_or(0, |file| file.len()));
    }

    let shape = Pictures::new(video, args, window)?.shape().pixels;
    let options = ImageOptions {
        quality: Quality::Scale(args.pictures.scale.unwrap_or(2)),
        pixel_aspect: shape.filter(|shape| !shape.is_square()),
        ..ImageOptions::default()
    };
    let start = args.pictures.output_start.unwrap_or(1);
    let mut writer = ImageWriter::new(path, start, options)?;
    let mut bytes = 0;
    let made = each_picture(demuxer, video, args, window, |frame| {
        let next = writer.next_path();
        if !args.overwrite && next.exists() {
            return Err(Failure::output_exists(&next));
        }
        bytes += writer.write_frame(frame, colour)?;
        Ok(())
    })?;
    report(args, container, made, bytes)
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
///
/// With `-r` after the input there is one for each of its steps of time: the
/// first picture that is not before it.
fn each_picture(
    mut demuxer: Box<dyn Demuxer>,
    video: &Track,
    args: &TranscodeArgs,
    window: &Window,
    mut take: impl FnMut(Frame) -> Result<(), Failure>,
) -> Result<Made, Failure> {
    let mut pictures = Pictures::new(video, args, window)?;
    let most = args.pictures.count.unwrap_or(u64::MAX);
    let count = Cell::new(0);
    let mut steps = 0_u32;
    let mut take = |mut frame: Frame| {
        if count.get() == most {
            return Ok(());
        }
        frame.pts = frame.pts.saturating_sub(window.from);
        if let Some((rate, seconds)) = args.output_frame_rate {
            // Half a millisecond for files that count in milliseconds.
            let time = frame.pts + Duration::from_micros(500);
            if time < Duration::from_secs(u64::from(steps) * u64::from(seconds)) / rate {
                return Ok(());
            }
            steps = (time.as_secs_f64() * f64::from(rate) / f64::from(seconds)) as u32 + 1;
        }
        count.set(count.get() + 1);
        take(frame)
    };
    while count.get() < most {
        match demuxer.read_packet()? {
            Some(packet) if packet.track != video.id => {}
            Some(packet) => pictures.push(&packet, &mut take)?,
            None => {
                pictures.finish(&mut take)?;
                break;
            }
        }
    }
    Ok(Made { count: count.get(), warning: pictures.warning() })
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
