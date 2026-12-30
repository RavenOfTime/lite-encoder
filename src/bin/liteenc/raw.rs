//! `-c:v rawvideo`: decoded pictures into a `.y4m` file, or without anything
//! around them.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;

use lite_encoder::demux::Demuxer;
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::filter::{self, Picture, PixelFormat, ScaleJob, Scaler};
use lite_encoder::media::{Frame, Track, TrackKind};
use lite_encoder::mux::y4m::{Y4mFormat, Y4mWriter};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::TranscodeArgs;
use crate::cut::Window;
use crate::filters::crew::Row;
use crate::filters::BICUBIC;
use crate::frame_rate::{stated_rate, Times};
use crate::images;
use crate::run::{create_output, format_size, warn_unsupported_rotation, Failure};
use crate::say::{caution, note};
use crate::video::{is_yuv, Pictures, Stated, VideoDecoder};

/// Decode the video track and write every picture once.
///
/// `open` opens the input for the last time, unless the demuxer it gets, which
/// nobody has read from, will do. The frame rate stands at the front of the
/// output, so an input that has times of its own is read once for them
/// before anything is decoded.
pub fn transcode_to_raw(
    demuxer: Box<dyn Demuxer>,
    open: impl Fn(Option<Box<dyn Demuxer>>) -> Result<Box<dyn Demuxer>, Failure>,
    has_times: bool,
    tracks: &[Track],
    container: Container,
    args: &TranscodeArgs,
    window: &Window,
) -> Result<(), Failure> {
    // `choose_tracks` leaves one, and that has pictures.
    let [video @ Track { kind: TrackKind::Video { .. }, .. }] = tracks else {
        return Err(Failure::unsupported("raw video is one video track"));
    };
    let mut pictures = Pictures::new(video, args, window)?;
    pictures.limit(args.pictures.count);
    warn_unsupported_rotation(video);

    let stated = Stated::of(video);
    let mut unread = Some(demuxer);
    let frame_rate = match pictures.rate().or(args.frame_rate()) {
        Some(rate) => rate,
        None if has_times && window.is_cut() => {
            window.times(video.id).map_or(stated_rate(None), |t| t.frame_rate(stated.frame_rate))
        }
        None if has_times => {
            let mut times = Times::default();
            // This demuxer goes before the next one comes: either can hold its
            // own copy of every packet.
            if let Some(mut demuxer) = unread.take() {
                while let Some(pkt) = demuxer.read_packet_if(&mut |_| false)? {
                    if pkt.track == video.id {
                        times.add(pkt.pts);
                    }
                }
            }
            times.frame_rate(stated.frame_rate)
        }
        None => stated_rate(stated.frame_rate),
    };

    let mut demuxer = open(unread)?;

    let file = BufWriter::new(create_output(args)?);
    let mut output = if container == Container::Y4m {
        Output::Y4m {
            file: Some(file),
            writer: None,
            format: Y4mFormat {
                width: 0,
                height: 0,
                frame_rate,
                pixel_aspect: pictures.shape().pixels,
                full_range: VideoDecoder::colour(video).full_range,
            },
        }
    } else {
        let (_, height) = pictures.shape().size;
        let kind = YuvKind::of_video(VideoDecoder::colour(video), height);
        let row = Row::new(args.threads);
        Output::Bare { file, format: args.pixel_format, kind, scaler: None, row, bytes: 0 }
    };
    let mut frames = 0u64;
    if let Output::Bare { file, format, bytes, .. } = &mut output {
        if images::keeps_more(video, args, *format) {
            images::each_in(*format, demuxer, video, args, window, |picture| {
                frames += 1;
                append(file, bytes, &picture.to_raw()?)
            })?;
            return report(output, frames, container, args, pictures.shape().size);
        }
    }
    while let Some(pkt) = demuxer.read_packet()? {
        if pkt.track != video.id {
            continue;
        }
        pictures.push(&pkt, &mut |frame| {
            frames += 1;
            output.write(&frame)
        })?;
    }
    pictures.finish(&mut |frame| {
        frames += 1;
        output.write(&frame)
    })?;
    if let Some(warning) = pictures.warning() {
        caution!("{warning}");
    }
    report(output, frames, container, args, pictures.shape().size)
}

/// Finish the output and say what is in it.
fn report(
    output: Output,
    frames: u64,
    container: Container,
    args: &TranscodeArgs,
    size: (u32, u32),
) -> Result<(), Failure> {
    let bytes = output.finalize(size)?;
    note!(
        "Output #0, {container}, to '{}': {frames} frames, {}",
        args.output_name(),
        format_size(bytes)
    );
    Ok(())
}

/// The output file.
enum Output {
    /// Its header waits for the first picture, whose size is the real one: a
    /// container can state another.
    Y4m {
        /// Taken by `writer` when the header is written.
        file: Option<BufWriter<File>>,
        writer: Option<Y4mWriter<BufWriter<File>>>,
        /// The header, but for the size.
        format: Y4mFormat,
    },
    /// Only the samples.
    Bare {
        file: BufWriter<File>,
        format: PixelFormat,
        /// What the samples of the decoded pictures mean.
        kind: YuvKind,
        /// What makes `format` of pictures of one size.
        scaler: Option<((u32, u32), Arc<Scaler>)>,
        /// The pictures that are being converted.
        row: Row<Result<Vec<u8>, Error>>,
        bytes: u64,
    },
}

impl Output {
    fn write(&mut self, frame: &Frame) -> Result<(), Failure> {
        let size = (frame.width, frame.height);
        match self {
            Output::Y4m { file, writer, format } => {
                Ok(y4m_writer(file, writer, format, size)?.write_frame(frame)?)
            }
            Output::Bare { file, format, kind, scaler, row, bytes } => {
                let picture = Picture::from(frame.clone());
                if *format == PixelFormat::Yuv420p {
                    return append(file, bytes, &picture.to_raw()?);
                }
                if scaler.as_ref().is_none_or(|(of, _)| *of != size) {
                    let job = job(*format, *kind, size);
                    let new = Scaler::new(size.0, size.1, picture.format, &job)?;
                    *scaler = Some((size, Arc::new(new)));
                }
                let (_, scaler) = scaler.as_ref().expect("made above");
                let scaler = scaler.clone();
                // Up to four bytes for each pixel.
                let weight = 4 * u64::from(size.0) * u64::from(size.1);
                match row.push(weight, move || scaler.run(&picture)?.to_raw())? {
                    Some(raw) => append(file, bytes, &raw?),
                    None => Ok(()),
                }
            }
        }
    }

    /// Finish the file and report its size. `size` goes into the header when
    /// there was no picture.
    fn finalize(self, size: (u32, u32)) -> Result<u64, Failure> {
        match self {
            Output::Y4m { mut file, mut writer, format } => {
                y4m_writer(&mut file, &mut writer, &format, size)?;
                Ok(writer.expect("made above").finalize()?)
            }
            Output::Bare { mut file, mut row, mut bytes, .. } => {
                while let Some(raw) = row.next()? {
                    append(&mut file, &mut bytes, &raw?)?;
                }
                file.flush().map_err(Error::from)?;
                Ok(bytes)
            }
        }
    }
}

/// Write the samples of one picture, and count them.
fn append(file: &mut BufWriter<File>, bytes: &mut u64, raw: &[u8]) -> Result<(), Failure> {
    file.write_all(raw).map_err(Error::from)?;
    *bytes += raw.len() as u64;
    Ok(())
}

/// The writer, after writing the header if that is still to be done.
fn y4m_writer<'a>(
    file: &mut Option<BufWriter<File>>,
    writer: &'a mut Option<Y4mWriter<BufWriter<File>>>,
    format: &Y4mFormat,
    (width, height): (u32, u32),
) -> Result<&'a mut Y4mWriter<BufWriter<File>>, Failure> {
    if let Some(file) = file.take() {
        *writer = Some(Y4mWriter::new(file, Y4mFormat { width, height, ..*format })?);
    }
    Ok(writer.as_mut().expect("made when the file was taken"))
}

/// From decoded pictures to `format`. RGB and grey have the full range, and
/// YUV keeps the one it has.
fn job(format: PixelFormat, kind: YuvKind, (width, height): (u32, u32)) -> ScaleJob {
    ScaleJob {
        out_width: width,
        out_height: height,
        out_format: format,
        kernel: BICUBIC,
        matrix: kind.matrix,
        in_range: kind.range,
        out_range: if is_yuv(format) { kind.range } else { filter::Range::Full },
    }
}
