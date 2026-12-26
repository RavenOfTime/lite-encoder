//! `-c:v rawvideo`: decoded pictures into a `.y4m` file.

use std::fs::File;
use std::io::BufWriter;

use lite_encoder::demux::Demuxer;
use lite_encoder::media::{Frame, Track, TrackKind};
use lite_encoder::mux::y4m::{Y4mFormat, Y4mWriter};

use crate::args::TranscodeArgs;
use crate::cut::Window;
use crate::frame_rate::{stated_rate, Times};
use crate::run::{create_output, format_size, warn_unsupported_rotation, Failure};
use crate::video::{Pictures, Stated, VideoDecoder};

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
    window: &Window,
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
    let mut pictures = Pictures::new(video, args, window)?;
    pictures.limit(args.pictures.count);
    warn_unsupported_rotation(video);

    let stated = Stated::of(video);
    let frame_rate = match pictures.rate().or(args.frame_rate()) {
        Some(rate) => rate,
        None if has_times && window.is_cut() => {
            window.times(video.id).map_or(stated_rate(None), |t| t.frame_rate(stated.frame_rate))
        }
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
            pixel_aspect: pictures.shape().pixels,
            full_range: VideoDecoder::colour(video).full_range,
        },
    };
    let mut frames = 0u64;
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
        eprintln!("{warning}");
    }
    let bytes = output.finalize(pictures.shape().size)?;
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
