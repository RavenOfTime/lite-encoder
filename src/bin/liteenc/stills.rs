//! Video whose pictures are files of their own: Motion JPEG and PNG.
//!
//! No picture depends on another, so as many as there are threads are encoded
//! at the same time.

use std::time::Duration;

use lite_encoder::codec::jpeg::{Quality, YuvKind};
use lite_encoder::demux::images::ImageFormat;
use lite_encoder::filter::Picture;
use lite_encoder::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect, TrackId};
use lite_encoder::mux::images::{encode_image, ImageOptions};
use lite_encoder::Error;

/// The quality of pictures when none is given, from 1 (best) to 31. Files of
/// one picture have a better one, but a video is made of many.
const USUAL_QUALITY: u8 = 4;

pub struct Stills {
    track: TrackId,
    codec: Codec,
    format: ImageFormat,
    colour: Colour,
    options: ImageOptions,
    threads: usize,
    waiting: Vec<(Duration, Picture)>,
}

impl Stills {
    /// The codecs that [`Stills::new`] takes.
    pub const CODECS: [Codec; 2] = [Codec::Mjpeg, Codec::Png];

    /// `colour` says what the samples of the pictures mean. 0 `threads` are as
    /// many as the machine has cores.
    pub fn new(
        track: TrackId,
        codec: Codec,
        colour: Colour,
        pixels: Option<PixelAspect>,
        quality: Option<u8>,
        threads: usize,
    ) -> Self {
        let cores = || std::thread::available_parallelism().map_or(1, usize::from);
        Stills {
            track,
            codec,
            format: if codec == Codec::Png { ImageFormat::Png } else { ImageFormat::Jpeg },
            colour,
            options: ImageOptions {
                quality: Quality::Scale(quality.unwrap_or(USUAL_QUALITY)),
                pixel_aspect: pixels.filter(|shape| !shape.is_square()),
                ..ImageOptions::default()
            },
            // More would only take memory.
            threads: if threads == 0 { cores() } else { threads }.min(32),
            waiting: Vec::new(),
        }
    }

    /// What the colours of the encoded pictures are. JPEG has its own, and RGB
    /// needs none.
    pub fn colour(codec: Codec, colour: Colour) -> Colour {
        match codec {
            Codec::Mjpeg => Colour { matrix: 5, full_range: Some(true), ..colour },
            _ => Colour { matrix: 0, full_range: Some(true), ..colour },
        }
    }

    fn encode_waiting(&mut self) -> Result<Vec<Packet>, Error> {
        let waiting = std::mem::take(&mut self.waiting);
        let encode = |(pts, picture): &(Duration, Picture)| {
            let kind = YuvKind::of_video(self.colour, picture.height);
            let data = encode_image(picture, kind, self.format, &self.options)?.into();
            Ok(Packet { track: self.track, pts: *pts, keyframe: true, data })
        };
        if let [one] = &waiting[..] {
            return Ok(vec![encode(one)?]);
        }
        std::thread::scope(|scope| {
            let encode = &encode;
            let workers: Vec<_> =
                waiting.iter().map(|picture| scope.spawn(move || encode(picture))).collect();
            workers
                .into_iter()
                .map(|worker| {
                    let failed = |_| Err(Error::Encode("a picture could not be encoded".into()));
                    worker.join().unwrap_or_else(failed)
                })
                .collect()
        })
    }
}

impl Encoder for Stills {
    fn codec(&self) -> Codec {
        self.codec
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.waiting.push((frame.pts, Picture::from(frame.clone())));
        if self.waiting.len() < self.threads {
            return Ok(Vec::new());
        }
        self.encode_waiting()
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode(frame)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        self.encode_waiting()
    }

    fn extra_data(&self) -> Vec<u8> {
        Vec::new()
    }
}
