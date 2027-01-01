//! Video whose pictures are files of their own: Motion JPEG and PNG.
//!
//! No picture depends on another, so as many as there are threads are encoded
//! at the same time.

use lite_encoder::codec::jpeg::{Quality, YuvKind};
use lite_encoder::codec::still::StillKind;
use lite_encoder::demux::images::ImageFormat;
use lite_encoder::filter::Picture;
use lite_encoder::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect, TrackId};
use lite_encoder::mux::images::{encode_image, ImageOptions};
use lite_encoder::Error;

use crate::filters::crew::Row;

/// The quality of pictures when none is given, from 1 (best) to 31. Files of
/// one picture have a better one, but a video is made of many.
const USUAL_QUALITY: u8 = 4;

pub struct Stills {
    track: TrackId,
    codec: Codec,
    format: ImageFormat,
    colour: Colour,
    options: ImageOptions,
    row: Row<Result<Packet, Error>>,
}

impl Stills {
    /// The codecs that [`Stills::new`] takes.
    pub const CODECS: &'static [Codec] = &[
        Codec::Mjpeg,
        Codec::Png,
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
    ];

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
        Stills {
            track,
            codec,
            format: ImageFormat::from_codec(codec).unwrap_or(ImageFormat::Jpeg),
            colour,
            options: ImageOptions {
                quality: Quality::Scale(quality.unwrap_or(USUAL_QUALITY)),
                pixel_aspect: pixels.filter(|shape| !shape.is_square()),
                ..ImageOptions::default()
            },
            row: Row::new(threads),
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
}

impl Encoder for Stills {
    fn codec(&self) -> Codec {
        self.codec
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        let picture = Picture::from(frame.clone());
        let kind = YuvKind::of_video(self.colour, picture.height);
        let (track, pts, format, options) = (self.track, frame.pts, self.format, self.options);
        let weight = picture.planes.iter().map(|plane| 2 * plane.len() as u64).sum();
        let packet = self.row.push(weight, move || {
            let data = encode_image(&picture, kind, format, &options)?.into();
            Ok(Packet { track, pts, keyframe: true, data })
        })?;
        packet.into_iter().collect()
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        self.encode(frame)
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        std::iter::from_fn(|| self.row.next().and_then(Option::transpose).transpose()).collect()
    }

    fn extra_data(&self) -> Vec<u8> {
        Vec::new()
    }
}
