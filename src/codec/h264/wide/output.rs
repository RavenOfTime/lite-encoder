//! Finished pictures in the form that is asked for.
//!
//! What FFV1 and ProRes pictures become is what these become too, so the way
//! there is theirs: [`Planar`]. Here are only the few things that H.264 has and
//! they have not.

use std::time::Duration;

use super::super::format::{Chroma, SampleFormat};
use crate::codec::ffv1::planar::{AnyPicture, Colours, Form, Layout, Planar};
use crate::codec::jpeg::YuvKind;
use crate::media::Frame;

/// What to make of decoded pictures.
#[derive(Debug, Clone, Copy)]
pub struct Wanted {
    pub form: Form,
    /// What YUV to make of RGB.
    pub rgb: YuvKind,
}

impl Default for Wanted {
    fn default() -> Self {
        Self { form: Form::Eight, rgb: YuvKind::of_video(Default::default(), 0) }
    }
}

impl Wanted {
    /// A picture in the common format.
    pub fn of_frame(self, frame: Frame) -> AnyPicture {
        match self.form {
            Form::Eight | Form::Deep => AnyPicture::Eight(frame),
            Form::Whole => AnyPicture::Whole(Planar {
                pts: frame.pts,
                width: frame.width,
                height: frame.height,
                layout: Layout::YUV420,
                bits: 8,
                planes: frame
                    .planes
                    .iter()
                    .map(|plane| plane.iter().copied().map(u16::from).collect())
                    .collect(),
                concealed_macroblocks: frame.concealed_macroblocks,
            }),
        }
    }

    /// A picture in any other format.
    pub fn of_planar(self, mut picture: Planar) -> AnyPicture {
        if picture.layout.colours == Colours::Grey && self.form != Form::Whole {
            // Grey here is luma without chroma: its black is where that of a
            // colour picture is, and not at 0.
            picture.layout = Layout::YUV420;
            let size = (picture.width as usize, picture.height as usize);
            let (width, height) = picture.layout.plane_size(1, size);
            let grey = vec![1 << (picture.bits - 1); width * height];
            picture.planes.extend([grey.clone(), grey]);
        }
        picture.into_form(self.form, self.rgb)
    }
}

/// The picture that these planes make up. If luma and chroma have different
/// numbers of bits, those with fewer get as many as the others.
pub fn planar(
    format: SampleFormat,
    (width, height): (usize, usize),
    planes: [Vec<u16>; 3],
    pts: Duration,
    concealed_macroblocks: u32,
) -> Planar {
    let colours = match format.chroma {
        Chroma::Absent => Colours::Grey,
        Chroma::Quarter => Colours::Yuv { across: 1, down: 1 },
        Chroma::Half => Colours::Yuv { across: 1, down: 0 },
        Chroma::Full if format.rgb => Colours::Rgb,
        Chroma::Full => Colours::Yuv { across: 0, down: 0 },
    };
    let layout = Layout { colours, alpha: false };
    let bits = format.depths[0].max(format.depths[1]);
    let mut planes = Vec::from(planes);
    planes.truncate(layout.planes());
    for (plane, samples) in planes.iter_mut().enumerate() {
        let missing = bits - format.depths[usize::from(plane > 0)];
        if missing > 0 {
            samples.iter_mut().for_each(|sample| *sample <<= missing);
        }
    }
    Planar {
        pts,
        width: width as u32,
        height: height as u32,
        layout,
        bits: bits.into(),
        planes,
        concealed_macroblocks,
    }
}
