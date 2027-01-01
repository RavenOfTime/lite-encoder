//! Decoding one picture: the part of it that can run beside other pictures.

use std::sync::Arc;

use super::motion::InterSlice;
use super::picture::{Output, Picture};
use super::sample::Sample;
use super::slice_data::{decode_slice_segment, Segment, Workspace};
use super::unit::CodedPicture;
use super::window::FrameWriter;
use crate::codec::frame_threads::Stop;
use crate::Error;

/// Everything it takes to decode a picture. All that depends on the pictures
/// before it is worked out; only their samples and motion may be missing yet.
pub struct PictureJob<S> {
    pub coded: Arc<CodedPicture>,
    /// `PicOrderCntVal`.
    pub poc: i32,
    /// What each slice segment predicts from, up to the first for which that
    /// could not be worked out.
    pub inter: Vec<InterSlice<S>>,
    /// Why it could not be for the one after those. The slice segments before
    /// it are decoded first, since an error in one of them comes first too.
    pub broken: Option<Error>,
    pub output: Output<S>,
    /// Whether to run the loop filters.
    pub filtered: bool,
    /// Whether to do more than parse.
    pub reconstruct: bool,
    /// Test hook: panic once every slice segment is decoded, when most rows are
    /// published and the last ones are not.
    #[cfg(test)]
    pub panics: bool,
}

/// The memory one picture is decoded in, kept for the next one.
pub struct JobMemory<S: Sample> {
    picture: Picture<S>,
    workspace: Workspace<S>,
}

impl<S: Sample> Default for JobMemory<S> {
    fn default() -> Self {
        JobMemory { picture: Picture::default(), workspace: Workspace::default() }
    }
}

impl<S: Sample> PictureJob<S> {
    /// Decodes the picture and returns what is shown of it. Its rows are
    /// published on the way.
    pub fn run(self, memory: &mut JobMemory<S>, stop: &Stop) -> Result<FrameWriter<S>, Error> {
        let JobMemory { picture, workspace } = memory;
        let coded = &*self.coded;
        picture.begin(&coded.sps, &coded.pps, self.poc, self.filtered, self.output, stop.clone());
        workspace.begin_picture(&coded.settings);
        let decoded = decode_segments(coded, &self.inter, self.broken, self.reconstruct, picture, workspace);
        #[cfg(test)]
        assert!(!self.panics, "a test asked for this panic");
        match decoded {
            Ok(()) => picture.finish(),
            Err(error) => {
                picture.abandon();
                Err(error)
            }
        }
    }
}

fn decode_segments<S: Sample>(
    coded: &CodedPicture,
    inter: &[InterSlice<S>],
    broken: Option<Error>,
    reconstruct: bool,
    picture: &mut Picture<S>,
    workspace: &mut Workspace<S>,
) -> Result<(), Error> {
    let settings = &coded.settings;
    // The tile scan address after the last coding tree block decoded, and how
    // many were.
    let (mut next, mut decoded) = (0, 0);
    for (index, segment) in coded.segments.iter().enumerate() {
        if segment.start_ts < next {
            return Err(Error::Decode("H.265 slice segments overlap in the picture".into()));
        }
        let Some(inter) = inter.get(index) else {
            break;
        };
        let segment = Segment { header: &segment.header, data: segment.data(), start: segment.start_ts, inter };
        next = decode_slice_segment(picture, workspace, settings, &segment, reconstruct)?;
        decoded += next - segment.start;
    }
    if let Some(error) = broken {
        return Err(error);
    }
    match settings.tiles.ctb_count() - decoded {
        0 => Ok(()),
        missing => Err(Error::Decode(format!("H.265 picture is missing {missing} CTBs"))),
    }
}
