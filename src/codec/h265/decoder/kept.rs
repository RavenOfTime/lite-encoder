//! What the decoder keeps from one picture to the next, for both types that
//! samples are kept in. All that has to name the two types is here.

use std::sync::Arc;

use super::dpb::DpbEntry;
use super::job::JobMemory;
use super::reference::{Band, Format};
use super::sample::Sample;
use super::window::FrameWriter;
use super::{DecodedPicture, Outcome};
use crate::codec::frame_threads::Stash;

/// Buffers of finished pictures, to be used again.
pub struct Pool<S> {
    pub bands: Arc<Stash<Band<S>>>,
    pub memories: Arc<Stash<JobMemory<S>>>,
}

impl<S> Default for Pool<S> {
    fn default() -> Self {
        Pool { bands: Arc::default(), memories: Arc::default() }
    }
}

/// The buffers for each type of samples, and the format they are for. Only one
/// of the two has any.
#[derive(Default)]
pub struct Buffers {
    pub format: Format,
    pub eight: Pool<u8>,
    pub deep: Pool<u16>,
}

/// The decoded picture buffer. All pictures of a coded video sequence are of
/// the same format.
pub enum Dpb {
    Eight(Vec<DpbEntry<u8>>),
    Deep(Vec<DpbEntry<u16>>),
}

/// A type that the samples of a whole picture are kept in.
pub trait Stored: Sample {
    fn pool(buffers: &Buffers) -> &Pool<Self>;

    /// The pictures in the buffer, or `None` if they are of the other type.
    fn entries(dpb: &Dpb) -> Option<&[DpbEntry<Self>]>;

    fn dpb(entries: Vec<DpbEntry<Self>>) -> Dpb;

    fn outcome(picture: DecodedPicture<FrameWriter<Self>>, format: &Format) -> Outcome;
}

impl Stored for u8 {
    fn pool(buffers: &Buffers) -> &Pool<u8> {
        &buffers.eight
    }

    fn entries(dpb: &Dpb) -> Option<&[DpbEntry<u8>]> {
        match dpb {
            Dpb::Eight(entries) => Some(entries),
            Dpb::Deep(entries) => entries.is_empty().then_some(&[]),
        }
    }

    fn dpb(entries: Vec<DpbEntry<u8>>) -> Dpb {
        Dpb::Eight(entries)
    }

    fn outcome(picture: DecodedPicture<FrameWriter<u8>>, _format: &Format) -> Outcome {
        Outcome::Picture(Box::new(picture.map(FrameWriter::<u8>::into_frame)))
    }
}

impl Stored for u16 {
    fn pool(buffers: &Buffers) -> &Pool<u16> {
        &buffers.deep
    }

    fn entries(dpb: &Dpb) -> Option<&[DpbEntry<u16>]> {
        match dpb {
            Dpb::Deep(entries) => Some(entries),
            Dpb::Eight(entries) => entries.is_empty().then_some(&[]),
        }
    }

    fn dpb(entries: Vec<DpbEntry<u16>>) -> Dpb {
        Dpb::Deep(entries)
    }

    fn outcome(picture: DecodedPicture<FrameWriter<u16>>, format: &Format) -> Outcome {
        Outcome::DeepPicture(Box::new(picture.map(|frame| frame.into_frame(format))))
    }
}
