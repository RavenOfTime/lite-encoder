//! What the decoder keeps from one picture to the next, for each type that
//! samples are kept in, and what the pictures become in the end. All that has
//! to name the types is here.

use std::sync::Arc;

use super::dpb::DpbEntry;
use super::job::JobMemory;
use super::reference::{Band, Chroma, Format};
use super::sample::{Full, Sample, Wide, MAX_SHORT_DEPTH};
use super::slice_data::Settings;
use super::window::FrameWriter;
use super::{DecodedPicture, Outcome};
use crate::codec::ffv1::AnyPicture;
use crate::codec::frame_threads::Stash;
use crate::codec::h264::wide::output::{planar, Wanted};
use crate::codec::h265::info::sample_format;
use crate::codec::h265::params::Sps;

/// Which type the samples of a picture are kept in. The later ones have all
/// that the earlier ones have and more, and are slower.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Kind {
    /// `u8`.
    Eight,
    /// `u16`.
    Deep,
    /// [`Wide`].
    Wide,
    /// [`Full`].
    Full,
}

impl Kind {
    /// The fastest type for a picture.
    ///
    /// A picture can only predict from pictures of its own type, so the type
    /// has to be right for all of a coded video sequence from the start. But
    /// some tools are switched on by a PPS, which may come at any time. The
    /// profile tells whether one could: only those of the range extensions and
    /// later ones allow these tools (A.3.5).
    pub fn of(sps: &Sps, settings: &Settings) -> Kind {
        if settings.format.bit_depths.iter().any(|&bits| bits > MAX_SHORT_DEPTH) || settings.tools.ranges.is_some() {
            Kind::Full
        } else if settings.format.chroma != Chroma::QUARTER || settings.tools.any() || may_be_extended(sps) {
            Kind::Wide
        } else if settings.format.bit_depths == [8, 8] {
            Kind::Eight
        } else {
            Kind::Deep
        }
    }
}

/// Whether the profile allows tools of the range extensions. A stream that also
/// conforms to a profile of version 1 uses none of them.
fn may_be_extended(sps: &Sps) -> bool {
    let profile = &sps.profile_tier_level;
    let has = |idc: usize| {
        usize::from(profile.general_profile_idc) == idc || profile.general_profile_compatibility_flag[idc] != 0
    };
    !(1..=3).any(has) && (4..32).any(has)
}

/// Buffers of finished pictures, to be used again.
pub struct Pool<S: Sample> {
    pub bands: Arc<Stash<Band<S>>>,
    pub memories: Arc<Stash<JobMemory<S>>>,
}

impl<S: Sample> Default for Pool<S> {
    fn default() -> Self {
        Pool { bands: Arc::default(), memories: Arc::default() }
    }
}

/// The buffers for each type of samples, and the format they are for. As a rule
/// only one of them has any.
#[derive(Default)]
pub struct Buffers {
    pub format: Format,
    eight: Pool<u8>,
    deep: Pool<u16>,
    wide: Pool<Wide>,
    full: Pool<Full>,
}

impl Buffers {
    pub fn for_format(format: Format) -> Buffers {
        Buffers { format, ..Buffers::default() }
    }
}

/// The decoded picture buffer. All pictures of a coded video sequence are of
/// the same format.
pub enum Dpb {
    Eight(Vec<DpbEntry<u8>>),
    Deep(Vec<DpbEntry<u16>>),
    Wide(Vec<DpbEntry<Wide>>),
    Full(Vec<DpbEntry<Full>>),
}

impl Dpb {
    /// The type of the pictures in the buffer, if there are any.
    pub fn kind(&self) -> Option<Kind> {
        let (kind, is_empty) = match self {
            Dpb::Eight(entries) => (Kind::Eight, entries.is_empty()),
            Dpb::Deep(entries) => (Kind::Deep, entries.is_empty()),
            Dpb::Wide(entries) => (Kind::Wide, entries.is_empty()),
            Dpb::Full(entries) => (Kind::Full, entries.is_empty()),
        };
        (!is_empty).then_some(kind)
    }
}

/// What finished pictures are, and what they shall become.
#[derive(Clone, Copy)]
pub struct Shown {
    pub format: Format,
    /// Whether the planes are green, blue and red.
    pub rgb: bool,
    pub wanted: Wanted,
}

/// A type that the samples of a whole picture are kept in.
pub trait Stored: Sample {
    fn pool(buffers: &Buffers) -> &Pool<Self>;

    /// The pictures in the buffer, or `None` if they are of another type.
    fn entries(dpb: &Dpb) -> Option<&[DpbEntry<Self>]>;

    fn dpb(entries: Vec<DpbEntry<Self>>) -> Dpb;

    fn outcome(picture: DecodedPicture<FrameWriter<Self>>, shown: &Shown) -> Outcome;
}

macro_rules! stored {
    ($type:ty, $kind:ident, $pool:ident, $outcome:expr) => {
        impl Stored for $type {
            fn pool(buffers: &Buffers) -> &Pool<Self> {
                &buffers.$pool
            }

            fn entries(dpb: &Dpb) -> Option<&[DpbEntry<Self>]> {
                match dpb {
                    Dpb::$kind(entries) => Some(entries),
                    other => other.kind().is_none().then_some(&[]),
                }
            }

            fn dpb(entries: Vec<DpbEntry<Self>>) -> Dpb {
                Dpb::$kind(entries)
            }

            fn outcome(picture: DecodedPicture<FrameWriter<Self>>, shown: &Shown) -> Outcome {
                $outcome(picture, shown)
            }
        }
    };
}

stored!(u8, Eight, eight, |picture: DecodedPicture<FrameWriter<u8>>, _: &Shown| {
    Outcome::Picture(Box::new(picture.map(|frame| frame.into_frame(|planes| planes))))
});
stored!(u16, Deep, deep, |picture: DecodedPicture<FrameWriter<u16>>, shown: &Shown| {
    Outcome::DeepPicture(Box::new(picture.map(|frame| frame.into_deep_frame(&shown.format, |planes| planes))))
});
stored!(Wide, Wide, wide, any_outcome);
stored!(Full, Full, full, any_outcome);

/// The outcome for a type that can have any format.
fn any_outcome<S: Sample>(picture: DecodedPicture<FrameWriter<S>>, shown: &Shown) -> Outcome {
    let format = &shown.format;
    let samples = |planes: [Vec<S>; 3]| planes.map(|plane| plane.into_iter().map(S::to_u16).collect::<Vec<u16>>());
    if format.chroma == Chroma::QUARTER {
        return if format.bit_depths == [8, 8] {
            let bytes = |planes: [Vec<S>; 3]| planes.map(|plane| plane.into_iter().map(|s| s.to_u16() as u8).collect());
            Outcome::Picture(Box::new(picture.map(|frame| frame.into_frame(bytes))))
        } else {
            Outcome::DeepPicture(Box::new(picture.map(|frame| frame.into_deep_frame(format, samples))))
        };
    }
    let looks = sample_format(format.chroma, format.bit_depths, shown.rgb);
    let picture = picture.map(|frame| {
        let (size, planes) = frame.into_planes();
        shown.wanted.of_planar(planar(looks, size, samples(planes), std::time::Duration::ZERO, 0))
    });
    picture.sort_out()
}

impl DecodedPicture<AnyPicture> {
    /// The outcome with the picture in it.
    fn sort_out(self) -> Outcome {
        // The frame is taken out of its picture and put back as what it is.
        let mut frame = None;
        let rest = self.map(|picture| frame = Some(picture));
        match frame {
            Some(AnyPicture::Eight(frame)) => Outcome::Picture(Box::new(rest.map(|()| frame))),
            Some(AnyPicture::Deep(frame)) => Outcome::DeepPicture(Box::new(rest.map(|()| frame))),
            Some(AnyPicture::Whole(frame)) => Outcome::PlanarPicture(Box::new(rest.map(|()| frame))),
            None => Outcome::NoPicture,
        }
    }
}
