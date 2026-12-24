//! Codec implementations sitting behind the media traits.

pub mod aac;
#[cfg(feature = "av1")]
pub mod av1;
pub mod flac;
pub mod h264;
pub mod h265;
pub mod mp3;
pub mod opus;
pub mod vp9;
