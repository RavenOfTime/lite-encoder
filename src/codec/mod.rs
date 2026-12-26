//! Codec implementations sitting behind the media traits.

pub mod aac;
pub mod ac3;
#[cfg(feature = "av1")]
pub mod av1;
pub mod av1_decode;
pub mod bmp;
pub mod deflate;
pub mod flac;
pub mod frame_threads;
pub mod gif;
pub mod h264;
pub mod h264_encode;
pub mod h265;
pub mod jpeg;
pub mod mp3;
pub mod mpeg2;
pub mod opus;
pub mod png;
mod sound_coding;
pub mod vorbis;
pub mod vp8;
pub mod vp9;
