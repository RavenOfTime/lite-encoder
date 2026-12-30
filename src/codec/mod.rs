//! Codec implementations sitting behind the media traits.

pub mod aac;
pub mod ac3;
pub mod alac;
#[cfg(feature = "av1")]
pub mod av1;
pub mod av1_decode;
pub mod bmp;
pub mod deflate;
mod encode_common;
pub mod ffv1;
pub mod flac;
pub mod frame_threads;
pub mod g711;
pub mod gif;
pub mod h264;
pub mod h264_encode;
pub mod h265;
pub mod h265_encode;
pub mod jpeg;
pub mod mp3;
pub mod mpeg2;
pub mod mpeg4;
pub mod opus;
pub mod png;
pub mod prores;
mod sound_coding;
pub mod vorbis;
pub mod vp8;
pub mod vp8_encode;
pub mod vp9;
pub mod vp9_encode;
pub mod webp;
