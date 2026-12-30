//! lite-encoder: a Rust-native ffmpeg alternative.
//!
//! Demux, decode, encode, and mux through one pipeline. Codecs are implemented
//! in Rust where we own correctness; containers and encoders are added behind
//! the same traits. `README.md` has the table of what works today: decoders
//! for H.264, H.265, VP9, AAC, MP3, Opus and FLAC, encoders for FLAC and (with
//! the feature `av1`, through rav1e) AV1, readers and writers for the usual
//! containers, scaling, resampling, and the program `liteenc`.

pub mod audio;
pub mod avx2;
pub mod codec;
pub mod demux;
pub mod filter;
pub mod media;
pub mod mux;
pub mod probe;
pub mod registry;
pub mod remux;
pub mod subtitle;
pub mod text;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid argument: {0}")]
    Spec(String),

    #[error("demux error: {0}")]
    Demux(String),

    #[error("decode error: {0}")]
    Decode(String),

    #[error("encode error: {0}")]
    Encode(String),

    #[error("mux error: {0}")]
    Mux(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
