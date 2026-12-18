//! H.265 (HEVC) reading, probing and stream copying.
//!
//! Part 1 of the H.265 work: parameter sets, slice segment headers,
//! picture order counts and access units are parsed in full so a decoder
//! can stand on them next. No decoding happens here.

pub mod annexb;
pub mod decoder;
pub mod bits;
pub mod hvcc;
pub mod info;
pub mod nal;
pub mod params;
pub mod poc;
pub mod slice;
