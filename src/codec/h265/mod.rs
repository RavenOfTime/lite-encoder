//! H.265 (HEVC) reading, probing, stream copying and decoding.
//!
//! Parameter sets, slice segment headers, picture order counts and access
//! units are parsed in full. [`decoder`] stands on them and decodes one
//! picture at a time; [`frontend`] puts its pictures in display order.

pub mod annexb;
pub mod bits;
pub mod decoder;
pub mod frontend;
pub mod hrd;
pub mod hvcc;
pub mod info;
pub mod nal;
pub mod params;
pub mod poc;
pub mod pps;
pub mod profile_tier_level;
pub mod ref_pic_set;
pub mod scaling_list;
pub mod slice;
pub mod sps;
#[cfg(test)]
mod test_bits;
pub mod vps;
pub mod vui;
