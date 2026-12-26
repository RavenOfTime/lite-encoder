//! MPEG-2 video (ITU-T H.262) and MPEG-1 video (ISO/IEC 11172-2), decoding
//! only: DVDs, television, and what old cameras recorded.
//!
//! # Scope
//!
//! All of MPEG-1, and of MPEG-2 the Main and the 4:2:2 profile: every kind of
//! picture, as frames and as fields, with every kind of motion. 4:4:4 and the
//! scalable profiles, which nobody used, are refused.
//!
//! # How it is put together
//!
//! - [`units`]: start codes, and cutting a stream into access units
//! - [`header`]: sequence and picture headers with their extensions
//! - [`tables`], [`bits`]: the codes of Annex B and reading them
//! - [`slice`]: one picture, from its slices to its samples
//! - [`motion`], [`dct`]: prediction and the inverse transform
//! - [`picture`]: decoded pictures as others are predicted from them
//! - [`decoder`]: the way in, [`decoder::Frontend`]. It keeps the reference
//!   pictures and the order of showing
//! - [`output`]: the frame that comes out
//!
//! # Fields
//!
//! A frame is either one picture or two, one for each field. Two are kept apart
//! as long as others refer to them, and woven together only when the frame is
//! copied out: the second one is predicted from the first, so that must not
//! change any more.
//!
//! # Several cores
//!
//! The headers are read on the caller's thread, and each picture is a job of
//! its own that hands over its rows from top to bottom. A picture that is
//! predicted from another waits for the rows it reads. See
//! [`frame_threads`](crate::codec::frame_threads), also for why this always
//! comes to an end.

pub mod bits;
pub mod dct;
pub mod decoder;
pub mod header;
pub mod motion;
pub mod output;
pub mod picture;
pub mod slice;
pub mod tables;
pub mod units;
