//! What the encoders for H.264 and H.265 have in common: the threads they work
//! with, a look at the pictures to come, and the arithmetic of comparing
//! blocks. Nothing in here knows how a stream is written.
//!
//! Some names are from H.264: a macroblock is a block of 16x16 samples.

pub(crate) mod adaptive;
pub(crate) mod bits;
pub(crate) mod cost;
pub(crate) mod crew;
pub(crate) mod fade;
pub(crate) mod guide;
pub(crate) mod look;
pub(crate) mod plane;
pub(crate) mod range;
pub(crate) mod rate;
pub(crate) mod scene;
