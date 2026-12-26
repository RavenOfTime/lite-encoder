//! Filters: work done on decoded pictures between a decoder and an encoder.
//!
//! So far one filter: [`Scaler`] resizes a [`Picture`] and converts it to
//! another pixel format, YUV matrix or value range in the same step.

mod colour;
mod format;
mod scale;
mod taps;

pub use colour::{Matrix, Range};
pub use format::{Picture, PixelFormat, MAX_SIDE};
pub use scale::{ScaleJob, Scaler};
pub use taps::{Kernel, MAX_LANCZOS_TAPS};
