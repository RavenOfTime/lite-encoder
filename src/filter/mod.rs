//! Filters: work done on decoded pictures between a decoder and an encoder.
//!
//! [`Scaler`] resizes a [`Picture`] and converts it to another pixel format,
//! YUV matrix or value range in the same step. [`crop`] cuts a part out of one,
//! [`Canvas`] puts it on a larger one, [`flip_across`] and [`flip_down`] mirror
//! it. [`Fps`] gives a row of pictures a constant rate.

mod colour;
mod crop;
mod flip;
mod format;
mod fps;
mod scale;
mod taps;

pub use colour::{Matrix, Range};
pub use crop::{crop, Canvas};
pub use flip::{flip_across, flip_down};
pub use format::{Picture, PixelFormat, MAX_SIDE};
pub use fps::{Fps, Repeated};
pub use scale::{ScaleJob, Scaler};
pub use taps::{Kernel, MAX_LANCZOS_TAPS};
