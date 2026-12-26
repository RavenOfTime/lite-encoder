//! Filters: work done on decoded pictures between a decoder and an encoder.
//!
//! [`Scaler`] resizes a [`Picture`] and converts it to another pixel format,
//! YUV matrix or value range in the same step. [`crop`] cuts a part out of one,
//! [`Canvas`] puts it on a larger one, [`flip_across`] and [`flip_down`] mirror
//! it. [`Fps`] gives a row of pictures a constant rate.

mod blur;
mod channels;
mod colour;
mod crop;
mod deinterlace;
mod denoise;
mod flip;
mod format;
mod fps;
mod paint;
mod rotate;
mod scale;
mod scene;
mod taps;
mod tone;

pub use blur::{BoxBlur, GaussBlur, Unsharp, MAX_UNSHARP};
pub use channels::ChannelMixer;
pub use colour::{Matrix, Range};
pub use crop::{crop, Canvas};
pub use deinterlace::{deinterlace, Field};
pub use denoise::Denoiser;
pub use flip::{flip_across, flip_down};
pub use format::{Picture, PixelFormat, MAX_SIDE};
pub use fps::{Fps, Repeated};
pub use paint::{yuv_of, DrawBox};
pub use rotate::Rotate;
pub use scale::{ScaleJob, Scaler};
pub use scene::SceneChange;
pub use taps::{Kernel, MAX_LANCZOS_TAPS};
pub use tone::{fade, negate, Equaliser, Hue, Tone};
