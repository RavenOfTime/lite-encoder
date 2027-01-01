//! Filters: work done on decoded pictures between a decoder and an encoder.
//!
//! [`Scaler`] resizes a [`Picture`] and converts it to another pixel format,
//! YUV matrix or value range in the same step. [`crop`] cuts a part out of one,
//! [`Canvas`] puts it on a larger one, [`flip_across`] and [`flip_down`] mirror
//! it. [`Fps`] gives a row of pictures a constant rate.

mod blend;
mod blur;
mod burn;
mod channels;
mod colour;
mod compare;
mod crop;
mod cube;
mod deinterlace;
mod denoise;
mod flip;
mod format;
mod fps;
mod grade;
mod grain;
mod measure;
mod paint;
mod motion;
mod palettes;
mod retouch;
mod rgb;
mod rotate;
mod scale;
mod scene;
mod spectrum;
mod taps;
mod tone;
mod transition;
mod warp;
mod waves;

pub use blend::{blend, masked_merge, mix, BlendMode, Blender};
pub use blur::{BoxBlur, GaussBlur, Unsharp, MAX_UNSHARP};
pub use burn::{Burner, Script, Title, Titles};
pub use channels::ChannelMixer;
pub use compare::{similarity, squared_error, weaving, Sameness, Weaving};
pub use colour::{Matrix, Range};
pub use crop::{crop, Canvas};
pub use cube::{ColourCube, Interpolation};
pub use deinterlace::{deinterlace, Field};
pub use denoise::Denoiser;
pub use flip::{flip_across, flip_down};
pub use format::{Picture, PixelFormat, MAX_SIDE};
pub use fps::{Fps, Repeated};
pub use grade::{
    curve, exposure, levels, look_up, look_up_rgb, shade, ColourBalance, CurveKind, KeyColour,
    Shade, Table, Vibrance, Warmth,
};
pub use grain::{Chance, Grain, NoiseMaker, Vignette, VignetteShape};
pub use measure::{
    checksums, dark_samples, difference, histogram, profiles, spread, Histogram, PlaneStatistics, SignalMeter,
    SignalStatistics,
};
pub use paint::{yuv_of, DrawBox};
pub use motion::Motion;
pub use palettes::{PaletteDither, PaletteUser};
pub use retouch::{
    average_blur, draw_edges, remove_logo, smart_blur, sobel, Deband, Debander, Softness,
};
pub use rgb::{pack, to_rgb, to_yuv, unpack};
pub use rotate::Rotate;
pub use scale::{ScaleJob, Scaler};
pub use scene::SceneChange;
pub use spectrum::{
    spectrum_colours, SoundWindow, Spectrum, SpectrumColours, SpectrumLook, SpectrumScale,
};
pub use taps::{Kernel, MAX_LANCZOS_TAPS};
pub use tone::{fade, negate, Equaliser, Hue, Tone};
pub use transition::{transition, Transition};
pub use warp::{scroll, Between, LensCorrection, Perspective};
pub use waves::{WaveCanvas, WaveLook, WaveMode, WaveScale, WaveSums};
