//! GIF in both directions, from the GIF89a specification of CompuServe.
//! Clauses named here are of that text.
//!
//! [`GifReader`] gives the pictures of a file with their times, and
//! [`GifWriter`] makes a file of pictures.

mod decode;
mod encode;
mod lzw;
mod palette;

pub use decode::GifReader;
pub use encode::{Dither, GifOptions, GifWriter};
pub use palette::{Palette, PaletteMaker};

pub(crate) use encode::BAYER;
pub(crate) use palette::Matcher;

use std::time::Duration;

use crate::filter::Picture;

/// The most pixels a picture may have. The file says nothing about how much of
/// it is ever drawn, so that a few bytes can ask for any size.
const MOST_PIXELS: usize = 1 << 26;

/// One picture of a GIF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GifFrame {
    /// The whole canvas in RGBA. Alpha is 0 or 255.
    pub picture: Picture,
    pub start: Duration,
    pub delay: Duration,
}
