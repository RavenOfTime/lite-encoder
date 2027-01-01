//! Text as pictures.
//!
//! A [`Font`] has the shapes of the characters, [`installed`] finds one by its
//! name, and [`Layout`] says where each character of a text goes. The shapes are
//! [`Outline`]s, and a [`Mask`] is how much of each sample they cover, which
//! [`Mask::paint`] puts into a picture.

mod cff;
mod font;
mod layout;
mod mask;
mod outline;
mod paint;
mod system;

pub use font::{Font, GlyphId};
pub use layout::{Layout, Line, Setting};
pub use mask::Mask;
pub use outline::{Outline, Place, Point};
pub use paint::{Clip, Ink};
pub use system::{installed, installed_for, installed_in, installed_or_in};
