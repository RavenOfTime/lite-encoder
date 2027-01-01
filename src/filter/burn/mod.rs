//! Subtitles that become part of the picture.
//!
//! [`Script`] is what a track says, in the words of Advanced SubStation Alpha:
//! all other formats are turned into that first. [`Burner`] draws what is shown
//! at some time.

mod fonts;
mod notes;
mod pictures;
mod render;
mod script;
mod set;
mod soft;

pub use pictures::{Title, Titles};
pub use render::Burner;
pub use script::Script;
