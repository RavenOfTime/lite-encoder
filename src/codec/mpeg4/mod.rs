//! MPEG-4 Part 2 video, ISO/IEC 14496-2: the Simple and the Advanced Simple
//! Profile, as XviD and DivX make them, and baseline H.263 as video with a
//! short header.
//!
//! - [`header`]: what is said about the stream and about each picture.
//! - [`tables`]: codes and constants.
//! - [`texture`]: the coefficients of a block, and [`intra`]: those of an intra
//!   block, some of which its neighbours predict.
//! - [`motion`] and [`warp`]: predictions.
//! - [`picture`]: decoded pictures.
//! - [`macroblock`]: what the stream says about each macroblock.
//! - [`job`]: decoding one picture.
//! - [`packets`] and [`units`]: where parts of a picture and of a stream begin.
//! - [`stream`]: what containers have to know and do.
//! - [`decoder`]: packets in, frames out.

pub mod decoder;
pub mod encoder;
pub mod header;
pub mod intra;
pub mod job;
pub mod macroblock;
pub mod motion;
pub mod packets;
pub mod picture;
pub mod stream;
pub mod tables;
pub mod texture;
pub mod units;
pub mod warp;
