//! AC-3 and E-AC-3, also known as Dolby Digital and Dolby Digital Plus: a
//! decoder after ETSI TS 102 366, which is the text of ATSC A/52, and an
//! [`encoder`] for AC-3.
//!
//! A frame has 1, 2, 3 or 6 blocks of 256 samples for up to five channels and
//! one for low frequencies. More channels, as in 7.1, are in dependent frames
//! right after it.
//!
//! What the standard has and this decoder does not:
//!
//! - Transient pre-noise processing (clause E.2.7), which hides some of the
//!   noise before a sudden sound.
//! - Speakers that [`Speaker`](crate::audio::Speaker) has no name for, such as
//!   those above the listener. Dependent frames with one are left out.
//! - All programmes but the first.

mod allocation;
mod bits;
mod coupling;
mod decoder;
pub mod encoder;
mod exponents;
mod extension;
mod frame;
mod header;
mod hybrid;
mod layout;
mod mantissas;
mod packet;
mod plan;
mod reader;
mod transform;
mod vectors;

pub use decoder::{Ac3Decoder, AudioBlock, DynamicRange};
pub use header::{is_intact, FrameHeader, StreamType, SYNC_WORD};
pub use packet::{headers, PacketInfo};
pub use reader::{find_packet, PacketReader};
