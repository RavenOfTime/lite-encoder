//! DTS, also known as DTS Coherent Acoustics: a decoder after ETSI TS 102 114.

mod bits;
mod books;
mod channels;
mod core;
mod decoder;
mod downmix;
#[cfg(test)]
mod extended;
mod filter_64;
mod filters;
mod fixed;
mod header;
mod high;
mod huffman;
mod joining;
mod lfe;
mod lossless;
#[cfg(test)]
mod made;
mod master;
mod more;
mod packet;
mod prediction;
mod quantizer;
#[cfg(test)]
mod random;
mod reader;
mod residual;
mod segments;
mod speakers;
mod substream;
mod synthesis;
mod tables;
mod vectors;
mod words;
#[cfg(test)]
mod writer;

pub use super::ac3::AudioBlock;
pub use decoder::DtsDecoder;
pub use header::{CoreExtension, CoreHeader};
pub use packet::{PacketInfo, Profile};
pub use reader::{find_packet, PacketReader};
pub(crate) use reader::{skip_padding, starts_with_packet, substream_length};
pub use words::WordFormat;
