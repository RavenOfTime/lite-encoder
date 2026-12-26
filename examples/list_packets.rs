//! List every packet of an MP4, Matroska or WebM file, for comparing with
//! another reader's list:
//!     cargo run --example list_packets -- FILE
//!
//! Prints one `track I CODEC` line per track, I counting from 0, then in
//! reading order one `packet I PTS_NS KEY SIZE CRC32` line per packet: its
//! time in nanoseconds, 1 for a key frame, its length, and the CRC-32 of its
//! bytes in hex.

use std::io::Write;

use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};

/// The four bytes every Matroska and WebM file starts with.
const EBML_MAGIC: [u8; 4] = [0x1a, 0x45, 0xdf, 0xa3];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: list_packets FILE")?;
    let bytes = bytes::Bytes::from(std::fs::read(&path)?);
    let mut demux: Box<dyn Demuxer> = if bytes.starts_with(&EBML_MAGIC) {
        Box::new(MkvDemuxer::from_bytes(bytes)?)
    } else {
        Box::new(Mp4Demuxer::from_bytes(bytes)?)
    };

    let table = crc32_table();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let ids: Vec<_> = demux.tracks().iter().map(|track| track.id).collect();
    for (i, track) in demux.tracks().iter().enumerate() {
        writeln!(out, "track {i} {}", track.codec.name())?;
    }
    while let Some(packet) = demux.read_packet()? {
        let index = ids
            .iter()
            .position(|&id| id == packet.track)
            .ok_or("a packet for a track that isn't there")?;
        writeln!(
            out,
            "packet {index} {} {} {} {:08x}",
            packet.pts.as_nanos(),
            u8::from(packet.keyframe),
            packet.data.len(),
            crc32(&table, &packet.data)
        )?;
    }
    out.flush()?;
    Ok(())
}

/// The CRC-32 that zip and PNG use: polynomial 0xEDB88320, lowest bit first.
fn crc32_table() -> [u32; 256] {
    std::array::from_fn(|i| {
        (0..8).fold(i as u32, |value, _| {
            if value & 1 == 1 {
                value >> 1 ^ 0xedb8_8320
            } else {
                value >> 1
            }
        })
    })
}

fn crc32(table: &[u32; 256], data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |crc, &byte| {
        crc >> 8 ^ table[usize::from(crc as u8 ^ byte)]
    })
}
