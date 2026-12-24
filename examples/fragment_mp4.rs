//! Copy an MP4, Matroska or WebM file to a fragmented MP4, which can be
//! played while it is being written:
//!     cargo run --example fragment_mp4 -- IN OUT [--min-duration SECONDS]
//!
//! Every video key frame starts a fragment, once the one before it is at
//! least `--min-duration` long. Tracks that MP4 can't hold are left out.

use std::io::BufWriter;
use std::time::Duration;

use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::Codec;
use lite_encoder::mux::{FragmentOptions, FragmentedMp4Muxer};

/// The four bytes every Matroska and WebM file starts with.
const EBML_MAGIC: [u8; 4] = [0x1a, 0x45, 0xdf, 0xa3];
const USAGE: &str = "usage: fragment_mp4 IN OUT [--min-duration SECONDS]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut paths = Vec::new();
    let mut options = FragmentOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--min-duration" {
            let seconds: f64 = args.next().ok_or(USAGE)?.parse()?;
            options.min_duration = Duration::try_from_secs_f64(seconds)?;
        } else {
            paths.push(arg);
        }
    }
    let [input, output] = paths.as_slice() else {
        return Err(USAGE.into());
    };

    let bytes = bytes::Bytes::from(std::fs::read(input)?);
    let mut demux: Box<dyn Demuxer> = if bytes.starts_with(&EBML_MAGIC) {
        Box::new(MkvDemuxer::from_bytes(bytes)?)
    } else {
        Box::new(Mp4Demuxer::from_bytes(bytes)?)
    };
    let (tracks, left_out): (Vec<_>, Vec<_>) = demux.tracks().iter().cloned().partition(|t| {
        matches!(
            t.codec,
            Codec::H264 | Codec::H265 | Codec::Av1 | Codec::Vp9 | Codec::Aac | Codec::Opus
        )
    });
    for track in &left_out {
        eprintln!("leaving out a {} track", track.codec.name());
    }
    for track in demux.skipped() {
        eprintln!("leaving out a {} track", track.format);
    }

    let ids: Vec<_> = tracks.iter().map(|track| track.id).collect();
    let file = BufWriter::new(std::fs::File::create(output)?);
    let mut mux = FragmentedMp4Muxer::new(file, tracks, options)?;
    while let Some(packet) = demux.read_packet()? {
        if ids.contains(&packet.track) {
            mux.write_packet(&packet)?;
        }
    }
    let size = mux.finalize()?;
    println!("wrote {output}: {size} bytes");
    Ok(())
}
