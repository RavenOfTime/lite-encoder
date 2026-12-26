//! Copy a file to an MPEG transport stream, without decoding anything:
//!     cargo run --example write_ts -- IN OUT.ts
//!
//! IN is any file this crate reads. Tracks that a transport stream can't hold
//! are left out. OUT can be `-` for standard output.

use std::io::{BufWriter, Write};
use std::path::Path;

use lite_encoder::codec::h264;
use lite_encoder::codec::h265;
use lite_encoder::demux::{
    AdtsDemuxer, AnnexBDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer, TsDemuxer,
};
use lite_encoder::media::Codec;
use lite_encoder::mux::ts::TsMuxer;
use lite_encoder::probe::{probe, Container};

type Error = Box<dyn std::error::Error>;

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: write_ts IN OUT.ts".into());
    };
    let mut demuxer = open(input)?;
    let carried = [Codec::H264, Codec::H265, Codec::Aac, Codec::Mp3, Codec::Mp2, Codec::Opus];
    let (tracks, left_out): (Vec<_>, Vec<_>) =
        demuxer.tracks().iter().cloned().partition(|track| carried.contains(&track.codec));
    for track in &left_out {
        eprintln!("leaving out a {} track", track.codec.name());
    }
    for track in demuxer.skipped() {
        eprintln!("leaving out a {} track", track.format);
    }

    let ids: Vec<_> = tracks.iter().map(|track| track.id).collect();
    let out: Box<dyn Write> = if output == "-" {
        Box::new(std::io::stdout().lock())
    } else {
        Box::new(std::fs::File::create(output)?)
    };
    let mut muxer = TsMuxer::new(BufWriter::with_capacity(1 << 18, out), tracks)?;
    while let Some(packet) = demuxer.read_packet()? {
        if ids.contains(&packet.track) {
            muxer.write_packet(&packet)?;
        }
    }
    let size = muxer.finalize()?;
    eprintln!("wrote {output}: {size} bytes");
    Ok(())
}

/// The reader for whatever kind of file `path` is.
fn open(path: &str) -> Result<Box<dyn Demuxer>, Error> {
    let data = bytes::Bytes::from(std::fs::read(path)?);
    Ok(match probe(&data, Some(Path::new(path)))? {
        Container::AnnexB => {
            let rate = if h265::annexb::detect_codec(&data) == Codec::H265 {
                h265::info::stream_frame_rate(&data)
            } else {
                h264::annexb::sps_frame_rate(&data)
            };
            Box::new(AnnexBDemuxer::new(&data, rate.unwrap_or(25))?)
        }
        Container::WebM | Container::Matroska => Box::new(MkvDemuxer::from_bytes(data)?),
        Container::Mp4 => Box::new(Mp4Demuxer::from_bytes(data)?),
        Container::MpegTs => Box::new(TsDemuxer::new(&data)?),
        Container::Mp3 => Box::new(MpegAudioDemuxer::from_bytes(data)?),
        Container::Adts => Box::new(AdtsDemuxer::from_bytes(data)?),
        other => return Err(format!("nothing in a {other} file fits a transport stream").into()),
    })
}
