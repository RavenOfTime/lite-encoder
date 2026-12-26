//! Write a file as HTTP Live Streaming, without decoding anything:
//!     cargo run --example write_hls -- IN DIR/NAME.m3u8 [options]
//!
//!     --time S    seconds that a segment lasts at least (6)
//!     --fmp4      segments of fragmented MP4 instead of MPEG transport stream
//!     --event     write the playlist after each segment
//!     --live N    the same, with the last N segments only, and delete older ones
//!     --key HEX   encrypt the segments with this key of 32 hex digits, which is
//!                 written to NAME.key
//!     --pace X    write X times as fast as it plays, for trying --live
//!     --master M  add a master playlist of this name in the same folder
//!
//! IN is any file this crate reads. Tracks that the segments can't hold are
//! left out. DIR is made if it isn't there.

use std::path::Path;
use std::time::{Duration, Instant};

use lite_encoder::codec::h264;
use lite_encoder::codec::h265;
use lite_encoder::demux::{
    AdtsDemuxer, AnnexBDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer, TsDemuxer,
};
use lite_encoder::media::{Codec, TrackId};
use lite_encoder::mux::hls::{
    write_master_playlist, HlsKey, HlsMuxer, HlsOptions, PlaylistKind, SegmentFormat, Variant,
};
use lite_encoder::probe::{probe, Container};

type Error = Box<dyn std::error::Error>;

const USAGE: &str = "usage: write_hls IN DIR/NAME.m3u8 [--time S] [--fmp4] [--event] [--live N] \
    [--key HEX] [--pace X] [--master NAME]";

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        return Err(USAGE.into());
    };
    let mut options = HlsOptions::default();
    let mut pace = None;
    let mut master = None;
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(USAGE);
        match arg.as_str() {
            "--time" => options.target = Duration::try_from_secs_f64(value()?.parse()?)?,
            "--fmp4" => options.format = SegmentFormat::Mp4,
            "--event" => options.kind = PlaylistKind::Event,
            "--live" => {
                options.kind = PlaylistKind::Live {
                    segments: value()?.parse()?,
                    delete: true,
                }
            }
            "--key" => {
                let digits = value()?;
                let key = u128::from_str_radix(&digits, 16).ok().filter(|_| digits.len() == 32);
                options.key = Some(HlsKey {
                    key: key.ok_or("--key takes 32 hex digits")?.to_be_bytes(),
                    uri: None,
                });
            }
            "--pace" => pace = Some(value()?.parse::<f64>()?),
            "--master" => master = Some(value()?),
            _ => return Err(USAGE.into()),
        }
    }

    let mut demuxer = open(&input)?;
    let carried: &[Codec] = match options.format {
        SegmentFormat::Ts => {
            &[Codec::H264, Codec::H265, Codec::Aac, Codec::Mp3, Codec::Mp2, Codec::Opus]
        }
        SegmentFormat::Mp4 => {
            &[Codec::H264, Codec::H265, Codec::Av1, Codec::Aac, Codec::Opus, Codec::Flac]
        }
    };
    // One track of pictures.
    let mut has_video = false;
    let (tracks, left_out): (Vec<_>, Vec<_>) = demuxer.tracks().iter().cloned().partition(|track| {
        let is_video = track.codec.is_video();
        carried.contains(&track.codec) && !(is_video && std::mem::replace(&mut has_video, true))
    });
    for track in &left_out {
        eprintln!("leaving out a {} track", track.codec.name());
    }
    for track in demuxer.skipped() {
        eprintln!("leaving out a {} track", track.format);
    }

    let output = Path::new(&output);
    let folder = output.parent().filter(|folder| !folder.as_os_str().is_empty());
    if let Some(folder) = folder {
        std::fs::create_dir_all(folder)?;
    }
    let ids: Vec<TrackId> = tracks.iter().map(|track| track.id).collect();
    let mut muxer = HlsMuxer::create(output, tracks, options)?;
    let start = Instant::now();
    while let Some(packet) = demuxer.read_packet()? {
        if !ids.contains(&packet.track) {
            continue;
        }
        if let Some(pace) = pace {
            let due = packet.pts.div_f64(pace);
            std::thread::sleep(due.saturating_sub(start.elapsed()));
        }
        muxer.write_packet(&packet)?;
    }
    let summary = muxer.finalize()?;
    eprintln!("wrote {}: {summary:?}", output.display());
    if let Some(master) = master {
        let uri = output.file_name().unwrap_or_default().to_string_lossy().into_owned();
        write_master_playlist(output.with_file_name(master), &[Variant { uri, summary }])?;
    }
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
