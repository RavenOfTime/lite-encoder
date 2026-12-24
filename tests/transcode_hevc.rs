//! H.265 input converted to AV1 by `liteenc`: every picture, its time, the
//! sound beside it, the size of a turned picture, and the refusals.
//!
//! `tests/raw_video.rs` checks the decoded pictures themselves.

#![cfg(feature = "av1")]

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Packet, Rotation, Track, TrackKind};

const MP4: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const TS: &[u8] = include_bytes!("fixtures/x265-hevc-352x288.ts");
const PB: &[u8] = include_bytes!("fixtures/x265-hevc-pb-176x144.hevc");
const CROP: &[u8] = include_bytes!("fixtures/x265-hevc-pb-crop-170x138.hevc");
const MAIN10: &[u8] = include_bytes!("fixtures/x265-hevc-main10-sar16x11.mkv");

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: i32,
    stderr: String,
    output: Option<Vec<u8>>,
}

/// Runs `liteenc -i in.EXTENSION -c:v av1 out.mkv` in a folder of its own.
fn to_av1(input: &[u8], extension: &str) -> Run {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = TempDir(std::env::temp_dir().join(format!(
        "liteenc-transcode-hevc-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("create temp dir");
    let input_path = dir.0.join(format!("in.{extension}"));
    let output_path = dir.0.join("out.mkv");
    std::fs::write(&input_path, input).expect("write input");
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input_path)
        .args(["-c:v", "av1"])
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    Run {
        code: run.status.code().expect("exit code"),
        stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
        output: std::fs::read(&output_path).ok(),
    }
}

fn converted(input: &[u8], extension: &str) -> (Vec<Track>, Vec<Packet>) {
    let run = to_av1(input, extension);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let output = run.output.expect("output file");
    read(MkvDemuxer::new(&output).expect("output MKV"))
}

fn read(mut demuxer: impl Demuxer) -> (Vec<Track>, Vec<Packet>) {
    let tracks = demuxer.tracks().to_vec();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().expect("read packet") {
        packets.push(packet);
    }
    (tracks, packets)
}

/// The times of one track's packets, earliest first.
fn times(track: &Track, packets: &[Packet]) -> Vec<Duration> {
    let mut times: Vec<Duration> = packets
        .iter()
        .filter(|packet| packet.track == track.id)
        .map(|packet| packet.pts)
        .collect();
    times.sort_unstable();
    times
}

fn size(track: &Track) -> (u32, u32) {
    match track.kind {
        TrackKind::Video { width, height, .. } => (width, height),
        TrackKind::Audio { .. } => panic!("expected a video track"),
    }
}

#[test]
fn an_mp4_with_sound_keeps_every_picture_its_time_and_the_sound() {
    let (source_tracks, source) = read(Mp4Demuxer::new(MP4).expect("MP4 fixture"));
    let (tracks, packets) = converted(MP4, "mp4");
    assert_eq!(tracks.len(), 2);
    assert_eq!((tracks[0].codec, tracks[1].codec), (Codec::Av1, Codec::Aac));
    assert_eq!(size(&tracks[0]), (352, 288));

    // Matroska rounds times to a millisecond.
    let close = |a: &[Duration], b: &[Duration]| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= Duration::from_millis(1))
    };
    let pictures = times(&tracks[0], &packets);
    assert_eq!(pictures.len(), 25);
    assert!(close(&pictures, &times(&source_tracks[0], &source)), "{pictures:?}");
    assert!(close(&times(&tracks[1], &packets), &times(&source_tracks[1], &source)));

    let sound = |track: &Track, packets: &[Packet]| -> Vec<bytes::Bytes> {
        packets
            .iter()
            .filter(|packet| packet.track == track.id)
            .map(|packet| packet.data.clone())
            .collect()
    };
    assert_eq!(sound(&tracks[1], &packets), sound(&source_tracks[1], &source));
}

#[test]
fn transport_streams_and_bare_streams_convert() {
    for (input, extension, count, expected_size) in [
        (TS, "ts", 25, (352, 288)),
        (PB, "hevc", 12, (176, 144)),
        (CROP, "hevc", 10, (170, 138)),
    ] {
        let (tracks, packets) = converted(input, extension);
        assert_eq!(tracks[0].codec, Codec::Av1);
        assert_eq!(size(&tracks[0]), expected_size);
        let times = times(&tracks[0], &packets);
        let expected: Vec<Duration> = (0..count)
            .map(|picture| times[0] + Duration::from_millis(picture * 40))
            .collect();
        assert_eq!(times, expected);
    }
}

#[test]
fn a_turned_input_comes_out_turned_with_no_turn_left_on_the_track() {
    let mut turned = MP4.to_vec();
    let tkhd = turned.windows(4).position(|w| w == b"tkhd").expect("tkhd box");
    let matrix = tkhd + 4 + if turned[tkhd + 4] == 0 { 40 } else { 52 };
    let one = 0x0001_0000i32;
    for (offset, entry) in [(0, 0), (4, one), (12, -one), (16, 0)] {
        turned[matrix + offset..][..4].copy_from_slice(&i32::to_be_bytes(entry));
    }
    let (tracks, _) = converted(&turned, "mp4");
    assert_eq!(size(&tracks[0]), (288, 352));
    let TrackKind::Video { display, .. } = tracks[0].kind else {
        panic!("expected a video track");
    };
    assert_eq!(display.rotation, Rotation::None);
}

#[test]
fn main_10_is_refused_before_the_output_exists() {
    let run = to_av1(MAIN10, "mkv");
    assert_eq!(run.code, 3, "{}", run.stderr);
    assert!(run.stderr.contains("Main 10, yuv420p10le"), "{}", run.stderr);
    assert!(run.output.is_none(), "an output file was left behind");
}

#[test]
fn a_change_of_picture_size_stops_with_both_sizes() {
    let run = to_av1(&[PB, CROP].concat(), "hevc");
    assert_eq!(run.code, 1, "{}", run.stderr);
    assert!(run.stderr.contains("from 176x144 to 170x138"), "{}", run.stderr);
}
