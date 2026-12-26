//! `liteenc` with VP8 input: every container and output it can be asked for, and
//! files with broken frames.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use lite_encoder::codec::vp8::frontend::Frontend;
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::media::{Codec, Packet};

/// 24 pictures and a hidden frame, 112x96.
const ALTREF: &[u8] = include_bytes!("fixtures/vp8-altref-112x96.ivf");
/// Five pictures, 64x48, and as many of their transparency in block additions.
const ALPHA: &[u8] = include_bytes!("fixtures/vp8-alpha-64x48.webm");
/// The CRCs of ffmpeg's `vp8` decoder, which leaves the transparency out.
const ALPHA_CRCS: [u32; 5] = [0xd975d1ea, 0x79178d1c, 0x73953247, 0xb5c94111, 0xbabc5677];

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

/// Runs `liteenc -i in.EXTENSION OPTIONS OUTPUT` in a folder of its own.
fn liteenc(input: &[u8], extension: &str, options: &[&str], output: &str) -> Run {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = TempDir(std::env::temp_dir().join(format!(
        "liteenc-vp8-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("create temp dir");
    let input_path = dir.0.join(format!("in.{extension}"));
    std::fs::write(&input_path, input).expect("write input");
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input_path)
        .args(options)
        .arg(dir.0.join(output))
        .output()
        .expect("run liteenc");
    Run {
        code: run.status.code().expect("exit code"),
        stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
        output: std::fs::read(dir.0.join(output)).ok(),
    }
}

fn converted(input: &[u8], extension: &str, options: &[&str], output: &str) -> Vec<u8> {
    let run = liteenc(input, extension, options, output);
    assert_eq!(run.code, 0, "{options:?} {output}: {}", run.stderr);
    assert!(!run.stderr.contains("left out"), "{}", run.stderr);
    run.output.expect("output file")
}

fn crc(picture: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in picture {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = crc >> 1 ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
        }
    }
    !crc
}

/// The packets of a file in Matroska's format.
fn packets(file: &[u8]) -> (Codec, Vec<Packet>) {
    let mut demuxer = MkvDemuxer::new(file).expect("Matroska output");
    let codec = demuxer.tracks()[0].codec;
    let packets = std::iter::from_fn(|| demuxer.read_packet().expect("a packet"));
    (codec, packets.collect())
}

/// What the library makes of an IVF file, one picture behind the other.
fn decoded(file: &[u8]) -> Vec<u8> {
    let (mut demuxer, mut decoder) = (IvfReader::new(file).expect("IVF"), Frontend::new());
    let mut samples = Vec::new();
    while let Some(packet) = demuxer.read_packet().expect("a packet") {
        for frame in decoder.decode_packet(&packet.data, packet.pts).unwrap_or_default() {
            samples.extend(frame.planes.concat());
        }
    }
    samples
}

/// Where the data of each frame of an IVF file starts and ends.
fn frames(ivf: &[u8]) -> Vec<std::ops::Range<usize>> {
    let mut at = 32;
    std::iter::from_fn(|| {
        let size = u32::from_le_bytes(ivf.get(at..at + 4)?.try_into().ok()?) as usize;
        let start = at + 12;
        at = start + size;
        Some(start..at)
    })
    .collect()
}

#[test]
fn the_pictures_of_a_webm_with_transparency_come_out_without_it() {
    let raw = converted(ALPHA, "webm", &["-c:v", "rawvideo"], "out.yuv");
    let crcs = raw.chunks(64 * 48 * 3 / 2).map(crc).collect::<Vec<_>>();
    assert_eq!(crcs, ALPHA_CRCS);
}

#[test]
fn raw_video_is_what_the_decoder_gives_on_any_number_of_threads() {
    let expected = decoded(ALTREF);
    assert_eq!(expected.len(), 24 * 112 * 96 * 3 / 2);
    // Copied into the other containers first, with the hidden frame.
    let webm = converted(ALTREF, "ivf", &["-c", "copy"], "copy.webm");
    let mkv = converted(ALTREF, "ivf", &["-c", "copy"], "copy.mkv");
    assert_eq!(packets(&mkv).1.len(), 25);
    for (file, extension) in [(ALTREF, "ivf"), (&webm, "webm"), (&mkv, "mkv")] {
        for threads in ["1", "3", "0"] {
            let options = ["-threads", threads, "-c:v", "rawvideo"];
            let raw = converted(file, extension, &options, "out.yuv");
            assert!(raw == expected, "{extension} on {threads} threads");
        }
    }
}

#[test]
fn vp8_becomes_other_video_and_pictures() {
    let mut codecs = vec![("h264", Codec::H264)];
    if cfg!(feature = "av1") {
        codecs.push(("av1", Codec::Av1));
    }
    for (name, codec) in codecs {
        let file = converted(ALPHA, "webm", &["-c:v", name], "out.mkv");
        let (found, packets) = packets(&file);
        assert_eq!((found, packets.len()), (codec, 5));
        let times = packets.iter().map(|packet| packet.pts).max();
        assert_eq!(times, Some(Duration::from_millis(400)));
    }
    let png = converted(ALTREF, "ivf", &["-frames:v", "1"], "out.png");
    assert_eq!(png[..8], *b"\x89PNG\r\n\x1a\n");
    assert_eq!(png[16..24], [0, 0, 0, 112, 0, 0, 0, 96]);
}

#[test]
fn broken_frames_are_left_out_and_counted() {
    let places = frames(ALTREF);
    // The frame tag of an inter frame, with a first partition that is longer than
    // the frame.
    let mut broken = ALTREF.to_vec();
    for frame in [7, 12] {
        assert_eq!(broken[places[frame].start] & 1, 1, "an inter frame");
        broken[places[frame].start + 2] = 0xff;
    }
    for threads in ["1", "4"] {
        let options = ["-threads", threads, "-c:v", "rawvideo"];
        let run = liteenc(&broken, "ivf", &options, "out.yuv");
        assert_eq!(run.code, 0, "{}", run.stderr);
        assert!(
            run.stderr.contains("2 pictures could not be decoded and were left out"),
            "{}",
            run.stderr
        );
        let raw = run.output.expect("output file");
        assert_eq!(raw.len(), 22 * 112 * 96 * 3 / 2);
        assert!(raw == decoded(&broken), "{threads} threads");
    }
}

#[test]
fn a_file_without_a_single_good_frame_is_an_error() {
    let mut broken = ALTREF.to_vec();
    for place in frames(ALTREF) {
        broken[place.start + 2] = 0xff;
    }
    let run = liteenc(&broken, "ivf", &["-c:v", "h264"], "out.mkv");
    assert_eq!(run.code, 1, "{}", run.stderr);
    assert!(run.stderr.contains("VP8"), "{}", run.stderr);
}
