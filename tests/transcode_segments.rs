//! End-to-end CLI transcode of an MKV with video and audio into WebM,
//! checking segment-parallel AV1 keeps every packet and order intact.

#![cfg(feature = "av1")]

use std::cell::RefCell;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::time::Duration;

use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::media::{Codec, Display, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::MkvMuxer;

const FIXTURE: &[u8] = include_bytes!("fixtures/openh264-256x128-cabac-2slice.h264");

#[derive(Clone)]
struct SharedBuf(Rc<RefCell<Vec<u8>>>);

impl SharedBuf {
    fn new() -> Self {
        SharedBuf(Rc::new(RefCell::new(Vec::new())))
    }

    fn bytes(&self) -> Vec<u8> {
        self.0.borrow().clone()
    }
}

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.borrow_mut().flush()
    }
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `(track number, timestamp in milliseconds)` of every block, in the order
/// the blocks sit in the file.
///
/// `MkvDemuxer` sorts packets by timestamp, which would hide a file whose
/// clusters go backwards.
fn blocks_in_file_order(data: &[u8]) -> Vec<(u64, i64)> {
    const SEGMENT: u64 = 0x1853_8067;
    const CLUSTER: u64 = 0x1F43_B675;
    const TIMESTAMP: u64 = 0xE7;
    const SIMPLE_BLOCK: u64 = 0xA3;

    /// An EBML variable-length integer and its length in bytes.
    fn vint(data: &[u8], keep_marker: bool) -> (u64, usize) {
        let len = data[0].leading_zeros() as usize + 1;
        let first = if keep_marker {
            u64::from(data[0])
        } else {
            u64::from(data[0]) & ((1 << (8 - len)) - 1)
        };
        let value = data[1..len]
            .iter()
            .fold(first, |value, byte| (value << 8) | u64::from(*byte));
        (value, len)
    }

    let mut blocks = Vec::new();
    let mut cluster_ms = 0i64;
    let mut pos = 0;
    while pos < data.len() {
        let (id, id_len) = vint(&data[pos..], true);
        let (size, size_len) = vint(&data[pos + id_len..], false);
        let body = pos + id_len + size_len;
        // Step into the elements that contain blocks; skip over the rest.
        if id == SEGMENT || id == CLUSTER {
            pos = body;
            continue;
        }
        let end = body + size as usize;
        if id == TIMESTAMP {
            cluster_ms = data[body..end]
                .iter()
                .fold(0, |value, byte| (value << 8) | i64::from(*byte));
        } else if id == SIMPLE_BLOCK {
            let (track, len) = vint(&data[body..], false);
            let offset = i16::from_be_bytes([data[body + len], data[body + len + 1]]);
            blocks.push((track, cluster_ms + i64::from(offset)));
        }
        pos = end;
    }
    blocks
}

#[test]
fn segments_keep_audio_and_video_in_order() {
    let dir = TempDir(std::env::temp_dir().join(format!(
        "liteenc-transcode-segments-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).expect("create temp dir");

    let video_track = Track {
        id: TrackId(1),
        codec: Codec::H264,
        kind: TrackKind::Video {
            width: 256,
            height: 128,
            display: Display::default(),
        },
        extra_data: avcc::parameter_set_record(&annexb::parameter_sets(FIXTURE))
            .expect("avcC record"),
    };
    let audio_track = Track {
        id: TrackId(2),
        codec: Codec::Opus,
        kind: TrackKind::Audio {
            sample_rate: 48_000,
            channels: 2,
        },
        extra_data: b"OpusHead".to_vec(),
    };

    // Five copies of the 3-picture fixture: 15 pictures, 500 ms apart.
    let mut annexb_stream = Vec::new();
    for _ in 0..5 {
        annexb_stream.extend_from_slice(FIXTURE);
    }
    let pictures = annexb::access_units(&annexb_stream);
    assert_eq!(pictures.len(), 15);

    let mut input_packets = Vec::new();
    for (index, picture) in pictures.into_iter().enumerate() {
        input_packets.push(Packet {
            track: video_track.id,
            pts: Duration::from_millis(index as u64 * 500),
            keyframe: index % 3 == 0,
            data: avcc::access_unit_to_avcc(picture).into(),
        });
    }
    let mut audio_packets = Vec::new();
    for (index, ms) in (0..=7400u64).step_by(200).enumerate() {
        let packet = Packet {
            track: audio_track.id,
            pts: Duration::from_millis(ms),
            keyframe: true,
            data: format!("opus-{index}").into_bytes().into(),
        };
        audio_packets.push(packet.clone());
        input_packets.push(packet);
    }
    // Video first when timestamps are equal.
    input_packets.sort_by_key(|p| (p.pts, p.track != video_track.id));

    let input_buf = SharedBuf::new();
    let mut mux = MkvMuxer::new(input_buf.clone(), vec![video_track, audio_track])
        .expect("input muxer");
    for packet in &input_packets {
        mux.write_packet(packet).expect("write input packet");
    }
    mux.flush().expect("flush input");
    mux.finalize().expect("finalize input");
    let input_bytes = input_buf.bytes();

    let input_path = dir.0.join("in.mkv");
    let output_path = dir.0.join("out.webm");
    std::fs::write(&input_path, &input_bytes).expect("write input file");

    let output = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input_path)
        // Two jobs, so segments are used however few cores the machine has.
        .args(["-c:v", "av1", "-r", "2", "-jobs", "2", "-y"])
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    assert!(
        output.status.success(),
        "liteenc failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let output_bytes = std::fs::read(&output_path).expect("read output file");
    let mut demuxer = MkvDemuxer::new(&output_bytes).expect("demux output");
    let tracks = demuxer.tracks().to_vec();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().expect("read output packet") {
        packets.push(packet);
    }

    let written = blocks_in_file_order(&output_bytes);
    for pair in written.windows(2) {
        assert!(
            pair[0].1 <= pair[1].1,
            "timestamps go backwards in the file: {:?} then {:?}",
            pair[0],
            pair[1]
        );
    }
    let expected_order: Vec<_> = input_packets
        .iter()
        .map(|p| (u64::from(p.track.0), p.pts.as_millis() as i64))
        .collect();
    assert_eq!(written, expected_order, "packet order changed");

    let video_id = tracks
        .iter()
        .find(|t| t.codec == Codec::Av1)
        .expect("AV1 track")
        .id;
    let video_packets: Vec<_> = packets.iter().filter(|p| p.track == video_id).collect();
    assert_eq!(video_packets.len(), 15);
    let video_pts: Vec<_> = video_packets.iter().map(|p| p.pts).collect();
    let expected_pts: Vec<_> = (0..15)
        .map(|i| Duration::from_millis(i * 500))
        .collect();
    assert_eq!(video_pts, expected_pts);
    let keyframes: Vec<usize> = video_packets
        .iter()
        .enumerate()
        .filter(|(_, p)| p.keyframe)
        .map(|(index, _)| index)
        .collect();
    assert_eq!(keyframes, vec![0, 4, 8, 12]);

    let audio_id = tracks
        .iter()
        .find(|t| t.codec == Codec::Opus)
        .expect("Opus track")
        .id;
    let output_audio: Vec<_> = packets.iter().filter(|p| p.track == audio_id).collect();
    assert_eq!(output_audio.len(), audio_packets.len());
    for (got, want) in output_audio.iter().zip(&audio_packets) {
        assert_eq!(got.pts, want.pts);
        assert_eq!(got.data, want.data);
    }
}
