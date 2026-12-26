//! `-c copy` keeps files with B-frames intact across MP4 and MKV.
//!
//! The fixture is documented in `tests/fixtures/README.md`. Packets travel in
//! decode order; their `pts` values may go up and down. No decode happens
//! here: the test proves the demux → copy → mux → demux loop keeps packet
//! order, sizes, bytes and millisecond timestamps.

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;
use std::time::Duration;

use lite_encoder::codec::h264::annexb::presentation_order;
use lite_encoder::codec::h264::avcc::{
    access_unit_to_annexb, annexb_parameter_sets, nal_length_size,
};
use lite_encoder::demux::{AnnexBDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Packet, Track};
use lite_encoder::mux::{MkvMuxer, Mp4Muxer};

const FIXTURE: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
const TIMESCALE: u64 = 15360;

const PTS_TICKS: [u64; 16] = [
    0, 2048, 1024, 512, 1536, 3584, 2560, 3072, 4096, 6144, 5120, 4608, 5632, 7680, 6656, 7168,
];
const SIZES: [usize; 16] = [
    5507, 2455, 1620, 1115, 1119, 1462, 1243, 1213, 5882, 2288, 1507, 1118, 1173, 1458, 1433,
    1168,
];

/// The same rounding the MP4 demuxer applies to track ticks.
fn tick_duration(ticks: u64) -> Duration {
    Duration::from_nanos((u128::from(ticks) * 1_000_000_000 / u128::from(TIMESCALE)) as u64)
}

#[derive(Clone)]
struct SharedBuf(Rc<RefCell<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.borrow_mut().flush()
    }
}

fn contains_box(data: &[u8], want: &[u8; 4]) -> bool {
    data.windows(4).any(|w| w == want)
}

fn assert_same_packets(mut roundtrip: impl Demuxer, original: &[Packet]) {
    for (index, orig) in original.iter().enumerate() {
        let pkt = roundtrip
            .read_packet()
            .unwrap()
            .unwrap_or_else(|| panic!("packet {index} lost"));
        assert_eq!(pkt.keyframe, orig.keyframe, "packet {index} keyframe");
        assert_eq!(pkt.data.len(), orig.data.len(), "packet {index} size");
        assert_eq!(&pkt.data[..], &orig.data[..], "packet {index} bytes");
        // Matroska has whole milliseconds, the nearest ones.
        let distance = pkt.pts.abs_diff(orig.pts);
        assert!(distance.as_micros() <= 500, "packet {index} is {distance:?} off");
    }
    assert!(roundtrip.read_packet().unwrap().is_none());
}

fn mp4_to_mkv(original: &[Packet], tracks: &[Track]) -> Vec<u8> {
    let buf = SharedBuf(Rc::new(RefCell::new(Vec::new())));
    let mut mux = MkvMuxer::new(buf.clone(), tracks.to_vec()).unwrap();
    for pkt in original {
        mux.write_packet(pkt).unwrap();
    }
    mux.finalize().unwrap();
    let bytes = buf.0.borrow().clone();
    bytes
}

fn mkv_to_mp4(original: &[Packet], tracks: &[Track]) -> Vec<u8> {
    let buf = SharedBuf(Rc::new(RefCell::new(Vec::new())));
    let mut mux = Mp4Muxer::new(buf.clone(), tracks.to_vec()).unwrap();
    for pkt in original {
        mux.write_packet(pkt).unwrap();
    }
    mux.finalize().unwrap();
    let bytes = buf.0.borrow().clone();
    bytes
}

fn mp4_to_mp4(original: &[Packet], tracks: &[Track]) -> Vec<u8> {
    mkv_to_mp4(original, tracks)
}

#[test]
fn demuxes_the_bframe_fixture_in_decode_order() {
    let mut demux = Mp4Demuxer::new(FIXTURE).unwrap();
    let mut packets = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        packets.push(pkt);
    }
    assert_eq!(packets.len(), PTS_TICKS.len());
    for (index, pkt) in packets.iter().enumerate() {
        assert_eq!(
            pkt.pts,
            tick_duration(PTS_TICKS[index]),
            "packet {index} pts"
        );
        assert_eq!(pkt.data.len(), SIZES[index], "packet {index} size");
        assert_eq!(pkt.keyframe, index == 0 || index == 8, "packet {index} key");
    }
}

#[test]
fn mp4_to_mkv_keeps_packets_and_millisecond_times() {
    let mut demux = Mp4Demuxer::new(FIXTURE).unwrap();
    let tracks = demux.tracks().to_vec();
    let mut original = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        original.push(pkt);
    }

    let out = mp4_to_mkv(&original, &tracks);
    let roundtrip = MkvDemuxer::new(&out).unwrap();
    assert_eq!(roundtrip.tracks().len(), 1);
    assert_same_packets(roundtrip, &original);
}

#[test]
fn mp4_to_mp4_keeps_packets_and_millisecond_times() {
    let mut demux = Mp4Demuxer::new(FIXTURE).unwrap();
    let tracks = demux.tracks().to_vec();
    let mut original = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        original.push(pkt);
    }

    let out = mp4_to_mp4(&original, &tracks);
    assert!(contains_box(&out, b"ctts"));
    assert!(contains_box(&out, b"elst"));
    let roundtrip = Mp4Demuxer::new(&out).unwrap();
    assert_eq!(roundtrip.tracks().len(), 1);
    assert_same_packets(roundtrip, &original);
}

#[test]
fn mp4_to_mkv_to_mp4_keeps_packets_and_millisecond_times() {
    let mut demux = Mp4Demuxer::new(FIXTURE).unwrap();
    let tracks = demux.tracks().to_vec();
    let mut original = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        original.push(pkt);
    }

    let mkv = mp4_to_mkv(&original, &tracks);
    let mut middle = MkvDemuxer::new(&mkv).unwrap();
    let mkv_tracks = middle.tracks().to_vec();
    let mut mkv_packets = Vec::new();
    while let Some(pkt) = middle.read_packet().unwrap() {
        mkv_packets.push(pkt);
    }
    let out = mkv_to_mp4(&mkv_packets, &mkv_tracks);
    let roundtrip = Mp4Demuxer::new(&out).unwrap();
    assert_eq!(roundtrip.tracks().len(), 1);
    assert_same_packets(roundtrip, &original);
}

/// The fixture's access units as Annex B, with parameter sets before each
/// keyframe, plus their file-order decode packets.
fn fixture_annexb() -> (Vec<Vec<u8>>, Vec<Packet>) {
    let mut demux = Mp4Demuxer::new(FIXTURE).unwrap();
    let track = demux.tracks()[0].clone();
    let parameter_sets = annexb_parameter_sets(&track.extra_data).unwrap();
    let length_size = nal_length_size(&track.extra_data).unwrap();
    let mut packets = Vec::new();
    let mut units = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        let mut unit = Vec::new();
        if pkt.keyframe {
            unit.extend_from_slice(&parameter_sets);
        }
        unit.extend_from_slice(&access_unit_to_annexb(&pkt.data, length_size).unwrap());
        units.push(unit);
        packets.push(pkt);
    }
    (units, packets)
}

/// The rank of each value in ascending display time, keeping file order on
/// equal times.
fn display_ranks(packets: &[Packet]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..packets.len()).collect();
    indices.sort_by_key(|&index| packets[index].pts);
    let mut ranks = vec![0usize; packets.len()];
    for (place, index) in indices.into_iter().enumerate() {
        ranks[index] = place;
    }
    ranks
}

#[test]
fn presentation_order_matches_the_rank_of_pts() {
    let (units, packets) = fixture_annexb();
    let refs: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
    let order = presentation_order(&refs).unwrap();
    assert_eq!(order, [0, 4, 2, 1, 3, 7, 5, 6, 8, 12, 10, 9, 11, 15, 13, 14]);
    assert_eq!(order, display_ranks(&packets));
}

#[test]
fn raw_h264_with_b_frames_keeps_display_times_through_mkv() {
    let (units, _) = fixture_annexb();
    let refs: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
    let order = presentation_order(&refs).unwrap();
    let raw: Vec<u8> = units.iter().flatten().copied().collect();
    const FRAME_RATE: u32 = 30;

    let mut demux = AnnexBDemuxer::new(&raw, FRAME_RATE).unwrap();
    let tracks = demux.tracks().to_vec();
    let mut original = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        let expected = Duration::from_nanos(order[original.len()] as u64 * 1_000_000_000 / u64::from(FRAME_RATE));
        assert_eq!(pkt.pts, expected, "packet {} pts", original.len());
        original.push(pkt);
    }
    assert_eq!(original.len(), order.len());

    let out = mp4_to_mkv(&original, &tracks);
    let roundtrip = MkvDemuxer::new(&out).unwrap();
    assert_same_packets(roundtrip, &original);
}
