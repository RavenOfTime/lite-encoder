//! `-c copy` out of an MPEG transport stream: the camera fixture's access
//! units in a stream packed here come out as they went in, and go into MKV.

mod ts_tools;

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;

use lite_encoder::codec::h264::annexb::access_units;
use lite_encoder::demux::{AnnexBDemuxer, Demuxer, MkvDemuxer, TsDemuxer};
use lite_encoder::media::{Codec, TrackKind};
use lite_encoder::mux::MkvMuxer;
use lite_encoder::remux::copy_remux;
use ts_tools::Builder;

const FIXTURE: &[u8] = include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264");
const FRAME_RATE: u32 = 22;

/// The fixture as a transport stream: PAT, PMT, then one PES packet per access
/// unit, at the times that `AnnexBDemuxer` makes up.
fn build_ts() -> Vec<u8> {
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x1b, 0x100, &[])]);
    for (index, unit) in access_units(FIXTURE).iter().enumerate() {
        let millis = index as i64 * 1000 / i64::from(FRAME_RATE);
        ts.pes(0x100, 0xe0, Some(millis * 90), unit);
    }
    ts.out
}

/// `MkvMuxer::finalize` only reports a byte count; a shared buffer lets this
/// test read the bytes anyway. Same helper as `tests/mkv_remux.rs`.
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

#[test]
fn ts_demuxer_recovers_every_access_unit_with_correct_timing() {
    let mut from_ts = TsDemuxer::new(&build_ts()).unwrap();
    assert_eq!(from_ts.tracks().len(), 1);
    let track = &from_ts.tracks()[0];
    assert_eq!(track.codec, Codec::H264);
    assert!(matches!(
        track.kind,
        TrackKind::Video {
            width: 1920,
            height: 1080,
            ..
        }
    ));
    let mut from_annexb = AnnexBDemuxer::new(FIXTURE, FRAME_RATE).unwrap();
    assert_eq!(track.extra_data, from_annexb.tracks()[0].extra_data);

    let mut count = 0;
    while let Some(expected) = from_annexb.read_packet().unwrap() {
        let got = from_ts
            .read_packet()
            .unwrap()
            .expect("TsDemuxer must not lose access units");
        // The fixture was made with whole milliseconds.
        assert_eq!(got.pts.as_millis(), expected.pts.as_millis());
        assert_eq!(got.keyframe, expected.keyframe);
        assert_eq!(&got.data[..], &expected.data[..]);
        count += 1;
    }
    assert_eq!(count, 4, "fixture has 4 access units");
    assert!(from_ts.read_packet().unwrap().is_none());
}

#[test]
fn ts_source_copy_remuxes_into_mkv() {
    let mut source = TsDemuxer::new(&build_ts()).unwrap();
    let tracks = source.tracks().to_vec();

    let buf = SharedBuf(Rc::new(RefCell::new(Vec::new())));
    let mut mux = MkvMuxer::new(buf.clone(), tracks).unwrap();
    let copied = copy_remux(&mut source, &mut mux).unwrap();
    assert_eq!(copied, 4);
    mux.finalize().unwrap();

    let out = buf.0.borrow().clone();
    let mut roundtrip = MkvDemuxer::new(&out).unwrap();
    let mut original = AnnexBDemuxer::new(FIXTURE, FRAME_RATE).unwrap();
    let mut count = 0;
    while let Some(orig_pkt) = original.read_packet().unwrap() {
        let rt_pkt = roundtrip.read_packet().unwrap().unwrap();
        assert_eq!(rt_pkt.pts.as_millis(), orig_pkt.pts.as_millis());
        assert_eq!(rt_pkt.data, orig_pkt.data);
        count += 1;
    }
    assert_eq!(count, 4);
    assert!(roundtrip.read_packet().unwrap().is_none());
}
