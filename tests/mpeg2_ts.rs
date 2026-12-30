//! MPEG-1 and MPEG-2 video in MPEG transport streams, both ways.

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;

use lite_encoder::demux::{Demuxer, MpegVideoDemuxer, PsDemuxer, TsDemuxer};
use lite_encoder::media::{Codec, Packet};
use lite_encoder::mux::ts::TsMuxer;

const FFMPEG: &[u8] = include_bytes!("fixtures/mpeg2-ts.ts");
const TV: &[u8] = include_bytes!("fixtures/mpeg2-tv.m2v");
const MPEG1: &[u8] = include_bytes!("fixtures/mpeg1-ps.mpg");

#[derive(Clone, Default)]
struct Shared(Rc<RefCell<Vec<u8>>>);

impl Write for Shared {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(data)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

fn write(demuxer: &mut dyn Demuxer) -> (Vec<Packet>, Vec<u8>) {
    let file = Shared::default();
    let mut muxer = TsMuxer::new(file.clone(), demuxer.tracks().to_vec()).unwrap();
    let mut packets = packets(demuxer);
    for packet in &packets {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap();
    packets.sort_by_key(|packet| packet.track);
    let data = file.0.take();
    (packets, data)
}

#[test]
fn a_file_of_ffmpeg_as_ffprobe_lists_it() {
    let mut demuxer = TsDemuxer::new(FFMPEG).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Mpeg2Video);
    let packets = packets(&mut demuxer);
    let frames: Vec<u128> = packets.iter().map(|packet| packet.pts.as_millis() / 40).collect();
    assert_eq!(frames, [0, 3, 1, 2, 6, 4, 5, 7]);
    let sizes: Vec<usize> = packets.iter().map(|packet| packet.data.len()).collect();
    assert_eq!(sizes, [352, 126, 36, 36, 355, 63, 56, 125]);
    assert!((0..8).all(|i| packets[i].keyframe == (i % 4 == 0)));
}

#[test]
fn what_is_written_is_read_again() {
    let mut bare = MpegVideoDemuxer::new(TV).unwrap();
    let mut films = PsDemuxer::new(MPEG1).unwrap();
    let inputs: [(&mut dyn Demuxer, Codec); 2] =
        [(&mut bare, Codec::Mpeg2Video), (&mut films, Codec::Mpeg1Video)];
    for (input, codec) in inputs {
        let (sent, file) = write(input);
        let mut output = TsDemuxer::new(&file).unwrap();
        assert_eq!(output.tracks()[0].codec, codec);
        let kinds = [output.tracks(), input.tracks()].map(|tracks| format!("{:?}", tracks[0].kind));
        assert_eq!(kinds[0], kinds[1]);
        assert_eq!(output.losses(), Default::default());
        let mut got = packets(&mut output);
        got.sort_by_key(|packet| packet.track);
        assert_eq!(got.len(), sent.len());
        for (got, sent) in got.iter().zip(&sent) {
            assert_eq!((&got.data, got.keyframe), (&sent.data, sent.keyframe));
            // To the tick, and MPEG audio is counted in samples.
            assert!(got.pts.abs_diff(sent.pts).as_micros() <= 12, "{:?} {:?}", got.pts, sent.pts);
        }
    }
}

#[test]
fn a_key_picture_gets_the_headers_it_lacks() {
    let mut bare = MpegVideoDemuxer::new(TV).unwrap();
    let headers = bare.tracks()[0].extra_data.clone();
    let mut packet = bare.read_packet().unwrap().unwrap();
    // As files have it that keep the headers apart.
    packet.data = packet.data.slice(headers.len()..);
    let file = Shared::default();
    let mut muxer = TsMuxer::new(file.clone(), bare.tracks().to_vec()).unwrap();
    muxer.write_packet(&packet).unwrap();
    muxer.finalize().unwrap();
    let file = file.0.take();
    let read = packets(&mut TsDemuxer::new(&file).unwrap());
    assert!(read[0].data.starts_with(&headers) && read[0].data.ends_with(&packet.data));
}
