//! The length and the index at the end of Matroska and WebM files. That
//! ffmpeg reads the same from them as from its own was checked by hand, and
//! `tools/ebml_check.py` looks up every place they name.

use std::cell::RefCell;
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::rc::Rc;
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::media::{Codec, Display, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{MkvMuxer, WebmMuxer};

const INFO: u32 = 0x1549_A966;
const TRACKS: u32 = 0x1654_AE6B;
const CLUSTER: u32 = 0x1F43_B675;
const CUES: u32 = 0x1C53_BB6B;
const SEEK_HEAD: u32 = 0x114D_9B74;

/// A file in memory that can be looked at afterwards.
#[derive(Clone, Default)]
struct Shared(Rc<RefCell<Cursor<Vec<u8>>>>);

impl Write for Shared {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Shared {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.0.borrow_mut().seek(to)
    }
}

impl Shared {
    fn bytes(&self) -> Vec<u8> {
        self.0.borrow().get_ref().clone()
    }
}

struct Element<'a> {
    id: u32,
    /// Where it starts among its neighbours.
    at: u64,
    body: &'a [u8],
}

impl Element<'_> {
    fn number(&self) -> u64 {
        self.body.iter().fold(0, |all, &byte| all << 8 | u64::from(byte))
    }

    fn child(&self, id: u32) -> Option<Element<'_>> {
        elements(self.body).into_iter().find(|element| element.id == id)
    }

    fn children(&self, id: u32) -> Vec<Element<'_>> {
        elements(self.body).into_iter().filter(|element| element.id == id).collect()
    }
}

/// Every element has to have a size and to fit.
fn elements(data: &[u8]) -> Vec<Element<'_>> {
    let number = |at: usize, keeps_mark: bool| {
        let length = data[at].leading_zeros() as usize + 1;
        let mut value = data[at..at + length].iter().fold(0, |all, &b| all << 8 | u64::from(b));
        if !keeps_mark {
            value &= !(1 << (7 * length));
            assert_ne!(value, (1 << (7 * length)) - 1, "unknown size at {at}");
        }
        (value, at + length)
    };
    let mut all = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let (id, next) = number(at, true);
        let (size, start) = number(next, false);
        let end = start + size as usize;
        all.push(Element { id: id as u32, at: at as u64, body: &data[start..end] });
        at = end;
    }
    all
}

fn tracks() -> Vec<Track> {
    let display = Display::default();
    let video = TrackKind::Video { width: 64, height: 48, display };
    let sound = TrackKind::Audio { sample_rate: 48_000, channels: 1 };
    let mut head = b"OpusHead\x01\x01\0\0".to_vec();
    head.extend(48_000u32.to_le_bytes());
    head.extend([0; 3]);
    vec![
        Track { id: TrackId(1), codec: Codec::Vp9, kind: video, extra_data: Vec::new() },
        Track { id: TrackId(2), codec: Codec::Opus, kind: sound, extra_data: head },
    ]
}

/// 100 pictures, 30 a second with every 40th a key picture, and 170 packets of
/// sound, each 20 ms long.
fn packets() -> Vec<Packet> {
    let packet = |track, nanos, keyframe, data| Packet {
        track: TrackId(track),
        pts: Duration::from_nanos(nanos),
        keyframe,
        data: Bytes::from_static(data),
    };
    let pictures = (0..100).map(|n| packet(1, n * 1_000_000_000 / 30, n % 40 == 0, &[7; 100]));
    // Its first byte says 20 ms of CELT.
    let sound = (0..170).map(|n| packet(2, n * 20_000_000, true, &[0xf8, 1, 2]));
    let mut packets: Vec<Packet> = pictures.chain(sound).collect();
    packets.sort_by_key(|packet| packet.pts);
    packets
}

fn read(file: &[u8]) -> Vec<Packet> {
    let mut demuxer = MkvDemuxer::new(file).unwrap();
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

/// Everything that the index says holds in the file.
fn check(file: &[u8], cues: &[(u64, u64)], duration: f64, picture: Option<u64>) {
    let top = elements(file);
    assert_eq!(top.len(), 2);
    let inside = elements(top[1].body);
    let at = |place: u64| inside.iter().find(|element| element.at == place).unwrap();

    let seeks = inside[0].children(0x4DBB);
    assert_eq!(inside[0].id, SEEK_HEAD);
    let named: Vec<u32> = seeks
        .iter()
        .map(|seek| {
            let id = seek.child(0x53AB).unwrap().number() as u32;
            assert_eq!(at(seek.child(0x53AC).unwrap().number()).id, id);
            id
        })
        .collect();
    assert_eq!(named, [INFO, TRACKS, CUES]);

    let info = inside.iter().find(|element| element.id == INFO).unwrap();
    let stated = f64::from_bits(info.child(0x4489).unwrap().number());
    assert!((stated - duration).abs() < 0.01, "{stated}");

    let tracks = inside.iter().find(|element| element.id == TRACKS).unwrap();
    let length = tracks.children(0xAE)[0].child(0x23_E383).map(|element| element.number());
    assert_eq!(length, picture);

    let index = inside.iter().find(|element| element.id == CUES).unwrap();
    let found: Vec<(u64, u64)> = index
        .children(0xBB)
        .iter()
        .map(|point| {
            let time = point.child(0xB3).unwrap().number();
            let place = point.child(0xB7).unwrap();
            let cluster = at(place.child(0xF1).unwrap().number());
            assert_eq!(cluster.id, CLUSTER);
            assert_eq!(cluster.child(0xE7).unwrap().number(), time);
            // The first block is of this track and a key.
            let track = place.child(0xF7).unwrap().number();
            let block = cluster.child(0xA3).unwrap();
            assert_eq!((block.body[0], block.body[3] & 0x80), (0x80 | track as u8, 0x80));
            (time, track)
        })
        .collect();
    assert_eq!(found, cues);
}

#[test]
fn a_file_that_can_be_written_twice_gets_an_index() {
    let sent = packets();
    let file = Shared::default();
    // It need not start at the start.
    file.clone().write_all(b"before").unwrap();
    let mut muxer = WebmMuxer::new(file.clone(), tracks()).unwrap().with_index();
    sent.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    let length = muxer.finalize().unwrap();
    let bytes = file.bytes();
    assert_eq!(length, bytes.len() as u64 - 6);
    assert_eq!(&bytes[..6], b"before");
    let cues = [(0, 1), (1333, 1), (2667, 1)];
    check(&bytes[6..], &cues, 3400.0, Some(33_333_333));

    let plain = Shared::default();
    let mut muxer = WebmMuxer::new(plain.clone(), tracks()).unwrap();
    sent.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    let (read, plain) = (read(&bytes[6..]), read(&plain.bytes()));
    assert_eq!(read.len(), sent.len());
    for (read, plain) in read.iter().zip(&plain) {
        assert_eq!((read.track, read.pts, &read.data), (plain.track, plain.pts, &plain.data));
    }
}

#[test]
fn sound_alone_can_be_entered_at_every_cluster() {
    let file = Shared::default();
    let track = Track { id: TrackId(1), ..tracks().remove(1) };
    let mut muxer = MkvMuxer::new(file.clone(), vec![track]).unwrap().with_index();
    for number in 0..600 {
        let pts = Duration::from_millis(number * 20);
        let data = Bytes::from_static(&[0xf8, 1, 2]);
        let packet = Packet { track: TrackId(1), pts, keyframe: true, data };
        muxer.write_packet(&packet).unwrap();
    }
    muxer.finalize().unwrap();
    let bytes = file.bytes();
    let inside = elements(&bytes);
    let clusters: Vec<(u64, u64)> = inside[1]
        .children(CLUSTER)
        .iter()
        .map(|cluster| (cluster.child(0xE7).unwrap().number(), 1))
        .collect();
    assert!(clusters.len() > 1);
    check(&bytes, &clusters, 12_000.0, None);
}

/// Pictures that don't come evenly get no length, and one that is cut off
/// before its end can still be read.
#[test]
fn an_uneven_or_unfinished_file() {
    let mut sent = packets();
    sent.retain(|packet| packet.track == TrackId(1) && packet.pts.as_millis() % 100 != 33);
    let file = Shared::default();
    let track = tracks().remove(0);
    let mut muxer = MkvMuxer::new(file.clone(), vec![track]).unwrap().with_index();
    sent.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.flush().unwrap();
    let unfinished = file.bytes();
    assert_eq!(read(&unfinished).len(), sent.len());
    muxer.finalize().unwrap();
    let last = sent.iter().map(|packet| packet.pts).max().unwrap();
    let average = last / (sent.len() as u32 - 1);
    let expected = (last + average).as_secs_f64() * 1000.0;
    let bytes = file.bytes();
    assert!(bytes.len() > unfinished.len());
    // The picture at 1.333 s is one of those that were taken out.
    check(&bytes, &[(0, 1), (2667, 1)], expected, None);
}
