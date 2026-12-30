//! Tracks whose codecs have no decoder here are copied from file to file. That
//! ffmpeg decodes the copies as it does the originals was checked by hand.

use std::cell::RefCell;
use std::io::{Cursor, Write};
use std::rc::Rc;
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::audio::packet_frames;
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Carried, Codec, Display, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{FragmentOptions, FragmentedMp4Muxer, MkvMuxer, Mp4Muxer};

#[derive(Clone, Default)]
struct Shared(Rc<RefCell<Vec<u8>>>);

impl Write for Shared {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn video(codec: Carried, extra_data: &[u8]) -> Track {
    let kind = TrackKind::Video { width: 320, height: 240, display: Display::default() };
    Track { id: TrackId(1), codec: Codec::Carried(codec), kind, extra_data: extra_data.to_vec() }
}

/// Of this one there is a decoder too.
fn mpeg4(extra_data: &[u8]) -> Track {
    Track { codec: Codec::Mpeg4, ..video(Carried::Mpeg2Video, extra_data) }
}

fn sound(codec: Carried, extra_data: &[u8]) -> Track {
    let kind = TrackKind::Audio { sample_rate: 48_000, channels: 2 };
    Track { id: TrackId(2), codec: Codec::Carried(codec), kind, extra_data: extra_data.to_vec() }
}

/// 4096 samples in a packet, 16 bits, two channels and 48 kHz.
fn alac_setup() -> Vec<u8> {
    let mut setup = vec![0, 0, 0x10, 0, 0, 16, 40, 10, 14, 2, 0, 255];
    setup.extend([0; 8]);
    setup.extend(48_000u32.to_be_bytes());
    setup
}

/// The start of a DTS frame of 512 samples: 16 blocks.
const DTS: [u8; 8] = [0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c, 0x3f, 0xf0];

/// Ten pictures, and sound that lasts as long.
fn packets(sound: &Track, data: &[u8]) -> Vec<Packet> {
    let each = u64::from(packet_frames(sound, data).unwrap());
    let mut packets: Vec<Packet> = (0..10u64)
        .map(|n| Packet {
            track: TrackId(1),
            pts: Duration::from_millis(n * 40),
            keyframe: n == 0,
            data: Bytes::from(vec![n as u8; 50]),
        })
        .collect();
    packets.extend((0..19_200 / each).map(|n| Packet {
        track: TrackId(2),
        pts: Duration::from_nanos(n * each * 1_000_000_000 / 48_000),
        keyframe: true,
        data: Bytes::copy_from_slice(data),
    }));
    packets.sort_by_key(|packet| packet.pts);
    packets
}

fn check(demuxer: &mut dyn Demuxer, tracks: &[Track], sent: &[Packet]) {
    for (track, read) in tracks.iter().zip(demuxer.tracks()) {
        assert_eq!((read.codec, &read.extra_data), (track.codec, &track.extra_data));
    }
    let mut got: Vec<Packet> = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    got.sort_by_key(|packet| (packet.track, packet.pts));
    let mut sent = sent.to_vec();
    sent.sort_by_key(|packet| (packet.track, packet.pts));
    assert_eq!(got.len(), sent.len());
    for (got, sent) in got.iter().zip(&sent) {
        assert_eq!((got.track, &got.data, got.keyframe), (sent.track, &sent.data, sent.keyframe));
        assert!(got.pts.abs_diff(sent.pts) <= Duration::from_micros(500));
    }
}

#[test]
fn matroska_takes_all_of_them() {
    let setup = alac_setup();
    for (video, sound, data) in [
        (video(Carried::Mpeg1Video, &[1]), sound(Carried::Dts, &[]), &DTS[..]),
        (video(Carried::Mpeg2Video, &[2; 30]), sound(Carried::TrueHd, &[]), &[0; 60]),
        (mpeg4(&[3; 30]), sound(Carried::Alac, &setup), &[0; 60]),
        (video(Carried::Theora, &[4; 30]), sound(Carried::Dts, &[]), &DTS),
        (video(Carried::Ffv1, &[5; 30]), sound(Carried::Dts, &[]), &DTS),
    ] {
        let sent = packets(&sound, data);
        let tracks = [video, sound];
        let file = Shared::default();
        let mut muxer = MkvMuxer::new(file.clone(), tracks.to_vec()).unwrap();
        for packet in &sent {
            muxer.write_packet(packet).unwrap();
        }
        muxer.finalize().unwrap();
        check(&mut MkvDemuxer::new(&file.0.take()).unwrap(), &tracks, &sent);
    }
}

#[test]
fn mp4_takes_those_that_have_a_name_there() {
    let setup = alac_setup();
    for (video, sound, data) in [
        (video(Carried::Mpeg1Video, &[]), sound(Carried::Dts, &[]), &DTS[..]),
        (video(Carried::Mpeg2Video, &[2; 30]), sound(Carried::Alac, &setup), &[0; 60]),
        (mpeg4(&[3; 200]), sound(Carried::Alac, &setup), &[0; 60]),
    ] {
        let sent = packets(&sound, data);
        let tracks = [video, sound];
        let mut plain = Cursor::new(Vec::new());
        let mut muxer = Mp4Muxer::new(&mut plain, tracks.to_vec()).unwrap();
        let mut fragments = Vec::new();
        let options = FragmentOptions::default();
        let mut other = FragmentedMp4Muxer::new(&mut fragments, tracks.to_vec(), options).unwrap();
        for packet in &sent {
            muxer.write_packet(packet).unwrap();
            other.write_packet(packet).unwrap();
        }
        muxer.finalize().unwrap();
        other.finalize().unwrap();
        for bytes in [plain.into_inner(), fragments] {
            check(&mut Mp4Demuxer::new(&bytes).unwrap(), &tracks, &sent);
        }
    }
    for track in [video(Carried::Theora, &[4]), sound(Carried::TrueHd, &[])] {
        assert!(Mp4Muxer::new(Vec::new(), vec![track]).is_err());
    }
}

#[test]
fn packets_say_how_long_they_are() {
    let dts = sound(Carried::Dts, &[]);
    assert_eq!(packet_frames(&dts, &DTS), Some(512));
    assert_eq!(packet_frames(&dts, &[0; 8]), None);
    let mut truehd = sound(Carried::TrueHd, &[]);
    assert_eq!(packet_frames(&truehd, &[0; 8]), Some(40));
    truehd.kind = TrackKind::Audio { sample_rate: 192_000, channels: 8 };
    assert_eq!(packet_frames(&truehd, &[0; 8]), Some(160));
    let alac = sound(Carried::Alac, &alac_setup());
    assert_eq!(packet_frames(&alac, &[0x20, 0, 0, 0, 0, 0, 0, 0]), Some(4096));
    // The last packet says that it has 1000 samples: bit 19, and 32 bits from
    // bit 23 on.
    let last = (1u64 << 61 | 1 << 44 | 1000 << 9).to_be_bytes();
    assert_eq!(packet_frames(&alac, &last), Some(1000));
}
