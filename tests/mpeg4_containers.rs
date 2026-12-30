//! MPEG-4 Part 2 through every container: copied, it is still the same stream
//! with the same times, and packed AVI files come apart into single pictures.

use std::io::Cursor;
use std::time::Duration;

use lite_encoder::codec::mpeg4::decoder::Frontend;
use lite_encoder::codec::mpeg4::units::access_units;
use lite_encoder::demux::{AnnexBDemuxer, AviDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackKind};
use lite_encoder::mux::ts::TsMuxer;
use lite_encoder::mux::{AviMuxer, FramesMuxer, MkvMuxer, Mp4Muxer};

const TV: &[u8] = include_bytes!("fixtures/mpeg4-tv.m4v");

fn read(demuxer: &mut dyn Demuxer) -> (Track, Vec<Packet>) {
    let track = demuxer.tracks()[0].clone();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        packets.push(packet);
    }
    (track, packets)
}

fn bare() -> (Track, Vec<Packet>) {
    read(&mut AnnexBDemuxer::new(TV, 25).unwrap())
}

/// The pictures of a track, in the order they are shown.
fn pictures((track, packets): &(Track, Vec<Packet>)) -> Vec<(u128, Vec<u8>)> {
    let mut decoder = Frontend::new();
    decoder.configure(&track.extra_data);
    let mut frames = Vec::new();
    for packet in packets {
        frames.extend(decoder.decode_packet(&packet.data, packet.pts).unwrap());
    }
    frames.extend(decoder.flush_shown().unwrap().into_iter().map(|shown| shown.frame));
    frames.into_iter().map(|frame| (frame.pts.as_millis(), frame.planes.concat())).collect()
}

fn avi(track: &Track, packets: &[Packet]) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    let mut muxer = AviMuxer::new(&mut out, vec![track.clone()], (25, 1)).unwrap();
    for packet in packets {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap();
    out.into_inner()
}

#[test]
fn a_bare_stream_has_its_size_and_the_times_of_its_rate() {
    let (track, packets) = bare();
    assert_eq!(track.codec, Codec::Mpeg4);
    assert!(matches!(track.kind, TrackKind::Video { width: 70, height: 52, .. }));
    assert!(TV.starts_with(&track.extra_data));
    let times: Vec<u128> = packets.iter().map(|packet| packet.pts.as_millis() / 40).collect();
    assert_eq!(times, [0, 3, 1, 2, 6, 4, 5, 8, 7]);
    let keys: Vec<bool> = packets.iter().map(|packet| packet.keyframe).collect();
    assert_eq!(keys, [true, false, false, false, true, false, false, false, false]);
}

#[test]
fn every_container_gives_back_what_went_in() {
    let source = bare();
    let (track, packets) = &source;
    let expected = pictures(&source);
    assert_eq!(expected.len(), 9);

    let mut mp4 = Cursor::new(Vec::new());
    let mut muxer = Mp4Muxer::new(&mut mp4, vec![track.clone()]).unwrap();
    packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    let mut mkv = Vec::new();
    let mut muxer = MkvMuxer::new(&mut mkv, vec![track.clone()]).unwrap();
    packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    let mut ts = Vec::new();
    let mut muxer = TsMuxer::new(&mut ts, vec![track.clone()]).unwrap();
    packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    let mut stream = Vec::new();
    let mut muxer = FramesMuxer::new(&mut stream, vec![track.clone()]).unwrap();
    packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();

    assert!(stream == TV);
    let demuxers: [(&str, Box<dyn Demuxer>); 4] = [
        ("mp4", Box::new(Mp4Demuxer::new(&mp4.into_inner()).unwrap())),
        ("mkv", Box::new(MkvDemuxer::new(&mkv).unwrap())),
        ("ts", Box::new(TsDemuxer::new(&ts).unwrap())),
        ("avi", Box::new(AviDemuxer::new(&avi(track, packets)).unwrap())),
    ];
    for (name, mut demuxer) in demuxers {
        let got = read(&mut *demuxer);
        assert_eq!(got.0.codec, Codec::Mpeg4, "{name}");
        assert_eq!(got.0.extra_data, track.extra_data, "{name}");
        assert!(matches!(got.0.kind, TrackKind::Video { width: 70, height: 52, .. }), "{name}");
        assert!(pictures(&got) == expected, "{name}");
        let keys = |packets: &[Packet]| packets.iter().map(|p| p.keyframe).collect::<Vec<_>>();
        assert_eq!(keys(&got.1), keys(packets), "{name}");
    }
}

/// The headers of a file may only stand in its setup data. Those that have no
/// place for that get them in front of each key picture.
#[test]
fn headers_go_in_front_of_key_pictures_where_a_container_has_no_other_place() {
    let source = bare();
    let (track, packets) = &source;
    let head = track.extra_data.len();
    let mut bare = packets.clone();
    for packet in bare.iter_mut().filter(|packet| packet.data.starts_with(&track.extra_data)) {
        packet.data = packet.data.slice(head..);
    }
    assert!(bare[0].data.len() < packets[0].data.len());
    let mut stream = Vec::new();
    let mut muxer = FramesMuxer::new(&mut stream, vec![track.clone()]).unwrap();
    bare.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    assert!(stream == TV);
    let mut from_avi = AviDemuxer::new(&avi(track, &bare)).unwrap();
    assert!(pictures(&read(&mut from_avi)) == pictures(&source));
}

/// Transport streams say how long a packet is, but not for pictures.
#[test]
fn pictures_of_any_size_go_into_a_transport_stream() {
    let (track, mut packets) = bare();
    // With a very long note behind the headers.
    let (headers, picture) = packets[0].data.split_at(track.extra_data.len());
    let large = [headers, &[0, 0, 1, 0xb2], &[0x55; 100_000], picture].concat();
    packets[0].data = large.clone().into();
    let mut ts = Vec::new();
    let mut muxer = TsMuxer::new(&mut ts, vec![track]).unwrap();
    packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    let (_, got) = read(&mut TsDemuxer::new(&ts).unwrap());
    assert!(got[0].data == large);
}

/// An AVI file as DivX and XviD made them: two pictures in a packet, and later
/// one that says that nothing has changed.
#[test]
fn packed_files_come_apart() {
    let source = bare();
    let (track, packets) = &source;
    let units = access_units(TV);
    let nothing: &[u8] = &[0, 0, 1, 0xb6, 0x50, 0x47, 0xff];
    let packed = [
        units[0].to_vec(),
        [units[1], units[2]].concat(),
        units[3].to_vec(),
        nothing.to_vec(),
        [units[4], units[5]].concat(),
        units[6].to_vec(),
        nothing.to_vec(),
        [units[7], units[8]].concat(),
        nothing.to_vec(),
    ];
    let sent: Vec<Packet> = packed
        .into_iter()
        .enumerate()
        .map(|(number, data)| Packet {
            pts: Duration::from_millis(40 * number as u64),
            keyframe: matches!(number, 0 | 4),
            data: data.into(),
            ..packets[0].clone()
        })
        .collect();
    let got = read(&mut AviDemuxer::new(&avi(track, &sent)).unwrap());
    assert_eq!(got.1.len(), 9);
    assert!(got.1.iter().zip(packets).all(|(got, packet)| got.data == packet.data));
    assert!(pictures(&got) == pictures(&source));
}
