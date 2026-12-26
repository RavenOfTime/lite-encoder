//! FLV written by `FlvMuxer` and read by `FlvDemuxer`, and tags made here for
//! what the writer never does. That ffmpeg reads and writes the same was
//! checked by hand.

use std::io::Cursor;
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::demux::{
    Ac3Demuxer, Demuxer, FlacDemuxer, FlvDemuxer, IvfReader, Mp4Demuxer, MpegAudioDemuxer,
    SkippedKind,
};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::FlvMuxer;
use lite_encoder::probe::{probe, Container};

const H264_AAC: &[u8] = include_bytes!("fixtures/mp4-frag-h264-aac.mp4");
const AV1_OPUS: &[u8] = include_bytes!("fixtures/mp4-av1-opus.mp4");

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

/// `packets` as an FLV file. They go in in the order of their times.
fn write(tracks: &[Track], packets: &[Packet]) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    let mut muxer = FlvMuxer::new(&mut out, tracks.to_vec()).unwrap();
    for packet in packets {
        muxer.write_packet(packet).unwrap();
    }
    let size = muxer.finalize().unwrap();
    let out = out.into_inner();
    assert_eq!(size, out.len() as u64);
    out
}

/// The file's bytes behind the name of a number in the first tag.
fn number(file: &[u8], name: &str) -> f64 {
    let at = file.windows(name.len()).position(|bytes| bytes == name.as_bytes()).unwrap();
    let at = at + name.len();
    assert_eq!(file[at], 0, "a number");
    f64::from_be_bytes(file[at + 1..at + 9].try_into().unwrap())
}

/// Write what `source` has, read it back, and compare.
fn round_trip(source: &mut dyn Demuxer) -> Vec<u8> {
    let tracks = source.tracks().to_vec();
    let sent = packets(source);
    let file = write(&tracks, &sent);
    assert_eq!(probe(&file, None).unwrap(), Container::Flv);
    let mut copy = FlvDemuxer::new(&file).unwrap();
    assert!(copy.damage().is_none() && copy.skipped().is_empty());
    assert_eq!(copy.tracks().len(), tracks.len());
    let got = packets(&mut copy);
    let start = sent.iter().map(|packet| packet.pts).min().unwrap();
    for (track, read) in tracks.iter().zip(copy.tracks()) {
        assert_eq!(read.codec, track.codec);
        // MP4 has the shape of VP9 and the block of FLAC in its own words.
        if !matches!(track.codec, Codec::Vp9 | Codec::Flac) {
            assert_eq!(read.extra_data, track.extra_data, "{:?}", track.codec);
        }
        match (&track.kind, &read.kind) {
            (
                TrackKind::Video { width, height, .. },
                TrackKind::Video { width: w, height: h, .. },
            ) => assert_eq!((width, height), (w, h)),
            (
                TrackKind::Audio { sample_rate, channels },
                TrackKind::Audio { sample_rate: rate, channels: count },
            ) => assert_eq!((sample_rate, channels), (rate, count)),
            other => panic!("{other:?}"),
        }
        let of = |id: TrackId, all: &[Packet]| -> Vec<Packet> {
            all.iter().filter(|packet| packet.track == id).cloned().collect()
        };
        let (sent, got) = (of(track.id, &sent), of(read.id, &got));
        assert_eq!(sent.len(), got.len());
        for (sent, got) in sent.iter().zip(&got) {
            let delimiter = [0x12, 0];
            let data = sent.data.strip_prefix(&delimiter[..]).unwrap_or(&sent.data);
            assert_eq!(data, &got.data[..]);
            assert_eq!(sent.keyframe, got.keyframe);
            // Whole milliseconds, of both the time and the start.
            let off = (sent.pts - start).abs_diff(got.pts);
            assert!(off <= Duration::from_micros(1010), "{:?} became {:?}", sent.pts, got.pts);
        }
    }
    file
}

#[test]
fn h264_and_aac_come_back_as_they_were() {
    let file = round_trip(&mut Mp4Demuxer::new(H264_AAC).unwrap());
    // What every player reads: the numbers of Adobe's specification.
    assert_eq!(file[..5], *b"FLV\x01\x05");
    assert_eq!((number(&file, "videocodecid"), number(&file, "audiocodecid")), (7.0, 10.0));
    assert_eq!(number(&file, "filesize"), file.len() as f64);
    let mut source = Mp4Demuxer::new(H264_AAC).unwrap();
    let last = packets(&mut source).iter().map(|packet| packet.pts).max().unwrap();
    let duration = number(&file, "duration") - last.as_secs_f64();
    assert!((0.0..0.2).contains(&duration), "{duration}");
}

#[test]
fn newer_codecs_come_back_as_they_were() {
    let file = round_trip(&mut Mp4Demuxer::new(AV1_OPUS).unwrap());
    assert_eq!(number(&file, "videocodecid"), f64::from(u32::from_be_bytes(*b"av01")));
    round_trip(&mut IvfReader::new(include_bytes!("fixtures/av1-inter-176x144.ivf")).unwrap());
    round_trip(&mut FlacDemuxer::new(include_bytes!("fixtures/flac-s16-stereo-c8.flac")).unwrap());
    round_trip(&mut Ac3Demuxer::new(include_bytes!("fixtures/ac3-tools-5.1.ac3")).unwrap());
    round_trip(&mut Ac3Demuxer::new(include_bytes!("fixtures/eac3-tools-5.1.eac3")).unwrap());
    // 44.1 kHz has a number, 48 kHz has none.
    let mp3 = include_bytes!("fixtures/mp3-stereo-44k.mp3");
    let file = round_trip(&mut MpegAudioDemuxer::new(mp3).unwrap());
    assert_eq!(number(&file, "audiocodecid"), 2.0);
}

#[test]
fn a_pipe_gets_all_but_the_length() {
    let mut source = Mp4Demuxer::new(H264_AAC).unwrap();
    let mut out = Cursor::new(Vec::new());
    let mut muxer = FlvMuxer::new_stream(&mut out, source.tracks().to_vec()).unwrap();
    let sent = packets(&mut source);
    for packet in &sent {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap();
    let file = out.into_inner();
    assert_eq!(number(&file, "duration"), 0.0);
    assert_eq!(packets(&mut FlvDemuxer::new(&file).unwrap()).len(), sent.len());
}

#[test]
fn what_the_format_has_no_place_for_is_refused() {
    let mut source = Mp4Demuxer::new(H264_AAC).unwrap();
    let tracks = source.tracks().to_vec();
    let refuse = |tracks: Vec<Track>| {
        FlvMuxer::new(Cursor::new(Vec::new()), tracks).err().unwrap().to_string()
    };
    assert!(refuse(vec![tracks[0].clone(), tracks[0].clone()]).contains("one video track"));
    assert!(refuse(Vec::new()).contains("one video track"));
    let vorbis = Track { codec: Codec::Vorbis, ..tracks[1].clone() };
    assert!(refuse(vec![vorbis]).contains("cannot hold vorbis"));
    let bare = Track { extra_data: vec![0, 0, 0, 1], ..tracks[0].clone() };
    assert!(refuse(vec![bare]).contains("avcC"));
    // 16 MB is more than a tag's size can say.
    let mut muxer = FlvMuxer::new(Cursor::new(Vec::new()), tracks).unwrap();
    let first = source.read_packet().unwrap().unwrap();
    muxer.write_packet(&Packet { data: Bytes::from(vec![0; 1 << 24]), ..first }).unwrap();
    assert!(muxer.finalize().unwrap_err().to_string().contains("too large"));
}

// ---------------------------------------------------------- tags made here --

fn tag(kind: u8, time: u32, data: &[u8]) -> Vec<u8> {
    let size = data.len() as u32;
    let mut out = size.to_be_bytes().to_vec();
    out[0] = kind;
    let [highest, time @ ..] = time.to_be_bytes();
    out.extend(time);
    out.push(highest);
    out.extend([0; 3]);
    out.extend(data);
    out.extend((size + 11).to_be_bytes());
    out
}

fn file(tags: &[Vec<u8>]) -> Vec<u8> {
    [b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec(), tags.concat()].concat()
}

/// The `avcC` record of the test film, and one of its key pictures.
fn avc() -> (Vec<u8>, Vec<u8>) {
    let mut source = Mp4Demuxer::new(H264_AAC).unwrap();
    let track = source.tracks().iter().find(|track| track.codec == Codec::H264).unwrap().clone();
    let key = packets(&mut source).into_iter().find(|packet| packet.track == track.id).unwrap();
    (track.extra_data, key.data.to_vec())
}

fn avc_tag(time: u32, is_key: bool, kind: u8, data: &[u8]) -> Vec<u8> {
    let front = [if is_key { 0x17 } else { 0x27 }, kind, 0, 0, 0];
    tag(9, time, &[&front, data].concat())
}

/// 44.1 kHz, stereo, 16 bits.
fn pcm_tag(time: u32, data: &[u8]) -> Vec<u8> {
    tag(8, time, &[&[0x3f], data].concat())
}

#[test]
fn times_count_from_the_first_and_may_be_longer_than_three_bytes() {
    let (record, key) = avc();
    let late = 0x01_00_00_10;
    let tags = [
        avc_tag(late, true, 0, &record),
        avc_tag(late, true, 1, &key),
        pcm_tag(late + 5, &[1, 2, 3, 4]),
        avc_tag(late + 40, true, 1, &key),
        // The end of the pictures, and a command: neither is a packet.
        avc_tag(late + 80, true, 2, &[]),
        tag(9, late + 80, &[0x57, 0]),
    ];
    let mut demuxer = FlvDemuxer::new(&file(&tags)).unwrap();
    let got = packets(&mut demuxer);
    let times: Vec<_> = got.iter().map(|p| (p.track.0, p.pts.as_millis() as u32)).collect();
    assert_eq!(times, [(1, 0), (2, 5), (1, 40)]);
    assert_eq!(got[1].data[..], [1, 2, 3, 4]);
    let TrackKind::Audio { sample_rate, channels } = demuxer.tracks()[1].kind else { panic!() };
    assert_eq!((sample_rate, channels), (44_100, 2));
}

#[test]
fn new_parameter_sets_go_in_front_of_the_next_key_picture() {
    let (record, key) = avc();
    // Another PPS: that of the film with one more byte.
    let mut other = record.clone();
    let sets = avcc::annexb_parameter_sets(&record).unwrap();
    let pps = annexb::nal_units(&sets).last().unwrap().to_vec();
    let at = record.windows(pps.len()).rposition(|bytes| bytes == pps).unwrap();
    other[at - 1] += 1;
    other.insert(at + pps.len(), 0x80);
    let tags = [
        avc_tag(0, true, 0, &record),
        avc_tag(0, true, 1, &key),
        avc_tag(40, true, 0, &record),
        avc_tag(40, true, 1, &key),
        avc_tag(80, true, 0, &other),
        avc_tag(80, false, 1, &key),
        avc_tag(120, true, 1, &key),
        avc_tag(160, true, 1, &key),
    ];
    let mut demuxer = FlvDemuxer::new(&file(&tags)).unwrap();
    assert_eq!(demuxer.tracks()[0].extra_data, record);
    let got = packets(&mut demuxer);
    let extra: Vec<usize> = got.iter().map(|packet| packet.data.len() - key.len()).collect();
    let added = annexb::nal_units(&avcc::annexb_parameter_sets(&other).unwrap())
        .flat_map(|set| [&(set.len() as u32).to_be_bytes(), set].concat())
        .collect::<Vec<u8>>();
    assert_eq!(extra, [0, 0, 0, added.len(), 0]);
    assert_eq!(got[3].data[..added.len()], added);
}

#[test]
fn sound_that_becomes_another_kind_ends_there() {
    let aac = |kind, data: &[u8]| tag(8, 0, &[&[0xaf, kind], data].concat());
    let tags = [
        aac(0, &[0x12, 0x10]),
        aac(1, &[1]),
        aac(0, &[0x11, 0x88]),
        aac(1, &[2]),
        aac(0, &[0x12, 0x10]),
        aac(1, &[3]),
    ];
    let mut demuxer = FlvDemuxer::new(&file(&tags)).unwrap();
    let got: Vec<u8> = packets(&mut demuxer).iter().map(|packet| packet.data[0]).collect();
    assert_eq!(got, [1, 3]);
    assert!(demuxer.damage().unwrap().contains("another format"));
}

#[test]
fn extra_data_in_front_of_a_packet_is_stepped_over() {
    let (record, key) = avc();
    let setup = tag(9, 0, &[&[0x90][..], b"avc1", &record].concat());
    // Two pieces in front: 3 bytes with 500,000 ns, and 300 of a kind that
    // nobody knows. Then a picture that is shown 80 ms after it is decoded.
    let mut packet = vec![0x97, 2, 0x07, 0xa1, 0x20, 0x07, 255, 1, 43];
    packet.extend([9; 300]);
    packet.push(0x31);
    packet.extend(b"avc1");
    packet.extend([0, 0, 80]);
    packet.extend(&key);
    let tags = [setup, pcm_tag(0, &[0; 4]), tag(9, 0, &packet)];
    let got = packets(&mut FlvDemuxer::new(&file(&tags)).unwrap());
    assert_eq!(got[1].data[..], key);
    assert!(got[1].keyframe);
    assert_eq!(got[1].pts, Duration::from_micros(80_500));
}

#[test]
fn unknown_codecs_are_named() {
    let error = |tags: &[Vec<u8>]| FlvDemuxer::new(&file(tags)).err().unwrap().to_string();
    assert!(error(&[tag(9, 0, &[0x22, 1, 2])]).contains("Sorenson H.263 video"));
    assert!(error(&[tag(8, 0, &[0xb6, 1, 2])]).contains("Speex audio"));
    assert!(error(&[tag(9, 0, b"\x90vvc1abc")]).contains("vvc1 video"));
    assert!(error(&[tag(0x29, 0, &[0x17, 1, 2])]).contains("encrypted video"));
    assert!(error(&[]).contains("neither pictures nor sound"));
    // Next to sound that can be read it is only left out.
    let tags = [tag(9, 0, &[0x22, 1, 2]), pcm_tag(0, &[0; 4])];
    let demuxer = FlvDemuxer::new(&file(&tags)).unwrap();
    assert_eq!(demuxer.skipped()[0].kind, SkippedKind::Video);
    assert_eq!(demuxer.tracks().len(), 1);
}

#[test]
fn damage_costs_no_more_than_what_it_hit() {
    let tags: Vec<_> = (0..20).map(|i| pcm_tag(i * 10, &[i as u8; 400])).collect();
    let whole = file(&tags);
    let read = |bytes: &[u8]| {
        let mut demuxer = FlvDemuxer::new(bytes).unwrap();
        let numbers: Vec<u8> = packets(&mut demuxer).iter().map(|p| p.data[0]).collect();
        (numbers, demuxer.damage().map(str::to_owned))
    };
    let all: Vec<u8> = (0..20).collect();
    assert_eq!(read(&whole), (all.clone(), None));
    // A tag of a kind that there is none of, and one that is too long.
    let place = |n: usize| 13 + n * tags[0].len();
    let but = |n: u8| all.iter().copied().filter(|i| *i != n).collect::<Vec<_>>();
    for (at, value) in [(place(5), 0x4b), (place(5) + 1, 0xff)] {
        let mut damaged = whole.clone();
        damaged[at] = value;
        let (numbers, damage) = read(&damaged);
        assert_eq!(numbers, but(5));
        assert!(damage.unwrap().contains("make no sense"));
    }
    let (numbers, damage) = read(&whole[..whole.len() - 100]);
    assert_eq!(numbers, all[..19]);
    assert!(damage.unwrap().contains("cut short"));
    // Without the length of the last tag nothing is lost.
    assert_eq!(read(&whole[..whole.len() - 4]), (all, None));
}

#[test]
fn no_damage_makes_it_panic() {
    let mut source = Mp4Demuxer::new(AV1_OPUS).unwrap();
    let tracks = source.tracks().to_vec();
    let sent = packets(&mut source);
    let mut second = Mp4Demuxer::new(H264_AAC).unwrap();
    let files = [write(&tracks, &sent), {
        let tracks = second.tracks().to_vec();
        write(&tracks, &packets(&mut second))
    }];
    let mut seed = 7u64;
    let mut random = |below: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % below
    };
    for round in 0..600 {
        let mut bytes = files[round % 2].clone();
        // Mostly at the front, where the setup records are.
        let reach = if round % 3 == 0 { bytes.len() } else { 900 };
        for _ in 0..=random(6) {
            let at = random(reach);
            bytes[at] = random(256) as u8;
        }
        if round % 5 == 0 {
            bytes.truncate(random(reach));
        }
        let Ok(mut demuxer) = FlvDemuxer::new(&bytes) else { continue };
        for track in demuxer.tracks().to_vec() {
            demuxer.audible(track.id);
        }
        while let Ok(Some(_)) = demuxer.read_packet() {}
    }
}
