//! Writing MPEG transport streams: what [`TsMuxer`] makes, seen by a reader
//! that shares nothing with it.

mod ts_tools;

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::demux::{AdtsDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::ts::TsMuxer;
use ts_tools::{nal_types, Pes, Stream};

const H264_AAC: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const H264_REORDERED: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
const H264_GROUPS: &[u8] = include_bytes!("fixtures/mp4-frag-h264-aac.mp4");
const H265_AAC: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const AAC_51: &[u8] = include_bytes!("fixtures/aac-51-48k.aac");
const MP3: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.mp3");
const MP3_LOW_RATE: &[u8] = include_bytes!("fixtures/mp3-mono-22k.mp3");
const OPUS: &[u8] = include_bytes!("fixtures/opus-hybrid-stereo.mka");

const H264: u8 = 0x1b;
const H265: u8 = 0x24;
const ADTS: u8 = 0x0f;

fn mp4(data: &[u8]) -> Box<dyn Demuxer> {
    Box::new(Mp4Demuxer::new(data).unwrap())
}

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

fn write(tracks: &[Track], packets: &[Packet]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut muxer = TsMuxer::new(&mut out, tracks.to_vec()).unwrap();
    for packet in packets {
        muxer.write_packet(packet).unwrap();
    }
    let size = muxer.finalize().unwrap();
    assert_eq!(size, out.len() as u64);
    out
}

/// Write what `demuxer` reads, and check what holds for every stream.
fn copy(mut demuxer: Box<dyn Demuxer>) -> (Vec<Packet>, Stream) {
    let tracks = demuxer.tracks().to_vec();
    let packets = packets(&mut *demuxer);
    let stream = Stream::parse(&write(&tracks, &packets));
    stream.assert_timing();
    assert_eq!(stream.streams.len(), tracks.len());
    (packets, stream)
}

fn of_track(packets: &[Packet], id: u32) -> Vec<&Packet> {
    packets.iter().filter(|packet| packet.track == TrackId(id)).collect()
}

fn ticks(time: Duration) -> i64 {
    ((time.as_nanos() * 9 + 50_000) / 100_000) as i64
}

/// The time of a packet with time 0 in what the muxer writes.
const ORIGIN: i64 = 126_000;

/// Every access unit of `units` is one packet, with a delimiter in front and
/// all parameter sets where decoding can start.
fn assert_pictures(packets: &[&Packet], units: &[Pes], is_h265: bool) {
    assert_eq!(packets.len(), units.len());
    let (delimiter, sets): (_, &[u8]) = if is_h265 { (35, &[32, 33, 34]) } else { (9, &[7, 8]) };
    for (packet, unit) in packets.iter().zip(units) {
        assert_eq!(unit.pts - ORIGIN, ticks(packet.pts));
        assert_eq!(unit.is_random_access, packet.keyframe);
        let types = nal_types(&unit.data, is_h265);
        assert_eq!(types[0], delimiter, "a delimiter comes first");
        assert_eq!(types.iter().filter(|&&kind| kind == delimiter).count(), 1, "only one");
        let found: Vec<u8> = types.iter().copied().filter(|kind| sets.contains(kind)).collect();
        assert_eq!(found, if packet.keyframe { sets } else { &[] });
        // What the packet's NAL units hold is at the end, unchanged.
        let last = usize::try_from(u32::from_be_bytes(packet.data[..4].try_into().unwrap()));
        let last = if packet.data.len() == 4 + last.unwrap() { &packet.data[4..] } else { &[] };
        assert!(unit.data.ends_with(last));
    }
}

#[test]
fn h264_and_aac() {
    let (packets, stream) = copy(mp4(H264_AAC));
    let video = stream.of_type(H264);
    assert_pictures(&of_track(&packets, 1), &video.units, false);
    assert!(video.units.iter().all(|unit| unit.has_length));
    assert_adts(&of_track(&packets, 2), &stream.of_type(ADTS).units);
}

#[test]
fn several_groups_of_pictures() {
    let (packets, stream) = copy(mp4(H264_GROUPS));
    let pictures = of_track(&packets, 1);
    assert!(pictures.iter().filter(|packet| packet.keyframe).count() >= 2);
    assert_pictures(&pictures, &stream.of_type(H264).units, false);
}

#[test]
fn reordered_pictures() {
    let (packets, stream) = copy(mp4(H264_REORDERED));
    let units = &stream.of_type(H264).units;
    assert_pictures(&of_track(&packets, 1), units, false);
    assert!(units.iter().any(|unit| unit.dts < unit.pts));
    // Decode times are as far apart as the pictures are when shown.
    assert!(units.windows(2).all(|pair| pair[1].dts - pair[0].dts == 3000));
}

#[test]
fn h265_and_aac() {
    let (packets, stream) = copy(mp4(H265_AAC));
    assert_pictures(&of_track(&packets, 1), &stream.of_type(H265).units, true);
    assert_adts(&of_track(&packets, 2), &stream.of_type(ADTS).units);
}

/// The units hold the packets behind ADTS headers whose lengths lead from one
/// to the next, and no more than 200 ms each.
fn assert_adts(packets: &[&Packet], units: &[Pes]) {
    let mut packets = packets.iter();
    for unit in units {
        let mut data = &unit.data[..];
        let mut is_first = true;
        let mut last_pts = Duration::ZERO;
        let mut first_pts = Duration::ZERO;
        while !data.is_empty() {
            assert_eq!(data[..2], [0xff, 0xf1], "ADTS, MPEG-4, no CRC");
            let length =
                usize::from(data[3] & 3) << 11 | usize::from(data[4]) << 3 | usize::from(data[5] >> 5);
            let packet = packets.next().unwrap();
            assert_eq!(data[7..length], packet.data[..]);
            if std::mem::take(&mut is_first) {
                assert!((unit.pts - ORIGIN - ticks(packet.pts)).abs() <= 1);
                first_pts = packet.pts;
            }
            last_pts = packet.pts;
            data = &data[length..];
        }
        assert!(last_pts - first_pts < Duration::from_millis(200));
    }
    assert!(packets.next().is_none());
}

#[test]
fn sound_alone_carries_the_clock() {
    let (packets, stream) = copy(Box::new(AdtsDemuxer::new(AAC_51).unwrap()));
    let packets: Vec<&Packet> = packets.iter().collect();
    assert_adts(&packets, &stream.of_type(ADTS).units);
    assert!(stream.clocks.len() >= stream.of_type(ADTS).units.len());

    for (data, stream_type) in [(MP3, 3), (MP3_LOW_RATE, 4)] {
        let (packets, stream) = copy(Box::new(MpegAudioDemuxer::new(data).unwrap()));
        let written = stream.of_type(stream_type).units.iter().flat_map(|unit| &unit.data);
        assert!(written.eq(packets.iter().flat_map(|packet| &packet.data)));
    }
}

#[test]
fn opus_with_its_trims() {
    let mut demuxer = MkvDemuxer::new(OPUS).unwrap();
    let tracks = demuxer.tracks().to_vec();
    let packets = packets(&mut demuxer);
    let mut out = Vec::new();
    let mut muxer = TsMuxer::new(&mut out, tracks).unwrap();
    let (last, others) = packets.split_last().unwrap();
    for packet in others {
        muxer.write_packet(packet).unwrap();
    }
    muxer.write_last_packet(last, 100).unwrap();
    muxer.finalize().unwrap();
    let stream = Stream::parse(&out);
    stream.assert_timing();
    let opus = stream.of_type(6);
    assert_eq!(opus.descriptors, [5, 4, b'O', b'p', b'u', b's', 0x7f, 2, 0x80, 2]);

    let written: Vec<u8> = opus.units.iter().flat_map(|unit| unit.data.clone()).collect();
    let mut data = &written[..];
    for (i, packet) in packets.iter().enumerate() {
        // 0x7fe, then whether samples are to be dropped at the start and end.
        let (starts, ends) = (i == 0, i + 1 == packets.len());
        assert_eq!(data[..2], [0x7f, 0xe0 | u8::from(starts) << 4 | u8::from(ends) << 3]);
        let mut at = 2;
        let mut size = 0;
        while data[at] == 255 {
            size += 255;
            at += 1;
        }
        size += usize::from(data[at]);
        at += 1;
        for trim in [(starts, 312u16), (ends, 100)].iter().filter(|trim| trim.0) {
            assert_eq!(data[at..at + 2], trim.1.to_be_bytes());
            at += 2;
        }
        assert_eq!(data[at..at + size], packet.data[..], "packet {i}");
        data = &data[at + size..];
    }
    assert!(data.is_empty());
}

fn video(extra_data: Vec<u8>) -> Track {
    Track {
        id: TrackId(7),
        codec: Codec::H264,
        kind: TrackKind::Video {
            width: 16,
            height: 16,
            display: Default::default(),
        },
        extra_data,
    }
}

fn sound(id: u32) -> Track {
    Track {
        id: TrackId(id),
        codec: Codec::Mp2,
        kind: TrackKind::Audio {
            sample_rate: 48_000,
            channels: 2,
        },
        extra_data: Vec::new(),
    }
}

const SETS: [u8; 14] = [0, 0, 0, 1, 0x67, 66, 0, 30, 0x80, 0, 0, 1, 0x68, 0x80];

/// A packet with one NAL unit of `size` bytes, which no decoder would like.
fn picture(millis: u64, keyframe: bool, size: usize) -> Packet {
    let mut data = vec![0, 0, 0, 1, if keyframe { 0x65 } else { 0x41 }];
    data.resize(4 + size, 0x88);
    Packet {
        track: TrackId(7),
        pts: Duration::from_millis(millis),
        keyframe,
        data: data.into(),
    }
}

/// An MPEG-1 Layer II frame of 24 ms.
fn frame(track: u32, millis: u64) -> Packet {
    let mut data = vec![0xff, 0xfd, 0x14, 0];
    data.resize(96, 0x55);
    Packet {
        track: TrackId(track),
        pts: Duration::from_millis(millis),
        keyframe: true,
        data: data.into(),
    }
}

#[test]
fn a_pes_packet_of_65_536_bytes_leaves_its_length_open() {
    // 13 bytes of header behind the length, and 6 for the delimiter. The
    // second picture's PES packet states 65,535, the third would be one more.
    let tracks = [video(SETS.to_vec())];
    let fits = 65_535 - 8 - 6 - 4;
    let pictures = [picture(0, true, 9), picture(40, false, fits), picture(80, false, fits + 1)];
    let stream = Stream::parse(&write(&tracks, &pictures));
    stream.assert_timing();
    let units = &stream.of_type(H264).units;
    let lengths: Vec<bool> = units.iter().map(|unit| unit.has_length).collect();
    assert_eq!(lengths, [true, true, false]);
    for (unit, picture) in units.iter().zip(&pictures) {
        assert!(unit.data.ends_with(&picture.data));
    }
}

#[test]
fn what_a_packet_has_already_is_not_added_again() {
    let mut data = vec![0, 0, 0, 1, 0x09, 0x10];
    data.extend_from_slice(&SETS);
    data.extend_from_slice(&[0, 0, 1, 0x65, 0x88]);
    let own = Packet {
        data: data.clone().into(),
        ..picture(0, true, 1)
    };
    let mut newer = SETS;
    newer[8] = 0x81;
    // The second key picture has a delimiter only, the third nothing.
    let mut second = vec![0, 0, 1, 0x09, 0x30, 0, 0, 1];
    second.extend_from_slice(&newer[4..9]);
    second.extend_from_slice(&[0, 0, 1, 0x65, 0x88]);
    let second = Packet {
        data: second.into(),
        ..picture(40, true, 1)
    };
    let stream = Stream::parse(&write(&[video(vec![])], &[own, second, picture(80, true, 1)]));
    let units = &stream.of_type(H264).units;
    for unit in units {
        assert_eq!(nal_types(&unit.data, false), [9, 7, 8, 5]);
    }
    assert_eq!(units[0].data[5], 0x10, "its own delimiter");
    assert_eq!(units[1].data[5], 0x30, "its own delimiter");
    assert!(units[2].data.windows(5).any(|sps| *sps == newer[4..9]), "the newer set");
    // Without any sets a decoder can't start.
    let mut muxer = TsMuxer::new(Vec::new(), vec![video(vec![])]).unwrap();
    muxer.write_packet(&picture(0, true, 5)).unwrap();
    assert!(muxer.finalize().unwrap_err().to_string().contains("no parameter sets"));
}

#[test]
fn slow_pictures_get_a_clock_between_them() {
    let pictures: Vec<Packet> = (0..5).map(|i| picture(i * 10_000, i == 0, 300)).collect();
    let stream = Stream::parse(&write(&[video(SETS.to_vec())], &pictures));
    stream.assert_timing();
    assert!(stream.clocks.len() >= 400 && stream.clocks.iter().all(|clock| !clock.1));
}

#[test]
fn a_very_long_gap_is_marked_instead_of_filled() {
    let pictures = [picture(0, true, 9), picture(40, false, 9), picture(3_600_000, true, 9)];
    let out = write(&[video(SETS.to_vec())], &pictures);
    let stream = Stream::parse(&out);
    stream.assert_timing();
    assert_eq!(stream.clocks.iter().filter(|clock| clock.1).count(), 1);
    assert!(out.len() < 100 * 188);
}

#[test]
fn times_past_33_bits_start_again() {
    // 95443.7 seconds are 2^33 ticks.
    let pictures: Vec<Packet> =
        (0..40).map(|i| picture(95_441_900 + i * 40, i == 0, 50)).collect();
    let stream = Stream::parse(&write(&[video(SETS.to_vec())], &pictures));
    let units = &stream.of_type(H264).units;
    for (i, unit) in units.iter().enumerate() {
        assert_eq!(unit.pts, (ORIGIN + (95_441_900 + i as i64 * 40) * 90) % (1 << 33));
    }
    assert!(units[0].pts > units[39].pts);
    assert!(stream.clocks.windows(2).any(|pair| pair[0].0 > pair[1].0));
}

#[test]
fn pictures_with_a_long_delay_are_decoded_after_time_zero() {
    // One picture a second, each second one shown after the next.
    let times = [0, 2, 1, 4, 3, 6, 5];
    let pictures: Vec<Packet> =
        times.iter().map(|&i| picture(i * 3000, i == 0, 50)).collect();
    let stream = Stream::parse(&write(&[video(SETS.to_vec())], &pictures));
    stream.assert_timing();
    let units = &stream.of_type(H264).units;
    assert_eq!((units[0].pts - ORIGIN) % 90_000, 0, "moved by whole seconds");
    assert!(units.windows(2).all(|pair| pair[1].dts - pair[0].dts == 270_000));
}

#[test]
fn several_tracks_of_sound() {
    let mut tracks = vec![sound(1), sound(2), video(SETS.to_vec())];
    tracks[1].codec = Codec::Mp3;
    let mut packets = Vec::new();
    for i in 0..100 {
        packets.extend([frame(1, i * 24), frame(2, i * 24), picture(i * 24, i % 25 == 0, 80)]);
    }
    let stream = Stream::parse(&write(&tracks, &packets));
    stream.assert_timing();
    let pids: Vec<u16> = stream.streams.keys().copied().collect();
    assert_eq!(pids, [0x100, 0x101, 0x102]);
    assert_eq!(stream.pcr_pid, 0x102, "the picture's");
    for pid in [0x100, 0x101] {
        let units = &stream.streams[&pid].units;
        assert_eq!(units.iter().map(|unit| unit.data.len()).sum::<usize>(), 9600);
        assert!(units.iter().all(|unit| unit.data.len() <= 8 * 96), "200 ms at most");
        assert!(units.len() <= 13, "and nearly that much");
    }
}

/// Counts what was written so far.
#[derive(Clone, Default)]
struct Pipe(Rc<RefCell<Vec<u8>>>);

impl Write for Pipe {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn the_stream_is_written_as_it_comes() {
    let pipe = Pipe::default();
    let mut muxer = TsMuxer::new(pipe.clone(), vec![video(SETS.to_vec()), sound(1)]).unwrap();
    for i in 0..500 {
        muxer.write_packet(&picture(i * 24, i % 50 == 0, 1000)).unwrap();
        muxer.write_packet(&frame(1, i * 24)).unwrap();
        let written = Stream::parse(&pipe.0.borrow());
        let count = written.streams.get(&0x100).map_or(0, |video| video.units.len());
        assert!(count + 18 >= i as usize, "{count} of {i} pictures");
    }
    let before = pipe.0.borrow().len();
    muxer.finalize().unwrap();
    assert!(pipe.0.borrow().len() > before);
}

#[test]
fn what_does_not_fit_is_refused() {
    let refusal = |tracks: Vec<Track>| match TsMuxer::new(Vec::new(), tracks) {
        Ok(_) => panic!("was taken"),
        Err(error) => error.to_string(),
    };
    assert!(refusal(vec![]).contains("at least one track"));
    let mut track = video(vec![]);
    track.codec = Codec::Av1;
    assert!(refusal(vec![track]).contains("cannot hold av1"));
    // AAC that says in its setup data which speakers its channels are for, which an ADTS
    // header can't.
    let mut track = sound(1);
    track.codec = Codec::Aac;
    track.extra_data = vec![0x12, 0x00, 0x05, 0x08, 0x48, 0x00];
    refusal(vec![track]);

    let mut muxer = TsMuxer::new(Vec::new(), vec![sound(1)]).unwrap();
    let error = muxer.write_packet(&picture(0, true, 9)).unwrap_err();
    assert!(error.to_string().contains("unknown track"));
    let broken = Packet {
        data: Bytes::from_static(b"not a frame"),
        ..frame(1, 0)
    };
    assert!(muxer.write_packet(&broken).unwrap_err().to_string().contains("not a frame"));

    let mut adts = AdtsDemuxer::new(AAC_51).unwrap();
    let mut muxer = TsMuxer::new(Vec::new(), adts.tracks().to_vec()).unwrap();
    let mut packet = adts.read_packet().unwrap().unwrap();
    packet.data = vec![0x21; 8192 - 7].into();
    assert!(muxer.write_packet(&packet).unwrap_err().to_string().contains("too large"));
}
