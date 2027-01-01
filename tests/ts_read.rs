//! Reading MPEG transport streams: files that ffmpeg wrote, those of this
//! crate, and all that can be wrong with a recording.

mod ts_tools;

use std::time::Duration;

use bytes::Bytes;
use lite_encoder::codec::h264::annexb::access_units;
use lite_encoder::codec::h265::annexb as hevc_annexb;
use lite_encoder::demux::ts::Losses;
use lite_encoder::demux::{
    AdtsDemuxer, Audible, Demuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer, SkippedKind, TsDemuxer,
};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::ts::TsMuxer;
use ts_tools::{pes_bytes, Builder, PACKET};

const FFMPEG_H264_AAC: &[u8] = include_bytes!("fixtures/ts-h264-aac-wrap.ts");
const FFMPEG_H265_MP2: &[u8] = include_bytes!("fixtures/ts-h265-mp2.m2ts");
const FFMPEG_OPUS: &[u8] = include_bytes!("fixtures/ts-opus.ts");

const H264_AAC: &[u8] = include_bytes!("fixtures/mp4-frag-h264-aac.mp4");
const H265_AAC: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const H265_LEADING: &[u8] = include_bytes!("fixtures/x265-hevc-cra-rasl-176x144.hevc");
const H264_CAMERA: &[u8] = include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264");
const AAC: &[u8] = include_bytes!("fixtures/aac-stereo-48k.aac");
const MP2: &[u8] = include_bytes!("fixtures/mp2-stereo-48k.mp2");
const MP3: &[u8] = include_bytes!("fixtures/mp3-mono-22k.mp3");
const OPUS: &[u8] = include_bytes!("fixtures/opus-hybrid-stereo.mka");

const VIDEO: u16 = 0x100;
const SOUND: u16 = 0x101;
const FRAME: i64 = 3600;
const NOTHING_LOST: Losses = Losses {
    packets: 0,
    bytes: 0,
    pictures: 0,
    sound_frames: 0,
};

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

fn read(data: &[u8]) -> (TsDemuxer, Vec<Packet>) {
    let mut demuxer = TsDemuxer::new(data).unwrap();
    let packets = packets(&mut demuxer);
    (demuxer, packets)
}

fn of_track(packets: &[Packet], id: u32) -> Vec<Packet> {
    packets.iter().filter(|packet| packet.track == TrackId(id)).cloned().collect()
}

fn ticks(time: Duration) -> i64 {
    ((time.as_nanos() * 9 + 50_000) / 100_000) as i64
}

fn times(packets: &[Packet]) -> Vec<i64> {
    packets.iter().map(|packet| ticks(packet.pts)).collect()
}

fn refusal(data: &[u8]) -> String {
    match TsDemuxer::new(data) {
        Ok(_) => panic!("was read"),
        Err(error) => error.to_string(),
    }
}

fn write(tracks: &[Track], packets: &[Packet]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut muxer = TsMuxer::new(&mut out, tracks.to_vec()).unwrap();
    for packet in packets {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap();
    out
}

/// The CRC-32 of zip, as ffprobe prints it.
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| crc >> 1 ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 })
    })
}

/// Every packet of a file is one that ffprobe lists: stream, time in ticks,
/// size, flags and CRC.
fn assert_like_ffprobe(data: &[u8], list: &str, codecs: &[Codec]) {
    let (demuxer, packets) = read(data);
    let found: Vec<Codec> = demuxer.tracks().iter().map(|track| track.codec).collect();
    assert_eq!(found, codecs);
    assert_eq!(demuxer.losses(), NOTHING_LOST);
    let lines: Vec<Vec<&str>> = list.lines().map(|line| line.split(',').collect()).collect();
    let time = |line: &Vec<&str>| line[1].parse::<i64>().unwrap();
    let start = lines.iter().map(time).min().unwrap();
    // ffprobe's times are negative before the 33-bit clock starts again.
    assert_eq!(ticks(demuxer.start_time()), start & ((1 << 33) - 1));
    assert_eq!(packets.len(), lines.len());
    for (i, track) in demuxer.tracks().iter().enumerate() {
        let lines = lines.iter().filter(|line| line[0].parse() == Ok(i));
        let packets = packets.iter().filter(|packet| packet.track == track.id);
        for (line, packet) in lines.zip(packets) {
            assert!((ticks(packet.pts) - (time(line) - start)).abs() <= 1, "{line:?}");
            assert_eq!(packet.keyframe, line[3].starts_with('K'), "{line:?}");
            if track.codec == Codec::Aac {
                // With its ADTS header, which is no part of our packets.
                assert_eq!(line[2].parse(), Ok(packet.data.len() + 7));
            } else {
                assert_eq!(line[2].parse(), Ok(packet.data.len()), "{line:?}");
                assert_eq!(line[4], format!("CRC32:{:08x}", crc32(&packet.data)));
            }
        }
    }
}

#[test]
fn streams_that_ffmpeg_wrote() {
    assert_like_ffprobe(
        FFMPEG_H264_AAC,
        include_str!("fixtures/ts-h264-aac-wrap.csv"),
        &[Codec::H264, Codec::Aac],
    );
    assert_like_ffprobe(
        FFMPEG_H265_MP2,
        include_str!("fixtures/ts-h265-mp2.csv"),
        &[Codec::H265, Codec::Mp2],
    );
    assert_like_ffprobe(FFMPEG_OPUS, include_str!("fixtures/ts-opus.csv"), &[Codec::Opus]);
}

/// The packets are the same, and their times are, all moved by the same, to
/// the tick.
fn assert_same(packets: &[Packet], expected: &[Packet]) {
    assert_same_within(1, packets, expected);
}

fn assert_same_within(tolerance: i64, packets: &[Packet], expected: &[Packet]) {
    assert_eq!(packets.len(), expected.len());
    let start = |packets: &[Packet]| times(packets).into_iter().min().unwrap();
    let (a, b) = (start(packets), start(expected));
    for (packet, other) in packets.iter().zip(expected) {
        assert_eq!(packet.data, other.data);
        assert_eq!(packet.keyframe, other.keyframe);
        let difference = ticks(packet.pts) - a - (ticks(other.pts) - b);
        assert!(difference.abs() <= tolerance, "{difference} ticks");
    }
}

#[test]
fn sound_comes_back_as_it_was() {
    let sources: [Box<dyn Demuxer>; 4] = [
        Box::new(AdtsDemuxer::new(AAC).unwrap()),
        Box::new(MpegAudioDemuxer::new(MP2).unwrap()),
        Box::new(MpegAudioDemuxer::new(MP3).unwrap()),
        Box::new(MkvDemuxer::new(OPUS).unwrap()),
    ];
    for mut source in sources {
        let track = source.tracks()[0].clone();
        let expected = packets(&mut *source);
        let (demuxer, packets) = read(&write(std::slice::from_ref(&track), &expected));
        // Matroska's times are whole milliseconds, which the writer mends.
        let tolerance = if track.codec == Codec::Opus { 90 } else { 1 };
        assert_same_within(tolerance, &packets, &expected);
        let back = &demuxer.tracks()[0];
        assert_eq!((back.codec, &back.extra_data), (track.codec, &track.extra_data));
        assert!(matches!((&back.kind, &track.kind),
            (TrackKind::Audio { sample_rate: a, channels: c },
             TrackKind::Audio { sample_rate: b, channels: d }) if a == b && c == d));
        assert_eq!(demuxer.losses(), NOTHING_LOST);
        assert_eq!(demuxer.start_time(), Duration::from_millis(1400));
    }
}

#[test]
fn pictures_come_back_as_they_were() {
    for data in [H264_AAC, H265_AAC] {
        let mut source = Mp4Demuxer::new(data).unwrap();
        let tracks = source.tracks().to_vec();
        let first = write(&tracks, &packets(&mut source));
        // Written again, a stream is the same to the byte: what the writer
        // adds is there already.
        let (demuxer, packets) = read(&first);
        assert_eq!(demuxer.losses(), NOTHING_LOST);
        assert_eq!(demuxer.tracks().len(), 2);
        let (_, again) = read(&write(demuxer.tracks(), &packets));
        assert_same(&of_track(&again, 1), &of_track(&packets, 1));
        assert_same(&of_track(&again, 2), &of_track(&packets, 2));
    }
}

#[test]
fn opus_trims_say_what_is_heard() {
    let mut source = MkvDemuxer::new(OPUS).unwrap();
    let tracks = source.tracks().to_vec();
    let packets = packets(&mut source);
    let mut out = Vec::new();
    let mut muxer = TsMuxer::new(&mut out, tracks).unwrap();
    let (last, others) = packets.split_last().unwrap();
    for packet in others {
        muxer.write_packet(packet).unwrap();
    }
    muxer.write_last_packet(last, 480).unwrap();
    muxer.finalize().unwrap();
    let (demuxer, back) = read(&out);
    let end = back.last().unwrap().pts + Duration::from_millis(20);
    let audible = demuxer.audible(demuxer.tracks()[0].id);
    assert_eq!(audible.from, Duration::from_micros(6500), "312 samples");
    assert_eq!(audible.to, Some(end - Duration::from_millis(10)));
    let plain = write(source.tracks(), &packets);
    assert_eq!(TsDemuxer::new(&plain).unwrap().audible(TrackId(1)).to, None);
}

/// A recording with a picture every 40 ms, a key picture every ten, and MP2
/// sound, in transport packets that can be taken apart.
fn recording() -> Vec<u8> {
    recording_of(|_| {})
}

/// A picture as Annex B, told from the others by what is in it.
fn picture(i: i64) -> Vec<u8> {
    let mut out = vec![0, 0, 0, 1, 9, 0xf0];
    if i % 10 == 0 {
        // Parameter sets of a real stream.
        out.extend(lite_encoder::codec::h264::annexb::parameter_sets(H264_CAMERA));
    }
    out.extend([0, 0, 0, 1, if i % 10 == 0 { 0x65 } else { 0x41 }, 0x88]);
    out.extend((0..700).map(|j| (i * 7 + j) as u8 | 1));
    out
}

fn sound_frame(i: i64) -> Vec<u8> {
    // MPEG-1 Layer II, 32 kbit/s at 48 kHz: 96 bytes for 24 ms.
    let mut out = vec![0xff, 0xfd, 0x14, 0xc0];
    out.resize(96, i as u8 & 0x7f);
    out
}

const PICTURES: i64 = 50;

fn recording_of(each: impl Fn(&mut Builder)) -> Vec<u8> {
    let mut ts = Builder::default();
    for i in 0..PICTURES {
        if i % 5 == 0 {
            ts.pat();
            ts.pmt(&[(0x1b, VIDEO, &[]), (3, SOUND, &[])]);
        }
        each(&mut ts);
        ts.clock(VIDEO, i * FRAME + 1_000_000, false);
        ts.pes(VIDEO, 0xe0, Some(i * FRAME + 1_045_000), &picture(i));
        if i % 3 == 0 {
            // Five frames of 24 ms for three pictures of 40 ms.
            let sound: Vec<u8> = (0..5).flat_map(|j| sound_frame(i / 3 * 5 + j)).collect();
            ts.pes(SOUND, 0xc0, Some(i * FRAME + 1_045_000), &sound);
        }
    }
    ts.out
}

fn pid(packet: &[u8]) -> u16 {
    u16::from(packet[1] & 0x1f) << 8 | u16::from(packet[2])
}

/// Which pictures and which sound frames are there, by their numbers.
fn numbers(packets: &[Packet]) -> (Vec<i64>, Vec<i64>) {
    let mut pictures = Vec::new();
    for packet in of_track(packets, 1) {
        let i = ticks(packet.pts) / FRAME;
        assert_eq!(packet.data[..], picture(i)[..], "picture {i}");
        assert_eq!(packet.keyframe, i % 10 == 0);
        pictures.push(i);
    }
    let mut frames = Vec::new();
    for packet in of_track(packets, 2) {
        let i = ticks(packet.pts) / 2160;
        assert_eq!(packet.data[..], sound_frame(i)[..], "frame {i}");
        frames.push(i);
    }
    (pictures, frames)
}

#[test]
fn a_whole_recording() {
    let (demuxer, packets) = read(&recording());
    assert_eq!(numbers(&packets), ((0..50).collect(), (0..85).collect()));
    assert_eq!(demuxer.losses(), NOTHING_LOST);
    assert_eq!(demuxer.start_time(), Duration::from_nanos(1_045_000 * 100_000 / 9));
    assert_eq!((demuxer.pid(TrackId(1)), demuxer.pid(TrackId(2))), (Some(VIDEO), Some(SOUND)));
    assert_eq!(demuxer.pid(TrackId(3)), None);
    assert_eq!(demuxer.audible(TrackId(2)), Audible::ALL);
}

#[test]
fn packets_with_arrival_times() {
    let mut out = Vec::new();
    for (i, packet) in recording().chunks(PACKET).enumerate() {
        out.extend((i as u32 * 0x4747).to_be_bytes());
        out.extend_from_slice(packet);
    }
    let (demuxer, packets) = read(&out);
    assert_eq!(numbers(&packets), ((0..50).collect(), (0..85).collect()));
    assert_eq!(demuxer.losses(), NOTHING_LOST);
}

#[test]
fn a_recording_that_starts_anywhere() {
    let data = recording();
    for start in (1..3000).step_by(37) {
        let (demuxer, packets) = read(&data[start..]);
        let pictures = of_track(&packets, 1);
        // Two tables and a clock come before the first one.
        let first = if start <= 3 * PACKET { 0 } else { 10 };
        assert_eq!(pictures.len() as i64, PICTURES - first, "from byte {start}");
        for (i, packet) in (first..).zip(&pictures) {
            assert_eq!(packet.data[..], picture(i)[..]);
        }
        let sound = of_track(&packets, 2);
        assert_eq!(sound[sound.len() - 1].data[..], sound_frame(84)[..]);
        // Time 0 is that of the first sound now.
        let start = i64::from(sound[0].data[50]) * 2160;
        assert_eq!(ticks(pictures[0].pts), first * FRAME - start);
        assert!(demuxer.losses().pictures <= 10);
    }
}

#[test]
fn a_missing_packet_costs_what_it_hits() {
    let data = recording();
    let count = data.len() / PACKET;
    for missing in (0..count).step_by(3) {
        let start = missing * PACKET;
        let lost = &data[start..start + PACKET];
        let mut rest = data.clone();
        rest.drain(start..start + PACKET);
        let (demuxer, packets) = read(&rest);
        let losses = demuxer.losses();
        let pid = pid(lost);
        let is_clock = lost[3] & 0x10 == 0;
        // The very first and last packets of a stream are not missed.
        let is_seen = |lost: u64| lost == 1 || missing < 12 || missing + 12 > count;
        if pid == VIDEO && !is_clock {
            assert!(is_seen(losses.packets), "packet {missing}");
            let pictures = of_track(&packets, 1);
            // One picture is hit, and those after it wait for the next key.
            let missing_pictures = PICTURES - pictures.len() as i64;
            // Nothing tells that the last packet of all is missing.
            let least = i64::from(missing + 12 < count);
            assert!((least..=11).contains(&missing_pictures), "{missing}: {missing_pictures}");
            if missing > 12 && missing + 12 < count {
                assert_eq!(losses.pictures, missing_pictures as u64, "packet {missing}");
                let numbers = numbers(&packets).0;
                let gap = (0..50).find(|i| !numbers.contains(i)).unwrap();
                assert!(numbers[gap as usize..].iter().all(|&i| i >= (gap / 10 + 1) * 10));
            }
            assert_eq!(of_track(&packets, 2).len(), 85);
        } else if pid == SOUND {
            assert_eq!(of_track(&packets, 1).len(), 50);
            let sound = numbers(&packets).1;
            // It hits three frames, or all five if it has the PES header.
            assert!((80..85).contains(&sound.len()), "packet {missing}: {}", sound.len());
            if sound[0] == 0 && sound[sound.len() - 1] == 84 {
                assert_eq!(losses.sound_frames, 85 - sound.len() as u64);
            }
            assert_eq!(losses.pictures, 0);
        } else {
            assert_eq!(numbers(&packets), ((0..50).collect(), (0..85).collect()));
            assert_eq!((losses.pictures, losses.sound_frames), (0, 0));
        }
    }
}

#[test]
fn packets_that_come_twice_and_packets_marked_damaged() {
    let data = recording();
    let twice: Vec<u8> = data.chunks(PACKET).flat_map(|packet| packet.repeat(2)).collect();
    let (demuxer, packets) = read(&twice);
    assert_eq!(numbers(&packets), ((0..50).collect(), (0..85).collect()));
    assert_eq!(demuxer.losses(), NOTHING_LOST);

    // The receiver marks one in the middle of picture 15.
    let mut marked = data.clone();
    let hit = nth_start(&data, VIDEO, 15) + PACKET;
    marked[hit + 1] |= 0x80;
    marked[hit + 60] ^= 0xff;
    let (demuxer, packets) = read(&marked);
    let expected: Vec<i64> = (0..15).chain(20..50).collect();
    assert_eq!(numbers(&packets).0, expected);
    assert_eq!(demuxer.losses().pictures, 5);
}

/// Where the nth PES packet on `pid` starts.
fn nth_start(data: &[u8], on: u16, n: usize) -> usize {
    let starts = (0..data.len()).step_by(PACKET);
    let mut starts = starts.filter(|&at| pid(&data[at..]) == on && data[at + 1] & 0x40 != 0);
    starts.nth(n).unwrap()
}

#[test]
fn other_programs_and_streams_are_left_alone() {
    let dts: &[u8] = &[0x7b, 1, 0];
    let mut ts = Builder::default();
    ts.table(0, 0, 1, &[0, 9, 0xe0, 0x90, 0, 1, 0xf0, 0]);
    ts.pmt(&[(2, 0x200, &[]), (6, 0x201, dts), (0x1b, VIDEO, &[]), (0x86, 0x202, &[])]);
    for i in 0..20 {
        ts.pes(VIDEO, 0xe0, Some(i * FRAME), &picture(i));
        ts.pes(0x200, 0xe1, Some(i * FRAME), &[0, 0, 1, 0xb3]);
        ts.pes(0x300, 0xe1, Some(i * FRAME), &picture(i));
    }
    let (demuxer, packets) = read(&ts.out);
    assert_eq!(packets.len(), 20);
    assert_eq!(demuxer.tracks()[0].id, TrackId(3), "its place in the table");
    let skipped: Vec<_> = demuxer
        .skipped()
        .iter()
        .map(|track| (track.id, track.kind, track.format.as_str()))
        .collect();
    let expected = [
        (1, SkippedKind::Video, "mpeg2video"),
        (2, SkippedKind::Audio, "dts without any frames"),
        (4, SkippedKind::Other, "scte-35"),
    ];
    assert_eq!(skipped, expected);

    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(2, 0x200, &[]), (0x0f, SOUND, &[]), (0x24, VIDEO, &[])]);
    ts.pes(0x200, 0xe1, Some(0), &[0, 0, 1, 0xb3]);
    ts.pes(SOUND, 0xc0, Some(0), &[7; 500]);
    let error = refusal(&ts.out);
    assert!(
        error.contains("mpeg2video video, aac without any frames audio, hevc without"),
        "{error}"
    );
    assert!(refusal(&[]).contains("no MPEG transport stream packets"));
    assert!(refusal(&[0x47; 100]).contains("no MPEG transport stream packets"));
    let mut ts = Builder::default();
    ts.pat();
    ts.pes(VIDEO, 0xe0, Some(0), &picture(0));
    assert!(refusal(&ts.out).contains("no program map table"));
}

#[test]
fn a_scrambled_stream_is_named() {
    let mut data = recording();
    for packet in data.chunks_mut(PACKET).filter(|packet| pid(packet) == VIDEO) {
        packet[3] |= 0x80;
    }
    let (demuxer, packets) = read(&data);
    assert_eq!(demuxer.skipped()[0].format, "scrambled h264");
    assert_eq!(packets.len(), 85);
}

#[test]
fn a_table_that_comes_late_or_changes() {
    // All of the first second is there although its tables only come behind.
    let mut ts = Builder::default();
    for i in 0..20 {
        if i == 15 {
            ts.pmt(&[(0x1b, VIDEO, &[])]);
            ts.pat();
        }
        // The sound is only listed from here on, but starts before.
        if i == 17 {
            ts.pmt(&[(0x1b, VIDEO, &[]), (3, SOUND, &[])]);
        }
        ts.pes(VIDEO, 0xe0, Some(i * FRAME), &picture(i));
        if i >= 10 {
            ts.pes(SOUND, 0xc0, Some(i * FRAME), &sound_frame(i));
        }
    }
    let (demuxer, packets) = read(&ts.out);
    assert_eq!(demuxer.tracks().len(), 2);
    assert_eq!((of_track(&packets, 1).len(), of_track(&packets, 2).len()), (20, 10));
}

#[test]
fn a_clock_that_starts_again_or_jumps() {
    let all: (Vec<i64>, Vec<i64>) = ((0..50).collect(), (0..85).collect());
    let moved = |jump: i64, is_marked: bool| {
        let mut ts = Builder::default();
        ts.pat();
        ts.pmt(&[(0x1b, VIDEO, &[]), (3, SOUND, &[])]);
        for i in 0..PICTURES {
            let time = (1 << 33) - 20 * FRAME + i * FRAME + if i >= 30 { jump } else { 0 };
            ts.clock(VIDEO, time - 45_000, is_marked && i == 30);
            ts.pes(VIDEO, 0xe0, Some(time), &picture(i));
            if i % 3 == 0 {
                let sound: Vec<u8> = (0..5).flat_map(|j| sound_frame(i / 3 * 5 + j)).collect();
                ts.pes(SOUND, 0xc0, Some(time), &sound);
            }
        }
        read(&ts.out).1
    };
    // The clock starts again at picture 20. Then nothing, or a jump.
    assert_eq!(numbers(&moved(0, false)), all);
    for jump in [12, -12, 3000, -40_000] {
        assert_eq!(numbers(&moved(jump * 90_000, false)), all, "{jump} s");
    }
    assert_eq!(numbers(&moved(3 * 90_000, true)), all);
    // Three seconds that aren't marked are a pause.
    let times = times(&of_track(&moved(3 * 90_000, false), 1));
    let expected: Vec<i64> = (0..30).chain(105..125).map(|i| i * FRAME).collect();
    assert_eq!(times, expected);
}

#[test]
fn several_pictures_in_a_pes_packet() {
    // Three pictures to a packet, in halves that fit nowhere: a packet starts
    // wherever the last one ended. Only the first picture that starts in a
    // packet has a time.
    let stream: Vec<u8> = (0..30).flat_map(picture).collect();
    let starts: Vec<usize> = (0..30).map(|i| (0..i).map(|j| picture(j).len()).sum()).collect();
    for size in [2500, 1999, 700, 311] {
        let mut ts = Builder::default();
        ts.pat();
        ts.pmt(&[(0x1b, VIDEO, &[])]);
        for (i, part) in stream.chunks(size).enumerate() {
            let range = i * size..i * size + part.len();
            let first = starts.iter().position(|start| range.contains(start));
            ts.pes(VIDEO, 0xe0, first.map(|first| first as i64 * FRAME), part);
        }
        let (demuxer, packets) = read(&ts.out);
        assert_eq!(numbers(&packets).0, (0..30).collect::<Vec<i64>>(), "{size} bytes");
        assert_eq!(demuxer.losses(), NOTHING_LOST);
    }
}

#[test]
fn pictures_without_times_are_put_in_order() {
    // Whole key-to-key groups of a real stream with B pictures in one PES
    // packet each, so that only the key pictures have times.
    let mut source = Mp4Demuxer::new(H265_AAC).unwrap();
    let tracks = source.tracks()[..1].to_vec();
    let expected = of_track(&packets(&mut source), 1);
    let (_, expected) = read(&write(&tracks, &expected));
    assert!(times(&expected).windows(2).any(|pair| pair[0] > pair[1]), "B pictures");
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x24, VIDEO, &[])]);
    let mut group: Vec<Packet> = Vec::new();
    let mut flush = |group: &mut Vec<Packet>, dts: i64| {
        if let Some(first) = group.first() {
            let data: Vec<u8> = group.iter().flat_map(|packet| packet.data.to_vec()).collect();
            let pes = pes_bytes(0xe0, Some(ticks(first.pts) + 9000), Some(dts * FRAME), &data);
            ts.packets(VIDEO, &pes, true);
        }
        group.clear();
    };
    let mut start = 0;
    for (i, packet) in (0..).zip(&expected) {
        if packet.keyframe {
            flush(&mut group, start);
            start = i;
        }
        group.push(packet.clone());
    }
    flush(&mut group, start);
    let (_, packets) = read(&ts.out);
    assert_same(&packets, &expected);
}

#[test]
fn sound_frames_over_packets_and_without_times() {
    let mut source = AdtsDemuxer::new(AAC).unwrap();
    let expected = packets(&mut source);
    let mut data = Vec::new();
    let mut adts = Vec::new();
    let mut muxer = lite_encoder::mux::AdtsMuxer::new(&mut adts, source.tracks().to_vec()).unwrap();
    for packet in &expected {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap();
    data.append(&mut adts);
    let ends: Vec<usize> = expected
        .iter()
        .scan(0, |at, packet| {
            *at += packet.data.len() + 7;
            Some(*at)
        })
        .collect();
    let starts = || std::iter::once(0).chain(ends.iter().copied());
    for size in [100, 317, 1000] {
        for timed in [1, 4] {
            let mut ts = Builder::default();
            ts.pat();
            ts.pmt(&[(0x0f, SOUND, &[])]);
            for (i, part) in data.chunks(size).enumerate() {
                let range = i * size..i * size + part.len();
                // Only some of them have a time, not even the first.
                let pts = starts()
                    .position(|start| range.contains(&start))
                    .filter(|_| i % timed == timed - 1)
                    .map(|frame| 90_000 + frame as i64 * 1920);
                ts.pes(SOUND, 0xc0, pts, part);
            }
            let (demuxer, packets) = read(&ts.out);
            assert_same(&packets, &expected);
            assert_eq!(demuxer.start_time(), Duration::from_secs(1));
            assert_eq!(demuxer.losses(), NOTHING_LOST);
        }
    }
}

#[test]
fn frames_behind_a_gap_are_timed_by_the_next_ones() {
    // 25 frames in two PES packets; one transport packet of the first is
    // lost, which hits two or three of its frames.
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(3, SOUND, &[])]);
    for part in 0..3 {
        let sound: Vec<u8> = (0..20).flat_map(|i| sound_frame(part * 20 + i)).collect();
        ts.pes(SOUND, 0xc0, Some(part * 20 * 2160), &sound);
    }
    let hit = nth_start(&ts.out, SOUND, 1) + 3 * PACKET;
    ts.out.drain(hit..hit + PACKET);
    let (demuxer, packets) = read(&ts.out);
    let mut frames = Vec::new();
    for packet in &packets {
        let i = ticks(packet.pts) / 2160;
        assert_eq!(packet.data[..], sound_frame(i)[..], "frame {i}");
        frames.push(i);
    }
    let missing: Vec<i64> = (0..60).filter(|i| !frames.contains(i)).collect();
    assert_eq!(missing, [25, 26, 27]);
    assert_eq!(demuxer.losses().sound_frames, 3);
}

#[test]
fn pictures_that_refer_to_missing_ones_are_left_out() {
    // Every key picture of this stream is open: a RASL picture follows it that
    // refers to pictures from before.
    let units = hevc_annexb::access_units(H265_LEADING);
    let refs: Vec<&[u8]> = units.iter().map(|unit| &unit[..]).collect();
    let order = hevc_annexb::presentation_order(&refs).unwrap();
    let order: Vec<usize> =
        order.iter().copied().chain(order.iter().map(|at| at + units.len())).collect();
    let units = [units.clone(), units].concat();
    let is_rasl = |unit: &[u8]| {
        let kinds = ts_tools::nal_types(unit, true);
        kinds.iter().any(|kind| matches!(kind, 8 | 9))
    };
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x24, VIDEO, &[])]);
    let mut key = None;
    for (i, unit) in units.iter().enumerate() {
        let pts = 90_000 + order[i] as i64 * FRAME;
        ts.packets(VIDEO, &pes_bytes(0xe0, Some(pts), Some(80_000 + i as i64 * FRAME), unit), true);
        if key.is_none() && i > 0 && units.get(i + 1).is_some_and(|next| is_rasl(next)) {
            key = Some(i);
        }
    }
    let key = key.expect("two key pictures");
    let leading = units[key..].iter().take_while(|unit| is_rasl(unit) || hevc_annexb::is_keyframe(unit));
    let leading = leading.count() - 1;
    assert!(leading > 0);
    let whole = read(&ts.out).1;
    assert_eq!(whole.len(), units.len());

    // Lose a piece of the picture in front of that key picture.
    let hit = nth_start(&ts.out, VIDEO, key - 1);
    ts.out.drain(hit..hit + PACKET);
    let (demuxer, packets) = read(&ts.out);
    let sizes = |packets: &[Packet]| packets.iter().map(|packet| packet.data.clone()).collect::<Vec<Bytes>>();
    let expected = [&whole[..key - 1], &whole[key..key + 1], &whole[key + 1 + leading..]].concat();
    assert_eq!(sizes(&packets), sizes(&expected));
    assert_eq!(demuxer.losses().pictures, 1 + leading as u64);
}

#[test]
fn a_stream_without_key_pictures_is_read_all_the_same() {
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x1b, VIDEO, &[])]);
    for i in 1..9 {
        let mut data = picture(i);
        if i == 1 {
            data = [lite_encoder::codec::h264::annexb::parameter_sets(H264_CAMERA), data].concat();
        }
        ts.pes(VIDEO, 0xe0, Some(i * FRAME), &data);
    }
    let (_, packets) = read(&ts.out);
    assert_eq!(packets.len(), 8);
    assert!(packets.iter().all(|packet| !packet.keyframe));

    // A recovery point is as good as a key picture (H.264, D.1.8).
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x1b, VIDEO, &[])]);
    let sets = lite_encoder::codec::h264::annexb::parameter_sets(H264_CAMERA);
    for i in 1..9 {
        let point: &[u8] = &[0, 0, 0, 1, 6, 5, 1, 0, 6, 1, 0xc4, 0x80];
        let data = if i == 4 { [&sets, point, &picture(i)[6..]].concat() } else { picture(i) };
        ts.pes(VIDEO, 0xe0, Some(i * FRAME), &data);
    }
    let (demuxer, packets) = read(&ts.out);
    assert_eq!(packets.len(), 5);
    assert!(packets[0].keyframe && !packets[1].keyframe);
    assert_eq!(demuxer.losses().pictures, 3);
}

#[test]
fn the_camera_stream_comes_back() {
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x1b, VIDEO, &[])]);
    let units = access_units(H264_CAMERA);
    for (i, unit) in (0..).zip(&units) {
        ts.pes(VIDEO, 0xe0, Some(i * FRAME), unit);
    }
    let (_, packets) = read(&ts.out);
    assert!(packets.iter().map(|packet| &packet.data[..]).eq(units));
}

#[test]
fn hostile_streams_end() {
    let data = recording();
    // Every packet a start, every byte a sync byte, tables that never end.
    let mut starts = data.clone();
    for packet in starts.chunks_mut(PACKET) {
        packet[1] |= 0x40;
    }
    let _ = TsDemuxer::new(&starts).map(|mut demuxer| packets(&mut demuxer));
    let _ = TsDemuxer::new(&[0x47; 100_000]);
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x1b, VIDEO, &[]), (0x0f, SOUND, &[])]);
    ts.pes(VIDEO, 0xe0, None, &[0, 0, 1].repeat(100_000));
    ts.pes(VIDEO, 0xe0, None, &[0; 300_000]);
    ts.pes(SOUND, 0xc0, None, &[0xff, 0xf1, 0x4c, 0x80, 0, 0xff].repeat(10_000));
    assert!(refusal(&ts.out).contains("no usable track"));
}
