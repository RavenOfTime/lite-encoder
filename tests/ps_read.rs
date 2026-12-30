//! Reading MPEG programme streams and bare MPEG video: files that ffmpeg wrote,
//! sound as DVDs have it, and all that can be wrong with a recording.

use std::io::Cursor;
use std::time::Duration;

use lite_encoder::audio::format::SampleFormat;
use lite_encoder::demux::{Demuxer, MpegVideoDemuxer, Pipe, PsDemuxer, SkippedKind};
use lite_encoder::media::{Carried, Codec, Packet, TrackKind};
use lite_encoder::probe::{probe, Container};

const DVD: &[u8] = include_bytes!("fixtures/mpeg2-ps.vob");
const MPEG1: &[u8] = include_bytes!("fixtures/mpeg1-ps.mpg");
const BARE: &[u8] = include_bytes!("fixtures/mpeg2-tv.m2v");
/// The size of a pack in both files.
const PACK: usize = 2048;

fn is_same(a: &Packet, b: &Packet) -> bool {
    (a.track, a.pts, a.keyframe, &a.data) == (b.track, b.pts, b.keyframe, &b.data)
}

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

/// The times of a track in ticks, and which of its packets are keys.
fn times(packets: &[Packet], track: u32) -> (Vec<u128>, Vec<usize>) {
    let own: Vec<&Packet> = packets.iter().filter(|packet| packet.track.0 == track).collect();
    let ticks = own.iter().map(|packet| (packet.pts.as_nanos() * 9 + 50_000) / 100_000);
    (ticks.collect(), (0..own.len()).filter(|&i| own[i].keyframe).collect())
}

/// A pack without sound or pictures, with its clock at `ticks`.
fn pack(ticks: u64) -> Vec<u8> {
    let part = |shift: u32| (ticks >> shift) as u8;
    vec![
        0, 0, 1, 0xba,
        0x44 | (part(30) & 7) << 3 | (part(28) & 3),
        part(20),
        (part(15) & 0x1f) << 3 | 4 | (part(13) & 3),
        part(5),
        (part(0) & 0x1f) << 3 | 4,
        1, 0, 0, 3, 0xf8,
    ]
}

/// A packet of private stream 1 with a time.
fn private(ticks: u64, data: &[u8]) -> Vec<u8> {
    let part = |shift: u32| (ticks >> shift) as u8;
    let length = (8 + data.len()) as u16;
    let mut out = vec![0, 0, 1, 0xbd];
    out.extend(length.to_be_bytes());
    out.extend([0x81, 0x80, 5, 0x21 | (part(30) & 7) << 1, part(22), part(14) | 1, part(7), part(0) << 1 | 1]);
    out.extend_from_slice(data);
    out
}

#[test]
fn a_dvd_as_ffprobe_lists_it() {
    let mut demuxer = PsDemuxer::new(DVD).unwrap();
    let codecs: Vec<Codec> = demuxer.tracks().iter().map(|track| track.codec).collect();
    assert_eq!(codecs, [Codec::Mpeg2Video, Codec::Mp2, Codec::Ac3]);
    let TrackKind::Video { width, height, .. } = demuxer.tracks()[0].kind else { panic!() };
    assert_eq!((width, height), (64, 48));
    // 47698 ticks.
    assert_eq!(demuxer.start_time().as_micros(), 529_977);
    assert_eq!(demuxer.losses(), Default::default());
    let packets = packets(&mut demuxer);
    // Three of the times are not in the file.
    let pictures = [902, 11702, 4502, 8102, 22502, 15302, 18902, 33302, 26102, 29702];
    assert_eq!(times(&packets, 1), (pictures.to_vec(), vec![0, 4]));
    assert_eq!(times(&packets, 2).0, (0..17).map(|i| 2160 * i).collect::<Vec<_>>());
    assert_eq!(times(&packets, 3).0, (0..13).map(|i| 422 + 2880 * i).collect::<Vec<_>>());
    assert!(packets.iter().all(|packet| match packet.track.0 {
        1 => packet.data.starts_with(&[0, 0, 1]),
        2 => packet.data.len() == 192,
        _ => packet.data.len() == 256 && packet.data.starts_with(&[0x0b, 0x77]),
    }));
}

#[test]
fn an_mpeg_1_file_as_ffprobe_lists_it() {
    let mut demuxer = PsDemuxer::new(MPEG1).unwrap();
    let codecs: Vec<Codec> = demuxer.tracks().iter().map(|track| track.codec).collect();
    assert_eq!(codecs, [Codec::Mpeg1Video, Codec::Mp2]);
    let packets = packets(&mut demuxer);
    let pictures = [982, 8182, 4582, 15382, 11782, 22582, 18982, 26182];
    assert_eq!(times(&packets, 1), (pictures.to_vec(), vec![0, 3, 7]));
    assert_eq!(times(&packets, 2).0, (0..13).map(|i| 2351 * i).collect::<Vec<_>>());
}

#[test]
fn a_pipe_gives_the_same() {
    for file in [DVD, MPEG1] {
        let whole = packets(&mut PsDemuxer::new(file).unwrap());
        let pipe = Pipe::new(Cursor::new(file.to_vec()));
        pipe.start(1 << 20).unwrap();
        let mut demuxer = PsDemuxer::from_source(pipe.go_on()).unwrap();
        pipe.forget();
        let read = packets(&mut demuxer);
        assert_eq!(read.len(), whole.len());
        assert!(read.iter().zip(&whole).all(|(a, b)| is_same(a, b)));
    }
}

#[test]
fn containers_are_told_apart() {
    assert_eq!(probe(DVD, None).unwrap(), Container::MpegPs);
    assert_eq!(probe(MPEG1, None).unwrap(), Container::MpegPs);
    assert_eq!(probe(&MPEG1[12..], None).unwrap(), Container::MpegPs);
    assert_eq!(probe(BARE, None).unwrap(), Container::MpegVideo);
    let h264 = include_bytes!("fixtures/x264-352x288-cavlc.h264");
    assert_eq!(probe(h264, None).unwrap(), Container::AnnexB);
}

/// `DVD` with all of its times `seconds` later.
fn later(seconds: u64) -> Vec<u8> {
    let mut file = DVD.to_vec();
    let mut add = |at: usize| {
        let field: &mut [u8; 5] = (&mut file[at..at + 5]).try_into().unwrap();
        let [a, b, c, d, e] = field.map(u64::from);
        let ticks = (a >> 1 & 7) << 30 | b << 22 | (c >> 1) << 15 | d << 7 | e >> 1;
        let ticks = ticks + seconds * 90_000;
        let part = |shift: u32| (ticks >> shift) as u8;
        *field = [
            field[0] & 0xf1 | (part(30) & 7) << 1, part(22), part(14) | 1, part(7), part(0) << 1 | 1,
        ];
    };
    for at in 0..DVD.len() - 4 {
        let is_packet = DVD[at..].starts_with(&[0, 0, 1]) && matches!(DVD[at + 3], 0xbd | 0xc0 | 0xe0);
        if is_packet && DVD[at + 7] & 0x80 != 0 {
            add(at + 9);
            if DVD[at + 7] & 0x40 != 0 {
                add(at + 14);
            }
        }
    }
    file
}

#[test]
fn a_clock_that_starts_again_goes_on() {
    // As between the parts of a DVD.
    let once = packets(&mut PsDemuxer::new(DVD).unwrap());
    let twice = packets(&mut PsDemuxer::new(&[&later(20)[..], DVD].concat()).unwrap());
    assert_eq!(twice.len(), 2 * once.len());
    for track in 1..=3 {
        let (first, (all, _)) = (times(&once, track).0, times(&twice, track));
        let (a, b) = all.split_at(first.len());
        assert_eq!(a, first);
        assert!(b.iter().min() > a.iter().max(), "track {track}");
        let steps = |times: &[u128]| -> Vec<u128> {
            times.iter().map(|time| time + 90_000 - times[0]).collect()
        };
        assert_eq!(steps(b), steps(a), "track {track}");
    }
}

#[test]
fn a_lost_pack_costs_what_was_in_it() {
    let whole = packets(&mut PsDemuxer::new(DVD).unwrap());
    // Somewhere in the middle, not at the edges of packs.
    let cut = [&DVD[..2 * PACK + 700], &DVD[3 * PACK + 900..]].concat();
    let mut demuxer = PsDemuxer::new(&cut).unwrap();
    assert_eq!(demuxer.tracks().len(), 3);
    let left = packets(&mut demuxer);
    assert!(left.len() < whole.len() && left.len() > whole.len() / 2);
    // What is left has the times it had, and only the frame at the cut can have
    // bytes of another one in it.
    let sound: Vec<&Packet> = left.iter().filter(|packet| packet.track.0 != 1).collect();
    let is_at_its_time = |packet: &Packet| {
        whole.iter().any(|other| (other.track, other.pts) == (packet.track, packet.pts))
    };
    assert!(sound.iter().all(|packet| is_at_its_time(packet)));
    let is_known = |packet: &Packet| whole.iter().any(|other| is_same(other, packet));
    assert!(sound.iter().filter(|packet| !is_known(packet)).count() <= 1);
    // One can start anywhere.
    for start in [1, 5, 700, PACK + 1, 3 * PACK + 77] {
        let left = packets(&mut PsDemuxer::new(&DVD[start..]).unwrap());
        assert!(!left.is_empty() && left.len() <= whole.len(), "{start}");
    }
}

#[test]
fn plain_samples_of_dvds() {
    // Two channels of 16 bits. The first frame starts behind four bytes of the
    // one before it.
    let header = |shape: u8, first: u8| [0xa0, 1, 0, first, 0, shape, 0x80];
    let mut file = pack(90_000);
    file.extend(private(90_000, &[&header(0x01, 4 + 4)[..], &[1, 2, 3, 4, 5, 6, 7, 8, 9]].concat()));
    file.extend(private(90_000 + 2, &[&header(0x01, 4 + 3)[..], &[10, 11, 12]].concat()));
    let mut demuxer = PsDemuxer::new(&file).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Pcm(SampleFormat::S16));
    let kind = &demuxer.tracks()[0].kind;
    assert!(matches!(kind, TrackKind::Audio { sample_rate: 48_000, channels: 2 }));
    let read = packets(&mut demuxer);
    assert_eq!(read[0].data[..], [2, 1, 4, 3, 6, 5, 8, 7]);
    // What went on in the second packet is whole again.
    assert_eq!(read[1].data[..], [10, 9, 12, 11]);

    // Mono with 24 and with 20 bits: two samples, their low bits behind.
    for (shape, data, expected) in [
        (0x80, &[1, 2, 3, 4, 5, 6][..], [5, 2, 1, 6, 4, 3]),
        (0x40, &[1, 2, 3, 4, 0x56], [0x50, 2, 1, 0x60, 4, 3]),
    ] {
        let file = [pack(0), private(0, &[&header(shape, 4)[..], data].concat())].concat();
        let mut demuxer = PsDemuxer::new(&file).unwrap();
        assert_eq!(demuxer.tracks()[0].codec, Codec::Pcm(SampleFormat::S24));
        assert_eq!(packets(&mut demuxer)[0].data[..], expected);
    }
}

#[test]
fn dts_is_carried_and_subtitles_are_listed() {
    // Two frames of 1024 bytes, cut where it comes.
    let mut frame = vec![0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c, 0x3f, 0xf2, 0x75, 0xe0, 0x04];
    frame.resize(1024, 0x55);
    let sound = [&frame[..], &frame].concat();
    let mut file = pack(0);
    file.extend(private(0, &[&[0x88, 1, 0, 1], &sound[..1500]].concat()));
    file.extend(private(960, &[0x20, 1, 2, 3]));
    file.extend(private(960, &[&[0x88, 0, 0, 0], &sound[1500..]].concat()));
    let mut demuxer = PsDemuxer::new(&file).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Carried(Carried::Dts));
    let skipped = demuxer.skipped();
    assert_eq!((skipped.len(), skipped[0].kind), (1, SkippedKind::Other));
    let packets = packets(&mut demuxer);
    assert!(packets.iter().all(|packet| packet.data[..] == frame[..]));
    let times: Vec<Duration> = packets.iter().map(|packet| packet.pts).collect();
    assert_eq!(times, [Duration::ZERO, Duration::from_nanos(10_666_667)]);
}

#[test]
fn bare_video_gets_its_times_from_the_order_of_showing() {
    let mut demuxer = MpegVideoDemuxer::new(BARE).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Mpeg2Video);
    let packets = packets(&mut demuxer);
    let order = [0, 3, 1, 2, 6, 4, 5, 9, 7, 8, 12, 10, 11, 13];
    assert_eq!(times(&packets, 1), (order.map(|place| place * 3600).to_vec(), vec![0, 7]));
    let all: Vec<u8> = packets.iter().flat_map(|packet| packet.data.to_vec()).collect();
    assert_eq!(all, BARE);
    assert!(MpegVideoDemuxer::new(&[0; 100]).is_err());
}

#[test]
fn damage_does_no_harm() {
    let mut state = 1u32;
    let mut random = move |below: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize % below
    };
    for file in [DVD, MPEG1] {
        for round in 0..300 {
            let mut damaged = file.to_vec();
            for _ in 0..1 + round % 6 {
                let at = random(damaged.len());
                if round % 2 == 0 {
                    damaged[at] = random(256) as u8;
                } else {
                    let end = (at + random(3000)).min(damaged.len() - 1);
                    damaged.drain(at.min(end)..end);
                }
            }
            if let Ok(mut demuxer) = PsDemuxer::new(&damaged) {
                assert!(packets(&mut demuxer).len() < 100);
            }
        }
    }
}
