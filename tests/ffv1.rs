//! FFV1: what ffmpeg made decodes to the samples it has itself, damaged slices
//! keep what was there before, and our own files have every sample of the source.
//!
//! The fixtures are described in `tests/fixtures/README.md`. The checksums are
//! those of `ffmpeg -i FILE -f framehash -hash crc32 -`, for the RGB file with 8
//! bits after `-pix_fmt gbrap`.

use std::io::Cursor;
use std::process::Command;
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::codec::ffv1::{
    AnyPicture, Colours, Config, Ffv1Encoder, Form, Frontend, Planar, Settings,
};
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::demux::{AviDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::filter::{Matrix, Range};
use lite_encoder::media::{
    Codec, Decoder, Display, Encoder, Frame, Packet, Track, TrackId, TrackKind,
};
use lite_encoder::mux::{AviMuxer, MkvMuxer, Mp4Muxer};

macro_rules! fixture {
    ($name:literal) => {
        ($name, include_bytes!(concat!("fixtures/ffv1-", $name, ".mkv")) as &[u8])
    };
}

type File = ((&'static str, &'static [u8]), u32, &'static [u32]);

/// Each file, how many bits its samples have, and the checksums of its pictures.
const FILES: [File; 12] = [
    (fixture!("v0-rice"), 8, &[0x9146f97c, 0x0f73be8d, 0x1caefcb5, 0x01849be8]),
    (fixture!("v1-range"), 10, &[0xc7acce90, 0x75e9452d, 0xdf8d1699, 0x1b068976]),
    (fixture!("v1-rice411"), 8, &[0xa1dce3d0, 0x7d0561bd, 0x2a3d8837, 0x2ea78333]),
    (fixture!("v3-bgra"), 8, &[0xe001e644, 0x41d46ee1, 0x5e43e543, 0xcc7fcd47]),
    (fixture!("v3-gbrap16"), 16, &[0x63109839, 0x6ee3dd3f]),
    (fixture!("v3-gbrp10"), 10, &[0x87c27cf7, 0x56f857e5, 0xd67ff341, 0xfff14be9]),
    (fixture!("v3-grey12"), 12, &[0xa26cd972, 0xf33e1c03, 0xd0efbbc4, 0xf07d6d98]),
    (fixture!("v3-range"), 8, &[0x9146f97c, 0x0f73be8d, 0x1caefcb5, 0x01849be8]),
    (fixture!("v3-rice"), 8, &[0xbbea60ba, 0x19df1183, 0x52ea8c76, 0x5e60feb5]),
    (fixture!("v3-states"), 8, &[0x9146f97c, 0x0f73be8d, 0x1caefcb5, 0x01849be8]),
    (fixture!("v3-usual"), 8, &[0xdd4f58fa, 0x3af525c9, 0x124a7359, 0xd1e2cbc4]),
    (fixture!("v3-yuv16"), 16, &[0x4b6e1ecb, 0x5620d46a, 0x4082bf79, 0x6445336b]),
];

const SIZE: (u32, u32) = (70, 46);

fn read(file: &[u8]) -> (Track, Vec<Packet>) {
    let mut demuxer = MkvDemuxer::new(file).unwrap();
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    let [track] = demuxer.tracks() else { panic!("{:?}", demuxer.tracks()) };
    assert_eq!(track.codec.name(), "ffv1");
    (track.clone(), packets)
}

fn named(name: &str) -> (Track, Vec<Packet>) {
    let ((_, file), ..) = FILES.into_iter().find(|((n, _), ..)| *n == name).unwrap();
    read(file)
}

fn decoder(track: &Track, threads: usize) -> Frontend {
    let TrackKind::Video { width, height, .. } = track.kind else { panic!("{:?}", track.kind) };
    let mut decoder = Frontend::new((width, height), threads).unwrap();
    if !track.extra_data.is_empty() {
        decoder.configure(&track.extra_data).unwrap();
    }
    decoder.set_form(Form::Whole, YuvKind::JPEG);
    decoder
}

fn whole(pictures: Vec<AnyPicture>) -> Vec<Planar> {
    let whole = |picture| match picture {
        AnyPicture::Whole(picture) => picture,
        other => panic!("{other:?}"),
    };
    pictures.into_iter().map(whole).collect()
}

/// All pictures. A packet that can't be read gives none.
fn decode(track: &Track, packets: &[Packet], threads: usize) -> Vec<Planar> {
    let mut decoder = decoder(track, threads);
    let mut pictures = Vec::new();
    for packet in packets {
        pictures.extend(decoder.decode_any(&packet.data, packet.pts).unwrap_or_default());
    }
    pictures.extend(decoder.flush_any().unwrap());
    whole(pictures)
}

fn crc32(planes: &[Vec<u16>], bits: u32) -> u32 {
    let mut crc = !0u32;
    for sample in planes.iter().flatten() {
        for byte in &sample.to_le_bytes()[..bits.div_ceil(8) as usize] {
            crc = (0..8).fold(crc ^ u32::from(*byte), |crc, _| {
                if crc & 1 == 1 { crc >> 1 ^ 0xedb8_8320 } else { crc >> 1 }
            });
        }
    }
    !crc
}

#[test]
fn every_kind_has_the_samples_that_ffmpeg_has() {
    for ((name, file), bits, checksums) in FILES {
        let (track, packets) = read(file);
        for threads in [1, 5] {
            let pictures = decode(&track, &packets, threads);
            assert_eq!(pictures.len(), checksums.len(), "{name}");
            for (i, (picture, &checksum)) in pictures.iter().zip(checksums).enumerate() {
                assert_eq!((picture.width, picture.height, picture.bits), (SIZE.0, SIZE.1, bits));
                assert_eq!(picture.pts, packets[i].pts);
                assert_eq!(picture.concealed_macroblocks, 0);
                let crc = crc32(&picture.planes, bits);
                assert_eq!(crc, checksum, "{name}, picture {i}, {threads} threads");
            }
        }
    }
}

#[test]
fn one_thread_gives_each_picture_at_once() {
    let (track, packets) = named("v3-range");
    let mut decoder = decoder(&track, 1);
    for packet in &packets {
        assert_eq!(decoder.decode_any(&packet.data, packet.pts).unwrap().len(), 1);
    }
}

#[test]
fn other_forms_have_420() {
    let (track, packets) = named("v1-range");
    let whole = &decode(&track, &packets, 1)[0];
    assert_eq!(whole.layout.colours, Colours::Yuv { across: 1, down: 0 });
    let mut frontend = decoder(&track, 1);
    frontend.set_form(Form::Deep, YuvKind::JPEG);
    let pictures = frontend.decode_any(&packets[0].data, Duration::ZERO).unwrap();
    let [AnyPicture::Deep(deep)] = &pictures[..] else { panic!("{pictures:?}") };
    assert_eq!((deep.bit_depths, deep.strides), ([10; 2], [70, 35, 35]));
    assert_eq!(deep.planes[0], whole.planes[0]);
    for (x, &sample) in deep.planes[1][3 * 35..4 * 35].iter().enumerate() {
        let (above, below) = (whole.planes[1][6 * 35 + x], whole.planes[1][7 * 35 + x]);
        assert_eq!(sample, (above + below).div_ceil(2));
    }
    // As the trait has it: 8 bits.
    let mut frontend = decoder(&track, 1);
    let frames = Decoder::decode(&mut frontend, &packets[0]).unwrap();
    assert_eq!((frames[0].width, frames[0].planes[1].len()), (70, 35 * 23));
    for (&eight, &deep) in frames[0].planes[0].iter().zip(&deep.planes[0]) {
        assert!((i32::from(eight) * 4 - i32::from(deep)).abs() < 4);
    }
}

/// `packet` with a bit of the byte at `at` turned over.
fn spoiled(packet: &Packet, at: usize) -> Packet {
    let mut data = packet.data.to_vec();
    data[at] ^= 0x10;
    Packet { data: data.into(), ..packet.clone() }
}

/// How the rows of a picture differ from those of another, as the ranges of the
/// first plane: the first and last row and column that are not alike.
fn difference(a: &Planar, b: &Planar) -> Option<[usize; 4]> {
    let width = a.width as usize;
    let unlike = |i: &usize| a.planes[0][*i] != b.planes[0][*i];
    let places: Vec<_> = (0..a.planes[0].len()).filter(unlike).map(|i| (i % width, i / width)).collect();
    let xs = || places.iter().map(|place| place.0);
    let ys = || places.iter().map(|place| place.1);
    Some([xs().min()?, xs().max()?, ys().min()?, ys().max()?])
}

#[test]
fn a_damaged_slice_keeps_what_was_there_up_to_the_next_key_picture() {
    // 9 slices, 3 by 3, and key pictures 0 and 3.
    let (track, mut packets) = named("v3-range");
    let good = decode(&track, &packets, 1);
    let middle = packets[1].data.len() / 2;
    packets[1] = spoiled(&packets[1], middle);
    for threads in [1, 4] {
        let pictures = decode(&track, &packets, threads);
        assert_eq!(pictures[0], good[0]);
        // One slice of about 23 by 15 is lost, and what is there is that of the
        // first picture.
        for i in [1, 2] {
            assert_eq!(pictures[i].concealed_macroblocks, 2);
            let [left, right, top, bottom] = difference(&pictures[i], &good[i]).unwrap();
            assert!(right - left < 24 && bottom - top < 16, "{left}-{right}, {top}-{bottom}");
            for (y, x) in (top..=bottom).flat_map(|y| (left..=right).map(move |x| (y, x))) {
                assert_eq!(pictures[i].planes[0][y * 70 + x], good[0].planes[0][y * 70 + x]);
            }
        }
        assert_eq!(pictures[3], good[3]);
    }
}

#[test]
fn a_lost_picture_spoils_those_that_go_on_with_it() {
    let (track, packets) = named("v3-range");
    let good = decode(&track, &packets, 1);
    let mut broken = packets.clone();
    broken[1].data = Bytes::new();
    let mut frontend = decoder(&track, 1);
    let first = whole(frontend.decode_any(&broken[0].data, Duration::ZERO).unwrap());
    assert!(frontend.decode_any(&broken[1].data, Duration::ZERO).is_err());
    let second = whole(frontend.decode_any(&broken[2].data, Duration::ZERO).unwrap());
    assert_eq!(second[0].planes, first[0].planes);
    assert_eq!(second[0].concealed_macroblocks, 18);
    let third = whole(frontend.decode_any(&broken[3].data, Duration::ZERO).unwrap());
    assert_eq!(third[0].planes, good[3].planes);
}

#[test]
fn slices_that_are_cut_off_are_missed() {
    // Without the end of the packet the last sizes are not found, so all
    // slices are gone. Without the beginning only the first ones are.
    let (track, packets) = named("v3-usual");
    let good = decode(&track, &packets, 1);
    let cut = Packet { data: packets[0].data.slice(..packets[0].data.len() - 40), ..packets[0].clone() };
    let pictures = decode(&track, &[cut], 1);
    assert_eq!(pictures[0].concealed_macroblocks, 24);
    assert!(pictures[0].planes.iter().flatten().all(|&sample| sample == 128));

    let whole = &packets[0].data;
    let keep = |from: usize| [&whole[..1], &whole[from..]].concat().into();
    let cut = Packet { data: keep(whole.len() / 3), ..packets[0].clone() };
    let pictures = decode(&track, &[cut], 1);
    let [_, right, _, bottom] = difference(&pictures[0], &good[0]).unwrap();
    assert_eq!((right, bottom), (69, 22));
}

#[test]
fn what_cannot_be_decoded_is_refused() {
    let (track, packets) = named("v3-rice");
    assert!(Frontend::new((0, 5), 1).is_err());
    assert!(Frontend::new((65535, 65535), 1).is_err());
    let mut record = track.extra_data.clone();
    assert_eq!(Config::from_record(&record).unwrap().raster, (3, 2));
    record[7] ^= 1;
    assert!(Config::from_record(&record).is_err());
    assert!(Config::from_record(&[]).is_err());
    // A track of version 3 without its record, and one that begins in the middle.
    let mut frontend = Frontend::new(SIZE, 1).unwrap();
    assert!(frontend.decode_any(&packets[0].data, Duration::ZERO).is_err());
    let (_, packets) = named("v0-rice");
    let mut frontend = Frontend::new(SIZE, 1).unwrap();
    assert!(frontend.decode_any(&packets[1].data, Duration::ZERO).is_err());
    assert_eq!(frontend.decode_any(&packets[3].data, Duration::ZERO).unwrap().len(), 1);
}

// Files. What follows needs the whole crate, and what is above only the decoder.

/// The packets in files of all containers, with the names of these.
fn files(track: &Track, packets: &[Packet]) -> [(&'static str, Vec<u8>); 3] {
    macro_rules! write {
        ($muxer:expr) => {
            let mut muxer = $muxer.unwrap();
            packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
            muxer.finalize().unwrap();
        };
    }
    let tracks = || vec![track.clone()];
    let (mut mov, mut mkv, mut avi) = (Cursor::new(Vec::new()), Vec::new(), Cursor::new(Vec::new()));
    write!(Mp4Muxer::quicktime(&mut mov, tracks()));
    write!(MkvMuxer::new(&mut mkv, tracks()));
    write!(AviMuxer::new(&mut avi, tracks(), (25, 1)));
    [("mov", mov.into_inner()), ("mkv", mkv), ("avi", avi.into_inner())]
}

/// Older programs gave Matroska files the header that AVI has.
fn with_avi_header(record: &[u8], packets: &[Packet]) -> Vec<u8> {
    fn element(id: &[u8], body: &[u8]) -> Vec<u8> {
        let size = (body.len() as u32 | 1 << 28).to_be_bytes();
        [id, &size, body].concat()
    }
    let numbers = |numbers: &[u32]| numbers.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>();
    let size = 40 + record.len() as u32;
    let header = [&numbers(&[size, 70, 46, 1 | 24 << 16]), &b"FFV1"[..], &numbers(&[70 * 46 * 3, 0, 0, 0, 0]), record];
    let video = [element(&[0xb0], &[70]), element(&[0xba], &[46])].concat();
    let entry = [
        element(&[0xd7], &[1]),
        element(&[0x73, 0xc5], &[1]),
        element(&[0x83], &[1]),
        element(&[0x86], b"V_MS/VFW/FOURCC"),
        element(&[0x63, 0xa2], &header.concat()),
        element(&[0xe0], &video),
    ];
    let mut cluster = element(&[0xe7], &[0]);
    for packet in packets {
        let time = (packet.pts.as_millis() as u16).to_be_bytes();
        let flags = if packet.keyframe { 0x80 } else { 0 };
        cluster.extend(element(&[0xa3], &[&[0x81, time[0], time[1], flags], &packet.data[..]].concat()));
    }
    let segment = [
        element(&[0x15, 0x49, 0xa9, 0x66], &element(&[0x2a, 0xd7, 0xb1], &1_000_000u32.to_be_bytes())),
        element(&[0x16, 0x54, 0xae, 0x6b], &element(&[0xae], &entry.concat())),
        element(&[0x1f, 0x43, 0xb6, 0x75], &cluster),
    ];
    let head = element(&[0x1a, 0x45, 0xdf, 0xa3], &element(&[0x42, 0x82], b"matroska"));
    [head, element(&[0x18, 0x53, 0x80, 0x67], &segment.concat())].concat()
}

#[test]
fn files_keep_the_record_and_the_packets() {
    // One with a setup record of an odd size, and one without any.
    for name in ["v3-range", "v0-rice"] {
        let (track, sent) = named(name);
        assert_eq!(track.codec, Codec::FFV1);
        assert_eq!(track.extra_data.len() % 2, usize::from(name == "v3-range"));
        let old = ("old mkv", with_avi_header(&track.extra_data, &sent));
        for (kind, file) in files(&track, &sent).into_iter().chain([old]) {
            let mut demuxer: Box<dyn Demuxer> = match kind {
                "mov" => Box::new(Mp4Demuxer::new(&file).unwrap()),
                "avi" => Box::new(AviDemuxer::new(&file).unwrap()),
                _ => Box::new(MkvDemuxer::new(&file).unwrap()),
            };
            let [read] = demuxer.tracks() else { panic!("{kind}") };
            assert_eq!((read.codec, &read.extra_data), (track.codec, &track.extra_data), "{kind}");
            assert!(matches!(read.kind, TrackKind::Video { width: 70, height: 46, .. }));
            for sent in &sent {
                let packet = demuxer.read_packet().unwrap().unwrap();
                assert_eq!((packet.pts, packet.keyframe), (sent.pts, sent.keyframe), "{kind}");
                assert!(packet.data == sent.data, "{kind}");
            }
            assert!(demuxer.read_packet().unwrap().is_none());
        }
    }
}

#[test]
fn liteenc_copies_and_decodes_files() {
    let folder = std::env::temp_dir().join(format!("liteenc-ffv1-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let run = |args: &[&str]| {
        let mut program = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        let run = program.current_dir(&folder).arg("-y").args(args).output().unwrap();
        (run.status.success(), String::from_utf8_lossy(&run.stderr).into_owned())
    };
    let hd = YuvKind { matrix: Matrix::Bt709, range: Range::Limited, ..YuvKind::JPEG };
    for (name, kind) in [("v3-range", hd), ("v0-rice", hd), ("v1-range", hd), ("v3-gbrp10", hd), ("v3-usual", hd)] {
        let (track, sent) = named(name);
        let mut decoder = decoder(&track, 1);
        decoder.set_form(Form::Eight, kind);
        let mut expected = Vec::new();
        for packet in &sent {
            for picture in decoder.decode_any(&packet.data, packet.pts).unwrap() {
                let AnyPicture::Eight(frame) = picture else { panic!("{picture:?}") };
                expected.extend(frame.planes.concat());
            }
        }
        for (kind, file) in files(&track, &sent) {
            let input = format!("in.{kind}");
            std::fs::write(folder.join(&input), file).unwrap();
            assert!(run(&["-i", &input, "-threads", "3", "out.yuv"]).0);
            assert!(std::fs::read(folder.join("out.yuv")).unwrap() == expected, "{name}, {kind}");
            assert!(run(&["-i", &input, "-c", "copy", "copy.avi"]).0);
            let mut copy = AviDemuxer::new(&std::fs::read(folder.join("copy.avi")).unwrap()).unwrap();
            assert_eq!(copy.tracks()[0].extra_data, track.extra_data);
            for sent in &sent {
                assert!(copy.read_packet().unwrap().unwrap().data == sent.data);
            }
        }
    }
    // A record that is damaged is refused before anything is written.
    let (mut track, sent) = named("v3-range");
    track.extra_data[20] ^= 1;
    std::fs::write(folder.join("bad.mkv"), &files(&track, &sent)[1].1).unwrap();
    let (is_fine, words) = run(&["-i", "bad.mkv", "-c:v", "h264", "none.mp4"]);
    assert!(!is_fine && words.contains("cannot decode ffv1"), "{words}");
    assert!(!folder.join("none.mp4").exists());
    let _ = std::fs::remove_dir_all(&folder);
}

/// Pictures with something of everything: flat parts, slopes, noise and the
/// ends of the range. They move, but not much.
fn film((width, height): (usize, usize), count: usize) -> Vec<Frame> {
    let mut noise = 1_u32;
    let mut plane = |width: usize, height: usize, shift: usize| {
        let sample = |i: usize| {
            let (x, y) = (i % width + shift, i / width);
            noise = noise.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let noise = (noise >> 16) as usize;
            match (x / 9 + y / 7) % 5 {
                0 => 128,
                1 => (3 * x + 2 * y) as u8,
                2 => (100 + noise % 7) as u8,
                3 => noise as u8,
                _ => 255 * (x / 2 % 2) as u8,
            }
        };
        (0..width * height).map(sample).collect::<Vec<u8>>()
    };
    let half = (width.div_ceil(2), height.div_ceil(2));
    let pictures = (0..count).map(|i| Frame {
        width: width as u32,
        height: height as u32,
        planes: [plane(width, height, i), plane(half.0, half.1, i), plane(half.0, half.1, 2 * i)],
        strides: [width, half.0, half.0],
        pts: Duration::from_millis(40 * i as u64),
        concealed_macroblocks: 0,
    });
    pictures.collect()
}

/// The track and the packets of a film.
fn encode(film: &[Frame], settings: Settings) -> (Track, Vec<Packet>) {
    let (width, height) = (film[0].width, film[0].height);
    let mut encoder = Ffv1Encoder::new(width, height, settings).unwrap();
    encoder.set_track(TrackId(1));
    let mut packets = Vec::new();
    for frame in film {
        packets.extend(encoder.encode(frame).unwrap());
    }
    packets.extend(encoder.flush().unwrap());
    let kind = TrackKind::Video { width, height, display: Display::default() };
    (Track { id: TrackId(1), codec: encoder.codec(), kind, extra_data: encoder.extra_data() }, packets)
}

#[test]
fn what_we_encode_comes_back_sample_by_sample() {
    let usual = Settings::default();
    let cases = [
        ((1, 1), usual),
        ((2, 7), Settings { slices: Some(9), ..usual }),
        ((70, 46), usual),
        ((70, 46), Settings { wide_context: true, slices: Some(6), ..usual }),
        ((70, 46), Settings { keyframe_interval: 1, slices: Some(4), has_crc: false, ..usual }),
        ((353, 291), Settings { wide_context: true, keyframe_interval: 3, ..usual }),
        ((354, 290), Settings { keyframe_interval: 2, slices: Some(24), ..usual }),
    ];
    for (size, settings) in cases {
        let film = film(size, 5);
        let (track, packets) = encode(&film, Settings { threads: 1, ..settings });
        for threads in [2, 5] {
            let (_, others) = encode(&film, Settings { threads, ..settings });
            assert!(others.iter().map(|other| &other.data).eq(packets.iter().map(|packet| &packet.data)));
        }
        assert_eq!(packets.len(), film.len());
        let config = Config::from_record(&track.extra_data).unwrap();
        assert_eq!((config.version, config.has_crc), (3, settings.has_crc));
        let mut decoder = decoder(&track, 2);
        decoder.set_form(Form::Whole, YuvKind::JPEG);
        let mut decoded = Vec::new();
        for (i, packet) in packets.iter().enumerate() {
            assert_eq!(packet.keyframe, (i as u32).is_multiple_of(settings.keyframe_interval), "{settings:?}");
            assert_eq!((packet.track, packet.pts), (track.id, film[i].pts));
            decoded.extend(decoder.decode_any(&packet.data, packet.pts).unwrap());
        }
        decoded.extend(decoder.flush_any().unwrap());
        for (picture, frame) in whole(decoded).iter().zip(&film) {
            for (i, plane) in frame.planes.iter().enumerate() {
                assert!(picture.planes[i].iter().copied().eq(plane.iter().map(|&s| s.into())), "{size:?}");
            }
        }
    }
}

#[test]
fn a_picture_can_be_made_a_key_picture() {
    let film = film((64, 48), 6);
    let mut encoder = Ffv1Encoder::new(64, 48, Settings::default()).unwrap();
    let mut packets = Vec::new();
    for (i, frame) in film.iter().enumerate() {
        packets.extend(if i == 4 { encoder.encode_keyframe(frame) } else { encoder.encode(frame) }.unwrap());
    }
    packets.extend(encoder.flush().unwrap());
    let keys: Vec<bool> = packets.iter().map(|packet| packet.keyframe).collect();
    assert_eq!(keys, [true, false, false, false, true, false]);
    // The packets say so themselves.
    assert!(packets.iter().all(|packet| lite_encoder::codec::ffv1::is_key(&packet.data) == packet.keyframe));
    // What was learned makes the others smaller.
    assert!(packets[1].data.len() < packets[0].data.len());
    let small = Frame { width: 32, ..film[0].clone() };
    assert!(encoder.encode(&small).is_err());
}

#[test]
fn liteenc_writes_ffv1_into_every_file() {
    let folder = std::env::temp_dir().join(format!("liteenc-to-ffv1-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let run = |args: &[&str]| {
        let mut program = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        let run = program.current_dir(&folder).arg("-y").args(args).output().unwrap();
        (run.status.success(), String::from_utf8_lossy(&run.stderr).into_owned())
    };
    let film = film((70, 46), 7);
    let raw: Vec<u8> = film.iter().flat_map(|frame| frame.planes.concat()).collect();
    std::fs::write(folder.join("in.yuv"), &raw).unwrap();
    let input = ["-f", "rawvideo", "-s", "70x46", "-r", "25", "-i", "in.yuv", "-c:v", "ffv1"];
    let archive = ["-level", "3", "-coder", "1", "-context", "1", "-g", "1", "-slices", "4", "-slicecrc", "1"];
    for output in ["out.mkv", "out.avi", "out.mov"] {
        let mut sizes = Vec::new();
        for options in [&[][..], &archive] {
            let (is_fine, words) = run(&[&input[..], options, &[output]].concat());
            assert!(is_fine && !words.contains("nothing"), "{words}");
            assert!(run(&["-i", output, "back.yuv"]).0);
            assert!(std::fs::read(folder.join("back.yuv")).unwrap() == raw, "{output}");
            sizes.push(std::fs::metadata(folder.join(output)).unwrap().len());
        }
        assert!(sizes[0] != sizes[1]);
    }
    let file = std::fs::read(folder.join("out.mkv")).unwrap();
    let (track, packets) = read(&file);
    let config = Config::from_record(&track.extra_data).unwrap();
    assert_eq!((config.raster, config.intra, config.has_crc), ((2, 2), true, true));
    assert!(packets.iter().all(|packet| packet.keyframe));
    let times: Vec<u128> = packets.iter().map(|packet| packet.pts.as_millis()).collect();
    assert_eq!(times, [0, 40, 80, 120, 160, 200, 240]);

    // Few players know it in an MP4 file, so there it is only on request.
    for (output, options, expected) in
        [("a.mp4", &[][..], "h264"), ("a.mov", &[], "ffv1"), ("b.mp4", &["-c", "copy"], "ffv1")]
    {
        assert!(run(&[&["-i", "out.mkv"], options, &[output]].concat()).0);
        let demuxer = Mp4Demuxer::new(&std::fs::read(folder.join(output)).unwrap()).unwrap();
        assert_eq!(demuxer.tracks()[0].codec.name(), expected, "{output}");
    }

    // What it does not have is said.
    let (is_fine, words) = run(&[&input[..], &["-level", "1", "-coder", "0", "-crf", "9", "out.mkv"]].concat());
    assert!(is_fine);
    for word in ["`-crf` changes nothing in ffv1", "`-level` says", "`-coder 1`"] {
        assert!(words.contains(word), "{words}");
    }
    let line = ["-i", "out.mkv", "-c:v", "h264", "-slices", "4", "out.mp4"];
    assert!(run(&line).1.contains("`-slices` is for FFV1"));
    let _ = std::fs::remove_dir_all(&folder);
}
