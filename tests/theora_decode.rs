//! Theora: the pictures of the fixtures, how Ogg files are read that have them,
//! what happens to damaged packets, and that several threads change nothing.
//!
//! The fixtures are described in `tests/fixtures/README.md`. The expected values
//! are the CRC-32 of each picture as ffmpeg decodes it, Y, then Cb, then Cr.

mod ogg_tools;

use std::process::Command;
use std::time::Duration;

use lite_encoder::codec::theora::{Frontend, TheoraDecoder, TheoraPicture};
use lite_encoder::demux::{Demuxer, MkvDemuxer, OggDemuxer, SkippedKind};
use lite_encoder::media::{Codec, Packet, TrackId, TrackKind};
use ogg_tools::{file, pages, Page};

const RANDOM: [&[u8]; 3] = [
    include_bytes!("fixtures/theora-random-420.ogv"),
    include_bytes!("fixtures/theora-random-422.ogv"),
    include_bytes!("fixtures/theora-random-444.ogv"),
];
const RANDOM_CRCS: [&[u32]; 3] = [
    &[
        0xbdc7f6b2, 0x65ba907b, 0x7f9b5f59, 0x94caa471, 0xa262ee83, 0xb28697de, 0xc53ef632, 0x746c388d, 0xa2400af9,
        0x0f5ef51e, 0xd7ad37c3, 0xbc2208b5, 0xc715392c, 0x273b6353,
    ],
    &[
        0x9011b59c, 0x04935524, 0x5cb02702, 0x13704c4c, 0x34fd1f28, 0x798e0181, 0x02ca1f46, 0x3b45412e, 0x57c4e7a3,
        0x7d2590d8,
    ],
    &[
        0xf4a777e1, 0xa53a7cc4, 0xa8bb1a63, 0xd5d726d3, 0x66e1a7d3, 0xbebdbb0b, 0xe9fe6911, 0xcf9a4d43, 0xca85864d,
    ],
];
/// 20 pictures of 82x66, 25 a second, with a key frame every 8, and Vorbis.
const FILM: &[u8] = include_bytes!("fixtures/theora-sound.ogv");
const FILM_CRCS: [u32; 20] = [
    0x16381cca, 0x94e549ba, 0x46e341ca, 0xfa1847b8, 0xe212205e, 0xf8a94aba, 0xb77b76f3, 0x490363e3, 0x873cd1bc,
    0x9e8660ae, 0xdd4b6abb, 0xc89efa3d, 0x6da080e6, 0x2985775b, 0xffb86cb3, 0xa6dac232, 0xa8d473ec, 0x6f8bf1e0,
    0x8084b0e0, 0x82753a8f,
];

fn crc(data: &[u8]) -> u32 {
    let byte = |crc: u32, &byte: &u8| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| crc >> 1 ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 })
    };
    !data.iter().fold(!0, byte)
}

fn read(data: &[u8]) -> (OggDemuxer, Vec<Packet>) {
    let mut demuxer = OggDemuxer::new(data).unwrap();
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    (demuxer, packets)
}

/// The packets with pictures.
fn pictures(data: &[u8]) -> (OggDemuxer, Vec<Packet>) {
    let (demuxer, mut packets) = read(data);
    let id = demuxer.tracks().iter().find(|track| track.codec == Codec::THEORA).unwrap().id;
    packets.retain(|packet| packet.track == id);
    (demuxer, packets)
}

/// The packets of the only stream in the file, those without a byte too, behind the
/// headers.
fn all_packets(data: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let (mut packets, mut open) = (Vec::new(), Vec::new());
    for page in pages(data) {
        let mut body = &page.body[..];
        for &size in &page.sizes {
            let (part, rest) = body.split_at(size.into());
            open.extend_from_slice(part);
            body = rest;
            if size < 255 {
                packets.push(std::mem::take(&mut open));
            }
        }
    }
    (OggDemuxer::new(data).unwrap().tracks()[0].extra_data.clone(), packets.split_off(3))
}

/// What each packet gives: the CRC of its picture, or the error.
fn decode(threads: usize, setup: &[u8], packets: &[Vec<u8>]) -> Vec<Result<u32, String>> {
    let mut decoder = TheoraDecoder::with_threads(threads);
    decoder.configure(setup).unwrap();
    let mut results = Vec::new();
    for packet in packets {
        decoder.start(packet);
        results.extend(std::iter::from_fn(|| decoder.take_finished()));
    }
    results.extend(std::iter::from_fn(|| decoder.wait()));
    let note = |result: Result<Option<TheoraPicture>, lite_encoder::Error>| match result {
        Ok(picture) => Ok(crc(&picture.unwrap().planes.concat())),
        Err(error) => Err(error.to_string()),
    };
    results.into_iter().map(note).collect()
}

/// Random headers with random modes, vectors and coefficients behind them use what
/// no common encoder writes. A packet without a byte shows the last picture once
/// more.
#[test]
fn random_streams_give_the_pictures_of_ffmpeg() {
    for (data, expected) in RANDOM.into_iter().zip(RANDOM_CRCS) {
        let (setup, packets) = all_packets(data);
        let repeated = packets.iter().filter(|packet| packet.is_empty()).count();
        assert_eq!(packets.len(), expected.len() + repeated);
        for threads in [1, 2, 7] {
            let results: Vec<u32> = decode(threads, &setup, &packets).into_iter().map(Result::unwrap).collect();
            let news = packets.iter().zip(&results).filter(|(packet, _)| !packet.is_empty());
            assert_eq!(news.map(|(_, crc)| *crc).collect::<Vec<_>>(), expected, "{threads} threads");
            for (number, _) in packets.iter().enumerate().filter(|(_, packet)| packet.is_empty()) {
                assert_eq!(results[number], results[number - 1]);
            }
        }
        // Readers leave these packets out, and the others keep their times.
        let kept: Vec<_> = pictures(data).1.iter().map(|packet| packet.pts.as_millis() as usize / 40).collect();
        let expected: Vec<_> = (0..packets.len()).filter(|&number| !packets[number].is_empty()).collect();
        assert_eq!(kept, expected);
    }
}

#[test]
fn a_file_with_sound_is_what_ffprobe_says() {
    let (mut demuxer, packets) = read(FILM);
    let codecs: Vec<_> = demuxer.tracks().iter().map(|track| track.codec.name()).collect();
    assert_eq!(codecs, ["theora", "vorbis"]);
    let TrackKind::Video { width, height, display } = demuxer.tracks()[0].kind else { panic!("no pictures") };
    assert_eq!((width, height), (82, 66));
    assert!(display.pixel_aspect.is_square());
    assert_eq!(demuxer.metadata().unwrap().tags.get("title"), Some("A test"));
    let start = |id: u32| packets.iter().find(|packet| packet.track == TrackId(id)).unwrap().pts;
    // The first packet of Vorbis stands for sound from before the start.
    let heard = demuxer.audible(TrackId(2)).from;
    assert_eq!(start(1), heard);
    let mut decoder = Frontend::new();
    decoder.configure(&demuxer.tracks()[0].extra_data).unwrap();
    for (number, packet) in packets.iter().filter(|packet| packet.track == TrackId(1)).enumerate() {
        assert_eq!(packet.pts - heard, Duration::from_millis(40 * number as u64));
        assert_eq!(packet.keyframe, number % 8 == 0);
        let frames = decoder.decode_any(&packet.data, packet.pts).unwrap();
        let [lite_encoder::codec::ffv1::AnyPicture::Eight(frame)] = &frames[..] else { panic!("not one picture") };
        assert_eq!((frame.pts, crc(&frame.planes.concat())), (packet.pts, FILM_CRCS[number]));
    }
}

/// Puts `bytes` into the first header, from place `at` on.
fn with_header(data: &[u8], at: usize, bytes: &[u8]) -> Vec<u8> {
    let mut pages = pages(data);
    pages[0].body[at..][..bytes.len()].copy_from_slice(bytes);
    file(&pages)
}

/// The first version of the format gave pictures numbers from 0 on, and all others
/// say how many there have been.
#[test]
fn old_positions_are_one_picture_later() {
    let start = |data: &[u8]| {
        let (demuxer, pictures) = pictures(data);
        pictures[0].pts - demuxer.audible(TrackId(2)).from
    };
    assert_eq!(start(FILM), Duration::ZERO);
    assert_eq!(start(&with_header(FILM, 9, &[0])), Duration::from_millis(40));
}

#[test]
fn a_part_goes_on_where_the_one_before_ends() {
    let (one, crcs) = (RANDOM[0], RANDOM_CRCS[0]);
    // 14 pictures in 0.56 s, and then the same at 50 a second.
    for (second, each) in [(one.to_vec(), 40), (with_header(one, 22, &[0, 0, 0, 50]), 20)] {
        let (demuxer, packets) = pictures(&[one, &second].concat());
        assert!(demuxer.skipped().is_empty(), "{:?}", demuxer.skipped());
        let (first, rest) = packets.split_at(crcs.len());
        let (headers, rest) = rest.split_at(3);
        let end = first.last().unwrap().pts + Duration::from_millis(40);
        assert!(headers.iter().all(|header| header.pts == end && !header.keyframe && header.data[0] & 0x80 != 0));
        let times: Vec<_> = rest.iter().map(|packet| packet.pts).collect();
        let expected: Vec<_> = (0..14).map(|number| end + Duration::from_millis(each * number)).collect();
        assert_eq!(times, expected);
        // The decoder starts anew with the headers.
        let mut decoder = TheoraDecoder::new();
        decoder.configure(&demuxer.tracks()[0].extra_data).unwrap();
        let shown = packets.iter().filter_map(|packet| decoder.decode(&packet.data).unwrap());
        assert_eq!(shown.map(|picture| crc(&picture.planes.concat())).collect::<Vec<_>>(), [crcs, crcs].concat());
    }
}

/// The colours that the header can name, in the numbers of H.273.
#[test]
fn colours_are_told() {
    let colour = |space: u8| match pictures(&with_header(FILM, 36, &[space])).0.tracks()[0].kind {
        TrackKind::Video { display, .. } => display.colour,
        _ => panic!("no pictures"),
    };
    let numbers = |space| (colour(space).primaries, colour(space).transfer, colour(space).matrix);
    assert_eq!([0, 1, 2].map(numbers), [(2, 2, 2), (4, 1, 5), (5, 1, 5)]);
}

/// A packet that cannot be decoded is an error, and all others come out as if it had
/// never been there, on any number of threads.
#[test]
fn lost_packets_leave_no_trace() {
    let (setup, whole) = all_packets(RANDOM[1]);
    let expected = decode(1, &setup, &whole);
    // The first of these is noticed at once, and the second only by the thread that is
    // at it: the packet ends where the modes should be.
    for (bad, words) in [(&b"\xff\xff"[..], "not a picture"), (&b"\x40\xff\xff"[..], "before its coefficients")] {
        for threads in [1, 2, 5] {
            let mut packets = whole.clone();
            for at in [9, 5, 4, 1] {
                packets.insert(at, bad.to_vec());
            }
            let mut results = decode(threads, &setup, &packets);
            for at in [12, 7, 5, 1] {
                let error = results.remove(at).unwrap_err();
                assert!(error.contains(words), "{error}");
            }
            assert_eq!(results, expected, "{threads} threads");
        }
    }
    let error = decode(1, &setup, &whole[1..]).remove(0).unwrap_err();
    assert!(error.contains("start with a key frame"), "{error}");
}

/// Whatever is in a packet, or missing, nothing panics, and each gives one result.
#[test]
fn damage_does_no_harm() {
    let mut random = 1u32;
    let mut next = |below: usize| {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (random >> 8) as usize % below.max(1)
    };
    for (round, data) in (0..60).zip(RANDOM.into_iter().cycle()) {
        let (setup, mut packets) = all_packets(data);
        for _ in 0..4 {
            let number = next(packets.len());
            let packet = &mut packets[number];
            let at = next(packet.len());
            match (next(3), packet.get_mut(at)) {
                (0, _) => packet.truncate(at),
                (_, Some(byte)) => *byte ^= 1 << next(8),
                _ => {}
            }
        }
        assert_eq!(decode(1 + round % 3, &setup, &packets).len(), packets.len());
        let mut setup = setup;
        for _ in 0..3 {
            let at = 60 + next(setup.len() - 60);
            setup[at] = next(256) as u8;
        }
        let mut decoder = TheoraDecoder::new();
        if decoder.configure(&setup).is_ok() {
            packets.iter().for_each(|packet| drop(decoder.decode(packet)));
        }
    }
}

/// Dropping a decoder that still has work does not wait for all of it, and does not
/// hang.
#[test]
fn a_busy_decoder_can_be_dropped() {
    let (setup, packets) = all_packets(RANDOM[0]);
    for threads in [2, 9] {
        let mut decoder = TheoraDecoder::with_threads(threads);
        decoder.configure(&setup).unwrap();
        packets.iter().for_each(|packet| decoder.start(packet));
    }
}

#[test]
fn versions_before_the_format_was_fixed_are_refused() {
    let old = Page { flags: 2, ..pages(&with_header(RANDOM[0], 7, &[3, 1]))[0].clone() };
    let mut all = pages(RANDOM[0]);
    all[0] = old;
    // A file without anything else says why.
    let error = OggDemuxer::new(&file(&all)).err().unwrap().to_string();
    assert!(error.contains("theora (") && error.contains("3.1"), "{error}");
    // Beside sound it is told as pictures that are left out.
    let (demuxer, _) = read(&with_header(FILM, 7, &[3, 1]));
    assert_eq!(demuxer.tracks()[0].codec, Codec::Vorbis);
    assert_eq!(demuxer.skipped()[0].kind, SkippedKind::Video);
}

/// `liteenc` with a file as input, in a folder of its own.
fn liteenc(input: &[u8], options: &[&str], output: &str) -> Vec<u8> {
    let folder = std::env::temp_dir().join(format!("liteenc-theora-{output}-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("in"), input).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"));
    let run = { run }.arg("-i").arg(folder.join("in")).args(options).arg(folder.join(output)).output().unwrap();
    let made = std::fs::read(folder.join(output)).unwrap_or_default();
    std::fs::remove_dir_all(&folder).unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    made
}

#[test]
fn liteenc_decodes_copies_and_converts() {
    let raw = liteenc(FILM, &["-an", "-threads", "3"], "out.yuv");
    let crcs: Vec<_> = raw.chunks(82 * 66 * 3 / 2).map(crc).collect();
    assert_eq!(crcs, FILM_CRCS);
    let (_, sent) = pictures(FILM);
    let copy = liteenc(FILM, &["-c", "copy"], "out.mkv");
    let mut demuxer = MkvDemuxer::new(&copy).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::THEORA);
    let packets: Vec<_> = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    let got: Vec<_> = packets.iter().filter(|packet| packet.track == demuxer.tracks()[0].id).collect();
    assert!(got.iter().map(|packet| &packet.data).eq(sent.iter().map(|packet| &packet.data)));
    assert!(liteenc(&copy, &["-an"], "copy.yuv") == raw);
    // A picture for a list of films.
    assert!(liteenc(FILM, &["-frames:v", "1"], "out.png").starts_with(b"\x89PNG"));
    let converted = liteenc(FILM, &["-c:v", "h264", "-c:a", "aac"], "out.mp4");
    let demuxer = lite_encoder::demux::Mp4Demuxer::new(&converted).unwrap();
    assert_eq!(demuxer.tracks().iter().map(|track| track.codec).collect::<Vec<_>>(), [Codec::H264, Codec::Aac]);
}
