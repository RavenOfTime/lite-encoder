//! VP8 decoding: the pictures of the fixtures, what happens to damaged frames,
//! and that several threads change nothing.
//!
//! The fixtures are described in `tests/fixtures/README.md`. The expected values
//! are the CRC-32 of each picture as libvpx decodes it, Y, then Cb, then Cr.

use std::time::Duration;

use lite_encoder::codec::vp8::frontend::Frontend;
use lite_encoder::codec::vp8::header::{Refresh, Upscaling};
use lite_encoder::codec::vp8::Vp8Decoder;
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::demux::Demuxer;
use lite_encoder::media::{Codec, Frame, TrackKind};

const RANDOM: [&[u8]; 4] = [
    include_bytes!("fixtures/vp8-random-0.ivf"),
    include_bytes!("fixtures/vp8-random-1.ivf"),
    include_bytes!("fixtures/vp8-random-2.ivf"),
    include_bytes!("fixtures/vp8-random-3.ivf"),
];
const RANDOM_CRCS: [&[u32]; 4] = [&RANDOM_0_CRCS, &RANDOM_1_CRCS, &RANDOM_2_CRCS, &RANDOM_3_CRCS];
const ALTREF: &[u8] = include_bytes!("fixtures/vp8-altref-112x96.ivf");

const RANDOM_0_CRCS: [u32; 38] = [
    0x7266b761, 0xe0ee440b, 0xa15096b4, 0x517a72ef, 0x7feeff02, 0x874fb61a, 0x52aea66c, 0x72a44b87, 0x2426b2aa,
    0xc5f8b8da, 0x5b675325, 0x0a1424f4, 0x7a53cc46, 0xfc1588e0, 0x519fd7ba, 0x514a8e3e, 0x14333319, 0x5e845faa,
    0x64b5c809, 0x8fcc11ec, 0xe2f7cab9, 0x93799182, 0x85b1c112, 0xbc1d8040, 0xfe8a7ece, 0xbfd834da, 0xb178dcca,
    0x72820bbd, 0xcad45e3f, 0xe4522f1e, 0x0b199774, 0xc120c882, 0x97ed567f, 0xaf8611fd, 0xb3e54345, 0x32344499,
    0x6546314f, 0xc307ef5f,
];
const RANDOM_1_CRCS: [u32; 24] = [
    0xbbf05e11, 0x410d5dfc, 0x96823b06, 0x89093c19, 0x90e739cd, 0x689faa30, 0xa5c6f562, 0x70b57de2, 0x6fe725d6,
    0x5f23a76d, 0x66ff1813, 0x81002beb, 0xfb3f9e57, 0xab4bf788, 0x92706a7e, 0xe1457df7, 0x0e7e4b72, 0xabfdf847,
    0xa43ffb6b, 0x1603de32, 0x6d8ca5b6, 0xfc884080, 0x900e49f7, 0xc67542d0,
];
const RANDOM_2_CRCS: [u32; 24] = [
    0xb6f38b2e, 0x6d2e9596, 0xfcb749df, 0xdaa6e54e, 0x09bdc59c, 0x2a1e3468, 0x371ebb1b, 0x339bf402, 0x766fe599,
    0xa82a00a7, 0x1e992390, 0x67708295, 0x783bc3e2, 0x7bb1d123, 0x31f1681d, 0x4af2776e, 0xcc3c467f, 0xdb4d31bd,
    0xde07faa1, 0xdc57d204, 0xa524dff5, 0xe94eeefb, 0x7c9d3149, 0x090e94ea,
];
const RANDOM_3_CRCS: [u32; 24] = [
    0xaf10f2dd, 0xb6b6d59b, 0xc2e6f967, 0x85c7268e, 0x9139caa8, 0x19650b42, 0x679310be, 0x53a5aad8, 0x3596f1bc,
    0xe214bd90, 0x0d83445e, 0x86ab6ff0, 0x251a5878, 0x28f72fa6, 0xd0939d3f, 0x8552b273, 0x889cf988, 0x9bce0d8d,
    0x3c59b6b0, 0xa0aad6d3, 0x7e22409f, 0x62afb8d0, 0x30d3f302, 0x93d8d217,
];
const ALTREF_CRCS: [u32; 24] = [
    0x47fdcc2a, 0x04e82328, 0xd115e436, 0x6c56cd78, 0x9a99fd45, 0xb3a8b0d0, 0x9a92cf65, 0x5c8e496d, 0x1287ee1b,
    0x9e2415cb, 0x0b402042, 0x56e53dd1, 0xbf66c096, 0x49b9f986, 0x5247d03e, 0xe127a49b, 0xf00c2832, 0xbd285dcf,
    0x1301f81e, 0xe481ffc0, 0xf8bbba6a, 0x3a0c43e3, 0x93370f14, 0x567ddb4b,
];

fn crc(frame: &Frame) -> u32 {
    let mut crc = !0u32;
    for &byte in frame.planes.iter().flatten() {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = crc >> 1 ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
        }
    }
    !crc
}

fn packets(file: &[u8]) -> Vec<Vec<u8>> {
    let mut reader = IvfReader::new(file).unwrap();
    std::iter::from_fn(|| reader.read_packet().unwrap()).map(|packet| packet.data.to_vec()).collect()
}

/// What each packet gives: the CRC of its picture, `None` for a hidden one, or
/// the error.
fn decode(threads: usize, packets: &[Vec<u8>]) -> Vec<Result<Option<u32>, String>> {
    let mut decoder = Vp8Decoder::with_threads(threads);
    let mut results = Vec::new();
    for packet in packets {
        decoder.start(packet);
        results.extend(std::iter::from_fn(|| decoder.take_finished()));
    }
    results.extend(std::iter::from_fn(|| decoder.wait()));
    let note = |result: Result<Option<Frame>, lite_encoder::Error>| match result {
        Ok(frame) => Ok(frame.map(|frame| crc(&frame))),
        Err(error) => Err(error.to_string()),
    };
    results.into_iter().map(note).collect()
}

fn shown(results: &[Result<Option<u32>, String>]) -> Vec<u32> {
    results.iter().filter_map(|result| *result.as_ref().unwrap()).collect()
}

/// Random headers with random data behind them use everything the format has, in
/// every mixture.
#[test]
fn random_streams_give_the_pictures_of_libvpx() {
    for (version, (file, expected)) in RANDOM.into_iter().zip(RANDOM_CRCS).enumerate() {
        let packets = packets(file);
        for threads in [1, 2, 7] {
            let results = shown(&decode(threads, &packets));
            let first = results.iter().zip(expected).position(|(result, expected)| result != expected);
            assert_eq!(first, None, "version {version} on {threads} threads differs from this picture on");
            assert_eq!(results.len(), expected.len());
        }
    }
}

#[test]
fn an_ordinary_stream_gives_the_pictures_of_libvpx() {
    let packets = packets(ALTREF);
    for threads in [1, 3] {
        let results = decode(threads, &packets);
        assert_eq!(shown(&results), ALTREF_CRCS);
        // One packet more than pictures: the altref frame is hidden.
        assert_eq!(results.iter().filter(|result| **result == Ok(None)).count(), 1);
    }
}

/// How large the picture should be shown changes nothing about it, but the header
/// says so.
#[test]
fn headers_can_be_asked_for() {
    let packets = packets(RANDOM[3]);
    let mut decoder = Vp8Decoder::new();
    assert!(decoder.header().is_none());
    let frame = decoder.decode(&packets[0]).unwrap().unwrap();
    let header = decoder.header().unwrap();
    assert_eq!((frame.width, frame.height), (35, 45));
    assert_eq!((header.size.width, header.size.height), (35, 45));
    assert_eq!(header.size.upscaling, [Upscaling::FiveFourths, Upscaling::None]);
    assert_eq!((header.version, header.is_key, header.golden), (3, true, Refresh::This));
    // Odd sizes have half a sample of chroma more.
    assert_eq!(frame.planes.each_ref().map(Vec::len), [35 * 45, 18 * 23, 18 * 23]);
}

#[test]
fn ivf_says_what_is_in_it() {
    let mut reader = IvfReader::new(ALTREF).unwrap();
    let track = &reader.tracks()[0];
    assert_eq!(track.codec, Codec::Vp8);
    assert!(matches!(track.kind, TrackKind::Video { width: 112, height: 96, .. }));
    let first = reader.read_packet().unwrap().unwrap();
    assert!(first.keyframe);
    assert!(!reader.read_packet().unwrap().unwrap().keyframe);
}

/// The times are those of the packets, and hidden frames have none.
#[test]
fn a_player_gets_pictures_with_their_times() {
    let packets = packets(ALTREF);
    let hidden = decode(1, &packets).iter().position(|result| *result == Ok(None)).unwrap();
    for threads in [1, 4] {
        let mut frontend = Frontend::with_threads(threads);
        let mut frames = Vec::new();
        for (i, packet) in packets.iter().enumerate() {
            frames.extend(frontend.decode_packet(packet, Duration::from_millis(40 * i as u64)).unwrap());
        }
        frames.extend(frontend.flush().unwrap());
        let times: Vec<_> = frames.iter().map(|frame| frame.pts.as_millis() as usize / 40).collect();
        let expected: Vec<_> = (0..packets.len()).filter(|&i| i != hidden).collect();
        assert_eq!(times, expected);
        assert_eq!(frames.iter().map(crc).collect::<Vec<_>>(), ALTREF_CRCS);
    }
}

/// A frame that lacks much of its data is an error, and all others come out as if it had
/// never been there, on any number of threads.
#[test]
fn lost_frames_leave_no_trace() {
    let whole = packets(ALTREF);
    for lost in [vec![3], vec![5, 6, 11], (1..whole.len()).step_by(2).collect()] {
        let mut damaged = whole.clone();
        for &i in &lost {
            damaged[i] = if i % 2 == 0 {
                // It shows in the header,
                whole[i][..whole[i].len() / 10].to_vec()
            } else {
                // or after some rows: a key frame that says it is 1024x1024.
                let mut frame = whole[0].clone();
                frame[6..10].copy_from_slice(&[0, 4, 0, 4]);
                frame
            };
        }
        let mut without = whole.clone();
        lost.iter().rev().for_each(|&i| drop(without.remove(i)));
        let expected = decode(1, &without);
        for threads in [1, 2, 5] {
            let mut results = decode(threads, &damaged);
            assert_eq!(results.len(), whole.len());
            for &i in lost.iter().rev() {
                let error = results.remove(i).unwrap_err();
                let place = if i % 2 == 0 { "is cut short" } else { "ends in row" };
                assert!(error.contains(place), "{error}");
            }
            assert_eq!(results, expected, "{lost:?} on {threads} threads");
        }
    }
}

/// The frames after a lost one read probabilities that are a little off, and so
/// more bytes than there are.
#[test]
fn a_lost_frame_does_not_take_those_after_it_along() {
    for lost in 1..12 {
        let mut packets = packets(ALTREF);
        packets.remove(lost);
        let shown = decode(1, &packets).iter().filter(|result| matches!(result, Ok(Some(_)))).count();
        assert!(shown >= 23, "{shown} without frame {lost}");
    }
}

#[test]
fn a_stream_can_start_late_and_have_gaps() {
    let packets = packets(RANDOM[0]);
    let mut decoder = Vp8Decoder::new();
    let error = decoder.decode(&packets[1]).unwrap_err().to_string();
    assert!(error.contains("key frame"), "{error}");
    assert_eq!(crc(&decoder.decode(&packets[0]).unwrap().unwrap()), RANDOM_0_CRCS[0]);
    // Nothing at all is no frame, and no error.
    assert!(decoder.decode(&[]).unwrap().is_none());
    assert!(decoder.header().is_none());
    assert_eq!(crc(&decoder.decode(&packets[1]).unwrap().unwrap()), RANDOM_0_CRCS[1]);
}

/// Dropping a decoder that still has work does not wait for all of it, and does
/// not hang.
#[test]
fn a_busy_decoder_can_be_dropped() {
    let packets = packets(RANDOM[1]);
    for threads in [2, 9] {
        let mut decoder = Vp8Decoder::with_threads(threads);
        packets.iter().for_each(|packet| decoder.start(packet));
    }
}
