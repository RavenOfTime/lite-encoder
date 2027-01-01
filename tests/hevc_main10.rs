//! H.265 pictures with 10 bits a sample.
//!
//! The fixtures are documented in `tests/fixtures/README.md`. Their encoder put
//! a checksum of every picture into the stream, so nothing here depends on
//! another decoder.

use std::sync::mpsc;
use std::time::Duration;

use lite_encoder::codec::h265::decoder::{DecodedPicture, Outcome, PictureDecoder};
use lite_encoder::codec::h265::frontend::{AnyFrame, Frontend};
use lite_encoder::codec::h265::{annexb, info, nal::NalHeader};
use lite_encoder::media::DeepFrame;
use lite_encoder::Error;

/// P and B pictures, two slices each, coding tree blocks of 32x32. Colours are
/// BT.2020 with the HLG curve.
const HLG: &[u8] = include_bytes!("fixtures/x265-hevc-main10-pb-hlg-128x96.hevc");
/// Weighted prediction from fading pictures, coding tree blocks of 16x16.
const WEIGHTED: &[u8] = include_bytes!("fixtures/x265-hevc-main10-weighted-128x96.hevc");
/// Quantization parameters below 0, which 8 bits do not have. BT.2020 with the
/// PQ curve.
const FINE_PQ: &[u8] = include_bytes!("fixtures/x265-hevc-main10-fine-pq-96x64.hevc");

/// 8 bits.
const EIGHT: &[u8] = include_bytes!("fixtures/x265-hevc-ctb16-hash-128x96.hevc");

/// `SUFFIX_SEI_NUT`.
const SUFFIX_SEI: u8 = 40;

/// `picture_checksum` of the three colour components, from a decoded picture
/// hash SEI message (D.2.20).
fn coded_checksums(nal: &[u8]) -> Option<[u32; 3]> {
    if NalHeader::parse(nal)?.nal_unit_type != SUFFIX_SEI {
        return None;
    }
    // The bytes may have emulation prevention in them.
    let mut rbsp = Vec::new();
    let mut zeros = 0;
    for &byte in &nal[2..] {
        if byte == 3 && zeros >= 2 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        rbsp.push(byte);
    }
    // Payload type 132, 13 bytes, and a hash_type of 2.
    assert_eq!(rbsp[..3], [132, 13, 2]);
    let sums = rbsp[3..15].as_chunks::<4>().0;
    Some([0, 1, 2].map(|i| u32::from_be_bytes(sums[i])))
}

/// `checksumVal` (equation D-25) of samples with more than 8 bits, each of
/// which counts as two bytes.
fn checksum(plane: &[u16], width: usize) -> u32 {
    let mut sum = 0u32;
    for (y, row) in plane.chunks(width).enumerate() {
        for (x, &sample) in row.iter().enumerate() {
            let xor_mask = ((x & 255) ^ (y & 255) ^ (x >> 8) ^ (y >> 8)) as u32;
            let sample = u32::from(sample);
            sum = sum.wrapping_add((sample & 255) ^ xor_mask).wrapping_add((sample >> 8) ^ xor_mask);
        }
    }
    sum
}

fn checksums(frame: &DeepFrame) -> [u32; 3] {
    [0, 1, 2].map(|i| checksum(&frame.planes[i], frame.strides[i]))
}

fn units(stream: &[u8]) -> Vec<Vec<u8>> {
    annexb::access_units(stream)
}

fn nals(unit: &[u8]) -> Vec<&[u8]> {
    annexb::nal_units(unit).collect()
}

/// Every picture of a stream in decoding order. Each has to be the one that the
/// encoder saw.
fn check(stream: &[u8], size: (u32, u32), count: usize) -> Vec<DecodedPicture<DeepFrame>> {
    let mut decoder = PictureDecoder::new();
    let mut pictures = Vec::new();
    for unit in units(stream) {
        let nals = nals(&unit);
        let expected = nals.iter().find_map(|nal| coded_checksums(nal)).expect("a picture hash");
        let index = pictures.len();
        let Outcome::DeepPicture(picture) = decoder.decode(&nals).unwrap() else {
            panic!("picture {index} did not decode to more than 8 bits");
        };
        let frame = &picture.frame;
        // Nothing is cropped off these, so that the hash is that of the frame.
        assert_eq!((frame.width, frame.height), size);
        assert_eq!(frame.bit_depths, [10, 10]);
        assert_eq!(frame.strides, [size.0, size.0 / 2, size.0 / 2].map(|width| width as usize));
        assert_eq!(checksums(frame), expected, "picture {index} in decoding order");
        pictures.push(*picture);
    }
    assert_eq!(pictures.len(), count);
    pictures
}

#[test]
fn b_pictures_in_slices() {
    let pictures = check(HLG, (128, 96), 9);
    // All 10 bits are in use, not 8 moved up.
    assert!(pictures.iter().all(|picture| picture.frame.planes[0].iter().any(|sample| sample % 4 != 0)));
}

#[test]
fn weighted_prediction() {
    check(WEIGHTED, (128, 96), 8);
}

#[test]
fn quantization_parameters_below_zero() {
    check(FINE_PQ, (96, 64), 3);
}

/// What a decoder gives until its end: the time, size and checksums of each
/// picture, and errors in their places. On a thread of its own, since a decoder
/// that hangs would otherwise hang the test.
fn events(stream: &[Vec<u8>], threads: usize) -> Vec<String> {
    let stream = stream.to_vec();
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let mut decoder = Frontend::with_threads(threads);
        let mut events = Vec::new();
        let mut take = |result: Result<Vec<AnyFrame>, Error>| {
            let more = !matches!(&result, Ok(frames) if frames.is_empty());
            match result {
                Ok(frames) => events.extend(frames.iter().map(|frame| {
                    let AnyFrame::Deep(frame) = frame else { panic!("a picture of 8 bits") };
                    let time = frame.pts.as_millis();
                    format!("{time} {}x{} {:?}", frame.width, frame.height, checksums(frame))
                })),
                Err(error) => events.push(error.to_string()),
            }
            more
        };
        for (index, unit) in stream.iter().enumerate() {
            take(decoder.decode_any_depth(unit, Duration::from_millis(index as u64)));
        }
        while take(decoder.flush_any_depth()) {}
        let _ = sender.send(events);
    });
    receiver.recv_timeout(Duration::from_secs(60)).expect("the decoder hangs or panics")
}

#[test]
fn several_threads_give_the_same_pictures_in_display_order() {
    for stream in [HLG, WEIGHTED, FINE_PQ] {
        let units = units(stream);
        let mut decoded = Vec::new();
        for (time, picture) in check(stream, if stream == FINE_PQ { (96, 64) } else { (128, 96) }, units.len())
            .iter()
            .enumerate()
        {
            let DeepFrame { width, height, .. } = picture.frame;
            let event = format!("{time} {width}x{height} {:?}", checksums(&picture.frame));
            decoded.push((picture.pic_order_cnt, event));
        }
        decoded.sort();
        let expected: Vec<String> = decoded.into_iter().map(|(_, event)| event).collect();
        for threads in [1, 2, 5, 16] {
            assert_eq!(events(&units, threads), expected, "{threads} threads");
        }
    }
}

/// Bytes that are wrong give errors or other pictures, but always the same
/// ones, and nothing else.
#[test]
fn damaged_streams_do_no_harm() {
    let mut state = 0x2545_f491_u32;
    let mut next = |below: usize| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as usize % below
    };
    let mut errors = 0;
    for round in 0..45 {
        let mut units = units([HLG, WEIGHTED, FINE_PQ][round % 3]);
        for _ in 0..1 + round % 4 {
            let unit = next(units.len());
            let unit = &mut units[unit];
            // Not the parameter sets, which are the first few hundred bytes.
            let at = unit.len() / 2 + next(unit.len() / 2);
            unit[at] ^= 1 << next(8);
        }
        let one = events(&units, 1);
        errors += one.iter().filter(|event| event.contains("H.265")).count();
        assert_eq!(events(&units, 4), one, "round {round}");
    }
    assert!(errors > 10, "only {errors} errors");
}

/// The 8-bit calls do not pass off other pictures as theirs.
#[test]
fn eight_bit_calls_refuse_the_pictures() {
    let mut decoder = Frontend::new();
    let mut results: Vec<_> =
        units(HLG).iter().map(|unit| decoder.decode_access_unit(unit, Duration::ZERO)).collect();
    results.push(decoder.flush());
    let mut errors = 0;
    for result in results {
        match result {
            Ok(frames) => assert!(frames.is_empty()),
            Err(error) => {
                assert!(error.to_string().contains("10-bit"), "{error}");
                errors += 1;
            }
        }
    }
    assert!(errors > 0);
}

#[test]
fn eight_bit_pictures_are_the_same_in_both_calls() {
    let (mut plain, mut any) = (Frontend::new(), Frontend::new());
    let mut count = 0;
    let mut compare = |frames: Vec<lite_encoder::media::Frame>, any: Vec<AnyFrame>| {
        assert_eq!(frames.len(), any.len());
        for (frame, any) in frames.iter().zip(&any) {
            let AnyFrame::Eight(any) = any else { panic!("a picture of more than 8 bits") };
            assert_eq!((frame.pts, &frame.planes), (any.pts, &any.planes));
            count += 1;
        }
    };
    for (index, unit) in units(EIGHT).iter().enumerate() {
        let time = Duration::from_millis(index as u64);
        compare(plain.decode_access_unit(unit, time).unwrap(), any.decode_any_depth(unit, time).unwrap());
    }
    compare(plain.flush().unwrap(), any.flush_any_depth().unwrap());
    assert_eq!(count, 4);
}

/// Both streams have pictures of 128x96. The second starts with an IDR picture,
/// so the picture decoder has no trouble with it, but whoever takes the
/// pictures would.
#[test]
fn a_change_of_bit_depth_is_an_error_in_the_front_end() {
    let mut decoder = PictureDecoder::new();
    let both = [units(EIGHT), units(WEIGHTED), units(EIGHT)].concat();
    let mut kinds = Vec::new();
    for unit in &both {
        kinds.push(match decoder.decode(&nals(unit)).unwrap() {
            Outcome::Picture(_) => 8,
            Outcome::DeepPicture(picture) => {
                assert_eq!(Some(checksums(&picture.frame)), nals(unit).iter().find_map(|nal| coded_checksums(nal)));
                10
            }
            other => panic!("{other:?}"),
        });
    }
    assert_eq!(kinds, [vec![8; 4], vec![10; 8], vec![8; 4]].concat());

    let mut frontend = Frontend::new();
    let error = both.iter().find_map(|unit| frontend.decode_any_depth(unit, Duration::ZERO).err());
    let message = error.expect("the change is refused").to_string();
    assert!(message.contains("from 8-bit to 10-bit"), "{message}");
}

/// A picture that goes on from pictures of another depth, which no intact
/// stream has, is an error, and so is all that follows up to the next IDR
/// picture.
#[test]
fn references_of_another_depth_are_an_error() {
    let mut decoder = PictureDecoder::with_threads(3);
    let deep = units(WEIGHTED);
    // The parameter sets of the IDR picture without its slices.
    let sets: Vec<Vec<u8>> = nals(&deep[0])
        .into_iter()
        .filter(|nal| NalHeader::parse(nal).is_some_and(|header| (32..=34).contains(&header.nal_unit_type)))
        .map(<[u8]>::to_vec)
        .collect();
    let mut stream: Vec<Vec<Vec<u8>>> =
        units(EIGHT).iter().map(|unit| nals(unit).into_iter().map(<[u8]>::to_vec).collect()).collect();
    let before = stream.len();
    let follower = nals(&deep[1]).into_iter().map(<[u8]>::to_vec);
    stream.push(sets.into_iter().chain(follower).collect());
    stream.push(nals(&deep[0]).into_iter().map(<[u8]>::to_vec).collect());
    let mut results = Vec::new();
    for unit in &stream {
        decoder.start(&unit.iter().map(Vec::as_slice).collect::<Vec<_>>());
    }
    while let Some(result) = decoder.wait() {
        results.push(result);
    }
    assert_eq!(results.len(), before + 2);
    assert!(results[..before].iter().all(|result| matches!(result, Ok(Outcome::Picture(_)))));
    let message = results[before].as_ref().unwrap_err().to_string();
    assert!(message.contains("128x96 10-bit"), "{message}");
    assert!(matches!(results[before + 1], Ok(Outcome::DeepPicture(_))));
}

/// The matrix, the primaries and the curve that a player needs to show HDR
/// pictures.
#[test]
fn colour_labels_of_hdr_streams_are_read() {
    let labels = |stream: &[u8]| {
        let info = info::from_extra_data(stream).expect("an SPS");
        let colour = info.colour;
        assert_eq!((info.pixel_format.as_str(), info.profile.as_str()), ("yuv420p10le", "Main 10"));
        (colour.primaries, colour.transfer, colour.matrix)
    };
    assert_eq!(labels(HLG), (9, 18, 9));
    assert_eq!(labels(FINE_PQ), (9, 16, 9));
}
