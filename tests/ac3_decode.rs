//! AC-3 and E-AC-3 decoding: the samples against ffmpeg's decoder, the gains
//! for loudness, the noise in place of missing sound, and damaged streams.
//!
//! The fixtures and their expected samples are described in
//! `tests/fixtures/README.md`.

use lite_encoder::audio::Speaker::{self, *};
use lite_encoder::codec::ac3::{
    is_intact, Ac3Decoder, AudioBlock, DynamicRange, FrameHeader, PacketReader,
};

const TOOLS: &[u8] = include_bytes!("fixtures/ac3-tools-5.1.ac3");
const TOOLS_EXPECTED: &[u8] = include_bytes!("fixtures/ac3-tools-5.1.f32-every61");
const STEREO: &[u8] = include_bytes!("fixtures/ac3-tools-stereo-44k.ac3");
const STEREO_EXPECTED: &[u8] = include_bytes!("fixtures/ac3-tools-stereo-44k.f32-every61");
const NOISE: &[u8] = include_bytes!("fixtures/ac3-noise-stereo-32k.ac3");
const E_TOOLS: &[u8] = include_bytes!("fixtures/eac3-tools-5.1.eac3");
const E_TOOLS_EXPECTED: &[u8] = include_bytes!("fixtures/eac3-tools-5.1.f32-every61");
const HYBRID: &[u8] = include_bytes!("fixtures/eac3-hybrid-stereo.eac3");
const HYBRID_EXPECTED: &[u8] = include_bytes!("fixtures/eac3-hybrid-stereo.f32-every61");
const SHORT: &[u8] = include_bytes!("fixtures/eac3-short-frames-7.1.eac3");
const SHORT_EXPECTED: &[u8] = include_bytes!("fixtures/eac3-short-frames-7.1.f32-every61");
const DUAL: &[u8] = include_bytes!("fixtures/eac3-two-programmes-44k.eac3");
const DUAL_EXPECTED: &[u8] = include_bytes!("fixtures/eac3-two-programmes-44k.f32-every61");
const HALF: &[u8] = include_bytes!("fixtures/eac3-half-rate-24k.eac3");
const HALF_EXPECTED: &[u8] = include_bytes!("fixtures/eac3-half-rate-24k.f32-every61");

fn packets(data: &[u8]) -> Vec<&[u8]> {
    PacketReader::new(data).collect()
}

fn decode_with(decoder: &mut Ac3Decoder, data: &[u8]) -> Vec<AudioBlock> {
    PacketReader::new(data).map(|packet| decoder.decode(packet).unwrap()).collect()
}

fn decode(data: &[u8]) -> Vec<AudioBlock> {
    decode_with(&mut Ac3Decoder::new(), data)
}

/// The samples of all blocks, interleaved.
fn interleave(blocks: &[AudioBlock]) -> Vec<f32> {
    let of_block = |block: &AudioBlock| {
        let length = block.planes[0].len();
        (0..length).flat_map(|i| block.planes.iter().map(move |p| p[i])).collect::<Vec<_>>()
    };
    blocks.iter().flat_map(of_block).collect()
}

/// Compares every 61st sample with ffmpeg's, and the number of samples.
fn check(data: &[u8], expected: &[u8], rate: u32, speakers: &[Speaker], packet_count: usize) {
    check_blocks(&decode(data), expected, rate, speakers, packet_count * 1536);
}

fn check_blocks(
    blocks: &[AudioBlock],
    expected: &[u8],
    rate: u32,
    speakers: &[Speaker],
    count: usize,
) {
    assert!(blocks.iter().all(|b| b.sample_rate == rate && b.speakers == speakers));
    let samples = interleave(blocks);
    assert_eq!(samples.len(), count * speakers.len());
    let expected = expected.as_chunks::<4>().0;
    assert_eq!(expected.len(), samples.len().div_ceil(61));
    for (i, (want, got)) in expected.iter().zip(samples.iter().step_by(61)).enumerate() {
        let want = f32::from_le_bytes(*want);
        assert!((got - want).abs() < 2e-5, "sample {}: {got}, not {want}", i * 61);
    }
}

#[test]
fn every_tool_gives_ffmpegs_samples() {
    let speakers = [FrontLeft, FrontRight, FrontCentre, LowFrequency, SideLeft, SideRight];
    check(TOOLS, TOOLS_EXPECTED, 48_000, &speakers, 6);
}

#[test]
fn stereo_tools_give_ffmpegs_samples() {
    check(STEREO, STEREO_EXPECTED, 44_100, &[FrontLeft, FrontRight], 7);
}

#[test]
fn headers_say_what_is_in_the_file() {
    let header = FrameHeader::parse(TOOLS).unwrap();
    assert!(!header.enhanced && header.lfe && header.starts_packet());
    assert_eq!((header.channels(), header.sample_rate, header.samples()), (6, 48_000, 1536));
    assert_eq!((header.length, header.bit_rate()), (768, 192_000));
    let header = FrameHeader::parse(NOISE).unwrap();
    assert_eq!((header.channels(), header.sample_rate), (2, 32_000));
    assert_eq!((header.length, header.bit_rate()), (384, 64_000));
    assert_eq!(header.dialogue_level[0], 21);
}

/// The power of the differences between two decodings.
fn difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / a.len() as f32
}

#[test]
fn noise_takes_the_place_of_missing_sound() {
    let noisy = interleave(&decode(NOISE));
    // The same every time, and from the frame alone.
    assert_eq!(noisy, interleave(&decode(NOISE)));
    let mut quiet = Ac3Decoder::new();
    quiet.set_noise(false);
    let quiet = interleave(&decode_with(&mut quiet, NOISE));
    // What ffmpeg's noise adds to the same file has a power of 6.0e-7.
    let power = difference(&noisy, &quiet);
    assert!((3e-7..1.2e-6).contains(&power), "{power}");
    // A file that wants no noise gets none.
    let mut decoder = Ac3Decoder::new();
    decoder.set_noise(false);
    assert_eq!(interleave(&decode_with(&mut decoder, TOOLS)), interleave(&decode(TOOLS)));
}

#[test]
fn gains_follow_the_settings() {
    let mut decoder = Ac3Decoder::new();
    decoder.set_noise(false);
    let normal = interleave(&decode_with(&mut decoder, NOISE));
    let peak = |samples: &[f32]| samples.iter().fold(0f32, |peak, s| peak.max(s.abs()));
    // Dialogue is 21 dB below full scale in this file, and 10 dB softer here.
    decoder.reset();
    decoder.set_dialogue_level(Some(31));
    let soft = interleave(&decode_with(&mut decoder, NOISE));
    assert!((peak(&normal) / peak(&soft) - 10f32.sqrt()).abs() < 1e-3);
    // The other file has gains for each block, and some frames have one for
    // heavy compression.
    let with = |range| {
        let mut decoder = Ac3Decoder::new();
        decoder.set_dynamic_range(range);
        interleave(&decode_with(&mut decoder, TOOLS))
    };
    let line = interleave(&decode(TOOLS));
    assert_eq!(with(DynamicRange::Line), line);
    assert!(difference(&with(DynamicRange::Full), &line) > 1e-5);
    assert!(difference(&with(DynamicRange::Heavy), &line) > 1e-5);
}

#[test]
fn a_damaged_frame_costs_that_frame_only() {
    let clean = decode(TOOLS);
    let frames = packets(TOOLS);
    let mut decoder = Ac3Decoder::new();
    for (number, frame) in frames.iter().enumerate() {
        if number != 2 {
            let got = decoder.decode(frame).unwrap();
            // The first block after the silence lacks what the lost frame
            // would have added to it.
            let from = if number == 3 { 256 } else { 0 };
            for (got, want) in got.planes.iter().zip(&clean[number].planes) {
                assert_eq!(got[from..], want[from..], "frame {number}");
            }
            assert_eq!(got.planes[0][..256] == clean[number].planes[0][..256], number != 3);
            continue;
        }
        for place in [2, 100, 400, frame.len() - 1] {
            let mut bad = frame.to_vec();
            bad[place] ^= 0x10;
            assert!(!is_intact(&bad));
            assert!(decoder.decode(&bad).is_err(), "byte {place}");
        }
        assert!(decoder.decode(&frame[..500]).is_err());
        assert!(decoder.decode(&[]).is_err());
    }
}

#[test]
fn bytes_in_the_wrong_order_are_put_right() {
    let swapped: Vec<u8> = TOOLS.chunks(2).flat_map(|pair| [pair[1], pair[0]]).collect();
    let mut decoder = Ac3Decoder::new();
    let blocks: Vec<AudioBlock> =
        swapped.chunks(768).map(|frame| decoder.decode(frame).unwrap()).collect();
    assert_eq!(blocks, decode(TOOLS));
}

#[test]
fn a_new_kind_of_sound_starts_over() {
    let mut decoder = Ac3Decoder::new();
    let joined = [decode_with(&mut decoder, TOOLS), decode_with(&mut decoder, STEREO)].concat();
    assert_eq!(joined[6].speakers.len(), 2);
    // Left and right go on from the frame before. That is only in the first
    // block, and everything after it is as in the file alone.
    let alone = decode(STEREO);
    assert_eq!(joined[6].planes[0][256..], alone[0].planes[0][256..]);
    assert_eq!(joined[7..], alone[1..]);
}

#[test]
fn enhanced_tools_give_ffmpegs_samples() {
    let speakers = [FrontLeft, FrontRight, FrontCentre, LowFrequency, SideLeft, SideRight];
    check(E_TOOLS, E_TOOLS_EXPECTED, 48_000, &speakers, 4);
}

#[test]
fn the_hybrid_transform_gives_ffmpegs_samples() {
    check(HYBRID, HYBRID_EXPECTED, 48_000, &[FrontLeft, FrontRight], 3);
}

#[test]
fn two_programmes_come_out_side_by_side() {
    let blocks = decode(DUAL);
    assert_eq!(blocks.len(), 6);
    check_blocks(&blocks, DUAL_EXPECTED, 44_100, &[FrontLeft, FrontRight], 6 * 512);
}

/// Half the sample rate, enhanced coupling, and offsets and gains that change
/// from block to block: ffmpeg has none of the first two, and reads the others
/// in another way than the standard. The samples are this decoder's own, from
/// when each of these fields was checked against the standard.
#[test]
fn what_only_the_standard_has_stays_as_it_is() {
    let mut decoder = Ac3Decoder::new();
    decoder.set_noise(false);
    let blocks = decode_with(&mut decoder, HALF);
    check_blocks(&blocks, HALF_EXPECTED, 24_000, &[FrontLeft, FrontRight], 4 * 1536);
}

/// Frames of three blocks, each with a second one that has four channels: two
/// take the place of the sides in the first, two are new.
#[test]
fn a_dependent_frame_makes_5_1_into_7_1() {
    let speakers = [
        FrontLeft,
        FrontRight,
        FrontCentre,
        LowFrequency,
        BackLeft,
        BackRight,
        SideLeft,
        SideRight,
    ];
    let blocks = decode(SHORT);
    assert_eq!(blocks.len(), 6);
    check_blocks(&blocks, SHORT_EXPECTED, 48_000, &speakers, 6 * 768);

    // Several packets in one, as in an MP4 file.
    let mut decoder = Ac3Decoder::new();
    let joined = decoder.decode(SHORT).unwrap();
    assert_eq!(joined.planes[0].len(), 6 * 768);
    assert_eq!(interleave(&[joined]), interleave(&blocks));
}

#[test]
fn a_damaged_dependent_frame_costs_its_channels() {
    let mut damaged = SHORT.to_vec();
    // Each frame has 520 bytes: one byte in the second one of the third packet,
    // and one in the first of the fourth.
    damaged[1040 * 2 + 520 + 300] ^= 1;
    damaged[1040 * 3 + 300] ^= 1;
    let mut decoder = Ac3Decoder::new();
    let clean = decode(SHORT);
    let frames: Vec<&[u8]> = damaged.chunks(1040).collect();
    for frame in &frames[..2] {
        decoder.decode(frame).unwrap();
    }
    // The 5.1 channels are there, and the two that are only in the damaged
    // frame are silent.
    let third = decoder.decode(frames[2]).unwrap();
    assert_eq!(third.speakers, clean[2].speakers);
    assert_eq!(third.planes[0], clean[2].planes[0]);
    assert!(third.planes[4..6].iter().flatten().all(|&s| s == 0.0));
    assert!(third.planes[6..8].iter().all(|plane| plane.iter().any(|&s| s != 0.0)));
    assert_eq!(decoder.damaged_frames(), 1);
    assert!(decoder.decode(frames[3]).is_err());
    assert_eq!(decoder.damaged_frames(), 2);
    let fifth = decoder.decode(frames[4]).unwrap();
    for (got, want) in fifth.planes.iter().zip(&clean[4].planes) {
        assert_eq!(got[256..], want[256..]);
    }
    // In one packet the damaged moment is silent, and the rest stays.
    let joined = Ac3Decoder::new().decode(&damaged).unwrap();
    assert!(joined.planes[0][3 * 768..4 * 768].iter().all(|&s| s == 0.0));
    assert_eq!(joined.planes[0][5 * 768..], clean[5].planes[0][..]);
}

/// A bit makes the frame that stands alone in the second packet look like one
/// that adds channels to the first, and what adds channels to it comes along.
#[test]
fn a_frame_that_seems_to_belong_to_another_changes_nothing_there() {
    let mut damaged = SHORT[..2 * 1040].to_vec();
    damaged[1040 + 2] ^= 0x40;
    let packets = packets(&damaged);
    assert_eq!(packets.len(), 1);
    let block = Ac3Decoder::new().decode(packets[0]).unwrap();
    assert_eq!(block, decode(SHORT)[0]);
}

/// Makes the checksum at the end of a frame right again.
fn sign(frame: &mut [u8]) {
    let (sound, checksum) = frame.split_last_chunk_mut::<2>().unwrap();
    let crc = sound[2..].iter().fold(0u16, |crc, &byte| {
        (0..8).fold(crc ^ u16::from(byte) << 8, |crc, _| match crc & 0x8000 {
            0 => crc << 1,
            _ => crc << 1 ^ 0x8005,
        })
    });
    *checksum = crc.to_be_bytes();
}

/// With a right checksum the decoder has to read what makes no sense. It may
/// refuse it, and must neither panic nor make a noise that is out of bounds.
#[test]
fn nonsense_with_a_right_checksum_does_no_harm() {
    let mut refused = 0;
    for data in [TOOLS, STEREO, E_TOOLS, HYBRID, DUAL, HALF, &SHORT[..520]] {
        let packet = packets(data)[0];
        for bit in 32..240 {
            let mut frame = packet.to_vec();
            frame[bit / 8] ^= 0x80 >> (bit % 8);
            sign(&mut frame);
            match Ac3Decoder::new().decode(&frame) {
                Ok(block) => {
                    assert!(block.planes.iter().flatten().all(|sample| sample.abs() < 1e4));
                }
                Err(_) => refused += 1,
            }
        }
    }
    assert!(refused > 100, "{refused}");
}
