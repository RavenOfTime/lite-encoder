//! AAC-LC decoding: the decoded samples against ffmpeg's float decoder, the
//! AAC tracks of the MP4 and Matroska fixtures, ADTS framing, refused
//! streams and damaged frames.
//!
//! The fixtures and their expected samples are described in
//! `tests/fixtures/README.md`.

use lite_encoder::codec::aac::adts::AdtsReader;
use lite_encoder::codec::aac::{AacDecoder, AudioBlock};
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::Codec;

const STEREO: &[u8] = include_bytes!("fixtures/aac-stereo-48k.aac");
const STEREO_EXPECTED: &[u8] = include_bytes!("fixtures/aac-stereo-48k.f32-every16");
const SURROUND: &[u8] = include_bytes!("fixtures/aac-51-48k.aac");
const SURROUND_EXPECTED: &[u8] = include_bytes!("fixtures/aac-51-48k.f32-every16");
const MONO: &[u8] = include_bytes!("fixtures/aac-mono-8k.aac");
const MONO_EXPECTED: &[u8] = include_bytes!("fixtures/aac-mono-8k.f32-every16");

/// LC, 48 kHz, stereo.
const LC_48K_STEREO: [u8; 2] = [0x11, 0x90];

/// Pack `(value, bit count)` fields into bytes, most significant bit first.
fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
    let mut bits = Vec::new();
    for &(value, count) in fields {
        for i in (0..count).rev() {
            bits.push(((value >> i) & 1) as u8);
        }
    }
    bits.chunks(8)
        .map(|c| c.iter().enumerate().fold(0u8, |b, (i, &bit)| b | bit << (7 - i)))
        .collect()
}

/// Every ADTS frame's header bytes and raw data block.
fn adts_frames(data: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut reader = AdtsReader::new(data);
    let mut config = Vec::new();
    let mut blocks = Vec::new();
    while let Some(frame) = reader.next_frame().unwrap() {
        if config.is_empty() {
            config = frame.header.audio_specific_config().unwrap();
        }
        blocks.push(frame.raw_data_block.to_vec());
    }
    (config, blocks)
}

/// The start value of ffmpeg's noise generator. The expected samples come from
/// ffmpeg, and with this start the noise in them is the same as ours.
const EXPECTED_NOISE_START: u32 = 0x1f2e_3d4c;

/// Decode a whole ADTS stream into interleaved samples.
fn decode_adts(data: &[u8]) -> Result<(Vec<f32>, u16), lite_encoder::Error> {
    let mut reader = AdtsReader::new(data);
    let mut decoder: Option<AacDecoder> = None;
    let mut samples = Vec::new();
    while let Some(frame) = reader.next_frame()? {
        if decoder.is_none() {
            let mut new = AacDecoder::new(&frame.header.audio_specific_config()?)?;
            new.set_noise_start(EXPECTED_NOISE_START);
            decoder = Some(new);
        }
        let block = decoder.as_mut().unwrap().decode(frame.raw_data_block)?;
        samples.extend_from_slice(&block.samples);
    }
    let channels = decoder.map(|d| d.channels()).unwrap_or(0);
    Ok((samples, channels))
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// Our samples at every 16th position against ffmpeg's, within 2^-14, and
/// the sample count exactly.
fn check_fixture(data: &[u8], expected: &[u8], channels: u16, per_channel: usize) {
    let (samples, got_channels) = decode_adts(data).unwrap();
    assert_eq!(got_channels, channels);
    assert_eq!(samples.len(), per_channel * usize::from(channels));
    let expected = floats(expected);
    assert_eq!(expected.len(), samples.len().div_ceil(16));
    let limit = 2f32.powi(-14);
    for (i, &want) in expected.iter().enumerate() {
        let got = samples[i * 16];
        assert!(
            (got - want).abs() <= limit,
            "sample {}: {got} against ffmpeg's {want}",
            i * 16
        );
    }
}

#[test]
fn stereo_fixture_matches_ffmpeg() {
    check_fixture(STEREO, STEREO_EXPECTED, 2, 25600);
}

#[test]
fn surround_fixture_matches_ffmpeg() {
    check_fixture(SURROUND, SURROUND_EXPECTED, 6, 25600);
}

#[test]
fn mono_fixture_matches_ffmpeg() {
    check_fixture(MONO, MONO_EXPECTED, 1, 5120);
}

/// Decode the first AAC track of a demuxer to its end.
fn decode_track(mut demuxer: Box<dyn Demuxer>) -> (usize, AudioBlock) {
    let track = demuxer
        .tracks()
        .iter()
        .find(|t| t.codec == Codec::Aac)
        .cloned()
        .unwrap();
    let mut decoder = AacDecoder::new(&track.extra_data).unwrap();
    let mut per_channel = 0;
    let mut last = None;
    while let Some(packet) = demuxer.read_packet().unwrap() {
        if packet.track != track.id {
            continue;
        }
        let block = decoder.decode(&packet.data).unwrap();
        per_channel += block.samples.len() / usize::from(block.channels);
        last = Some(block);
    }
    (per_channel, last.unwrap())
}

#[test]
fn decodes_the_aac_track_of_an_mp4_fixture() {
    let data = include_bytes!("fixtures/x264-aac-352x288.mp4");
    let (per_channel, last) = decode_track(Box::new(Mp4Demuxer::new(data).unwrap()));
    // 45 packets of 1024 samples, as ffmpeg decodes them.
    assert_eq!(per_channel, 45 * 1024);
    assert_eq!(last.channels, 1);
    assert_eq!(last.sample_rate, 44100);
}

#[test]
fn decodes_the_aac_track_of_an_mkv_fixture() {
    let data = include_bytes!("fixtures/x264-aac-352x288-codecdelay.mkv");
    let (per_channel, last) = decode_track(Box::new(MkvDemuxer::new(data).unwrap()));
    assert_eq!(per_channel, 45 * 1024);
    assert_eq!(last.channels, 1);
    assert_eq!(last.sample_rate, 44100);
}

/// Rewrite every frame of an ADTS stream with `edit(index, frame bytes)`.
fn rewrite_frames(data: &[u8], mut edit: impl FnMut(usize, &mut Vec<u8>)) -> Vec<u8> {
    let mut out = Vec::new();
    let mut position = 0;
    let mut index = 0;
    while position < data.len() {
        let length = (usize::from(data[position + 3] & 3) << 11)
            | (usize::from(data[position + 4]) << 3)
            | usize::from(data[position + 5] >> 5);
        let mut frame = data[position..position + length].to_vec();
        edit(index, &mut frame);
        out.extend_from_slice(&frame);
        position += length;
        index += 1;
    }
    out
}

fn set_frame_length(frame: &mut [u8], length: usize) {
    frame[3] = (frame[3] & !3) | ((length >> 11) as u8 & 3);
    frame[4] = (length >> 3) as u8;
    frame[5] = (frame[5] & 0x1f) | (((length & 7) as u8) << 5);
}

#[test]
fn skips_the_crc_of_protected_frames() {
    let protected = rewrite_frames(STEREO, |_, frame| {
        // protection_absent 0, then two CRC bytes after the 7-byte header.
        frame[1] &= !1;
        frame.splice(7..7, [0xa5, 0x5a]);
        let length = frame.len();
        set_frame_length(frame, length);
    });
    assert_eq!(protected.len(), STEREO.len() + 2 * 25);
    let (plain, _) = decode_adts(STEREO).unwrap();
    let (checked, _) = decode_adts(&protected).unwrap();
    assert_eq!(plain, checked);
}

#[test]
fn refuses_a_rate_change_mid_stream() {
    let changed = rewrite_frames(STEREO, |index, frame| {
        if index == 3 {
            // samplingFrequencyIndex 3 (48 kHz) becomes 4 (44.1 kHz).
            frame[2] = (frame[2] & !0x3c) | (4 << 2);
        }
    });
    let mut reader = AdtsReader::new(&changed);
    for _ in 0..3 {
        reader.next_frame().unwrap().unwrap();
    }
    let error = reader.next_frame().unwrap_err().to_string();
    assert!(error.contains("sample rate"), "{error}");
}

#[test]
fn refuses_two_raw_data_blocks_in_a_frame() {
    let doubled = rewrite_frames(STEREO, |index, frame| {
        if index == 0 {
            frame[6] |= 1;
        }
    });
    let error = AdtsReader::new(&doubled).next_frame().unwrap_err().to_string();
    assert!(error.contains("2 raw data blocks"), "{error}");
}

fn refusal(config: &[u8]) -> String {
    match AacDecoder::new(config) {
        Ok(_) => panic!("config {config:02x?} was accepted"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn refuses_other_object_types_by_name() {
    // Object type, 48 kHz, stereo, 1024-sample frames.
    let config = |object_type: u32| pack(&[(object_type, 5), (3, 4), (2, 4), (0, 3)]);
    assert!(refusal(&config(1)).contains("AAC Main is not decoded"));
    assert!(refusal(&config(4)).contains("AAC LTP is not decoded"));
    // SBR: object type 5, core rate 24 kHz, stereo, extension rate 48 kHz,
    // then object type 2.
    let sbr = pack(&[(5, 5), (6, 4), (2, 4), (3, 4), (2, 5), (0, 3)]);
    assert!(refusal(&sbr).contains("HE-AAC (SBR) is not decoded"));
    // LC followed by the backward-compatible SBR signal: sync 0x2b7, object
    // type 5, present.
    let signalled = pack(&[(2, 5), (6, 4), (2, 4), (0, 3), (0x2b7, 11), (5, 5), (1, 1), (3, 4)]);
    assert!(refusal(&signalled).contains("HE-AAC (SBR) is not decoded"));
}

#[test]
fn refuses_960_sample_frames() {
    let config = pack(&[(2, 5), (3, 4), (2, 4), (1, 1), (0, 2)]);
    let error = refusal(&config);
    assert!(error.contains("960-sample AAC frames are not decoded"), "{error}");
}

#[test]
fn refuses_sbr_data_in_a_fill_element() {
    let mut decoder = AacDecoder::new(&LC_48K_STEREO).unwrap();
    // fill_element with one byte of payload: extension type 13 (SBR data)
    // and four more bits, then the end element.
    let block = pack(&[(6, 3), (1, 4), (13, 4), (0, 4), (7, 3), (0, 6)]);
    let error = decoder.decode(&block).unwrap_err().to_string();
    assert!(error.contains("HE-AAC (SBR) is not decoded"), "{error}");
}

#[test]
fn decodes_with_a_program_config_element() {
    // Configuration 0 with a PCE listing one front pair, tag 0: the same
    // layout as configuration 2, so the stereo fixture decodes the same.
    let config = pack(&[
        (2, 5),
        (3, 4),
        (0, 4),
        (0, 3),
        // tag, object type, rate, 1 front, 0 side, 0 back, 0 LFE, 0 data,
        // 0 coupling, no mixdowns.
        (0, 4),
        (1, 2),
        (3, 4),
        (1, 4),
        (0, 4),
        (0, 4),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 3),
        // The front element: a pair with tag 0.
        (1, 1),
        (0, 4),
        // Byte alignment, then an empty comment.
        (0, 1),
        (0, 8),
    ]);
    let (plain_config, blocks) = adts_frames(STEREO);
    let mut with_pce = AacDecoder::new(&config).unwrap();
    let mut plain = AacDecoder::new(&plain_config).unwrap();
    assert_eq!(with_pce.channels(), 2);
    for block in &blocks {
        assert_eq!(with_pce.decode(block).unwrap(), plain.decode(block).unwrap());
    }
}

#[test]
fn refuses_elements_that_do_not_match_the_layout() {
    let (_, blocks) = adts_frames(STEREO);
    // A channel pair where configuration 1 wants a single channel.
    let mut mono = AacDecoder::new(&pack(&[(2, 5), (3, 4), (1, 4), (0, 3)])).unwrap();
    assert!(mono.decode(&blocks[0]).is_err());
    // Configuration 3 wants a single channel before the pair.
    let mut three = AacDecoder::new(&pack(&[(2, 5), (3, 4), (3, 4), (0, 3)])).unwrap();
    assert!(three.decode(&blocks[0]).is_err());
}

#[test]
fn a_cut_frame_is_an_error_and_the_next_frame_decodes() {
    // The mono fixture has no noise bands, so the frame after the damage
    // depends on nothing but the overlap the damage cleared.
    let (config, blocks) = adts_frames(MONO);
    let mut decoder = AacDecoder::new(&config).unwrap();
    for block in &blocks[..2] {
        decoder.decode(block).unwrap();
    }
    let cut = &blocks[2][..blocks[2].len() / 2];
    assert!(decoder.decode(cut).is_err());
    let after = decoder.decode(&blocks[3]).unwrap();
    assert_eq!(after.samples.len(), 1024);
    // It starts from silence: it matches a fresh decoder that sees only
    // that frame.
    let mut fresh = AacDecoder::new(&config).unwrap();
    assert_eq!(fresh.decode(&blocks[3]).unwrap(), after);
}

#[test]
fn damaged_frames_never_panic() {
    for data in [STEREO, SURROUND, MONO] {
        let (config, blocks) = adts_frames(data);
        let mut decoder = AacDecoder::new(&config).unwrap();
        let check = |result: Result<AudioBlock, lite_encoder::Error>| {
            if let Ok(block) = result {
                assert_eq!(block.samples.len(), 1024 * usize::from(block.channels));
                assert!(block.samples.iter().all(|s| s.is_finite()));
            }
        };
        // Every cut of the first frames.
        for block in blocks.iter().take(3) {
            for length in 0..block.len() {
                check(decoder.decode(&block[..length]));
            }
        }
        // Bit flips, bytes forced to 0 or 0xff, over every frame.
        let mut state = 12345u32;
        let mut next = |limit: usize| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as usize % limit.max(1)
        };
        for _ in 0..4 {
            for block in &blocks {
                let mut damaged = block.clone();
                if damaged.is_empty() {
                    continue;
                }
                for _ in 0..1 + next(4) {
                    let at = next(damaged.len());
                    match next(3) {
                        0 => damaged[at] ^= 1 << next(8),
                        1 => damaged[at] = 0,
                        _ => damaged[at] = 0xff,
                    }
                }
                check(decoder.decode(&damaged));
            }
        }
    }
}
