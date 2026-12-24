//! MPEG audio decoding: the decoded samples against ffmpeg's float decoders,
//! the info frame, streams that start in the middle, changes in the middle
//! of a stream, free format, CRCs and damaged frames.
//!
//! The fixtures and their expected samples are described in
//! `tests/fixtures/README.md`.

use lite_encoder::codec::mp3::{FrameHeader, FrameReader, Layer, Mp3Decoder, Version};
use lite_encoder::Error;

const STEREO: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.mp3");
const STEREO_EXPECTED: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.f32-every16");
const MONO: &[u8] = include_bytes!("fixtures/mp3-mono-22k.mp3");
const MONO_EXPECTED: &[u8] = include_bytes!("fixtures/mp3-mono-22k.f32-every16");
const LAYER2: &[u8] = include_bytes!("fixtures/mp2-stereo-48k.mp2");
const LAYER2_EXPECTED: &[u8] = include_bytes!("fixtures/mp2-stereo-48k.f32-every16");

fn frames(data: &[u8]) -> Vec<Vec<u8>> {
    FrameReader::new(data).map(<[u8]>::to_vec).collect()
}

/// Interleave one frame's channels.
fn interleave(channels: &[Vec<f32>]) -> Vec<f32> {
    let length = channels.first().map_or(0, Vec::len);
    (0..length).flat_map(|i| channels.iter().map(move |c| c[i])).collect()
}

/// Decode a list of frames with one decoder, interleaved.
fn decode_with(decoder: &mut Mp3Decoder, frames: &[Vec<u8>]) -> Vec<f32> {
    frames.iter().flat_map(|f| interleave(&decoder.decode(f).unwrap())).collect()
}

fn decode_all(frames: &[Vec<u8>]) -> Vec<f32> {
    decode_with(&mut Mp3Decoder::new(), frames)
}

/// Our samples at every 16th position against ffmpeg's, within 2^-14, and
/// the sample count exactly.
fn check_fixture(data: &[u8], expected: &[u8], per_channel: usize, channels: usize) {
    let samples = decode_all(&frames(data));
    assert_eq!(samples.len(), per_channel * channels);
    let expected: Vec<f32> =
        expected.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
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
    check_fixture(STEREO, STEREO_EXPECTED, 28 * 1152, 2);
}

#[test]
fn mono_fixture_matches_ffmpeg() {
    check_fixture(MONO, MONO_EXPECTED, 29 * 576, 1);
}

#[test]
fn layer2_fixture_matches_ffmpeg() {
    check_fixture(LAYER2, LAYER2_EXPECTED, 17 * 1152, 2);
}

#[test]
fn reads_the_fixtures_headers_and_info() {
    // Delay, padding and frame count as ffprobe derives them: 1105 samples
    // to skip at the start are the delay plus the decoder's own 529.
    for (data, version, rate, frame_count, padding) in [
        (STEREO, Version::Mpeg1, 44100, 28, 810),
        (MONO, Version::Mpeg2, 22050, 29, 693),
    ] {
        let reader = FrameReader::new(data);
        let info = reader.info();
        assert_eq!(info.frames, Some(frame_count));
        assert_eq!((info.delay, info.padding), (Some(576), Some(padding)));
        // The info frame itself is not among the frames.
        let frames = frames(data);
        assert_eq!(frames.len(), frame_count as usize);
        let header = FrameHeader::parse(&frames[0]).unwrap();
        assert_eq!((header.version, header.sample_rate), (version, rate));
        assert_eq!(header.layer, Layer::III);
    }
    let reader = FrameReader::new(LAYER2);
    assert_eq!(reader.info().frames, None);
    assert_eq!(reader.count(), 17);
}

#[test]
fn a_stream_cut_from_a_longer_one_starts_with_silence() {
    let frames = frames(STEREO);
    let whole = decode_all(&frames);
    // Frame 12 starts its data 449 bytes back, in frame 10.
    let mut decoder = Mp3Decoder::new();
    let cut = decode_with(&mut decoder, &frames[12..]);
    assert_eq!(cut.len(), (28 - 12) * 1152 * 2);
    let lost = decoder.lost_frames() as usize;
    assert_eq!(lost, 2);
    let frame = 1152 * 2;
    assert!(cut[..lost * frame].iter().all(|&s| s == 0.0));
    // The first frame with data lacks what overlaps from before; after it
    // the samples are those of the whole stream.
    assert!(cut[lost * frame..(lost + 1) * frame].iter().any(|&s| s != 0.0));
    let from = lost + 1;
    assert_eq!(cut[from * frame..], whole[(12 + from) * frame..]);

    // A decoder that was told about the gap does the same, and one that saw
    // the frames before it does not lose any.
    let mut decoder = Mp3Decoder::new();
    decode_with(&mut decoder, &frames[..11]);
    decoder.note_gap();
    decode_with(&mut decoder, &frames[12..]);
    assert_eq!(decoder.lost_frames(), 2);
    let mut decoder = Mp3Decoder::new();
    decode_with(&mut decoder, &frames);
    assert_eq!(decoder.lost_frames(), 0);
}

#[test]
fn a_new_sample_rate_starts_over() {
    let joined = [frames(STEREO), frames(MONO), frames(LAYER2)].concat();
    let mut decoder = Mp3Decoder::new();
    let samples = decode_with(&mut decoder, &joined);
    let want = [STEREO, MONO, LAYER2].map(|data| decode_all(&frames(data))).concat();
    assert_eq!(samples, want);
    assert_eq!(decoder.lost_frames(), 0);
    // The reader finds the start of the next stream too, but the last frame
    // before it has no header of its own kind behind it.
    let raw: Vec<u8> = joined.concat();
    assert_eq!(FrameReader::new(&raw).count(), 28 + 29 + 17 - 2);
}

#[test]
fn the_sound_goes_on_across_a_new_channel_count() {
    // A frame with no data after sound: what comes out is the end of that
    // sound, fading in the filters. It has to be the same for the left
    // channel whether the frame is stereo or mono.
    let after_stereo = |mode: u8| {
        let mut decoder = Mp3Decoder::new();
        decode_with(&mut decoder, &frames(STEREO)[..20]);
        // 32 kbit/s at the same rate, 104 bytes.
        let mut silent = vec![0xff, 0xfb, 0x10, mode];
        silent.resize(104, 0);
        decoder.decode(&silent).unwrap()
    };
    let stereo = after_stereo(0x00);
    let mono = after_stereo(0xc0);
    assert_eq!((stereo.len(), mono.len()), (2, 1));
    assert_eq!(mono[0].len(), 1152);
    assert!(mono[0].iter().any(|&s| s != 0.0));
    assert_eq!(mono[0], stereo[0]);
}

#[test]
fn free_format_decodes_the_same() {
    for data in [STEREO, MONO, LAYER2] {
        let plain = frames(data);
        let mut free = plain.clone();
        for frame in &mut free {
            // bitrate_index 0; the padding bit stays.
            frame[2] &= 0x0f;
        }
        assert_eq!(FrameHeader::parse(&free[0]).unwrap().bitrate, None);
        let raw = free.concat();
        assert_eq!(frames(&raw), free);
        assert_eq!(decode_all(&free), decode_all(&plain));
    }
}

/// The CRC of 11172-3 section 2.4.3.1, one byte at a time.
fn crc(parts: &[&[u8]]) -> u16 {
    parts.iter().copied().flatten().fold(0xffff, |crc, &byte| {
        (0..8).fold(crc ^ u16::from(byte) << 8, |crc, _| {
            crc << 1 ^ if crc & 0x8000 != 0 { 0x8005 } else { 0 }
        })
    })
}

/// Give a Layer III frame a CRC. Free format, so that the two bytes more do
/// not have to come out of the sound.
fn protect(frame: &[u8]) -> Vec<u8> {
    let header = FrameHeader::parse(frame).unwrap();
    let side_info = match (header.version, header.channels) {
        (Version::Mpeg1, 2) => 32,
        (Version::Mpeg1, _) | (_, 2) => 17,
        _ => 9,
    };
    let mut out = frame.to_vec();
    out[1] &= !1;
    out[2] &= 0x0f;
    let crc = crc(&[&out[2..4], &out[4..4 + side_info]]);
    out.splice(4..4, crc.to_be_bytes());
    out
}

#[test]
fn compares_the_crc_but_decodes_anyway() {
    for data in [STEREO, MONO] {
        let plain = frames(data);
        let mut protected: Vec<Vec<u8>> = plain.iter().map(|f| protect(f)).collect();
        let want = decode_all(&plain);
        let mut decoder = Mp3Decoder::new();
        assert_eq!(decode_with(&mut decoder, &protected), want);
        assert_eq!(decoder.crc_mismatches(), 0);
        protected[3][5] ^= 1;
        protected[9][4] ^= 0x80;
        let mut decoder = Mp3Decoder::new();
        assert_eq!(decode_with(&mut decoder, &protected), want);
        assert_eq!(decoder.crc_mismatches(), 2);
    }
}

#[test]
fn a_damaged_frame_is_an_error_and_decoding_goes_on() {
    let good = frames(STEREO);
    let mut decoder = Mp3Decoder::new();
    decode_with(&mut decoder, &good[..5]);
    // big_values of granule 0, channel 0: bits 32 to 40 of the side
    // information.
    let mut bad = good[5].clone();
    bad[8] = 0xff;
    let error = decoder.decode(&bad).unwrap_err();
    assert!(matches!(error, Error::Decode(_)), "{error}");
    // What follows decodes as if the stream started there.
    let mut fresh = Mp3Decoder::new();
    for frame in &good[6..] {
        assert_eq!(decoder.decode(frame).unwrap(), fresh.decode(frame).unwrap());
    }
    assert_eq!(decoder.lost_frames(), fresh.lost_frames());
    assert!(decoder.lost_frames() > 0);

    // A frame that is not whole.
    for length in [0, 3, 4, 100, good[0].len() - 1] {
        assert!(decoder.decode(&good[0][..length]).is_err(), "{length} bytes");
    }
}

#[test]
fn reset_forgets_the_stream() {
    let frames = frames(MONO);
    let mut decoder = Mp3Decoder::new();
    let first = decode_with(&mut decoder, &frames);
    decoder.reset();
    assert_eq!(decode_with(&mut decoder, &frames), first);
}

#[test]
fn damaged_streams_never_panic() {
    let mut state = 12345u32;
    let mut next = |limit: usize| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as usize % limit.max(1)
    };
    for data in [STEREO, MONO, LAYER2] {
        for round in 0..30 {
            let mut damaged = data.to_vec();
            for _ in 0..1 + next(40) {
                let at = next(damaged.len());
                match next(4) {
                    0 => damaged[at] ^= 1 << next(8),
                    1 => damaged[at] = 0,
                    2 => damaged[at] = 0xff,
                    _ => {
                        damaged.remove(at);
                    }
                }
            }
            // Every other round skips the reader, which would keep frames
            // with a damaged header away from the decoder.
            let frames = if round % 2 == 0 {
                frames(&damaged)
            } else {
                damaged.chunks(data.len() / 30).map(<[u8]>::to_vec).collect()
            };
            let mut decoder = Mp3Decoder::new();
            for frame in &frames {
                if let Ok(channels) = decoder.decode(frame) {
                    let header = FrameHeader::parse(frame).unwrap();
                    assert_eq!(channels.len(), usize::from(header.channels));
                    for samples in &channels {
                        assert_eq!(samples.len(), header.samples as usize);
                        assert!(samples.iter().all(|s| s.is_finite()));
                    }
                }
            }
        }
    }
}
