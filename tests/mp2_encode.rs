//! Our own encoder for MPEG audio Layer II, judged by our decoder.

use lite_encoder::codec::mp2_encode::{bit_rates, Mp2Encoder, Mp2Settings, SAMPLE_RATES};
use lite_encoder::codec::mp3::{FrameHeader, FrameReader, Layer, Mode, Mp3Decoder};

/// A chord with a rustle of many tones that comes and goes, by channel. Nothing is
/// above two fifths of the sample rate: the format leaves out what is close to half
/// of it.
fn sound(sample_rate: u32, channels: usize, count: usize) -> Vec<f32> {
    let mut state = 7u32;
    let rustle: Vec<(f32, f32)> = (0..60)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (0.4 * (state >> 16) as f32 / 65536.0, (state & 0xffff) as f32 / 10_000.0)
        })
        .collect();
    let mut out = Vec::with_capacity(channels * count);
    for i in 0..count {
        let t = i as f32 / sample_rate as f32;
        let tone = |hertz: f32| (t * hertz * std::f32::consts::TAU).sin();
        let rustle: f32 = rustle.iter().map(|(step, from)| (i as f32 * step * std::f32::consts::TAU + from).sin()).sum();
        let loudness = if (i / 5000).is_multiple_of(2) { 0.02 } else { 0.0005 };
        for channel in 0..channels {
            let second = if channel == 0 { tone(660.0) } else { tone(1500.0) };
            out.push(0.3 * tone(440.0) + 0.2 * second + loudness * rustle);
        }
    }
    out
}

fn settings(sample_rate: u32, channels: usize, bit_rate: u32) -> Mp2Settings {
    Mp2Settings { sample_rate, channels: channels as u16, bit_rate }
}

fn encode(samples: &[f32], settings: Mp2Settings) -> Vec<Vec<u8>> {
    let mut encoder = Mp2Encoder::new(settings).unwrap();
    let mut frames = encoder.encode(samples).unwrap();
    frames.extend(encoder.finish());
    frames
}

/// Decodes frames to interleaved samples, without the delay.
fn decode(frames: &[Vec<u8>], count: usize) -> Vec<f32> {
    let stream = frames.concat();
    let mut decoder = Mp3Decoder::new();
    let mut out = Vec::new();
    let mut found = 0;
    for frame in FrameReader::new(&stream) {
        let channels = decoder.decode(frame).unwrap();
        for i in 0..channels[0].len() {
            out.extend(channels.iter().map(|channel| channel[i]));
        }
        found += 1;
    }
    assert_eq!((found, decoder.lost_frames()), (frames.len(), 0));
    let channels = out.len() / found / 1152;
    out[481 * channels..][..count].to_vec()
}

/// How much louder the sound is than what the other one is off, in dB.
fn ratio(sound: &[f32], other: &[f32]) -> f32 {
    let signal: f32 = sound.iter().map(|x| x * x).sum();
    let noise: f32 = sound.iter().zip(other).map(|(a, b)| (a - b) * (a - b)).sum();
    10.0 * (signal / noise).log10()
}

#[test]
fn every_rate_there_is_gives_frames_of_its_length() {
    for sample_rate in SAMPLE_RATES {
        for channels in [1, 2] {
            let count = 7 * 1152 + 321;
            let sound = sound(sample_rate, channels, count);
            let mut qualities = Vec::new();
            for bit_rate in bit_rates(sample_rate) {
                let what = format!("{sample_rate} Hz, {channels} channels, {bit_rate} b/s");
                let frames = encode(&sound, settings(sample_rate, channels, bit_rate));
                assert_eq!(frames.len(), (count + 481).div_ceil(1152), "{what}");
                for frame in &frames {
                    let header = FrameHeader::parse(frame).unwrap();
                    assert_eq!((header.layer, header.sample_rate), (Layer::II, sample_rate), "{what}");
                    assert_eq!((header.bitrate, header.channels), (Some(bit_rate), channels as u8), "{what}");
                    assert_eq!(header.frame_length(), Some(frame.len()), "{what}");
                }
                // Never a byte behind or ahead of the rate.
                let bytes = frames.iter().map(Vec::len).sum::<usize>() as u64;
                let due = frames.len() as u64 * 144 * u64::from(bit_rate) / u64::from(sample_rate);
                assert_eq!(bytes, due, "{what}");
                qualities.push(ratio(&sound, &decode(&frames, sound.len())));
            }
            // In between, more bits may go to higher tones that had none before.
            let (first, last) = (qualities[0], qualities[13]);
            assert!(last > first + 15.0, "{sample_rate} {channels}: {qualities:?}");
            // The low sampling rates have only a few levels for high tones.
            let least = if channels == 1 && sample_rate >= 32000 { 45.0 } else { 15.0 };
            assert!(last > least, "{sample_rate} {channels}: {qualities:?}");
        }
    }
}

#[test]
fn the_same_sound_gives_the_same_frames_however_it_is_cut() {
    let sound = sound(48000, 2, 20_000);
    let settings = settings(48000, 2, 192_000);
    let whole = encode(&sound, settings);
    let mut encoder = Mp2Encoder::new(settings).unwrap();
    let mut frames = Vec::new();
    for piece in sound.chunks(2 * 777) {
        frames.extend(encoder.encode(piece).unwrap());
    }
    frames.extend(encoder.finish());
    assert!(whole == frames);
    assert!(encoder.finish().is_empty() && encoder.encode(&sound).is_err());
}

/// Channels with nothing in common are sent apart if there are bits for that, and
/// channels that are the same are sent once.
#[test]
fn channels_are_joined_where_that_is_better() {
    let mono = sound(48000, 1, 30_000);
    let same: Vec<f32> = mono.iter().flat_map(|&x| [x, x]).collect();
    // The other one a second later is as good as another sound.
    let apart: Vec<f32> = mono.iter().zip(mono[9_000..].iter().chain(&mono)).flat_map(|(&a, &b)| [a, -b]).collect();
    let joined = |sound: &[f32], bit_rate| {
        let frames = encode(sound, settings(48000, 2, bit_rate));
        let modes: Vec<Mode> = frames.iter().map(|frame| FrameHeader::parse(frame).unwrap().mode).collect();
        // Readers would take the first frame for a mistake if the second one were
        // different.
        assert_eq!(modes[0], modes[1]);
        modes.iter().filter(|&&mode| mode == Mode::JointStereo).count() as f32 / modes.len() as f32
    };
    assert!(joined(&same, 128_000) > 0.8, "{}", joined(&same, 128_000));
    assert!(joined(&apart, 384_000) < 0.2, "{}", joined(&apart, 384_000));
    let quality = |bit_rate, channels| {
        let sound = if channels == 1 { &mono } else { &same };
        ratio(sound, &decode(&encode(sound, settings(48000, channels, bit_rate)), sound.len()))
    };
    // Of two channels that are the same, the second one takes little.
    assert!(quality(128_000, 2) > quality(96_000, 1) - 6.0, "{} {}", quality(128_000, 2), quality(96_000, 1));
}

/// What is hidden by something loud gets no bits: a faint tone right above a loud
/// one is left out, and stays if it is alone.
#[test]
fn bits_go_where_they_are_heard() {
    let tone = |hertz: f32, loudness: f32, i: usize| loudness * (i as f32 * hertz / 48000.0 * std::f32::consts::TAU).sin();
    let size = |sound: &[f32], hertz: f32| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, x) in sound.iter().enumerate() {
            let angle = i as f32 * hertz / 48000.0 * std::f32::consts::TAU;
            re += x * angle.cos();
            im += x * angle.sin();
        }
        2.0 * (re * re + im * im).sqrt() / sound.len() as f32
    };
    let faint = 0.0008;
    let alone: Vec<f32> = (0..48000).map(|i| tone(5000.0, faint, i)).collect();
    let hidden: Vec<f32> = (0..48000).map(|i| tone(4600.0, 0.7, i) + tone(5000.0, faint, i)).collect();
    let kept = |sound: &[f32]| {
        let decoded = decode(&encode(sound, settings(48000, 1, 56_000)), sound.len());
        size(&decoded[4800..43200], 5000.0) / faint
    };
    assert!((0.8..1.2).contains(&kept(&alone)), "{}", kept(&alone));
    // Noise in the same subband may be louder than it.
    let noise = decode(&encode(&hidden, settings(48000, 1, 56_000)), hidden.len());
    assert!(ratio(&hidden, &noise) > 20.0, "{}", ratio(&hidden, &noise));

    let silence = encode(&vec![0.0; 9600], settings(48000, 2, 192_000));
    assert!(silence.iter().all(|frame| frame[4..].iter().all(|&byte| byte == 0)));
    assert!(encode(&[], settings(48000, 2, 192_000)).is_empty());
}

#[test]
fn a_loud_sound_is_not_cut_off() {
    let sound: Vec<f32> = (0..24_000).map(|i| 0.5 * (i as f32 * 0.05).sin() + 0.5 * (i as f32 * 0.7).sin()).collect();
    let quality = ratio(&sound, &decode(&encode(&sound, settings(48000, 1, 384_000)), sound.len()));
    assert!(quality > 55.0, "{quality}");
    // Far too loud, but still a sound.
    let wild: Vec<f32> = sound.iter().map(|x| 100.0 * x).collect();
    assert!(decode(&encode(&wild, settings(48000, 1, 192_000)), wild.len()).iter().all(|x| x.abs() < 4.0));
}

#[test]
fn what_cannot_be_encoded_is_refused() {
    let new = |rate, channels, bits| Mp2Encoder::new(settings(rate, channels, bits)).map(|_| ());
    assert!(new(48000, 2, 192_000).is_ok() && new(16000, 1, 8_000).is_ok());
    for (rate, channels, bits) in
        [(96000, 2, 192_000), (8000, 1, 32_000), (0, 2, 192_000), (48000, 0, 192_000), (48000, 3, 192_000),
         (48000, 2, 200_000), (48000, 2, 8_000), (24000, 2, 384_000), (48000, 2, 0)]
    {
        assert!(new(rate, channels, bits).is_err(), "{rate} {channels} {bits}");
    }
    let mut encoder = Mp2Encoder::new(settings(48000, 2, 192_000)).unwrap();
    assert!(encoder.encode(&[0.0; 3]).is_err());
    assert!(encoder.encode(&[0.0, f32::NAN]).is_err());
}
