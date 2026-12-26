//! The Opus encoder, with sound made here and decoded by our own decoder: final
//! states, levels of error, timing, rates and what is refused.

use lite_encoder::codec::opus::encoder::{
    OpusComplexity, OpusEncoder, OpusFrame, OpusMode, OpusPacket, OpusSettings,
};
use lite_encoder::codec::opus::OpusDecoder;

const TAU: f32 = std::f32::consts::TAU;
const FRAMES: [OpusFrame; 6] = [
    OpusFrame::Ms2_5,
    OpusFrame::Ms5,
    OpusFrame::Ms10,
    OpusFrame::Ms20,
    OpusFrame::Ms40,
    OpusFrame::Ms60,
];

fn settings(channels: u8, bitrate: u32) -> OpusSettings {
    OpusSettings {
        channels,
        bitrate,
        mode: OpusMode::Constant,
        frame: OpusFrame::Ms20,
        complexity: OpusComplexity::Normal,
    }
}

struct Encoded {
    packets: Vec<OpusPacket>,
    head: Vec<u8>,
    padding: usize,
}

fn encode(settings: &OpusSettings, samples: &[f32]) -> Encoded {
    let mut encoder = OpusEncoder::new(settings.clone()).unwrap();
    let mut packets = Vec::new();
    for part in samples.chunks(1000 * usize::from(settings.channels)) {
        packets.extend(encoder.encode(part).unwrap());
    }
    packets.extend(encoder.finish().unwrap());
    let head = encoder.head().to_bytes();
    Encoded { packets, head, padding: encoder.padding() as usize }
}

impl Encoded {
    /// The decoded sound without what is not meant to be heard, interleaved. Every
    /// packet must end in the encoder's state.
    fn decode(&self) -> Vec<f32> {
        let mut decoder = OpusDecoder::new(&self.head).unwrap();
        let channels = usize::from(decoder.channels());
        let mut out = Vec::new();
        for (number, packet) in self.packets.iter().enumerate() {
            let block = decoder.decode(&packet.data).unwrap();
            assert_eq!(block.samples(), packet.samples as usize);
            assert_eq!(decoder.final_range(), packet.final_range, "packet {number}");
            for i in 0..block.samples() {
                out.extend(block.channels.iter().map(|channel| channel[i]));
            }
        }
        out.truncate(out.len() - self.padding * channels);
        out.drain(..usize::from(decoder.pre_skip()) * channels);
        out
    }
}

/// Uniform noise within ±1.
fn noise(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state as i32 >> 8) as f32 / (1 << 23) as f32
        })
        .collect()
}

/// A second of chords, other notes in each channel.
fn chords(channels: usize) -> Vec<f32> {
    let voice = |note: f32, t: f32| {
        (1..=8).map(|k| (TAU * note * k as f32 * t).sin() / (k * k) as f32).sum::<f32>()
    };
    (0..48_000)
        .flat_map(|i| {
            let t = i as f32 / 48_000.0;
            (0..channels).map(move |channel| {
                let root = 220.0 * (1.0 + 0.25 * channel as f32);
                0.15 * (voice(root, t) + voice(1.5 * root, t))
            })
        })
        .collect()
}

/// Signal to noise in dB.
fn snr(wanted: &[f32], got: &[f32]) -> f32 {
    assert_eq!(wanted.len(), got.len());
    let signal: f32 = wanted.iter().map(|x| x * x).sum();
    let noise: f32 = wanted.iter().zip(got).map(|(x, y)| (x - y) * (x - y)).sum();
    10.0 * (signal / noise.max(1e-12)).log10()
}

#[test]
fn comes_back_at_its_place_and_better_with_more_bits() {
    for channels in 1..=2 {
        let sound = chords(channels);
        let mut last = 0.0;
        for (rate, least) in [(24_000, 8.0), (48_000, 14.0), (96_000, 22.0), (192_000, 30.0)] {
            let rate = rate * channels as u32;
            let encoded = encode(&settings(channels as u8, rate), &sound);
            let snr = snr(&sound, &encoded.decode());
            assert!(snr > least && snr > last, "{channels} at {rate}: {snr} dB");
            last = snr;
        }
    }
}

#[test]
fn constant_rates_are_exact_for_any_sound_and_frame() {
    let mut sound = noise(20_000, 1);
    sound.extend(vec![0.0; 20_000]);
    sound.extend(chords(2));
    for frame in FRAMES {
        for (channels, bitrate) in [(1, 16_000), (2, 24_000), (2, 131_000), (1, 510_000)] {
            let encoded = encode(&OpusSettings { frame, ..settings(channels, bitrate) }, &sound);
            encoded.decode();
            let bytes = f64::from(bitrate) * frame.samples() as f64 / 384_000.0;
            let bytes = bytes.round() as usize;
            for packet in &encoded.packets {
                assert_eq!(packet.data.len(), bytes, "{frame:?} at {bitrate}");
            }
        }
    }
}

#[test]
fn a_variable_rate_holds_on_average() {
    // Twelve seconds: chords and noise by turns, some of it quiet.
    let chords = chords(2);
    let noise = noise(chords.len(), 3);
    let mut sound = Vec::new();
    for gain in [0.5, 0.02, 1.0, 0.1, 0.6, 0.6] {
        sound.extend(chords.iter().map(|x| gain * x));
        sound.extend(noise.iter().map(|x| 0.2 * gain * x));
    }
    for (frame, bitrate) in
        [(OpusFrame::Ms5, 96_000), (OpusFrame::Ms20, 160_000), (OpusFrame::Ms60, 48_000)]
    {
        let mode = OpusMode::Variable;
        let encoded = encode(&OpusSettings { mode, frame, ..settings(2, bitrate) }, &sound);
        encoded.decode();
        let sizes = encoded.packets.iter().map(|packet| packet.data.len());
        let seconds = (encoded.packets.len() * frame.samples()) as f64 / 48_000.0;
        let rate = 8.0 * sizes.clone().sum::<usize>() as f64 / seconds;
        let error = rate / f64::from(bitrate) - 1.0;
        assert!(error.abs() < 0.05, "{frame:?} at {bitrate}: {rate}");
        assert!(sizes.clone().max() > sizes.min().map(|size| size * 5 / 4));
    }
    // Silence takes next to nothing.
    let mode = OpusMode::Variable;
    let encoded = encode(&OpusSettings { mode, ..settings(2, 96_000) }, &[0.0; 96_000]);
    assert!(encoded.packets.iter().all(|packet| packet.data.len() == 3));
}

#[test]
fn every_channel_comes_back_in_its_place() {
    for channels in 1..=8usize {
        // Another tone in each channel, and one channel at a time louder.
        let sound: Vec<f32> = (0..14_400)
            .flat_map(|i| {
                let t = i as f32 / 48_000.0;
                (0..channels).map(move |channel| {
                    0.2 * (TAU * (300.0 + 170.0 * channel as f32) * t).sin()
                })
            })
            .collect();
        for (mode, frame) in [
            (OpusMode::Constant, OpusFrame::Ms2_5),
            (OpusMode::Variable, OpusFrame::Ms20),
            (OpusMode::Constant, OpusFrame::Ms40),
            (OpusMode::Variable, OpusFrame::Ms60),
        ] {
            let bitrate = 96_000 * channels as u32;
            let settings = OpusSettings { mode, frame, ..settings(channels as u8, bitrate) };
            let encoded = encode(&settings, &sound);
            if mode == OpusMode::Constant {
                let bytes = bitrate as usize * frame.samples() / 384_000;
                assert!(encoded.packets.iter().all(|packet| packet.data.len() == bytes));
            }
            let out = encoded.decode();
            for channel in 0..channels {
                let one = |sound: &[f32]| -> Vec<f32> {
                    sound.iter().skip(channel).step_by(channels).copied().collect()
                };
                let snr = snr(&one(&sound), &one(&out));
                assert!(snr > 15.0, "{channel} of {channels}, {frame:?}: {snr}");
            }
        }
    }
}

/// A voice that glides has many harmonics in each band, which only the pitch filter
/// can tell apart: without it this gets 17.6 dB.
#[test]
fn a_gliding_voice_keeps_its_harmonics() {
    let mut phase = 0.0f64;
    let sound: Vec<f32> = (0..96_000)
        .map(|i| {
            let turn = (i as f64 / 24_000.0).sin();
            phase += std::f64::consts::TAU * 200.0 * (1.0 + 0.1 * turn) / 48_000.0;
            let harmonics = 1..25;
            harmonics
                .map(|k| 0.05 * (f64::from(k) * phase + f64::from(k * k)).sin() / f64::from(k).powf(0.7))
                .sum::<f64>() as f32
        })
        .collect();
    let snr = snr(&sound, &encode(&settings(1, 32_000), &sound).decode());
    assert!(snr > 21.0, "{snr}");
}

#[test]
fn more_effort_is_never_much_worse() {
    let sound = chords(2);
    let quality = |complexity| {
        let settings = OpusSettings { complexity, ..settings(2, 64_000) };
        snr(&sound, &encode(&settings, &sound).decode())
    };
    let fast = quality(OpusComplexity::Fast);
    let slow = quality(OpusComplexity::Slow);
    assert!(slow > fast - 1.0, "{fast} {slow}");
}

#[test]
fn every_length_comes_back_whole() {
    for channels in [1, 2] {
        for length in [1, 648, 649, 959, 960, 961, 1608, 1609, 5000] {
            for frame in FRAMES {
                let sound = noise(length * channels, 7);
                let settings = OpusSettings { frame, ..settings(channels as u8, 64_000) };
                let encoded = encode(&settings, &sound);
                assert_eq!(encoded.decode().len(), sound.len(), "{length} {frame:?}");
                // No packet that holds nothing.
                assert!(encoded.padding < frame.samples());
            }
        }
    }
    let encoded = encode(&settings(2, 64_000), &[]);
    assert!(encoded.packets.is_empty());
}

/// Sound that leaves some of the bands, or all of them, empty or overfull.
#[test]
fn takes_sounds_that_are_hard_to_code() {
    let sine = |f: f32| (0..9600).map(|i| (TAU * f * i as f32 / 48_000.0).sin()).collect();
    let mut impulses = vec![0.0; 9600];
    for at in [0, 700, 960, 5000, 9599] {
        impulses[at] = 1.0;
    }
    let sounds: [(&str, Vec<f32>); 8] = [
        ("silence", vec![0.0; 9600]),
        ("noise", noise(9600, 5)),
        ("impulses", impulses),
        ("DC", vec![0.9; 9600]),
        ("far too loud", noise(9600, 6).iter().map(|x| 1000.0 * x).collect()),
        ("far too quiet", noise(9600, 6).iter().map(|x| 1e-6 * x).collect()),
        ("low sine", sine(40.0)),
        ("high sine", sine(19_000.0)),
    ];
    for (name, sound) in &sounds {
        for channels in [1, 2] {
            for bitrate in [8_000, 20_000, 64_000, 256_000] {
                let out = encode(&settings(channels, bitrate), sound).decode();
                assert_eq!(out.len(), sound.len());
                assert!(out.iter().all(|x| x.is_finite()));
                let loudest = |sound: &[f32]| sound.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                let (given, got) = (loudest(sound), loudest(&out));
                assert!(got <= 8.0 * given, "{name} at {bitrate}: {got} from {given}");
            }
        }
    }
}

/// Noise that starts suddenly in every part of a frame must not be heard before it
/// starts, and the sound that goes on under it must not suffer.
#[test]
fn attacks_have_no_noise_before_them() {
    let level = |sound: &[f32]| (sound.iter().map(|x| x * x).sum::<f32>() / 240.0).sqrt();
    for at in (14_400..15_360).step_by(120) {
        let mut sound: Vec<f32> = noise(24_000, 9).iter().map(|x| 0.5 * x).collect();
        for (i, value) in sound[..at].iter_mut().enumerate() {
            *value = 0.01 * (TAU * 500.0 * i as f32 / 48_000.0).sin();
        }
        let out = encode(&settings(1, 64_000), &sound).decode();
        // From 10 ms to 5 ms before the attack.
        let error: Vec<f32> = sound.iter().zip(&out).map(|(x, y)| x - y).collect();
        let before = level(&error[at - 480..at - 240]);
        assert!(before < 0.004, "{at}: {before}");
    }
}

#[test]
fn silence_stays_silent_and_sound_after_it_is_whole() {
    let mut sound = vec![0.0; 9600];
    sound.extend(chords(1));
    let out = encode(&settings(1, 96_000), &sound).decode();
    assert!(out[..9600 - 960].iter().all(|x| x.abs() < 1e-4));
    assert!(snr(&sound, &out) > 25.0);
}

#[test]
fn the_rate_can_change_on_the_way() {
    let sound = chords(2);
    let mut encoder = OpusEncoder::new(settings(2, 64_000)).unwrap();
    let head = encoder.head().to_bytes();
    let mut packets = Vec::new();
    for (part, bitrate) in sound.chunks(9600).zip([32_000, 256_000, 48_000, 510_000].iter().cycle())
    {
        encoder.set_bitrate(*bitrate).unwrap();
        let new = encoder.encode(part).unwrap();
        assert!(new.iter().all(|packet| packet.data.len() == *bitrate as usize / 400));
        packets.extend(new);
    }
    assert!(encoder.set_bitrate(100).is_err());
    packets.extend(encoder.finish().unwrap());
    let encoded = Encoded { packets, head, padding: encoder.padding() as usize };
    assert!(snr(&sound, &encoded.decode()) > 15.0);
}

#[test]
fn refuses_what_it_cannot_do() {
    assert!(OpusEncoder::new(settings(0, 64_000)).is_err());
    assert!(OpusEncoder::new(settings(9, 640_000)).is_err());
    // Four streams need more than this.
    assert!(OpusEncoder::new(settings(6, 4_000)).is_err());
    assert!(OpusEncoder::new(settings(1, 0)).is_err());
    let mut encoder = OpusEncoder::new(settings(2, 64_000)).unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(encoder.encode(&[0.0, 0.5, bad, 0.0]).is_err());
    }
    assert!(encoder.encode(&[0.0; 3]).is_err());
    // Nothing of that was taken.
    assert!(encoder.encode(&[]).unwrap().is_empty());
    encoder.encode(&[0.25; 2]).unwrap();
    assert_eq!(encoder.finish().unwrap().len(), 1);
    assert_eq!(encoder.padding(), 960 - 312 - 1);
    assert!(encoder.encode(&[0.0; 2]).is_err());
    assert!(encoder.finish().is_err());
}
