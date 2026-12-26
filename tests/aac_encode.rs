//! The AAC-LC encoder, with sound made here and decoded by our own decoder:
//! levels of error, timing, rates, windows, layouts, the format's limits and
//! what is refused.

use lite_encoder::codec::aac::encoder::{AacEncoder, AacRate, AacSettings, AacStats, AacTools, AdtsHeaders};
use lite_encoder::audio::{decoded_rate, frames_to_time, SampleClock};
use lite_encoder::codec::aac::{AacDecoder, AudioSpecificConfig};
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{Mp4Muxer, Trim};

const RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
const TAU: f32 = std::f32::consts::TAU;

fn settings(sample_rate: u32, channels: u16, rate: AacRate) -> AacSettings {
    AacSettings { sample_rate, channels, rate, bandwidth: None }
}

struct Encoded {
    blocks: Vec<Vec<u8>>,
    config: Vec<u8>,
    delay: usize,
    stats: AacStats,
}

fn encode_with(settings: AacSettings, tools: AacTools, samples: &[f32]) -> Encoded {
    let mut encoder = AacEncoder::with_tools(settings, tools).unwrap();
    let mut blocks = Vec::new();
    for part in samples.chunks(1000 * usize::from(settings.channels)) {
        blocks.extend(encoder.encode(part).unwrap());
    }
    blocks.extend(encoder.finish().unwrap());
    Encoded { blocks, config: encoder.audio_specific_config(), delay: encoder.delay() as usize, stats: encoder.stats() }
}

fn encode(settings: AacSettings, samples: &[f32]) -> Encoded {
    encode_with(settings, AacTools::default(), samples)
}

impl Encoded {
    /// The decoded sound without the delay at its start.
    fn decode(&self) -> Vec<f32> {
        let mut decoder = AacDecoder::new(&self.config).unwrap();
        let mut out = Vec::new();
        for block in &self.blocks {
            out.extend(decoder.decode(block).unwrap().samples);
        }
        out.drain(..self.delay * usize::from(decoder.channels()));
        out
    }

    fn bits(&self) -> usize {
        self.blocks.iter().map(|b| 8 * b.len()).sum()
    }
}

/// Uniform noise within ±1.
fn noise(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 / 2f32.powi(31)
        })
        .collect()
}

fn tone(count: usize, frequency: f32, rate: u32, level: f32) -> Vec<f32> {
    (0..count).map(|n| level * (TAU * (f64::from(frequency) * n as f64 / f64::from(rate)).fract() as f32).sin()).collect()
}

/// Interleave channels of equal length.
fn interleave(channels: &[Vec<f32>]) -> Vec<f32> {
    (0..channels[0].len()).flat_map(|n| channels.iter().map(move |c| c[n])).collect()
}

fn channel(samples: &[f32], channels: usize, c: usize) -> Vec<f32> {
    samples.iter().skip(c).step_by(channels).copied().collect()
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&x| f64::from(x) * f64::from(x)).sum()
}

/// Signal-to-noise ratio in dB.
fn snr(want: &[f32], got: &[f32]) -> f64 {
    let error: Vec<f32> = want.iter().zip(got).map(|(a, b)| a - b).collect();
    10.0 * (energy(want) / energy(&error).max(1e-20)).log10()
}

/// The power of `x` between two frequencies in frames of 1024 samples, by a
/// Hann-windowed transform straight from its definition.
fn band_power(x: &[f32], rate: u32, from: f32, to: f32) -> Vec<f64> {
    const SIZE: usize = 1024;
    let line = |f: f32| (f * SIZE as f32 / rate as f32) as usize;
    let lines: Vec<usize> = (line(from)..line(to)).step_by(3).collect();
    x.as_chunks::<SIZE>().0.iter()
        .map(|frame| {
            lines
                .iter()
                .map(|&k| {
                    let (mut re, mut im) = (0f64, 0f64);
                    for (n, &x) in frame.iter().enumerate() {
                        let window = 0.5 - 0.5 * (TAU * n as f32 / SIZE as f32).cos();
                        let (sin, cos) = (TAU * (n * k % SIZE) as f32 / SIZE as f32).sin_cos();
                        re += f64::from(x * window * cos);
                        im += f64::from(x * window * sin);
                    }
                    re * re + im * im
                })
                .sum()
        })
        .collect()
}

#[test]
fn tones_noise_and_an_impulse_come_out_close() {
    let count = 48_000;
    let tones = |c: usize| -> Vec<f32> {
        let parts: Vec<Vec<f32>> = [440.0, 1000.0, 2718.0, 9000.0].iter().map(|f| tone(count, f * (1.0 + 0.5 * c as f32), 48000, 0.2)).collect();
        (0..count).map(|n| parts.iter().map(|p| p[n]).sum()).collect()
    };
    let stereo = interleave(&[tones(0), tones(1)]);
    let mut impulse = vec![0.0; 2 * count];
    impulse[60_000] = 0.9;
    impulse[60_001] = 0.9;
    let white: Vec<f32> = noise(2 * count, 9).iter().map(|x| x * 0.3).collect();
    for (name, sound, rate, least) in [
        ("tones", &stereo, 96_000, 34.0),
        ("tones", &stereo, 256_000, 41.0),
        ("noise", &white, 128_000, 3.0),
        ("noise", &white, 320_000, 6.5),
        ("impulse", &impulse, 128_000, 6.0),
    ] {
        let encoded = encode(settings(48000, 2, AacRate::Constant(rate)), sound);
        let got = snr(sound, &encoded.decode());
        println!("{name} at {rate}: {got:.1} dB");
        assert!(got > least, "{name} at {rate}: {got:.1} dB");
    }
}

/// An impulse comes out at the sample where it went in, once `delay` samples
/// are dropped.
#[test]
fn the_delay_is_right_to_the_sample() {
    for at in [0, 1, 700, 1024, 4321] {
        let mut sound = vec![0.0; 8000];
        sound[at] = 0.8;
        let decoded = encode(settings(44100, 1, AacRate::Quality(0.9)), &sound).decode();
        let peak = (0..sound.len()).max_by(|&a, &b| decoded[a].abs().total_cmp(&decoded[b].abs())).unwrap();
        assert_eq!(peak, at);
        assert!(decoded[at] > 0.5);
    }
}

#[test]
fn every_sample_comes_out_whatever_the_length() {
    for count in [0, 1, 1023, 1024, 1025, 5000] {
        for rate in [AacRate::Constant(96_000), AacRate::Quality(0.5)] {
            let sound = tone(count, 500.0, 48000, 0.5);
            let encoded = encode(settings(48000, 1, rate), &sound);
            assert_eq!(encoded.blocks.len(), 1 + count.div_ceil(1024));
            let decoded = encoded.decode();
            assert!(decoded.len() >= count, "{count}: {}", decoded.len());
            if count > 1 {
                let got = snr(&sound, &decoded);
                assert!(got > 15.0, "{count} samples: {got:.1} dB");
                // The end is as good as the rest.
                let tail = count - count.min(200);
                assert!(energy(&sound[tail..]) > 10.0 * energy(&sound[tail..].iter().zip(&decoded[tail..]).map(|(a, b)| a - b).collect::<Vec<_>>()));
            }
        }
    }
}

/// Every sample rate with every channel count. Each channel carries its own
/// tone, which must come out of that channel and no other.
#[test]
fn every_rate_and_layout_keeps_its_channels_apart() {
    for rate in RATES {
        for channels in [1u16, 2, 3, 4, 5, 6, 8] {
            let count = 12 * 1024;
            let n = usize::from(channels);
            // Low enough for the low-frequency channel at every rate, and a
            // whole number of periods in the part looked at.
            let frequency = |c: usize| rate as f32 / 2048.0 * [2.5, 3.5, 4.5, 1.5, 5.5, 6.5, 7.5, 8.5][c] * 2.0;
            let sound = interleave(&(0..n).map(|c| tone(count, frequency(c), rate, 0.4)).collect::<Vec<_>>());
            let encoded = encode(settings(rate, channels, AacRate::Quality(0.6)), &sound);
            let config = AudioSpecificConfig::parse(&encoded.config).unwrap();
            assert_eq!((config.sample_rate, config.channels), (rate, Some(channels as u8)));
            let decoded = encoded.decode();
            assert!(decoded.len() >= sound.len());
            for c in 0..n {
                let (want, got) = (channel(&sound, n, c), channel(&decoded, n, c));
                let part = 4096..count - 2048;
                let found = snr(&want[part.clone()], &got[part]);
                assert!(found > 20.0, "{rate} Hz, channel {c} of {channels}: {found:.1} dB");
            }
        }
    }
}

/// Over ten seconds, and over any eight of them, the rate is the one asked
/// for, whatever the sound is.
#[test]
fn a_constant_rate_is_held() {
    let rate = 44100;
    let count = 10 * rate as usize;
    let speechlike: Vec<f32> = noise(count, 3)
        .iter()
        .enumerate()
        .map(|(n, x)| if n / 9000 % 3 == 2 { 0.0 } else { 0.4 * x * (n as f32 * 0.0011).sin().powi(2) })
        .collect();
    for (name, sound) in [("bursts", &speechlike), ("a tone", &tone(count, 1000.0, rate, 0.5)), ("silence", &vec![0.0; count])] {
        for bits in [24_000, 64_000, 160_000] {
            let encoded = encode(settings(rate, 1, AacRate::Constant(bits)), sound);
            let real = |blocks: &[Vec<u8>]| blocks.iter().map(|b| 8.0 * b.len() as f64).sum::<f64>() * f64::from(rate) / (1024 * blocks.len()) as f64;
            let whole = real(&encoded.blocks);
            assert!((whole / f64::from(bits) - 1.0).abs() < 0.02, "{name} at {bits}: {whole:.0}");
            for part in encoded.blocks.windows(8 * rate as usize / 1024).step_by(10) {
                assert!((real(part) / f64::from(bits) - 1.0).abs() < 0.02, "{name} at {bits}: {:.0} for 8 seconds", real(part));
            }
        }
    }
}

/// The decoder's buffer holds 6144 bits for each channel, and fills at the
/// constant rate: no frame may need more than has come in.
#[test]
fn no_frame_breaks_the_buffer() {
    for (channels, full) in [(1u16, 1usize), (2, 2), (6, 5)] {
        let loud: Vec<f32> = noise(40 * 1024 * usize::from(channels), 5);
        for rate in [AacRate::Constant(10_000_000), AacRate::Constant(200_000), AacRate::Quality(1.0)] {
            let encoded = encode(settings(48000, channels, rate), &loud);
            let most = encoded.blocks.iter().map(Vec::len).max().unwrap();
            assert!(most * 8 <= 6144 * full, "{channels} channels, {rate:?}: {} bits", most * 8);
            if rate == AacRate::Constant(10_000_000) {
                assert_eq!(most * 8, 6144 * full, "the highest rate is used");
            }
            encoded.decode();
            if let AacRate::Constant(rate) = rate {
                // The buffer starts full. Every frame takes its block, then
                // the next bits come in, as many as fit.
                let mean = f64::from(rate).min((6144 * full) as f64 * 46.875) * 1024.0 / 48000.0;
                let mut buffer = (6144 * full) as f64;
                for (i, block) in encoded.blocks.iter().enumerate() {
                    buffer -= 8.0 * block.len() as f64;
                    assert!(buffer >= 0.0, "frame {i} at {rate} finds {buffer:.0} bits too few");
                    buffer = (buffer + mean).min((6144 * full) as f64);
                }
            }
        }
    }
}

/// Silence takes next to nothing at a constant quality. A constant rate stays
/// constant, by padding.
#[test]
fn silence_costs_almost_nothing_at_a_constant_quality() {
    let quiet = vec![0.0; 2 * 48000];
    let encoded = encode(settings(48000, 2, AacRate::Quality(0.8)), &quiet);
    assert!(encoded.blocks.iter().all(|b| b.len() <= 8), "{:?}", encoded.blocks[1]);
    assert!(encoded.decode().iter().all(|&x| x == 0.0));
    let padded = encode(settings(48000, 2, AacRate::Constant(64_000)), &quiet);
    assert!(padded.decode().iter().all(|&x| x == 0.0));
    assert!(padded.bits() > 60_000);
}

#[test]
fn windows_follow_the_sound() {
    let steady = encode(settings(48000, 1, AacRate::Constant(64_000)), &tone(40 * 1024, 700.0, 48000, 0.5)).stats;
    // Only the start of the tone is sudden.
    assert!(steady.short <= 1 && steady.long >= 37, "{steady:?}");
    let mut clicks = vec![0.0; 40 * 1024];
    for n in (3000..40_000).step_by(6000) {
        for (i, x) in clicks[n..n + 40].iter_mut().enumerate() {
            *x = 0.7 * (1.0 - i as f32 / 40.0) * if i % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let encoded = encode(settings(48000, 1, AacRate::Constant(64_000)), &clicks);
    let stats = encoded.stats;
    assert!(stats.short >= 7 && stats.start >= 6 && stats.stop >= 6, "{stats:?}");
    // Before a click it is almost as silent as it was: the noise stays
    // within the short window the click is in.
    let decoded = encoded.decode();
    for n in (3000..40_000).step_by(6000) {
        let (before, click) = (energy(&decoded[n - 1000..n - 260]), energy(&decoded[n..n + 40]));
        assert!(before < 1e-5 * click, "{before} before {click}");
    }
}

/// However the samples are cut into calls, the blocks are the same.
#[test]
fn the_cuts_between_calls_do_not_matter() {
    let sound: Vec<f32> = noise(2 * 20_000, 8).iter().enumerate().map(|(n, x)| x * (n as f32 * 0.001).sin().powi(4)).collect();
    for rate in [AacRate::Constant(96_000), AacRate::Quality(0.4)] {
        let whole = {
            let mut encoder = AacEncoder::new(settings(44100, 2, rate)).unwrap();
            let mut blocks = encoder.encode(&sound).unwrap();
            blocks.extend(encoder.finish().unwrap());
            blocks
        };
        for size in [1, 7, 1023, 1024, 5000] {
            let mut encoder = AacEncoder::new(settings(44100, 2, rate)).unwrap();
            let mut blocks = Vec::new();
            for part in sound.chunks(2 * size) {
                blocks.extend(encoder.encode(part).unwrap());
            }
            blocks.extend(encoder.encode(&[]).unwrap());
            blocks.extend(encoder.finish().unwrap());
            assert!(blocks == whole, "calls of {size} samples");
        }
    }
}

/// Noise that swells and fades 70 times a second, the same in both channels,
/// so the side channel stays empty while temporal noise shaping is on. Both
/// channels must still be filtered.
#[test]
fn noise_shaping_reaches_both_channels_of_a_joined_pair() {
    let count = 48_000;
    let voice: Vec<f32> = noise(count, 17).iter().enumerate().map(|(n, x)| 0.5 * x * (0.1 + 0.9 * (n as f32 * TAU / 1371.0).sin().powi(4))).collect();
    let sound = interleave(&[voice.clone(), voice.clone()]);
    let on = encode(settings(48000, 2, AacRate::Constant(128_000)), &sound);
    assert!(on.stats.noise_shaped > 20, "{:?}", on.stats);
    let decoded = on.decode();
    for c in 0..2 {
        let got = snr(&voice, &channel(&decoded, 2, c));
        assert!(got > 5.0, "channel {c}: {got:.1} dB");
    }
    let tools = AacTools { noise_shaping: false, ..AacTools::default() };
    let off = encode_with(settings(48000, 2, AacRate::Constant(128_000)), tools, &sound);
    assert_eq!(off.stats.noise_shaped, 0);
}

/// Noise that is louder in one channel, at a low rate: high bands become
/// intensity stereo, and each channel keeps its level there.
#[test]
fn a_joined_pair_comes_back_as_left_and_right() {
    let (same, apart) = (tone(20 * 1024, 600.0, 48000, 1.0), tone(20 * 1024, 700.0, 48000, 0.05));
    let left: Vec<f32> = same.iter().zip(&apart).map(|(m, s)| 0.3 * m + s).collect();
    let right: Vec<f32> = same.iter().zip(&apart).map(|(m, s)| 0.3 * m - s).collect();
    let encoded = encode(settings(48000, 2, AacRate::Quality(1.0)), &interleave(&[left.clone(), right.clone()]));
    assert!(encoded.stats.mid_side > encoded.stats.bands / 2, "{:?}", encoded.stats);
    let out = encoded.decode();
    let (got_left, got_right) = (channel(&out, 2, 0), channel(&out, 2, 1));
    // The difference is far weaker than the channels, so it shows a wrong
    // scale of either half.
    let side: Vec<f32> = got_left.iter().zip(&got_right).map(|(l, r)| 0.5 * (l - r)).collect();
    for (name, want, got) in [("left", &left, &got_left), ("right", &right, &got_right), ("side", &apart, &side)] {
        let ratio = snr(want, got);
        assert!(ratio > 25.0, "{name}: {ratio:.1} dB");
    }
}

#[test]
fn intensity_stereo_keeps_both_levels() {
    let count = 48_000;
    let left: Vec<f32> = noise(count, 21).iter().map(|x| 0.3 * x).collect();
    let right: Vec<f32> = left.iter().map(|x| -0.25 * x).collect();
    let sound = interleave(&[left, right]);
    let encoded = encode(settings(48000, 2, AacRate::Constant(96_000)), &sound);
    assert!(encoded.stats.intensity > 500, "{:?}", encoded.stats);
    let decoded = encoded.decode();
    let power = |x: &[f32], c: usize| band_power(&channel(x, 2, c)[8192..24576], 48000, 5000.0, 9000.0).iter().sum::<f64>();
    let ratio = 10.0 * (power(&decoded, 0) / power(&decoded, 1)).log10();
    assert!((ratio - 12.04).abs() < 0.8, "{ratio:.2} dB apart");
    // Still against each other.
    let (l, r) = (channel(&decoded, 2, 0), channel(&decoded, 2, 1));
    assert!(l.iter().zip(&r).map(|(l, r)| f64::from(l * r)).sum::<f64>() < 0.0);
    let tools = AacTools { intensity: false, ..AacTools::default() };
    assert_eq!(encode_with(settings(48000, 2, AacRate::Constant(96_000)), tools, &sound).stats.intensity, 0);
}

/// With noise substitution, high bands of noise at a very low rate keep their
/// level although nothing of their waveform is sent.
#[test]
fn substituted_noise_has_the_right_level() {
    let count = 48_000;
    let sound: Vec<f32> = noise(count, 33).iter().map(|x| 0.2 * x).collect();
    let tools = AacTools { noise_substitution: true, ..AacTools::default() };
    let encoded = encode_with(AacSettings { bandwidth: Some(12_000), ..settings(48000, 1, AacRate::Constant(24_000)) }, tools, &sound);
    assert!(encoded.stats.noise > 300, "{:?}", encoded.stats);
    let decoded = encoded.decode();
    let power = |x: &[f32]| band_power(&x[8192..40960], 48000, 7000.0, 11000.0).iter().sum::<f64>();
    let ratio = 10.0 * (power(&decoded) / power(&sound)).log10();
    assert!(ratio.abs() < 1.0, "{ratio:.2} dB off");
    assert_eq!(encode(settings(48000, 1, AacRate::Constant(24_000)), &sound).stats.noise, 0);
}

/// Loud samples beyond full scale and ones too faint for a normal number.
/// At the lowest rates not even the energies of noise bands fit in every
/// frame. The encoder has to give them up, not try forever.
#[test]
fn substituted_noise_gives_way_at_the_lowest_rates() {
    let tools = AacTools { noise_substitution: true, ..AacTools::default() };
    for (rate, channels) in [(48000, 1), (12000, 1), (12000, 2), (7350, 2)] {
        let count = 20 * 1024 * usize::from(channels);
        // Clicks: short windows have the most bands.
        let sound: Vec<f32> = noise(count, 5).iter().enumerate().map(|(n, x)| if n % 1500 < 20 { *x } else { 0.0 }).collect();
        let least = (128 * u32::from(channels) * rate).div_ceil(1024);
        // The widest band has the most energies to send.
        let settings = AacSettings { bandwidth: Some(rate / 2), ..settings(rate, channels, AacRate::Constant(least)) };
        let encoded = encode_with(settings, tools, &sound);
        let seconds = encoded.blocks.len() as f64 * 1024.0 / f64::from(rate);
        assert!(encoded.bits() as f64 <= f64::from(least) * (seconds + 0.2), "{rate} Hz: {} bits", encoded.bits());
        encoded.decode();
    }
}

#[test]
fn unusual_levels_are_encoded() {
    let loud = tone(20_000, 440.0, 48000, 4.0);
    let decoded = encode(settings(48000, 1, AacRate::Constant(128_000)), &loud).decode();
    assert!(snr(&loud, &decoded) > 30.0);
    let huge = tone(20_000, 440.0, 48000, 1e30);
    assert!(encode(settings(48000, 1, AacRate::Constant(128_000)), &huge).decode().iter().all(|x| x.is_finite()));
    let faint = vec![1e-40; 20_000];
    assert!(encode(settings(48000, 1, AacRate::Quality(1.0)), &faint).decode().iter().all(|&x| x == 0.0));
}

#[test]
fn what_cannot_be_encoded_is_refused() {
    let refuse = |settings: AacSettings| AacEncoder::new(settings).err().expect("refused").to_string();
    let rate = AacRate::Constant(128_000);
    let message = refuse(settings(50_000, 2, rate));
    assert!(message.contains("50000 Hz") && message.contains("48000"), "{message}");
    for channels in [0, 7, 9] {
        let message = refuse(settings(48000, channels, rate));
        assert!(message.contains(&format!("{channels} channels")), "{message}");
    }
    let message = refuse(settings(48000, 2, AacRate::Constant(11_999)));
    assert!(message.contains("11999 b/s") && message.contains("at least 12000 b/s"), "{message}");
    assert!(AacEncoder::new(settings(48000, 2, AacRate::Constant(12_000))).is_ok());
    for quality in [-0.1, 1.1, f32::NAN] {
        assert!(refuse(settings(48000, 2, AacRate::Quality(quality))).contains("outside 0 to 1"));
    }
    assert!(refuse(AacSettings { bandwidth: Some(0), ..settings(48000, 2, rate) }).contains("bandwidth"));
    assert!(AdtsHeaders::new(&settings(50_000, 2, rate)).is_err());

    let mut encoder = AacEncoder::new(settings(48000, 2, rate)).unwrap();
    assert!(encoder.encode(&[0.0; 3]).unwrap_err().to_string().contains("3 samples"));
    let message = encoder.encode(&[0.0, 0.0, 0.0, f32::NAN]).unwrap_err().to_string();
    assert!(message.contains("sample 3") && message.contains("NaN"), "{message}");
    assert!(encoder.encode(&[f32::INFINITY, 0.0]).is_err());
    // A refused call leaves the encoder as it was.
    let sound = noise(2 * 5000, 2);
    let mut blocks = encoder.encode(&sound).unwrap();
    blocks.extend(encoder.finish().unwrap());
    assert!(blocks == encode(settings(48000, 2, rate), &sound).blocks);
    assert!(encoder.encode(&[0.0, 0.0]).unwrap_err().to_string().contains("finished"));
    assert!(encoder.finish().unwrap().is_empty());
}

/// Through the MP4 writer and reader of this crate: what is marked as heard
/// is what went in, for every layout.
#[test]
fn mp4_files_play_exactly_what_went_in() {
    const ID: TrackId = TrackId(1);
    for (rate, channels, count) in [(48000, 2, 5000u64), (44100, 1, 4096), (32000, 6, 4097), (48000, 8, 3000)] {
        // Low enough for the low-frequency channel of the larger layouts.
        let parts: Vec<Vec<f32>> = (0..channels).map(|c| tone(count as usize, 60.0 + 15.0 * f32::from(c), rate, 0.3)).collect();
        let samples = interleave(&parts);
        let encoded = encode(settings(rate, channels, AacRate::Quality(0.8)), &samples);
        let track = Track {
            id: ID,
            codec: Codec::Aac,
            kind: TrackKind::Audio { sample_rate: rate, channels: channels as u8 },
            extra_data: encoded.config.clone(),
        };
        let mut file = Vec::new();
        let mut muxer = Mp4Muxer::new(&mut file, vec![track]).unwrap();
        for (n, block) in encoded.blocks.iter().enumerate() {
            let pts = frames_to_time(n as u64 * 1024, rate);
            muxer.write_packet(&Packet { track: ID, pts, keyframe: true, data: block.clone().into() }).unwrap();
        }
        let start = encoded.delay as u32;
        let end = (encoded.blocks.len() as u64 * 1024 - u64::from(start) - count) as u32;
        assert!(end < 1024, "{end} samples too many");
        muxer.set_trim(ID, Trim { start, end }).unwrap();
        muxer.finalize().unwrap();

        let mut demuxer = Mp4Demuxer::new(&file).unwrap();
        let track = demuxer.tracks()[0].clone();
        assert!(matches!(track.kind, TrackKind::Audio { sample_rate, channels: c } if sample_rate == rate && u16::from(c) == channels));
        let audible = demuxer.audible(track.id);
        let mut decoder = AacDecoder::new(&track.extra_data).unwrap();
        let mut out = Vec::new();
        let mut first = None;
        while let Some(packet) = demuxer.read_packet().unwrap() {
            first = first.or(Some(packet.pts));
            out.extend(decoder.decode(&packet.data).unwrap().samples);
        }
        let clock = SampleClock::new(decoded_rate(&track), first.unwrap());
        let to = audible.to.map_or(out.len() / usize::from(channels), |to| clock.sample_at(to) as usize);
        let heard = &out[clock.sample_at(audible.from) as usize * usize::from(channels)..to * usize::from(channels)];
        assert_eq!(heard.len(), samples.len(), "{channels} channels");
        for (c, part) in parts.iter().enumerate() {
            let ratio = snr(part, &channel(heard, usize::from(channels), c));
            assert!(ratio > 15.0, "channel {c} of {channels}: {ratio:.1} dB");
        }
    }
}
