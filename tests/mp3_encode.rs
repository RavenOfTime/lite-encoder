//! The MP3 encoder, with sound made here: every frame is taken apart by a
//! reader of its own that checks the format's rules, and decoded by our own
//! decoder for levels of error, timing, rates and what is refused.

use lite_encoder::codec::mp3::encoder::{Mp3Encoder, Mp3Rate, Mp3Settings, SAMPLE_RATES};
use lite_encoder::codec::mp3::Mp3Decoder;

const TAU: f64 = std::f64::consts::TAU;
/// Rates of MPEG-1, and of the versions with half and a quarter of its sample
/// rates, in kb/s.
const BITRATES: [u32; 14] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
const LOW_BITRATES: [u32; 14] = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

fn settings(sample_rate: u32, channels: u16, rate: Mp3Rate) -> Mp3Settings {
    Mp3Settings { sample_rate, channels, rate }
}

fn constant(kilobits: u32) -> Mp3Rate {
    Mp3Rate::Constant(kilobits * 1000)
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

fn tone(count: usize, frequency: f64, rate: u32, level: f32) -> Vec<f32> {
    (0..count).map(|n| level * (TAU * (frequency * n as f64 / f64::from(rate)).fract()).sin() as f32).collect()
}

/// Something with a beat: noise that starts suddenly and dies away, over tones.
fn music(count: usize, rate: u32) -> Vec<f32> {
    let tones = [(220.0, 0.15), (554.4, 0.1), (1318.5, 0.06), (3520.0, 0.02)].map(|(f, level)| tone(count, f, rate, level));
    let beat = rate as usize / 3;
    noise(count, 77)
        .iter()
        .enumerate()
        .map(|(n, x)| tones.iter().map(|t| t[n]).sum::<f32>() + 0.4 * x * (-((n % beat) as f32) / (0.02 * rate as f32)).exp())
        .collect()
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

struct Encoded {
    settings: Mp3Settings,
    frames: Vec<Vec<u8>>,
    delay: usize,
    frame_samples: usize,
}

fn encode_in(settings: Mp3Settings, samples: &[f32], call: usize) -> Encoded {
    let mut encoder = Mp3Encoder::new(settings).unwrap();
    let mut frames = Vec::new();
    for part in samples.chunks(call * usize::from(settings.channels)) {
        frames.extend(encoder.encode(part).unwrap());
    }
    frames.extend(encoder.finish().unwrap());
    assert!(encoder.finish().unwrap().is_empty());
    Encoded { settings, frames, delay: encoder.delay() as usize, frame_samples: encoder.frame_samples() as usize }
}

/// Encode, and check every frame.
fn encode(settings: Mp3Settings, samples: &[f32]) -> Encoded {
    let encoded = encode_in(settings, samples, 1000);
    encoded.check();
    encoded
}

/// Bits from the highest of a byte on.
struct Bits<'a>(&'a [u8], usize);

impl Bits<'_> {
    fn take(&mut self, count: usize) -> usize {
        (0..count).fold(0, |value, _| {
            let bit = self.0[self.1 / 8] >> (7 - self.1 % 8) & 1;
            self.1 += 1;
            value << 1 | usize::from(bit)
        })
    }
}

/// One channel of one granule, as far as the tests ask about it.
#[derive(Debug)]
struct Part {
    bits: usize,
    /// 0 to 3: long, start, short, stop.
    block: usize,
    subblock_gain: [usize; 3],
    shared: bool,
}

#[derive(Debug)]
struct Frame {
    joined: bool,
    /// By granule, then channel.
    parts: Vec<Vec<Part>>,
}

impl Encoded {
    /// Take all frames apart, and check that each says what was asked for and
    /// that its main data lies where the format lets it.
    fn check(&self) -> Vec<Frame> {
        let Mp3Settings { sample_rate, channels, rate } = self.settings;
        let channels = usize::from(channels);
        let low = sample_rate < 32000;
        assert_eq!(self.frame_samples, if low { 576 } else { 1152 });
        let side_length = match (low, channels) {
            (false, 1) | (true, 2) => 17,
            (false, _) => 32,
            (true, _) => 9,
        };
        // Where the main data of the frames so far ended, and where this frame's
        // own bytes for main data start.
        let (mut end_of_last, mut own) = (0, 0);
        let mut total = 0;
        self.frames
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                let mut r = Bits(bytes, 0);
                assert_eq!(r.take(11), 0x7ff, "frame {i}");
                let version = r.take(2);
                assert_eq!((r.take(2), r.take(1)), (1, 1), "Layer III without a CRC");
                let bitrate = if low { LOW_BITRATES } else { BITRATES }[r.take(4) - 1] * 1000;
                let base = [44100, 48000, 32000][r.take(2)];
                assert_eq!(match version { 3 => base, 2 => base / 2, 0 => base / 4, _ => 0 }, sample_rate);
                let padding = r.take(1);
                r.take(1);
                let mode = r.take(2);
                assert_eq!(mode, if channels == 1 { 3 } else { 1 });
                let (joined, intensity) = (r.take(1) == 1, r.take(1) == 1);
                assert!(!intensity && (channels == 2 || !joined));
                r.take(4);
                let length = self.frame_samples as u32 / 8 * bitrate / sample_rate;
                assert_eq!(bytes.len(), length as usize + padding, "frame {i}");
                total += bytes.len() as u64;
                if let Mp3Rate::Constant(asked) = rate {
                    assert_eq!(bitrate, asked);
                    // Padding keeps the frames as long as the rate says.
                    let exact = (i as u64 + 1) * self.frame_samples as u64 / 8 * u64::from(asked) / u64::from(sample_rate);
                    assert_eq!(total, exact, "up to frame {i}");
                }

                let begin = r.take(if low { 8 } else { 9 });
                r.take([[3, 5], [2, 1]][usize::from(low)][usize::from(channels == 1)]);
                // It begins right after the main data of the frame before, or as
                // far back as the pointer reaches.
                let free: usize = own - end_of_last;
                assert_eq!(begin, free.min(if low { 255 } else { 511 }), "frame {i}");
                let shared: Vec<usize> = if low { vec![0; channels] } else { (0..channels).map(|_| r.take(4)).collect() };
                let granules = self.frame_samples / 576;
                let mut parts = Vec::new();
                for g in 0..granules {
                    parts.push((0..channels).map(|c| {
                        let bits = r.take(12);
                        let big_values = r.take(9);
                        assert!(big_values <= 288);
                        r.take(8 + if low { 9 } else { 4 });
                        let mut part = Part { bits, block: 0, subblock_gain: [0; 3], shared: g == 1 && shared[c] != 0 };
                        if r.take(1) == 1 {
                            part.block = r.take(2);
                            assert!(part.block != 0 && r.take(1) == 0);
                            for _ in 0..2 {
                                assert!(![4, 14].contains(&r.take(5)));
                            }
                            part.subblock_gain = [r.take(3), r.take(3), r.take(3)];
                        } else {
                            for _ in 0..3 {
                                assert!(![4, 14].contains(&r.take(5)));
                            }
                            r.take(7);
                        }
                        r.take(if low { 2 } else { 3 });
                        part
                    }).collect::<Vec<_>>());
                }
                assert_eq!(r.1, 8 * (4 + side_length));
                let used: usize = parts.iter().flatten().map(|part| part.bits).sum();
                let start = own - begin;
                own += bytes.len() - 4 - side_length;
                end_of_last = start + used.div_ceil(8);
                assert!(end_of_last <= own, "frame {i} runs into the next one");
                Frame { joined, parts }
            })
            .collect()
    }

    /// The decoded sound without the delay at its start.
    fn decode(&self) -> Vec<f32> {
        let mut decoder = Mp3Decoder::new();
        let mut out = Vec::new();
        for frame in &self.frames {
            let channels = decoder.decode(frame).unwrap();
            assert_eq!((channels.len(), channels[0].len()), (usize::from(self.settings.channels), self.frame_samples));
            out.extend(interleave(&channels));
        }
        assert_eq!(decoder.lost_frames(), 0);
        out.split_off(self.delay * usize::from(self.settings.channels))
    }

    /// Bits per second.
    fn rate(&self) -> f64 {
        let bytes: usize = self.frames.iter().map(Vec::len).sum();
        8.0 * bytes as f64 * f64::from(self.settings.sample_rate) / (self.frames.len() * self.frame_samples) as f64
    }
}

#[test]
fn tones_noise_and_an_impulse_come_out_close() {
    let count = 48_000;
    let tones = |c: usize| -> Vec<f32> {
        let parts: Vec<Vec<f32>> = [440.0, 1000.0, 2718.0, 9000.0].iter().map(|f| tone(count, f * (1.0 + 0.5 * c as f64), 48000, 0.2)).collect();
        (0..count).map(|n| parts.iter().map(|p| p[n]).sum()).collect()
    };
    let stereo = interleave(&[tones(0), tones(1)]);
    let mut impulse = vec![0.0; 2 * count];
    impulse[60_000] = 0.9;
    impulse[60_001] = 0.9;
    let white: Vec<f32> = noise(2 * count, 9).iter().map(|x| x * 0.3).collect();
    for (name, sound, rate, least) in [
        ("tones", &stereo, constant(96), 30.0),
        ("tones", &stereo, constant(256), 45.0),
        ("tones", &stereo, Mp3Rate::Quality(2.0), 35.0),
        ("noise", &white, constant(128), 2.0),
        ("noise", &white, constant(320), 6.0),
        ("impulse", &impulse, constant(128), 4.0),
    ] {
        let encoded = encode(settings(48000, 2, rate), sound);
        let got = snr(sound, &encoded.decode());
        println!("{name} at {rate:?}: {got:.1} dB");
        assert!(got > least, "{name} at {rate:?}: {got:.1} dB");
    }
}

/// An impulse comes out at the sample where it went in, once `delay` samples
/// are dropped.
#[test]
fn the_delay_is_right_to_the_sample() {
    for rate in [44100, 22050] {
        for at in [0, 1, 700, 1152, 4321] {
            let mut sound = vec![0.0; 8000];
            sound[at] = 0.8;
            let encoded = encode(settings(rate, 1, Mp3Rate::Quality(0.0)), &sound);
            assert_eq!(encoded.delay, 1105, "576 samples as the Info frame counts them, and the decoder's 529");
            let decoded = encoded.decode();
            let peak = (0..sound.len()).max_by(|&a, &b| decoded[a].abs().total_cmp(&decoded[b].abs())).unwrap();
            assert_eq!(peak, at);
            assert!(decoded[at] > 0.4, "{}", decoded[at]);
        }
    }
}

/// There are enough frames for every sample and no more, and what they hold too
/// much fits the field in the Info frame.
#[test]
fn every_sample_comes_out_whatever_the_length() {
    for rate in SAMPLE_RATES {
        let frame = if rate < 32000 { 576 } else { 1152 };
        for count in [0, 1, 46, 47, 48, 575, 576, 577, 1151, 1152, 1153, 1199, 5000] {
            let sound = tone(count, f64::from(rate) / 60.0, rate, 0.5);
            let encoded = encode(settings(rate, 1, Mp3Rate::Quality(2.0)), &sound);
            assert_eq!(encoded.frames.len(), (count + encoded.delay).div_ceil(frame), "{count} at {rate}");
            let decoded = encoded.decode();
            assert!(decoded.len() >= count && decoded.len() - count < frame);
            if count > 40 {
                let got = snr(&sound, &decoded);
                assert!(got > 12.0, "{count} samples at {rate}: {got:.1} dB");
                // The end is as good as the rest.
                let tail = count - count.min(200);
                let got = snr(&sound[tail..], &decoded[tail..]);
                assert!(got > 10.0, "the end of {count} samples at {rate}: {got:.1} dB");
            }
        }
    }
}

/// Every sample rate with one and two channels, each with its own tone.
#[test]
fn every_sample_rate_keeps_its_channels_apart() {
    for rate in SAMPLE_RATES {
        for channels in [1u16, 2] {
            let n = usize::from(channels);
            let count = 20 * 1152;
            let frequency = |c: usize| f64::from(rate) / 1024.0 * [23.0, 57.0][c];
            let sound = interleave(&(0..n).map(|c| tone(count, frequency(c), rate, 0.4)).collect::<Vec<_>>());
            let encoded = encode(settings(rate, channels, Mp3Rate::Quality(1.0)), &sound);
            let decoded = encoded.decode();
            for c in 0..n {
                let part = 4096..count - 2048;
                let found = snr(&channel(&sound, n, c)[part.clone()], &channel(&decoded, n, c)[part]);
                assert!(found > 25.0, "{rate} Hz, channel {c} of {channels}: {found:.1} dB");
            }
        }
    }
}

/// All 252 pairs of a sample rate and one of its bit rates, for one and two
/// channels. [`Encoded::check`] sees to the frames.
#[test]
fn every_constant_rate_works() {
    for rate in SAMPLE_RATES {
        let sound = music(5 * 1152, rate);
        for channels in [1, 2] {
            let sound = if channels == 1 { sound.clone() } else { interleave(&[sound.clone(), sound.iter().rev().copied().collect()]) };
            for kilobits in if rate < 32000 { LOW_BITRATES } else { BITRATES } {
                let encoded = encode(settings(rate, channels, constant(kilobits)), &sound);
                let decoded = encoded.decode();
                let got = snr(&sound, &decoded);
                // Much of this sound is noise up to the highest frequency, of
                // which what lies above 20.5 kHz is never sent.
                let least = match kilobits / u32::from(channels) {
                    ..8 => 1.0,
                    8..96 => 6.0,
                    _ => 10.0,
                };
                assert!(got > least, "{rate} Hz, {channels} channels at {kilobits} kb/s: {got:.1} dB");
            }
        }
    }
}

/// An average is kept within a percent over ten seconds of the same kind of
/// sound, by frames of different lengths.
#[test]
fn an_average_rate_is_held() {
    let sound = music(441_000, 44100);
    for asked in [48_000, 75_000, 128_000] {
        let encoded = encode(settings(44100, 1, Mp3Rate::Average(asked)), &sound);
        let off = encoded.rate() / f64::from(asked) - 1.0;
        assert!(off.abs() < 0.015, "{:.0} for {asked}", encoded.rate());
        let (least, most) = (encoded.frames.iter().map(Vec::len).min(), encoded.frames.iter().map(Vec::len).max());
        assert!(least < most);
    }
}

/// A better quality takes more bits and leaves less noise, and silence takes
/// next to none.
#[test]
fn qualities_are_in_order() {
    // Two of them, so that the lowest quality needs more than the lowest rate.
    let sound = interleave(&[music(88_200, 44100), noise(88_200, 4).iter().map(|x| 0.05 * x).collect()]);
    let results: Vec<(f64, f64)> = (0..=9)
        .map(|quality| {
            let encoded = encode(settings(44100, 2, Mp3Rate::Quality(quality as f32)), &sound);
            (encoded.rate(), snr(&sound, &encoded.decode()))
        })
        .collect();
    println!("{results:.1?}");
    assert!(results.windows(2).all(|pair| pair[0].0 > pair[1].0 && pair[0].1 > pair[1].1), "{results:.1?}");
    let between = encode(settings(44100, 2, Mp3Rate::Quality(3.5)), &sound).rate();
    assert!(between < results[3].0 && between > results[4].0);
    let quiet = encode(settings(44100, 2, Mp3Rate::Quality(0.0)), &vec![0.0; 88_200]);
    assert!(quiet.rate() < 33_000.0, "{}", quiet.rate());
    assert!(quiet.decode().iter().all(|&x| x == 0.0));
}

/// The shortest frames there are leave room for a better sound than the lowest
/// quality asks for, and it is used.
#[test]
fn bits_that_are_there_anyway_are_used() {
    let sound = tone(88_200, 700.0, 44100, 0.3);
    let lowest = encode(settings(44100, 1, Mp3Rate::Quality(9.0)), &sound);
    assert!(lowest.rate() < 33_000.0, "{}", lowest.rate());
    let (got, constant) = (snr(&sound, &lowest.decode()), snr(&sound, &encode(settings(44100, 1, constant(32)), &sound).decode()));
    assert!(got > constant - 6.0, "{got:.1} dB, and {constant:.1} at a constant rate");
}

/// Frames save bits for the ones that need them.
#[test]
fn a_loud_frame_takes_bits_of_the_ones_before_it() {
    let sound = music(88_200, 44100);
    let encoded = encode(settings(44100, 1, constant(64)), &sound);
    let bits: Vec<usize> = encoded.check().iter().map(|frame| frame.parts.iter().flatten().map(|part| part.bits).sum()).collect();
    let own = 8 * (encoded.frames[0].len() - 21);
    let most = *bits.iter().max().unwrap();
    assert!(most > own * 3 / 2, "{most} bits at most, where a frame has {own}");
}

/// Sudden sounds are sent in short windows, between the windows made to go
/// before and after them, and leave the silence before them silent.
#[test]
fn short_windows_keep_clicks_together() {
    let count = 48_000;
    let mut clicks = vec![0.0; count];
    let places: Vec<usize> = (3000..46_000).step_by(6000).collect();
    for &at in &places {
        for (i, x) in clicks[at..at + 40].iter_mut().enumerate() {
            *x = 0.7 * (1.0 - i as f32 / 40.0) * if i % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let encoded = encode(settings(48000, 1, constant(96)), &clicks);
    let parts: Vec<Part> = encoded.check().into_iter().flat_map(|frame| frame.parts).flatten().collect();
    let blocks: Vec<usize> = parts.iter().map(|part| part.block).collect();
    let short = blocks.iter().filter(|&&block| block == 2).count();
    assert!((places.len()..=3 * places.len()).contains(&short), "{blocks:?}");
    for pair in blocks.windows(2) {
        assert!([(0, 0), (0, 1), (1, 2), (2, 2), (2, 3), (3, 0), (3, 1)].contains(&(pair[0], pair[1])), "{blocks:?}");
    }
    assert!(parts.iter().any(|part| part.subblock_gain != [0; 3]));
    let decoded = encoded.decode();
    for at in places {
        let (before, click) = (energy(&decoded[at - 1500..at - 400]), energy(&decoded[at..at + 40]));
        assert!(before < 3e-5 * click, "{before} before {click}");
    }
}

/// Two channels that are much alike are sent as sum and difference, and take
/// little more than one; two that are not are sent as they are.
#[test]
fn pairs_are_joined_when_that_pays() {
    let count = 40 * 1152;
    let (one, other) = (music(count, 44100), tone(count, 3000.0, 44100, 0.3));
    let share = |sound: &[f32]| {
        let encoded = encode(settings(44100, 2, Mp3Rate::Quality(3.0)), sound);
        let frames = encoded.check();
        (frames.iter().filter(|frame| frame.joined).count() as f64 / frames.len() as f64, encoded.rate())
    };
    let alone = encode(settings(44100, 1, Mp3Rate::Quality(3.0)), &one).rate();
    let (alike, rate) = share(&interleave(&[one.clone(), one.clone()]));
    assert!(alike > 0.95 && rate < 1.4 * alone, "{alike} joined, {rate:.0} and {alone:.0} for one");
    let (different, _) = share(&interleave(&[one, other]));
    assert!(different < 0.1, "{different} joined");
}

/// Granules of a steady sound share scale factors.
#[test]
fn granules_share_scale_factors() {
    let encoded = encode(settings(44100, 1, constant(64)), &music(40 * 1152, 44100));
    let shared = encoded.check().iter().filter(|frame| frame.parts[1][0].shared).count();
    assert!(shared > 5, "{shared} of {} frames", encoded.frames.len());
}

/// However the samples are cut into calls, the frames are the same.
#[test]
fn the_cuts_between_calls_do_not_matter() {
    let sound = interleave(&[music(20_000, 44100), noise(20_000, 8).iter().enumerate().map(|(n, x)| x * (n as f32 * 0.001).sin().powi(4)).collect()]);
    for (rate, bits) in [(44100, constant(96)), (44100, Mp3Rate::Quality(4.0)), (22050, Mp3Rate::Average(50_000))] {
        let whole = encode_in(settings(rate, 2, bits), &sound, 20_000).frames;
        for size in [1, 7, 575, 1152, 5000] {
            assert!(encode_in(settings(rate, 2, bits), &sound, size).frames == whole, "calls of {size} samples");
        }
        // Empty calls don't matter either.
        let mut encoder = Mp3Encoder::new(settings(rate, 2, bits)).unwrap();
        let mut frames = encoder.encode(&[]).unwrap();
        frames.extend(encoder.encode(&sound).unwrap());
        frames.extend(encoder.encode(&[]).unwrap());
        frames.extend(encoder.finish().unwrap());
        assert!(frames == whole);
    }
}

#[test]
fn what_the_format_lacks_is_refused() {
    let refused = |sample_rate, channels, rate| Mp3Encoder::new(settings(sample_rate, channels, rate)).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(refused(96000, 2, constant(128)).contains("48000"));
    assert!(refused(44100, 0, constant(128)).contains("channels"));
    assert!(refused(44100, 3, constant(128)).contains("channels"));
    let text = refused(44100, 2, constant(100));
    assert!(text.contains("96000") && text.contains("112000"), "{text}");
    let text = refused(16000, 2, constant(320));
    assert!(text.contains("144000") && text.contains("160000"), "{text}");
    assert!(!refused(44100, 2, Mp3Rate::Average(400_000)).is_empty());
    assert!(!refused(44100, 2, Mp3Rate::Quality(10.0)).is_empty());
    assert!(!refused(44100, 2, Mp3Rate::Quality(f32::NAN)).is_empty());

    let mut encoder = Mp3Encoder::new(settings(44100, 2, constant(128))).unwrap();
    assert!(encoder.encode(&[0.0; 3]).is_err(), "half a sample");
    for wrong in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let text = encoder.encode(&[0.0, 0.0, 0.0, wrong]).unwrap_err().to_string();
        assert!(text.contains("sample 3"), "{text}");
    }
    // What was refused leaves no trace.
    let sound = music(5000, 44100);
    let mut frames = encoder.encode(&sound).unwrap();
    frames.extend(encoder.finish().unwrap());
    assert!(frames == encode_in(encoder_settings(), &sound, 2500).frames);
    assert!(encoder.encode(&[0.0; 2]).is_err(), "finished");
}

fn encoder_settings() -> Mp3Settings {
    settings(44100, 2, constant(128))
}

/// Sounds that nobody makes, at rates and lengths drawn at random.
fn odd_sounds(rounds: usize, seed: u32) {
    let mut state = seed;
    let mut random = move |below: usize| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as usize % below
    };
    for round in 0..rounds {
        let sample_rate = SAMPLE_RATES[random(9)];
        let channels = 1 + random(2) as u16;
        let rates = if sample_rate < 32000 { LOW_BITRATES } else { BITRATES };
        let rate = match random(3) {
            0 => constant(rates[random(14)]),
            1 => Mp3Rate::Average(1000 * (rates[0] + random((rates[13] - rates[0]) as usize + 1) as u32)),
            _ => Mp3Rate::Quality(random(91) as f32 / 10.0),
        };
        let count = [1, 100, 1000, 3000, 10_000][random(5)] + random(2000);
        let level = [1e-7, 1e-3, 0.1, 1.0, 1.0, 40.0, f32::MAX][random(7)];
        let kind = random(8);
        let period = 2 + random(400);
        let white = noise(count * usize::from(channels), 1 + round as u32);
        let sound: Vec<f32> = white
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let (n, c) = (i / usize::from(channels), i % usize::from(channels));
                let square = if n / period % 2 == 0 { 1.0 } else { -1.0 };
                level * match kind {
                    0 => 0.0,
                    1 => square,
                    2 => *x,
                    3 => 1.0,
                    // Only one channel.
                    4 => if c == 0 { *x } else { 0.0 },
                    // The highest frequency there is.
                    5 => if n % 2 == 0 { 1.0 } else { -1.0 },
                    // Bursts after silence.
                    6 => if n / 1500 % 2 == 1 { square } else { 0.0 },
                    _ => if n % (10 * period) == 0 { 1.0 } else { 0.0 },
                }
            })
            .collect();
        let encoded = encode_in(settings(sample_rate, channels, rate), &sound, 1 + random(3000));
        encoded.check();
        let decoded = encoded.decode();
        assert!(decoded.len() >= sound.len() && decoded.iter().all(|x| x.is_finite()), "round {round}: {:?}, kind {kind} at {level}", encoded.settings);
        if level <= 1.0 {
            let peak = decoded.iter().fold(0f32, |peak, x| peak.max(x.abs()));
            assert!(peak < 4.0 * level + 1e-3, "round {round}: {:?}, kind {kind} at {level} peaks at {peak}", encoded.settings);
        }
    }
}

#[test]
fn odd_sounds_give_valid_frames() {
    odd_sounds(60, 1);
}

/// The same a thousand times: `cargo test --test mp3_encode -- --ignored`.
#[test]
#[ignore = "takes a minute"]
fn a_thousand_odd_sounds_give_valid_frames() {
    odd_sounds(1000, 2);
}
