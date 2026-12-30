//! The AC-3 encoder, with sound made here: the start of every frame and both of
//! its checksums are read by code of their own, and our decoder gives the sound
//! back for levels of error, timing, channels, rates and what is refused. Then
//! the same through `liteenc` and every container.

use std::path::PathBuf;
use std::process::{Command, Output};

use lite_encoder::audio::{ChannelLayout, Speaker};
use lite_encoder::codec::ac3::encoder::{bit_rates, channel_mode, Ac3Encoder, Ac3Settings, SAMPLE_RATES};
use lite_encoder::codec::ac3::Ac3Decoder;

const TAU: f64 = std::f64::consts::TAU;
/// Samples per channel in a frame.
const FRAME: usize = 1536;
/// The bit rates of the format in kb/s.
const BIT_RATES: [u32; 19] =
    [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
const LAYOUTS: [ChannelLayout; 9] = [
    ChannelLayout::Mono,
    ChannelLayout::Stereo,
    ChannelLayout::Stereo21,
    ChannelLayout::Surround30,
    ChannelLayout::Surround40,
    ChannelLayout::Quad,
    ChannelLayout::Surround50,
    ChannelLayout::Surround51,
    ChannelLayout::Surround51Side,
];

fn settings(sample_rate: u32, layout: ChannelLayout, kilobits: u32) -> Ac3Settings {
    Ac3Settings { sample_rate, layout, bit_rate: 1000 * kilobits, dialogue_level: 31 }
}

/// Numbers that look random, the same every time.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() >> 20) as usize % limit
    }

    /// Within ±1.
    fn sample(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut random = Random(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1);
    (0..count).map(|_| random.sample()).collect()
}

fn tone(count: usize, frequency: f64, rate: u32, level: f32) -> Vec<f32> {
    (0..count).map(|n| level * (TAU * (frequency * n as f64 / f64::from(rate)).fract()).sin() as f32).collect()
}

/// Tones and a beat of noise that dies away.
fn music(count: usize, rate: u32, seed: u64) -> Vec<f32> {
    let pitch = 1.0 + 0.07 * seed as f64;
    let tones = [(220.0, 0.2), (554.4, 0.1), (1318.5, 0.06), (3520.0, 0.02)];
    let tones = tones.map(|(f, level)| tone(count, f * pitch, rate, level));
    let beat = rate as usize / 5;
    let noise = noise(count, seed);
    (0..count)
        .map(|n| {
            let fade = (-((n % beat) as f32) / (0.02 * rate as f32)).exp();
            tones.iter().map(|tone| tone[n]).sum::<f32>() + 0.25 * noise[n] * fade
        })
        .collect()
}

/// Interleave channels of equal length.
fn interleave(channels: &[Vec<f32>]) -> Vec<f32> {
    (0..channels[0].len()).flat_map(|n| channels.iter().map(move |c| c[n])).collect()
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&x| f64::from(x) * f64::from(x)).sum()
}

fn decibels(ratio: f64) -> f64 {
    10.0 * ratio.max(1e-20).log10()
}

/// Signal-to-noise ratio in dB.
fn snr(want: &[f32], got: &[f32]) -> f64 {
    let error: Vec<f32> = want.iter().zip(got).map(|(a, b)| a - b).collect();
    decibels(energy(want) / energy(&error).max(1e-20))
}

/// The remainder of `data` as a polynomial, by x¹⁶ + x¹⁵ + x² + 1.
fn remainder(data: &[u8]) -> u16 {
    let mut state = 0u16;
    for bit in data.iter().flat_map(|byte| (0..8).rev().map(move |n| byte >> n & 1)) {
        let out = state >> 15 != u16::from(bit);
        state = (state << 1) ^ if out { 0x8005 } else { 0 };
    }
    state
}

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

/// The start of a frame, as far as the tests ask about it.
#[derive(Debug, PartialEq)]
struct Start {
    dialogue_level: usize,
    /// Channels of the first block with two short transforms.
    short: Vec<bool>,
    coupled: bool,
    /// The bands of a pair that are sent as sum and difference. None are known
    /// here for channels that are coupled.
    sums: Vec<bool>,
}

/// Check a frame's length, checksums and fixed fields.
fn read_start(frame: &[u8], settings: Ac3Settings) -> Start {
    let place = frame.len();
    assert_eq!(frame[..2], [0x0b, 0x77], "no sync word");
    // The first checksum covers 5/8 of the words, and so lets a decoder start.
    let words = place / 2;
    let first = 2 * (words / 2 + words / 8);
    assert_eq!(remainder(&frame[2..first]), 0, "the first checksum");
    assert_eq!(remainder(&frame[2..]), 0, "the second checksum");
    let mut bits = Bits(frame, 32);
    let rate_code = bits.take(2);
    assert_eq!([48_000, 44_100, 32_000][rate_code], settings.sample_rate);
    let size_code = bits.take(6);
    let kilobits = BIT_RATES[size_code / 2];
    assert_eq!(1000 * kilobits, settings.bit_rate);
    let longer = usize::from(rate_code == 1) * (size_code % 2);
    assert_eq!(words, (kilobits * 96_000 / settings.sample_rate) as usize + longer);
    assert_eq!((bits.take(5), bits.take(3)), (8, 0), "bsid and bsmod");
    let mode = bits.take(3);
    if mode % 2 == 1 && mode != 1 {
        bits.take(2);
    }
    if mode >= 4 {
        bits.take(2);
    }
    if mode == 2 {
        bits.take(2);
    }
    let lfe = bits.take(1) == 1;
    assert_eq!(channel_mode(settings.layout), Some((mode as u8, lfe)));
    let dialogue_level = bits.take(5);
    // Compression, a language, a room, and two time codes: nothing of it is
    // used. Then two bits about the origin.
    assert_eq!(bits.take(3), 0);
    bits.take(2);
    assert_eq!(bits.take(3), 0);
    let full = settings.layout.channels() - usize::from(lfe);
    let short = (0..full).map(|_| bits.take(1) == 1).collect();
    bits.take(full); // dither
    assert_eq!(bits.take(1), 0, "dynamic range");
    assert_eq!(bits.take(1), 1, "the first block says whether there is coupling");
    let coupled = bits.take(1) == 1;
    let sums = if mode == 2 && !coupled {
        assert_eq!(bits.take(1), 1, "the first block says what is a sum");
        (0..4).map(|_| bits.take(1) == 1).collect()
    } else {
        Vec::new()
    };
    Start { dialogue_level, short, coupled, sums }
}

fn encode_in(settings: Ac3Settings, samples: &[f32], mut cut: impl FnMut() -> usize) -> Vec<Vec<u8>> {
    let mut encoder = Ac3Encoder::new(settings).unwrap();
    assert_eq!((encoder.delay(), encoder.frame_samples()), (256, 1536));
    let mut frames = Vec::new();
    let mut rest = samples;
    while !rest.is_empty() {
        let (part, others) = rest.split_at(rest.len().min(cut() * settings.layout.channels()));
        frames.extend(encoder.encode(part).unwrap());
        rest = others;
    }
    frames.extend(encoder.finish().unwrap());
    assert!(encoder.finish().unwrap().is_empty());
    frames
}

/// Encode, and check the start of every frame.
fn encode(settings: Ac3Settings, samples: &[f32]) -> Vec<Vec<u8>> {
    let frames = encode_in(settings, samples, || 1000);
    for frame in &frames {
        let start = read_start(frame, settings);
        assert_eq!(start.dialogue_level, usize::from(settings.dialogue_level));
    }
    let count = samples.len() / settings.layout.channels();
    assert_eq!(frames.len(), (count + 256).div_ceil(FRAME));
    frames
}

/// The channels in the order of the layout, without the delay.
fn decode(settings: Ac3Settings, frames: &[Vec<u8>]) -> Vec<Vec<f32>> {
    let speakers = settings.layout.speakers();
    let mut decoder = Ac3Decoder::new();
    let mut channels = vec![Vec::new(); speakers.len()];
    for frame in frames {
        let block = decoder.decode(frame).unwrap();
        assert_eq!(block.sample_rate, settings.sample_rate);
        assert_eq!(block.speakers.len(), speakers.len());
        for (plane, speaker) in block.planes.iter().zip(&block.speakers) {
            // The format doesn't tell the sides from the back.
            let same = |&s: &Speaker| s == *speaker || beside(s) == Some(*speaker);
            let channel = speakers.iter().position(same).unwrap_or_else(|| panic!("no {speaker:?}"));
            channels[channel].extend(plane);
        }
    }
    assert_eq!(decoder.damaged_frames(), 0);
    channels.into_iter().map(|channel| channel[256..].to_vec()).collect()
}

fn beside(speaker: Speaker) -> Option<Speaker> {
    match speaker {
        Speaker::BackLeft => Some(Speaker::SideLeft),
        Speaker::BackRight => Some(Speaker::SideRight),
        _ => None,
    }
}

fn round_trip(settings: Ac3Settings, channels: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let decoded = decode(settings, &encode(settings, &interleave(channels)));
    decoded.into_iter().map(|channel| channel[..channels[0].len()].to_vec()).collect()
}

#[test]
fn every_rate_and_layout_gives_whole_frames() {
    assert_eq!(bit_rates().collect::<Vec<_>>(), BIT_RATES.map(|rate| 1000 * rate));
    // Loud noise that starts in the middle is what needs the most bits.
    let sound = |c: usize| [vec![0.0; 1000 + 300 * c], noise(2 * FRAME - 1256 - 300 * c, c as u64)].concat();
    let check = |sample_rate: u32| {
        for layout in LAYOUTS {
            let sound = interleave(&(0..layout.channels()).map(sound).collect::<Vec<_>>());
            for kilobits in BIT_RATES {
                let settings = settings(sample_rate, layout, kilobits);
                let decoded = decode(settings, &encode(settings, &sound));
                assert!(decoded.iter().flatten().all(|x| x.is_finite()), "{settings:?}");
            }
        }
    };
    std::thread::scope(|scope| {
        for sample_rate in SAMPLE_RATES {
            scope.spawn(move || check(sample_rate));
        }
    });
}

#[test]
fn random_settings_and_cuts_give_whole_frames() {
    for seed in 1..=200 {
        let mut random = Random(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed) | 1);
        for _ in 0..9 {
            random.next();
        }
        let settings = Ac3Settings {
            dialogue_level: 1 + random.below(31) as u8,
            ..settings(random.pick(&SAMPLE_RATES), random.pick(&LAYOUTS), random.pick(&BIT_RATES))
        };
        let count = [0, 1, 1280, 1281, 3000 + random.below(3000)][random.below(5).max(random.below(5))];
        let channels: Vec<Vec<f32>> = (0..settings.layout.channels())
            .map(|_| {
                let (kind, level) = (random.below(7), random.pick(&[3.0, 1.0, 0.3, 0.01, 1e-4]));
                (0..count)
                    .map(|n| {
                        let (noise, time) = (random.sample(), n as f32);
                        level * match kind {
                            0 => 0.0,
                            1 => noise,
                            2 => (0.03 * time).sin(),
                            3 => (0.01 * time).sin().signum(),
                            4 => 1.0,
                            5 => noise * (-((n % 2000) as f32) / 100.0).exp(),
                            _ => (2e-5 * time * time).sin(),
                        }
                    })
                    .collect()
            })
            .collect();
        let samples = interleave(&channels);
        let frames = encode(settings, &samples);
        assert_eq!(decode(settings, &frames)[0].len() + 256, frames.len() * FRAME);
        assert!(frames == encode_in(settings, &samples, || 1 + random.below(2500)), "seed {seed}: the cuts matter");
    }
}

#[test]
fn a_rate_with_a_fraction_of_a_word_is_held() {
    // 192 kb/s are 417.96 words of 16 bits at 44.1 kHz.
    let settings = settings(44_100, ChannelLayout::Mono, 192);
    let frames = encode(settings, &vec![0.0; 147 * FRAME - 256]);
    let bytes: usize = frames.iter().map(Vec::len).sum();
    assert_eq!(bytes as f64 * 8.0, 192_000.0 * (147 * FRAME) as f64 / 44_100.0);
}

#[test]
fn more_bits_give_less_error() {
    let count = 12 * FRAME;
    let sound = [music(count, 48_000, 1), music(count, 48_000, 2)];
    let mut before = 0.0;
    for (kilobits, least) in [(96, 13.0), (192, 15.5), (384, 20.5), (640, 27.0)] {
        let decoded = round_trip(settings(48_000, ChannelLayout::Stereo, kilobits), &sound);
        let ratio = snr(&sound.concat(), &decoded.concat());
        assert!(ratio > least && ratio > before, "{kilobits} kb/s: {ratio:.1} dB after {before:.1} dB");
        before = ratio;
    }
}

#[test]
fn the_delay_is_right_to_the_sample() {
    let sound = [music(5000, 44_100, 3)];
    let decoded = &round_trip(settings(44_100, ChannelLayout::Mono, 320), &sound)[0];
    let at = snr(&sound[0][1..4999], &decoded[1..4999]);
    for shifted in [&decoded[..4998], &decoded[2..]] {
        assert!(snr(&sound[0][1..4999], shifted) < at - 10.0);
    }
    assert!(at > 28.0, "{at:.1} dB");
}

#[test]
fn every_channel_comes_back_in_its_place() {
    for layout in LAYOUTS {
        for (kilobits, least) in [(640, 45.0), (20 * layout.channels() as u32 + 40, 18.0)] {
            let kilobits = BIT_RATES.into_iter().find(|&rate| rate >= kilobits).unwrap();
            let channels: Vec<_> = layout
                .speakers()
                .iter()
                .enumerate()
                .map(|(c, &speaker)| {
                    let low = speaker == Speaker::LowFrequency;
                    tone(6 * FRAME, if low { 60.0 } else { 400.0 + 170.0 * c as f64 }, 48_000, 0.2 + 0.05 * c as f32)
                })
                .collect();
            let decoded = round_trip(settings(48_000, layout, kilobits), &channels);
            for (c, (want, got)) in channels.iter().zip(&decoded).enumerate() {
                let ratio = snr(want, got);
                assert!(ratio > least, "{layout:?} at {kilobits} kb/s, channel {c}: {ratio:.1} dB");
            }
        }
    }
}

#[test]
fn a_pair_is_sent_as_sum_and_difference_where_that_pays() {
    let count = 6 * FRAME;
    let settings = settings(48_000, ChannelLayout::Stereo, 384);
    // Of the frames that aren't coupled, how many are all sums, and how many have
    // none?
    let sums = |sound: &[Vec<f32>]| {
        let frames = encode(settings, &interleave(sound));
        let starts: Vec<Start> = frames.iter().map(|frame| read_start(frame, settings)).filter(|start| !start.coupled).collect();
        let count = |wanted: [bool; 4]| starts.iter().filter(|start| start.sums == wanted).count();
        (count([true; 4]), count([false; 4]), starts.len())
    };
    let middle = music(count, 48_000, 4);
    let side: Vec<f32> = middle.iter().map(|x| -0.9 * x).collect();
    assert_eq!(sums(&[middle.clone(), middle.clone()]), (7, 0, 7));
    let (all, _, whole) = sums(&[middle.clone(), side.clone()]);
    assert!(all > 1 && all == whole, "{all} of {whole}");
    // Next to a faint channel both would be loud.
    let faint = noise(count, 2).iter().map(|x| 0.03 * x).collect();
    let (_, none, whole) = sums(&[noise(count, 1), faint]);
    assert!(none > 1 && none == whole, "{none} of {whole}");
    // And it comes back.
    for other in [side, middle.iter().map(|x| 0.9 * x).collect()] {
        let sound = [middle.clone(), other];
        let decoded = round_trip(settings, &sound);
        for (want, got) in sound.iter().zip(&decoded) {
            assert!(snr(want, got) > 26.0, "{:.1} dB", snr(want, got));
        }
    }
}

/// How strong the part of `x` between two frequencies is, in dB. They are given
/// as shares of the sample rate.
fn level(x: &[f32], [from, to]: [f64; 2]) -> f64 {
    // The difference of two windowed low passes.
    let taps: Vec<f64> = (-40i32..=40)
        .map(|n| {
            let t = f64::from(n);
            let low = |edge: f64| if n == 0 { 2.0 * edge } else { (TAU * edge * t).sin() / (0.5 * TAU * t) };
            (low(to) - low(from)) * (0.5 + 0.5 * (TAU * t / 82.0).cos())
        })
        .collect();
    let filtered = x.windows(81).map(|x| x.iter().zip(&taps).map(|(&x, t)| f64::from(x) * t).sum::<f64>() as f32);
    decibels(energy(&filtered.collect::<Vec<_>>()))
}

#[test]
fn coupled_channels_keep_their_own_level() {
    let count = 10 * FRAME;
    let common = noise(count, 5);
    for (layout, kilobits) in [(ChannelLayout::Stereo, 80), (ChannelLayout::Surround51, 224)] {
        let settings = settings(48_000, layout, kilobits);
        let levels = [0.3, 0.12, 0.05, 0.0, 0.2, 0.08];
        let sound: Vec<Vec<f32>> = (0..layout.channels())
            .map(|c| {
                let own = noise(count, 60 + c as u64);
                common.iter().zip(own).map(|(x, own)| levels[c] * (x + 0.3 * own)).collect()
            })
            .collect();
        let frames = encode(settings, &interleave(&sound));
        assert!(frames[2..8].iter().all(|frame| read_start(frame, settings).coupled), "{layout:?}");
        let decoded = decode(settings, &frames);
        for (c, (want, got)) in sound.iter().zip(&decoded).enumerate().filter(|&(c, _)| levels[c] > 0.0) {
            let place = 2 * FRAME..8 * FRAME;
            // From 4 to 7 kHz.
            let band = [0.083, 0.146];
            let change = level(&got[place.clone()], band) - level(&want[place], band);
            assert!(change.abs() < 1.0, "{layout:?} channel {c}: {change:.1} dB");
        }
    }
    // With bits enough every channel is sent whole.
    let settings = settings(48_000, ChannelLayout::Stereo, 384);
    let frames = encode(settings, &interleave(&[noise(count, 1), noise(count, 2)]));
    assert!(frames.iter().all(|frame| !read_start(frame, settings).coupled));
}

#[test]
fn an_attack_has_no_noise_before_it() {
    // It comes in the first block of a frame, so that the start tells about it.
    let onset = 4 * FRAME + 100;
    let count = 7 * FRAME;
    for (layout, kilobits) in [(ChannelLayout::Mono, 128), (ChannelLayout::Stereo, 384), (ChannelLayout::Stereo, 192)] {
        let sound: Vec<Vec<f32>> = (0..layout.channels())
            .map(|c| [vec![0.0; onset], noise(count - onset, 8 + c as u64)].concat())
            .collect();
        let settings = settings(48_000, layout, kilobits);
        let frames = encode(settings, &interleave(&sound));
        // With few bits a long transform can do, if its noise is hidden.
        let short = kilobits != 192;
        assert!(!short || read_start(&frames[4], settings).short.iter().all(|&short| short), "{layout:?}");
        assert!(!read_start(&frames[1], settings).short.contains(&true));
        for channel in decode(settings, &frames) {
            // With a long transform there would be noise from here on.
            let before = decibels(energy(&channel[4 * FRAME - 250..4 * FRAME - 50]) / 200.0);
            let after = decibels(energy(&channel[onset..onset + 200]) / 200.0);
            let most = if short { -90.0 } else { after - 20.0 };
            assert!(before < most, "{layout:?}: {before:.1} dB before the attack, {after:.1} dB after it");
        }
    }
}

#[test]
fn tones_go_on_through_a_burst_of_noise() {
    let (count, beat) = (24 * FRAME, 9600);
    let burst = |seed| -> Vec<f32> {
        let fade = |n: usize| 0.25 * (-((n % beat) as f32) / 960.0).exp();
        noise(count, seed).iter().enumerate().map(|(n, x)| fade(n) * x).collect()
    };
    let channels = [1.07, 1.14].map(|pitch| {
        let tones = [(220.0, 0.2), (554.4, 0.1), (1318.5, 0.06)].map(|(f, level)| tone(count, f * pitch, 48_000, level));
        let noise = burst((100.0 * pitch) as u64);
        (0..count).map(|n| noise[n] + tones.iter().map(|tone| tone[n]).sum::<f32>()).collect::<Vec<f32>>()
    });
    let decoded = round_trip(settings(48_000, ChannelLayout::Stereo, 192), &channels);
    for (want, got) in channels.iter().zip(&decoded) {
        let error: Vec<f32> = want.iter().zip(got).map(|(a, b)| a - b).collect();
        // Up to 1.5 kHz, around the start of each burst.
        let band = [0.0, 0.031];
        for start in (1..count / beat).map(|n| n * beat) {
            let place = start - 600..start + 600;
            let ratio = level(&want[place.clone()], band) - level(&error[place], band);
            assert!(ratio > 20.0, "the burst at {start}: {ratio:.1} dB");
        }
    }
}

#[test]
fn silence_stays_silent() {
    for layout in [ChannelLayout::Mono, ChannelLayout::Surround51] {
        let settings = settings(48_000, layout, 640);
        let decoded = round_trip(settings, &vec![vec![0.0; 3 * FRAME]; layout.channels()]);
        assert!(decoded.iter().flatten().all(|&x| x == 0.0), "{layout:?}");
    }
}

#[test]
fn every_length_comes_back_whole() {
    let settings = settings(32_000, ChannelLayout::Mono, 192);
    for count in [0, 1, 1279, 1280, 1281, 1536, 4000] {
        let sound = tone(count, 700.0, 32_000, 0.5);
        let decoded = &decode(settings, &encode(settings, &sound))[0];
        assert!(decoded.len() >= count, "{count} samples");
        // The last samples too, not just most of them.
        let last = count.saturating_sub(200);
        if count > 200 {
            assert!(snr(&sound[last..], &decoded[last..count]) > 45.0, "{count} samples");
        }
    }
}

#[test]
fn what_the_format_lacks_is_refused() {
    let good = settings(48_000, ChannelLayout::Stereo, 192);
    for (settings, words) in [
        (Ac3Settings { sample_rate: 22_050, ..good }, "22050 Hz"),
        (Ac3Settings { layout: ChannelLayout::Surround71, ..good }, "5.1 is the largest"),
        (Ac3Settings { bit_rate: 200_000, ..good }, "the nearest are 192000 and 224000"),
        (Ac3Settings { bit_rate: 1_000, ..good }, "the lowest are 32000 and 40000"),
        (Ac3Settings { bit_rate: 1_000_000, ..good }, "the highest are 576000 and 640000"),
        (Ac3Settings { dialogue_level: 0, ..good }, "dialogue level of 0"),
        (Ac3Settings { dialogue_level: 32, ..good }, "dialogue level of 32"),
    ] {
        let error = Ac3Encoder::new(settings).err().expect(words).to_string();
        assert!(error.contains(words), "{error}");
    }
    let mut encoder = Ac3Encoder::new(good).unwrap();
    assert!(encoder.encode(&[0.0; 3]).is_err());
    assert!(encoder.encode(&[0.0, f32::NAN]).is_err());
    assert!(encoder.encode(&[f32::INFINITY, 0.0]).is_err());
    // None of it was taken in.
    assert_eq!(encoder.encode(&[0.0; 2]).unwrap().len() + encoder.finish().unwrap().len(), 1);
    assert!(encoder.encode(&[0.0; 2]).is_err());
}

/// A folder with `in.wav`, half a second of two channels, that goes away again.
struct Folder(PathBuf);

/// Samples per channel in it.
const LENGTH: usize = 22_050;

impl Folder {
    fn new(name: &str) -> Self {
        let folder = Folder(std::env::temp_dir().join(format!("ac3-encode-{name}-{}", std::process::id())));
        std::fs::create_dir_all(&folder.0).unwrap();
        folder.write("raw", &folder.sound());
        folder.run("-f f32le -ar 44100 -ac 2 -i raw -c:a pcm_f32le in.wav");
        folder
    }

    fn sound(&self) -> Vec<f32> {
        interleave(&[music(LENGTH, 44_100, 5), music(LENGTH, 44_100, 6)])
    }

    fn write(&self, name: &str, samples: &[f32]) {
        let bytes: Vec<u8> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(self.0.join(name), bytes).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap()
    }

    fn command(&self, args: &str, avx2: &str) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        command.current_dir(&self.0).env("LITE_ENCODER_AVX2", avx2).args(["-y", "-nostats"]);
        command.args(args.split(' ')).output().expect("run liteenc")
    }

    fn run(&self, args: &str) {
        let run = self.command(args, "");
        assert!(run.status.success(), "{args}: {}", String::from_utf8_lossy(&run.stderr));
    }

    /// The first frame of a bare stream.
    fn first_frame(&self, name: &str, length: usize) -> Vec<u8> {
        let stream = self.read(name);
        assert_eq!(stream.get(length..length + 2), Some(&[0x0b, 0x77][..]), "{name}: no second frame after {length} bytes");
        stream[..length].to_vec()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn every_container_gives_the_sound_back() {
    let folder = Folder::new("containers");
    let sound = folder.sound();
    let frames = (LENGTH + 256).div_ceil(FRAME);
    folder.run("-i in.wav -c:a ac3 -b:a 192k out.ac3");
    let stream = folder.read("out.ac3");
    // Those of the first three can say what is not meant to be heard.
    for (name, start, count) in [
        ("out.mkv", 0, LENGTH),
        ("out.mp4", 0, LENGTH),
        ("out.mov", 0, LENGTH),
        ("out.ts", 256, frames * FRAME),
        ("out.ac3", 256, frames * FRAME),
    ] {
        folder.run(&format!("-i in.wav -c:a ac3 -b:a 192k {name}"));
        folder.run(&format!("-i {name} -c copy copy.ac3"));
        assert!(folder.read("copy.ac3") == stream, "{name} has other frames");
        folder.run(&format!("-i {name} -f f32le back"));
        let back: Vec<f32> = folder.read("back").as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect();
        assert_eq!(back.len(), 2 * count, "{name}");
        let ratio = snr(&sound, &back[2 * start..2 * (start + LENGTH)]);
        assert!(ratio > 14.0, "{name}: {ratio:.1} dB");
    }
}

#[test]
fn options_go_into_the_stream() {
    let folder = Folder::new("options");
    // A stereo frame at 44.1 kHz has 417 or 418 words at 192 kb/s, the default.
    folder.run("-i in.wav out.ac3");
    let mut settings = settings(44_100, ChannelLayout::Stereo, 192);
    assert_eq!(read_start(&folder.first_frame("out.ac3", 834), settings).dialogue_level, 31);
    folder.run("-i in.wav -c:a ac3 -dialnorm -24 out.ac3");
    assert_eq!(read_start(&folder.first_frame("out.ac3", 834), settings).dialogue_level, 24);
    // What the format lacks becomes the nearest that it has.
    settings = Ac3Settings { sample_rate: 48_000, layout: ChannelLayout::Surround51, bit_rate: 448_000, dialogue_level: 31 };
    folder.run("-f f32le -ar 96000 -ac 8 -i raw -c:a ac3 out.ac3");
    read_start(&folder.first_frame("out.ac3", 1792), settings);
    settings = Ac3Settings { sample_rate: 32_000, layout: ChannelLayout::Mono, bit_rate: 96_000, dialogue_level: 31 };
    folder.run("-f f32le -ar 8000 -ac 1 -i raw -c:a ac3 out.ac3");
    read_start(&folder.first_frame("out.ac3", 576), settings);
    for (args, words) in [
        ("-c:a ac3 -b:a 200k x.mkv", "192000 and 224000"),
        ("-c:a ac3 -ar 22050 x.mkv", "the nearest is 32000 Hz"),
        ("-c:a ac3 -ac 8 x.mkv", "use -ac 6"),
        ("-c:a ac3 -q:a 3 x.mkv", "`-q:a` is for"),
        ("-c:a aac -dialnorm -24 x.mkv", "`-dialnorm` is for AC-3"),
        ("-c:a ac3 x.webm", "webm"),
    ] {
        let run = folder.command(&format!("-i in.wav {args}"), "");
        let message = String::from_utf8_lossy(&run.stderr).to_lowercase();
        assert!(!run.status.success() && message.contains(&words.to_lowercase()), "{args}: {message}");
    }
}

#[test]
fn both_versions_for_processors_give_the_same_bytes() {
    let folder = Folder::new("avx2");
    for (input, rate) in [("-i in.wav", "96k"), ("-i in.wav", "384k"), ("-f f32le -ar 48000 -ac 6 -i raw", "256k")] {
        let args = format!("{input} -c:a ac3 -b:a {rate} out.ac3");
        folder.run(&args);
        let usual = folder.read("out.ac3");
        assert!(folder.command(&args, "off").status.success());
        assert!(folder.read("out.ac3") == usual, "{args}");
    }
}
