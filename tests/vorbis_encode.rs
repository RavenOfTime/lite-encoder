//! The Vorbis encoder, with sound made here: our decoder gives it back for
//! levels of error, timing, channels, rates and what is refused, and the headers
//! are read by code of their own. Then the same through `liteenc` and every
//! container.

use std::path::PathBuf;
use std::process::{Command, Output};

use lite_encoder::audio::{ChannelLayout, Speaker};
use lite_encoder::codec::vorbis::encoder::{
    has_layout, VorbisEncoder, VorbisPacket, VorbisRate, VorbisSettings, SAMPLE_RATES,
};
use lite_encoder::codec::vorbis::{join_headers, VorbisDecoder};

const TAU: f64 = std::f64::consts::TAU;
const LAYOUTS: [ChannelLayout; 9] = [
    ChannelLayout::Mono,
    ChannelLayout::Stereo,
    ChannelLayout::Surround30,
    ChannelLayout::Quad,
    ChannelLayout::Surround50,
    ChannelLayout::Surround51,
    ChannelLayout::Surround51Side,
    ChannelLayout::Surround61,
    ChannelLayout::Surround71,
];

fn quality(sample_rate: u32, layout: ChannelLayout, quality: f32) -> VorbisSettings {
    VorbisSettings { sample_rate, layout, rate: VorbisRate::Quality(quality) }
}

fn average(sample_rate: u32, layout: ChannelLayout, kilobits: u32) -> VorbisSettings {
    VorbisSettings { sample_rate, layout, rate: VorbisRate::Average(1000 * kilobits) }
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

/// A whole stream.
struct Stream {
    settings: VorbisSettings,
    headers: [Vec<u8>; 3],
    packets: Vec<VorbisPacket>,
    delay: usize,
    padding: usize,
}

impl Stream {
    /// Encode with as many samples per channel in each call as `cut` says.
    fn cut(settings: VorbisSettings, samples: &[f32], mut cut: impl FnMut() -> usize) -> Stream {
        let channels = settings.layout.channels();
        let mut encoder = VorbisEncoder::new(settings).unwrap();
        let mut packets = Vec::new();
        let mut rest = samples;
        while !rest.is_empty() {
            let (now, later) = rest.split_at((cut() * channels).min(rest.len()));
            packets.extend(encoder.encode(now).unwrap());
            rest = later;
        }
        packets.extend(encoder.finish().unwrap());
        assert!(encoder.finish().unwrap().is_empty());
        let headers = encoder.headers().map(<[u8]>::to_vec);
        let (delay, padding) = (encoder.delay() as usize, encoder.padding() as usize);
        let count: usize = packets.iter().map(|packet| packet.samples as usize).sum();
        let given = samples.len() / channels;
        assert_eq!(count, if given == 0 { 0 } else { delay + given + padding });
        Stream { settings, headers, packets, delay, padding }
    }

    fn new(settings: VorbisSettings, samples: &[f32]) -> Stream {
        Stream::cut(settings, samples, || 4096)
    }

    /// Every channel as the decoder gives it, without what is not to be heard.
    fn decode(&self) -> Vec<Vec<f32>> {
        let headers = self.headers.each_ref().map(|header| &header[..]);
        let mut decoder = VorbisDecoder::new(&join_headers(headers)).unwrap();
        let mut channels = vec![Vec::new(); self.settings.layout.channels()];
        for (n, packet) in self.packets.iter().enumerate() {
            let sound = decoder.decode(&packet.data).unwrap_or_else(|e| panic!("{:?} packet {n}: {e}", self.settings));
            assert_eq!(sound.len(), channels.len());
            for (channel, sound) in channels.iter_mut().zip(sound) {
                assert_eq!(sound.len(), packet.samples as usize, "{:?} packet {n}", self.settings);
                assert!(sound.iter().all(|x| x.is_finite()));
                channel.extend(sound);
            }
        }
        for channel in &mut channels {
            let end = channel.len().saturating_sub(self.padding);
            channel.truncate(end);
            channel.drain(..self.delay.min(end));
        }
        channels
    }

    /// Bytes of all packets.
    fn size(&self) -> usize {
        self.packets.iter().map(|packet| packet.data.len()).sum()
    }
}

fn round_trip(settings: VorbisSettings, channels: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let back = Stream::new(settings, &interleave(channels)).decode();
    assert!(back.iter().all(|channel| channel.len() == channels[0].len()), "{settings:?}");
    back
}

/// The specification's order of bits: the lowest of the first byte first.
struct Bits<'a>(&'a [u8], usize);

impl Bits<'_> {
    fn take(&mut self, count: usize) -> usize {
        (0..count).fold(0, |value, n| {
            let bit = self.0[self.1 / 8] >> (self.1 % 8) & 1;
            self.1 += 1;
            value | usize::from(bit) << n
        })
    }
}

#[test]
fn every_rate_and_layout_gives_the_sound_back() {
    for (n, sample_rate) in [8_000, 11_025, 16_000, 22_050, 25_999, 26_000, 44_100, 48_000, 96_000, 192_000].into_iter().enumerate() {
        for (m, layout) in LAYOUTS.into_iter().enumerate() {
            let count = 4_000 + 277 * m + 91 * n;
            let channels: Vec<Vec<f32>> = (0..layout.channels()).map(|c| music(count, sample_rate, (c + m) as u64)).collect();
            let settings = quality(sample_rate, layout, 6.0);
            for (c, (want, got)) in channels.iter().zip(round_trip(settings, &channels)).enumerate() {
                // At the highest rates much of the noise can't be heard.
                let ratio = snr(want, &got);
                assert!(ratio > 7.5, "{settings:?} channel {c}: {ratio:.1} dB");
            }
        }
    }
}

/// 200 streams of all kinds of sound at all kinds of settings. The tests are
/// built with checks for overflow.
#[test]
fn random_settings_and_cuts_give_whole_streams() {
    let mut random = Random(20);
    for case in 0..200 {
        let layout = random.pick(&LAYOUTS);
        let channels = layout.channels();
        let sample_rate = random.pick(&[8_000, 9_999, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000, 192_000]);
        let settings = if random.below(3) == 0 {
            average(sample_rate, layout, (8 + random.below(492)) as u32 * channels as u32)
        } else {
            quality(sample_rate, layout, random.below(111) as f32 / 10.0 - 1.0)
        };
        let count = random.pick(&[1, 63, 1024, 2047, 2048, 2049]).max(random.below(9) * random.below(1_400));
        let same = random.below(4) == 0;
        let sounds: Vec<Vec<f32>> = (0..channels)
            .map(|_| {
                let level = random.pick(&[1.0, 0.3, 0.01, 1e-5, 4.0, 1e9]);
                let noise = noise(count, random.next());
                let sound: Vec<f32> = match random.below(8) {
                    0 => vec![0.0; count],
                    1 => noise,
                    2 => tone(count, 1000.0, sample_rate, 1.0),
                    3 => (0..count).map(|n| if n % 3001 < 40 { noise[n] } else { 0.0 }).collect(),
                    4 => (0..count).map(|n| if n / 100 % 2 == 0 { 1.0 } else { -1.0 }).collect(),
                    5 => vec![1.0; count],
                    6 => (0..count).map(|n| if n / 700 % 2 == 0 { noise[n] } else { 0.001 * noise[n] }).collect(),
                    _ => music(count, sample_rate, 3),
                };
                sound.iter().map(|x| x * level).collect()
            })
            .collect();
        let sounds = if same { vec![sounds[0].clone(); channels] } else { sounds };
        let samples = interleave(&sounds);
        let whole = Stream::new(settings, &samples);
        assert!(whole.decode().iter().all(|channel| channel.len() == count), "case {case}: {settings:?}");
        let cut = Stream::cut(settings, &samples, || 1 + random.below(3_000));
        assert!(whole.packets == cut.packets, "case {case}: {settings:?} depends on how the sound is cut");
    }
}

#[test]
fn a_better_quality_has_less_error_and_more_bytes() {
    let channels = [music(60_000, 44_100, 1), music(60_000, 44_100, 2)];
    let results: Vec<(f64, usize)> = [-1.0, 0.0, 2.5, 5.0, 7.0, 10.0]
        .map(|q| {
            let stream = Stream::new(quality(44_100, ChannelLayout::Stereo, q), &interleave(&channels));
            (snr(&channels[0], &stream.decode()[0]), stream.size())
        })
        .to_vec();
    assert!(results.windows(2).all(|pair| pair[0].0 < pair[1].0 && pair[0].1 < pair[1].1), "{results:.1?}");
    assert!(results[0].0 > 4.0 && results[5].0 > 28.0, "{results:.1?}");
}

/// Loud noise, then hardly anything, then music.
#[test]
fn an_average_rate_is_held() {
    let rate = 48_000;
    let mut sound = noise(3 * rate, 1);
    sound.extend(tone(3 * rate, 440.0, 48_000, 0.01));
    sound.extend(music(6 * rate, 48_000, 2));
    let seconds = sound.len() as f64 / rate as f64;
    for kilobits in [32, 64, 128, 256] {
        let stream = Stream::new(average(48_000, ChannelLayout::Mono, kilobits), &sound);
        let got = stream.size() as f64 * 8.0 / seconds / 1000.0;
        assert!((got / f64::from(kilobits) - 1.0).abs() < 0.08, "{got:.1} kb/s for {kilobits}");
    }
}

#[test]
fn the_sound_is_neither_early_nor_late() {
    for sample_rate in [16_000, 48_000] {
        let sound = music(20_000, sample_rate, 4);
        let back = &round_trip(quality(sample_rate, ChannelLayout::Mono, 8.0), std::slice::from_ref(&sound))[0];
        assert!(snr(&sound, back) > 20.0);
        assert!(snr(&sound[1..], back) < 20.0 && snr(&sound, &back[1..]) < 20.0);
        // The first and last samples too: there is no fade.
        for part in [0..300, 19_700..20_000] {
            let ratio = snr(&sound[part.clone()], &back[part]);
            assert!(ratio > 12.0, "{sample_rate} Hz: {ratio:.1} dB");
        }
    }
}

/// Sound that is there at once, as in a piece cut out of a longer one, is as good
/// at its start as later: the encoder takes it as going on with its mirror image,
/// and not as a jump out of silence.
#[test]
fn sound_that_starts_at_full_level_is_good_at_once() {
    let sound: Vec<f32> = (0..20_480).map(|n| 0.5 * (TAU * 300.0 * f64::from(n) / 48_000.0).cos() as f32).collect();
    let back = &round_trip(quality(48_000, ChannelLayout::Mono, 5.0), std::slice::from_ref(&sound))[0];
    let (start, all) = (snr(&sound[..256], &back[..256]), snr(&sound, back));
    assert!(start > all - 3.0, "{start:.1} dB at the start, {all:.1} dB in all");
}

/// Each channel has a tone of its own, and no other channel has it.
#[test]
fn every_channel_comes_back_in_its_place() {
    for layout in LAYOUTS {
        let channels: Vec<Vec<f32>> = layout
            .speakers()
            .iter()
            .enumerate()
            .map(|(c, &speaker)| tone(24_000, if speaker == Speaker::LowFrequency { 60.0 } else { 500.0 + 370.0 * c as f64 }, 48_000, 0.3))
            .collect();
        for (c, (want, got)) in channels.iter().zip(round_trip(quality(48_000, layout, 5.0), &channels)).enumerate() {
            let ratio = snr(want, &got);
            assert!(ratio > 15.0, "{layout:?} channel {c}: {ratio:.1} dB");
        }
    }
}

/// What both channels of a pair have in common is sent once. It costs a little
/// more than from one channel, as errors that both have are easier to hear.
#[test]
fn a_pair_that_is_alike_costs_little_more_than_one_channel() {
    let sound = music(60_000, 44_100, 7);
    let other = music(60_000, 44_100, 8);
    let size = |layout, channels: &[Vec<f32>]| Stream::new(quality(44_100, layout, 5.0), &interleave(channels)).size() as f64;
    let one = size(ChannelLayout::Mono, std::slice::from_ref(&sound));
    let alike = size(ChannelLayout::Stereo, &[sound.clone(), sound.clone()]);
    let apart = size(ChannelLayout::Stereo, &[sound.clone(), other]);
    assert!(alike < 1.6 * one, "{alike} bytes for two, {one} for one");
    assert!(apart > 2.0 * one, "{apart} bytes for two that differ, {one} for one");
    let back = round_trip(quality(44_100, ChannelLayout::Stereo, 5.0), &[sound.clone(), sound]);
    assert_eq!(back[0], back[1]);
}

/// A click in the middle of silence has no noise in front of it but in the
/// moment just before, where nobody hears it.
#[test]
fn an_attack_has_no_noise_before_it() {
    let noise = noise(40_000, 9);
    for at in [15_000, 15_300, 15_800, 16_400] {
        let sound: Vec<f32> = (0..40_000)
            .map(|n| if n < at { 0.0 } else { 0.7 * noise[n] * (-((n - at) as f32) / 600.0).exp() })
            .collect();
        let back = &round_trip(quality(48_000, ChannelLayout::Mono, 3.0), std::slice::from_ref(&sound))[0];
        let early = energy(&back[at - 1_500..at - 256]) / 1_244.0;
        let click = energy(&sound[at..at + 500]) / 500.0;
        assert!(decibels(early / click) < -60.0, "at {at}: {:.1} dB", decibels(early / click));
        assert!(snr(&sound[at..at + 2_000], &back[at..at + 2_000]) > 2.5);
    }
}

/// A block of silence has a byte.
#[test]
fn silence_stays_silent_and_costs_nothing() {
    let stream = Stream::new(quality(48_000, ChannelLayout::Surround51, 5.0), &vec![0.0; 6 * 48_000]);
    assert!(stream.decode().iter().flatten().all(|&x| x == 0.0));
    assert!(stream.size() <= 2 * stream.packets.len(), "{} bytes in {} packets", stream.size(), stream.packets.len());
}

#[test]
fn every_length_comes_back_whole() {
    for sample_rate in [22_050, 44_100] {
        let sound = music(9_000, sample_rate, 5);
        for count in [1, 2, 63, 64, 65, 127, 128, 129, 1_023, 1_024, 1_025, 2_047, 2_048, 2_049, 4_097, 8_999] {
            let back = round_trip(quality(sample_rate, ChannelLayout::Mono, 5.0), &[sound[..count].to_vec()]);
            assert_eq!(back[0].len(), count);
            assert!(count < 1_000 || snr(&sound[..count], &back[0]) > 8.0, "{count}");
        }
    }
    let empty = Stream::new(quality(44_100, ChannelLayout::Stereo, 5.0), &[]);
    assert!(empty.packets.is_empty());
}

/// The first header by the specification's list (section 4.2.2), and the second
/// one, which names the encoder and has no comments.
#[test]
fn the_headers_say_what_the_stream_is() {
    for (settings, sizes) in [
        (average(8_000, ChannelLayout::Mono, 24), (7, 10)),
        (quality(22_050, ChannelLayout::Stereo, 3.0), (7, 10)),
        (average(44_100, ChannelLayout::Surround51, 320), (8, 11)),
        (quality(192_000, ChannelLayout::Surround71, -1.0), (8, 11)),
    ] {
        let encoder = VorbisEncoder::new(settings).unwrap();
        let [first, second, third] = encoder.headers();
        for (n, header) in [first, second, third].into_iter().enumerate() {
            assert_eq!((header[0], &header[1..7]), (2 * n as u8 + 1, &b"vorbis"[..]));
        }
        let mut bits = Bits(first, 56);
        assert_eq!(bits.take(32), 0);
        assert_eq!(bits.take(8), settings.layout.channels());
        assert_eq!(bits.take(32), settings.sample_rate as usize);
        let usual = if let VorbisRate::Average(rate) = settings.rate { rate as usize } else { 0 };
        assert_eq!([bits.take(32), bits.take(32), bits.take(32)], [0, usual, 0]);
        assert_eq!((bits.take(4), bits.take(4), bits.take(1)), (sizes.0, sizes.1, 1));
        assert_eq!(first.len(), 30);
        assert_eq!(second[7..], *b"\x0c\0\0\0lite-encoder\0\0\0\0\x01");
        assert!(third.len() < 8_500, "{} bytes of setup", third.len());
    }
}

#[test]
fn what_the_format_lacks_is_refused() {
    let good = quality(48_000, ChannelLayout::Stereo, 3.0);
    let rate = |rate| VorbisSettings { rate, ..good };
    for (settings, words) in [
        (VorbisSettings { sample_rate: 7_999, ..good }, "8000 to 192000"),
        (VorbisSettings { sample_rate: 192_001, ..good }, "8000 to 192000"),
        (VorbisSettings { layout: ChannelLayout::Stereo21, ..good }, "no layout for 2.1"),
        (VorbisSettings { layout: ChannelLayout::Surround40, ..good }, "no layout for 4.0"),
        (rate(VorbisRate::Quality(-1.1)), "outside -1 to 10"),
        (rate(VorbisRate::Quality(10.1)), "outside -1 to 10"),
        (rate(VorbisRate::Quality(f32::NAN)), "outside -1 to 10"),
        (rate(VorbisRate::Average(15_998)), "16 to 1000 kbit/s"),
        (rate(VorbisRate::Average(1_000_002)), "16 to 1000 kbit/s"),
    ] {
        let error = VorbisEncoder::new(settings).err().expect(words).to_string();
        assert!(error.contains(words), "{error}");
    }
    assert!(SAMPLE_RATES.contains(&8_000) && SAMPLE_RATES.contains(&192_000));
    for layout in ChannelLayout::ALL {
        assert_eq!(has_layout(layout), LAYOUTS.contains(&layout), "{layout:?}");
        assert_eq!(VorbisEncoder::new(VorbisSettings { layout, ..good }).is_ok(), has_layout(layout), "{layout:?}");
    }
    let mut encoder = VorbisEncoder::new(good).unwrap();
    assert!(encoder.encode(&[0.0; 3]).is_err());
    assert!(encoder.encode(&[0.0, f32::NAN]).is_err());
    assert!(encoder.encode(&[f32::INFINITY, 0.0]).is_err());
    // None of it was taken in.
    assert!(encoder.finish().unwrap().is_empty());
    assert!(encoder.encode(&[0.0; 2]).is_err());
}

/// A folder with `in.wav`, half a second of two channels, that goes away again.
struct Folder(PathBuf);

/// Samples per channel in it.
const LENGTH: usize = 22_050;

impl Folder {
    fn new(name: &str) -> Self {
        let folder = Folder(std::env::temp_dir().join(format!("vorbis-encode-{name}-{}", std::process::id())));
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

    /// The samples of a file as the programme decodes it.
    fn sound_of(&self, name: &str) -> Vec<f32> {
        self.run(&format!("-i {name} -f f32le back"));
        self.read("back").as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The pages of an Ogg file: where each ends in samples, its flags and what is
/// in it.
fn pages(mut file: &[u8]) -> Vec<(i64, u8, Vec<u8>)> {
    let mut pages = Vec::new();
    while !file.is_empty() {
        assert_eq!(file[..4], *b"OggS");
        let sizes = &file[27..27 + usize::from(file[26])];
        let (start, size) = (27 + sizes.len(), sizes.iter().map(|&n| usize::from(n)).sum::<usize>());
        pages.push((i64::from_le_bytes(file[6..14].try_into().unwrap()), file[5], file[start..start + size].to_vec()));
        file = &file[start + size..];
    }
    pages
}

#[test]
fn every_container_gives_the_sound_back() {
    let folder = Folder::new("containers");
    let sound = folder.sound();
    let mut first: Option<Vec<f32>> = None;
    for name in ["out.ogg", "out.webm", "out.mkv"] {
        folder.run(&format!("-i in.wav -c:a libvorbis -q:a 5 {name}"));
        let back = folder.sound_of(name);
        assert_eq!(back.len(), sound.len(), "{name}");
        let ratio = snr(&sound, &back);
        assert!(ratio > 14.0, "{name}: {ratio:.1} dB");
        assert!(*first.get_or_insert(back.clone()) == back, "{name} has other sound");
    }
    folder.run("-i out.webm -c copy copy.ogg");
    assert!(folder.sound_of("copy.ogg") == first.unwrap());
}

/// The last page of a file ends with the last sample, and the first packet,
/// which finishes no sound, has a page to itself. So even ffmpeg, which counts
/// wrong if all sound is on one page, finds the exact length.
#[test]
fn pages_of_ogg_files_end_where_their_sound_does() {
    let folder = Folder::new("pages");
    for count in [1, 700, 3_000, LENGTH] {
        folder.write("raw", &folder.sound()[..2 * count]);
        folder.run("-f f32le -ar 44100 -ac 2 -i raw -c:a vorbis out.ogg");
        let pages = pages(&folder.read("out.ogg"));
        assert!(pages.len() >= 4);
        assert_eq!((pages[0].0, pages[0].1, pages[0].2.len()), (0, 2, 30));
        assert_eq!((pages[2].0, pages[2].1), (0, 0));
        assert!(pages[2..].windows(2).all(|pair| pair[0].0 < pair[1].0 && pair[0].1 == 0));
        assert_eq!((pages[pages.len() - 1].0, pages[pages.len() - 1].1), (count as i64, 4));
        assert_eq!(folder.sound_of("out.ogg").len(), 2 * count);
    }
}

#[test]
fn options_go_into_the_stream() {
    let folder = Folder::new("options");
    let file = |args: &str| {
        folder.run(&format!("{args} out.ogg"));
        folder.read("out.ogg")
    };
    // The first header behind 28 bytes of the first page: channels, sample rate
    // and the usual bit rate.
    let header = |file: &[u8]| {
        let number = |at: usize| u32::from_le_bytes(file[28 + at..][..4].try_into().unwrap());
        (file[28 + 11], number(12), number(20))
    };
    let usual = file("-i in.wav -c:a vorbis");
    assert_eq!(header(&usual), (2, 44_100, 0));
    assert!(usual == file("-i in.wav -c:a vorbis -q:a 3"));
    let (small, large) = (file("-i in.wav -c:a vorbis -q:a -1"), file("-i in.wav -c:a vorbis -q:a 10"));
    assert!(small.len() < usual.len() && usual.len() < large.len());
    assert_eq!(header(&file("-i in.wav -c:a vorbis -b:a 96k")), (2, 44_100, 96_000));
    assert_eq!(header(&file("-i in.wav -c:a vorbis -ar 16000 -ac 1")), (1, 16_000, 0));
    // What the encoder lacks becomes the nearest that it has.
    assert_eq!(header(&file("-f f32le -ar 6000 -ac 8 -i raw -c:a vorbis")), (8, 8_000, 0));
    for (args, words) in [
        ("-c:a vorbis -q:a 11 x.ogg", "`-q:a` needs a quality"),
        ("-c:a vorbis -b:a 2000k x.ogg", "16 to 1000 kbit/s"),
        ("-c:a vorbis -q:a 3 -b:a 96k x.ogg", "one of them"),
        ("-c:a vorbis -ar 6000 x.ogg", "the nearest is 8000 Hz"),
        ("-c:a vorbis x.opus", ".ogg or .oga"),
        ("-c:a vorbis x.mp4", "vorbis"),
        // The codecs whose qualities end sooner still say so.
        ("-c:a mp3 -q:a 10 x.mp3", "0 (best) to 9"),
        ("-c:a mp3 -q:a -1 x.mp3", "0 (best) to 9"),
        ("-c:a aac -q:a -1 x.m4a", "0 (smallest) to 1"),
    ] {
        let run = folder.command(&format!("-i in.wav {args}"), "");
        let message = String::from_utf8_lossy(&run.stderr).to_lowercase();
        assert!(!run.status.success() && message.contains(&words.to_lowercase()), "{args}: {message}");
    }
}

#[test]
fn both_versions_for_processors_give_the_same_bytes() {
    let folder = Folder::new("avx2");
    for (input, rate) in [
        ("-i in.wav", "-q:a -1"),
        ("-i in.wav", "-q:a 9.5"),
        ("-f f32le -ar 48000 -ac 6 -i raw", "-b:a 256k"),
        ("-f f32le -ar 16000 -ac 1 -i raw", "-q:a 4"),
    ] {
        let args = format!("{input} -c:a vorbis {rate} out.ogg");
        folder.run(&args);
        let usual = folder.read("out.ogg");
        assert!(folder.command(&args, "off").status.success());
        assert!(folder.read("out.ogg") == usual, "{args}");
    }
}
