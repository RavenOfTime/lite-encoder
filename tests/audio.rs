//! Sound between a decoder and an encoder: resampling, mixing speaker
//! layouts, sample formats, and cutting into blocks.

use std::f64::consts::{FRAC_1_SQRT_2, TAU};
use std::time::Duration;

use lite_encoder::audio::format::{
    self, ByteOrder, Dither, Quantizer, SampleFormat, SampleWriter,
};
use lite_encoder::audio::{
    frames_to_time, AudioBuffer, ChannelLayout, Chunker, Jump, Mixer, Resampler, MAX_CHANNELS,
    MAX_RATE, MIN_RATE,
};
use lite_encoder::codec::aac;
use lite_encoder::codec::flac::PcmBlock;
use lite_encoder::demux::wav::{FloatBlock, WavBlock};
use lite_encoder::Error;

/// A random number generator (xorshift), so that tests always see the same
/// numbers.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A sample between -1 and 1.
    fn sample(&mut self) -> f32 {
        (self.next() as i32 as f64 / 2_147_483_648.0) as f32
    }
}

fn noise(count: usize) -> Vec<f32> {
    let mut random = Random(0x1234_5678_9abc_def1);
    (0..count).map(|_| random.sample()).collect()
}

fn bits(samples: &[f32]) -> Vec<u32> {
    samples.iter().map(|s| s.to_bits()).collect()
}

fn refused<T>(result: Result<T, Error>) {
    assert!(matches!(result, Err(Error::Spec(_))));
}

// ---- Resampling ----

/// Resample `input` in blocks of `block` samples, counting all channels.
fn resample(input: &[f32], channels: u16, from: u32, to: u32, block: usize) -> Vec<f32> {
    let mut resampler = Resampler::new(channels, from, to).unwrap();
    let mut output = Vec::new();
    for block in input.chunks(block) {
        resampler.process(block, &mut output);
    }
    resampler.flush(&mut output);
    output
}

fn tone(frequency: f64, rate: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|n| (0.5 * (TAU * frequency / f64::from(rate) * n as f64).sin()) as f32)
        .collect()
}

/// A tone found in sound.
struct Tone {
    amplitude: f64,
    /// How late it is, in samples.
    delay: f64,
    /// How far everything else is below it, in dB.
    distance: f64,
}

/// Find the tone of `frequency` in `samples`, of which the first has the
/// number `first`: the sine wave with the least squared error.
fn find_tone(samples: &[f32], first: usize, frequency: f64, rate: u32) -> Tone {
    let step = TAU * frequency / f64::from(rate);
    let waves = |n: usize| (step * (first + n) as f64).sin_cos();
    let (mut ss, mut sc, mut cc, mut xs, mut xc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (n, &x) in samples.iter().enumerate() {
        let ((s, c), x) = (waves(n), f64::from(x));
        ss += s * s;
        sc += s * c;
        cc += c * c;
        xs += x * s;
        xc += x * c;
    }
    let determinant = ss * cc - sc * sc;
    let sine = (xs * cc - xc * sc) / determinant;
    let cosine = (xc * ss - xs * sc) / determinant;
    let rest: f64 = samples
        .iter()
        .enumerate()
        .map(|(n, &x)| {
            let (s, c) = waves(n);
            (f64::from(x) - sine * s - cosine * c).powi(2)
        })
        .sum();
    let amplitude = sine.hypot(cosine);
    Tone {
        amplitude,
        delay: -cosine.atan2(sine) / step,
        distance: decibels(amplitude * FRAC_1_SQRT_2 / (rest / samples.len() as f64).sqrt()),
    }
}

fn decibels(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

fn level(samples: &[f32]) -> f64 {
    let sum: f64 = samples.iter().map(|&s| f64::from(s).powi(2)).sum();
    (sum / samples.len() as f64).sqrt()
}

/// The samples far enough from both ends not to hear the silence there.
fn middle(samples: &[f32]) -> (usize, &[f32]) {
    let first = samples.len() / 4;
    (first, &samples[first..samples.len() - first])
}

/// Rate pairs with a table row for each phase, with rows in between, going
/// up and going down.
const PAIRS: [(u32, u32); 6] = [
    (44_100, 48_000),
    (48_000, 44_100),
    (44_100, 47_999),
    (48_000, 44_101),
    (8_000, 48_000),
    (48_000, 11_025),
];

#[test]
fn an_impulse_lands_at_its_time() {
    for (from, to) in PAIRS {
        let ratio = f64::from(to) / f64::from(from);
        for position in 700..707 {
            let mut input = vec![0f32; 1400];
            input[position] = 1.0;
            let output = resample(&input, 1, from, to, 480);
            // The impulse comes out as the filter's curve, which is the same
            // to both sides of its middle.
            let sum: f64 = output.iter().map(|&y| f64::from(y)).sum();
            let centre = output
                .iter()
                .enumerate()
                .map(|(n, &y)| n as f64 * f64::from(y))
                .sum::<f64>()
                / sum;
            let expected = position as f64 * ratio;
            assert!(
                (centre - expected).abs() < 1e-3,
                "{from} to {to}: {centre} instead of {expected}"
            );
        }
        // One on the very first sample comes out loudest there too.
        let mut input = vec![0f32; 1400];
        input[0] = 1.0;
        let output = resample(&input, 1, from, to, 480);
        assert!(output[1..].iter().all(|y| y.abs() < output[0]), "{from} to {to}");
    }
}

#[test]
fn a_tone_passes_unchanged() {
    for (from, to) in PAIRS {
        let nyquist = f64::from(from.min(to)) / 2.0;
        for frequency in [1000.0, 0.9 * nyquist] {
            let input = tone(frequency, from, from as usize / 5);
            let output = resample(&input, 1, from, to, 480);
            let (first, output) = middle(&output);
            let tone = find_tone(output, first, frequency, to);
            let gain = decibels(tone.amplitude / 0.5);
            let what = format!("{from} to {to}, {frequency} Hz");
            assert!(gain.abs() < 0.01, "{what}: gain {gain} dB");
            assert!(tone.distance > 120.0, "{what}: noise at -{} dB", tone.distance);
            assert!(tone.delay.abs() < 1e-3, "{what}: late by {}", tone.delay);
        }
    }
}

#[test]
fn what_the_lower_rate_cannot_hold_is_removed() {
    for (from, to, frequency) in [
        (48_000, 44_100, 22_100.0),
        (48_000, 44_100, 23_500.0),
        (96_000, 44_100, 25_000.0),
        (96_000, 44_100, 47_000.0),
        (48_000, 44_101, 22_100.0),
        (48_000, 8_000, 4_010.0),
        (48_000, 8_000, 12_000.0),
    ] {
        let output = resample(&tone(frequency, from, from as usize / 5), 1, from, to, 480);
        let distance = decibels(0.5 * FRAC_1_SQRT_2 / level(middle(&output).1));
        assert!(distance > 120.0, "{from} to {to}, {frequency} Hz: only -{distance} dB");
    }
}

#[test]
fn a_constant_stays_constant() {
    for (from, to) in PAIRS {
        let output = resample(&vec![0.25; from as usize / 10], 1, from, to, 480);
        for &y in middle(&output).1 {
            assert!((y - 0.25).abs() < 1e-6, "{from} to {to}: {y}");
        }
    }
}

#[test]
fn channels_stay_apart() {
    let frequencies = [500.0, 1000.0, 3000.0];
    let tones = frequencies.map(|f| tone(f, 44_100, 8820));
    let input: Vec<f32> = (0..8820).flat_map(|n| [0, 1, 2].map(|c| tones[c][n])).collect();
    let output = resample(&input, 3, 44_100, 48_000, 480);
    for (channel, frequency) in frequencies.into_iter().enumerate() {
        let samples: Vec<f32> = output.iter().skip(channel).step_by(3).copied().collect();
        let (first, samples) = middle(&samples);
        let tone = find_tone(samples, first, frequency, 48_000);
        assert!(tone.distance > 120.0 && (tone.amplitude - 0.5).abs() < 1e-3);
    }
}

#[test]
fn blocks_make_no_difference() {
    // In mono, this fills the resampler's memory three times.
    let input = noise(4000);
    for (from, to) in PAIRS.into_iter().chain([(48_000, 48_000)]) {
        for channels in [1, 2, 3] {
            let whole = bits(&resample(&input, channels, from, to, input.len()));
            for block in [1, 7, 480] {
                let output = resample(&input, channels, from, to, block);
                assert!(bits(&output) == whole, "{from} to {to}, blocks of {block}");
            }
        }
    }
}

#[test]
fn silence_in_front_only_moves_the_output() {
    // The same sound after a whole number of the ratio's periods comes out
    // the same, down to the last bit. The resampler's memory then moves up at
    // other places in the sound, which must not lose even the oldest sample,
    // too quiet to hear.
    for (from, to, period, moved) in [
        (44_100, 48_000, 147, 160),
        (48_000, 44_100, 160, 147),
        (48_000, 8_000, 6, 1),
    ] {
        let sound = noise(40_000);
        let mut later = vec![0f32; 3 * period];
        later.extend_from_slice(&sound);
        let (sound, later) = [sound, later].map(|s| bits(&resample(&s, 1, from, to, 480))).into();
        assert!(later[3 * moved..] == sound, "{from} to {to}");
    }
}

#[test]
fn the_length_is_exact() {
    let mut random = Random(99);
    for (from, to) in PAIRS {
        let sizes = (0..20).map(|_| (random.next() % 1000) as usize);
        for frames in sizes.chain([0, 1, 2]) {
            let output = resample(&vec![0.5; 2 * frames], 2, from, to, 480);
            let expected = (frames as u64 * u64::from(to)).div_ceil(u64::from(from));
            assert_eq!(output.len() as u64, 2 * expected, "{frames} from {from} to {to}");
        }
    }
}

#[test]
fn ten_minutes_do_not_drift() {
    // The ratio of 44100 to 48000 at rates a debug build gets through
    // quickly, and a ratio without a table row for each phase.
    for (from, to, seconds) in [(2_352, 2_560, 600), (2_352, 2_353, 20)] {
        let mut resampler = Resampler::new(1, from, to).unwrap();
        let step = TAU * 1000.0 / f64::from(from);
        // The output of the last second.
        let (mut last, mut count) = (Vec::new(), 0);
        for start in 0..seconds {
            let input: Vec<f32> = (0..from)
                .map(|n| {
                    let n = u64::from(start) * u64::from(from) + u64::from(n);
                    (0.5 * (step * n as f64).sin()) as f32
                })
                .collect();
            last.clear();
            resampler.process(&input, &mut last);
            count += last.len();
        }
        let tone = find_tone(&last, count - last.len(), 1000.0, to);
        assert!(tone.delay.abs() < 1e-4, "{from} to {to}: late by {} samples", tone.delay);
        assert!(tone.distance > 120.0, "{from} to {to}: noise at -{} dB", tone.distance);
        let mut rest = Vec::new();
        resampler.flush(&mut rest);
        assert_eq!(count + rest.len(), (seconds * to) as usize);
    }
}

#[test]
fn equal_rates_copy() {
    let input = noise(1001);
    for rate in [MIN_RATE, 44_100, MAX_RATE] {
        assert_eq!(bits(&resample(&input, 1, rate, rate, 7)), bits(&input));
        // The last sample has no partner in the other channel.
        assert_eq!(bits(&resample(&input, 2, rate, rate, 7)), bits(&input[..1000]));
    }
}

#[test]
fn a_flushed_resampler_starts_again() {
    let input = noise(3000);
    let mut resampler = Resampler::new(2, 44_100, 48_000).unwrap();
    let (mut first, mut second) = (Vec::new(), Vec::new());
    // Ending in the middle of a frame must not shift the channels after it.
    resampler.process(&input[..2999], &mut first);
    resampler.flush(&mut first);
    resampler.process(&input, &mut second);
    resampler.flush(&mut second);
    assert_eq!(bits(&second), bits(&resample(&input, 2, 44_100, 48_000, 3000)));
}

#[test]
fn resampling_refuses_what_it_cannot_do() {
    refused(Resampler::new(0, 44_100, 48_000));
    refused(Resampler::new(MAX_CHANNELS + 1, 44_100, 48_000));
    for bad in [0, MIN_RATE - 1, MAX_RATE + 1, u32::MAX] {
        refused(Resampler::new(2, bad, 48_000));
        refused(Resampler::new(2, 48_000, bad));
        refused(Resampler::new(2, bad, bad));
    }
}

#[test]
fn extreme_rates_and_samples_do_no_harm() {
    let mut input = noise(5000);
    for (n, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, 1e-45]
        .into_iter()
        .enumerate()
    {
        input[1000 + 3 * n] = bad;
    }
    for (from, to) in [
        (MIN_RATE, MAX_RATE),
        (MAX_RATE, MIN_RATE),
        (MIN_RATE, MAX_RATE - 1),
        (MAX_RATE - 1, MIN_RATE),
        (MAX_RATE - 1, MAX_RATE),
        (MIN_RATE + 1, MIN_RATE),
    ] {
        // Going far up makes a lot of output from a few samples.
        let input = if to > from { &input[990..1100] } else { &input };
        let output = resample(input, 1, from, to, 999);
        let expected = (input.len() as u64 * u64::from(to)).div_ceil(u64::from(from));
        assert_eq!(output.len() as u64, expected, "{from} to {to}");
    }
}

// ---- Mixing ----

/// The default matrices before scaling, from each layout to every layout in
/// the order of `ChannelLayout::ALL`: a group for each output channel, with
/// a letter for each input channel. `1` is a gain of 1, `h` one of 0.7071
/// (half the power), `q` one of 0.5, and `.` none.
///
/// These were measured from ffmpeg 8.1 with one impulse per input channel
/// (`-af aresample=ochl=...`), but for the two groups of lines marked below.
const MATRICES: [(&str, [&str; 12]); 12] = [
    (
        "mono",
        [
            "1",
            // Not as ffmpeg: it plays mono at 0.7071 from left and right.
            "1 1",
            "1 1 .",
            ". . 1",
            ". . 1 .",
            // Likewise.
            "1 1 . .",
            ". . 1 . .",
            ". . 1 . . .",
            ". . 1 . . .",
            ". . 1 . . . .",
            ". . 1 . . . . .",
            ". . 1 . . . . .",
        ],
    ),
    (
        "stereo",
        [
            "hh",
            "1. .1",
            "1. .1 ..",
            "1. .1 ..",
            "1. .1 .. ..",
            "1. .1 .. ..",
            "1. .1 .. .. ..",
            "1. .1 .. .. .. ..",
            "1. .1 .. .. .. ..",
            "1. .1 .. .. .. .. ..",
            "1. .1 .. .. .. .. .. ..",
            "1. .1 .. .. .. .. .. ..",
        ],
    ),
    (
        "2.1",
        [
            "hh.",
            "1.. .1.",
            "1.. .1. ..1",
            "1.. .1. ...",
            "1.. .1. ... ...",
            "1.. .1. ... ...",
            "1.. .1. ... ... ...",
            "1.. .1. ... ..1 ... ...",
            "1.. .1. ... ..1 ... ...",
            "1.. .1. ... ..1 ... ... ...",
            "1.. .1. ... ..1 ... ... ... ...",
            "1.. .1. ... ..1 ... ... ... ...",
        ],
    ),
    (
        "3.0",
        [
            "hh1",
            "1.h .1h",
            "1.h .1h ...",
            "1.. .1. ..1",
            "1.. .1. ..1 ...",
            "1.h .1h ... ...",
            "1.. .1. ..1 ... ...",
            "1.. .1. ..1 ... ... ...",
            "1.. .1. ..1 ... ... ...",
            "1.. .1. ..1 ... ... ... ...",
            "1.. .1. ..1 ... ... ... ... ...",
            "1.. .1. ..1 ... ... ... ... ...",
        ],
    ),
    (
        "4.0",
        [
            "hh1q",
            "1.hq .1hq",
            "1.hq .1hq ....",
            "1..q .1.q ..1.",
            "1... .1.. ..1. ...1",
            "1.h. .1h. ...h ...h",
            "1... .1.. ..1. ...h ...h",
            "1... .1.. ..1. .... ...h ...h",
            "1... .1.. ..1. .... ...h ...h",
            "1... .1.. ..1. .... ...1 .... ....",
            "1... .1.. ..1. .... ...h ...h .... ....",
            "1... .1.. ..1. .... ...h ...h .... ....",
        ],
    ),
    (
        "quad",
        [
            "hhqq",
            "1.h. .1.h",
            "1.h. .1.h ....",
            "1.h. .1.h ....",
            "1... .1.. .... ..hh",
            "1... .1.. ..1. ...1",
            "1... .1.. .... ..1. ...1",
            "1... .1.. .... .... ..1. ...1",
            "1... .1.. .... .... ..1. ...1",
            // Not as ffmpeg: it puts both back channels in the back centre,
            // and leaves the side speakers of 6.1 silent.
            "1... .1.. .... .... .... ..1. ...1",
            "1... .1.. .... .... ..1. ...1 .... ....",
            "1... .1.. .... .... ..1. ...1 .... ....",
        ],
    ),
    (
        "5.0",
        [
            "hh1qq",
            "1.hh. .1h.h",
            "1.hh. .1h.h .....",
            "1..h. .1..h ..1..",
            "1.... .1... ..1.. ...hh",
            "1.h.. .1h.. ...1. ....1",
            "1.... .1... ..1.. ...1. ....1",
            "1.... .1... ..1.. ..... ...1. ....1",
            "1.... .1... ..1.. ..... ...1. ....1",
            // Likewise.
            "1.... .1... ..1.. ..... ..... ...1. ....1",
            "1.... .1... ..1.. ..... ...1. ....1 ..... .....",
            "1.... .1... ..1.. ..... ...1. ....1 ..... .....",
        ],
    ),
    (
        "5.1",
        [
            "hh1.qq",
            "1.h.h. .1h..h",
            "1.h.h. .1h..h ...1..",
            "1...h. .1...h ..1...",
            "1..... .1.... ..1... ....hh",
            "1.h... .1h... ....1. .....1",
            "1..... .1.... ..1... ....1. .....1",
            "1..... .1.... ..1... ...1.. ....1. .....1",
            "1..... .1.... ..1... ...1.. ....1. .....1",
            // Likewise.
            "1..... .1.... ..1... ...1.. ...... ....1. .....1",
            "1..... .1.... ..1... ...1.. ....1. .....1 ...... ......",
            "1..... .1.... ..1... ...1.. ....1. .....1 ...... ......",
        ],
    ),
    (
        "5.1(side)",
        [
            "hh1.qq",
            "1.h.h. .1h..h",
            "1.h.h. .1h..h ...1..",
            "1...h. .1...h ..1...",
            "1..... .1.... ..1... ....hh",
            "1.h... .1h... ....1. .....1",
            "1..... .1.... ..1... ....1. .....1",
            "1..... .1.... ..1... ...1.. ....1. .....1",
            "1..... .1.... ..1... ...1.. ....1. .....1",
            "1..... .1.... ..1... ...1.. ...... ....1. .....1",
            "1..... .1.... ..1... ...1.. ...... ...... ....1. .....1",
            "1..... .1.... ..1... ...1.. ....1. .....1 ...... ......",
        ],
    ),
    (
        "6.1",
        [
            "hh1.qqq",
            "1.h.qh. .1h.q.h",
            "1.h.qh. .1h.q.h ...1...",
            "1...qh. .1..q.h ..1....",
            "1...... .1..... ..1.... ....1hh",
            "1.h.... .1h.... ....h1. ....h.1",
            "1...... .1..... ..1.... ....h1. ....h.1",
            "1...... .1..... ..1.... ...1... ....h1. ....h.1",
            "1...... .1..... ..1.... ...1... ....h1. ....h.1",
            "1...... .1..... ..1.... ...1... ....1.. .....1. ......1",
            "1...... .1..... ..1.... ...1... ....h.. ....h.. .....1. ......1",
            "1...... .1..... ..1.... ...1... ....h1. ....h.1 ....... .......",
        ],
    ),
    (
        "7.1",
        [
            "hh1.qqqq",
            "1.h.h.h. .1h..h.h",
            "1.h.h.h. .1h..h.h ...1....",
            "1...h.h. .1...h.h ..1.....",
            "1....... .1...... ..1..... ....hhhh",
            "1.h..... .1h..... ....1.h. .....1.h",
            "1....... .1...... ..1..... ....1.h. .....1.h",
            "1....... .1...... ..1..... ...1.... ....1.h. .....1.h",
            "1....... .1...... ..1..... ...1.... ....h.1. .....h.1",
            "1....... .1...... ..1..... ...1.... ....hh.. ......1. .......1",
            "1....... .1...... ..1..... ...1.... ....1... .....1.. ......1. .......1",
            "1....... .1...... ..1..... ...1.... ....1.h. .....1.h ........ ........",
        ],
    ),
    (
        "7.1(wide)",
        [
            "hh1.qqhh",
            "1.h.h.1. .1h..h.1",
            "1.h.h.1. .1h..h.1 ...1....",
            "1...h.1. .1...h.1 ..1.....",
            "1.....1. .1.....1 ..1..... ....hh..",
            "1.h...1. .1h....1 ....1... .....1..",
            "1.....1. .1.....1 ..1..... ....1... .....1..",
            "1.....1. .1.....1 ..1..... ...1.... ....1... .....1..",
            "1.....1. .1.....1 ..1..... ...1.... ....1... .....1..",
            // Likewise.
            "1.....1. .1.....1 ..1..... ...1.... ........ ....1... .....1..",
            "1.....1. .1.....1 ..1..... ...1.... ....1... .....1.. ........ ........",
            "1....... .1...... ..1..... ...1.... ....1... .....1.. ......1. .......1",
        ],
    ),
];

#[test]
fn every_default_matrix() {
    for ((from, rows), layout) in MATRICES.iter().zip(ChannelLayout::ALL) {
        assert_eq!(*from, layout.name());
        for (row, to) in rows.iter().zip(ChannelLayout::ALL) {
            let gains: Vec<Vec<f64>> = row
                .split(' ')
                .map(|group| {
                    group
                        .chars()
                        .map(|letter| match letter {
                            '1' => 1.0,
                            'h' => FRAC_1_SQRT_2,
                            'q' => 0.5,
                            '.' => 0.0,
                            _ => panic!("{letter}"),
                        })
                        .collect()
                })
                .collect();
            let loudest = gains.iter().map(|r| r.iter().sum()).fold(1.0, f64::max);
            let mixer = Mixer::new(layout, to);
            let what = format!("{from} to {}: {:?}", to.name(), mixer.matrix());
            assert_eq!(gains.len(), to.channels(), "{what}");
            assert_eq!(mixer.matrix().len(), gains.len(), "{what}");
            for (got, expected) in mixer.matrix().iter().zip(&gains) {
                assert_eq!(got.len(), expected.len(), "{what}");
                for (got, expected) in got.iter().zip(expected) {
                    assert!((got - expected / loudest).abs() < 1e-12, "{what}");
                }
            }
        }
    }
}

#[test]
fn familiar_mixes() {
    let mix = |from, to, input: &[f32]| {
        let mut output = Vec::new();
        Mixer::new(from, to).process(input, &mut output).unwrap();
        output
    };
    use ChannelLayout::{Mono, Stereo, Surround51};
    assert_eq!(mix(Mono, Stereo, &[0.25, -1.0]), [0.25, 0.25, -1.0, -1.0]);
    assert_eq!(mix(Stereo, Mono, &[0.25, 0.75, 1.0, -1.0]), [0.5, 0.0]);
    // Only the low frequency channel has sound: nothing is left of it.
    assert_eq!(mix(Surround51, Stereo, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), [0.0, 0.0]);
    // The centre is as loud on the left as on the right, and 3 dB below
    // the left channel's own sound.
    let centre = mix(Surround51, Stereo, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    let left = mix(Surround51, Stereo, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(centre[0], centre[1]);
    assert!((f64::from(centre[0] / left[0]) - FRAC_1_SQRT_2).abs() < 1e-6);
    let noise = noise(600);
    for layout in ChannelLayout::ALL {
        let input = &noise[..600 / layout.channels() * layout.channels()];
        assert_eq!(mix(layout, layout, input), input);
    }
}

#[test]
fn full_scale_never_clips() {
    for from in ChannelLayout::ALL {
        for to in ChannelLayout::ALL {
            let mixer = Mixer::new(from, to);
            let (mut loud, mut output) = (Vec::new(), Vec::new());
            // Every combination of signs at full scale.
            for signs in 0..1u32 << from.channels() {
                loud.extend((0..from.channels()).map(|c| 1.0 - 2.0 * (signs >> c & 1) as f32));
            }
            mixer.process(&loud, &mut output).unwrap();
            let peak = output.iter().fold(0f32, |peak, s| peak.max(s.abs()));
            assert!(peak <= 1.0, "{} to {}: {peak}", from.name(), to.name());
            // And no lower than needed.
            assert!(peak > 0.999_999, "{} to {}: {peak}", from.name(), to.name());
        }
    }
}

#[test]
fn a_callers_own_matrix() {
    use ChannelLayout::{Mono, Stereo};
    let mixer = Mixer::with_matrix(Stereo, Mono, vec![vec![2.0, -1.0]]).unwrap();
    let mut output = vec![9.0];
    mixer.process(&[1.0, 0.5, 0.25, 1.0], &mut output).unwrap();
    // Used as given, even where that clips, and added to what is there.
    assert_eq!(output, [9.0, 1.5, -0.5]);
    refused(mixer.process(&[1.0, 0.5, 0.25], &mut output));
    assert_eq!(output.len(), 3);
    refused(Mixer::with_matrix(Stereo, Mono, vec![]));
    refused(Mixer::with_matrix(Stereo, Mono, vec![vec![1.0]]));
    refused(Mixer::with_matrix(Stereo, Mono, vec![vec![1.0, 1.0]; 2]));
    refused(Mixer::with_matrix(Stereo, Mono, vec![vec![1.0, f64::NAN]]));
    refused(Mixer::with_matrix(Stereo, Mono, vec![vec![1.0, f64::INFINITY]]));
}

// ---- Buffers and layouts ----

#[test]
fn layouts_have_names_masks_and_counts() {
    // WAVE_FORMAT_EXTENSIBLE speaker masks.
    let masks = [0x4, 0x3, 0xb, 0x7, 0x107, 0x33, 0x37, 0x3f, 0x60f, 0x70f, 0x63f, 0xff];
    for (layout, mask) in ChannelLayout::ALL.into_iter().zip(masks) {
        assert_eq!(layout.mask(), mask, "{}", layout.name());
        assert_eq!(ChannelLayout::from_mask(mask), Some(layout));
        assert_eq!(ChannelLayout::from_name(layout.name()), Some(layout));
        assert_eq!(layout.channels(), mask.count_ones() as usize);
        // The order is that of the mask's bits.
        assert!(layout.speakers().windows(2).all(|s| (s[0] as u32) < s[1] as u32));
    }
    assert_eq!(ChannelLayout::from_mask(0), None);
    assert_eq!(ChannelLayout::from_name("9.1"), None);
    for channels in 1..=8 {
        let layout = ChannelLayout::for_channels(channels).unwrap();
        assert_eq!(layout.channels(), usize::from(channels));
    }
    assert_eq!(ChannelLayout::for_channels(0), None);
    assert_eq!(ChannelLayout::for_channels(9), None);
}

#[test]
fn buffers_from_every_decoder() {
    let pcm = |samples: &[i32], channels, bits_per_sample| PcmBlock {
        samples: samples.to_vec(),
        channels,
        sample_rate: 44_100,
        bits_per_sample,
    };
    let block = pcm(&[-32768, 32767, 0, 16384], 2, 16);
    let buffer = AudioBuffer::try_from(&block).unwrap();
    assert_eq!(buffer.samples, [-1.0, 32767.0 / 32768.0, 0.0, 0.5]);
    assert_eq!((buffer.layout, buffer.sample_rate), (ChannelLayout::Stereo, 44_100));
    assert_eq!((buffer.pts, buffer.frames()), (Duration::ZERO, 2));
    assert_eq!(buffer.to_pcm(&mut Quantizer::new(16, Dither::None).unwrap()), block);
    assert_eq!(AudioBuffer::try_from(&WavBlock::Int(block)).unwrap(), buffer);
    let buffer = AudioBuffer::try_from(&pcm(&[-128, 64], 1, 8)).unwrap();
    assert_eq!(buffer.samples, [-1.0, 0.5]);
    let buffer = AudioBuffer::try_from(&pcm(&[i32::MIN, 1 << 30], 1, 32)).unwrap();
    assert_eq!(buffer.samples, [-1.0, 0.5]);
    // FLAC's four channels are quad, and AAC's 4.0.
    let buffer = AudioBuffer::try_from(&pcm(&[0; 4], 4, 24)).unwrap();
    assert_eq!(buffer.layout, ChannelLayout::Quad);
    for (channels, bits) in [(0, 16), (9, 16), (2, 0), (2, 33)] {
        refused(AudioBuffer::try_from(&pcm(&[0; 18], channels, bits)));
    }

    let float = |channels| FloatBlock {
        samples: vec![0.1, -2.0],
        channels,
        sample_rate: 48_000,
        bits_per_sample: 64,
    };
    let buffer = AudioBuffer::try_from(&float(1)).unwrap();
    assert_eq!(buffer.samples, [0.1, -2.0]);
    assert_eq!(AudioBuffer::try_from(&WavBlock::Float(float(1))).unwrap(), buffer);
    refused(AudioBuffer::try_from(&float(100)));

    let aac = |channels| aac::AudioBlock {
        samples: vec![0.5; 1024 * usize::from(channels)],
        channels,
        sample_rate: 48_000,
    };
    for (channels, layout) in [
        (1, ChannelLayout::Mono),
        (2, ChannelLayout::Stereo),
        (3, ChannelLayout::Surround30),
        (4, ChannelLayout::Surround40),
        (5, ChannelLayout::Surround50),
        (6, ChannelLayout::Surround51),
        (8, ChannelLayout::Surround71),
    ] {
        let start = Duration::from_millis(500);
        let buffer = AudioBuffer::try_from(aac(channels)).unwrap().at(start);
        assert_eq!((buffer.layout, buffer.frames(), buffer.pts), (layout, 1024, start));
        assert_eq!(buffer.duration(), Duration::from_nanos(21_333_333));
    }
    refused(AudioBuffer::try_from(aac(7)));

    let planes = [vec![1.0, 2.0], vec![3.0, 4.0]];
    let from_planes = |planes: &[Vec<f32>], layout| {
        AudioBuffer::from_planes(planes, layout, 32_000, Duration::MAX)
    };
    let buffer = from_planes(&planes, ChannelLayout::Stereo).unwrap();
    assert_eq!(buffer.samples, [1.0, 3.0, 2.0, 4.0]);
    refused(from_planes(&planes, ChannelLayout::Mono));
    refused(from_planes(&[vec![1.0], vec![]], ChannelLayout::Stereo));
}

// ---- Sample formats ----

fn write(format: SampleFormat, order: ByteOrder, samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::new();
    SampleWriter::new(format, order, Dither::None).write(samples, &mut bytes);
    bytes
}

fn read(format: SampleFormat, order: ByteOrder, bytes: &[u8]) -> Vec<f32> {
    let mut samples = Vec::new();
    format::read(bytes, format, order, &mut samples).unwrap();
    samples
}

#[test]
fn every_formats_extremes() {
    use SampleFormat::{F32, F64, S16, S24, S32, U8};
    const STEP: f32 = 1.0 / 8_388_608.0;
    let cases: [(SampleFormat, f32, &[u8]); 21] = [
        (U8, -1.0, &[0]),
        (U8, 0.0, &[128]),
        (U8, 126.0 / 128.0, &[0xfe]),
        (U8, 127.0 / 128.0, &[0xff]),
        (S16, -1.0, &[0x00, 0x80]),
        (S16, 0.0, &[0, 0]),
        (S16, 32767.0 / 32768.0, &[0xff, 0x7f]),
        (S16, -1.0 / 32768.0, &[0xff, 0xff]),
        (S16, 0x1234 as f32 / 32768.0, &[0x34, 0x12]),
        (S24, -1.0, &[0x00, 0x00, 0x80]),
        (S24, 1.0 - STEP, &[0xff, 0xff, 0x7f]),
        (S24, -STEP, &[0xff, 0xff, 0xff]),
        (S24, 0x12_3456 as f32 * STEP, &[0x56, 0x34, 0x12]),
        (S32, -1.0, &[0, 0, 0, 0x80]),
        (S32, 0.5, &[0, 0, 0, 0x40]),
        (S32, -STEP, &[0x00, 0xff, 0xff, 0xff]),
        (F32, 1.0, &[0, 0, 0x80, 0x3f]),
        (F32, -2.5, &[0, 0, 0x20, 0xc0]),
        (F32, f32::MAX, &[0xff, 0xff, 0x7f, 0x7f]),
        (F64, 1.0, &[0, 0, 0, 0, 0, 0, 0xf0, 0x3f]),
        (F64, -2.5, &[0, 0, 0, 0, 0, 0, 0x04, 0xc0]),
    ];
    for (format, sample, bytes) in cases {
        let swapped: Vec<u8> = bytes.iter().rev().copied().collect();
        let what = format!("{format:?} {sample}");
        assert_eq!(write(format, ByteOrder::Little, &[sample]), bytes, "{what}");
        assert_eq!(write(format, ByteOrder::Big, &[sample]), swapped, "{what}");
        assert_eq!(read(format, ByteOrder::Little, bytes), [sample], "{what}");
        assert_eq!(read(format, ByteOrder::Big, &swapped), [sample], "{what}");
    }
    // Too loud for the format: clipped.
    let loud = [1.0, 1.5, f32::MAX, f32::INFINITY, -1.5, f32::MIN, f32::NEG_INFINITY];
    for (format, bits) in [(U8, 8), (S16, 16), (S24, 24), (S32, 32)] {
        let mut quantizer = Quantizer::new(bits, Dither::None).unwrap();
        let (low, high) = (i32::MIN >> (32 - bits), i32::MAX >> (32 - bits));
        assert_eq!(
            loud.map(|s| quantizer.quantize(s)),
            [high, high, high, high, low, low, low],
            "{bits} bits"
        );
        let ends = write(format, ByteOrder::Little, &[2.0, -2.0]);
        let samples = read(format, ByteOrder::Little, &ends);
        assert_eq!(samples[0], (f64::from(high) / -f64::from(low)) as f32);
        assert_eq!(samples[1], -1.0);
    }
    // The highest 32-bit value and a 64-bit value need rounding to f32.
    assert_eq!(read(S32, ByteOrder::Little, &i32::MAX.to_le_bytes()), [1.0]);
    assert_eq!(read(F64, ByteOrder::Little, &0.1f64.to_le_bytes()), [0.1]);
}

#[test]
fn integers_survive_the_round_trip() {
    let shorts: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let mut random = Random(5);
    let threes: Vec<u8> = (0..30_000).map(|_| random.next() as u8).collect();
    let bytes: Vec<u8> = (0..=255).collect();
    for (format, bytes) in [
        (SampleFormat::U8, &bytes),
        (SampleFormat::S16, &shorts),
        (SampleFormat::S24, &threes),
    ] {
        for order in [ByteOrder::Little, ByteOrder::Big] {
            assert!(write(format, order, &read(format, order, bytes)) == *bytes, "{format:?}");
        }
    }
}

#[test]
fn halves_round_to_even() {
    let steps = [
        (0.5, 0),
        (1.5, 2),
        (2.5, 2),
        (3.5, 4),
        (-0.5, 0),
        (-1.5, -2),
        (-2.5, -2),
        (-3.5, -4),
        (0.499, 0),
        (0.501, 1),
        (-0.499, 0),
        (-0.501, -1),
    ];
    for bits in [8, 16] {
        let mut quantizer = Quantizer::new(bits, Dither::None).unwrap();
        let scale = f64::from(1 << (bits - 1));
        for (value, expected) in steps {
            let got = quantizer.quantize((value / scale) as f32);
            assert_eq!(got, expected, "{value} in {bits} bits");
        }
    }
}

#[test]
fn many_samples_at_once_become_what_each_becomes() {
    let mut random = Random(9);
    // Any bits at all, sound of all levels, and what lies between two steps.
    let mut samples = vec![0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0];
    samples.extend((0..20_000).map(|_| f32::from_bits(random.next() as u32)));
    samples.extend((0..20_000).map(|_| random.next() as u16 as f32 / 32768.0 - 1.0));
    samples.extend((-70_000..70_000).map(|half| half as f32 / 65536.0));
    for bits in [1, 8, 16, 24, 32] {
        for dither in [Dither::None, Dither::Triangular { seed: 3 }] {
            let mut quantizer = Quantizer::new(bits, dither).unwrap();
            let one_by_one: Vec<i32> = samples.iter().map(|&s| quantizer.quantize(s)).collect();
            // What is there already stays, and dither goes on from call to call.
            let mut quantizer = Quantizer::new(bits, dither).unwrap();
            let mut together = vec![7];
            quantizer.quantize_all(&samples[..1001], &mut together);
            quantizer.quantize_all(&samples[1001..], &mut together);
            assert_eq!(together[0], 7);
            assert!(together[1..] == one_by_one, "{bits} bits, {dither:?}");
        }
    }
    // Bytes in the usual order go another way than those in the other one.
    for dither in [Dither::None, Dither::Triangular { seed: 3 }] {
        let [little, mut big] = [ByteOrder::Little, ByteOrder::Big].map(|order| {
            let mut bytes = vec![1, 2, 3, 4];
            SampleWriter::new(SampleFormat::S16, order, dither).write(&samples, &mut bytes);
            bytes
        });
        assert_eq!(little[..4], [1, 2, 3, 4]);
        big[4..].as_chunks_mut::<2>().0.iter_mut().for_each(|sample| sample.reverse());
        assert!(little == big, "{dither:?}");
    }
}

#[test]
fn nan_becomes_silence() {
    for format in SampleFormat::ALL {
        let nan = write(format, ByteOrder::Little, &[f32::NAN, -f32::NAN]);
        assert_eq!(nan, write(format, ByteOrder::Little, &[0.0, 0.0]), "{format:?}");
    }
    let mut bytes = f32::NAN.to_be_bytes().to_vec();
    assert_eq!(bits(&read(SampleFormat::F32, ByteOrder::Big, &bytes)), [0]);
    bytes = f64::NAN.to_be_bytes().to_vec();
    assert_eq!(bits(&read(SampleFormat::F64, ByteOrder::Big, &bytes)), [0]);
}

#[test]
fn formats_refuse_part_of_a_sample() {
    for format in SampleFormat::ALL {
        let mut samples = vec![7.0];
        if format.bytes() > 1 {
            let bytes = vec![0; 2 * format.bytes() - 1];
            refused(format::read(&bytes, format, ByteOrder::Little, &mut samples));
        }
        assert_eq!(samples, [7.0]);
    }
    refused(Quantizer::new(0, Dither::None));
    refused(Quantizer::new(33, Dither::None));
}

#[test]
fn dither_is_even_and_the_same_every_time() {
    const COUNT: usize = 200_000;
    let steps = |value: f64, seed| -> Vec<i32> {
        let mut quantizer = Quantizer::new(16, Dither::Triangular { seed }).unwrap();
        let sample = (value / 32768.0) as f32;
        (0..COUNT).map(|_| quantizer.quantize(sample)).collect()
    };
    // Whatever the value, the error has the same mean and spread: that is
    // the point of triangular dither. Its square is 1/6 from the noise and
    // 1/12 from rounding, in steps.
    for value in [0.0, 0.25, 0.5, -0.3, 100.75] {
        let steps = steps(value, 1);
        let errors = || steps.iter().map(|&s| f64::from(s) - value);
        let mean = errors().sum::<f64>() / COUNT as f64;
        let spread = errors().map(|e| (e - mean).powi(2)).sum::<f64>() / COUNT as f64;
        assert!(mean.abs() < 0.005, "mean {mean} for {value}");
        assert!((spread - 0.25).abs() < 0.005, "spread {spread} for {value}");
        assert!(errors().all(|e| e.abs() <= 1.5));
    }
    assert_eq!(steps(0.25, 1), steps(0.25, 1));
    assert_ne!(steps(0.25, 1), steps(0.25, 2));

    // Bytes get the same noise, however the samples are cut up. The formats
    // that hold all of a sample's precision get none.
    let samples = noise(1000);
    for format in SampleFormat::ALL {
        let write_in_blocks = |size| {
            let dither = Dither::Triangular { seed: 3 };
            let mut writer = SampleWriter::new(format, ByteOrder::Little, dither);
            let mut bytes = Vec::new();
            for block in samples.chunks(size) {
                writer.write(block, &mut bytes);
            }
            bytes
        };
        let whole = write_in_blocks(1000);
        assert_eq!(whole, write_in_blocks(7), "{format:?}");
        let plain = write(format, ByteOrder::Little, &samples);
        assert_eq!(whole != plain, format.bytes() < 4, "{format:?}");
    }
    // At full scale, it cannot wrap around.
    let mut quantizer = Quantizer::new(8, Dither::Triangular { seed: 4 }).unwrap();
    assert!((0..1000).all(|_| quantizer.quantize(1.0) >= 126 && quantizer.quantize(-1.0) <= -127));
}

// ---- Blocks for an encoder ----

/// A stereo buffer whose samples count up from `first`, so that a lost or
/// doubled one shows.
fn counting(first: usize, frames: usize, pts: Duration) -> AudioBuffer {
    AudioBuffer {
        samples: (2 * first..2 * (first + frames)).map(|n| n as f32).collect(),
        layout: ChannelLayout::Stereo,
        sample_rate: 48_000,
        pts,
    }
}

fn blocks(chunker: &mut Chunker, last: bool) -> Vec<AudioBuffer> {
    let mut block = AudioBuffer::empty(ChannelLayout::Mono, 1);
    let mut blocks = Vec::new();
    while chunker.next_block(&mut block) || last && chunker.flush(&mut block) {
        blocks.push(block.clone());
    }
    blocks
}

const MILLI: Duration = Duration::from_millis(1);

#[test]
fn uneven_buffers_become_even_blocks() {
    let sizes = [1, 7, 480, 1024, 3, 960, 0, 5000, 959, 961, 13];
    let total: usize = sizes.iter().sum();
    let start = Duration::from_millis(250);
    for size in [1, 960, 1024, 4096, 100_000] {
        let mut chunker = Chunker::new(size).unwrap();
        let (mut done, mut taken) = (0, Vec::new());
        for frames in sizes {
            // Times in whole milliseconds, as Matroska has them.
            let time = start + frames_to_time(done as u64, 48_000);
            let time = Duration::from_millis(time.as_millis() as u64);
            assert_eq!(chunker.push(&counting(done, frames, time)).unwrap(), None);
            done += frames;
            taken.extend(blocks(&mut chunker, false));
        }
        assert!(taken.iter().all(|block| block.frames() == size));
        assert_eq!(taken.len(), total / size);
        taken.extend(blocks(&mut chunker, true));
        assert_eq!(taken.len(), total.div_ceil(size));
        for (n, block) in taken.iter().enumerate() {
            // The rounding in the file doesn't reach the blocks' times.
            let expected = start + frames_to_time((n * size) as u64, 48_000);
            assert_eq!(*block, counting(n * size, size.min(total - n * size), expected));
        }
    }
}

#[test]
fn a_gap_and_an_overlap_are_reported() {
    let second = Duration::from_secs(1);
    let tenth = Duration::from_millis(100);
    for (new_time, jump) in [
        (second + 5 * tenth, Jump::Gap(4 * tenth)),
        (second, Jump::Overlap(tenth)),
    ] {
        // 4800 samples are 100 ms, or 5 blocks. With 100 more or fewer, the
        // jump is inside a block.
        for frames in [4800, 4900, 4700] {
            let mut chunker = Chunker::new(960).unwrap();
            assert_eq!(chunker.push(&counting(0, frames, second)).unwrap(), None);
            let mut taken = blocks(&mut chunker, false);
            let next = counting(frames, 4800, new_time);
            let error = Duration::from_micros(2084);
            let found = chunker.jump_before(&next).unwrap();
            assert_eq!(chunker.push(&next).unwrap(), Some(found));
            let (found, expected) = match (found, jump) {
                (Jump::Gap(found), Jump::Gap(expected)) => (found, expected),
                (Jump::Overlap(found), Jump::Overlap(expected)) => (found, expected),
                _ => panic!("{found:?} instead of {jump:?}"),
            };
            assert!(found.abs_diff(expected) <= error, "{found:?}");
            // The sound after the jump follows on from its own time.
            let end = new_time + tenth;
            let more = counting(frames + 4800, 200, end);
            assert_eq!(chunker.push(&more).unwrap(), None);
            taken.extend(blocks(&mut chunker, true));
            let total = frames + 5000;
            assert_eq!(taken.len(), total.div_ceil(960));
            for (n, block) in taken.iter().enumerate() {
                let first = 960 * n;
                let pts = if first < frames {
                    second + frames_to_time(first as u64, 48_000)
                } else {
                    new_time + frames_to_time((first - frames) as u64, 48_000)
                };
                assert_eq!(*block, counting(first, 960.min(total - first), pts));
            }
        }
    }
}

#[test]
fn a_jump_is_more_than_a_millisecond() {
    let nano = Duration::from_nanos(1);
    let second = Duration::from_secs(1);
    let jump = |pts| {
        let mut chunker = Chunker::new(960).unwrap();
        chunker.push(&counting(0, 48_000, Duration::ZERO)).unwrap();
        chunker.push(&counting(0, 1, pts)).unwrap()
    };
    assert_eq!(jump(second), None);
    assert_eq!(jump(second + MILLI), None);
    assert_eq!(jump(second - MILLI), None);
    assert_eq!(jump(second + MILLI + nano), Some(Jump::Gap(MILLI + nano)));
    assert_eq!(jump(second - MILLI - nano), Some(Jump::Overlap(MILLI + nano)));
    assert_eq!(jump(Duration::MAX), Some(Jump::Gap(Duration::MAX - second)));
}

#[test]
fn a_chunker_refuses_a_change_until_flushed() {
    refused(Chunker::new(0));
    let mut chunker = Chunker::new(960).unwrap();
    let stereo = counting(0, 100, Duration::ZERO);
    let mono = AudioBuffer { layout: ChannelLayout::Mono, ..stereo.clone() };
    let slower = AudioBuffer { sample_rate: 44_100, ..stereo.clone() };
    assert!(chunker.jump_before(&stereo).is_none());
    chunker.push(&stereo).unwrap();
    refused(chunker.push(&mono));
    refused(chunker.push(&slower));
    refused(chunker.push(&AudioBuffer { samples: vec![0.0; 3], ..stereo.clone() }));
    refused(Chunker::new(960).unwrap().push(&AudioBuffer { sample_rate: 0, ..stereo.clone() }));
    assert_eq!(blocks(&mut chunker, true), [stereo]);
    // After the flush it can be anything, at any time.
    let mono = mono.at(Duration::from_secs(9));
    assert_eq!(chunker.push(&mono).unwrap(), None);
    assert_eq!(blocks(&mut chunker, true), [mono]);
    // Times that cannot be right don't overflow.
    let late = counting(0, 100_000, Duration::MAX);
    assert_eq!(chunker.push(&late).unwrap(), None);
    chunker.push(&counting(0, 100_000, Duration::ZERO)).unwrap();
    assert_eq!(blocks(&mut chunker, true).len(), 209);
}

#[test]
fn from_44100_to_opus_blocks() {
    // The parts together: 5.1 at 44.1 kHz to stereo blocks of 20 ms.
    let mixer = Mixer::new(ChannelLayout::Surround51, ChannelLayout::Stereo);
    let mut resampler = Resampler::new(2, 44_100, 48_000).unwrap();
    let mut chunker = Chunker::new(960).unwrap();
    let left = tone(1000.0, 44_100, 44_100);
    let mut result = AudioBuffer::empty(ChannelLayout::Stereo, 48_000);
    let (mut mixed, mut done, mut taken) = (Vec::new(), 0, Vec::new());
    for block in left.chunks(1024) {
        let input: Vec<f32> = block.iter().flat_map(|&s| [s, 0.0, 0.0, 0.0, 0.0, 0.0]).collect();
        mixed.clear();
        mixer.process(&input, &mut mixed).unwrap();
        result.samples.clear();
        resampler.process(&mixed, &mut result.samples);
        result.pts = frames_to_time(done, 48_000);
        done += result.frames() as u64;
        assert_eq!(chunker.push(&result).unwrap(), None);
        taken.extend(blocks(&mut chunker, false));
    }
    result.samples.clear();
    resampler.flush(&mut result.samples);
    result.pts = frames_to_time(done, 48_000);
    chunker.push(&result).unwrap();
    taken.extend(blocks(&mut chunker, true));
    assert_eq!(taken.len(), 50);
    for (n, block) in taken.iter().enumerate() {
        assert_eq!((block.frames(), block.pts), (960, 20 * n as u32 * MILLI));
    }
    let left = taken.iter().flat_map(|b| b.samples.iter().step_by(2));
    let samples: Vec<f32> = left.copied().collect();
    let (first, samples) = middle(&samples);
    let tone = find_tone(samples, first, 1000.0, 48_000);
    // 5.1 to stereo is scaled by 1 / (1 + 2 * 0.7071).
    assert!((tone.amplitude * (1.0 + 2.0 * FRAC_1_SQRT_2) - 0.5).abs() < 1e-4);
    assert!(tone.distance > 120.0 && tone.delay.abs() < 1e-3);
}
