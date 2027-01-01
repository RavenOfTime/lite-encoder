//! Filters of high order: `anequalizer`, `aiir`, `asubcut`, `asupercut` and
//! `acrossover`.

use lite_encoder::audio::{butterworth, steep_band, Cascade, Crossover, Section, Shape, Side};

use super::super::flow::{Ports, Work, Worker};
use super::super::more::{JointEntry, Several, Want};
use super::super::stage::{Sound, SoundLink, Stage};
use super::super::{Names, Options};
use super::entry::{Custom, Entry, Switch};
use super::Changed;
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::Failure;
use crate::sound_filters::signed_gain;

const CUT: &[Names] = &[&["cutoff"], &["order"], &["level"]];

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "anequalizer",
        options: &[&["params"], &["curves"], &["size"], &["mgain"], &["fscale"], &["colors"]],
        switch: Switch::Hears,
        new: bands,
    },
    Entry {
        name: "aiir",
        options: &[
            &["zeros", "z"],
            &["poles", "p"],
            &["gains", "k"],
            &["dry"],
            &["wet"],
            &["format", "f"],
            &["process", "r"],
            &["precision", "e"],
            &["normalize", "n"],
            &["mix"],
            &["response"],
            &["channel"],
            &["size"],
            &["rate"],
        ],
        switch: Switch::None,
        new: by_numbers,
    },
    Entry {
        name: "asubcut",
        options: CUT,
        switch: Switch::Hears,
        new: |options| {
            let cutoff = options.number("cutoff", 20.0, 2.0, 200.0)?;
            cut(options, cutoff, Side::High)
        },
    },
    Entry {
        name: "asupercut",
        options: CUT,
        switch: Switch::Hears,
        new: |options| {
            let cutoff = options.number("cutoff", 20_000.0, 20_000.0, 192_000.0)?;
            cut(options, cutoff, Side::Low)
        },
    },
];

pub const ACROSSOVER: JointEntry = JointEntry {
    name: "acrossover",
    options: &[&["split"], &["order"], &["level"], &["gain"], &["precision"]],
    has_enable: false,
    new: crossover,
};

/// A filter that has a chain for each channel, with what goes in as numbers that
/// have as many digits as they need.
struct Chains {
    chains: Vec<Cascade>,
    level: f64,
    /// How much of the output is what the chains made.
    mix: f64,
    own: Vec<f64>,
}

impl Chains {
    fn stage(chains: Vec<Cascade>, level: f64, mix: f64) -> Box<dyn Stage<Sound>> {
        let mut all = Chains { chains, level, mix, own: Vec::new() };
        Box::new(Changed(move |samples: &mut [f32], _| all.run(samples)))
    }

    fn run(&mut self, samples: &mut [f32]) {
        let channels = self.chains.len();
        for (channel, chain) in self.chains.iter_mut().enumerate() {
            take(samples, channel, channels, self.level, &mut self.own);
            chain.run(&mut self.own);
            for (sample, own) in samples.iter_mut().skip(channel).step_by(channels).zip(&self.own) {
                let rest = f64::from(*sample) * self.level * (1.0 - self.mix);
                *sample = (own * self.mix + rest) as f32;
            }
        }
    }
}

/// The samples of one channel, so many times as loud.
fn take(samples: &[f32], channel: usize, channels: usize, level: f64, own: &mut Vec<f64>) {
    own.clear();
    own.extend(samples.iter().skip(channel).step_by(channels).map(|sample| f64::from(*sample) * level));
}

fn cut(options: &Options, cutoff: f64, side: Side) -> Result<Custom, String> {
    let order = options.number("order", 10.0, 3.0, 20.0)? as usize;
    let level = options.number("level", 1.0, 0.0, 1.0)?;
    Ok(Custom::steady(move |link, _| {
        let is_there = cutoff < f64::from(link.rate) / 2.0;
        let cascade = match is_there {
            true => butterworth(link.rate, order, cutoff, side),
            false => Cascade::default(),
        };
        let level = if is_there { level } else { 1.0 };
        Ok(Chains::stage(vec![cascade; link.channels()], level, 1.0))
    }))
}

// -------------------------------------------------------------- anequalizer --

/// One band, for one channel.
#[derive(Clone, Copy)]
struct Band {
    channel: usize,
    centre: f64,
    width: f64,
    gain: f64,
    shape: Shape,
}

/// Such as `c0 f=200 w=100 g=-10 t=1`.
fn band(text: &str) -> Option<Band> {
    let mut words = text.split_whitespace();
    let channel = words.next()?.strip_prefix('c')?.parse().ok()?;
    let mut number = |name: &str| words.next()?.strip_prefix(name)?.parse::<f64>().ok();
    let (centre, width, gain) = (number("f=")?, number("w=")?, number("g=")?);
    let shape = match words.next() {
        None | Some("t=0") => Shape::Butterworth,
        Some("t=1") => Shape::Chebyshev1,
        Some("t=2") => Shape::Chebyshev2,
        Some(_) => return None,
    };
    let is_right = words.next().is_none() && [centre, width, gain].iter().all(|n| n.is_finite());
    is_right.then_some(Band { channel, centre, width, gain, shape })
}

fn bands(options: &Options) -> Result<Custom, String> {
    if options.flag("curves", false)? {
        return Err(options.wrong("curves", "pictures of them are not done here"));
    }
    let texts = options.get("params").unwrap_or("").split('|').map(str::trim);
    let bands = texts.filter(|text| !text.is_empty()).map(|text| {
        band(text).ok_or_else(|| {
            options.wrong("params", &format!("`{text}` is not a band like `c0 f=200 w=100 g=-10 t=1`"))
        })
    });
    let bands = bands.collect::<Result<Vec<Band>, String>>()?;
    Ok(Custom::steady(move |link, _| {
        let mut chains = vec![Cascade::default(); link.channels()];
        for Band { channel, centre, width, gain, shape } in &bands {
            // What this sound doesn't have is left out.
            let made = steep_band(link.rate, *centre, *width, *gain, *shape);
            if let (Some(chain), Some(made)) = (chains.get_mut(*channel), made) {
                chain.extend(made);
            }
        }
        Ok(Chains::stage(chains, 1.0, 1.0))
    }))
}

// --------------------------------------------------------------------- aiir --

/// How the numbers of `aiir` are meant.
#[derive(Clone, Copy, PartialEq)]
enum Meaning {
    /// The factors of a sum, for samples or for continuous sound.
    Digital,
    Analog,
    /// Places in the plane of z: beside and above 0, or how far from 0 and in which
    /// direction, in parts of a turn's `f64`th.
    Flat,
    Polar(f64),
    /// Places in the plane of s, where 1 is a sample.
    Continuous,
}

/// A number and its `i`, such as `0.5-0.1i`.
fn complex(text: &str) -> Option<[f64; 2]> {
    let text = text.strip_suffix('i')?;
    // The sign between them is the last one that is not that of a power of ten.
    let signs = text.char_indices().rev().filter(|(at, letter)| {
        matches!(letter, '+' | '-') && *at > 0 && !text[..*at].ends_with(['e', 'E'])
    });
    let (at, _) = signs.into_iter().next()?;
    Some([text[..at].parse().ok()?, text[at..].parse().ok()?])
}

/// The product of two sums of powers.
fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut made = vec![0.0; a.len() + b.len() - 1];
    for (n, a) in a.iter().enumerate() {
        for (m, b) in b.iter().enumerate() {
            made[n + m] += a * b;
        }
    }
    made
}

/// The factors of pairs of places, for z to the power of 0, -1 and -2. Each place
/// has to have its mirror image, or lie on the axis.
fn pairs(places: &[[f64; 2]]) -> Option<Vec<Vec<f64>>> {
    let mut left = places.to_vec();
    let mut made = Vec::new();
    let mut lone: Vec<f64> = Vec::new();
    while let Some([re, im]) = left.pop() {
        if im == 0.0 {
            lone.push(re);
            continue;
        }
        let distance = |other: &[f64; 2]| (other[0] - re).abs() + (other[1] + im).abs();
        let mirror = left.iter().position(|other| distance(other) < 1e-6 * (re.abs() + im.abs()))?;
        left.remove(mirror);
        made.push(vec![1.0, -2.0 * re, re * re + im * im]);
    }
    for pair in lone.chunks(2) {
        let second = pair.get(1).copied().unwrap_or(0.0);
        made.push(vec![1.0, -pair[0] - second, pair[0] * second]);
    }
    Some(made)
}

/// The filter of one channel from its two lists of numbers.
fn chain(zeros: &str, poles: &str, meaning: Meaning) -> Result<Cascade, String> {
    let wrong = |text: &str| format!("`{text}` is not a list of numbers as this format has them");
    if matches!(meaning, Meaning::Digital | Meaning::Analog) {
        let list = |text: &str| -> Result<Vec<f64>, String> {
            let numbers: Option<Vec<f64>> =
                text.split_whitespace().map(|number| number.parse().ok()).collect();
            let numbers = numbers.filter(|numbers| !numbers.is_empty()).ok_or_else(|| wrong(text))?;
            if meaning == Meaning::Digital {
                return Ok(numbers);
            }
            // s is 2 (1 - 1/z) / (1 + 1/z), and all is taken times (1 + 1/z) as often
            // as there are powers.
            let most = numbers.len() - 1;
            let mut sum = vec![0.0; most + 1];
            for (power, number) in numbers.iter().enumerate() {
                let mut part = vec![*number];
                for step in 0..most {
                    let is_s = step < power;
                    part = product(&part, if is_s { &[2.0, -2.0] } else { &[1.0, 1.0] });
                }
                sum.iter_mut().zip(part).for_each(|(sum, part)| *sum += part);
            }
            Ok(sum)
        };
        let (ahead, back) = (list(zeros)?, list(poles)?);
        // As in ffmpeg, the first number below the line only counts there.
        let first = back[0];
        let section = Section::new(ahead.iter().map(|part| part * first).collect(), back);
        return Ok(Cascade::new(vec![section.ok_or("the first pole must not be 0")?]));
    }
    let list = |text: &str| -> Result<Vec<Vec<f64>>, String> {
        let places: Option<Vec<[f64; 2]>> = text.split_whitespace().map(complex).collect();
        let places = places.filter(|places| !places.is_empty()).ok_or_else(|| wrong(text))?;
        let turned = places.into_iter().map(|[a, b]| match meaning {
            Meaning::Polar(turn) => [a * (b * turn).cos(), a * (b * turn).sin()],
            Meaning::Continuous => [a.exp() * b.cos(), a.exp() * b.sin()],
            _ => [a, b],
        });
        let turned: Vec<[f64; 2]> = turned.collect();
        pairs(&turned).ok_or_else(|| format!("`{text}` has a number without its mirror image"))
    };
    let (mut above, mut below) = (list(zeros)?, list(poles)?);
    let most = above.len().max(below.len());
    above.resize(most, vec![1.0]);
    below.resize(most, vec![1.0]);
    let sections = above.into_iter().zip(below).filter_map(|(ahead, back)| Section::new(ahead, back));
    Ok(Cascade::new(sections.collect()))
}

fn by_numbers(options: &Options) -> Result<Custom, String> {
    if options.flag("response", false)? {
        return Err(options.wrong("response", "pictures of it are not done here"));
    }
    let meanings = [
        ("sf", Meaning::Analog),
        ("tf", Meaning::Digital),
        ("zp", Meaning::Flat),
        ("pr", Meaning::Polar(1.0)),
        ("pd", Meaning::Polar(std::f64::consts::PI / 180.0)),
        ("sp", Meaning::Continuous),
    ];
    let meaning = options.choice("format", Meaning::Flat, &meanings)?;
    let is_sum = matches!(meaning, Meaning::Digital | Meaning::Analog);
    // They are three ways to the same result, but for how often the volumes count.
    let process = options.choice("process", 's', &[("d", 'd'), ("s", 's'), ("p", 'p')])?;
    if is_sum && process != 'd' {
        return Err(options.wrong("process", "this format needs `d`"));
    }
    options.choice("precision", (), &["dbl", "flt", "i32", "i16"].map(|name| (name, ())))?;
    let is_normal = options.flag("normalize", true)?;
    let mix = options.number("mix", 1.0, 0.0, 1.0)?;
    let dry = options.number("dry", 1.0, 0.0, 1.0)?;
    let wet = options.number("wet", 1.0, 0.0, 1.0)?;
    // For each channel; the last ones are those of all that follow.
    let split = |name: &str, usual: &str| -> Vec<String> {
        options.get(name).unwrap_or(usual).split('|').map(str::to_string).collect()
    };
    let (zeros, poles) = (split("zeros", "1+0i 1-0i"), split("poles", "1+0i 1-0i"));
    let gains = split("gains", "1|1").into_iter().map(|text| {
        text.trim().parse().map_err(|_| options.wrong("gains", &format!("`{text}` is not a number")))
    });
    let gains = gains.collect::<Result<Vec<f64>, String>>()?;
    let lists = zeros.len().max(poles.len()).max(gains.len());
    let mut chains = Vec::new();
    for n in 0..lists {
        let of = |list: &[String]| list[n.min(list.len() - 1)].clone();
        let made = chain(&of(&zeros), &of(&poles), meaning)
            .map_err(|reason| options.wrong("zeros or poles", &reason))?;
        let made = if is_normal { made.normal() } else { made };
        // As it was measured: ffmpeg has all three in every section of a chain, and the
        // gain once more. For sums it counts it twice, unless it sets their volume.
        let gain = gains[n.min(gains.len() - 1)];
        let sections = if process == 's' { made.count() as i32 } else { 1 };
        let times = match (is_sum, process) {
            (true, _) => if is_normal { 1 } else { 2 },
            (false, 's') => sections + 1,
            (false, _) => 1,
        };
        let level = wet.powi(sections) * dry.powi(sections - 1) * gain.powi(times);
        chains.push(made.times(level));
    }
    Ok(Custom::steady(move |link, _| {
        let own = (0..link.channels()).map(|channel| chains[channel.min(chains.len() - 1)].clone());
        Ok(Chains::stage(own.collect(), dry, mix))
    }))
}

// --------------------------------------------------------------- acrossover --

fn crossover(options: &Options) -> Result<Several, String> {
    let text = options.get("split").unwrap_or("500");
    let wrong = |reason: &str| options.wrong("split", reason);
    let frequencies: Option<Vec<f64>> = text
        .split([' ', '|'])
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().ok().filter(|frequency: &f64| *frequency > 0.0))
        .collect();
    let frequencies = frequencies.filter(|all| (1..=32).contains(&all.len()));
    let frequencies = frequencies.ok_or_else(|| wrong(&format!("`{text}` is not a list of frequencies")))?;
    if frequencies.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(wrong("each frequency has to be higher than the one before"));
    }
    let orders = [
        ("2nd", 2),
        ("4th", 4),
        ("6th", 6),
        ("8th", 8),
        ("10th", 10),
        ("12th", 12),
        ("14th", 14),
        ("16th", 16),
        ("18th", 18),
        ("20th", 20),
    ];
    let order = options.choice("order", 4, &orders)?;
    let level = options.number("level", 1.0, 0.0, 1.0)?;
    options.choice("precision", (), &["auto", "float", "double"].map(|name| (name, ())))?;
    let bands = frequencies.len() + 1;
    let mut gains = Vec::new();
    for part in options.get("gain").unwrap_or("").split([' ', '|']).filter(|part| !part.is_empty()) {
        gains.push(signed_gain(part.trim_end_matches('f')).map_err(|reason| options.wrong("gain", &reason))?);
    }
    gains.resize(bands, 1.0);
    let make = move |given: &[(AnyLink, bool)], _: &_| {
        let (AnyLink::Sound(link), is_endless) = given[0] else {
            return Err("this is for sound".into());
        };
        let highest = frequencies[bands - 2];
        if highest >= f64::from(link.rate) / 2.0 {
            return Err(format!("{highest} Hz is more than half of the sample rate, {}", link.rate));
        }
        let lanes = (0..link.channels()).map(|_| Crossover::new(link.rate, &frequencies, order));
        let worker = Splitter { link, lanes: lanes.collect(), level, gains: gains.clone(), own: Vec::new() };
        Ok((Box::new(worker) as Box<dyn Worker>, vec![(AnyLink::Sound(link), is_endless); bands]))
    };
    Ok(Several::new(vec![(Kind::Audio, Want::Any)], vec![Kind::Audio; bands], make))
}

struct Splitter {
    link: SoundLink,
    lanes: Vec<Crossover>,
    level: f64,
    gains: Vec<f64>,
    own: Vec<f64>,
}

impl Worker for Splitter {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let bands = self.gains.len();
        if (0..bands).all(|band| ports.output(band).is_closed) {
            ports.input(0).close();
            return Ok(Work::Done);
        }
        let Some(sound) = ports.input(0).pop::<Sound>() else {
            let Some(end) = ports.input(0).end else {
                return Ok(Work::Needs(0));
            };
            (0..bands).for_each(|band| ports.output(band).end = Some(end));
            return Ok(Work::Done);
        };
        let channels = self.link.channels();
        let mut made = vec![vec![0.0_f32; sound.samples.len()]; bands];
        for (channel, lane) in self.lanes.iter_mut().enumerate() {
            take(&sound.samples, channel, channels, self.level, &mut self.own);
            lane.run(&self.own, |band, samples| {
                let gain = self.gains[band];
                let places = made[band].iter_mut().skip(channel).step_by(channels);
                places.zip(samples).for_each(|(place, sample)| *place = (sample * gain) as f32);
            });
        }
        for (band, samples) in made.into_iter().enumerate() {
            if !ports.output(band).is_closed {
                ports.output(band).push(Sound { samples, start: sound.start, tags: sound.tags.clone() });
            }
        }
        Ok(Work::Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_read() {
        assert_eq!(complex("0.5-0.1i"), Some([0.5, -0.1]));
        assert_eq!(complex("-1e-3+2.5E+2i"), Some([-1e-3, 250.0]));
        for text in ["0.5", "i", "0.5i", "0.5+xi", ""] {
            assert!(complex(text).is_none(), "{text}");
        }
        let own = band("c1 f=200 w=100 g=-10 t=2").unwrap();
        assert_eq!((own.channel, own.centre, own.width, own.gain), (1, 200.0, 100.0, -10.0));
        for text in ["c0 f=200 w=100", "f=200 w=100 g=1", "c0 f=2 w=1 g=1 t=5", "c0 f=2 w=1 g=1 t=1 x"] {
            assert!(band(text).is_none(), "{text}");
        }
    }

    /// What ffmpeg was measured to make of a single sample with these.
    #[test]
    fn formats_are_those_of_ffmpeg() {
        let places = ["0.5+0.1i 0.5-0.1i", "0.3+0.2i 0.3-0.2i"];
        for (zeros, poles, meaning, wanted) in [
            ("1 0.5", "2 -0.3", Meaning::Digital, [1.0, 0.65, 0.0975]),
            ("1 0", "1 0.001", Meaning::Analog, [1.0, 0.003992, -0.003976]),
            ("1", "1 0.001", Meaning::Analog, [1.0, -0.996008, 0.992032]),
            (places[0], places[1], Meaning::Flat, [1.0, -0.4, -0.11]),
            ("0.5+1i 0.5-1i", "0.3+0.5i 0.3-0.5i", Meaning::Polar(1.0), [1.0, -0.013753, 0.152758]),
            ("-0.05+0.2i -0.05-0.2i", "-0.1+0.3i -0.1-0.3i", Meaning::Continuous, [1.0, -0.135688, -0.148477]),
            ("0.5+0i", "0.3+0i", Meaning::Flat, [1.0, -0.2, -0.06]),
        ] {
            let mut samples = [1.0, 0.0, 0.0];
            chain(zeros, poles, meaning).unwrap().run(&mut samples);
            for (own, wanted) in samples.iter().zip(wanted) {
                assert!((own - wanted).abs() < 2e-6, "{zeros}/{poles}: {samples:?}");
            }
        }
        assert!(chain("0.5+0.1i", "0.3+0i", Meaning::Flat).is_err());
        assert!(chain("1 x", "1", Meaning::Digital).is_err());
        assert!(chain("1", "0 1", Meaning::Digital).is_err());
    }
}
