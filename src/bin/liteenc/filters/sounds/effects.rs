//! Effects of delays and volumes that move: `chorus`, `flanger`, `aphaser`,
//! `tremolo`, `vibrato` and `apulsator`.

use std::f64::consts::TAU;

use lite_encoder::audio::ChannelLayout;

use super::super::Options;
use super::entry::{Custom, Entry, Switch};
use super::parts::Longer;
use crate::say::note;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "chorus",
        options: &[&["in_gain"], &["out_gain"], &["delays"], &["decays"], &["speeds"], &["depths"]],
        switch: Switch::None,
        new: chorus,
    },
    Entry {
        name: "flanger",
        options: &[
            &["delay"],
            &["depth"],
            &["regen"],
            &["width"],
            &["speed"],
            &["shape"],
            &["phase"],
            &["interp"],
        ],
        switch: Switch::None,
        new: flanger,
    },
    Entry {
        name: "aphaser",
        options: &[&["in_gain"], &["out_gain"], &["delay"], &["decay"], &["speed"], &["type"]],
        switch: Switch::None,
        new: phaser,
    },
    Entry { name: "tremolo", options: &[&["f"], &["d"]], switch: Switch::Skips, new: tremolo },
    Entry { name: "vibrato", options: &[&["f"], &["d"]], switch: Switch::Skips, new: vibrato },
    Entry {
        name: "apulsator",
        options: &[
            &["level_in"],
            &["level_out"],
            &["mode"],
            &["amount"],
            &["offset_l"],
            &["offset_r"],
            &["width"],
            &["timing"],
            &["bpm"],
            &["ms"],
            &["hz"],
        ],
        switch: Switch::None,
        new: pulsator,
    },
];

/// The last samples of one channel.
#[derive(Clone)]
pub struct Past {
    ring: Vec<f64>,
    /// Where the next one goes, which is where the oldest one is.
    at: usize,
}

impl Past {
    /// All are silent at first.
    pub fn new(size: usize) -> Self {
        Past { ring: vec![0.0; size.max(1)], at: 0 }
    }

    /// The last one is 1 back. As many as there are, or 0, is the oldest one.
    pub fn back(&self, count: usize) -> f64 {
        let size = self.ring.len();
        self.ring[(self.at + size - count.min(size)) % size]
    }

    /// The oldest one is forgotten.
    pub fn push(&mut self, sample: f64) {
        self.ring[self.at] = sample;
        self.at = (self.at + 1) % self.ring.len();
    }

    /// What was between two samples, on a straight line.
    pub fn between(&self, count: f64) -> f64 {
        let (whole, part) = (count.floor(), count.fract());
        let [from, to] = [0, 1].map(|more| self.back(whole as usize + more));
        from + (to - from) * part
    }
}

/// How far a wave is, in parts of it. ffmpeg keeps one of them in a table, so
/// that each has a whole number of samples.
struct Turning {
    count: usize,
    size: usize,
    /// How far one sample is.
    step: f64,
    /// By how much of a sample it starts late.
    shift: f64,
}

impl Turning {
    /// A wave of so many samples.
    fn whole(size: f64) -> Self {
        let size = (size as usize).max(1);
        Turning { count: 0, size, step: 1.0 / size as f64, shift: 0.0 }
    }

    /// The same for a wave that starts at its lowest place, three quarters behind
    /// that of a sine. ffmpeg rounds this to samples.
    fn low(size: f64) -> Self {
        let wave = Turning::whole(size);
        let place = 0.75 * wave.size as f64;
        Turning { shift: (place + 0.5).floor() - place, ..wave }
    }

    /// As many samples as a wave has that comes `speed` times in a second.
    fn size(speed: f64, rate: u32) -> f64 {
        (f64::from(rate) / speed + 0.5).round_ties_even()
    }

    fn next(&mut self) -> f64 {
        let turned = (self.count as f64 + self.shift) * self.step;
        self.count = (self.count + 1) % self.size;
        turned
    }
}

/// From 0 up to 1 and back, once in a turn.
fn hill(turned: f64, is_straight: bool) -> f64 {
    match is_straight {
        true => 1.0 - (2.0 * turned.fract() - 1.0).abs(),
        false => 0.5 - 0.5 * (TAU * turned).cos(),
    }
}

/// The names of the two waves.
fn shape(options: &Options, name: &str, is_straight: bool) -> Result<bool, String> {
    let known = [("triangular", true), ("t", true), ("1", true), ("sinusoidal", false)];
    options.choice(name, is_straight, &[&known[..], &[("s", false), ("0", false)]].concat())
}

// -------------------------------------------------------------------- chorus --

/// One more voice: how loud it is, and by how much it moves how fast.
#[derive(Clone, Copy)]
struct Voice {
    delay: f64,
    decay: f64,
    speed: f64,
    depth: f64,
}

fn chorus(options: &Options) -> Result<Custom, String> {
    let gains = [options.number("in_gain", 0.4, 0.0, 1.0)?, options.number("out_gain", 0.4, 0.0, 1.0)?];
    let list = |name: &str| {
        let Some(text) = options.get(name).filter(|text| !text.is_empty()) else {
            return Err(options.wrong(name, "it has to be given"));
        };
        let number = |part: &str| part.trim().parse::<f64>().ok().filter(|number| number.is_finite());
        let numbers: Option<Vec<f64>> = text.split('|').map(number).collect();
        numbers.ok_or_else(|| options.wrong(name, "these are numbers with `|` between them"))
    };
    let [delays, decays, speeds, depths] = [list("delays")?, list("decays")?, list("speeds")?, list("depths")?];
    if [&decays, &speeds, &depths].iter().any(|other| other.len() != delays.len()) {
        return Err("`chorus`: there have to be as many delays as decays, speeds and depths".into());
    }
    let mut voices = Vec::new();
    for (((delay, decay), speed), depth) in delays.into_iter().zip(decays).zip(speeds).zip(depths) {
        let sizes = [("delays", delay, 1000.0), ("speeds", speed, 1000.0), ("depths", depth, 100.0)];
        if let Some((name, ..)) = sizes.iter().find(|(_, value, most)| !(0.0..=*most).contains(value)) {
            return Err(options.wrong(name, "this is out of its range"));
        }
        voices.push(Voice { delay: delay / 1000.0, decay, speed, depth: depth / 1000.0 });
    }
    Ok(Custom::new(move |link, _| {
        let (channels, rate) = (link.channels(), f64::from(link.rate));
        // ffmpeg only makes room for the delay: a voice is as late as it moves.
        let length = |voice: &Voice| ((voice.delay + voice.depth) * rate) as usize;
        let longest = voices.iter().map(length).max().unwrap_or(0).max(1);
        let mut past = vec![Past::new(longest); channels];
        let mut turning: Vec<Turning> =
            voices.iter().map(|voice| Turning::whole(rate / voice.speed)).collect();
        let voices = voices.clone();
        let mut taps = vec![(0, 0.0); voices.len()];
        let work = move |samples: &mut [f32]| {
            for frame in samples.chunks_exact_mut(channels) {
                for ((tap, voice), turning) in taps.iter_mut().zip(&voices).zip(&mut turning) {
                    let wave = 0.5 + 0.5 * (TAU * turning.next()).sin();
                    *tap = (((voice.depth * rate).floor() * wave).round() as usize, voice.decay);
                }
                for (sample, past) in frame.iter_mut().zip(&mut past) {
                    let now = f64::from(*sample);
                    let late: f64 = taps.iter().map(|(count, decay)| past.back(*count) * decay).sum();
                    past.push(now);
                    *sample = ((now * gains[0] + late) * gains[1]) as f32;
                }
            }
        };
        Ok((Longer::stage(work, channels, longest), link))
    }))
}

// ------------------------------------------------------------------- flanger --

fn flanger(options: &Options) -> Result<Custom, String> {
    let delay = options.number("delay", 0.0, 0.0, 30.0)? / 1000.0;
    let depth = options.number("depth", 2.0, 0.0, 10.0)? / 1000.0;
    let again = options.number("regen", 0.0, -95.0, 95.0)? / 100.0;
    let width = options.number("width", 71.0, 0.0, 100.0)? / 100.0;
    let speed = options.number("speed", 0.5, 0.1, 10.0)?;
    let is_straight = shape(options, "shape", false)?;
    let phase = options.number("phase", 25.0, 0.0, 100.0)? / 100.0;
    let ways = [("linear", false), ("0", false), ("quadratic", true), ("1", true)];
    let is_curved = options.choice("interp", false, &ways)?;
    Ok(Custom::in_place(move |link| {
        let (channels, rate) = (link.channels(), f64::from(link.rate));
        let least = (delay * rate).round_ties_even();
        let depth = ((delay + depth) * rate + 0.5).floor() - least;
        let mut lanes = vec![(Past::new((least + depth) as usize + 4), 0.0); channels];
        let mut turning = Turning::low(rate / speed);
        let gain = 1.0 / (1.0 + width);
        // Each channel is ahead of the last one by a whole number of samples.
        let size = turning.size as f64;
        let ahead = |channel| (channel as f64 * phase * size + 0.5).floor() / size;
        let ahead: Vec<f64> = (0..channels).map(ahead).collect();
        let late_gain = width * (1.0 - again.abs()) * gain;
        Ok(move |samples: &mut [f32]| {
            for frame in samples.chunks_exact_mut(channels) {
                let turned = turning.next();
                for (channel, (sample, (past, late))) in frame.iter_mut().zip(&mut lanes).enumerate() {
                    let now = f64::from(*sample);
                    past.push(now + *late * again);
                    let count = least + depth * hill(turned + ahead[channel], is_straight);
                    // The sample of now is 1 back already.
                    *late = match is_curved {
                        false => past.between(count + 1.0),
                        true => {
                            let (first, part) = (count.floor() as usize, count.fract());
                            let [a, b, c] = [1, 2, 3].map(|more| past.back(first + more));
                            let bend = (c - 2.0 * b + a) / 2.0;
                            a + part * (b - a - bend + bend * part)
                        }
                    };
                    *sample = (now * gain + *late * late_gain) as f32;
                }
            }
        })
    }))
}

// ------------------------------------------------------------------- aphaser --

fn phaser(options: &Options) -> Result<Custom, String> {
    let in_gain = options.number("in_gain", 0.4, 0.0, 1.0)?;
    let out_gain = options.number("out_gain", 0.74, 0.0, 1e9)?;
    let delay = options.number("delay", 3.0, 0.0, 5.0)? / 1000.0;
    let decay = options.number("decay", 0.4, 0.0, 0.99)?;
    let speed = options.number("speed", 0.5, 0.1, 2.0)?;
    let is_straight = shape(options, "type", true)?;
    if in_gain > 1.0 - decay * decay || in_gain / (1.0 - decay) > 1.0 / out_gain {
        note!("`aphaser`: with these gains the sound can become too loud");
    }
    Ok(Custom::in_place(move |link| {
        let channels = link.channels();
        let longest = (delay * f64::from(link.rate) + 0.5) as usize;
        if longest == 0 {
            return Err(format!("`aphaser`: a delay of {} ms is less than a sample", delay * 1000.0));
        }
        let mut lanes = vec![Past::new(longest); channels];
        // Here it is a wave upside down that starts at its top, a quarter of it late.
        let mut turning = Turning::whole(f64::from(link.rate) / speed + 0.5);
        let quarter = turning.size as f64 / 4.0;
        turning.shift = (quarter + 0.5).floor() - quarter;
        Ok(move |samples: &mut [f32]| {
            for frame in samples.chunks_exact_mut(channels) {
                let wave = hill(turning.next(), is_straight);
                let count = (0.5 + (longest - 1) as f64 * wave).ceil() as usize;
                for (sample, past) in frame.iter_mut().zip(&mut lanes) {
                    let now = f64::from(*sample) * in_gain + past.back(count) * decay;
                    past.push(now);
                    *sample = (now * out_gain) as f32;
                }
            }
        })
    }))
}

// ------------------------------------------------------- tremolo and vibrato --

fn tremolo(options: &Options) -> Result<Custom, String> {
    let speed = options.number("f", 5.0, 0.1, 20_000.0)?;
    let depth = options.number("d", 0.5, 0.0, 1.0)?;
    Ok(Custom::in_place(move |link| {
        let channels = link.channels();
        // It is cut or goes on a little to have a whole number of samples.
        let mut turning = Turning::whole(Turning::size(speed, link.rate));
        turning.step = speed / f64::from(link.rate);
        Ok(move |samples: &mut [f32]| {
            for frame in samples.chunks_exact_mut(channels) {
                let gain = 1.0 - depth * hill(turning.next(), false);
                frame.iter_mut().for_each(|sample| *sample = (f64::from(*sample) * gain) as f32);
            }
        })
    }))
}

/// The longest delay of `vibrato` in seconds.
const VIBRATO: f64 = 0.005;

fn vibrato(options: &Options) -> Result<Custom, String> {
    let speed = options.number("f", 5.0, 0.1, 20_000.0)?;
    let depth = options.number("d", 0.5, 0.0, 1.0)?;
    Ok(Custom::in_place(move |link| {
        let channels = link.channels();
        let longest = (VIBRATO * f64::from(link.rate)).ceil().max(1.0);
        let mut lanes = vec![Past::new(longest as usize + 3); channels];
        let mut turning = Turning::low(Turning::size(speed, link.rate));
        Ok(move |samples: &mut [f32]| {
            for frame in samples.chunks_exact_mut(channels) {
                let wave = 1.0 - depth * hill(turning.next(), false);
                let count = 1.0 + (longest - 1.0) * wave;
                for (sample, past) in frame.iter_mut().zip(&mut lanes) {
                    let late = past.between(count);
                    past.push((*sample).into());
                    *sample = late as f32;
                }
            }
        })
    }))
}

// ----------------------------------------------------------------- apulsator --

#[derive(Clone, Copy)]
enum Pulse {
    Sine,
    Triangle,
    Square,
    SawUp,
    SawDown,
}

fn pulsator(options: &Options) -> Result<Custom, String> {
    let level = |name| options.number(name, 1.0, 0.015625, 64.0);
    let gain = level("level_in")? * level("level_out")?;
    let pulses = [
        ("sine", Pulse::Sine),
        ("0", Pulse::Sine),
        ("triangle", Pulse::Triangle),
        ("1", Pulse::Triangle),
        ("square", Pulse::Square),
        ("2", Pulse::Square),
        ("sawup", Pulse::SawUp),
        ("3", Pulse::SawUp),
        ("sawdown", Pulse::SawDown),
        ("4", Pulse::SawDown),
    ];
    let pulse = options.choice("mode", Pulse::Sine, &pulses)?;
    let amount = options.number("amount", 1.0, 0.0, 1.0)?;
    let offsets = [options.number("offset_l", 0.0, 0.0, 1.0)?, options.number("offset_r", 0.5, 0.0, 1.0)?];
    let width = options.number("width", 1.0, 0.0, 2.0)?.clamp(0.01, 1.99);
    let bpm = options.number("bpm", 120.0, 30.0, 300.0)? / 60.0;
    let ms = 1000.0 / options.number("ms", 500.0, 10.0, 2000.0)?;
    let hz = options.number("hz", 2.0, 0.01, 100.0)?;
    let ways = [("bpm", bpm), ("0", bpm), ("ms", ms), ("1", ms), ("hz", hz), ("2", hz)];
    let speed = options.choice("timing", hz, &ways)?;
    let filter = Custom::in_place(move |link| {
        let (mut turned, step) = (0.0, speed / f64::from(link.rate));
        Ok(move |samples: &mut [f32]| {
            for frame in samples.as_chunks_mut::<2>().0 {
                for (sample, offset) in frame.iter_mut().zip(offsets) {
                    let at = ((turned / width).fract() + offset).fract();
                    let wave = match pulse {
                        Pulse::Sine => 0.5 + 0.5 * (TAU * at).sin(),
                        Pulse::Triangle if at < 0.25 => 0.5 + 2.0 * at,
                        Pulse::Triangle if at < 0.75 => 1.5 - 2.0 * at,
                        Pulse::Triangle => 2.0 * at - 1.5,
                        Pulse::Square if at < 0.5 => 0.0,
                        Pulse::Square => 1.0,
                        Pulse::SawUp => at,
                        Pulse::SawDown => 1.0 - at,
                    };
                    *sample = (f64::from(*sample) * gain * (1.0 - amount + amount * wave)) as f32;
                }
                turned = (turned + step) % 1.0;
            }
        })
    });
    Ok(filter.in_layout(ChannelLayout::Stereo))
}
