//! `-f lavfi`: pictures and sound that are made here instead of being read,
//! such as `color=black:s=1280x720:d=5` or `anullsrc`.
//!
//! `color`, `nullsrc`, `smptebars`, `sine`, `anullsrc` and `aevalsrc` give what
//! they give in ffmpeg. `testsrc` and `testsrc2` only look alike.

use std::time::Duration;

use lite_encoder::audio::format::SampleFormat;
use lite_encoder::audio::{NoiseColour, NoiseMaker};
use lite_encoder::demux::{Demuxer, PacketInfo};
use lite_encoder::filter::PixelFormat;
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::{InputArgs, TranscodeArgs};
use crate::expression::Expression;
use crate::filters::{self, Colour, Options};

const TRACK_ID: TrackId = TrackId(1);
/// Samples in a packet, as in ffmpeg.
const SAMPLES: u32 = 1024;
/// The variables of `aevalsrc`: the time, the number of the sample and the
/// rate.
const NAMES: [&str; 3] = ["t", "n", "s"];

type Known = &'static [&'static [&'static str]];

const COLOUR: Known =
    &[&["color", "c"], &["size", "s"], &["rate", "r"], &["duration", "d"], &["sar"]];
const PICTURES: Known = &[&["size", "s"], &["rate", "r"], &["duration", "d"], &["sar"]];

/// Every source with its options, in the order in which they can be given
/// without a name.
const SOURCES: &[(&str, Known)] = &[
    ("color", COLOUR),
    ("nullsrc", PICTURES),
    ("smptebars", PICTURES),
    ("testsrc", PICTURES),
    ("testsrc2", PICTURES),
    (
        "sine",
        &[&["frequency", "f"], &["beep_factor", "b"], &["sample_rate", "r"], &["duration", "d"]],
    ),
    (
        "anullsrc",
        &[
            &["channel_layout", "cl"],
            &["sample_rate", "r"],
            &["nb_samples", "n"],
            &["duration", "d"],
        ],
    ),
    (
        "aevalsrc",
        &[
            &["exprs"],
            &["nb_samples", "n"],
            &["sample_rate", "s"],
            &["duration", "d"],
            &["channel_layout", "c"],
        ],
    ),
    (
        "anoisesrc",
        &[
            &["sample_rate", "r"],
            &["amplitude", "a"],
            &["duration", "d"],
            &["color", "colour", "c"],
            &["seed", "s"],
            &["nb_samples", "n"],
            &["density"],
        ],
    ),
];

/// Something to look at or to listen to that no file holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Made {
    what: What,
    /// How many pictures or samples there are, if there is an end.
    count: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
enum What {
    Pictures { scene: Scene, size: (u32, u32), rate: (u32, u32) },
    Sound { wave: Wave, rate: u32, channels: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Scene {
    /// One colour, as luma and the two chromas.
    Plain([u8; 3]),
    Bars,
    Test,
    Test2,
}

#[derive(Debug, Clone, PartialEq)]
enum Wave {
    Silence,
    /// A tone, and one that sounds for a moment every second.
    Sine { frequency: f64, beep: f64 },
    /// One for every channel.
    Sums(Vec<Expression>),
    Noise { colour: NoiseColour, amplitude: f64, density: f64, seed: u64 },
}

impl Made {
    /// Whether there is a source of this name.
    pub fn is_known(name: &str) -> bool {
        SOURCES.iter().any(|(known, _)| *known == name)
    }

    pub fn new(text: &str) -> Result<Self, String> {
        let parts = filters::split(text, ',')?;
        // What changes nothing here is often written behind a source.
        let behind = parts.iter().skip(1).find(|part| {
            !matches!(part.trim(), "format=yuv420p" | "format=pix_fmts=yuv420p" | "null" | "anull")
        });
        if let Some(filter) = behind {
            return Err(format!(
                "`{}` can't stand behind a source here; filters go into -vf or -af",
                filter.trim()
            ));
        }
        let text = parts.first().map_or("", |part| part.trim());
        if text.contains(['[', ';']) {
            return Err("only one source at a time; every other one needs an -i of its own".into());
        }
        let (name, options) = match text.split_once('=') {
            Some((name, options)) => (name.trim(), Some(options)),
            None => (text, None),
        };
        Self::from_options(name, options)
    }

    pub fn from_options(name: &str, options: Option<&str>) -> Result<Self, String> {
        let Some((_, known)) = SOURCES.iter().find(|(known, _)| *known == name) else {
            let names: Vec<&str> = SOURCES.iter().map(|(name, _)| *name).collect();
            return Err(format!("there is no source `{name}`; there are {}", names.join(", ")));
        };
        let options = Options::new(name, known, options)?;
        let what = match name {
            "sine" | "anullsrc" | "aevalsrc" => Self::sound(name, &options)?,
            "anoisesrc" => Self::noise(&options)?,
            _ => Self::pictures(name, &options)?,
        };
        let mut made = Made { what, count: None };
        // Less than 0 is without end, as in ffmpeg.
        if let Some(seconds) = options.seconds("duration")?.filter(|seconds| *seconds >= 0.0) {
            made.count = Some(made.units(seconds));
        }
        Ok(made)
    }

    fn pictures(name: &str, options: &Options) -> Result<What, String> {
        let size = match options.get("size") {
            None => (320, 240),
            Some(text) => filters::named_size(text).ok_or_else(|| {
                options.wrong("size", &format!("`{text}` is not a size like 1280x720 or hd720"))
            })?,
        };
        let rate = match options.get("rate") {
            None => (25, 1),
            Some(text) => filters::rate(text).map_err(|e| options.wrong("rate", &e))?,
        };
        if options.get("sar").is_some_and(|sar| !matches!(sar, "1" | "1/1" | "1:1")) {
            return Err(options.wrong("sar", "the pixels are square; -vf setsar changes that"));
        }
        let scene = match name {
            "color" => Scene::Plain(yuv(options.colour("color", Colour::BLACK)?.rgb)),
            "nullsrc" => Scene::Plain([0; 3]),
            "smptebars" => Scene::Bars,
            "testsrc" => Scene::Test,
            _ => Scene::Test2,
        };
        Ok(What::Pictures { scene, size, rate })
    }

    fn sound(name: &str, options: &Options) -> Result<What, String> {
        let rate = options.number("sample_rate", 44_100.0, 1.0, 768_000.0)? as u32;
        options.number("nb_samples", f64::from(SAMPLES), 1.0, 1e9)?;
        let stated = match options.get("channel_layout") {
            None => None,
            Some("mono" | "1c" | "1") => Some(1),
            Some("stereo" | "2c" | "2") => Some(2),
            Some("5.1" | "5.1(side)") => Some(6),
            Some("7.1") => Some(8),
            Some(other) => {
                let reason = format!("`{other}` is not known; there are mono, stereo, 5.1, 7.1");
                return Err(options.wrong("channel_layout", &reason));
            }
        };
        let (wave, channels) = match name {
            "sine" => {
                let frequency = options.number("frequency", 440.0, 0.0, f64::MAX)?;
                let beep = options.number("beep_factor", 0.0, 0.0, f64::MAX)?;
                (Wave::Sine { frequency, beep: frequency * beep }, 1)
            }
            "anullsrc" => (Wave::Silence, stated.unwrap_or(2)),
            _ => {
                let text = options.get("exprs").ok_or("`aevalsrc` needs a sum such as sin(440*2*PI*t)")?;
                let sums = text.split('|').map(|text| Expression::new(text, &NAMES));
                let sums: Vec<_> =
                    sums.collect::<Result<_, _>>().map_err(|e| options.wrong("exprs", &e))?;
                let count = u8::try_from(sums.len()).ok().filter(|count| (1..=8).contains(count));
                let count = count.ok_or_else(|| options.wrong("exprs", "there are at most 8"))?;
                if stated.is_some_and(|stated| stated != count) {
                    return Err(options.wrong("exprs", "every channel needs one"));
                }
                (Wave::Sums(sums), count)
            }
        };
        Ok(What::Sound { wave, rate, channels })
    }

    fn noise(options: &Options) -> Result<What, String> {
        let colours = [
            ("white", NoiseColour::White),
            ("pink", NoiseColour::Pink),
            ("brown", NoiseColour::Brown),
            ("blue", NoiseColour::Blue),
            ("violet", NoiseColour::Violet),
            ("velvet", NoiseColour::Velvet),
        ];
        options.number("nb_samples", f64::from(SAMPLES), 1.0, 1e9)?;
        let seed = options.number("seed", -1.0, -1.0, f64::from(u32::MAX))?;
        let wave = Wave::Noise {
            colour: options.choice("color", NoiseColour::White, &colours)?,
            amplitude: options.number("amplitude", 1.0, 0.0, 1.0)?,
            density: options.number("density", 0.05, 0.0, 1.0)?,
            // Without one it is something else each time.
            seed: if seed < 0.0 {
                let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
                now.map_or(0, |time| time.as_nanos() as u64)
            } else {
                seed as u64
            },
        };
        let rate = options.number("sample_rate", 48_000.0, 15.0, 768_000.0)? as u32;
        Ok(What::Sound { wave, rate, channels: 1 })
    }

    pub fn is_sound(&self) -> bool {
        matches!(self.what, What::Sound { .. })
    }

    /// How many pictures or samples start in so many seconds.
    fn units(&self, seconds: f64) -> u64 {
        match self.what {
            // What a time such as 0.04 lacks for being exact makes no picture.
            What::Pictures { rate, .. } => {
                (seconds * f64::from(rate.0) / f64::from(rate.1) - 1e-6).ceil() as u64
            }
            What::Sound { rate, .. } => (seconds * f64::from(rate)).round() as u64,
        }
    }

    pub fn is_endless(&self) -> bool {
        self.count.is_none()
    }

    /// Make no more than is needed to have something at `time` as well.
    pub fn until(&mut self, time: Duration) {
        let count = self.units(time.as_secs_f64()).saturating_add(1);
        self.count = Some(self.count.map_or(count, |before| before.min(count)));
    }

    /// Make no more than the job takes, as far as its options say.
    pub fn limit(&mut self, args: &TranscodeArgs, input: &InputArgs) {
        let part = args.part_of(input);
        if part.end < Duration::MAX {
            self.until(part.end);
        }
        let What::Pictures { rate, .. } = self.what else {
            return;
        };
        if let Some(count) = args.pictures.count {
            let own = f64::from(rate.0) / f64::from(rate.1);
            let taken = filters::rate_of(&args.filters).or(args.output_frame_rate);
            let taken = taken.map_or(own, |rate| f64::from(rate.0) / f64::from(rate.1));
            // One more than needed, so that the last one has its length.
            let time = part.start.as_secs_f64() + (count as f64 + 1.0) / taken;
            self.until(Duration::try_from_secs_f64(time).unwrap_or(Duration::MAX));
        }
    }

    /// What a file with the same in it would be.
    pub fn container(&self) -> Container {
        match self.what {
            What::Pictures { .. } => Container::Y4m,
            What::Sound { .. } => Container::Wav,
        }
    }

    pub fn frame_rate(&self) -> (u32, u32) {
        match self.what {
            What::Pictures { rate, .. } => rate,
            What::Sound { .. } => (crate::args::DEFAULT_FRAME_RATE, 1),
        }
    }

    pub fn demuxer(&self) -> Box<dyn Demuxer> {
        let (codec, kind) = match self.what {
            What::Pictures { scene, size: (width, height), .. } => (
                Codec::RawVideo(scene.format()),
                TrackKind::Video { width, height, display: Default::default() },
            ),
            What::Sound { ref wave, rate, channels } => {
                (Codec::Pcm(wave.format()), TrackKind::Audio { sample_rate: rate, channels })
            }
        };
        Box::new(MadeDemuxer {
            track: Track { id: TRACK_ID, codec, kind, extra_data: Vec::new() },
            made: self.clone(),
            place: 0,
            still: None,
            noise: match self.what {
                What::Sound { wave: Wave::Noise { colour, amplitude, density, seed }, .. } => {
                    Some(NoiseMaker::new(colour, amplitude, density, seed))
                }
                _ => None,
            },
        })
    }
}

struct MadeDemuxer {
    track: Track,
    made: Made,
    /// The number of the next picture or sample.
    place: u64,
    /// A picture that doesn't change.
    still: Option<bytes::Bytes>,
    noise: Option<NoiseMaker>,
}

impl MadeDemuxer {
    fn picture(&mut self, number: u64) -> bytes::Bytes {
        if let Some(still) = &self.still {
            return still.clone();
        }
        let What::Pictures { scene, size, rate } = self.made.what else {
            return bytes::Bytes::new();
        };
        let data = bytes::Bytes::from(scene.draw(size, rate, number));
        if matches!(scene, Scene::Plain(_) | Scene::Bars) {
            self.still = Some(data.clone());
        }
        data
    }
}

impl Demuxer for MadeDemuxer {
    fn tracks(&self) -> &[Track] {
        std::slice::from_ref(&self.track)
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let left = self.made.count.unwrap_or(u64::MAX).saturating_sub(self.place);
        if left == 0 {
            return Ok(None);
        }
        let first = self.place;
        let (rate, count, size) = match &self.made.what {
            What::Pictures { scene, size, rate } => (*rate, 1, scene.format().size(*size)?),
            What::Sound { wave, rate, channels } => {
                let count = left.min(u64::from(SAMPLES));
                let size = count * u64::from(*channels) * wave.format().bytes() as u64;
                ((*rate, 1), count, size)
            }
        };
        let units = u128::from(first) * u128::from(rate.1) * 1_000_000_000;
        let nanos = units / u128::from(rate.0);
        let pts = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
        let info = PacketInfo { track: TRACK_ID, pts, keyframe: true, size };
        let data = match wants(&info) {
            false => Default::default(),
            true => match &self.made.what {
                What::Pictures { .. } => self.picture(first),
                What::Sound { wave, rate, channels } => match &mut self.noise {
                    Some(noise) => {
                        (0..count).flat_map(|_| noise.sample().to_le_bytes()).collect::<Vec<_>>().into()
                    }
                    None => wave.samples(*rate, *channels, first..first + count).into(),
                },
            },
        };
        self.place += count;
        Ok(Some(Packet { track: TRACK_ID, pts, keyframe: true, data }))
    }
}

trait RawSize {
    fn size(self, size: (u32, u32)) -> Result<u64, Error>;
}

impl RawSize for PixelFormat {
    fn size(self, (width, height): (u32, u32)) -> Result<u64, Error> {
        Ok(lite_encoder::filter::Picture::raw_size(self, width, height)? as u64)
    }
}

/// BT.601 with the limited range, which is what pictures without a word about
/// it are.
fn yuv([red, green, blue]: [u8; 3]) -> [u8; 3] {
    let sum = |weights: [f64; 3], zero: f64| {
        let parts = [red, green, blue].map(f64::from);
        let sum: f64 = parts.iter().zip(weights).map(|(part, weight)| part * weight).sum();
        (sum / 255.0 + zero).round() as u8
    };
    [
        sum([65.481, 128.553, 24.966], 16.0),
        sum([-37.797, -74.203, 112.0], 128.0),
        sum([112.0, -93.786, -18.214], 128.0),
    ]
}

/// The seven colours of the bars with three quarters of the full strength, in
/// the order in which they stand.
const BARS: [[u8; 3]; 7] = [
    [180, 128, 128],
    [162, 44, 142],
    [131, 156, 44],
    [112, 72, 58],
    [84, 184, 198],
    [65, 100, 212],
    [35, 212, 114],
];
/// What stands between the lower ones, and below them: -I, white, +Q, black and
/// what is just darker and just brighter than black.
const NEARLY_BLACK: [u8; 3] = [19, 128, 128];
const MINUS_I: [u8; 3] = [57, 156, 97];
const WHITE: [u8; 3] = [235, 128, 128];
const PLUS_Q: [u8; 3] = [44, 171, 147];
const BLACK: [u8; 3] = [16, 128, 128];
const DARKER: [u8; 3] = [7, 128, 128];
const BRIGHTER: [u8; 3] = [24, 128, 128];

/// The parts of the digits of a clock, from the top to the bottom and from the
/// left to the right.
const SEGMENTS: [[bool; 7]; 10] = {
    const O: bool = true;
    const X: bool = false;
    [
        [O, O, O, X, O, O, O],
        [X, X, O, X, X, O, X],
        [O, X, O, O, O, X, O],
        [O, X, O, O, X, O, O],
        [X, O, O, O, X, O, X],
        [O, O, X, O, X, O, O],
        [O, O, X, O, O, O, O],
        [O, X, O, X, X, O, X],
        [O, O, O, O, O, O, O],
        [O, O, O, O, X, O, O],
    ]
};

impl Scene {
    fn format(self) -> PixelFormat {
        match self {
            Scene::Plain(_) | Scene::Bars => PixelFormat::Yuv420p,
            Scene::Test | Scene::Test2 => PixelFormat::Rgb24,
        }
    }

    fn draw(self, (width, height): (u32, u32), rate: (u32, u32), number: u64) -> Vec<u8> {
        let second = number * u64::from(rate.1) / u64::from(rate.0);
        match self {
            Scene::Plain(colour) => planes((width, height), |_, _| colour),
            Scene::Bars => planes((width, height), |x, y| bar_at((width, height), x, y)),
            Scene::Test => pixels((width, height), |x, y| {
                test_at((width, height), (x, y), number, second)
            }),
            Scene::Test2 => pixels((width, height), |x, y| {
                test2_at((width, height), (x, y), number, second)
            }),
        }
    }
}

/// A 4:2:0 picture, where the chroma is that of the first of four pixels.
fn planes((width, height): (u32, u32), at: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let mut data = Vec::new();
    for (plane, step) in [(0, 1), (1, 2), (2, 2)] {
        for y in (0..height).step_by(step) {
            data.extend((0..width).step_by(step).map(|x| at(x, y)[plane]));
        }
    }
    data
}

fn pixels((width, height): (u32, u32), at: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let rows = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
    rows.flat_map(|(x, y)| at(x, y)).collect()
}

fn even(length: u32) -> u32 {
    length.next_multiple_of(2)
}

/// SMPTE's colour bars.
fn bar_at((width, height): (u32, u32), x: u32, y: u32) -> [u8; 3] {
    let bar = even(width.div_ceil(7));
    let upper = even(height * 2 / 3);
    let place = (x / bar).min(6) as usize;
    if y < upper {
        return BARS[place];
    }
    if y < upper + even(height / 12) {
        // The other way round, and every second one black.
        return if place.is_multiple_of(2) { BARS[6 - place] } else { NEARLY_BLACK };
    }
    let wide = even(bar * 5 / 4);
    let narrow = even(bar / 3);
    match x {
        _ if x < wide => MINUS_I,
        _ if x < 2 * wide => WHITE,
        _ if x < 3 * wide => PLUS_Q,
        _ if x < 5 * bar => BLACK,
        _ => match (x - 5 * bar) / narrow {
            0 => DARKER,
            2 => BRIGHTER,
            _ => BLACK,
        },
    }
}

/// The colours of the rainbow, for a place from 0 to 1 and further.
fn rainbow(place: f64) -> [u8; 3] {
    let place = place.rem_euclid(1.0) * 6.0;
    let part = |from: f64| {
        let distance = (place - from).rem_euclid(6.0);
        let distance = distance.min(6.0 - distance);
        ((2.0 - distance).clamp(0.0, 1.0) * 255.0) as u8
    };
    [part(0.0), part(2.0), part(4.0)]
}

/// Columns whose colours are the other way round in a circle, a rainbow that
/// moves, and the seconds.
fn test_at(
    (width, height): (u32, u32),
    (x, y): (u32, u32),
    number: u64,
    second: u64,
) -> [u8; 3] {
    if let Some(is_lit) = digit_at((width, height), (x, y), second) {
        return if is_lit { [255; 3] } else { [0; 3] };
    }
    if (height * 3 / 4..height * 7 / 8).contains(&y) {
        return rainbow((f64::from(x) + number as f64) / f64::from(width));
    }
    let column = x * 8 / width;
    let from_middle = |place: u32, side: u32| f64::from(place) + 0.5 - f64::from(side) / 2.0;
    let radius = f64::from(width + height) / 4.0;
    let is_inside = from_middle(x, width).hypot(from_middle(y, height)) < radius;
    let code = if is_inside { 7 - column } else { column };
    [0, 1, 2].map(|bit| if code >> bit & 1 == 1 { 255 } else { 0 })
}

/// Whether a part of the seconds is lit here, if they are here at all.
fn digit_at((width, height): (u32, u32), (x, y): (u32, u32), second: u64) -> Option<bool> {
    let unit = (width / 80).max(1);
    let right = width.saturating_sub(9 * unit);
    let top = (height / 2).checked_sub(13 * unit / 2)?;
    let (x, y) = (right.checked_sub(x + 1)? / unit, y.checked_sub(top)? / unit);
    let place = x / 8;
    let places = second.checked_ilog10().unwrap_or(0) + 1;
    if y >= 13 || x >= 8 * places - 1 {
        return None;
    }
    // One unit is left free between two of them.
    let Some(x) = 6u32.checked_sub(x % 8) else {
        return Some(false);
    };
    let digit = SEGMENTS[(second / 10u64.pow(place) % 10) as usize];
    let is_between = (1..6).contains(&x);
    let part = match (x, y) {
        (_, 0) if is_between => 0,
        (_, 6) if is_between => 3,
        (_, 12) if is_between => 6,
        (0, 1..=5) => 1,
        (6, 1..=5) => 2,
        (0, 7..=11) => 4,
        (6, 7..=11) => 5,
        _ => return Some(false),
    };
    Some(digit[part])
}

/// Six columns, a rainbow across them that moves, a square that moves, and the
/// seconds.
fn test2_at(
    (width, height): (u32, u32),
    (x, y): (u32, u32),
    number: u64,
    second: u64,
) -> [u8; 3] {
    if let Some(is_lit) = digit_at((width, height), (x, y), second) {
        return if is_lit { [255, 128, 0] } else { [0; 3] };
    }
    let step = u64::from((height / 60).max(1));
    let band = (u64::from(y) + 2 * u64::from(height)
        - u64::from(x) * u64::from(height) / (2 * u64::from(width)))
        .wrapping_sub(number % u64::from(height) * step)
        % u64::from(height);
    if band < u64::from(height / 16) {
        return rainbow(f64::from(x) / f64::from(width));
    }
    let side = u64::from((height / 12).max(1));
    let (across, down) = (number * step % u64::from(width), u64::from(height) * 3 / 4);
    if (across..across + side).contains(&x.into()) && (down..down + side).contains(&y.into()) {
        return [128; 3];
    }
    let column = x * 6 / width + 1;
    [0, 1, 2].map(|bit| if column >> bit & 1 == 1 { 255 } else { 0 })
}

impl Wave {
    fn format(&self) -> SampleFormat {
        match self {
            Wave::Silence | Wave::Sine { .. } => SampleFormat::S16,
            Wave::Sums(_) => SampleFormat::F64,
            Wave::Noise { .. } => SampleFormat::F32,
        }
    }

    fn samples(&self, rate: u32, channels: u8, range: std::ops::Range<u64>) -> Vec<u8> {
        match self {
            // The demuxer makes noise, which goes by what came before.
            Wave::Silence | Wave::Noise { .. } => {
                vec![0; (range.end - range.start) as usize * usize::from(channels) * 2]
            }
            Wave::Sine { frequency, beep } => range
                .flat_map(|n| sine(*frequency, *beep, rate, n).to_le_bytes())
                .collect(),
            Wave::Sums(sums) => range
                .flat_map(|n| {
                    let values = [n as f64 / f64::from(rate), n as f64, f64::from(rate)];
                    sums.iter().map(move |sum| sum.of(&values))
                })
                .flat_map(f64::to_le_bytes)
                .collect(),
        }
    }
}

/// An eighth of the full strength, and a quarter for the first 25th of every
/// second.
fn sine(frequency: f64, beep: f64, rate: u32, number: u64) -> i16 {
    // Only the part of a turn that is left counts, so that long tones stay
    // clean.
    let turn = |frequency: f64| {
        let whole = number / u64::from(rate);
        let part = (number % u64::from(rate)) as f64 / f64::from(rate);
        ((whole as f64 * frequency).fract() + part * frequency).fract() * std::f64::consts::TAU
    };
    let mut value = 4095.0 * turn(frequency).sin();
    if beep > 0.0 && number % u64::from(rate) < u64::from(rate / 25) {
        value += 8190.0 * turn(beep).sin();
    }
    value.round() as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn made(text: &str) -> Made {
        Made::new(text).unwrap()
    }

    fn packets(made: &Made) -> Vec<Packet> {
        let mut demuxer = made.demuxer();
        std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
    }

    #[test]
    fn a_colour_fills_pictures_as_long_as_it_is_asked_to() {
        // The numbers are those that ffmpeg gives.
        let red = packets(&made("color=red:s=64x48:r=30000/1001:d=0.5"));
        assert_eq!(red.len(), 15);
        assert_eq!(red[3].pts, Duration::from_nanos(100_100_000));
        assert!(red.iter().all(|packet| packet.data.len() == 64 * 48 * 3 / 2));
        let data = &red[14].data;
        assert_eq!((data[0], data[64 * 48], data[64 * 48 * 5 / 4]), (81, 90, 240));
        assert_eq!(yuv([0x33, 0x66, 0x99]), [95, 158, 102]);
        assert_eq!(yuv([0, 128, 0]), [81, 91, 81]);
        assert!(made("color=c=red").is_endless() && made("anullsrc=d=-1").is_endless());
        assert_eq!(made("color,format=yuv420p").frame_rate(), (25, 1));
    }

    #[test]
    fn bars_stand_where_they_do_in_ffmpeg() {
        let size = (640, 360);
        let edges = |y: u32| -> Vec<u32> {
            (1..size.0).filter(|&x| bar_at(size, x, y) != bar_at(size, x - 1, y)).collect()
        };
        assert_eq!(edges(0), [92, 184, 276, 368, 460, 552]);
        assert_eq!(edges(240), edges(0));
        assert_eq!(edges(270), [116, 232, 348, 460, 490, 520, 550]);
        let down: Vec<u32> = (1..360).filter(|&y| bar_at(size, 0, y) != bar_at(size, 0, y - 1)).collect();
        assert_eq!(down, [240, 270]);
    }

    #[test]
    fn a_tone_is_that_of_ffmpeg() {
        let tone: Vec<i16> = (0..12).map(|n| sine(440.0, 0.0, 44_100, n)).collect();
        let theirs = [0, 256, 511, 765, 1016, 1262, 1504, 1740, 1968, 2189, 2402, 2605];
        assert!(tone.iter().zip(theirs).all(|(a, b)| (a - b).abs() <= 1), "{tone:?}");
        // The beep of the first 25th of every second.
        let beep = |n| sine(1000.0, 4000.0, 48_000, n) - sine(1000.0, 0.0, 48_000, n);
        assert_eq!((beep(3), beep(1919) == 0, beep(1920), beep(48_003)), (8190, false, 0, 8190));
        // An hour later it is as clean as at the start.
        assert_eq!(sine(440.0, 0.0, 44_100, 3600 * 44_100 + 5), tone[5]);
        let sound = packets(&made("sine=d=0.1"));
        assert_eq!(sound.iter().map(|p| p.data.len() / 2).collect::<Vec<_>>(), [1024, 1024, 1024, 1024, 314]);
    }

    #[test]
    fn sums_make_a_channel_each() {
        let made = made("aevalsrc=t|n/s*2:s=1000:d=0.01");
        assert!(matches!(made.what, What::Sound { channels: 2, rate: 1000, .. }));
        let data = &packets(&made)[0].data;
        let values: Vec<f64> =
            data.as_chunks::<8>().0.iter().map(|bytes| f64::from_le_bytes(*bytes)).collect();
        assert_eq!((values.len(), values[18], values[19]), (20, 0.009, 0.018));
    }

    #[test]
    fn the_test_picture_counts_the_seconds() {
        let size = (320, 240);
        let lit = |second| {
            let all = (0..240).flat_map(|y| (0..320).map(move |x| (x, y)));
            all.filter(|&place| digit_at(size, place, second) == Some(true)).count()
        };
        // Sixteen pixels in a unit, five units in a part of a digit.
        assert_eq!((lit(0), lit(1), lit(8)), (6 * 80, 2 * 80, 7 * 80));
        assert_eq!(lit(10), lit(1) + lit(0));
        // No size is too small, or too narrow.
        for size in [(1, 1), (2, 200), (200, 2), (33, 17)] {
            for scene in [Scene::Bars, Scene::Test, Scene::Test2] {
                let length = lite_encoder::filter::Picture::raw_size(scene.format(), size.0, size.1);
                assert_eq!(scene.draw(size, (25, 1), 1_000).len(), length.unwrap(), "{size:?}");
            }
        }
    }

    #[test]
    fn what_no_source_can_do_is_an_error() {
        for (text, reason) in [
            ("mandelbrot", "there is no source"),
            ("color=nocolour", "not a colour"),
            ("color=s=0x5", "not a size"),
            ("testsrc=q=1", "no option `q`"),
            ("testsrc,hflip", "-vf"),
            ("sine[a];sine[b]", "one source"),
            ("aevalsrc", "needs a sum"),
            ("aevalsrc=t:c=stereo", "every channel"),
            ("anullsrc=cl=hexagonal", "hexagonal"),
            ("sine=r=0", "sample_rate"),
        ] {
            let error = Made::new(text).unwrap_err();
            assert!(error.contains(reason), "{text}: {error}");
        }
    }
}
