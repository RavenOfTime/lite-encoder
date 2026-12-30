//! Sound made visible: `showwaves`, `showwavespic`, `showspectrum` and
//! `showspectrumpic`.

use std::collections::VecDeque;
use std::sync::Arc;

use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::filter::{
    spectrum_colours, Picture, PixelFormat, SoundWindow, Spectrum, SpectrumColours,
    SpectrumLook, SpectrumScale, WaveCanvas, WaveLook, WaveMode, WaveScale, WaveSums,
};
use lite_encoder::media;
use lite_encoder::Error;

use super::flow::{Ports, Work, Worker};
use super::joints::Outlook;
use super::legend::{draw_legend, legend_corner, Legend};
use super::more::{JointEntry, Several, Want};
use super::stage::{Layer, Link, Samples, Shot, Sound, SoundLink, SECOND};
use super::{named_size, rate, Names, Options, Shape};
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::Failure;
use crate::say::caution;

const fn entry(name: &'static str, options: &'static [Names], new: fn(&Options) -> Result<Several, String>) -> JointEntry {
    JointEntry { name, options, has_enable: false, new }
}

pub const JOINTS: &[JointEntry] = &[
    entry(
        "showwaves",
        &[
            &["size", "s"], &["mode"], &["n"], &["rate", "r"], &["split_channels"], &["colors"],
            &["scale"], &["draw"],
        ],
        waves,
    ),
    entry(
        "showwavespic",
        &[&["size", "s"], &["split_channels"], &["colors"], &["scale"], &["draw"], &["filter"]],
        waves_picture,
    ),
    entry(
        "showspectrum",
        &[
            &["size", "s"], &["slide"], &["mode"], &["color"], &["scale"], &["fscale"],
            &["saturation"], &["win_func"], &["orientation"], &["overlap"], &["gain"], &["data"],
            &["rotation"], &["start"], &["stop"], &["fps"], &["legend"], &["drange"], &["limit"],
            &["opacity"],
        ],
        spectrum,
    ),
    entry(
        "showspectrumpic",
        &[
            &["size", "s"], &["mode"], &["color"], &["scale"], &["fscale"], &["saturation"],
            &["win_func"], &["orientation"], &["gain"], &["legend"], &["rotation"], &["start"],
            &["stop"], &["drange"], &["limit"], &["opacity"],
        ],
        spectrum_picture,
    ),
];

fn size(options: &Options, usual: (u32, u32)) -> Result<(u32, u32), String> {
    let Some(text) = options.get("size") else {
        return Ok(usual);
    };
    let written = |text: &str| {
        let (width, height) = text.split_once('x')?;
        Some((width.trim().parse().ok()?, height.trim().parse().ok()?))
    };
    match named_size(text).or_else(|| written(text)) {
        Some(size) if size.0 > 0 && size.1 > 0 && size.0.max(size.1) <= 16384 => Ok(size),
        _ => Err(options.wrong("size", "a size is like 1280x720 or hd720")),
    }
}

/// What is known about pictures that are drawn, in red, green and blue.
fn link(size: (u32, u32), rate: (u32, u32), has_alpha: bool) -> Link {
    let colour = media::Colour::default();
    let tick = f64::from(rate.1) / f64::from(rate.0);
    Link {
        shape: Shape { size, pixels: None },
        colour,
        kind: YuvKind::of_video(colour, size.1),
        samples: Samples::Rgb,
        has_alpha,
        rate: Some(rate),
        unit: tick,
        tick,
        origin: 0,
    }
}

fn sound(name: &str, given: &[Outlook]) -> Result<SoundLink, String> {
    match given {
        [(AnyLink::Sound(link), _)] => Ok(*link),
        _ => Err(format!("`{name}` is for sound")),
    }
}

/// A picture of so many red, green and blue ones.
fn layer(size: (u32, u32), pixels: impl Iterator<Item = [u8; 3]>, alpha: Option<Picture>) -> Result<Layer, Error> {
    let mut picture = Picture::new(PixelFormat::Gbrp, size.0, size.1)?;
    let [green, blue, red, ..] = &mut picture.planes[..] else {
        return Err(Error::Spec("red, green and blue are three planes".into()));
    };
    for (((r, g), b), own) in red.iter_mut().zip(green).zip(blue).zip(pixels) {
        [*r, *g, *b] = own;
    }
    Ok(Layer::new(picture, alpha))
}

fn shot(time: i64, layer: Option<Layer>) -> Shot {
    Shot { time, layer: layer.map(Arc::new), is_key: true, tags: None }
}

fn seconds(count: i64, rate: (u32, u32)) -> i64 {
    let nanos = i128::from(count) * i128::from(rate.1) * i128::from(SECOND);
    (nanos / i128::from(rate.0.max(1))) as i64
}

// -------------------------------------------------------------------- waves --

/// The colours that ffmpeg gives the channels.
const WAVE_COLOURS: &str = "red|green|blue|yellow|orange|lime|pink|magenta|brown";

fn wave_look(options: &Options, mode: WaveMode) -> Result<WaveLook, String> {
    let (width, height) = size(options, (600, 240))?;
    let scales = [
        ("lin", WaveScale::Linear), ("0", WaveScale::Linear), ("log", WaveScale::Logarithmic),
        ("1", WaveScale::Logarithmic), ("sqrt", WaveScale::SquareRoot), ("2", WaveScale::SquareRoot),
        ("cbrt", WaveScale::CubicRoot), ("3", WaveScale::CubicRoot),
    ];
    let colours = options.get("colors").unwrap_or(WAVE_COLOURS).split('|').map(|text| {
        super::colours::Colour::parse(text.trim()).map(|own| own.rgb).map_err(|e| options.wrong("colors", &e))
    });
    let draws = [("scale", false), ("0", false), ("full", true), ("1", true)];
    Ok(WaveLook {
        width: width as usize,
        height: height as usize,
        mode,
        scale: options.choice("scale", WaveScale::Linear, &scales)?,
        colours: colours.collect::<Result<_, _>>()?,
        is_split: options.flag("split_channels", false)?,
        is_full: options.choice("draw", false, &draws)?,
    })
}

fn wave_layer(look: &WaveLook, pixels: &[u8]) -> Result<Layer, Error> {
    let size = (look.width as u32, look.height as u32);
    let mut alpha = Picture::new(PixelFormat::Gray, size.0, size.1)?;
    let pixels = pixels.as_chunks::<4>().0;
    alpha.planes[0].iter_mut().zip(pixels).for_each(|(own, pixel)| *own = pixel[3]);
    layer(size, pixels.iter().map(|own| [own[0], own[1], own[2]]), Some(alpha))
}

/// All of a sound in one picture.
struct WavesPicture {
    look: WaveLook,
    channels: usize,
    sums: WaveSums,
    peaks: bool,
    is_real: bool,
}

fn waves_picture(options: &Options) -> Result<Several, String> {
    let look = wave_look(options, WaveMode::Centred)?;
    let filters = [("average", false), ("0", false), ("peak", true), ("1", true)];
    let peaks = options.choice("filter", false, &filters)?;
    Ok(Several::new(vec![(Kind::Audio, Want::Any)], vec![Kind::Video], move |given, spot| {
        let channels = sound("showwavespic", given)?.channels();
        let size = (look.width as u32, look.height as u32);
        let sums = WaveSums::new(channels, look.width);
        let worker = WavesPicture { look: look.clone(), channels, sums, peaks, is_real: spot.is_real };
        let made = AnyLink::Pictures(link(size, (25, 1), true));
        Ok((Box::new(worker), vec![(made, given[0].1)]))
    }))
}

impl Worker for WavesPicture {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if let Some(sound) = ports.input(0).pop::<Sound>() {
            if self.is_real {
                self.sums.add(&sound.samples);
            }
            return Ok(Work::Some);
        }
        if ports.input(0).end.is_none() {
            return Ok(Work::Needs(0));
        }
        let mut made = None;
        if self.is_real {
            let mut canvas = WaveCanvas::new(self.look.clone(), self.channels);
            if !self.sums.draw(&mut canvas, self.peaks) {
                caution!("`showwavespic`: there are fewer samples than columns, so the picture is empty");
            }
            made = Some(wave_layer(&self.look, &canvas.pixels)?);
        }
        ports.output(0).push(shot(0, made));
        ports.output(0).end = Some(SECOND / 25);
        Ok(Work::Done)
    }
}

/// The samples of all channels in turn, of which some are kept.
struct Kept {
    channels: usize,
    samples: VecDeque<f32>,
    /// The number of the first one that is kept, for each channel.
    start: i64,
    /// How many there have been of each channel.
    count: i64,
}

impl Kept {
    /// With so much silence in front.
    fn new(channels: usize, silence: usize) -> Self {
        let samples = std::iter::repeat_n(0.0, silence * channels).collect();
        Kept { channels, samples, start: -(silence as i64), count: 0 }
    }

    fn add(&mut self, samples: &[f32]) {
        self.samples.extend(samples);
        self.count += (samples.len() / self.channels) as i64;
    }

    /// What comes before this sample is of no more use.
    fn forget(&mut self, sample: i64) {
        let more = (sample - self.start).clamp(0, (self.samples.len() / self.channels) as i64);
        self.samples.drain(..more as usize * self.channels);
        self.start += more;
    }

    /// Silence stands for what is not there.
    fn get(&self, sample: i64, channel: usize) -> f32 {
        let at = usize::try_from(sample - self.start).ok();
        at.and_then(|at| self.samples.get(at * self.channels + channel)).copied().unwrap_or(0.0)
    }
}

/// Sound as it goes by.
struct Waves {
    look: WaveLook,
    canvas: WaveCanvas,
    channels: usize,
    /// Samples in each column.
    share: usize,
    /// Samples from one picture to the next, as a fraction.
    step: (u64, u64),
    rate: (u32, u32),
    kept: Kept,
    made: i64,
    is_real: bool,
}

fn waves(options: &Options) -> Result<Several, String> {
    let modes = [
        ("point", WaveMode::Point), ("0", WaveMode::Point), ("line", WaveMode::Line),
        ("1", WaveMode::Line), ("p2p", WaveMode::Joined), ("2", WaveMode::Joined),
        ("cline", WaveMode::Centred), ("3", WaveMode::Centred),
    ];
    let look = wave_look(options, options.choice("mode", WaveMode::Point, &modes)?)?;
    let given_rate = rate(options.get("rate").unwrap_or("25")).map_err(|e| options.wrong("rate", &e))?;
    let share = options.number("n", 0.0, 0.0, 1e6)? as u64;
    Ok(Several::new(vec![(Kind::Audio, Want::Any)], vec![Kind::Video], move |given, spot| {
        let from = sound("showwaves", given)?;
        let width = look.width as u64;
        let sound_rate = u64::from(from.rate);
        // Either `n` says how many samples a picture has, or the rate does.
        let step = match share {
            0 => (sound_rate * u64::from(given_rate.1), u64::from(given_rate.0)),
            share => (share * width, 1),
        };
        let rate = match share {
            0 => given_rate,
            share => {
                let whole = share * width;
                let goes_into = |own: &_| whole.is_multiple_of(*own) && sound_rate.is_multiple_of(*own);
                let common = (1..=whole.min(sound_rate)).rev().find(goes_into);
                let common = common.unwrap_or(1);
                ((sound_rate / common) as u32, (whole / common) as u32)
            }
        };
        let worker = Waves {
            canvas: WaveCanvas::new(look.clone(), from.channels()),
            look: look.clone(),
            channels: from.channels(),
            share: step.0.div_ceil(step.1 * width).max(1) as usize,
            step,
            rate,
            kept: Kept::new(from.channels(), 0),
            made: 0,
            is_real: spot.is_real,
        };
        let size = (look.width as u32, look.height as u32);
        Ok((Box::new(worker), vec![(AnyLink::Pictures(link(size, rate, true)), given[0].1)]))
    }))
}

impl Waves {
    /// How many samples so many pictures are, to the nearest one.
    fn samples(&self, pictures: i64) -> i64 {
        let (samples, per) = (i128::from(self.step.0), i128::from(self.step.1));
        ((i128::from(pictures) * samples + per / 2) / per) as i64
    }

    fn time(&self, count: i64) -> i64 {
        // ffmpeg is late by two pictures for each channel, less what one shows. For
        // stereo that is a tenth of a second, but films made with it look like that.
        let shown = (self.share * self.look.width) as f64 * self.step.1 as f64 / self.step.0 as f64;
        count - 1 + (2.0 * self.channels as f64 - shown).round() as i64
    }

    /// The picture for the sound up to `end`. As in ffmpeg it shows what was
    /// heard a little before.
    fn send(&mut self, end: i64, ports: &mut Ports) -> Result<(), Failure> {
        self.made += 1;
        let start = end - self.samples(2);
        let mut made = None;
        // As many samples as a column really stands for.
        let count = self.step.0 as f64 / self.step.1 as f64 / self.look.width as f64;
        if self.is_real {
            for column in 0..self.look.width {
                for at in 0..self.share {
                    let sample = start + (column * self.share + at) as i64;
                    for channel in 0..self.channels {
                        self.canvas.draw(column, channel, self.kept.get(sample, channel), count);
                    }
                }
            }
            made = Some(wave_layer(&self.look, &self.canvas.take())?);
        }
        let number = self.time(self.made);
        if number >= 0 {
            ports.output(0).push(shot(seconds(number, self.rate), made));
        }
        self.kept.forget(end - self.samples(2));
        Ok(())
    }
}

impl Worker for Waves {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if ports.output(0).is_closed {
            ports.input(0).close();
            return Ok(Work::Done);
        }
        let next = self.samples(self.made + 1);
        if self.kept.count >= next {
            self.send(next, ports)?;
            return Ok(Work::Some);
        }
        if let Some(sound) = ports.input(0).pop::<Sound>() {
            self.kept.add(&sound.samples);
            return Ok(Work::Some);
        }
        if ports.input(0).end.is_none() {
            return Ok(Work::Needs(0));
        }
        if self.kept.count > self.samples(self.made) {
            self.send(self.kept.count, ports)?;
        }
        ports.output(0).end = Some(seconds(self.time(self.made) + 1, self.rate).max(0));
        Ok(Work::Done)
    }
}

// ----------------------------------------------------------------- spectrum --

/// The settings that both kinds of pictures of a spectrum have.
#[derive(Clone)]
struct SpectrumPlan {
    size: (u32, u32),
    look: SpectrumLook,
    window: SoundWindow,
    /// Whether time goes down and not to the right.
    is_flat: bool,
    is_by_octaves: bool,
    /// The lowest and the highest frequency.
    band: Option<(f64, f64)>,
    has_legend: bool,
    limits: (f64, f64),
}

fn spectrum_plan(options: &Options, usual: SpectrumUsual) -> Result<SpectrumPlan, String> {
    let limits = (options.number("limit", 0.0, -100.0, 100.0)?, options.number("drange", 120.0, 10.0, 200.0)?);
    let decibels = SpectrumScale::Logarithmic { limit: limits.0, range: limits.1 };
    let scales = [
        ("lin", SpectrumScale::Root(1)), ("0", SpectrumScale::Root(1)), ("sqrt", SpectrumScale::Root(2)),
        ("1", SpectrumScale::Root(2)), ("cbrt", SpectrumScale::Root(3)), ("2", SpectrumScale::Root(3)),
        ("log", decibels), ("3", decibels), ("4thrt", SpectrumScale::Root(4)), ("4", SpectrumScale::Root(4)),
        ("5thrt", SpectrumScale::Root(5)), ("5", SpectrumScale::Root(5)),
    ];
    let scale = options.choice("scale", if usual.is_log { decibels } else { SpectrumScale::Root(2) }, &scales)?;
    let name = options.get("color").unwrap_or(usual.colours);
    let colours = spectrum_colours(name).ok_or_else(|| options.wrong("color", &format!("there is no `{name}`")))?;
    let window = options.choice("win_func", SoundWindow::Hann, &SoundWindow::NAMES)?;
    let band = (options.number("start", 0.0, 0.0, 1e9)?, options.number("stop", 0.0, 0.0, 1e9)?);
    let is_by_octaves = options.choice("fscale", false, &[("lin", false), ("0", false), ("log", true), ("1", true)])?;
    if band != (0.0, 0.0) {
        if is_by_octaves {
            return Err(options.wrong("fscale", "`log` with `start` or `stop` is not done yet"));
        }
        if band.1 <= band.0 {
            return Err(options.wrong("stop", "it has to be more than `start`"));
        }
    }
    if options.number("opacity", 1.0, 0.0, 10.0)? != 1.0 {
        return Err(options.wrong("opacity", "this is not done yet"));
    }
    let look = SpectrumLook {
        scale,
        colours,
        gain: options.number("gain", 1.0, 0.0, 128.0)?,
        saturation: options.number("saturation", 1.0, -10.0, 10.0)?,
        rotation: options.number("rotation", 0.0, -1.0, 1.0)?,
        is_split: options.choice("mode", false, &[("combined", false), ("0", false), ("separate", true), ("1", true)])?,
    };
    let flat = [("vertical", false), ("0", false), ("horizontal", true), ("1", true)];
    Ok(SpectrumPlan {
        size: size(options, usual.size)?,
        look,
        window,
        is_flat: options.choice("orientation", false, &flat)?,
        is_by_octaves,
        band: (band != (0.0, 0.0)).then_some(band),
        has_legend: options.flag("legend", usual.has_legend)?,
        limits,
    })
}

/// What counts if nothing else is said.
struct SpectrumUsual {
    size: (u32, u32),
    colours: &'static str,
    is_log: bool,
    has_legend: bool,
}

/// Makes the lines of a spectrum, one after the other in time.
struct Drawer {
    plan: SpectrumPlan,
    spectrum: Spectrum,
    rate: u32,
    /// Frequencies of each channel, and the parts of them that are drawn.
    loud: Vec<Vec<f64>>,
    added: u32,
}

impl Drawer {
    fn new(plan: &SpectrumPlan, link: SoundLink) -> Result<Self, String> {
        let channels = link.channels();
        // How many pixels there are for the frequencies of one channel.
        let across = if plan.is_flat { plan.size.0 } else { plan.size.1 } as usize;
        let rows = if plan.look.is_split { across / channels } else { across };
        if rows == 0 {
            return Err("the picture is too small for so many channels".into());
        }
        let length = 2 * rows;
        let (first, step) = match plan.band {
            None => (0.0, 1.0 / length as f64),
            Some((low, high)) => {
                let rate = f64::from(link.rate);
                (low / rate, (high - low) / rate / (rows.max(2) - 1) as f64)
            }
        };
        let spectrum = Spectrum::new(plan.window, length, rows, first, step);
        let loud = vec![vec![0.0; rows]; channels];
        Ok(Drawer { plan: plan.clone(), spectrum, rate: link.rate, loud, added: 0 })
    }

    fn length(&self) -> usize {
        self.spectrum.length()
    }

    /// Add the piece of the sound that ends at `end`.
    fn add(&mut self, kept: &Kept, end: i64) {
        let start = end - self.length() as i64;
        for (channel, loud) in self.loud.iter_mut().enumerate() {
            let samples = (start..end).map(|sample| kept.get(sample, channel));
            self.spectrum.add(samples, loud);
        }
        self.added += 1;
    }

    /// The colours for the mean of what was added, from the lowest frequency on.
    fn line(&mut self) -> Vec<[u8; 3]> {
        let share = 1.0 / f64::from(self.added.max(1));
        for loud in &mut self.loud {
            loud.iter_mut().for_each(|own| *own *= share);
        }
        let octaves = self.plan.is_by_octaves.then_some(f64::from(self.rate) / 2.0);
        let colours = self.plan.look.colours(&self.loud, self.spectrum.power, octaves);
        self.loud.iter_mut().for_each(|loud| loud.fill(0.0));
        self.added = 0;
        colours
    }
}

/// A picture that lines are put into.
struct Sheet {
    size: (usize, usize),
    is_flat: bool,
    pixels: Vec<[u8; 3]>,
}

impl Sheet {
    fn new(plan: &SpectrumPlan) -> Self {
        let size = (plan.size.0 as usize, plan.size.1 as usize);
        Sheet { size, is_flat: plan.is_flat, pixels: vec![[0; 3]; size.0 * size.1] }
    }

    /// How many lines it has.
    fn lines(&self) -> usize {
        if self.is_flat { self.size.1 } else { self.size.0 }
    }

    fn set(&mut self, line: usize, colours: &[[u8; 3]]) {
        let (width, height) = self.size;
        for (at, colour) in colours.iter().enumerate() {
            // Low frequencies are at the bottom, or on the left.
            let place = if self.is_flat { line * width + at } else { (height - 1 - at) * width + line };
            self.pixels[place] = *colour;
        }
    }

    /// Move everything by one line, `back` in time or forward.
    fn slide(&mut self, back: bool) {
        let (width, height) = self.size;
        if self.is_flat {
            let whole = width * height;
            if back {
                self.pixels.copy_within(width.., 0);
            } else {
                self.pixels.copy_within(..whole - width, width);
            }
            return;
        }
        for row in self.pixels.chunks_mut(width) {
            if back {
                row.copy_within(1.., 0);
            } else {
                row.copy_within(..width - 1, 1);
            }
        }
    }
}

/// The picture of a sheet, with a frame and words around it if they are wanted.
fn finished(sheet: &Sheet, plan: &SpectrumPlan, about: &Legend) -> Result<Layer, Error> {
    if !plan.has_legend {
        return layer(plan.size, sheet.pixels.iter().copied(), None);
    }
    let size = whole_size(plan, about.rate);
    let mut pixels = vec![[0; 3]; size.0 as usize * size.1 as usize];
    let (left, top) = legend_corner(about.rate);
    for (y, row) in sheet.pixels.chunks(sheet.size.0).enumerate() {
        pixels[(y + top) * size.0 as usize + left..][..row.len()].copy_from_slice(row);
    }
    draw_legend(&mut pixels, size.0 as usize, about, |level| plan.look.sample(level));
    layer(size, pixels.into_iter(), None)
}

fn whole_size(plan: &SpectrumPlan, rate: u32) -> (u32, u32) {
    let (left, top) = legend_corner(rate);
    match plan.has_legend {
        true => (plan.size.0 + 2 * left as u32, plan.size.1 + 2 * top as u32),
        false => plan.size,
    }
}

fn legend_of(plan: &SpectrumPlan, link: SoundLink, seconds: f64) -> Legend {
    Legend {
        size: (plan.size.0 as usize, plan.size.1 as usize),
        is_flat: plan.is_flat,
        parts: if plan.look.is_split { link.channels() } else { 1 },
        band: plan.band.unwrap_or((0.0, f64::from(link.rate) / 2.0)),
        is_by_octaves: plan.is_by_octaves,
        seconds,
        decibels: matches!(plan.look.scale, SpectrumScale::Logarithmic { .. }).then_some(plan.limits),
        rate: link.rate,
        channels: link.channels(),
        has_scale: !matches!(plan.look.colours, SpectrumColours::ByChannel) || link.channels() == 1,
    }
}

/// All of a sound in one picture.
struct SpectrumPicture {
    link: SoundLink,
    drawer: Drawer,
    kept: Kept,
    is_real: bool,
}

fn spectrum_picture(options: &Options) -> Result<Several, String> {
    let usual = SpectrumUsual { size: (4096, 2048), colours: "intensity", is_log: true, has_legend: true };
    let plan = spectrum_plan(options, usual)?;
    Ok(Several::new(vec![(Kind::Audio, Want::Any)], vec![Kind::Video], move |given, spot| {
        let from = sound("showspectrumpic", given)?;
        let drawer = Drawer::new(&plan, from)?;
        let kept = Kept::new(from.channels(), 0);
        let made = AnyLink::Pictures(link(whole_size(&plan, from.rate), (25, 1), false));
        let worker = SpectrumPicture { link: from, drawer, kept, is_real: spot.is_real };
        Ok((Box::new(worker), vec![(made, given[0].1)]))
    }))
}

impl SpectrumPicture {
    fn draw(&mut self) -> Result<Layer, Error> {
        let plan = self.drawer.plan.clone();
        let mut sheet = Sheet::new(&plan);
        let lines = sheet.lines();
        let count = self.kept.count as f64;
        // Each line is the mean of as many pieces as it takes for them to
        // reach each other.
        let share = count / lines as f64;
        let pieces = (share / self.drawer.length() as f64).ceil().max(1.0) as usize;
        let step = share / pieces as f64;
        for line in 0..lines {
            for piece in 0..pieces {
                let number = (line * pieces + piece + 1) as f64;
                self.drawer.add(&self.kept, (number * step).round() as i64);
            }
            sheet.set(line, &self.drawer.line());
        }
        let about = legend_of(&plan, self.link, count / f64::from(self.link.rate));
        finished(&sheet, &plan, &about)
    }
}

impl Worker for SpectrumPicture {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if let Some(sound) = ports.input(0).pop::<Sound>() {
            if self.is_real {
                self.kept.add(&sound.samples);
            }
            return Ok(Work::Some);
        }
        if ports.input(0).end.is_none() {
            return Ok(Work::Needs(0));
        }
        let made = if self.is_real { Some(self.draw()?) } else { None };
        ports.output(0).push(shot(0, made));
        ports.output(0).end = Some(SECOND / 25);
        Ok(Work::Done)
    }
}

/// Where the next line goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slide {
    /// Behind the last one, and at the end again from the start.
    Replace,
    /// To the end, and all others move on.
    Scroll,
    /// A picture is shown once it is full.
    Whole,
    /// To the start.
    FromStart,
    /// Before the last one.
    ReplaceBack,
}

/// The spectrum of sound as it goes by.
struct Spectra {
    drawer: Drawer,
    sheet: Sheet,
    kept: Kept,
    slide: Slide,
    /// Samples from one line to the next.
    step: usize,
    rate: (u32, u32),
    lines: i64,
    /// The number of the last picture that went out.
    last: Option<i64>,
    about: Legend,
    is_real: bool,
}

fn spectrum(options: &Options) -> Result<Several, String> {
    let usual = SpectrumUsual { size: (640, 512), colours: "channel", is_log: false, has_legend: false };
    let plan = spectrum_plan(options, usual)?;
    let slides = [
        ("replace", Slide::Replace), ("0", Slide::Replace), ("scroll", Slide::Scroll), ("1", Slide::Scroll),
        ("fullframe", Slide::Whole), ("2", Slide::Whole), ("rscroll", Slide::FromStart),
        ("3", Slide::FromStart), ("lreplace", Slide::ReplaceBack), ("4", Slide::ReplaceBack),
    ];
    let slide = options.choice("slide", Slide::Replace, &slides)?;
    let overlap = match options.number("overlap", 0.0, 0.0, 1.0)? {
        // All of it would never come to an end. It stands for what is usual.
        1.0 => plan.window.usual_overlap(),
        overlap => overlap,
    };
    options.choice("data", (), &[("magnitude", ()), ("0", ())])?;
    let given_rate = match options.get("fps") {
        None | Some("auto") => None,
        Some(text) => Some(rate(text).map_err(|e| options.wrong("fps", &e))?),
    };
    Ok(Several::new(vec![(Kind::Audio, Want::Any)], vec![Kind::Video], move |given, spot| {
        let from = sound("showspectrum", given)?;
        let drawer = Drawer::new(&plan, from)?;
        let sheet = Sheet::new(&plan);
        let step = ((drawer.length() as f64 * (1.0 - overlap)) as usize).max(1);
        let whole = if slide == Slide::Whole { step * sheet.lines() } else { step };
        let rate = given_rate.unwrap_or((from.rate, whole as u32));
        let made = AnyLink::Pictures(link(whole_size(&plan, from.rate), rate, false));
        let span = (step * sheet.lines()) as f64 / f64::from(from.rate);
        let worker = Spectra {
            about: legend_of(&plan, from, span),
            kept: Kept::new(from.channels(), 0),
            drawer,
            sheet,
            slide,
            step,
            rate,
            lines: 0,
            last: None,
            is_real: spot.is_real,
        };
        Ok((Box::new(worker), vec![(made, given[0].1)]))
    }))
}

impl Spectra {
    /// The number of the picture in which a line is new.
    fn number(&self, line: i64) -> i64 {
        let parts = i128::from(line) * self.step as i128 * i128::from(self.rate.0);
        let whole = i128::from(self.kept_rate()) * i128::from(self.rate.1);
        ((parts + whole / 2) / whole) as i64
    }

    fn kept_rate(&self) -> u32 {
        self.about.rate
    }

    fn send(&mut self, number: i64, ports: &mut Ports) -> Result<(), Failure> {
        // Only one picture can be shown at a time.
        if self.last.is_some_and(|last| last >= number) {
            return Ok(());
        }
        self.last = Some(number);
        let made = match self.is_real {
            true => Some(finished(&self.sheet, &self.drawer.plan, &self.about)?),
            false => None,
        };
        ports.output(0).push(shot(seconds(number, self.rate), made));
        Ok(())
    }

    /// Draw the next line, and send the picture if it is time for one.
    fn draw(&mut self, ports: &mut Ports) -> Result<(), Failure> {
        let line = self.lines;
        self.lines += 1;
        let count = self.sheet.lines() as i64;
        let end = self.lines * self.step as i64;
        if self.is_real {
            self.drawer.add(&self.kept, end);
            let colours = self.drawer.line();
            let at = (line % count) as usize;
            let last = self.sheet.lines() - 1;
            match self.slide {
                Slide::Replace => self.sheet.set(at, &colours),
                Slide::ReplaceBack => self.sheet.set(last - at, &colours),
                Slide::Whole => {
                    if at == 0 {
                        self.sheet.pixels.fill([0; 3]);
                    }
                    self.sheet.set(at, &colours);
                }
                Slide::Scroll => {
                    self.sheet.slide(true);
                    self.sheet.set(last, &colours);
                }
                Slide::FromStart => {
                    self.sheet.slide(false);
                    self.sheet.set(0, &colours);
                }
            }
        }
        self.kept.forget(end + self.step as i64 - self.drawer.length() as i64);
        match self.slide {
            Slide::Whole if self.lines % count != 0 => Ok(()),
            Slide::Whole => self.send(self.number(self.lines - count), ports),
            _ => self.send(self.number(line), ports),
        }
    }
}

impl Worker for Spectra {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if ports.output(0).is_closed {
            ports.input(0).close();
            return Ok(Work::Done);
        }
        if self.kept.count >= (self.lines + 1) * self.step as i64 {
            self.draw(ports)?;
            return Ok(Work::Some);
        }
        if let Some(sound) = ports.input(0).pop::<Sound>() {
            self.kept.add(&sound.samples);
            return Ok(Work::Some);
        }
        if ports.input(0).end.is_none() {
            return Ok(Work::Needs(0));
        }
        if self.kept.count > self.lines * self.step as i64 {
            self.draw(ports)?;
        }
        let begun = self.lines % self.sheet.lines() as i64;
        if self.slide == Slide::Whole && begun != 0 {
            self.send(self.number(self.lines - begun), ports)?;
        }
        ports.output(0).end = Some(self.last.map_or(0, |last| seconds(last + 1, self.rate)));
        Ok(Work::Done)
    }
}
