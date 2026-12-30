//! Filters that move pixels, look around them or change the order of pictures:
//! `zoompan`, `perspective`, `delogo`, `avgblur`, `edgedetect`, `random` and
//! others.

use std::collections::VecDeque;
use std::sync::Arc;

use lite_encoder::filter::{
    average_blur, crop, draw_edges, remove_logo, scroll, smart_blur, sobel, yuv_of, Between, Chance,
    Deband, Debander, LensCorrection, Matrix, Perspective, Picture, PixelFormat, Range, Sameness, Softness,
};
use lite_encoder::Error;

use super::more::{alone, each, Entry, Made, More, Want};
use super::stage::{Layer, Link, Samples, Shot, Stage, SECOND};
use super::colours::Colour;
use super::{named_size, rate, Names, Options, Resizer, BICUBIC};
use crate::expression::Expression;
use crate::run::Failure;

const fn entry(name: &'static str, options: &'static [Names], new: fn(&Options) -> Result<More, String>) -> Entry {
    Entry { name, options, has_enable: true, new }
}

/// Those that `enable` does not go with.
const fn whole(name: &'static str, options: &'static [Names], new: fn(&Options) -> Result<More, String>) -> Entry {
    Entry { name, options, has_enable: false, new }
}

pub const FILTERS: &[Entry] = &[
    whole("zoompan", &[&["zoom", "z"], &["x"], &["y"], &["d"], &["s"], &["fps"]], zoom_pan),
    entry("delogo", &[&["x"], &["y"], &["w"], &["h"], &["show"]], delogo),
    entry(
        "deband",
        &[
            &["1thr"], &["2thr"], &["3thr"], &["4thr"], &["range", "r"], &["direction", "d"],
            &["blur", "b"], &["coupling", "c"],
        ],
        deband,
    ),
    entry(
        "perspective",
        &[
            &["x0"], &["y0"], &["x1"], &["y1"], &["x2"], &["y2"], &["x3"], &["y3"],
            &["interpolation"], &["sense"], &["eval"],
        ],
        perspective,
    ),
    entry("lenscorrection", &[&["cx"], &["cy"], &["k1"], &["k2"], &["i"], &["fc"]], lens),
    whole("scroll", &[&["horizontal", "h"], &["vertical", "v"], &["hpos"], &["vpos"]], scrolling),
    entry(
        "smartblur",
        &[
            &["luma_radius", "lr"], &["luma_strength", "ls"], &["luma_threshold", "lt"],
            &["chroma_radius", "cr"], &["chroma_strength", "cs"], &["chroma_threshold", "ct"],
        ],
        soft,
    ),
    entry("avgblur", &[&["sizeX"], &["planes"], &["sizeY"]], average),
    entry("sobel", &[&["planes"], &["scale"], &["delta"]], sobel_edges),
    entry("edgedetect", &[&["high"], &["low"], &["mode"], &["planes"]], edges),
    whole("random", &[&["frames"], &["seed"]], random),
    whole("shuffleframes", &[&["mapping"]], shuffle),
    whole("framestep", &[&["step"]], every_nth),
    whole("mpdecimate", &[&["max"], &["keep"], &["hi"], &["lo"], &["frac"]], without_repeats),
];

/// The planes of a mask such as 7, where every bit stands for one.
fn planes(options: &Options) -> Result<[bool; 4], String> {
    let mask = options.number("planes", 15.0, 0.0, 15.0)? as u32;
    Ok(std::array::from_fn(|plane| mask >> plane & 1 == 1))
}

// ------------------------------------------------------------------ zoompan --

/// The names of `zoompan`, each at the place of its value.
const ZOOM_NAMES: [&str; 32] = [
    "in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "in", "on", "duration", "pduration",
    "in_time", "it", "out_time", "time", "ot", "frame", "zoom", "pzoom", "x", "px", "y", "py", "a",
    "sar", "dar", "hsub", "vsub", "z", "n", "t",
];

struct ZoomPan {
    /// The zoom, the corner and the number of pictures.
    zoom: Expression,
    corner: [Expression; 2],
    count: Expression,
    size: (u32, u32),
    rate: (u32, u32),
    values: [f64; ZOOM_NAMES.len()],
    /// The picture that goes on, and how often it still comes.
    now: Option<(Shot, u64)>,
    taken: u64,
    made: u64,
    resizers: Option<((u32, u32), [Resizer; 2])>,
    origin: i64,
}

fn zoom_pan(options: &Options) -> Result<More, String> {
    let of = |name, usual| options.expression(name, usual, &ZOOM_NAMES);
    let (zoom, corner, count) = (of("zoom", "1")?, [of("x", "0")?, of("y", "0")?], of("d", "90")?);
    let size = options.get("s").unwrap_or("hd720");
    let size = named_size(size)
        .or_else(|| {
            let (width, height) = size.split_once('x')?;
            Some((width.trim().parse().ok()?, height.trim().parse().ok()?))
        })
        .filter(|(width, height)| (1..=16384).contains(width) && (1..=16384).contains(height))
        .ok_or_else(|| options.wrong("s", "a size is like 1280x720 or hd720"))?;
    let rate = rate(options.get("fps").unwrap_or("25")).map_err(|e| options.wrong("fps", &e))?;
    let make = (zoom, corner, count);
    Ok(More::of_times(Want::Any, move |link, _| {
        let (width, height) = link.shape.size;
        let mut values = [0.0; ZOOM_NAMES.len()];
        let sides = [width, width, height, height, size.0, size.0, size.1, size.1];
        values.iter_mut().zip(sides).for_each(|(value, side)| *value = f64::from(side));
        let pixel = link.shape.pixels.map_or(1.0, |own| f64::from(own.width()) / f64::from(own.height()));
        let shape = f64::from(width) / f64::from(height);
        let sub = if link.samples == Samples::Yuv { 2.0 } else { 1.0 };
        values[24..29].copy_from_slice(&[shape, pixel, shape * pixel, sub, sub]);
        values[18] = 1.0;
        values[19] = 1.0;
        let (zoom, corner, count) = make.clone();
        let stage = ZoomPan {
            zoom,
            corner,
            count,
            size,
            rate,
            values,
            now: None,
            taken: 0,
            made: 0,
            resizers: None,
            origin: 0,
        };
        let shape = link.shape.scaled(size);
        let shape = super::Shape { pixels: link.shape.pixels, ..shape };
        let tick = f64::from(rate.1) / f64::from(rate.0);
        Ok((Box::new(stage), Link { shape, rate: Some(rate), unit: tick, tick, origin: 0, ..link }))
    }))
}

impl ZoomPan {
    fn time(&self, number: u64) -> i64 {
        let time = i128::from(number) * i128::from(self.rate.1) * i128::from(SECOND);
        self.origin + (time / i128::from(self.rate.0)) as i64
    }

    fn next(&mut self) -> Result<Option<Shot>, Failure> {
        let Some((shot, left)) = &mut self.now else {
            return Ok(None);
        };
        let mut made = shot.clone();
        *left -= 1;
        if *left == 0 {
            self.now = None;
        }
        let number = self.made;
        self.made += 1;
        made.time = self.time(number);
        let seconds = made.seconds();
        let own = &mut self.values;
        own[9] = number as f64;
        own[14..17].fill(seconds);
        own[31] = seconds;
        let zoom = self.zoom.of(own);
        let zoom = if zoom.is_nan() { 1.0 } else { zoom.clamp(1.0, 10.0) };
        (own[18], own[29]) = (zoom, zoom);
        let (iw, ih) = (own[0], own[2]);
        let (wide, high) = ((iw / zoom) as u32, (ih / zoom) as u32);
        // Either side can go by the other one.
        for side in [0, 1, 0] {
            let place = self.corner[side].of(own);
            let most = if side == 0 { iw - f64::from(wide) } else { ih - f64::from(high) };
            own[20 + 2 * side] = if place.is_nan() { 0.0 } else { place.clamp(0.0, most.max(0.0)) };
        }
        let (x, y) = (own[20], own[22]);
        own[17] += 1.0;
        let Some(layer) = &mut made.layer else {
            return Ok(Some(made));
        };
        let is_halved = layer.picture.format == PixelFormat::Yuv420p;
        let even = |own: f64| if is_halved { own as u32 & !1 } else { own as u32 };
        let area = ((wide.max(1), high.max(1)), (even(x), even(y)));
        let cut = |picture: &Picture| crop(picture, area.1 .0, area.1 .1, area.0 .0, area.0 .1);
        let size = self.size;
        let resizers = match &mut self.resizers {
            Some((size, resizers)) if *size == area.0 => resizers,
            other => {
                let half = |side: u32| side.div_ceil(2);
                let resizer = |size| Resizer::new(size, BICUBIC);
                let both = [resizer(size), resizer((half(size.0), half(size.1)))];
                &mut other.insert((area.0, both)).1
            }
        };
        let is_odd = [area.0 .0, area.0 .1, size.0, size.1].iter().any(|side| side % 2 == 1);
        let mut fit = |picture: &Picture| {
            let mut part = cut(picture)?;
            if part.format != PixelFormat::Yuv420p || !is_odd {
                return resizers[0].fit(&mut part).map(|()| part);
            }
            // Every plane fills the new picture, also where half a sample of
            // chroma is more than the picture has.
            let mut made = Picture::new(part.format, size.0, size.1)?;
            for plane in 0..3 {
                let (width, height) = part.format.plane_size(plane, part.width, part.height);
                let mut own = Picture::new(PixelFormat::Gray, width as u32, height as u32)?;
                own.planes[0].copy_from_slice(&part.planes[plane]);
                resizers[plane.min(1)].fit(&mut own)?;
                made.planes[plane].copy_from_slice(&own.planes[0]);
            }
            Ok::<_, Error>(made)
        };
        let picture = fit(&layer.picture)?;
        let alpha = layer.alpha.as_ref().map(fit).transpose()?;
        *layer = Arc::new(Layer { picture, alpha, palette: None });
        Ok(Some(made))
    }
}

impl Stage for ZoomPan {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        if self.taken == 0 {
            self.origin = shot.time;
        }
        let own = &mut self.values;
        own[8] = self.taken as f64;
        own[30] = self.taken as f64;
        own[12..14].fill(shot.seconds());
        own[17] = 0.0;
        // Every picture begins anew, and knows how the one before it ended.
        (own[19], own[21], own[23]) = (own[18], own[20], own[22]);
        (own[18], own[29], own[20], own[22]) = (1.0, 1.0, 0.0, 0.0);
        self.taken += 1;
        let before = own[10];
        let count = self.count.of(own);
        (own[11], own[10]) = (before, count);
        if !(1.0..=1e9).contains(&count) {
            let what = "`zoompan`: d is how many pictures come of one, and at least 1";
            return Err(Failure::usage(what));
        }
        self.now = Some((shot, count as u64));
        self.go_on(out).map(|_| ())
    }

    fn go_on(&mut self, out: &mut VecDeque<Shot>) -> Result<bool, Failure> {
        out.extend(self.next()?);
        Ok(self.now.is_some())
    }

    fn finish(&mut self, _: i64, _: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        Ok(self.time(self.made))
    }
}

// ----------------------------------------------------------------- around it --

fn delogo(options: &Options) -> Result<More, String> {
    let side = |name| options.number(name, -1.0, -1.0, 32768.0).map(|own| own as i64);
    let all = [side("x")?, side("y")?, side("w")?, side("h")?];
    let names = ["x", "y", "w", "h"];
    if let Some(at) = all.iter().zip(0..).position(|(own, at)| *own < i64::from(at > 1)) {
        return Err(options.wrong(names[at], "it has to be given"));
    }
    let [x, y, w, h] = all.map(|own| own as u32);
    let shows = options.flag("show", false)?;
    Ok(More::same(Want::Planes, move |layer| {
        remove_logo(&mut layer.picture, (x, y, w, h), shows)
    }))
}

fn deband(options: &Options) -> Result<More, String> {
    let mut thresholds = [0; 4];
    for (own, name) in thresholds.iter_mut().zip(["1thr", "2thr", "3thr", "4thr"]) {
        *own = (options.number(name, 0.02, 0.00003, 0.5)? * 255.0) as i32;
    }
    let settings = Deband {
        thresholds,
        range: options.number("range", 16.0, f64::from(i32::MIN), f64::from(i32::MAX))? as i32,
        direction: {
            let turn = std::f64::consts::TAU;
            options.number("direction", turn, -turn, turn)? as f32
        },
        blurs: options.flag("blur", true)?,
        is_coupled: options.flag("coupling", false)?,
    };
    Ok(More::new(Want::Planes, move |link, _| {
        let (width, height) = link.shape.size;
        let debander = Debander::new(settings, width, height);
        Ok((alone(true, move |layer, _| debander.run(&mut layer.picture)), link))
    }))
}

fn average(options: &Options) -> Result<More, String> {
    let across = options.number("sizeX", 1.0, 1.0, 1024.0)? as usize;
    let down = options.number("sizeY", 0.0, 0.0, 1024.0)? as usize;
    let planes = planes(options)?;
    let down = if down == 0 { across } else { down };
    Ok(More::same(Want::Planes, move |layer| {
        average_blur(&mut layer.picture, planes, across, down)
    }))
}

fn soft(options: &Options) -> Result<More, String> {
    let luma = Softness {
        radius: options.number("luma_radius", 1.0, 0.1, 5.0)?,
        strength: options.number("luma_strength", 1.0, -1.0, 1.0)?,
        threshold: options.number("luma_threshold", 0.0, -30.0, 30.0)? as i32,
    };
    // Chroma is done as luma, if nothing is said about it.
    let chroma = Softness {
        radius: options.number("chroma_radius", luma.radius, 0.1, 5.0)?,
        strength: options.number("chroma_strength", luma.strength, -1.0, 1.0)?,
        threshold: options.number("chroma_threshold", f64::from(luma.threshold), -30.0, 30.0)? as i32,
    };
    Ok(More::same(Want::Yuv, move |layer| {
        for (plane, softness) in [luma, chroma, chroma].iter().enumerate() {
            smart_blur(&mut layer.picture, plane, softness)?;
        }
        Ok(())
    }))
}

fn sobel_edges(options: &Options) -> Result<More, String> {
    let planes = planes(options)?;
    let scale = options.number("scale", 1.0, 0.0, 65535.0)? as f32;
    let delta = options.number("delta", 0.0, -65535.0, 65535.0)? as f32;
    Ok(More::same(Want::Planes, move |layer| sobel(&mut layer.picture, planes, scale, delta)))
}

/// From luma to grey that goes from 0 to 255, and back.
fn grey_tables(is_full: bool) -> [[u8; 256]; 2] {
    let table = |make: fn(f64) -> f64| {
        std::array::from_fn(|own| if is_full { own as u8 } else { make(own as f64).round() as u8 })
    };
    [table(|own| (own - 16.0) * 255.0 / 219.0), table(|own| 16.0 + own * 219.0 / 255.0)]
}

fn edges(options: &Options) -> Result<More, String> {
    let limit = |name, usual| options.number(name, usual, 0.0, 1.0);
    let (high, low) = (limit("high", 50.0 / 255.0)?, limit("low", 20.0 / 255.0)?);
    if low > high {
        return Err(options.wrong("low", "it can't be more than `high`"));
    }
    let limits = ((low * 255.0 + 0.5) as u8, (high * 255.0 + 0.5) as u8);
    let planes = options.number("planes", 7.0, 0.0, 7.0)? as u32;
    let mode = options.choice("mode", 0, &[("wires", 0), ("colormix", 1), ("canny", 2)])?;
    let wants = if mode == 1 { Want::Rgb } else { Want::Yuv };
    Ok(More::new(wants, move |link, _| {
        let is_full = link.kind.range == Range::Full;
        let work = move |layer: &mut Layer, _| {
            let picture = &mut layer.picture;
            if mode == 0 {
                // White lines on black, found in grey from 0 to 255.
                let [there, back] = grey_tables(is_full);
                let luma = &mut picture.planes[0];
                luma.iter_mut().for_each(|own| *own = there[usize::from(*own)]);
                draw_edges(picture, 0, limits, false)?;
                picture.planes[0].iter_mut().for_each(|own| *own = back[usize::from(*own)]);
                picture.planes[1..].iter_mut().for_each(|plane| plane.fill(128));
                return Ok(());
            }
            for plane in (0..3).filter(|plane| planes >> plane & 1 == 1) {
                draw_edges(picture, plane, limits, mode == 1)?;
            }
            Ok(())
        };
        Ok((alone(true, work), link))
    }))
}

// ----------------------------------------------------------------- somewhere --

fn perspective(options: &Options) -> Result<More, String> {
    const NAMES: [&str; 4] = ["W", "H", "in", "on"];
    let of = |name, usual| options.expression(name, usual, &NAMES);
    let corners = [
        of("x0", "0")?, of("y0", "0")?, of("x1", "W")?, of("y1", "0")?,
        of("x2", "0")?, of("y2", "H")?, of("x3", "W")?, of("y3", "H")?,
    ];
    let list = [("linear", Between::Linear), ("0", Between::Linear), ("cubic", Between::Cubic), ("1", Between::Cubic)];
    let between = options.choice("interpolation", Between::Linear, &list)?;
    let senses = [("source", true), ("0", true), ("destination", false), ("1", false)];
    let is_source = options.choice("sense", true, &senses)?;
    let is_steady = options.choice("eval", true, &[("init", true), ("0", true), ("frame", false), ("1", false)])?;
    let remembers = !is_steady && corners.iter().any(|corner| corner.changes(&[]));
    Ok(More::new(Want::Any, move |link, _| {
        let size = link.shape.size;
        let corners = corners.clone();
        let at = move |number: f64| {
            let values = [f64::from(size.0), f64::from(size.1), number, number];
            let side = |at: usize| corners[at].of(&values);
            let all = [0, 2, 4, 6].map(|at| (side(at), side(at + 1)));
            Perspective::new(size, all, is_source, between)
        };
        let wrong = || "`perspective`: these corners are no area".to_string();
        let first = at(0.0).ok_or_else(wrong)?;
        let work = move |layer: &mut Layer, moment: super::more::Moment| {
            let own;
            let now = if is_steady {
                &first
            } else {
                own = at(moment.count as f64).ok_or_else(|| Error::Spec(wrong()))?;
                &own
            };
            layer.picture = now.run(&layer.picture)?;
            layer.alpha = layer.alpha.take().map(|alpha| now.run(&alpha)).transpose()?;
            Ok(())
        };
        Ok((if remembers { each(is_steady, work) } else { alone(is_steady, work) }, link))
    }))
}

fn lens(options: &Options) -> Result<More, String> {
    let list = [("nearest", Between::Nearest), ("0", Between::Nearest), ("bilinear", Between::Linear), ("1", Between::Linear)];
    let middle = (options.number("cx", 0.5, 0.0, 1.0)?, options.number("cy", 0.5, 0.0, 1.0)?);
    let bends = (options.number("k1", 0.0, -1.0, 1.0)?, options.number("k2", 0.0, -1.0, 1.0)?);
    let between = options.choice("i", Between::Nearest, &list)?;
    let colour = options.colour("fc", Colour::BLACK)?.rgb;
    Ok(More::new(Want::Planes, move |link, _| {
        let fill = match link.samples {
            Samples::Yuv => yuv_of(colour, Matrix::Bt601, Range::Limited).map_err(|e| e.to_string())?,
            _ => [colour[1], colour[2], colour[0]],
        };
        let lens = LensCorrection { middle, bends, between, fill };
        let work = move |layer: &mut Layer, _| {
            layer.picture = lens.run(&layer.picture)?;
            Ok(())
        };
        Ok((alone(true, work), link))
    }))
}

fn scrolling(options: &Options) -> Result<More, String> {
    let speed = |name| options.number(name, 0.0, -1.0, 1.0);
    let place = |name| options.number(name, 0.0, 0.0, 1.0);
    let speeds = (speed("horizontal")?, speed("vertical")?);
    let starts = (place("hpos")?, place("vpos")?);
    let start = |own: f64| if own > 0.0 { 1.0 - own } else { 0.0 };
    let starts = (start(starts.0), start(starts.1));
    let is_steady = speeds == (0.0, 0.0);
    Ok(More::new(Want::Any, move |link, _| {
        // Where the next picture starts, in samples. Adding them up as short
        // numbers is what ffmpeg does; anything finer is a sample off at times.
        let mut place: Option<(f32, f32)> = None;
        let mut count = 0;
        let work = move |layer: &mut Layer, moment: super::more::Moment| {
            let (width, height) = (layer.picture.width as f32, layer.picture.height as f32);
            let samples = |parts: (f64, f64)| (parts.0 as f32 * width, parts.1 as f32 * height);
            let (mut right, mut down) = place.unwrap_or_else(|| samples(starts));
            let step = samples(speeds);
            while count < moment.count {
                right = right % width + step.0;
                down = down % height + step.1;
                count += 1;
            }
            place = Some((right, down));
            let moved = |picture: &Picture| scroll(picture, right, down);
            layer.picture = moved(&layer.picture)?;
            layer.alpha = layer.alpha.as_ref().map(moved).transpose()?;
            Ok(())
        };
        Ok((each(is_steady, work), link))
    }))
}

// -------------------------------------------------------------- other orders --

/// Pictures of a buffer in any order.
struct Random {
    size: usize,
    chance: Chance,
    kept: Vec<Shot>,
    /// The times go on in their order.
    times: VecDeque<i64>,
}

fn random(options: &Options) -> Result<More, String> {
    let size = options.number("frames", 30.0, 2.0, 512.0)? as usize;
    let seed = options.number("seed", -1.0, -1.0, f64::from(u32::MAX))?;
    // Without one it is still the same every time: the film is read twice.
    let seed = if seed < 0.0 { 1 } else { seed as u64 };
    Ok(More::of_times(Want::Any, move |link, _| {
        let chance = Chance::new(seed);
        let stage = Random { size, chance, kept: Vec::new(), times: VecDeque::new() };
        Ok((Box::new(stage) as Box<dyn Stage>, link))
    }))
}

impl Random {
    fn one(&mut self) -> Option<Shot> {
        let time = self.times.pop_front()?;
        let place = self.chance.number() as usize % self.kept.len().max(1);
        Some(Shot { time, ..self.kept.swap_remove(place) })
    }
}

impl Stage for Random {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.times.push_back(shot.time);
        self.kept.push(shot);
        if self.kept.len() >= self.size {
            out.extend(self.one());
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        while !self.kept.is_empty() {
            out.extend(self.one());
        }
        Ok(end)
    }
}

/// Blocks of pictures, each in another order.
struct Shuffle {
    /// For every place the number of the picture, or none.
    order: Arc<[Option<usize>]>,
    kept: Vec<Shot>,
}

fn shuffle(options: &Options) -> Result<More, String> {
    let text = options.get("mapping").unwrap_or("0");
    let numbers: Vec<&str> = text.split(['|', ' ']).filter(|own| !own.is_empty()).collect();
    let mut order = Vec::with_capacity(numbers.len());
    for own in &numbers {
        let number: i64 = own.parse().map_err(|_| options.wrong("mapping", "it is like `0 2 1`"))?;
        if number >= numbers.len() as i64 || number < -1 {
            return Err(options.wrong("mapping", &format!("there is no picture `{own}` in a block")));
        }
        order.push(usize::try_from(number).ok());
    }
    if order.is_empty() {
        return Err(options.wrong("mapping", "it is like `0 2 1`"));
    }
    let order: Arc<[Option<usize>]> = order.into();
    Ok(More::of_times(Want::Any, move |link, _| {
        let stage = Shuffle { order: Arc::clone(&order), kept: Vec::new() };
        Ok((Box::new(stage) as Box<dyn Stage>, link))
    }))
}

impl Stage for Shuffle {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.kept.push(shot);
        if self.kept.len() == self.order.len() {
            for (place, number) in self.order.iter().enumerate() {
                let time = self.kept[place].time;
                out.extend(number.map(|number| Shot { time, ..self.kept[number].clone() }));
            }
            self.kept.clear();
        }
        Ok(())
    }
}

struct EveryNth {
    step: u64,
    count: u64,
}

fn every_nth(options: &Options) -> Result<More, String> {
    let step = options.number("step", 1.0, 1.0, f64::from(i32::MAX))? as u64;
    Ok(More::of_times(Want::Any, move |link: Link, _| -> Made {
        let rate = link.rate.and_then(|(pictures, seconds)| {
            Some((pictures, u32::try_from(u64::from(seconds) * step).ok()?))
        });
        let link = Link { rate, tick: link.tick * step as f64, unit: link.unit * step as f64, ..link };
        Ok((Box::new(EveryNth { step, count: 0 }), link))
    }))
}

impl Stage for EveryNth {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        if self.count.is_multiple_of(self.step) {
            out.push_back(shot);
        }
        self.count += 1;
        Ok(())
    }
}
// --------------------------------------------------------------- mpdecimate --

/// Leaves out pictures that are the same as the last one that was not.
struct WithoutRepeats {
    sameness: Sameness,
    /// So many in a row can go, if it is above 0. Below, so many pictures lie at
    /// least between two that go.
    most: i64,
    /// So many of the same go on before any is left out.
    spare: u64,
    last: Option<Arc<Layer>>,
    /// How many were left out since the last one that went on.
    gone: i64,
    /// How many went on since the last one that did not.
    stayed: i64,
    /// Those of them that count for `spare`.
    spared: u64,
}

fn without_repeats(options: &Options) -> Result<More, String> {
    let whole = |name, usual, least| options.number(name, usual, least, f64::from(i32::MAX));
    let most = whole("max", 0.0, f64::from(i32::MIN))? as i64;
    let spare = whole("keep", 0.0, 0.0)? as u64;
    let sameness = Sameness {
        most: whole("hi", 768.0, 0.0)? as u32,
        some: whole("lo", 320.0, 0.0)? as u32,
        part: options.number("frac", 0.33, 0.0, 1.0)?,
    };
    Ok(More::of_times(Want::Planes, move |link, _| {
        let start = WithoutRepeats { sameness, most, spare, last: None, gone: 0, stayed: 0, spared: 0 };
        Ok((Box::new(start) as Box<dyn Stage>, link))
    }))
}

impl WithoutRepeats {
    /// Whether this picture can be left out, going by those before it.
    fn may_go(&self) -> bool {
        let is_too_many = self.most > 0 && self.gone >= self.most;
        let is_too_soon = self.most < 0 && self.stayed < (-self.most - 1).max(1);
        !is_too_many && !is_too_soon && self.spared >= self.spare
    }
}

impl Stage for WithoutRepeats {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let is_same = match (&self.last, &shot.layer) {
            (Some(last), Some(now)) if self.may_go() => {
                Arc::ptr_eq(last, now) || self.sameness.holds(&last.picture, &now.picture)?
            }
            _ => false,
        };
        if is_same {
            self.gone += 1;
            self.stayed = 0;
            return Ok(());
        }
        // The first one that goes on after others did not is a new start.
        self.spared = if self.gone > 0 || self.last.is_none() { 0 } else { self.spared + 1 };
        self.gone = 0;
        self.stayed += 1;
        self.last.clone_from(&shot.layer);
        out.push_back(shot);
        Ok(())
    }

    fn looks_at_pictures(&self) -> bool {
        true
    }
}
