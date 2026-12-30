//! Filters for grading, and those that look for one colour: `curves`, `lut`,
//! `lut3d`, `colorkey`, `colorbalance`, `vignette`, `noise` and others.

use lite_encoder::filter::{
    curve, exposure, levels, look_up, look_up_rgb, shade, yuv_of, ColourBalance, ColourCube, CurveKind,
    Grain, Interpolation, KeyColour, Matrix, NoiseMaker, Picture, Range, Table, Vibrance, Vignette,
    VignetteShape, Warmth,
};
use lite_encoder::Error;

use super::more::{alone, each, Entry, More, Want};
use super::stage::{Layer, Link, Samples};
use super::{Colour, Names, Options};
use crate::expression::Expression;

const COMPONENTS: &[Names] =
    &[&["c0"], &["c1"], &["c2"], &["c3"], &["y"], &["u"], &["v"], &["r"], &["g"], &["b"], &["a"]];

const fn entry(
    name: &'static str,
    options: &'static [Names],
    new: fn(&Options) -> Result<More, String>,
) -> Entry {
    Entry { name, options, has_enable: true, new }
}

pub const FILTERS: &[Entry] = &[
    entry(
        "curves",
        &[
            &["preset"],
            &["master", "m"],
            &["red", "r"],
            &["green", "g"],
            &["blue", "b"],
            &["all"],
            &["psfile"],
            &["interp"],
        ],
        curves,
    ),
    entry("lut", COMPONENTS, |options| tables(options, Want::Planes)),
    entry("lutyuv", COMPONENTS, |options| tables(options, Want::Yuv)),
    entry("lutrgb", COMPONENTS, |options| tables(options, Want::Rgb)),
    entry("lut3d", &[&["file"], &["interp"]], cube),
    entry("colorkey", &[&["color"], &["similarity"], &["blend"]], colour_key),
    entry("chromakey", &[&["color"], &["similarity"], &["blend"], &["yuv"]], chroma_key),
    entry("colorhold", &[&["color"], &["similarity"], &["blend"]], colour_hold),
    entry(
        "colorbalance",
        &[
            &["rs"],
            &["gs"],
            &["bs"],
            &["rm"],
            &["gm"],
            &["bm"],
            &["rh"],
            &["gh"],
            &["bh"],
            &["pl"],
        ],
        colour_balance,
    ),
    entry(
        "colorlevels",
        &[
            &["rimin"],
            &["gimin"],
            &["bimin"],
            &["aimin"],
            &["rimax"],
            &["gimax"],
            &["bimax"],
            &["aimax"],
            &["romin"],
            &["gomin"],
            &["bomin"],
            &["aomin"],
            &["romax"],
            &["gomax"],
            &["bomax"],
            &["aomax"],
            &["preserve"],
        ],
        colour_levels,
    ),
    entry("colortemperature", &[&["temperature"], &["mix"], &["pl"]], temperature),
    entry(
        "vibrance",
        &[
            &["intensity"],
            &["rbal"],
            &["gbal"],
            &["bbal"],
            &["rlum"],
            &["glum"],
            &["blum"],
            &["alternate"],
        ],
        vibrance,
    ),
    entry("exposure", &[&["exposure"], &["black"]], stops),
    entry(
        "vignette",
        &[&["angle", "a"], &["x0"], &["y0"], &["mode"], &["eval"], &["dither"], &["aspect"]],
        vignette,
    ),
    entry(
        "noise",
        &[
            &["all_seed"],
            &["all_strength", "alls"],
            &["all_flags", "allf"],
            &["c0_seed"],
            &["c0_strength", "c0s"],
            &["c0_flags", "c0f"],
            &["c1_seed"],
            &["c1_strength", "c1s"],
            &["c1_flags", "c1f"],
            &["c2_seed"],
            &["c2_strength", "c2s"],
            &["c2_flags", "c2f"],
        ],
        noise,
    ),
];

// ------------------------------------------------------------------- curves --

/// The points of the presets: for red, green and blue, or once for all.
const PRESETS: &[(&str, &[&str])] = &[
    ("none", &[]),
    (
        "color_negative",
        &[
            "0.129/1 0.466/0.498 0.725/0",
            "0.109/1 0.301/0.498 0.517/0",
            "0.098/1 0.235/0.498 0.423/0",
        ],
    ),
    (
        "cross_process",
        &[
            "0/0 0.25/0.156 0.501/0.501 0.686/0.745 1/1",
            "0/0 0.25/0.188 0.38/0.501 0.745/0.815 1/0.815",
            "0/0 0.231/0.094 0.709/0.874 1/1",
        ],
    ),
    ("darker", &["0/0 0.5/0.4 1/1"]),
    ("increase_contrast", &["0/0 0.149/0.066 0.831/0.905 0.905/0.98 1/1"]),
    ("lighter", &["0/0 0.4/0.5 1/1"]),
    ("linear_contrast", &["0/0 0.305/0.286 0.694/0.713 1/1"]),
    ("medium_contrast", &["0/0 0.286/0.219 0.639/0.643 1/1"]),
    ("negative", &["0/1 1/0"]),
    ("strong_contrast", &["0/0 0.301/0.196 0.592/0.6 0.686/0.737 1/1"]),
    ("vintage", &["0/0.11 0.42/0.51 1/0.95", "0/0 0.50/0.48 1/1", "0/0.22 0.49/0.44 1/0.8"]),
];

/// `0/0 0.5/0.4 1/1`.
fn points(text: &str) -> Result<Vec<(f64, f64)>, String> {
    let point = |text: &str| -> Option<(f64, f64)> {
        let (x, y) = text.split_once('/')?;
        let side = |text: &str| text.parse().ok().filter(|own| (0.0..=1.0).contains(own));
        Some((side(x)?, side(y)?))
    };
    let points: Option<Vec<_>> = text.split_whitespace().map(point).collect();
    let points = points.filter(|points| points.windows(2).all(|pair| pair[0].0 < pair[1].0));
    points.ok_or_else(|| format!("`{text}` are not points like 0/0 0.5/0.4 1/1 from left to right"))
}

/// The curves of a file from Photoshop (`.acv`): all, red, green and blue. It
/// has numbers of two bytes: a version, how many curves there are, and for each
/// how many points and what comes out and goes in at each.
fn photoshop(data: &[u8]) -> Option<Vec<Vec<(f64, f64)>>> {
    let mut numbers = data.as_chunks::<2>().0.iter().map(|pair| u16::from_be_bytes(*pair));
    let mut next = || numbers.next();
    next()?;
    let count = next()?;
    let mut curves = Vec::new();
    for _ in 0..count.min(4) {
        let mut points = Vec::new();
        for _ in 0..next()? {
            let (y, x) = (next()?, next()?);
            points.push((f64::from(x.min(255)) / 255.0, f64::from(y.min(255)) / 255.0));
        }
        curves.push(points);
    }
    Some(curves)
}

fn curves(options: &Options) -> Result<More, String> {
    let presets: Vec<(&str, &[&str])> = PRESETS.to_vec();
    let preset = options.choice("preset", &[][..], &presets)?;
    let kinds = [("natural", CurveKind::Natural), ("pchip", CurveKind::Monotone)];
    let kind = options.choice("interp", CurveKind::Natural, &kinds)?;
    let given = |name: &str| -> Result<Option<Vec<(f64, f64)>>, String> {
        options.get(name).map(points).transpose().map_err(|e| options.wrong(name, &e))
    };
    let all = given("all")?;
    let mut parts = [given("red")?, given("green")?, given("blue")?];
    let mut master = given("master")?;
    if let Some(name) = options.get("psfile") {
        let data = std::fs::read(name)
            .map_err(|e| options.wrong("psfile", &format!("cannot read '{name}': {e}")))?;
        let curves = photoshop(&data)
            .ok_or_else(|| options.wrong("psfile", &format!("'{name}' is not such a file")))?;
        let mut curves = curves.into_iter();
        let own = curves.next();
        master = master.or(own);
        for part in &mut parts {
            let own = curves.next();
            *part = part.take().or(own);
        }
    }
    for (number, part) in parts.iter_mut().enumerate() {
        let usual = preset.get(number).or(preset.first()).map(|text| points(text)).transpose()?;
        *part = part.take().or(all.clone()).or(usual);
    }
    let table = |points: &Option<Vec<(f64, f64)>>| -> Result<Table, String> {
        let points = points.as_deref().unwrap_or(&[]);
        curve(points, kind).map_err(|e| e.to_string())
    };
    let after = table(&master)?;
    let mut tables = [table(&parts[0])?, table(&parts[1])?, table(&parts[2])?];
    for own in tables.as_flattened_mut() {
        *own = after[usize::from(*own)];
    }
    Ok(More::same(Want::Rgb, move |layer| look_up_rgb(&mut layer.picture, &tables)))
}

// ------------------------------------------------------------------- tables --

const TABLE_NAMES: [&str; 7] = ["w", "h", "val", "maxval", "minval", "negval", "clipval"];

/// The least and the most value of a plane, by its number.
fn ends(link: &Link, component: usize) -> (f64, f64) {
    match (link.samples, link.kind.range, component) {
        (Samples::Yuv, Range::Limited, 0) => (16.0, 235.0),
        (Samples::Yuv, Range::Limited, 1 | 2) => (16.0, 240.0),
        _ => (0.0, 255.0),
    }
}

/// The planes of a layer as red, green, blue and opacity, or as Y, U, V and
/// opacity.
fn components(layer: &mut Layer, samples: Samples) -> impl Iterator<Item = (usize, &mut Vec<u8>)> {
    let places = if samples == Samples::Yuv { [0, 1, 2] } else { [1, 2, 0] };
    let planes = places.into_iter().zip(&mut layer.picture.planes);
    planes.chain(layer.alpha.iter_mut().map(|alpha| (3, &mut alpha.planes[0])))
}

fn tables(options: &Options, wants: Want) -> Result<More, String> {
    let names: [&[&str]; 4] = match wants {
        Want::Yuv => [&["y", "c0"], &["u", "c1"], &["v", "c2"], &["a", "c3"]],
        Want::Rgb => [&["r", "c0"], &["g", "c1"], &["b", "c2"], &["a", "c3"]],
        _ => [&["c0", "y", "r"], &["c1", "u", "g"], &["c2", "v", "b"], &["c3", "a"]],
    };
    let mut expressions = Vec::with_capacity(4);
    for names in names {
        let name = names.iter().find(|name| options.get(name).is_some()).unwrap_or(&names[0]);
        // These go by the value and its ends.
        let text = options.get(name).unwrap_or("clipval");
        let text = ["gammaval", "gammaval709"].iter().fold(text.to_string(), |text, function| {
            text.replace(&format!("{function}("), &format!("{function}(val,minval,maxval,"))
        });
        let own = Expression::new(&text, &TABLE_NAMES).map_err(|e| options.wrong(name, &e))?;
        expressions.push(own);
    }
    Ok(More::new(wants, move |link, _| {
        let expressions = expressions.clone();
        let (width, height) = link.shape.size;
        let mut tables = Vec::with_capacity(4);
        for (component, expression) in expressions.iter().enumerate() {
            let (least, most) = ends(&link, component);
            let table: Table = std::array::from_fn(|value| {
                let value = value as f64;
                let clipped = value.clamp(least, most);
                let own = [f64::from(width), f64::from(height), value, most, least];
                let [w, h, v, max, min] = own;
                // What is behind the point is left out.
                expression.of(&[w, h, v, max, min, most + least - value.clamp(least, most), clipped])
                    as u8
            });
            tables.push(table);
        }
        let samples = link.samples;
        let stage = alone(true, move |layer, _| {
            for (component, plane) in components(layer, samples) {
                look_up(plane, &tables[component]);
            }
            Ok(())
        });
        Ok((stage, link))
    }))
}

fn cube(options: &Options) -> Result<More, String> {
    let kinds = [
        ("nearest", Interpolation::Nearest),
        ("trilinear", Interpolation::Trilinear),
        ("tetrahedral", Interpolation::Tetrahedral),
    ];
    let kind = options.choice("interp", Interpolation::Tetrahedral, &kinds)?;
    let name = options.get("file").ok_or_else(|| options.wrong("file", "say which one"))?;
    let is_cube = name.rsplit_once('.').is_some_and(|(_, end)| end.eq_ignore_ascii_case("cube"));
    if !is_cube {
        return Err(options.wrong("file", &format!("'{name}' is not a .cube file")));
    }
    let text = std::fs::read(name)
        .map_err(|e| options.wrong("file", &format!("cannot read '{name}': {e}")))?;
    let cube = ColourCube::parse(&String::from_utf8_lossy(&text))
        .map_err(|e| options.wrong("file", &format!("'{name}': {e}")))?;
    let cube = std::sync::Arc::new(cube);
    Ok(More::same(Want::Rgb, move |layer| cube.run(&mut layer.picture, kind)))
}

// --------------------------------------------------------------- one colour --

/// The colour to look for, how near others have to be, and the way out.
fn key(options: &Options) -> Result<KeyColour, String> {
    let colour = options.colour("color", Colour::BLACK)?.rgb.map(f32::from);
    let similarity = options.number("similarity", 0.01, 1e-5, 1.0)? as f32;
    let blend = options.number("blend", 0.0, 0.0, 1.0)? as f32;
    Ok(KeyColour { colour, similarity, blend })
}

fn colour_key(options: &Options) -> Result<More, String> {
    let key = key(options)?;
    Ok(More::same(Want::Rgb, move |layer| {
        layer.alpha = Some(key.alpha(&layer.picture)?);
        Ok(())
    })
    .see_through())
}

fn chroma_key(options: &Options) -> Result<More, String> {
    let mut key = key(options)?;
    let mut colour = options.colour("color", Colour::BLACK)?.rgb;
    if !options.flag("yuv", false)? {
        // By BT.601 in the full range, whatever the pictures have.
        colour = yuv_of(colour, Matrix::Bt601, Range::Full).map_err(|e| e.to_string())?;
    }
    key.colour = [f32::from(colour[1]), f32::from(colour[2]), 0.0];
    Ok(More::same(Want::Yuv, move |layer| {
        layer.alpha = Some(key.chroma_alpha(&layer.picture)?);
        Ok(())
    })
    .see_through())
}

fn colour_hold(options: &Options) -> Result<More, String> {
    let key = key(options)?;
    Ok(More::same(Want::Rgb, move |layer| key.hold(&mut layer.picture)))
}

// ------------------------------------------------------------------ grading --

fn three(options: &Options, names: [&str; 3], usual: f64, ends: (f64, f64)) -> Result<[f64; 3], String> {
    let mut all = [0.0; 3];
    for (own, name) in all.iter_mut().zip(names) {
        *own = options.number(name, usual, ends.0, ends.1)?;
    }
    Ok(all)
}

fn colour_balance(options: &Options) -> Result<More, String> {
    let part = |names| three(options, names, 0.0, (-1.0, 1.0)).map(|own| own.map(|n| n as f32));
    let balance = ColourBalance {
        shadows: part(["rs", "gs", "bs"])?,
        midtones: part(["rm", "gm", "bm"])?,
        highlights: part(["rh", "gh", "bh"])?,
    };
    if options.flag("pl", false)? {
        return Err(options.wrong("pl", "keeping the lightness is not done here"));
    }
    Ok(More::same(Want::Rgb, move |layer| shade(&mut layer.picture, balance)))
}

fn colour_levels(options: &Options) -> Result<More, String> {
    options.choice("preserve", (), &[("none", ()), ("0", ())])?;
    let part = |names: [&str; 4], usual, ends: (f64, f64)| -> Result<[f64; 4], String> {
        let [r, g, b] = three(options, [names[0], names[1], names[2]], usual, ends)?;
        let all = [r, g, b, options.number(names[3], usual, ends.0, ends.1)?];
        Ok(all.map(|own| (own * 255.0).round_ties_even()))
    };
    let low = part(["rimin", "gimin", "bimin", "aimin"], 0.0, (-1.0, 1.0))?;
    let high = part(["rimax", "gimax", "bimax", "aimax"], 1.0, (-1.0, 1.0))?;
    let least = part(["romin", "gomin", "bomin", "aomin"], 0.0, (0.0, 1.0))?;
    let most = part(["romax", "gomax", "bomax", "aomax"], 1.0, (0.0, 1.0))?;
    // Below 0 stands for what the picture has itself, which changes with it.
    if low.iter().chain(&high).any(|own| *own < 0.0) {
        return Err("`colorlevels`: ends below 0, which go by the picture, are not done here".into());
    }
    let tables = [0, 1, 2, 3].map(|n| levels(low[n], high[n], (least[n], most[n])));
    Ok(More::same(Want::Rgb, move |layer| {
        for (component, plane) in components(layer, Samples::Rgb) {
            look_up(plane, &tables[component]);
        }
        Ok(())
    }))
}

fn temperature(options: &Options) -> Result<More, String> {
    let warmth = Warmth::new(
        options.number("temperature", 6500.0, 1000.0, 40_000.0)?,
        options.number("mix", 1.0, 0.0, 1.0)?,
        options.number("pl", 0.0, 0.0, 1.0)?,
    );
    let tables = warmth.tables();
    Ok(More::same(Want::Rgb, move |layer| match &tables {
        Some(tables) => look_up_rgb(&mut layer.picture, tables),
        None => shade(&mut layer.picture, warmth),
    }))
}

fn vibrance(options: &Options) -> Result<More, String> {
    let intensity = options.number("intensity", 0.0, -2.0, 2.0)?;
    let balance = three(options, ["rbal", "gbal", "bbal"], 1.0, (-10.0, 10.0))?;
    let weight = |name, usual| options.number(name, usual, 0.0, 1.0).map(|own| own as f32);
    let vibrance = Vibrance {
        strengths: balance.map(|own| (own * intensity) as f32),
        weights: [
            weight("rlum", 0.212_656)?,
            weight("glum", 0.715_158)?,
            weight("blum", 0.072_186)?,
        ],
        alternate: options.flag("alternate", false)?,
    };
    Ok(More::same(Want::Rgb, move |layer| shade(&mut layer.picture, vibrance)))
}

fn stops(options: &Options) -> Result<More, String> {
    let stops = options.number("exposure", 0.0, -3.0, 3.0)?;
    let table = exposure(stops, options.number("black", 0.0, -1.0, 1.0)?);
    Ok(More::same(Want::Rgb, move |layer| look_up_rgb(&mut layer.picture, &[table; 3])))
}

// ------------------------------------------------------------ light and noise --

const VIGNETTE_NAMES: [&str; 7] = ["w", "h", "n", "pts", "r", "t", "tb"];

fn vignette(options: &Options) -> Result<More, String> {
    let part = |name, usual| options.expression(name, usual, &VIGNETTE_NAMES);
    let sides = [part("angle", "PI/5")?, part("x0", "w/2")?, part("y0", "h/2")?];
    let modes = [("forward", false), ("0", false), ("backward", true), ("1", true)];
    let is_backward = options.choice("mode", false, &modes)?;
    let is_steady = options.choice("eval", true, &[("init", true), ("frame", false)])?;
    let dithers = options.flag("dither", true)?;
    let aspect = match options.get("aspect").and_then(|text| text.split_once('/')) {
        // It is a fraction for the most part.
        Some((wide, high)) => match (wide.trim().parse::<f64>(), high.trim().parse::<f64>()) {
            (Ok(wide), Ok(high)) if wide > 0.0 && high > 0.0 => wide / high,
            _ => return Err(options.wrong("aspect", "it is a fraction like 16/9")),
        },
        None => options.number("aspect", 1.0, 1e-6, 1e6)?,
    };
    Ok(More::new(Want::Planes, move |link, _| {
        let sides = sides.clone();
        let size = link.shape.size;
        let rate = link.rate.map_or(f64::NAN, |(n, per)| f64::from(n) / f64::from(per));
        let shape = move |count: u64, time: f64| {
            let (w, h) = (f64::from(size.0), f64::from(size.1));
            let values = [w, h, count as f64, time / link.unit, rate, time, link.unit];
            let [angle, x, y] = sides.each_ref().map(|side| side.of(&values));
            let angle = angle.clamp(0.0, std::f64::consts::FRAC_PI_2);
            VignetteShape { angle, middle: (x, y), is_backward, aspect }
        };
        let mut vignette = Vignette::new(size, &shape(0, 0.0), dithers);
        let stage = each(is_steady && !dithers, move |layer, moment| {
            if !is_steady {
                vignette.reshape(&shape(moment.count, moment.time));
            }
            vignette.run(&mut layer.picture)
        });
        Ok((stage, link))
    }))
}

fn noise(options: &Options) -> Result<More, String> {
    let mut grains = [Grain::default(); 3];
    for (plane, grain) in grains.iter_mut().enumerate() {
        // What is said about a plane comes before what is said about all.
        let own = |what: &str| format!("c{plane}_{what}");
        let given = |what: &str| {
            let name = own(what);
            if options.get(&name).is_some() { name } else { format!("all_{what}") }
        };
        grain.strength = options.number(&given("strength"), 0.0, 0.0, 100.0)? as u32;
        let seed = options.number(&given("seed"), -1.0, -1.0, f64::from(i32::MAX))?;
        grain.seed = if seed < 0.0 { 123_457 + plane as u64 } else { seed as u64 };
        let name = given("flags");
        for flag in options.get(&name).unwrap_or("").split('+').filter(|flag| !flag.is_empty()) {
            match flag {
                "a" => grain.is_averaged = true,
                "p" => grain.has_pattern = true,
                "t" => grain.is_temporal = true,
                "u" => grain.is_uniform = true,
                _ => {
                    let reason = format!("`{flag}` is not known; there are a, p, t and u");
                    return Err(options.wrong(&name, &reason));
                }
            }
        }
    }
    let is_steady = grains.iter().all(|grain| !grain.is_temporal);
    Ok(More::new(Want::Planes, move |link, _| {
        let mut maker = NoiseMaker::new(grains);
        let run = move |layer: &mut Layer, _| -> Result<(), Error> {
            let picture: &mut Picture = &mut layer.picture;
            maker.run(picture)
        };
        Ok((each(is_steady, run), link))
    }))
}
