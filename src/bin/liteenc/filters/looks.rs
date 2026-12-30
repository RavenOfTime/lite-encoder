//! Filters that change what a picture looks like, and neither its size nor its
//! time.

use std::collections::VecDeque;
use std::sync::Arc;

use lite_encoder::filter::{
    self, yuv_of, BoxBlur, ChannelMixer, Denoiser, DrawBox, Equaliser, GaussBlur, Hue, Picture,
    PixelFormat, Rotate, Tone, Unsharp, MAX_UNSHARP,
};
use lite_encoder::Error;

use super::colours::Colour;
use super::more::{alone, Moment};
use super::stage::{Layer, Link, Pace, Shot, Stage, SECOND, USUAL_STEP};
use super::words::{Words, Writer};
use super::{Options, Shape};
use crate::expression::Expression;
use crate::run::Failure;

/// What to do, as it was asked for.
#[derive(Debug, Clone, PartialEq)]
pub enum Look {
    Fade(Fade),
    /// Contrast, brightness, saturation, gamma, that of red, green and blue, and
    /// its weight. The flag is for new values for every picture.
    Equalise(Box<[Expression; 8]>, bool),
    /// The angle in radians, saturation and brightness.
    Hue(Box<[Expression; 3]>),
    Negate([bool; 3], bool),
    /// The radius for luma and chroma, and how often.
    BoxBlur(Box<[Expression; 2]>, [u32; 2]),
    GaussBlur(GaussBlur),
    Unsharp(Unsharp),
    /// Strengths in space and in time, for luma and for chroma.
    Denoise([f64; 2], [f64; 2]),
    /// The corner, the size and the width of the lines, which is `None` to fill
    /// the box. Without a colour luma is turned around.
    /// The last one is for a grid, of which this is one cell.
    DrawBox(Box<[Expression; 4]>, Option<Box<Expression>>, Option<Colour>, bool),
    Text(Box<Words>),
    Rotate { angle: Box<Expression>, size: Box<[Expression; 2]>, colour: Option<Colour>, is_smooth: bool },
    /// New red, green and blue from the old ones, and what opacity is
    /// multiplied by.
    Channels([[f64; 3]; 3], f64),
    Grey,
    /// Opaque, but ready for filters that change that.
    Transparent,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fade {
    is_out: bool,
    /// The number of the first picture, or its time in seconds.
    start: (u64, Option<f64>),
    /// How many pictures it takes, or how many seconds.
    length: (u64, Option<f64>),
    colour: Colour,
    /// Whether it is the opacity that fades.
    is_alpha: bool,
}

/// The names of variables that change from picture to picture, and of the sizes.
const MOMENT: [&str; 2] = ["n", "t"];
const EQ_NAMES: [&str; 4] = ["n", "t", "r", "pos"];
const HUE_NAMES: [&str; 5] = ["n", "t", "r", "pts", "tb"];
const BLUR_NAMES: [&str; 6] = ["w", "h", "cw", "ch", "hsub", "vsub"];
const BOX_NAMES: [&str; 13] =
    ["iw", "in_w", "ih", "in_h", "dar", "sar", "hsub", "vsub", "x", "y", "w", "h", "t"];
const ROTATE_NAMES: [&str; 12] =
    ["n", "t", "iw", "in_w", "ih", "in_h", "ow", "out_w", "oh", "out_h", "hsub", "vsub"];

impl Look {
    pub fn fade(options: &Options) -> Result<Self, String> {
        let is_out = options.choice("type", false, &[("in", false), ("out", true)])?;
        let count = |name, usual| options.number(name, usual, 0.0, 4e9).map(|number| number as u64);
        let time = |name| options.seconds(name).map(|time| time.filter(|time| *time > 0.0));
        Ok(Look::Fade(Fade {
            is_out,
            start: (count("start_frame", 0.0)?, time("start_time")?),
            length: (count("nb_frames", 25.0)?.max(1), time("duration")?),
            colour: options.colour("color", Colour::BLACK)?,
            is_alpha: options.flag("alpha", false)?,
        }))
    }

    pub fn equalise(options: &Options) -> Result<Self, String> {
        let value = |name, usual| options.expression(name, usual, &EQ_NAMES);
        let values = [
            value("contrast", "1")?,
            value("brightness", "0")?,
            value("saturation", "1")?,
            value("gamma", "1")?,
            value("gamma_r", "1")?,
            value("gamma_g", "1")?,
            value("gamma_b", "1")?,
            value("gamma_weight", "1")?,
        ];
        let is_each = options.choice("eval", false, &[("init", false), ("frame", true)])?;
        Ok(Look::Equalise(Box::new(values), is_each))
    }

    pub fn hue(options: &Options) -> Result<Self, String> {
        let angle = match (options.get("h"), options.get("H")) {
            (Some(_), Some(_)) => return Err(options.wrong("H", "give this or `h`")),
            (Some(degrees), None) => {
                Expression::new(degrees, &HUE_NAMES).map_err(|e| options.wrong("h", &e))?;
                Expression::new(&format!("({degrees})*PI/180"), &HUE_NAMES)
            }
            (None, radians) => Expression::new(radians.unwrap_or("0"), &HUE_NAMES),
        };
        let angle = angle.map_err(|e| options.wrong("H", &e))?;
        let value = |name, usual| options.expression(name, usual, &HUE_NAMES);
        Ok(Look::Hue(Box::new([angle, value("s", "1")?, value("b", "0")?])))
    }

    pub fn negate(options: &Options) -> Result<Self, String> {
        let text = options.get("components").unwrap_or("y+u+v");
        let mut planes = [false; 3];
        for name in text.split(['+', '|']).filter(|name| !name.is_empty()) {
            match name {
                "y" => planes[0] = true,
                "u" => planes[1] = true,
                "v" => planes[2] = true,
                // A negative in RGB is one in YUV too, if it is of all three.
                "r" | "g" | "b" if ["r", "g", "b"].iter().all(|c| text.contains(c)) => {
                    planes = [true; 3];
                }
                _ => return Err(options.wrong("components", &format!("`{name}` is not one of y, u and v"))),
            }
        }
        Ok(Look::Negate(planes, options.flag("negate_alpha", false)?))
    }

    pub fn box_blur(options: &Options) -> Result<Self, String> {
        let luma = options.get("luma_radius").unwrap_or("2");
        let radius = [
            options.expression("luma_radius", "2", &BLUR_NAMES)?,
            options.expression("chroma_radius", luma, &BLUR_NAMES)?,
        ];
        let luma = options.number("luma_power", 2.0, 0.0, 1000.0)?;
        let chroma = options.number("chroma_power", -1.0, -1.0, 1000.0)?;
        let chroma = if chroma < 0.0 { luma } else { chroma };
        for name in ["alpha_radius", "alpha_power"] {
            if options.get(name).is_some() {
                return Err(options.wrong(name, "transparency is not blurred"));
            }
        }
        Ok(Look::BoxBlur(Box::new(radius), [luma as u32, chroma as u32]))
    }

    pub fn gauss_blur(options: &Options) -> Result<Self, String> {
        let sigma = options.number("sigma", 0.5, 0.0, 1024.0)?;
        let down = options.number("sigmaV", -1.0, -1.0, 1024.0)?;
        let planes = options.number("planes", 15.0, 0.0, 15.0)? as u32;
        Ok(Look::GaussBlur(GaussBlur {
            sigma: [sigma, if down < 0.0 { sigma } else { down }],
            steps: options.number("steps", 1.0, 1.0, 6.0)? as u32,
            planes: [0, 1, 2].map(|plane| planes >> plane & 1 == 1),
        }))
    }

    pub fn unsharp(options: &Options) -> Result<Self, String> {
        let size = |name| -> Result<u32, String> {
            let size = options.number(name, 5.0, 3.0, f64::from(MAX_UNSHARP))? as u32;
            if size.is_multiple_of(2) {
                return Err(options.wrong(name, "this has to be an odd number"));
            }
            Ok(size)
        };
        for name in ["alpha_msize_x", "alpha_msize_y", "alpha_amount"] {
            if options.get(name).is_some() {
                return Err(options.wrong(name, "transparency is not sharpened"));
            }
        }
        Ok(Look::Unsharp(Unsharp {
            sizes: [
                (size("luma_msize_x")?, size("luma_msize_y")?),
                (size("chroma_msize_x")?, size("chroma_msize_y")?),
            ],
            amount: [
                options.number("luma_amount", 1.0, -2.0, 5.0)?,
                options.number("chroma_amount", 0.0, -2.0, 5.0)?,
            ],
        }))
    }

    pub fn denoise(options: &Options) -> Result<Self, String> {
        let value = |name, usual: f64| match options.number(name, 0.0, 0.0, 1000.0)? {
            0.0 => Ok::<_, String>(usual),
            value => Ok(value),
        };
        // What isn't given keeps the proportions of 4:3:6:4.5.
        let luma = value("luma_spatial", 4.0)?;
        let chroma = value("chroma_spatial", 0.75 * luma)?;
        let luma_time = value("luma_tmp", 1.5 * luma)?;
        let chroma_time = value("chroma_tmp", luma_time * chroma / luma)?;
        Ok(Look::Denoise([luma, chroma], [luma_time, chroma_time]))
    }

    pub fn draw_box(options: &Options, is_grid: bool) -> Result<Self, String> {
        let value = |name, usual| options.expression(name, usual, &BOX_NAMES);
        let place = [value("x", "0")?, value("y", "0")?, value("width", "0")?, value("height", "0")?];
        let line = match options.get("thickness") {
            Some("fill") => None,
            _ => Some(Box::new(value("thickness", if is_grid { "1" } else { "3" })?)),
        };
        let colour = match options.get("color") {
            Some("invert") => None,
            _ => Some(options.colour("color", Colour::BLACK)?),
        };
        if options.flag("replace", false)? {
            return Err(options.wrong("replace", "this is not done here"));
        }
        Ok(Look::DrawBox(Box::new(place), line, colour, is_grid))
    }

    pub fn rotate(options: &Options) -> Result<Self, String> {
        let value = |name, usual| options.expression(name, usual, &ROTATE_NAMES);
        let colour = match options.get("fillcolor") {
            Some("none") => None,
            _ => Some(options.colour("fillcolor", Colour::BLACK)?),
        };
        Ok(Look::Rotate {
            angle: Box::new(value("angle", "0")?),
            size: Box::new([value("out_w", "iw")?, value("out_h", "ih")?]),
            colour,
            is_smooth: options.flag("bilinear", true)?,
        })
    }

    pub fn channels(options: &Options) -> Result<Self, String> {
        const NAMES: [[&str; 4]; 4] = [
            ["rr", "rg", "rb", "ra"],
            ["gr", "gg", "gb", "ga"],
            ["br", "bg", "bb", "ba"],
            ["ar", "ag", "ab", "aa"],
        ];
        let mut mix = [[0.0; 4]; 4];
        for (row, names) in NAMES.iter().enumerate() {
            for (column, name) in names.iter().enumerate() {
                let usual = if row == column { 1.0 } else { 0.0 };
                let value = options.number(name, usual, -2.0, 2.0)?;
                if value != 0.0 && row != column && (row == 3 || column == 3) {
                    return Err(options.wrong(name, "colours and opacity are not mixed here"));
                }
                mix[row][column] = value;
            }
        }
        if options.get("pc").is_some_and(|mode| !["none", "0"].contains(&mode)) {
            return Err(options.wrong("pc", "this is not done here"));
        }
        options.number("pa", 0.0, 0.0, 1.0)?;
        let colours = [0, 1, 2].map(|row| [mix[row][0], mix[row][1], mix[row][2]]);
        Ok(Look::Channels(colours, mix[3][3]))
    }

    /// Whether the number of a picture says what is done to it.
    pub fn counts(&self) -> bool {
        match self {
            // Without times it takes 25 pictures from the first one on.
            Look::Fade(fade) => fade.start.1.is_none() && fade.start.0 > 0 || fade.length.1.is_none(),
            Look::Equalise(values, _) => values.iter().any(|value| value.uses(&["n"])),
            Look::Hue(values) => values.iter().any(|value| value.uses(&["n"])),
            Look::Rotate { angle, .. } => angle.uses(&["n"]),
            Look::Text(words) => words.counts(),
            _ => false,
        }
    }

    /// What it works like for pictures like those of `link`, and their size after
    /// it.
    pub fn stage(&self, link: &Link) -> Result<(Box<dyn Stage>, Shape), String> {
        let mut shape = link.shape;
        let kind = link.kind;
        let (width, height) = (f64::from(shape.size.0), f64::from(shape.size.1));
        let yuv = |colour: Colour| {
            yuv_of(colour.rgb, kind.matrix, kind.range).map_err(|e| e.to_string())
        };
        let work = match self {
            Look::Fade(fade) => Work::Fade { fade: fade.clone(), yuv: yuv(fade.colour)?, first: None },
            Look::Equalise(values, is_each) => {
                let rate = link.rate.map_or(f64::NAN, |(a, b)| f64::from(a) / f64::from(b));
                let mut work =
                    Work::Equalise { values: values.clone(), is_each: *is_each, rate, now: None };
                if !is_each {
                    // `n` is 0 and `t` is not known yet, as with ffmpeg.
                    work.equalise(0.0, f64::NAN)?;
                }
                work
            }
            Look::Hue(values) => Work::Hue(values.clone(), link.unit),
            Look::Negate(planes, is_alpha) => Work::Negate(*planes, *is_alpha),
            Look::BoxBlur(radius, times) => {
                let (across, down) = (width / 2.0, height / 2.0);
                let sizes = [width, height, across.ceil(), down.ceil(), 1.0, 1.0];
                let mut whole = [0; 2];
                for (n, radius) in radius.iter().enumerate() {
                    let value = radius.of(&sizes).trunc();
                    let (w, h) = if n == 0 { (width, height) } else { (sizes[2], sizes[3]) };
                    if !(0.0..=w.min(h) / 2.0).contains(&value) {
                        return Err(format!("`boxblur`: a radius of {value} is too much for {w}x{h}"));
                    }
                    whole[n] = value as u32;
                }
                Work::BoxBlur(BoxBlur { radius: whole, times: *times })
            }
            Look::GaussBlur(blur) => Work::GaussBlur(*blur),
            Look::Unsharp(unsharp) => Work::Unsharp(*unsharp),
            Look::Denoise(space, time) => Work::Denoise(Denoiser::new(*space, *time)),
            Look::DrawBox(place, line, colour, is_grid) => {
                let colour = colour.map(|c| yuv(c).map(|yuv| (yuv, c.opacity))).transpose()?;
                Work::DrawBox(draw_box(place, line.as_deref(), &shape, colour)?, *is_grid)
            }
            Look::Text(words) => Work::Text(Box::new(words.at_work(link)?), words.is_steady()),
            Look::Rotate { angle, size, colour, is_smooth } => {
                let sizes = |out: [f64; 2], n: f64, t: f64| {
                    [n, t, width, width, height, height, out[0], out[0], out[1], out[1], 1.0, 1.0]
                };
                let unknown = f64::NAN;
                let mut wide = size[0].of(&sizes([unknown; 2], unknown, unknown));
                let high = size[1].of(&sizes([wide, unknown], unknown, unknown));
                if wide.is_nan() {
                    wide = size[0].of(&sizes([unknown, high], unknown, unknown));
                }
                let (wide, high) = (wide.round(), high.round());
                let most = f64::from(filter::MAX_SIDE);
                if !(1.0..=most).contains(&wide) || !(1.0..=most).contains(&high) {
                    return Err(format!("`rotate`: there is no picture of {wide}x{high}"));
                }
                shape.size = (wide as u32, high as u32);
                let rotate = Rotate {
                    width: wide as u32,
                    height: high as u32,
                    colour: colour.map(yuv).transpose()?,
                    is_smooth: *is_smooth,
                };
                let opacity = colour.map_or(0, |colour| colour.opacity);
                let sizes = sizes([wide, high], 0.0, 0.0);
                Work::Rotate { angle: angle.clone(), sizes, rotate, opacity }
            }
            Look::Channels(mix, opacity) => {
                let is_same = (0..3).all(|r| (0..3).all(|c| mix[r][c] == f64::from(u8::from(r == c))));
                let mixer = (!is_same).then(|| ChannelMixer::new(*mix, kind.matrix, kind.range));
                Work::Channels(mixer.map(Box::new), *opacity)
            }
            Look::Grey => Work::Grey,
            Look::Transparent => Work::Transparent,
        };
        if work.remembers() {
            let (pace, step) = (Pace::default(), link.step());
            return Ok((Box::new(LookStage { work, count: 0, pace, step, last: None }), shape));
        }
        let (is_steady, mut work) = (work.is_steady(), work);
        let run = move |layer: &mut Layer, moment: Moment| {
            work.run(layer, moment.count, moment.time, USUAL_STEP)
        };
        Ok((alone(is_steady, run), shape))
    }
}

/// The box of `drawbox`, or a cell of `drawgrid`, where 0 stands for the size
/// of the picture.
fn draw_box(
    place: &[Expression; 4],
    line: Option<&Expression>,
    shape: &Shape,
    colour: Option<([u8; 3], u8)>,
) -> Result<DrawBox, String> {
    let (width, height) = (f64::from(shape.size.0), f64::from(shape.size.1));
    let [sar, dar] = shape.aspects();
    let mut values = [width, width, height, height, dar, sar, 1.0, 1.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN];
    // Each can use the others, whichever way round they are given.
    for _ in 0..=5 {
        for (n, expression) in place.iter().enumerate() {
            values[8 + n] = expression.of(&values);
        }
        for (side, whole) in [(10, width), (11, height)] {
            if values[side].trunc() == 0.0 {
                values[side] = whole;
            }
        }
        values[12] = line.map_or(f64::NAN, |line| line.of(&values));
    }
    let whole = |value: f64, what: &str| match value.is_finite() {
        true => Ok(value as i64),
        false => Err(format!("`drawbox` or `drawgrid`: {what} is {value}")),
    };
    let line = match line {
        Some(_) => whole(values[12], "the thickness")?.max(0),
        None => i64::MAX,
    };
    Ok(DrawBox {
        x: whole(values[8], "x")?,
        y: whole(values[9], "y")?,
        width: whole(values[10], "the width")?.max(0),
        height: whole(values[11], "the height")?.max(0),
        line,
        colour: colour.map(|(yuv, _)| yuv),
        opacity: colour.map_or(255, |(_, opacity)| opacity),
    })
}

/// A [`Look`] with all that it needs from one picture to the next.
#[derive(Clone)]
enum Work {
    /// The number and the time of the first picture that is part of the fade.
    Fade { fade: Fade, yuv: [u8; 3], first: Option<u64> },
    Equalise { values: Box<[Expression; 8]>, is_each: bool, rate: f64, now: Option<(Equaliser, Tone)> },
    Hue(Box<[Expression; 3]>, f64),
    Negate([bool; 3], bool),
    BoxBlur(BoxBlur),
    GaussBlur(GaussBlur),
    Unsharp(Unsharp),
    Denoise(Denoiser),
    /// With whether it is a grid.
    DrawBox(DrawBox, bool),
    /// The flag is for the same letters on all pictures.
    Text(Box<Writer>, bool),
    Rotate { angle: Box<Expression>, sizes: [f64; 12], rotate: Rotate, opacity: u8 },
    Channels(Option<Box<ChannelMixer>>, f64),
    Grey,
    Transparent,
}

impl Work {
    fn equalise(&mut self, n: f64, t: f64) -> Result<(), String> {
        let Work::Equalise { values, rate, now, .. } = self else {
            return Ok(());
        };
        let value = |place: usize, least: f64, most: f64, usual: f64| {
            let value = values[place].of(&[n, t, *rate, f64::NAN]);
            // A time that is not known yet is no reason to stop.
            if value.is_nan() { usual } else { value.clamp(least, most) }
        };
        let equaliser = Equaliser {
            contrast: value(0, -1000.0, 1000.0, 1.0),
            brightness: value(1, -1.0, 1.0, 0.0),
            saturation: value(2, 0.0, 3.0, 1.0),
            gamma: value(3, 0.1, 10.0, 1.0),
            gammas: [4, 5, 6].map(|place| value(place, 0.1, 10.0, 1.0)),
            gamma_weight: value(7, 0.0, 1.0, 1.0),
        };
        if now.as_ref().is_none_or(|(before, _)| *before != equaliser) {
            *now = Some((equaliser, equaliser.tone()));
        }
        Ok(())
    }

    /// Whether what becomes of a picture depends on those before it. The letters
    /// of a text don't, but they are drawn once for all pictures.
    fn remembers(&self) -> bool {
        match self {
            Work::Fade { .. } | Work::Denoise(_) | Work::Text(..) => true,
            Work::Equalise { values, .. } => values.iter().any(|value| value.changes(&[])),
            Work::Hue(values, _) => values.iter().any(|value| value.changes(&[])),
            Work::Rotate { angle, .. } => angle.changes(&[]),
            _ => false,
        }
    }

    /// Whether pictures come out different at another time.
    fn is_steady(&self) -> bool {
        match self {
            Work::Fade { .. } | Work::Denoise(_) => false,
            Work::Equalise { is_each, .. } => !is_each,
            Work::Hue(values, _) => !values.iter().any(|value| value.uses(&HUE_NAMES)),
            Work::Rotate { angle, .. } => !angle.uses(&MOMENT),
            Work::Text(_, is_steady) => *is_steady,
            _ => true,
        }
    }

    fn run(&mut self, layer: &mut Layer, count: u64, time: f64, step: i64) -> Result<(), Error> {
        let picture = &mut layer.picture;
        match self {
            Work::Fade { fade, yuv, first } => {
                let part = fade.part(count, time, step, first);
                if !fade.is_alpha {
                    return filter::fade(picture, *yuv, part);
                }
                filter::fade(layer.opaque()?, [0; 3], part)?;
            }
            Work::Equalise { is_each, .. } => {
                if *is_each {
                    self.equalise(count as f64, time).map_err(Error::Spec)?;
                }
                if let Work::Equalise { now: Some((_, tone)), .. } = self {
                    tone.run(picture)?;
                }
            }
            Work::Hue(values, unit) => {
                let variables = [count as f64, time, f64::NAN, time / *unit, *unit];
                let [angle, saturation, brightness] = values.each_ref().map(|v| v.of(&variables));
                let or = |value: f64, usual| if value.is_finite() { value } else { usual };
                Hue::new(
                    or(angle, 0.0),
                    or(saturation, 1.0).clamp(-10.0, 10.0),
                    or(brightness, 0.0).clamp(-10.0, 10.0),
                )
                .run(picture)?;
            }
            Work::Negate(planes, is_alpha) => {
                filter::negate(picture, *planes)?;
                if let Some(alpha) = layer.alpha.as_mut().filter(|_| *is_alpha) {
                    filter::negate(alpha, [true; 3])?;
                }
            }
            Work::BoxBlur(blur) => blur.run(picture)?,
            Work::GaussBlur(blur) => {
                blur.run(picture)?;
                if let Some(alpha) = &mut layer.alpha {
                    blur.run(alpha)?;
                }
            }
            Work::Unsharp(unsharp) => unsharp.run(picture)?,
            Work::Denoise(denoiser) => denoiser.run(picture)?,
            Work::DrawBox(draw, false) => draw.run(picture)?,
            Work::DrawBox(draw, true) => draw.run_grid(picture)?,
            Work::Text(writer, _) => writer.run(layer, count, time)?,
            Work::Rotate { angle, sizes, rotate, opacity } => {
                (sizes[0], sizes[1]) = (count as f64, time);
                let angle = angle.of(sizes);
                *picture = rotate.run(picture, angle)?;
                if let Some(alpha) = &mut layer.alpha {
                    let rotate = Rotate { colour: Some([*opacity, 0, 0]), ..*rotate };
                    *alpha = rotate.run(alpha, angle)?;
                }
            }
            Work::Channels(mixer, opacity) => {
                if let Some(mixer) = mixer {
                    mixer.run(picture)?;
                }
                if let Some(alpha) = layer.alpha.as_mut().filter(|_| *opacity != 1.0) {
                    Tone::new(|_, old| f64::from(old) * *opacity).run(alpha)?;
                }
            }
            Work::Grey => picture.planes[1..].iter_mut().for_each(|plane| plane.fill(128)),
            Work::Transparent => {
                layer.opaque()?;
            }
        }
        Ok(())
    }
}

impl Layer {
    /// How much the samples cover, to be changed.
    pub fn opaque(&mut self) -> Result<&mut Picture, Error> {
        if self.alpha.is_none() {
            let mut alpha = Picture::new(PixelFormat::Gray, self.picture.width, self.picture.height)?;
            alpha.planes[0].fill(255);
            self.alpha = Some(alpha);
        }
        self.alpha.as_mut().ok_or_else(|| Error::Spec("a picture without opacity".into()))
    }
}

impl Fade {
    /// How much is left of the picture with this number and time. `first` keeps
    /// the number of the one that the fade began with.
    fn part(&self, count: u64, time: f64, step: i64, first: &mut Option<u64>) -> f64 {
        let has_begun = match self.start {
            (_, Some(start)) => time >= start - 1e-9,
            (start, None) => count >= start,
        };
        if has_begun {
            first.get_or_insert(count);
        }
        let pictures = match self.length {
            (_, Some(seconds)) => (seconds * SECOND as f64 / step as f64).round().max(1.0),
            (pictures, None) => pictures as f64,
        };
        let done = first.map_or(0.0, |first| ((count - first) as f64 / pictures).min(1.0));
        if self.is_out { 1.0 - done } else { done }
    }
}

/// Changes one picture after the other.
pub struct LookStage {
    work: Work,
    count: u64,
    pace: Pace,
    step: Option<i64>,
    /// A picture that is shown several times is only changed once.
    last: Option<(Arc<Layer>, Arc<Layer>)>,
}

impl Stage for LookStage {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.pace.see(shot.time);
        let count = self.count;
        self.count += 1;
        let Shot { time, layer: Some(layer), is_key, tags } = shot else {
            out.push_back(shot);
            return Ok(());
        };
        if let Some((_, after)) = self.last.as_ref().filter(|(before, _)| Arc::ptr_eq(before, &layer)) {
            out.push_back(Shot { time, layer: Some(Arc::clone(after)), is_key, tags });
            return Ok(());
        }
        self.last = None;
        let is_repeated = Arc::strong_count(&layer) > 1 && self.work.is_steady();
        let before = is_repeated.then(|| Arc::clone(&layer));
        let mut changed = Arc::unwrap_or_clone(layer);
        let step = self.step.or(self.pace.step()).unwrap_or(USUAL_STEP);
        self.work.run(&mut changed, count, time as f64 / SECOND as f64, step)?;
        let after = Arc::new(changed);
        self.last = before.map(|before| (before, Arc::clone(&after)));
        out.push_back(Shot { time, layer: Some(after), is_key, tags });
        Ok(())
    }
}
