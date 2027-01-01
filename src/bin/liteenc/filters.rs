//! `-vf` and `-s`: what is done to pictures between their decoder and the
//! output.
//!
//! [`parse`] reads the options and [`Chain`] does the work. A new filter is an
//! entry in [`FILTERS`], an arm in [`Filter::new`] and one in [`Filter::stage`].
//! What changes how a picture looks is in [`looks`], and what changes which
//! pictures there are in [`timing`].

mod between;
mod burn;
mod channels;
mod colouring;
mod colours;
mod finders;
mod formulas;
mod legend;
mod likeness;
mod mixing;
mod shapes;
mod sight;
pub mod crew;
pub mod flow;
pub mod inlet;
pub mod joints;
pub mod loud;
pub mod looks;
pub mod more;
pub mod palettes;
pub mod sounds;
pub mod stage;
pub mod timing;
pub mod words;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::filter::{
    crop, flip_across, flip_down, yuv_of, Canvas, Kernel, Matrix, Picture, PixelFormat, Range,
    ScaleJob, Scaler, MAX_SIDE,
};
use lite_encoder::media::{Frame, PixelAspect, Rotation};
use lite_encoder::Error;

use crate::expression::Expression;
use crate::run::Failure;

pub use colours::Colour;
use crew::{Crew, Hands, Work};
use looks::Look;
use more::{Moment, More, Want};
use stage::{Layer, Line, Link, Pace, Samples, Shot, Spot, Stage};
use timing::{Constant, Timing};
use words::Words;

/// Names of one option.
type Names = &'static [&'static str];

/// Each filter with its options, in the order in which they can be given
/// without a name.
const FILTERS: &[(&str, &[Names])] = &[
    (
        "scale",
        &[
            &["w", "width"],
            &["h", "height"],
            &["flags"],
            &["size", "s"],
            &["force_original_aspect_ratio"],
        ],
    ),
    ("crop", &[&["w", "out_w"], &["h", "out_h"], &["x"], &["y"]]),
    ("pad", &[&["w", "width"], &["h", "height"], &["x"], &["y"], &["color"]]),
    ("fps", &[&["fps"]]),
    ("transpose", &[&["dir"]]),
    ("hflip", &[]),
    ("vflip", &[]),
    ("setsar", &[&["sar", "ratio", "r"]]),
    ("setdar", &[&["dar", "ratio", "r"]]),
    ("format", &[&["pix_fmts"]]),
    ("null", &[]),
    (
        "fade",
        &[
            &["type", "t"],
            &["start_frame", "s"],
            &["nb_frames", "n"],
            &["alpha"],
            &["start_time", "st"],
            &["duration", "d"],
            &["color", "c"],
        ],
    ),
    ("setpts", &[&["expr"]]),
    ("settb", &[&["expr", "tb"]]),
    (
        "trim",
        &[
            &["start", "starti"],
            &["end", "endi"],
            &["start_pts"],
            &["end_pts"],
            &["duration", "durationi"],
            &["start_frame"],
            &["end_frame"],
        ],
    ),
    (
        "eq",
        &[
            &["contrast"],
            &["brightness"],
            &["saturation"],
            &["gamma"],
            &["gamma_r"],
            &["gamma_g"],
            &["gamma_b"],
            &["gamma_weight"],
            &["eval"],
        ],
    ),
    ("hue", &[&["h"], &["s"], &["H"], &["b"]]),
    ("yadif", &[&["mode"], &["parity"], &["deint"]]),
    ("bwdif", &[&["mode"], &["parity"], &["deint"]]),
    (
        "boxblur",
        &[
            &["luma_radius", "lr"],
            &["luma_power", "lp"],
            &["chroma_radius", "cr"],
            &["chroma_power", "cp"],
            &["alpha_radius", "ar"],
            &["alpha_power", "ap"],
        ],
    ),
    ("gblur", &[&["sigma"], &["steps"], &["planes"], &["sigmaV"]]),
    (
        "unsharp",
        &[
            &["luma_msize_x", "lx"],
            &["luma_msize_y", "ly"],
            &["luma_amount", "la"],
            &["chroma_msize_x", "cx"],
            &["chroma_msize_y", "cy"],
            &["chroma_amount", "ca"],
            &["alpha_msize_x", "ax"],
            &["alpha_msize_y", "ay"],
            &["alpha_amount", "aa"],
        ],
    ),
    ("negate", &[&["components"], &["negate_alpha"]]),
    ("hqdn3d", &[&["luma_spatial"], &["chroma_spatial"], &["luma_tmp"], &["chroma_tmp"]]),
    (
        "drawbox",
        &[
            &["x"],
            &["y"],
            &["width", "w"],
            &["height", "h"],
            &["color", "c"],
            &["thickness", "t"],
            &["replace"],
        ],
    ),
    (
        "drawgrid",
        &[
            &["x"],
            &["y"],
            &["width", "w"],
            &["height", "h"],
            &["color", "c"],
            &["thickness", "t"],
            &["replace"],
        ],
    ),
    (
        "drawtext",
        &[
            &["fontfile"], &["text"], &["textfile"], &["fontcolor"], &["fontcolor_expr"],
            &["boxcolor"], &["bordercolor"], &["shadowcolor"], &["box"], &["boxborderw"],
            &["line_spacing"], &["fontsize"], &["text_align"], &["x"], &["y"], &["boxw"],
            &["boxh"], &["shadowx"], &["shadowy"], &["borderw"], &["tabsize"], &["basetime"],
            &["font"], &["expansion"], &["y_align"], &["timecode"], &["tc24hmax"],
            &["timecode_rate", "r", "rate"], &["reload"], &["alpha"], &["fix_bounds"],
            &["start_number"], &["text_source"], &["text_shaping"], &["ft_load_flags"],
        ],
    ),
    (
        "rotate",
        &[&["angle", "a"], &["out_w", "ow"], &["out_h", "oh"], &["fillcolor", "c"], &["bilinear"]],
    ),
    ("reverse", &[]),
    ("select", &[&["expr", "e"], &["outputs", "n"]]),
    ("loop", &[&["loop"], &["size"], &["start"], &["time"]]),
    (
        "tile",
        &[
            &["layout"],
            &["nb_frames"],
            &["margin"],
            &["padding"],
            &["color"],
            &["overlap"],
            &["init_padding"],
        ],
    ),
    (
        "colorchannelmixer",
        &[
            &["rr"], &["rg"], &["rb"], &["ra"], &["gr"], &["gg"], &["gb"], &["ga"], &["br"],
            &["bg"], &["bb"], &["ba"], &["ar"], &["ag"], &["ab"], &["aa"], &["pc"], &["pa"],
        ],
    ),
];

/// Those that can be switched on and off with `enable`, as in ffmpeg.
const WITH_ENABLE: &[&str] = &[
    "hflip", "vflip", "fade", "eq", "hue", "yadif", "bwdif", "boxblur", "gblur", "unsharp", "negate",
    "hqdn3d", "drawbox", "drawgrid", "drawtext", "rotate", "colorchannelmixer", "overlay",
];


fn has_enable(filter: &str) -> bool {
    WITH_ENABLE.contains(&filter)
        || more::find(filter).is_some_and(|entry| entry.has_enable)
        || more::find_joint(filter).is_some_and(|entry| entry.has_enable)
        || sounds::has_enable(filter)
}

/// The kernels that ffmpeg has by the same names.
const KERNELS: &[(&str, Kernel)] = &[
    ("neighbor", Kernel::Point),
    ("bilinear", Kernel::Bilinear),
    ("bicubic", BICUBIC),
    ("lanczos", Kernel::Lanczos { taps: 3 }),
    ("spline", Kernel::Spline36),
];
/// The one that ffmpeg takes when none is named.
pub const BICUBIC: Kernel = Kernel::Bicubic { b: 0.0, c: 0.6 };

/// Flags of ffmpeg's scaler that ask for what ours always does.
const USUAL_FLAGS: &[&str] = &["accurate_rnd", "full_chroma_int", "full_chroma_inp", "bitexact"];

const SIZES: &[(&str, (u32, u32))] = &[
    ("qcif", (176, 144)),
    ("cif", (352, 288)),
    ("4cif", (704, 576)),
    ("qvga", (320, 240)),
    ("vga", (640, 480)),
    ("svga", (800, 600)),
    ("xga", (1024, 768)),
    ("ntsc", (720, 480)),
    ("pal", (720, 576)),
    ("hd480", (852, 480)),
    ("hd720", (1280, 720)),
    ("hd1080", (1920, 1080)),
    ("2k", (2048, 1080)),
    ("4k", (4096, 2160)),
    ("uhd2160", (3840, 2160)),
    ("uhd4320", (7680, 4320)),
];

const RATES: &[(&str, (u32, u32))] = &[
    ("ntsc", (30_000, 1_001)),
    ("pal", (25, 1)),
    ("film", (24, 1)),
    ("ntsc_film", (24_000, 1_001)),
];

/// The most pictures per second that anyone asks for.
const MAX_RATE: u32 = 1000;

// ------------------------------------------------------------- the options --

/// One filter as it was asked for. Its numbers can depend on the pictures.
#[derive(Debug, Clone, PartialEq)]
pub enum Filter {
    Scale {
        width: Expression,
        height: Expression,
        kernel: Kernel,
        fit: Fit,
    },
    Crop {
        width: Expression,
        height: Expression,
        /// Across and down, or in the middle.
        corner: [Option<Expression>; 2],
    },
    Pad {
        width: Expression,
        height: Expression,
        corner: [Expression; 2],
        colour: Colour,
    },
    Fps((u32, u32)),
    /// Turned, and then upside down if the second is set.
    Transpose(Rotation, bool),
    FlipAcross,
    FlipDown,
    /// `None` for a shape that nobody knows.
    PixelShape(Option<PixelAspect>),
    PictureShape(Option<PixelAspect>),
    Null,
    /// yuv420p, which most pictures are already.
    SameFormat,
    Rgb,
    Look(Look),
    Timing(Timing),
    /// Those of [`more`].
    More(More),
    /// Another filter that is only at work while the value is not 0.
    While(Box<Expression>, Box<Filter>),
}

/// What to do when a size has another shape than the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    Stretch,
    Inside,
    Around,
}

/// The variables of every size. What a filter gives itself is not known before
/// its size is.
const IN_NAMES: [&str; 7] = ["iw", "in_w", "ih", "in_h", "a", "sar", "dar"];
const OUT_NAMES: [&str; 4] = ["ow", "out_w", "oh", "out_h"];

fn size_expression(text: &str) -> Result<Expression, String> {
    Expression::new(text, &[&IN_NAMES[..], &OUT_NAMES].concat())
}

/// The variables of `enable`.
const ENABLE_NAMES: [&str; 5] = ["n", "t", "w", "h", "pos"];

/// Pixel formats that say how much a sample covers. The colours are YUV 4:2:0
/// in all of them here.
const WITH_ALPHA: &[&str] = &[
    "yuva420p", "yuva422p", "yuva444p", "rgba", "argb", "bgra", "abgr", "gbrap", "ya8",
];

const WITH_RGB: &[&str] =
    &["rgb24", "bgr24", "gbrp", "rgb0", "bgr0", "0rgb", "0bgr", "rgb48le", "gbrp10le"];

/// The filters of a `-vf`, which are separated by commas.
pub fn parse(text: &str) -> Result<Vec<Filter>, String> {
    split(text, ',')?.iter().map(|filter| Filter::new(filter)).collect()
}

/// What `-s` stands for.
pub fn scale_to(size: &str) -> Result<Filter, String> {
    let (width, height) = named_size(size)
        .ok_or_else(|| format!("`{size}` is not a size like 1280x720 or hd720"))?;
    let expression = |number: u32| Expression::new(&number.to_string(), &[]);
    Ok(Filter::Scale {
        width: expression(width)?,
        height: expression(height)?,
        kernel: BICUBIC,
        fit: Fit::Stretch,
    })
}

/// The rate that filters give the pictures, if one of them does.
pub fn rate_of(filters: &[Filter]) -> Option<(u32, u32)> {
    filters.iter().rev().find_map(|filter| match filter {
        Filter::Fps(rate) => Some(*rate),
        _ => None,
    })
}

/// The options of one filter by name.
#[derive(Clone)]
pub struct Options {
    filter: String,
    /// By the first of an option's names.
    given: Vec<(&'static str, String)>,
}

impl Options {
    /// `known` are the filter's options, in the order in which they can be given
    /// without a name.
    pub fn new(
        filter: &str,
        known: &[&[&'static str]],
        text: Option<&str>,
    ) -> Result<Self, String> {
        let parts = text.map_or(Ok(Vec::new()), |text| split(text, ':'))?;
        let names: Vec<&str> = known.iter().map(|names| names[0]).collect();
        let list = match names.is_empty() {
            true => "it has none".to_string(),
            false => format!("there are {}", names.join(", ")),
        };
        let mut given: Vec<(&'static str, String)> = Vec::new();
        for (place, part) in parts.iter().enumerate() {
            let (name, value) = match part.split_once('=').filter(|(name, _)| is_name(name)) {
                Some((name, value)) => {
                    let name = name.trim();
                    if name == "enable" && has_enable(filter) {
                        given.retain(|(before, _)| *before != "enable");
                        given.push(("enable", value.trim().to_string()));
                        continue;
                    }
                    let found = known.iter().find(|names| names.contains(&name));
                    let names = found.ok_or_else(|| {
                        format!("`{filter}` has no option `{name}`; {list}")
                    })?;
                    (names[0], value)
                }
                None => {
                    let has_name =
                        |part: &String| part.split_once('=').is_some_and(|(name, _)| is_name(name));
                    if parts[..place].iter().any(has_name) {
                        return Err(format!("`{filter}`: say which option `{part}` is for"));
                    }
                    let names = known.get(place).ok_or_else(|| {
                        format!("`{filter}` has no option for `{part}`; {list}")
                    })?;
                    (names[0], part.as_str())
                }
            };
            // The last one counts.
            given.retain(|(before, _)| *before != name);
            given.push((name, value.trim().to_string()));
        }
        Ok(Options {
            filter: filter.to_string(),
            given,
        })
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.given.iter().find(|(known, _)| *known == name).map(|(_, value)| value.as_str())
    }

    pub fn wrong(&self, name: &str, reason: &str) -> String {
        format!("`{}`: {name}: {reason}", self.filter)
    }

    /// The value of an option as an expression with these variables.
    pub fn expression(&self, name: &str, usual: &str, names: &[&str]) -> Result<Expression, String> {
        Expression::new(self.get(name).unwrap_or(usual), names).map_err(|e| self.wrong(name, &e))
    }

    /// The value of an option as a number, which can be the result of a sum.
    pub fn number(&self, name: &str, usual: f64, least: f64, most: f64) -> Result<f64, String> {
        let Some(text) = self.get(name) else {
            return Ok(usual);
        };
        let value = Expression::new(text, &[]).map_err(|e| self.wrong(name, &e))?.value(&[]);
        if !(least..=most).contains(&value) {
            return Err(self.wrong(name, &format!("`{text}` is not a number from {least} to {most}")));
        }
        Ok(value)
    }

    pub fn flag(&self, name: &str, usual: bool) -> Result<bool, String> {
        let list = [
            ("0", false),
            ("1", true),
            ("true", true),
            ("false", false),
            ("yes", true),
            ("no", false),
            ("enable", true),
            ("disable", false),
            ("on", true),
            ("off", false),
            ("y", true),
            ("n", false),
        ];
        self.choice(name, usual, &list)
    }

    /// A time, in seconds.
    pub fn seconds(&self, name: &str) -> Result<Option<f64>, String> {
        let Some(text) = self.get(name) else {
            return Ok(None);
        };
        let (sign, positive) = text.strip_prefix('-').map_or((1.0, text), |text| (-1.0, text));
        let time = crate::args::read_time(positive).ok_or_else(|| {
            self.wrong(name, &format!("`{text}` is not a time like 12.5 or 1:02:03.5"))
        })?;
        Ok(Some(sign * time.as_secs_f64()))
    }

    pub fn colour(&self, name: &str, usual: Colour) -> Result<Colour, String> {
        self.get(name).map_or(Ok(usual), Colour::parse).map_err(|e| self.wrong(name, &e))
    }

    /// The value of an option as an expression with the variables of a size.
    fn size(&self, name: &str, usual: &str) -> Result<Expression, String> {
        size_expression(self.get(name).unwrap_or(usual)).map_err(|e| self.wrong(name, &e))
    }

    /// The value of an option that has to be in a list.
    pub fn choice<T: Copy>(&self, name: &str, usual: T, list: &[(&str, T)]) -> Result<T, String> {
        let Some(text) = self.get(name) else {
            return Ok(usual);
        };
        list.iter().find(|(known, _)| *known == text).map(|(_, value)| *value).ok_or_else(|| {
            let names: Vec<&str> = list.iter().map(|(known, _)| *known).collect();
            self.wrong(name, &format!("`{text}` is not known; there are {}", names.join(", ")))
        })
    }
}

/// Whether this can be the name of an option, and not the start of a value with
/// a `=` in it.
fn is_name(text: &str) -> bool {
    let text = text.trim();
    // One has a hyphen, the `soft-knee` of `compand`.
    let is_letter = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    !text.is_empty() && !text.starts_with('-') && text.bytes().all(|byte| is_letter(byte) || byte == b'-')
}

impl Filter {
    /// Whether there is a filter of this name for pictures.
    pub fn is_known(name: &str) -> bool {
        FILTERS.iter().any(|(known, _)| *known == name) || more::find(name).is_some()
    }

    /// One filter with its options, such as `scale=640:-2`.
    pub fn new(text: &str) -> Result<Self, String> {
        let (name, options) = match text.split_once('=') {
            Some((name, options)) => (name.trim(), Some(options)),
            None => (text.trim(), None),
        };
        let own = FILTERS.iter().find(|(known, _)| *known == name).map(|(_, known)| *known);
        let entry = more::find(name);
        let Some(known) = own.or(entry.map(|entry| entry.options)) else {
            let names = FILTERS.iter().map(|(name, _)| *name).chain(more::all().map(|e| e.name));
            let names: Vec<&str> = names.collect();
            return Err(format!("there is no filter `{name}`; there are {}", names.join(", ")));
        };
        let options = Options::new(name, known, options)?;
        let filter = match entry {
            Some(entry) => Filter::More((entry.new)(&options)?.named(text)),
            None => Self::with(name, &options)?,
        };
        let Some(enable) = options.get("enable") else {
            return Ok(filter);
        };
        let enable =
            Expression::new(enable, &ENABLE_NAMES).map_err(|e| options.wrong("enable", &e))?;
        Ok(Filter::While(Box::new(enable), Box::new(filter)))
    }

    fn with(name: &str, options: &Options) -> Result<Self, String> {
        Ok(match name {
            "scale" => Self::scale(options)?,
            "crop" => {
                let corner = |name| {
                    let given = options.get(name).map(size_expression).transpose();
                    given.map_err(|e| options.wrong(name, &e))
                };
                Filter::Crop {
                    width: options.size("w", "iw")?,
                    height: options.size("h", "ih")?,
                    corner: [corner("x")?, corner("y")?],
                }
            }
            "pad" => Filter::Pad {
                width: options.size("w", "iw")?,
                height: options.size("h", "ih")?,
                corner: [options.size("x", "0")?, options.size("y", "0")?],
                colour: options.colour("color", Colour::BLACK)?,
            },
            "fps" => {
                let text = options.get("fps").unwrap_or("25");
                Filter::Fps(rate(text).map_err(|e| options.wrong("fps", &e))?)
            }
            "transpose" => {
                let (rotation, is_flipped) = options.choice(
                    "dir",
                    (Rotation::Clockwise270, true),
                    &[
                        ("cclock_flip", (Rotation::Clockwise270, true)),
                        ("clock", (Rotation::Clockwise90, false)),
                        ("cclock", (Rotation::Clockwise270, false)),
                        ("clock_flip", (Rotation::Clockwise90, true)),
                        ("0", (Rotation::Clockwise270, true)),
                        ("1", (Rotation::Clockwise90, false)),
                        ("2", (Rotation::Clockwise270, false)),
                        ("3", (Rotation::Clockwise90, true)),
                    ],
                )?;
                Filter::Transpose(rotation, is_flipped)
            }
            "hflip" => Filter::FlipAcross,
            "vflip" => Filter::FlipDown,
            "setsar" => Filter::PixelShape(ratio(options, "sar")?),
            "setdar" => Filter::PictureShape(ratio(options, "dar")?),
            "format" => {
                let formats = options.get("pix_fmts").unwrap_or("yuv420p");
                let has = |names: &[&str]| formats.split('|').any(|format| names.contains(&format));
                if has(&["yuv420p"]) {
                    Filter::SameFormat
                } else if has(WITH_ALPHA) {
                    Filter::Look(Look::Transparent)
                } else if has(&["gray"]) {
                    Filter::Look(Look::Grey)
                } else if has(WITH_RGB) {
                    Filter::Rgb
                } else {
                    let reason = "there are yuv420p, gray, rgb24, and transparent ones like \
                                  yuva420p and rgba";
                    return Err(options.wrong("pix_fmts", reason));
                }
            }
            "null" => Filter::Null,
            "fade" => Filter::Look(Look::fade(options)?),
            "eq" => Filter::Look(Look::equalise(options)?),
            "hue" => Filter::Look(Look::hue(options)?),
            "boxblur" => Filter::Look(Look::box_blur(options)?),
            "gblur" => Filter::Look(Look::gauss_blur(options)?),
            "unsharp" => Filter::Look(Look::unsharp(options)?),
            "negate" => Filter::Look(Look::negate(options)?),
            "hqdn3d" => Filter::Look(Look::denoise(options)?),
            "drawbox" => Filter::Look(Look::draw_box(options, false)?),
            "drawgrid" => Filter::Look(Look::draw_box(options, true)?),
            "drawtext" => Filter::Look(Look::Text(Box::new(Words::new(options)?))),
            "rotate" => Filter::Look(Look::rotate(options)?),
            "colorchannelmixer" => Filter::Look(Look::channels(options)?),
            "setpts" => Filter::Timing(Timing::set_pts(options)?),
            "settb" => Filter::Timing(Timing::set_unit(options)?),
            "trim" => Filter::Timing(Timing::trim(options)?),
            "select" => Filter::Timing(Timing::select(options)?),
            "loop" => Filter::Timing(Timing::repeat(options)?),
            "tile" => Filter::Timing(Timing::tile(options)?),
            "reverse" => Filter::Timing(Timing::Reverse),
            "yadif" => Filter::Timing(Timing::deinterlace(options, false)?),
            "bwdif" => Filter::Timing(Timing::deinterlace(options, true)?),
            _ => unreachable!("not in the list of filters"),
        })
    }

    fn scale(options: &Options) -> Result<Self, String> {
        let mut kernel = BICUBIC;
        for flag in options.get("flags").unwrap_or("").split('+').filter(|flag| !flag.is_empty()) {
            if let Some((_, known)) = KERNELS.iter().find(|(name, _)| *name == flag) {
                kernel = *known;
            } else if !USUAL_FLAGS.contains(&flag) {
                let names: Vec<&str> = KERNELS.iter().map(|(name, _)| *name).collect();
                let reason = format!("`{flag}` is not known; there are {}", names.join(", "));
                return Err(options.wrong("flags", &reason));
            }
        }
        let fits = [
            ("disable", Fit::Stretch),
            ("decrease", Fit::Inside),
            ("increase", Fit::Around),
        ];
        let fit = options.choice("force_original_aspect_ratio", Fit::Stretch, &fits)?;
        let width = options.get("w");
        // A size may stand in the place of the width.
        let is_size = options.get("h").is_none() && width.is_some_and(|w| named_size(w).is_some());
        if let Some(text) = options.get("size").or(width.filter(|_| is_size)) {
            if !is_size && (width.is_some() || options.get("h").is_some()) {
                return Err(options.wrong("size", "give this or `w` and `h`"));
            }
            let size = scale_to(text).map_err(|e| options.wrong("size", &e))?;
            let Filter::Scale { width, height, .. } = size else {
                unreachable!("made by scale_to")
            };
            return Ok(Filter::Scale { width, height, kernel, fit });
        }
        if width.is_some() && options.get("h").is_none() {
            return Err(options.wrong("h", "give one, such as -2 to keep the picture's shape"));
        }
        Ok(Filter::Scale {
            width: options.size("w", "iw")?,
            height: options.size("h", "ih")?,
            kernel,
            fit,
        })
    }
}

/// Split at a character that is neither between quotes nor behind a backslash,
/// and take the quotes and backslashes away.
pub fn split(text: &str, at: char) -> Result<Vec<String>, String> {
    let mut parts = vec![String::new()];
    let mut is_quoted = false;
    let mut characters = text.chars();
    while let Some(c) = characters.next() {
        let next = match c {
            '\'' => {
                is_quoted = !is_quoted;
                continue;
            }
            '\\' if !is_quoted => characters.next().unwrap_or('\\'),
            c if c == at && !is_quoted => {
                parts.push(String::new());
                continue;
            }
            c => c,
        };
        if let Some(part) = parts.last_mut() {
            part.push(next);
        }
    }
    if is_quoted {
        return Err(format!("a `'` is missing in `{text}`"));
    }
    Ok(parts)
}

/// `1280x720`, or a name.
pub fn named_size(text: &str) -> Option<(u32, u32)> {
    if let Some((_, size)) = SIZES.iter().find(|(name, _)| *name == text) {
        return Some(*size);
    }
    let (width, height) = text.split_once('x')?;
    let side = |text: &str| text.parse().ok().filter(|side| (1..=MAX_SIDE).contains(side));
    Some((side(width)?, side(height)?))
}

/// Pictures per second as a fraction: `25`, `29.97`, `30000/1001` or a name.
pub fn rate(text: &str) -> Result<(u32, u32), String> {
    if let Some((_, rate)) = RATES.iter().find(|(name, _)| *name == text) {
        return Ok(*rate);
    }
    let (pictures, seconds) = text.split_once('/').unwrap_or((text, "1"));
    let fraction = |text| decimal(text).filter(|(number, _)| *number > 0);
    let rate = fraction(pictures).zip(fraction(seconds)).and_then(|((a, b), (c, d))| {
        PixelAspect::new(a.checked_mul(d)?, b.checked_mul(c)?)
    });
    rate.map(|rate| (rate.width(), rate.height()))
        .filter(|(pictures, seconds)| pictures.div_ceil(*seconds) <= MAX_RATE)
        .ok_or_else(|| {
            format!("`{text}` is not a number of pictures per second up to {MAX_RATE}")
        })
}

/// A number like `29.97` as a fraction.
fn decimal(text: &str) -> Option<(u64, u64)> {
    let (whole, part) = text.split_once('.').unwrap_or((text, ""));
    let digits = [whole, part].concat();
    let is_number = !digits.is_empty() && digits.bytes().all(|digit| digit.is_ascii_digit());
    if !is_number || digits.len() > 12 {
        return None;
    }
    Some((digits.parse().ok()?, 10_u64.pow(part.len() as u32)))
}

/// The shape in an option of `setsar` and `setdar`, where 0 is for none.
fn ratio(options: &Options, name: &str) -> Result<Option<PixelAspect>, String> {
    /// The highest number that ffmpeg uses for one.
    const MOST: u32 = 100;

    let text = options.get(name).unwrap_or("0");
    let expression = Expression::new(text, &[]).map_err(|e| options.wrong(name, &e))?;
    let value = expression.value(&[]);
    if value == 0.0 {
        return Ok(None);
    }
    let error = |(width, height): &(u32, u32)| (f64::from(*width) / f64::from(*height) - value).abs();
    let near = (1..=MOST).map(|height| ((value * f64::from(height)).round() as u32, height));
    let nearest = near
        .filter(|(width, _)| (1..=MOST).contains(width))
        .min_by(|a, b| error(a).total_cmp(&error(b)));
    let (width, height) = nearest.filter(|_| value.is_finite()).ok_or_else(|| {
        options.wrong(name, &format!("`{text}` is not a shape from 1/{MOST} to {MOST}"))
    })?;
    Ok(PixelAspect::new(u64::from(width), u64::from(height)))
}

// ---------------------------------------------------------------- the work --

/// What pictures look like at some place in a chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub size: (u32, u32),
    /// The shape of a pixel, if it is known.
    pub pixels: Option<PixelAspect>,
}

impl Shape {
    /// The shape of a pixel, and of the picture.
    fn aspects(&self) -> [f64; 2] {
        let pixels = self.pixels.unwrap_or(PixelAspect::SQUARE);
        let sar = f64::from(pixels.width()) / f64::from(pixels.height());
        [sar, f64::from(self.size.0) / f64::from(self.size.1) * sar]
    }

    /// The variables in [`IN_NAMES`], and those in [`OUT_NAMES`] for `out`.
    fn variables(&self, out: [f64; 2]) -> [(&'static str, f64); 11] {
        let (width, height) = (f64::from(self.size.0), f64::from(self.size.1));
        let pixels = self.pixels.unwrap_or(PixelAspect::SQUARE);
        let sar = f64::from(pixels.width()) / f64::from(pixels.height());
        let [iw, in_w, ih, in_h, a, s, d] = IN_NAMES;
        let [ow, out_w, oh, out_h] = OUT_NAMES;
        [
            (iw, width),
            (in_w, width),
            (ih, height),
            (in_h, height),
            (a, width / height),
            (s, sar),
            (d, width / height * sar),
            (ow, out[0]),
            (out_w, out[0]),
            (oh, out[1]),
            (out_h, out[1]),
        ]
    }

    /// Two expressions, either of which can use the other's value.
    fn size(&self, width: &Expression, height: &Expression) -> [f64; 2] {
        let unknown = f64::NAN;
        let mut across = width.value(&self.variables([unknown, unknown]));
        let down = height.value(&self.variables([across, unknown]));
        if across.is_nan() {
            across = width.value(&self.variables([unknown, down]));
        }
        [across, down]
    }

    /// Of the picture in another size.
    fn scaled(self, (width, height): (u32, u32)) -> Shape {
        let pixels = self.pixels.and_then(|pixels| {
            shape_of(
                u128::from(pixels.width()) * u128::from(self.size.0) * u128::from(height),
                u128::from(pixels.height()) * u128::from(self.size.1) * u128::from(width),
            )
        });
        Shape { size: (width, height), pixels }
    }
}

/// A shape, to as many digits as there is room for.
fn shape_of(mut width: u128, mut height: u128) -> Option<PixelAspect> {
    loop {
        let sides = u64::try_from(width).ok().zip(u64::try_from(height).ok());
        let shape = sides.and_then(|(width, height)| PixelAspect::new(width, height));
        if shape.is_some() || width == 0 || height == 0 {
            return shape;
        }
        (width, height) = (width / 2, height / 2);
    }
}

/// What a filter does to pictures of one shape.
#[derive(Clone)]
enum Step {
    /// Of the picture and of its opacity.
    Scale(Box<[Resizer; 2]>),
    Crop { corner: (u32, u32), size: (u32, u32) },
    /// The second canvas is for the opacity.
    Pad { canvas: Box<[Canvas; 2]>, corner: (u32, u32) },
    Turn(Rotation),
    FlipAcross,
    FlipDown,
}

impl Filter {
    /// What works on the pictures of `link`, one after the other, and what they
    /// are like after it.
    pub fn stage(&self, link: Link, spot: &Spot) -> Result<(Vec<Box<dyn Stage>>, Link), String> {
        let (mut stages, link) = more::prepared(link, self.wants());
        let (own, link) = self.own_stage(link, spot)?;
        stages.extend(own);
        Ok((stages, link))
    }

    /// The samples it works on.
    pub fn wants(&self) -> Want {
        match self {
            Filter::More(more) => more.wants,
            Filter::Rgb => Want::Rgb,
            Filter::Look(Look::Transparent) => Want::Any,
            Filter::Look(_) | Filter::SameFormat | Filter::Transpose(..) | Filter::Pad { .. } => Want::Yuv,
            Filter::Timing(timing) if timing.draws() => Want::Yuv,
            Filter::Scale { .. } => Want::Planes,
            Filter::While(_, filter) => filter.wants(),
            _ => Want::Any,
        }
    }

    /// The same as [`Self::stage`] for pictures with the samples that it wants.
    fn own_stage(&self, link: Link, spot: &Spot) -> Result<(Vec<Box<dyn Stage>>, Link), String> {
        let from = link.shape;
        let one = |stage: Box<dyn Stage>, link| (vec![stage], link);
        Ok(match self {
            Filter::Fps(rate) => {
                let stage = Box::new(Constant::new(*rate, link.origin));
                let tick = f64::from(rate.1) / f64::from(rate.0);
                one(stage, Link { rate: Some(*rate), tick, ..link })
            }
            Filter::Look(look) => {
                let (stage, shape) = look.stage(&link)?;
                one(stage, Link { shape, ..link })
            }
            Filter::Timing(timing) => {
                let (stage, link) = timing.stage(link)?;
                one(stage, link)
            }
            Filter::More(more) => {
                let (stage, link) = more.stage(link, spot)?;
                one(stage, link)
            }
            Filter::While(enable, filter) => {
                let (mut stages, after) = filter.own_stage(link, spot)?;
                if after.shape != from {
                    return Err("`enable` is not for filters that change the size".into());
                }
                let Some(stage) = stages.pop() else {
                    return Ok((stages, link));
                };
                let size = [f64::from(from.size.0), f64::from(from.size.1)];
                one(Box::new(While { enable: (**enable).clone(), stage, size, count: 0 }), after)
            }
            Filter::Scale { width, height, kernel, fit }
                if spot.gives_rgb && link.samples == Samples::Yuv =>
            {
                // Both at once, so that colours lose nothing to 4:2:0.
                let size = scaled_size(from.size, from.size(width, height), *fit)?;
                let kind = link.kind;
                let whole = PixelFormat::Yuv444p;
                let mut picture = Resizer { out: Some(whole), ..Resizer::new(size, *kernel) };
                let mut alpha = Resizer::new(size, *kernel);
                let stage = more::alone(true, move |layer, _| {
                    if (layer.picture.width, layer.picture.height) != size {
                        picture.fit(&mut layer.picture)?;
                    }
                    if let Some(own) = &mut layer.alpha {
                        alpha.fit(own)?;
                    }
                    more::into_rgb(layer, kind)
                });
                one(stage, Link { shape: from.scaled(size), samples: Samples::Rgb, ..link })
            }
            _ => {
                let (steps, shape) = Step::new(self, from, link.kind)?;
                let link = Link { shape, ..link };
                if steps.is_empty() {
                    return Ok((Vec::new(), link));
                }
                one(Steps::stage(steps), link)
            }
        })
    }

    /// Whether the number of a picture says what is done to it, so that all from
    /// the first one on have to go through it.
    pub fn counts(&self) -> bool {
        match self {
            Filter::Look(look) => look.counts(),
            Filter::While(enable, filter) => enable.uses(&["n"]) || filter.counts(),
            _ => false,
        }
    }

    /// Whether pictures come out for ever, by whether they come in like that.
    pub fn is_endless(&self, before: bool) -> Result<bool, String> {
        match self {
            Filter::Timing(timing) => timing.is_endless(before),
            Filter::While(_, filter) => filter.is_endless(before),
            _ => Ok(before),
        }
    }

    /// Whether the times or the number of pictures can be others after it.
    pub fn is_timing(&self) -> bool {
        match self {
            Filter::Timing(Timing::Deinterlace { is_double, .. }) => *is_double,
            Filter::Timing(_) => true,
            Filter::More(more) => more.is_timing,
            Filter::While(_, filter) => filter.is_timing(),
            _ => false,
        }
    }

    /// Whether it is only at work in a graph, where pictures can be RGB and
    /// where it is known which reading is the last one.
    pub fn needs_graph(&self) -> bool {
        match self {
            Filter::More(_) | Filter::Rgb => true,
            Filter::While(_, filter) => filter.needs_graph(),
            _ => self.is_timing(),
        }
    }
}

impl Step {
    /// The steps for one filter, and the shape the pictures have after them.
    fn new(filter: &Filter, from: Shape, kind: YuvKind) -> Result<(Vec<Step>, Shape), String> {
        Ok(match filter {
            Filter::Scale { width, height, kernel, fit } => {
                let size = scaled_size(from.size, from.size(width, height), *fit)?;
                let resizers = [(); 2].map(|()| Resizer::new(size, *kernel));
                (vec![Step::Scale(Box::new(resizers))], from.scaled(size))
            }
            Filter::Crop { width, height, corner } => {
                let wanted = from.size(width, height);
                let sides = [from.size.0, from.size.1];
                let [across, down] = wanted.map(|side| even(side.round()));
                let is_inside = |side: u32, whole| (1..=whole).contains(&side);
                if !is_inside(across, sides[0]) || !is_inside(down, sides[1]) {
                    return Err(format!(
                        "`crop`: {}x{} is not a part of {}x{}",
                        wanted[0], wanted[1], sides[0], sides[1]
                    ));
                }
                let variables = from.variables([f64::from(across), f64::from(down)]);
                let place = |corner: &Option<Expression>, most: u32| {
                    let middle = f64::from(most) / 2.0;
                    let place = corner.as_ref().map_or(middle, |corner| corner.value(&variables));
                    even(place.round().clamp(0.0, f64::from(most)))
                };
                let size = (across, down);
                let corner =
                    (place(&corner[0], sides[0] - across), place(&corner[1], sides[1] - down));
                (vec![Step::Crop { corner, size }], Shape { size, ..from })
            }
            Filter::Pad { width, height, corner, colour } => {
                let wanted = from.size(width, height);
                let sides = [from.size.0, from.size.1];
                let whole = [0, 1].map(|n| match wanted[n].trunc() {
                    0.0 => even(f64::from(sides[n])),
                    side => even(side),
                });
                let fits = |n: usize| (sides[n]..=MAX_SIDE).contains(&whole[n]);
                if !fits(0) || !fits(1) {
                    return Err(format!(
                        "`pad`: {}x{} does not hold pictures of {}x{}",
                        wanted[0], wanted[1], sides[0], sides[1]
                    ));
                }
                let variables = from.variables(whole.map(f64::from));
                let place = |n: usize| {
                    let room = f64::from(whole[n] - sides[n]);
                    let place = corner[n].value(&variables);
                    // What is not inside goes to the middle.
                    even(if (0.0..=room).contains(&place) { place } else { room / 2.0 })
                };
                let size = (whole[0], whole[1]);
                let canvas = |format, colour| Canvas::plain(format, size, colour);
                let yuv = yuv_of(colour.rgb, kind.matrix, kind.range);
                let canvas = yuv
                    .and_then(|yuv| canvas(PixelFormat::Yuv420p, yuv))
                    .and_then(|colour_of| Ok([colour_of, canvas(PixelFormat::Gray, [colour.opacity, 0, 0])?]))
                    .map_err(|e| e.to_string())?;
                let step = Step::Pad { canvas: Box::new(canvas), corner: (place(0), place(1)) };
                (vec![step], Shape { size, ..from })
            }
            Filter::Transpose(rotation, is_flipped) => {
                let mut steps = vec![Step::Turn(*rotation)];
                steps.extend(is_flipped.then_some(Step::FlipDown));
                let (width, height) = from.size;
                let size = rotation.turned_size(width, height);
                let pixels = from.pixels.map(|pixels| pixels.turned(*rotation));
                (steps, Shape { size, pixels })
            }
            Filter::FlipAcross => (vec![Step::FlipAcross], from),
            Filter::FlipDown => (vec![Step::FlipDown], from),
            Filter::PixelShape(pixels) => (Vec::new(), Shape { pixels: *pixels, ..from }),
            Filter::PictureShape(shape) => {
                let pixels = shape.and_then(|shape| {
                    shape_of(
                        u128::from(shape.width()) * u128::from(from.size.1),
                        u128::from(shape.height()) * u128::from(from.size.0),
                    )
                });
                (Vec::new(), Shape { pixels, ..from })
            }
            _ => (Vec::new(), from),
        })
    }

    fn run(&mut self, layer: &mut Layer) -> Result<(), Error> {
        let Layer { picture, alpha, .. } = layer;
        match self {
            Step::Scale(resizers) => {
                resizers[0].fit(picture)?;
                if let Some(alpha) = alpha {
                    resizers[1].fit(alpha)?;
                }
            }
            Step::Crop { corner, size } => {
                for picture in std::iter::once(picture).chain(alpha) {
                    *picture = crop(picture, corner.0, corner.1, size.0, size.1)?;
                }
            }
            Step::Pad { canvas, corner } => {
                *picture = canvas[0].with(picture, corner.0, corner.1)?;
                if let Some(alpha) = alpha {
                    *alpha = canvas[1].with(alpha, corner.0, corner.1)?;
                }
            }
            Step::Turn(rotation) => {
                turn(picture, *rotation)?;
                if let Some(alpha) = alpha {
                    // Only whole pictures are turned, so it gets some colour.
                    let mut whole = Picture::new(PixelFormat::Yuv420p, alpha.width, alpha.height)?;
                    std::mem::swap(&mut whole.planes[0], &mut alpha.planes[0]);
                    std::mem::swap(&mut whole.strides[0], &mut alpha.strides[0]);
                    turn(&mut whole, *rotation)?;
                    whole.planes.truncate(1);
                    whole.strides.truncate(1);
                    *alpha = Picture { format: PixelFormat::Gray, ..whole };
                }
            }
            Step::FlipAcross => {
                for picture in std::iter::once(picture).chain(alpha) {
                    flip_across(picture)?;
                }
            }
            Step::FlipDown => {
                for picture in std::iter::once(picture).chain(alpha) {
                    flip_down(picture)?;
                }
            }
        }
        Ok(())
    }
}

fn turn(picture: &mut Picture, rotation: Rotation) -> Result<(), Error> {
    let empty = Picture {
        format: PixelFormat::Yuv420p,
        width: 0,
        height: 0,
        planes: Vec::new(),
        strides: Vec::new(),
    };
    let whole = std::mem::replace(picture, empty);
    *picture = Frame::try_from(whole)?.rotated(rotation).into();
    Ok(())
}

/// Steps that do the same to every picture.
#[derive(Clone)]
struct Steps(Vec<Step>);

impl Work for Steps {
    fn run(&mut self, layer: &mut Layer, _: Moment) -> Result<(), Error> {
        self.0.iter_mut().try_for_each(|step| step.run(layer))
    }

    fn another(&self) -> Box<dyn Work> {
        Box::new(self.clone())
    }
}

impl Steps {
    fn stage(steps: Vec<Step>) -> Box<dyn Stage> {
        Box::new(Crew::new(true, Box::new(Steps(steps))))
    }
}

/// Lets pictures pass by a filter while it is switched off.
struct While {
    enable: Expression,
    stage: Box<dyn Stage>,
    size: [f64; 2],
    count: u64,
}

impl Stage for While {
    fn push(&mut self, shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        let variables =
            [self.count as f64, shot.seconds(), self.size[0], self.size[1], f64::NAN];
        self.count += 1;
        // Half and more is on, as in ffmpeg.
        if self.enable.of(&variables).abs() >= 0.5 {
            return self.stage.push(shot, out);
        }
        // What the filter still holds comes first.
        self.stage.finish(shot.time, out)?;
        out.push_back(shot);
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        self.stage.finish(end, out)
    }

    fn use_hands(&mut self, hands: &Hands) {
        self.stage.use_hands(hands);
    }
}

/// The even number at or below another one, which is not negative.
fn even(number: f64) -> u32 {
    number as u32 / 2 * 2
}

/// The size that `scale` gives a picture. 0 is for the size it has, and `-n`
/// for the multiple of `n` that keeps its shape best.
fn scaled_size(from: (u32, u32), wanted: [f64; 2], fit: Fit) -> Result<(u32, u32), String> {
    let wrong = || format!("`scale`: there is no picture of {}x{}", wanted[0], wanted[1]);
    let most = i64::from(MAX_SIDE);
    if !wanted.iter().all(|side| (-f64::from(MAX_SIDE)..=f64::from(MAX_SIDE)).contains(side)) {
        return Err(wrong());
    }
    let sides = [i64::from(from.0), i64::from(from.1)];
    let mut size = [0, 1].map(|n| match wanted[n] as i64 {
        0 => sides[n],
        side => side,
    });
    // The side `n` that goes with the other one, as a multiple of `step`.
    let matching = |n: usize, other: i64, step: i64| {
        let unit = sides[1 - n] * step;
        (2 * other * sides[n] + unit) / (2 * unit) * step
    };
    match size.map(|side| side < 0) {
        [true, true] => size = sides,
        [true, false] => size[0] = matching(0, size[1], -size[0]),
        [false, true] => size[1] = matching(1, size[0], -size[1]),
        [false, false] => {}
    }
    let other = [matching(0, size[1], 1), matching(1, size[0], 1)];
    match fit {
        Fit::Stretch => {}
        Fit::Inside => size = [size[0].min(other[0]), size[1].min(other[1])],
        Fit::Around => size = [size[0].max(other[0]), size[1].max(other[1])],
    }
    if !size.iter().all(|side| (1..=most).contains(side)) {
        return Err(wrong());
    }
    Ok((size[0] as u32, size[1] as u32))
}

/// Takes the pictures that are finished.
pub type Take<'a> = dyn FnMut(Frame) -> Result<(), Failure> + 'a;

/// All filters of a video, one after the other.
pub struct Chain {
    line: Line,
    shape: Shape,
    pace: Pace,
    /// The time of the output that is 0 for the filters.
    zero: i64,
    /// Until when the last picture is shown, at least and at most.
    held_to: (Duration, Duration),
}

/// A time as the filters count it.
fn nanos(time: Duration) -> i64 {
    i64::try_from(time.as_nanos()).unwrap_or(i64::MAX)
}

impl Chain {
    /// `shape`, `colour` and `rate` are those of the pictures that come in. A
    /// constant rate has a picture at `origin`, and `zero` is the time from which
    /// the filters count. With 0 for `threads` they use all cores.
    pub fn new(
        filters: &[Filter],
        shape: Shape,
        colour: lite_encoder::media::Colour,
        rate: Option<(u32, u32)>,
        (origin, zero): (Duration, Duration),
        threads: usize,
    ) -> Result<Self, Failure> {
        if shape.size.0 == 0 || shape.size.1 == 0 {
            return Err(Failure::unsupported("the input does not say how large its pictures are"));
        }
        let zero = nanos(zero);
        let link = Link {
            shape,
            colour,
            kind: YuvKind::of_video(colour, shape.size.1),
            samples: Samples::Yuv,
            has_alpha: false,
            rate,
            unit: 1e-6,
            tick: 1e-6,
            origin: nanos(origin).saturating_sub(zero),
        };
        let mut stages: Vec<Box<dyn Stage>> = vec![Resizer::entry(link.shape.size)];
        let mut link = link;
        // What comes out are frames, and these are yuv420p.
        for (number, filter) in filters.iter().chain([&Filter::SameFormat]).enumerate() {
            let spot = Spot { number, speaks: true, is_real: true, gives_rgb: false };
            let (more, after) = filter.stage(link, &spot).map_err(Failure::usage)?;
            stages.extend(more);
            link = after;
        }
        // The first one has nothing to do for most films.
        Hands::new(threads).lend(&mut stages[1..]);
        Ok(Chain {
            line: Line::new(stages),
            shape: link.shape,
            pace: Pace::default(),
            zero,
            held_to: (Duration::ZERO, Duration::MAX),
        })
    }

    /// The shape of the pictures that come out.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Say until when the last picture is shown, at least and at most. Without
    /// it that is as long as the others on average.
    pub fn hold_to(&mut self, least: Duration, most: Duration) {
        self.held_to = (least, most);
    }

    pub fn push(&mut self, frame: Frame, take: &mut Take) -> Result<(), Failure> {
        let time = nanos(frame.pts);
        self.pace.see(time);
        let layer = Arc::new(Layer::new(Picture::from(frame), None));
        self.line.push(Shot { time: time - self.zero, layer: Some(layer), is_key: false, tags: None });
        self.give(take)
    }

    /// Give out what is left after the last picture.
    pub fn finish(&mut self, take: &mut Take) -> Result<(), Failure> {
        if self.pace.last().is_none() {
            return Ok(());
        }
        let (least, most) = self.held_to;
        let end = self.pace.end().max(nanos(least)).min(nanos(most));
        self.line.finish(end - self.zero);
        self.give(take)
    }

    fn give(&mut self, take: &mut Take) -> Result<(), Failure> {
        while let Some(shot) = self.line.next()? {
            let time = shot.time.saturating_add(self.zero);
            if let Some(frame) = (Shot { time, ..shot }).into_frame()? {
                take(frame)?;
            }
        }
        Ok(())
    }
}

/// Brings pictures of any size to the same one.
#[derive(Clone)]
pub struct Resizer {
    size: (u32, u32),
    kernel: Kernel,
    /// The format that comes out, if it is another one.
    out: Option<PixelFormat>,
    /// For pictures of the size next to it.
    scaler: Option<((u32, u32), Scaler)>,
}

impl Resizer {
    pub fn new(size: (u32, u32), kernel: Kernel) -> Self {
        Resizer { size, kernel, out: None, scaler: None }
    }

    /// Filters work on pictures of one size, but a stream may change it.
    pub fn entry(size: (u32, u32)) -> Box<dyn Stage> {
        let resizers = [(); 2].map(|()| Resizer::new(size, BICUBIC));
        Steps::stage(vec![Step::Scale(Box::new(resizers))])
    }

    pub fn fit(&mut self, picture: &mut Picture) -> Result<(), Error> {
        let from = (picture.width, picture.height);
        if from == self.size {
            return Ok(());
        }
        let scaler = match self.scaler.take().filter(|(size, _)| *size == from) {
            Some((_, scaler)) => scaler,
            None => {
                let job = ScaleJob {
                    out_width: self.size.0,
                    out_height: self.size.1,
                    out_format: self.out.unwrap_or(picture.format),
                    kernel: self.kernel,
                    // Neither changes, so it does not matter which they are.
                    matrix: Matrix::Bt709,
                    in_range: Range::Limited,
                    out_range: Range::Limited,
                };
                Scaler::new(from.0, from.1, picture.format, &job)?
            }
        };
        *picture = scaler.run(picture)?;
        self.scaler = Some((from, scaler));
        Ok(())
    }

    pub fn fit_frame(&mut self, frame: Frame) -> Result<Frame, Error> {
        if (frame.width, frame.height) == self.size {
            return Ok(frame);
        }
        let (pts, concealed_macroblocks) = (frame.pts, frame.concealed_macroblocks);
        let mut picture = Picture::from(frame);
        self.fit(&mut picture)?;
        let scaled = Frame::try_from(picture)?;
        Ok(Frame { pts, concealed_macroblocks, ..scaled })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Colours of which nothing is known.
    const UNKNOWN: lite_encoder::media::Colour = lite_encoder::media::Colour {
        primaries: 2,
        transfer: 2,
        matrix: 2,
        full_range: None,
    };

    fn one(text: &str) -> Filter {
        let mut filters = parse(text).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(filters.len(), 1, "{text}");
        filters.remove(0)
    }

    /// A size, and the shape of a pixel or 0:1.
    type Made = ((u32, u32), (u32, u32));

    /// What filters make of 192x144 pictures.
    fn shape(text: &str) -> Result<Made, String> {
        shape_from((192, 144), text)
    }

    fn shape_from(size: (u32, u32), text: &str) -> Result<Made, String> {
        let from = Shape { size, pixels: Some(PixelAspect::SQUARE) };
        let chain = Chain::new(&parse(text)?, from, UNKNOWN, None, (Duration::ZERO, Duration::ZERO), 1);
        let Shape { size, pixels } = chain.map_err(|e| e.message)?.shape();
        Ok((size, pixels.map_or((0, 1), |pixels| (pixels.width(), pixels.height()))))
    }

    /// The numbers are those of ffmpeg 8.1.
    #[test]
    fn sizes_and_shapes_are_those_of_ffmpeg() {
        for (text, size, pixels) in [
            ("scale=100:-1", (100, 75), (1, 1)),
            ("scale=101:-1", (101, 76), (304, 303)),
            ("scale=-2:101", (134, 101), (202, 201)),
            ("scale=-1:50", (67, 50), (200, 201)),
            ("scale=iw*0.3:-4", (57, 44), (176, 171)),
            ("scale=-1:-1", (192, 144), (1, 1)),
            ("scale=0:100", (192, 100), (25, 36)),
            ("scale=h=100", (192, 100), (25, 36)),
            ("scale=100x50", (100, 50), (2, 3)),
            ("scale=hd720", (1280, 720), (3, 4)),
            ("scale=s=100x50:flags=lanczos", (100, 50), (2, 3)),
            ("scale=trunc(iw/2)*2:min(100\\,ih)", (192, 100), (25, 36)),
            ("scale='min(100,iw)':-2", (100, 76), (76, 75)),
            ("scale=-3:77", (102, 77), (154, 153)),
            ("scale=iw:ow/a", (192, 144), (1, 1)),
            ("scale=oh*2:50", (100, 50), (2, 3)),
            ("scale=ih*dar:ih", (192, 144), (1, 1)),
            ("scale=100:100:force_original_aspect_ratio=decrease", (100, 75), (1, 1)),
            ("scale=101:77:force_original_aspect_ratio=increase", (103, 77), (308, 309)),
            ("scale=101:-1:force_original_aspect_ratio=decrease", (101, 76), (304, 303)),
            ("crop=101:77", (100, 76), (1, 1)),
            ("crop=100", (100, 144), (1, 1)),
            ("crop=iw*0.7:ih*0.9", (134, 130), (1, 1)),
            ("crop=iw/1.7:ih/1.3", (112, 110), (1, 1)),
            ("pad=201:151:3:5", (200, 150), (1, 1)),
            ("pad=iw+20:ih+10:20:0", (212, 154), (1, 1)),
            ("pad=0:200", (192, 200), (1, 1)),
            ("transpose", (144, 192), (1, 1)),
            ("setsar=16/11", (192, 144), (16, 11)),
            ("setsar=1.5", (192, 144), (3, 2)),
            ("setsar=0", (192, 144), (0, 1)),
            ("setdar=16/9", (192, 144), (4, 3)),
            ("setdar=1.777", (192, 144), (4, 3)),
            ("setsar=16/11,transpose", (144, 192), (11, 16)),
            ("setsar=16/11,scale=100:100", (100, 100), (64, 33)),
            ("setsar=0,scale=100:100", (100, 100), (0, 1)),
            ("scale=iw/2:ih/2,crop=iw/2:ih/2,pad=iw+2:ih+4", (50, 40), (1, 1)),
            (
                "scale=1280:720:force_original_aspect_ratio=decrease,\
                 pad=1280:720:(ow-iw)/2:(oh-ih)/2",
                (1280, 720),
                (1, 1),
            ),
        ] {
            let made = shape(text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(made.0, size, "{text}");
            assert_eq!(made.1, pixels, "{text}");
        }
        assert_eq!(shape_from((191, 143), "crop=iw:ih").unwrap().0, (190, 142));
        assert_eq!(shape_from((191, 143), "scale=iw/2:-1").unwrap(), ((95, 71), (13561, 13585)));
        assert_eq!(shape_from((191, 143), "pad=iw+1:ih+1").unwrap().0, (192, 144));
    }

    #[test]
    fn a_size_that_cannot_be_is_refused() {
        for (text, reason) in [
            ("scale=iw/0:100", "infx100"),
            ("scale=20000:100", "20000x100"),
            ("scale=100:-2*iw*iw", "100x"),
            ("scale=ow:100", "NaNx100"),
            ("scale=-1:16000", "-1x16000"),
            ("scale=2:-30000", "2x-30000"),
            ("crop=200:50", "200x50 is not a part of 192x144"),
            ("crop=0:50", "0x50"),
            ("crop=1:50", "1x50"),
            ("crop=-5:50", "-5x50"),
            ("crop=iw/0", "infx144"),
            ("pad=100:150", "100x150 does not hold pictures of 192x144"),
            ("pad=-10:150", "-10x150"),
            ("pad=1e5:150", "100000x150"),
            ("pad=100000:150", "100000x150"),
        ] {
            let error = shape(text).unwrap_err();
            assert!(error.contains(reason), "{text}: {error}");
        }
        // As when an input does not know its size.
        assert!(shape_from((0, 0), "hflip").is_err());
    }

    #[test]
    fn what_is_not_known_is_named_with_what_there_is() {
        for (text, reasons) in [
            ("", &["no filter ``", "scale, crop, pad, fps"][..]),
            ("scale=2:2,,hflip", &["no filter ``"]),
            ("blur=3", &["no filter `blur`", "transpose, hflip, vflip"]),
            ("scale=2:2:size=2", &["size", "`w` and `h`"]),
            ("scale=2", &["`scale`: h"]),
            ("scale=size=2", &["`2` is not a size"]),
            ("scale=2:2:foo=1", &["`scale` has no option `foo`", "w, h, flags"]),
            ("scale=2:2:flags=fast+bicubic", &["`fast` is not known", "lanczos, spline"]),
            ("scale=2:2:force_original_aspect_ratio=up", &["`up`", "disable, decrease"]),
            ("scale=foo:2", &["`scale`: w: `foo` is not known; there are iw"]),
            ("crop=w=2:3", &["`crop`: say which option `3` is for"]),
            ("crop=2:2:t", &["`crop`: x: `t` is not known"]),
            ("pad=200:200:0:0:mauve", &["`mauve` is not a colour like red"]),
            ("pad=200:200:0:0:#12345", &["`#12345`"]),
            ("hflip=1", &["`hflip` has no option for `1`; it has none"]),
            ("transpose=4", &["`transpose`: dir: `4`", "clock, cclock"]),
            ("fps=0", &["`fps`: fps: `0`"]),
            ("fps=1001", &["up to 1000"]),
            ("fps=1:2", &["no option for `2`"]),
            ("setsar=16:11", &["`setsar` has no option for `11`"]),
            ("setsar=101", &["1/100 to 100"]),
            ("setdar=1/0", &["`1/0`"]),
            ("format=rgb48", &["yuv420p"]),
            ("scale='2:2", &["a `'` is missing"]),
        ] {
            let error = parse(text).unwrap_err();
            for reason in reasons {
                assert!(error.contains(reason), "{text}: {error}");
            }
        }
    }

    #[test]
    fn options_have_names_or_an_order() {
        assert_eq!(one("crop=10:20:3:4"), one("crop=x=3:y=4:out_h=20:out_w=10"));
        assert_eq!(one(" crop = 10 : 20 "), one("crop=10:20"));
        assert_eq!(one("scale=10:20:flags=bilinear"), one("scale=10:20:bilinear"));
        assert_eq!(one("scale=10:20:flags=spline+accurate_rnd"), one("scale=10:20:spline"));
        assert_eq!(one("scale=10:h=20:w=30"), one("scale=30:20"));
        assert_eq!(one("transpose=1"), one("transpose=dir=clock"));
        assert_eq!(one("format=yuv420p|gray"), Filter::SameFormat);
        assert_eq!(scale_to("10x20").unwrap(), one("scale=10:20"));
        assert!(scale_to("10").is_err() && scale_to("0x20").is_err());
        assert_eq!(parse("hflip,vflip").unwrap(), [Filter::FlipAcross, Filter::FlipDown]);
        for (name, colour) in [("red", [255, 0, 0]), ("#010203", [1, 2, 3]), ("0xFfFe00", [255, 254, 0])]
        {
            assert!(matches!(one(&format!("pad=color={name}")), Filter::Pad { colour: c, .. } if c.rgb == colour));
        }
        assert_eq!(split("a,'b,c',d\\,e,", ',').unwrap(), ["a", "b,c", "d,e", ""]);
    }

    #[test]
    fn rates_are_exact() {
        for (text, expected) in [
            ("25", (25, 1)),
            ("29.97", (2997, 100)),
            ("12.5", (25, 2)),
            ("30000/1001", (30_000, 1_001)),
            ("50/2", (25, 1)),
            ("1/600", (1, 600)),
            ("2.5/0.5", (5, 1)),
            ("ntsc_film", (24_000, 1_001)),
        ] {
            assert_eq!(rate(text), Ok(expected), "{text}");
        }
        for wrong in ["", "0", "-1", "1/0", "x", "1e3", "1000.5", "9999999999999", "1/2/3", ".", "+5"] {
            assert!(rate(wrong).is_err(), "{wrong}");
        }
    }

    /// 6x4 pictures whose samples say where they are.
    fn picture(millis: u64) -> Frame {
        Frame {
            pts: Duration::from_millis(millis),
            width: 6,
            height: 4,
            planes: [
                (0..24).map(|n| n / 6 * 16 + n % 6).collect(),
                (0..6).map(|n| 100 + n / 3 * 16 + n % 3).collect(),
                (0..6).map(|n| 200 + n / 3 * 16 + n % 3).collect(),
            ],
            strides: [6, 3, 3],
            concealed_macroblocks: 0,
        }
    }

    fn run(text: &str, frames: impl IntoIterator<Item = Frame>) -> Result<Vec<Frame>, Failure> {
        let shape = Shape { size: (6, 4), pixels: None };
        let mut chain =
            Chain::new(&parse(text).unwrap(), shape, UNKNOWN, None, (Duration::ZERO, Duration::ZERO), 2)?;
        let mut made = Vec::new();
        let mut take = |frame| {
            made.push(frame);
            Ok(())
        };
        for frame in frames {
            chain.push(frame, &mut take)?;
        }
        chain.finish(&mut take)?;
        let size = chain.shape().size;
        assert!(made.iter().all(|frame| (frame.width, frame.height) == size));
        Ok(made)
    }

    #[test]
    fn pictures_are_cut_turned_and_mirrored_as_they_should() {
        let luma = |text: &str| -> Vec<u8> {
            let mut made = run(text, [picture(7)]).unwrap_or_else(|e| panic!("{text}: {}", e.message));
            assert_eq!(made.len(), 1);
            assert_eq!(made[0].pts, Duration::from_millis(7));
            std::mem::take(&mut made[0].planes[0])
        };
        assert_eq!(luma("crop=2:2:2:0"), [2, 3, 18, 19]);
        // In the middle, which is not between two chroma samples.
        assert_eq!(luma("crop=2:2"), [2, 3, 18, 19]);
        assert_eq!(luma("crop=4:2:3:3"), [34, 35, 36, 37, 50, 51, 52, 53]);
        assert_eq!(luma("crop=2:2:3.4:1.9"), [34, 35, 50, 51]);
        assert_eq!(luma("crop=2:2:(iw-ow):-5"), [4, 5, 20, 21]);
        assert_eq!(luma("hflip,crop=2:2:0:0"), [5, 4, 21, 20]);
        assert_eq!(luma("vflip,crop=2:2:0:0"), [48, 49, 32, 33]);
        // Named after where the upper left corner goes.
        assert_eq!(luma("transpose=clock,crop=2:2:0:0"), [48, 32, 49, 33]);
        assert_eq!(luma("transpose=cclock,crop=2:2:0:0"), [5, 21, 4, 20]);
        assert_eq!(luma("transpose=cclock_flip,crop=2:2:0:0"), [0, 16, 1, 17]);
        assert_eq!(luma("transpose=clock_flip,crop=2:2:0:0"), [53, 37, 52, 36]);
        let padded = luma("pad=10:6:3:2:white");
        assert_eq!(padded[..20], [235; 20]);
        assert_eq!(padded[20..30], [235, 235, 0, 1, 2, 3, 4, 5, 235, 235]);
        // Out of the picture goes to the middle.
        assert_eq!(luma("pad=10:4:5:0")[..10], [16, 16, 0, 1, 2, 3, 4, 5, 16, 16]);
        assert_eq!(luma("pad=10:4:-1:0")[..10], [16, 16, 0, 1, 2, 3, 4, 5, 16, 16]);
        let chroma = run("crop=2:2:2:2,hflip", [picture(0)]).unwrap();
        assert_eq!((&chroma[0].planes[1][..], &chroma[0].planes[2][..]), (&[117][..], &[217][..]));
    }

    #[test]
    fn a_rate_leaves_pictures_out_and_repeats_them() {
        let numbers = |text: &str, times: &[u64]| -> Vec<(u64, u8)> {
            let frames = times.iter().enumerate().map(|(n, &time)| {
                let mut frame = picture(time);
                frame.planes[0].fill(n as u8);
                frame
            });
            let made = run(text, frames).unwrap();
            made.iter().map(|frame| (frame.pts.as_millis() as u64, frame.planes[0][0])).collect()
        };
        let times = [0, 100, 200, 300, 400, 500];
        assert_eq!(numbers("fps=5", &times), [(0, 0), (200, 2), (400, 4)]);
        let twice = numbers("fps=20", &times);
        assert_eq!(twice.len(), 12);
        assert_eq!(twice[..5], [(0, 0), (50, 0), (100, 1), (150, 1), (200, 2)]);
        // One after the other, and with other filters around them.
        let both = [(0, 0), (100, 0), (200, 2), (300, 2), (400, 4), (500, 4)];
        assert_eq!(numbers("hflip,fps=5,fps=10,vflip", &times), both);
        // The last picture is shown as long as the others on average.
        assert_eq!(numbers("fps=50", &[0, 40]).len(), 4);
        assert_eq!(numbers("fps=1", &[0]), [(0, 0)]);
        assert_eq!(numbers("fps=100", &[0]).len(), 4);
        assert!(run("fps=5", []).unwrap().is_empty());
        let error = run("fps=1", [picture(0), picture(4_000_000)]).unwrap_err();
        assert!(error.message.contains("no new picture for 3999 s"), "{}", error.message);
    }

    #[test]
    fn filters_get_pictures_of_one_size() {
        let mut small = picture(40);
        (small.width, small.height) = (3, 2);
        small.planes = [vec![9; 6], vec![99; 2], vec![199; 2]];
        small.strides = [3, 2, 2];
        let made = run("crop=4:2:0:0", [picture(0), small, picture(80)]).unwrap();
        assert_eq!(made[0].planes, made[2].planes);
        assert_eq!(made[1].planes, [vec![9; 8], vec![99; 2], vec![199; 2]]);
    }

    #[test]
    fn pictures_of_another_size_are_scaled() {
        let mut resizer = Resizer::new((64, 48), BICUBIC);
        // Luma that grows from left to right, wherever the picture is cut.
        let picture = |width: u32, height: u32| {
            let row = (0..width).map(|x| (16 + 200 * x / width) as u8);
            let luma: Vec<u8> = (0..height).flat_map(|_| row.clone()).collect();
            let chroma = |value| vec![value; (width.div_ceil(2) * height.div_ceil(2)) as usize];
            let half = width.div_ceil(2) as usize;
            Frame {
                pts: Duration::from_millis(u64::from(width)),
                width,
                height,
                planes: [luma, chroma(90), chroma(160)],
                strides: [width as usize, half, half],
                concealed_macroblocks: 0,
            }
        };
        let expected = picture(64, 48);
        for (width, height) in [(64, 48), (32, 24), (33, 25), (128, 96), (128, 96), (32, 96)] {
            let frame = resizer.fit_frame(picture(width, height)).unwrap();
            assert_eq!((frame.width, frame.height), (64, 48));
            assert_eq!(frame.pts.as_millis(), u128::from(width));
            for (made, expected) in frame.planes.iter().zip(&expected.planes) {
                assert_eq!(made.len(), expected.len());
                assert!(made.iter().zip(expected).all(|(a, b)| a.abs_diff(*b) <= 6));
            }
        }
    }
}
