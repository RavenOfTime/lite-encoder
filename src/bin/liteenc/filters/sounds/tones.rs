//! Filters of second order: `lowpass`, `highpass`, `bandpass`, `bandreject`,
//! `allpass`, `bass`, `treble`, `lowshelf`, `highshelf`, `tiltshelf`, `equalizer`
//! and `biquad`.

use lite_encoder::audio::{Biquad, ChannelLayout, Response, Width};

use super::super::stage::Spot;
use super::super::{Names, Options};
use super::entry::{Custom, Entry, Switch};
use super::Changed;
use crate::sound_filters::SPEAKERS;

const FREQUENCY: Names = &["frequency", "f"];
const KIND: Names = &["width_type", "t"];
const WIDTH: Names = &["width", "w"];
const GAIN: Names = &["gain", "g"];
const POLES: Names = &["poles", "p"];
const MIX: Names = &["mix", "m"];
const CHANNELS: Names = &["channels", "c"];
const NORMAL: Names = &["normalize", "n"];
const FORM: Names = &["transform", "a"];
const PRECISION: Names = &["precision", "r"];
const BLOCK: Names = &["blocksize", "b"];

const SHELF: &[Names] =
    &[FREQUENCY, KIND, WIDTH, GAIN, POLES, MIX, CHANNELS, NORMAL, FORM, PRECISION, BLOCK];
const PASS: &[Names] = &[FREQUENCY, KIND, WIDTH, POLES, MIX, CHANNELS, NORMAL, FORM, PRECISION, BLOCK];

/// One of them; they all go on when they are switched off.
const fn entry(
    name: &'static str,
    options: &'static [Names],
    new: fn(&Options) -> Result<Custom, String>,
) -> Entry {
    Entry { name, options, switch: Switch::Hears, new }
}

/// The filters, each with the frequency and the width that it usually has.
pub const FILTERS: &[Entry] = &[
    entry("highpass", PASS, |options| {
        let is_steep = has_two_poles(options)?;
        let response = if is_steep { Response::HighPass } else { Response::GentleHighPass };
        tone("highpass", options, response, 3000.0, 0.707)
    }),
    entry("lowpass", PASS, |options| {
        let is_steep = has_two_poles(options)?;
        let response = if is_steep { Response::LowPass } else { Response::GentleLowPass };
        tone("lowpass", options, response, 500.0, 0.707)
    }),
    entry(
        "equalizer",
        &[FREQUENCY, KIND, WIDTH, GAIN, MIX, CHANNELS, NORMAL, FORM, PRECISION, BLOCK],
        |options| tone("equalizer", options, Response::Peak(gain(options)?), 0.0, 1.0),
    ),
    entry("bass", SHELF, |options| {
        let gain = gain(options)?;
        let is_steep = has_two_poles(options)?;
        let response = if is_steep { Response::Bass(gain) } else { Response::GentleLowShelf(gain) };
        tone("bass", options, response, 100.0, 0.5)
    }),
    entry("treble", SHELF, |options| {
        let gain = gain(options)?;
        let is_steep = has_two_poles(options)?;
        let response = if is_steep { Response::Treble(gain) } else { Response::GentleHighShelf(gain) };
        tone("treble", options, response, 3000.0, 0.5)
    }),
    entry("lowshelf", SHELF, |options| {
        let gain = gain(options)?;
        let is_steep = has_two_poles(options)?;
        let response = if is_steep { Response::LowShelf(gain) } else { Response::GentleLowShelf(gain) };
        tone("lowshelf", options, response, 100.0, 0.5)
    }),
    entry("highshelf", SHELF, |options| {
        let gain = gain(options)?;
        let is_steep = has_two_poles(options)?;
        let response = if is_steep { Response::HighShelf(gain) } else { Response::GentleHighShelf(gain) };
        tone("highshelf", options, response, 3000.0, 0.5)
    }),
    entry("tiltshelf", SHELF, |options| {
        let gain = gain(options)?;
        let is_steep = has_two_poles(options)?;
        let response = if is_steep { Response::Tilt(gain) } else { Response::GentleTilt(gain) };
        tone("tiltshelf", options, response, 3000.0, 0.5)
    }),
    entry(
        "bandpass",
        &[FREQUENCY, KIND, WIDTH, &["csg"], MIX, CHANNELS, NORMAL, FORM, PRECISION, BLOCK],
        |options| {
            // With a constant skirt the peak is as high as the quality.
            let has_skirt = options.flag("csg", false)?;
            let response = if has_skirt { Response::BandPassSkirt } else { Response::BandPass };
            tone("bandpass", options, response, 3000.0, 0.5)
        },
    ),
    entry(
        "bandreject",
        &[FREQUENCY, KIND, WIDTH, MIX, CHANNELS, NORMAL, FORM, PRECISION, BLOCK],
        |options| tone("bandreject", options, Response::BandReject, 3000.0, 0.5),
    ),
    entry(
        "allpass",
        &[FREQUENCY, KIND, WIDTH, MIX, CHANNELS, NORMAL, &["order", "o"], FORM, PRECISION],
        |options| {
            let is_steep = options.number("order", 2.0, 1.0, 2.0)? >= 2.0;
            let response = if is_steep { Response::AllPass } else { Response::GentleAllPass };
            tone("allpass", options, response, 3000.0, 0.707)
        },
    ),
    entry(
        "biquad",
        &[
            &["a0"],
            &["a1"],
            &["a2"],
            &["b0"],
            &["b1"],
            &["b2"],
            MIX,
            CHANNELS,
            NORMAL,
            FORM,
            PRECISION,
            BLOCK,
        ],
        by_numbers,
    ),
];

fn gain(options: &Options) -> Result<f64, String> {
    options.number("gain", 0.0, -900.0, 900.0)
}

fn has_two_poles(options: &Options) -> Result<bool, String> {
    Ok(options.number("poles", 2.0, 1.0, 2.0)? >= 2.0)
}

/// What all of them have besides their shape.
#[derive(Clone)]
struct Rest {
    mix: f64,
    /// By number, or 100 and more for places in [`SPEAKERS`]; `None` is all.
    channels: Option<Vec<usize>>,
    is_normal: bool,
}

/// The channels in a list such as `FL|FR`, which is `None` for all.
pub fn some_channels(options: &Options, name: &str) -> Result<Option<Vec<usize>>, String> {
    let Some(names) = options.get(name).filter(|names| *names != "all") else {
        return Ok(None);
    };
    let place = |name: &str| {
        let number = name.strip_prefix('c').and_then(|number| number.parse().ok()).filter(|number| *number < 100);
        number.or(SPEAKERS.iter().position(|(known, _)| *known == name).map(|n| 100 + n))
    };
    let places = names.split(['|', '+']).map(|own| {
        place(own.trim()).ok_or_else(|| options.wrong(name, &format!("`{own}` is not a channel like FL")))
    });
    Ok(Some(places.collect::<Result<_, String>>()?))
}

/// Which of the channels of `layout` such a list means. As in ffmpeg, those that
/// are not there are no mistake.
pub fn are_meant(names: &Option<Vec<usize>>, layout: ChannelLayout) -> Vec<bool> {
    let mut is_meant = vec![names.is_none(); layout.channels()];
    for &name in names.iter().flatten() {
        let place = match name {
            0..100 => Some(name),
            _ => layout.speakers().iter().position(|speaker| *speaker == SPEAKERS[name - 100].1),
        };
        if let Some(is) = place.and_then(|place| is_meant.get_mut(place)) {
            *is = true;
        }
    }
    is_meant
}

impl Rest {
    fn new(options: &Options) -> Result<Self, String> {
        // They are different ways to the same result.
        let forms = ["di", "dii", "tdi", "tdii", "latt", "svf", "zdf"];
        let forms: Vec<(&str, ())> = forms.iter().map(|name| (*name, ())).collect();
        options.choice("transform", (), &forms)?;
        let kinds = ["auto", "s16", "s32", "f32", "f64"].map(|name| (name, ()));
        options.choice("precision", (), &kinds)?;
        if options.number("blocksize", 0.0, 0.0, 32_768.0)? > 0.0 {
            return Err(options.wrong("blocksize", "going back and forth over blocks is not done here"));
        }
        Ok(Rest {
            mix: options.number("mix", 1.0, 0.0, 1.0)?,
            channels: some_channels(options, "channels")?,
            is_normal: options.flag("normalize", false)?,
        })
    }

    fn filter(
        self,
        make: impl Fn(usize, u32, &Spot) -> Option<Biquad> + Send + Sync + 'static,
    ) -> Custom {
        Custom::steady(move |link, spot| {
            let is_meant = are_meant(&self.channels, link.layout);
            let mut filter = make(link.channels(), link.rate, spot);
            if self.is_normal {
                filter = filter.map(Biquad::normal);
            }
            let mix = self.mix;
            Ok(Box::new(Changed(move |samples: &mut [f32], _| {
                if let Some(filter) = &mut filter {
                    filter.process(samples, mix, |channel| is_meant[channel]);
                }
            })))
        })
    }
}

/// `width` as `width_type` has it.
pub fn width(options: &Options, usual: f64) -> Result<Width, String> {
    let width = options.number("width", usual, 0.0, 99_999.0)?;
    let kinds = [
        ("h", Width::Hertz(width)),
        ("q", Width::Quality(width)),
        ("o", Width::Octaves(width)),
        ("s", Width::Slope(width)),
        ("k", Width::Hertz(width * 1000.0)),
        ("1", Width::Hertz(width)),
        ("2", Width::Octaves(width)),
        ("3", Width::Quality(width)),
        ("4", Width::Slope(width)),
        ("5", Width::Hertz(width * 1000.0)),
    ];
    options.choice("width_type", Width::Quality(width), &kinds)
}

fn tone(
    name: &str,
    options: &Options,
    response: Response,
    frequency: f64,
    usual: f64,
) -> Result<Custom, String> {
    let frequency = options.number("frequency", frequency, 0.0, 999_999.0)?;
    let width = width(options, usual)?;
    let name = name.to_string();
    Ok(Rest::new(options)?.filter(move |channels, rate, spot| {
        // As in ffmpeg, where that is no reason to stop.
        let is_there = frequency > 0.0 && frequency < f64::from(rate) / 2.0;
        if !is_there {
            let text = "is not between 0 and half of the sample rate, so the sound stays as it is";
            spot.say(&name, format_args!("{frequency} Hz {text}"));
        }
        is_there.then(|| Biquad::new(channels, rate, response, frequency, width))
    }))
}

fn by_numbers(options: &Options) -> Result<Custom, String> {
    let most = f64::from(i32::MAX);
    let number = |name: &str, usual: f64| options.number(name, usual, -most, most);
    let back = [number("a0", 1.0)?, number("a1", 0.0)?, number("a2", 0.0)?];
    let ahead = [number("b0", 0.0)?, number("b1", 0.0)?, number("b2", 0.0)?];
    if back[0] == 0.0 {
        return Err(options.wrong("a0", "nothing can be divided by 0"));
    }
    Ok(Rest::new(options)?.filter(move |channels, _, _| Some(Biquad::of(channels, ahead, back))))
}
