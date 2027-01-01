//! Filters that follow a curve: `aemphasis`, `crystalizer`, `superequalizer` and
//! `firequalizer`.

use std::cell::RefCell;
use std::collections::VecDeque;

use lite_encoder::audio::{
    band_answer, curve_answer, Convolver, Curve, Emphasis, Taper, BANDS, BAND_DELAY,
};

use super::super::stage::{Sound, Stage};
use super::super::{Names, Options};
use super::entry::{Custom, Entry, Switch};
use super::{Stream, Streamed};
use crate::expression::Expression;
use crate::run::Failure;

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "aemphasis",
        options: &[&["level_in"], &["level_out"], &["mode"], &["type"]],
        switch: Switch::Hears,
        new: emphasis,
    },
    Entry { name: "crystalizer", options: &[&["i"], &["c"]], switch: Switch::Hears, new: sharper },
    Entry { name: "superequalizer", options: &BAND_NAMES, switch: Switch::None, new: bands },
    Entry {
        name: "firequalizer",
        options: &[
            &["gain"],
            &["gain_entry"],
            &["delay"],
            &["accuracy"],
            &["wfunc"],
            &["fixed"],
            &["multi"],
            &["zero_phase"],
            &["scale"],
            &["dumpfile"],
            &["dumpscale"],
            &["fft2"],
            &["min_phase"],
        ],
        switch: Switch::None,
        new: curve,
    },
];

fn emphasis(options: &Options) -> Result<Custom, String> {
    let level_in = options.number("level_in", 1.0, 0.0, 64.0)?;
    let level_out = options.number("level_out", 1.0, 0.0, 64.0)?;
    let modes = [("reproduction", false), ("production", true), ("0", false), ("1", true)];
    let is_production = options.choice("mode", false, &modes)?;
    let curves = [
        ("col", Curve::Columbia),
        ("emi", Curve::Emi),
        ("bsi", Curve::Bsi),
        ("riaa", Curve::Riaa),
        ("cd", Curve::Cd),
        ("50fm", Curve::Fm50),
        ("75fm", Curve::Fm75),
        ("50kf", Curve::Shelf50),
        ("75kf", Curve::Shelf75),
    ];
    let numbers = curves.iter().enumerate().map(|(n, (_, curve))| (n.to_string(), *curve));
    let numbers: Vec<(String, Curve)> = numbers.collect();
    let mut all = curves.to_vec();
    all.extend(numbers.iter().map(|(name, curve)| (name.as_str(), *curve)));
    let curve = options.choice("type", Curve::Cd, &all)?;
    Ok(Custom::in_place(move |link| {
        let mut emphasis = Emphasis::new(link.channels(), link.rate, curve, is_production);
        Ok(move |samples: &mut [f32]| emphasis.process(samples, level_in * level_out))
    }))
}

/// Makes the steps between samples larger, or smaller with less than 0.
fn sharper(options: &Options) -> Result<Custom, String> {
    let intensity = options.number("i", 2.0, -10.0, 10.0)? as f32;
    let has_limit = options.flag("c", true)?;
    Ok(Custom::in_place(move |link| {
        let mut last = vec![0.0_f32; link.channels()];
        Ok(move |samples: &mut [f32]| {
            for frame in samples.chunks_exact_mut(last.len()) {
                for (sample, last) in frame.iter_mut().zip(&mut last) {
                    let now = *sample;
                    if intensity >= 0.0 {
                        *sample = now + intensity * (now - *last);
                        *last = now;
                    } else {
                        *sample = (now - intensity * *last) / (1.0 - intensity);
                        *last = *sample;
                    }
                    if has_limit {
                        *sample = sample.clamp(-1.0, 1.0);
                    }
                }
            }
        })
    }))
}

/// A convolver whose first samples are left out, if that is wanted, or that goes
/// on until nothing of the sound is left.
struct Convolved {
    convolver: Convolver,
    /// Samples of all channels that come behind the end.
    more: usize,
}

impl Stream for Convolved {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        self.convolver.process(samples, out);
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        self.convolver.process(&vec![0.0; self.more], out);
        self.convolver.finish(out);
    }
}

// ----------------------------------------------------------- superequalizer --

const BAND_NAMES: [Names; BANDS] = [
    &["1b"], &["2b"], &["3b"], &["4b"], &["5b"], &["6b"], &["7b"], &["8b"], &["9b"], &["10b"],
    &["11b"], &["12b"], &["13b"], &["14b"], &["15b"], &["16b"], &["17b"], &["18b"],
];

fn bands(options: &Options) -> Result<Custom, String> {
    let mut gains = [1.0; BANDS];
    for (gain, names) in gains.iter_mut().zip(BAND_NAMES) {
        *gain = options.number(names[0], 1.0, 0.0, 20.0)?;
    }
    let filter = Custom::later(move |link, _| {
        let answer = band_answer(link.rate, &gains);
        Ok(Convolved { convolver: Convolver::new(&vec![answer; link.channels()]), more: 0 })
    });
    Ok(filter.with_late(|_| BAND_DELAY))
}

// ------------------------------------------------------------- firequalizer --

/// What the gain can go by. ffmpeg reads the last two as numbers.
const NAMES: [&str; 8] = ["f", "sr", "ch", "chid", "chs", "chlayout", "INF", "inf"];

/// The functions of `gain`, with one number each.
const STEPS: [&str; 2] = ["gain_interpolate", "cubic_interpolate"];

/// An [`Expression`] gives its functions two numbers. This gives a second one to
/// those that have one only.
pub fn with_two(text: &str, functions: &[&str]) -> Result<String, String> {
    let mut made = String::new();
    // For each open bracket whether it belongs to such a function.
    let mut open = Vec::new();
    for letter in text.chars() {
        match letter {
            '(' => {
                let name = made.trim_end();
                open.push(functions.iter().any(|function| name.ends_with(function)));
            }
            ')' if open.pop() == Some(true) => made.push_str(",0"),
            _ => {}
        }
        made.push(letter);
    }
    match open.is_empty() {
        true => Ok(made),
        false => Err(format!("a bracket is open in `{text}`")),
    }
}

/// The points of `gain_entry`, such as `entry(0,0);entry(1000,-6)`.
fn entries(options: &Options) -> Result<Vec<(f64, f64)>, String> {
    let Some(text) = options.get("gain_entry").filter(|text| !text.trim().is_empty()) else {
        return Ok(Vec::new());
    };
    let points = RefCell::new(Vec::new());
    let sum = Expression::of_pictures(text, &NAMES[6..], &["entry"])
        .map_err(|reason| options.wrong("gain_entry", &reason))?;
    sum.at(&[f64::INFINITY; 2], &|_, frequency, gain| {
        points.borrow_mut().push((frequency, gain));
        0.0
    });
    let points = points.into_inner();
    let is_right = points.windows(2).all(|pair| pair[0].0 < pair[1].0);
    if !is_right || points.iter().any(|(frequency, gain)| frequency.is_nan() || gain.is_nan()) {
        return Err(options.wrong("gain_entry", "each entry must have a higher frequency than the last"));
    }
    Ok(points)
}

/// The gain between two points: on a straight line, or smoothly.
fn between(points: &[(f64, f64)], frequency: f64, is_smooth: bool) -> f64 {
    let next = points.partition_point(|(known, _)| *known <= frequency);
    let (Some(from), Some(to)) = (next.checked_sub(1), points.get(next)) else {
        // Beside the points it stays as it is there.
        return points.get(next).or(points.last()).map_or(0.0, |(_, gain)| *gain);
    };
    let from = points[from];
    // How steep it is at a point: in between the slopes on its two sides, and flat
    // at the ends and where it turns.
    let slope = |at: usize| {
        let (Some(before), Some(after)) = (at.checked_sub(1).and_then(|n| points.get(n)), points.get(at + 1))
        else {
            return 0.0;
        };
        let (now_f, now_g) = points[at];
        let left = (now_g - before.1) / (now_f - before.0);
        let right = (after.1 - now_g) / (after.0 - now_f);
        if left * right > 0.0 { 2.0 * left * right / (left + right) } else { 0.0 }
    };
    let width = to.0 - from.0;
    let place = (frequency - from.0) / width;
    if !is_smooth || !from.1.is_finite() || !to.1.is_finite() {
        // Next to nothing at all is nothing at all.
        let step = to.1 - from.1;
        return if place == 0.0 { from.1 } else { from.1 + place * step };
    }
    let (square, cube) = (place * place, place * place * place);
    from.1 * (2.0 * cube - 3.0 * square + 1.0)
        + slope(next - 1) * width * (cube - 2.0 * square + place)
        + to.1 * (3.0 * square - 2.0 * cube)
        + slope(next) * width * (cube - square)
}

fn curve(options: &Options) -> Result<Custom, String> {
    for name in ["dumpfile", "min_phase"] {
        if options.get(name).is_some_and(|value| !matches!(value, "0" | "false" | "no" | "off")) {
            return Err(options.wrong(name, "that is not done here"));
        }
    }
    // These two only make it quicker in ffmpeg.
    options.flag("fixed", false)?;
    options.flag("fft2", false)?;
    let text = options.get("gain").unwrap_or("gain_interpolate(f)");
    let sum = Expression::of_pictures(&with_two(text, &STEPS)?, &NAMES, &STEPS)
        .map_err(|reason| options.wrong("gain", &reason))?;
    let points = entries(options)?;
    let delay = options.number("delay", 0.01, 0.0, 1e10)?;
    let accuracy = options.number("accuracy", 5.0, 0.0, 1e10)?;
    let taper = options.choice("wfunc", Taper::NAMES[1].1, &Taper::NAMES)?;
    let has_each = options.flag("multi", false)?;
    let is_early = options.flag("zero_phase", false)?;
    // Whether the frequency and the gain are logarithms.
    let scales = [
        ("linlin", (false, false)),
        ("linlog", (false, true)),
        ("loglin", (true, false)),
        ("loglog", (true, true)),
    ];
    let (has_octaves, has_decibels) = options.choice("scale", (false, true), &scales)?;
    Ok(Custom::new(move |link, _| {
        let delay = (delay * f64::from(link.rate)) as usize;
        let layout = link.layout;
        let answer = |channel: usize| {
            let mut is_number = true;
            let look = |which: usize, frequency: f64, _: f64| between(&points, frequency, which == 1);
            let gain = |frequency: f64| {
                let frequency = if has_octaves { (frequency / 20.0).log2() } else { frequency };
                let mask = f64::from(layout.mask());
                let place = f64::from((layout.speakers()[channel] as u32).trailing_zeros());
                let channels = layout.channels() as f64;
                let rate = f64::from(link.rate);
                let most = f64::INFINITY;
                let values = [frequency, rate, channel as f64, place, channels, mask, most, most];
                let gain = sum.at(&values, &look);
                let gain = if has_decibels { 10.0_f64.powf(gain / 20.0) } else { gain };
                is_number &= gain.is_finite();
                gain
            };
            let answer = curve_answer(link.rate, delay, accuracy, taper, gain);
            let answer = answer.ok_or("`delay` is too long or `accuracy` too fine for this")?;
            if is_number { Ok(answer) } else { Err("`gain` is not a number for every frequency") }
        };
        let channels = link.channels();
        let answers: Vec<Vec<f32>> = match has_each {
            true => (0..channels).map(answer).collect::<Result<_, _>>()?,
            false => vec![answer(0)?; channels],
        };
        let delay = answers[0].len() / 2;
        let stream = Convolved { convolver: Convolver::new(&answers), more: 2 * delay * channels };
        let stage = Streamed::stage(stream, link, 1.0);
        let early = if is_early { delay as i64 } else { 0 };
        Ok((Box::new(Earlier { stage, early }), link))
    }))
}

/// Gives what a filter makes so many samples earlier.
struct Earlier {
    stage: Box<dyn Stage<Sound>>,
    early: i64,
}

impl Stage<Sound> for Earlier {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let from = out.len();
        self.stage.push(sound, out)?;
        out.iter_mut().skip(from).for_each(|sound| sound.start -= self.early);
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        let from = out.len();
        let end = self.stage.finish(end, out)?;
        out.iter_mut().skip(from).for_each(|sound| sound.start -= self.early);
        Ok(end - self.early)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functions_get_a_second_number() {
        for (text, wanted) in [
            ("gain_interpolate(f)", "gain_interpolate(f,0)"),
            ("if(lt(f,9),cubic_interpolate (2*(f+1)),-INF)", "if(lt(f,9),cubic_interpolate (2*(f+1),0),-INF)"),
        ] {
            assert_eq!(with_two(text, &STEPS).unwrap(), wanted);
        }
        assert!(with_two("(f", &STEPS).is_err());
    }

    /// What ffmpeg was measured to make of these points.
    #[test]
    fn points_are_joined() {
        let points = [(0.0, 0.0), (500.0, 5.0), (1000.0, 10.0), (2000.0, 30.0), (3000.0, 31.0)];
        for (frequency, straight, smooth) in [
            (125.0, 1.25, 0.547),
            (625.0, 6.25, 6.172),
            (1250.0, 15.0, 14.911),
            (2500.0, 30.5, 30.738),
            (3500.0, 31.0, 31.0),
        ] {
            assert_eq!(between(&points, frequency, false), straight);
            let own = between(&points, frequency, true);
            assert!((own - smooth).abs() < 2e-3, "{frequency}: {own}, not {smooth}");
        }
        assert_eq!(between(&[(5.0, 0.0), (6.0, f64::NEG_INFINITY)], 5.0, false), 0.0);
        assert_eq!(between(&[(5.0, 0.0), (6.0, f64::NEG_INFINITY)], 5.5, true), f64::NEG_INFINITY);
    }
}
