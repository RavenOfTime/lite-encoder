//! Filters that move sound between left and right: `crossfeed`, `earwax`,
//! `haas`, `stereotools`, `stereowiden` and `extrastereo`.

use std::f64::consts::PI;

use lite_encoder::audio::{Biquad, ChannelLayout, Response, Width};

use super::super::Options;
use super::effects::Past;
use super::entry::{Custom, Entry, Switch};

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "crossfeed",
        options: &[&["strength"], &["range"], &["slope"], &["level_in"], &["level_out"], &["block_size"]],
        switch: Switch::Skips,
        new: crossfeed,
    },
    Entry { name: "earwax", options: &[], switch: Switch::None, new: speakers },
    Entry {
        name: "haas",
        options: &[
            &["level_in"],
            &["level_out"],
            &["side_gain"],
            &["middle_source"],
            &["middle_phase"],
            &["left_delay"],
            &["left_balance"],
            &["left_gain"],
            &["left_phase"],
            &["right_delay"],
            &["right_balance"],
            &["right_gain"],
            &["right_phase"],
        ],
        switch: Switch::None,
        new: haas,
    },
    Entry {
        name: "stereotools",
        options: &[
            &["level_in"],
            &["level_out"],
            &["balance_in"],
            &["balance_out"],
            &["softclip"],
            &["mutel"],
            &["muter"],
            &["phasel"],
            &["phaser"],
            &["mode"],
            &["slev"],
            &["sbal"],
            &["mlev"],
            &["mpan"],
            &["base"],
            &["delay"],
            &["sclevel"],
            &["phase"],
            &["bmode_in"],
            &["bmode_out"],
        ],
        switch: Switch::Skips,
        new: tools,
    },
    Entry {
        name: "stereowiden",
        options: &[&["delay"], &["feedback"], &["crossfeed"], &["drymix"]],
        switch: Switch::Skips,
        new: widen,
    },
    Entry { name: "extrastereo", options: &[&["m"], &["c"]], switch: Switch::Skips, new: extra },
];

type Pair = [f64; 2];

/// A filter for stereo that makes a new pair of samples of each.
fn paired<W>(make: impl Fn(u32) -> Result<W, String> + Send + Sync + 'static) -> Custom
where
    W: FnMut(Pair) -> Pair + 'static,
{
    let filter = Custom::in_place(move |link| {
        let mut work = make(link.rate)?;
        Ok(move |samples: &mut [f32]| {
            for frame in samples.as_chunks_mut::<2>().0 {
                let made = work([frame[0].into(), frame[1].into()]);
                frame.iter_mut().zip(made).for_each(|(sample, new)| *sample = new as f32);
            }
        })
    });
    filter.in_layout(ChannelLayout::Stereo)
}

/// What both have in common, and by how much the left one has more.
fn middle_and_side([left, right]: Pair) -> Pair {
    [(left + right) / 2.0, (left - right) / 2.0]
}

fn left_and_right([middle, side]: Pair) -> Pair {
    [middle + side, middle - side]
}

// ----------------------------------------------------------------- crossfeed --

/// How much weaker the low tones of the sides get, in decibels.
const MOST_CROSSFEED: f64 = 30.0;

fn crossfeed(options: &Options) -> Result<Custom, String> {
    let strength = options.number("strength", 0.2, 0.0, 1.0)?;
    let range = options.number("range", 0.5, 0.0, 1.0)?;
    let slope = options.number("slope", 0.5, 0.01, 1.0)?;
    let gain = options.number("level_in", 0.9, 0.0, 1.0)? * options.number("level_out", 1.0, 0.0, 1.0)?;
    if options.number("block_size", 0.0, 0.0, 32_768.0)? > 0.0 {
        return Err(options.wrong("block_size", "blocks that are filtered backwards too are not done here"));
    }
    let filter = Custom::in_place(move |link| {
        let response = Response::LowShelf(-MOST_CROSSFEED * strength);
        let frequency = (1.0 - range) * 2100.0;
        let mut shelf = (frequency > 0.0)
            .then(|| Biquad::new(1, link.rate, response, frequency, Width::Slope(slope)));
        Ok(move |samples: &mut [f32]| {
            let pairs = samples.as_chunks::<2>().0.iter().map(|frame| [frame[0].into(), frame[1].into()]);
            let (middle, mut side): (Vec<f64>, Vec<f32>) =
                pairs.map(middle_and_side).map(|[middle, side]| (middle, side as f32)).unzip();
            if let Some(shelf) = &mut shelf {
                shelf.process(&mut side, 1.0, |_| true);
            }
            for ((frame, middle), side) in samples.as_chunks_mut::<2>().0.iter_mut().zip(&middle).zip(&side) {
                let made = left_and_right([*middle, f64::from(*side)]);
                frame.iter_mut().zip(made).for_each(|(sample, new)| *sample = (new * gain) as f32);
            }
        })
    });
    Ok(filter.in_layout(ChannelLayout::Stereo))
}

// -------------------------------------------------------------------- earwax --

/// The radius of a head in metres, and the speed of sound in metres a second.
const HEAD: f64 = 0.0875;
const SOUND: f64 = 343.0;

/// What a round head does to sound that comes from an angle to the line through
/// the ears: a filter of one zero and one pole for its shadow, and the seconds
/// that the sound takes longer than to the middle. After C. P. Brown and
/// R. O. Duda, "A structural model for binaural sound synthesis" (1998).
fn round_a_head(angle: f64) -> (f64, f64) {
    let shadow = 1.05 + 0.95 * (angle * 180.0 / 150.0).to_radians().cos();
    let angle = angle.to_radians();
    let late = if angle < PI / 2.0 { -angle.cos() } else { angle - PI / 2.0 };
    (shadow, late * HEAD / SOUND)
}

/// Sound for headphones as if it came from two speakers in front, each 30 degrees
/// to its side.
fn speakers(_: &Options) -> Result<Custom, String> {
    Ok(paired(|rate| {
        let rate = f64::from(rate);
        let [near, far] = [round_a_head(60.0), round_a_head(120.0)];
        let count = (far.1 - near.1) * rate;
        // The bilinear transform of (shadow * s + corner) / (s + corner).
        let corner = 2.0 * SOUND / HEAD / (2.0 * rate);
        let filter = |shadow: f64| [(corner + shadow) / (corner + 1.0), (corner - shadow) / (corner + 1.0)];
        let (near, far, back) = (filter(near.0), filter(far.0), (corner - 1.0) / (corner + 1.0));
        let mut past = [Past::new(count as usize + 4), Past::new(count as usize + 4)];
        let mut made = [[0.0; 2]; 2];
        Ok(move |pair: Pair| {
            past.iter_mut().zip(pair).for_each(|(past, sample)| past.push(sample));
            let mut out = [0.0; 2];
            for (side, past) in past.iter().enumerate() {
                let own = near[0] * past.back(1) + near[1] * past.back(2) - back * made[side][0];
                let other = far[0] * past.between(count + 1.0) + far[1] * past.between(count + 2.0)
                    - back * made[side][1];
                made[side] = [own, other];
                // Both ears together get no more than there was.
                out[side] += own / 2.0;
                out[1 - side] += other / 2.0;
            }
            out
        })
    }))
}

// ---------------------------------------------------------------------- haas --

fn haas(options: &Options) -> Result<Custom, String> {
    let level = |name: &str| options.number(name, 1.0, 0.015625, 64.0);
    let (level_in, level_out, side_gain) = (level("level_in")?, level("level_out")?, level("side_gain")?);
    let sources: [(&str, Pair); 8] = [
        ("left", [1.0, 0.0]),
        ("0", [1.0, 0.0]),
        ("right", [0.0, 1.0]),
        ("1", [0.0, 1.0]),
        ("mid", [0.5, 0.5]),
        ("2", [0.5, 0.5]),
        ("side", [0.5, -0.5]),
        ("3", [0.5, -0.5]),
    ];
    let source = options.choice("middle_source", [0.5, 0.5], &sources)?;
    let sign = |is_turned| if is_turned { -1.0 } else { 1.0 };
    let middle = sign(options.flag("middle_phase", false)?);
    // The delay in seconds, and how much goes to the left and to the right.
    let echo = |names: [&str; 4], delay, balance, is_turned| -> Result<(f64, Pair), String> {
        let delay = options.number(names[0], delay, 0.0, 40.0)? / 1000.0;
        let balance = options.number(names[1], balance, -1.0, 1.0)?;
        let gain = level(names[2])? * side_gain * sign(options.flag(names[3], is_turned)?) / 2.0;
        Ok((delay, [gain * (1.0 + balance), -gain * (1.0 - balance)]))
    };
    let left = echo(["left_delay", "left_balance", "left_gain", "left_phase"], 2.05, -1.0, false)?;
    let right = echo(["right_delay", "right_balance", "right_gain", "right_phase"], 2.12, 1.0, true)?;
    let echoes = [(left.0, left.1.map(|gain| -gain)), right];
    Ok(paired(move |rate| {
        let echoes = echoes.map(|(delay, gains)| ((delay * f64::from(rate)) as usize, gains));
        let mut past = Past::new(echoes[0].0.max(echoes[1].0) + 1);
        Ok(move |[left, right]: Pair| {
            let sound = (left * source[0] + right * source[1]) * level_in;
            past.push(sound);
            let mut out = [sound * middle; 2];
            for (count, gains) in &echoes {
                let late = past.back(count + 1);
                out.iter_mut().zip(gains).for_each(|(sample, gain)| *sample += late * gain);
            }
            out.map(|sample| sample * level_out)
        })
    }))
}

// --------------------------------------------------------------- stereotools --

/// How loud left and right are for a balance from -1 to 1.
fn balance(options: &Options, name: &str, way: &str) -> Result<Pair, String> {
    let place = options.number(name, 0.0, -1.0, 1.0)?;
    let ways = [("balance", 0), ("0", 0), ("amplitude", 1), ("1", 1), ("power", 2), ("2", 2)];
    // What the other side gets while one gets less.
    let less = 1.0 - place.abs();
    let more = match options.choice(way, 0, &ways)? {
        0 => 1.0,
        1 => 2.0 - less,
        _ if less > 0.0 => 1.0 / less,
        _ => return Err(options.wrong(name, "with `power` this is without end")),
    };
    Ok(if place > 0.0 { [less, more] } else { [more, less] })
}

/// What a mode of `stereotools` starts from, and what it gives out.
#[derive(Clone, Copy, PartialEq)]
enum From {
    LeftRight,
    MiddleSide,
}

#[derive(Clone, Copy, PartialEq)]
enum To {
    LeftRight,
    MiddleSide,
    Left,
    Right,
    Turned,
    /// Half of the sum of what came in, and of the difference.
    Sum,
    Difference,
}

const MODES: [(&str, (From, To)); 11] = [
    ("lr>lr", (From::LeftRight, To::LeftRight)),
    ("lr>ms", (From::LeftRight, To::MiddleSide)),
    ("ms>lr", (From::MiddleSide, To::LeftRight)),
    ("lr>ll", (From::LeftRight, To::Left)),
    ("lr>rr", (From::LeftRight, To::Right)),
    ("lr>l+r", (From::LeftRight, To::Sum)),
    ("lr>rl", (From::LeftRight, To::Turned)),
    ("ms>ll", (From::MiddleSide, To::Left)),
    ("ms>rr", (From::MiddleSide, To::Right)),
    ("ms>rl", (From::MiddleSide, To::Turned)),
    ("lr>l-r", (From::LeftRight, To::Difference)),
];

fn tools(options: &Options) -> Result<Custom, String> {
    let level = |name: &str| options.number(name, 1.0, 0.015625, 64.0);
    let (level_in, level_out) = (level("level_in")?, level("level_out")?);
    let first = balance(options, "balance_in", "bmode_in")?.map(|gain| gain * level_in);
    let last = balance(options, "balance_out", "bmode_out")?.map(|gain| gain * level_out);
    let is_soft = options.flag("softclip", false)?;
    let hardness = options.number("sclevel", 1.0, 1.0, 100.0)?;
    let channel = |mute, turn| -> Result<f64, String> {
        Ok(match (options.flag(mute, false)?, options.flag(turn, false)?) {
            (true, _) => 0.0,
            (_, true) => -1.0,
            _ => 1.0,
        })
    };
    let signs = [channel("mutel", "phasel")?, channel("muter", "phaser")?];
    let numbered: Vec<_> = (0..MODES.len()).map(|number| number.to_string()).collect();
    let numbers = numbered.iter().zip(MODES).map(|(number, (_, mode))| (number.as_str(), mode));
    let modes: Vec<_> = MODES.into_iter().chain(numbers).collect();
    let (from, to) = options.choice("mode", MODES[0].1, &modes)?;
    let (side_level, middle_level) = (level("slev")?, level("mlev")?);
    let sides = options.number("sbal", 0.0, -1.0, 1.0)?;
    let middles = options.number("mpan", 0.0, -1.0, 1.0)?;
    // How much of the middle and of the sides goes to the left and to the right.
    let pan = |place: f64| [1.0 - place.max(0.0), 1.0 + place.min(0.0)];
    let (middles, sides) = (pan(middles), pan(sides));
    let base = options.number("base", 0.0, -1.0, 1.0)?;
    let width = if base < 0.0 { 1.0 + base } else { 1.0 + 2.0 * base };
    let delay = options.number("delay", 0.0, -20.0, 20.0)? / 1000.0;
    let (turned, straight) = options.number("phase", 0.0, 0.0, 360.0)?.to_radians().sin_cos();
    Ok(paired(move |rate| {
        // ffmpeg waits half of the time only.
        let count = (delay.abs() * f64::from(rate) / 2.0) as usize;
        let mut past = Past::new(count + 1);
        Ok(move |pair: Pair| {
            let mut pair = [pair[0] * first[0], pair[1] * first[1]];
            if is_soft {
                pair = pair.map(|sample| (sample * hardness).atan() / hardness.atan());
            }
            let made = |[middle, side]: Pair| {
                let (middle, side) = (middle * middle_level, side * side_level);
                [middle * middles[0] + side * sides[0], middle * middles[1] - side * sides[1]]
            };
            let [left, right] = match (from, to) {
                (_, To::Sum) => [middle_and_side(pair)[0]; 2],
                (_, To::Difference) => [middle_and_side(pair)[1]; 2],
                (From::LeftRight, To::Left) => [pair[0]; 2],
                (From::LeftRight, To::Right) => [pair[1]; 2],
                (_, To::MiddleSide) => {
                    let [middle, side] = middle_and_side([pair[0] * sides[0], pair[1] * sides[1]]);
                    [middle * middle_level, side * side_level]
                }
                (From::LeftRight, To::LeftRight) => made(middle_and_side(pair)),
                (From::LeftRight, _) => {
                    let [middle, side] = middle_and_side(pair);
                    // The sides change their places, and their levels do not.
                    let (middle, side) = (middle * middle_level, side * side_level);
                    [middle * middles[0] - side * sides[0], middle * middles[1] + side * sides[1]]
                }
                (_, To::LeftRight) => made(pair),
                (_, To::Left) => [made(pair)[0]; 2],
                (_, To::Right) => [made(pair)[1]; 2],
                (_, To::Turned) => [made(pair)[1], made(pair)[0]],
            };
            let mut pair = [left * signs[0], right * signs[1]];
            // The left one waits if it is less than 0.
            let late = usize::from(delay > 0.0);
            past.push(pair[late]);
            pair[late] = past.back(count + 1);
            let [middle, side] = middle_and_side(pair);
            let [left, right] = left_and_right([middle, side * width]);
            [(left * straight - right * turned) * last[0], (left * turned + right * straight) * last[1]]
        })
    }))
}

// ----------------------------------------------- stereowiden and extrastereo --

fn widen(options: &Options) -> Result<Custom, String> {
    let delay = options.number("delay", 20.0, 1.0, 100.0)? / 1000.0;
    let again = options.number("feedback", 0.3, 0.0, 0.9)?;
    let other = options.number("crossfeed", 0.3, 0.0, 0.8)?;
    let own = options.number("drymix", 0.8, 0.0, 1.0)?;
    Ok(paired(move |rate| {
        let count = ((delay * f64::from(rate) + 0.5) as usize).max(1);
        let mut past = [Past::new(count), Past::new(count)];
        Ok(move |pair: Pair| {
            let late = past.each_ref().map(|past| past.back(count));
            past.iter_mut().zip(pair).for_each(|(past, sample)| past.push(sample));
            [0, 1].map(|side| own * pair[side] - other * pair[1 - side] - again * late[1 - side])
        })
    }))
}

fn extra(options: &Options) -> Result<Custom, String> {
    let more = options.number("m", 2.5, -10.0, 10.0)?;
    let is_clipped = options.flag("c", true)?;
    Ok(paired(move |_| {
        Ok(move |pair: Pair| {
            let [middle, side] = middle_and_side(pair);
            let made = left_and_right([middle, side * more]);
            if is_clipped { made.map(|sample| sample.clamp(-1.0, 1.0)) } else { made }
        })
    }))
}
