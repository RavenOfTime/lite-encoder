//! `-af`: what is done to sound between its decoder and the encoder.
//!
//! Volume, mixing and one new sample rate are a sum of samples times numbers, so
//! their order does not matter, and they become one [`Mixer`] and one rate. If
//! there is another filter among them, all go through a graph in their order.

use lite_encoder::audio::{ChannelLayout, Mixer, Speaker};

use crate::expression::Expression;
use crate::filters::sounds::SoundFilter;
use crate::filters::{split, Options};
use crate::say::note;

/// Each of the simple filters with its option.
const FILTERS: [(&str, &str); 3] =
    [("volume", "volume"), ("aresample", "sample_rate"), ("pan", "args")];

/// What else `aresample` can be told. Gaps are always filled with silence and
/// what comes twice is cut, which is what `async=1` is for.
const LEFT_TO_ITSELF: [&[&str]; 2] = [&["async"], &["min_hard_comp"]];

/// And how it should count, which is not its business here.
const WITHOUT_EFFECT: [&[&str]; 13] = [
    &["min_comp"],
    &["comp_duration"],
    &["max_soft_comp"],
    &["resampler"],
    &["precision"],
    &["cheby"],
    &["filter_size"],
    &["phase_shift"],
    &["linear_interp"],
    &["exact_rational"],
    &["cutoff", "resample_cutoff"],
    &["filter_type"],
    &["dither_method"],
];

/// All sound filters together.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundFilters {
    /// What every sample is multiplied by.
    gain: f64,
    pub sample_rate: Option<u32>,
    pan: Option<Pan>,
    /// Whether sound that starts late has silence in front: `first_pts=0`.
    pub fills_start: bool,
    /// All filters in their order if one of them is not simple. The others are
    /// not set then.
    pub ordered: Vec<SoundFilter>,
}

/// Which channels go where.
#[derive(Debug, Clone, PartialEq)]
struct Pan {
    layout: ChannelLayout,
    outputs: Vec<Output>,
}

#[derive(Debug, Clone, PartialEq)]
struct Output {
    channel: usize,
    /// Whether the gains are to come to 1 together.
    is_even: bool,
    inputs: Vec<(f64, Channel)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Channel {
    Number(usize),
    Of(Speaker),
}

/// ffmpeg's names.
pub const SPEAKERS: [(&str, Speaker); 11] = [
    ("FL", Speaker::FrontLeft),
    ("FR", Speaker::FrontRight),
    ("FC", Speaker::FrontCentre),
    ("LFE", Speaker::LowFrequency),
    ("BL", Speaker::BackLeft),
    ("BR", Speaker::BackRight),
    ("BC", Speaker::BackCentre),
    ("SL", Speaker::SideLeft),
    ("SR", Speaker::SideRight),
    ("FLC", Speaker::FrontLeftOfCentre),
    ("FRC", Speaker::FrontRightOfCentre),
];

impl SoundFilters {
    /// The filters of an `-af`, which are separated by commas.
    pub fn new(text: &str) -> Result<Self, String> {
        Self::of(split(text, ',')?)
    }

    /// One filter of a graph, whose quotes are gone: a comma belongs to its options.
    pub fn one(text: &str) -> Result<Self, String> {
        Self::of(vec![text.to_string()])
    }

    fn of(filters: Vec<String>) -> Result<Self, String> {
        let plain = SoundFilters {
            gain: 1.0,
            sample_rate: None,
            pan: None,
            fills_start: false,
            ordered: Vec::new(),
        };
        let name = |filter: &str| filter.split('=').next().unwrap_or("").trim().to_string();
        let is_simple = |filter: &String| match name(filter).as_str() {
            // The rest of its options is known to the one among the others.
            "volume" => {
                let options = filter.split_once('=').map(|(_, options)| options);
                Options::new("volume", &[&["volume"]], options)
                    .is_ok_and(|options| options.get("enable").is_none())
            }
            name => FILTERS.iter().any(|(known, _)| *known == name),
        };
        if filters.len() > 1 && !filters.iter().all(is_simple) {
            let mut ordered = Vec::new();
            for filter in &filters {
                // Each simple one is a step of its own.
                ordered.push(match is_simple(filter) {
                    true => SoundFilter::Simple(Box::new(SoundFilters::one(filter)?)),
                    false => SoundFilter::new(filter)?,
                });
            }
            return Ok(SoundFilters { ordered, ..plain });
        }
        let mut all = plain;
        for filter in filters {
            let (name, options) = match filter.split_once('=') {
                Some((name, options)) => (name.trim(), Some(options)),
                None => (filter.trim(), None),
            };
            let mut simple = FILTERS.iter().filter(|_| is_simple(&filter));
            let Some(&(name, option)) = simple.find(|(known, _)| *known == name) else {
                all.ordered.push(SoundFilter::new(&filter)?);
                continue;
            };
            let wrong = |reason: String| format!("`{name}`: {reason}");
            let value = match name {
                // It has a grammar of its own.
                "pan" => options.map(str::to_string),
                "volume" => {
                    let options = Options::new(name, &[&["volume"]], options)?;
                    Some(options.get(option).unwrap_or("1").to_string())
                }
                _ => match all.resampling(name, options)? {
                    Some(rate) => Some(rate),
                    None => continue,
                },
            };
            let value = value.ok_or_else(|| wrong(format!("{option} is missing")))?;
            match name {
                "volume" => all.gain *= signed_gain(&value).map_err(wrong)?,
                "aresample" => {
                    let rate = value.parse().ok().filter(|rate| *rate > 0);
                    all.sample_rate =
                        Some(rate.ok_or_else(|| wrong(format!("`{value}` is not a rate in Hz")))?);
                }
                _ if all.pan.is_some() => return Err(wrong("there can only be one".into())),
                _ => all.pan = Some(Pan::new(&value).map_err(wrong)?),
            }
        }
        Ok(all)
    }

    /// Take the options of `aresample`. The rate is not always one of them.
    fn resampling(&mut self, name: &str, text: Option<&str>) -> Result<Option<String>, String> {
        let own: [&[&str]; 2] = [&["sample_rate", "osr", "out_sample_rate"], &["first_pts"]];
        let known: Vec<_> =
            own.into_iter().chain(LEFT_TO_ITSELF).chain(WITHOUT_EFFECT).collect();
        let options = Options::new(name, &known, text)?;
        for option in LEFT_TO_ITSELF.iter().chain(&own[1..]).map(|names| names[0]) {
            options.number(option, 0.0, f64::MIN, f64::MAX)?;
        }
        for option in WITHOUT_EFFECT.iter().map(|names| names[0]) {
            if let Some(value) = options.get(option) {
                note!("`{name}`: `{option}={value}` changes nothing here");
            }
        }
        match options.get("first_pts") {
            Some("0") => self.fills_start = true,
            Some(_) => return Err(options.wrong("first_pts", "only 0 is known")),
            None => {}
        }
        let rate = options.get("sample_rate").map(str::to_string);
        match rate.is_none() && known.iter().all(|names| options.get(names[0]).is_none()) {
            true => Err(format!("`{name}`: sample_rate is missing")),
            false => Ok(rate),
        }
    }

    /// What does this to sound of a layout, and the layout it gives. `None` when
    /// there is nothing to do.
    pub fn mixer(&self, from: ChannelLayout) -> Result<Option<(Mixer, ChannelLayout)>, String> {
        if self.pan.is_none() && self.gain == 1.0 {
            return Ok(None);
        }
        let (layout, mut matrix) = match &self.pan {
            Some(pan) => (pan.layout, pan.matrix(from)),
            None => {
                let all = 0..from.channels();
                let row = |out| all.clone().map(|n| f64::from(u8::from(n == out))).collect();
                (from, all.clone().map(row).collect::<Vec<Vec<f64>>>())
            }
        };
        matrix.iter_mut().flatten().for_each(|gain| *gain *= self.gain);
        let mixer = Mixer::with_matrix(from, layout, matrix).map_err(|e| e.to_string())?;
        Ok(Some((mixer, layout)))
    }
}

/// `0.5`, `2*0.7` or `-6dB`.
pub fn gain(text: &str) -> Result<f64, String> {
    signed_gain(text).and_then(|gain| match gain >= 0.0 {
        true => Ok(gain),
        false => Err(format!("`{text}` is not a volume")),
    })
}

/// The same, and a number below 0 turns the sound over.
pub fn signed_gain(text: &str) -> Result<f64, String> {
    let decibels = text.strip_suffix("dB");
    let value = Expression::new(decibels.unwrap_or(text), &[])?.value(&[]);
    let gain = if decibels.is_some() { 10_f64.powf(value / 20.0) } else { value };
    if !(-1e10..=1e10).contains(&gain) {
        return Err(format!("`{text}` is not a volume"));
    }
    Ok(gain)
}

fn channel(text: &str) -> Result<Channel, String> {
    let text = text.trim();
    let number = text.strip_prefix('c').and_then(|number| number.parse().ok());
    let speaker = SPEAKERS.iter().find(|(name, _)| *name == text).map(|(_, s)| Channel::Of(*s));
    number.map(Channel::Number).or(speaker).ok_or_else(|| {
        let names = SPEAKERS.map(|(name, _)| name).join(", ");
        format!("`{text}` is not a channel; there are c0, c1 and so on, {names}")
    })
}

impl Channel {
    fn place(self, layout: ChannelLayout) -> Option<usize> {
        match self {
            Channel::Number(number) => Some(number).filter(|&n| n < layout.channels()),
            Channel::Of(speaker) => layout.speakers().iter().position(|&s| s == speaker),
        }
    }

    fn missing_in(self, layout: ChannelLayout) -> String {
        let name = match self {
            Channel::Number(number) => format!("c{number}"),
            Channel::Of(speaker) => SPEAKERS
                .iter()
                .find(|(_, known)| *known == speaker)
                .map_or(String::new(), |(name, _)| name.to_string()),
        };
        format!("there is no channel {name} in {} sound", layout.name())
    }
}

impl Pan {
    /// `stereo|c0=FC+0.5*FL|c1<FC+FR`: a layout, and what goes into its
    /// channels.
    fn new(text: &str) -> Result<Self, String> {
        let mut parts = text.split('|');
        let name = parts.next().unwrap_or("").trim();
        let count = name.strip_suffix('c').and_then(|count| count.parse().ok());
        let layout = ChannelLayout::from_name(name)
            .or(count.and_then(ChannelLayout::for_channels))
            .ok_or_else(|| {
                format!("`{name}` is not a layout; there are mono, stereo, 5.1, 7.1 and others")
            })?;
        let mut outputs: Vec<Output> = Vec::new();
        for part in parts {
            let place = part.find(['=', '<']).ok_or_else(|| {
                format!("`{part}` is not like c0=0.5*c0+0.5*c1")
            })?;
            let (name, sum) = part.split_at(place);
            let output = channel(name)?;
            let output = output.place(layout).ok_or_else(|| output.missing_in(layout))?;
            if outputs.iter().any(|other| other.channel == output) {
                return Err(format!("`{}` is there twice", name.trim()));
            }
            outputs.push(Output {
                channel: output,
                is_even: sum.starts_with('<'),
                inputs: terms(&sum[1..])?,
            });
        }
        Ok(Pan { layout, outputs })
    }

    fn matrix(&self, from: ChannelLayout) -> Vec<Vec<f64>> {
        let mut matrix = vec![vec![0.0; from.channels()]; self.layout.channels()];
        for Output { channel, is_even, inputs } in &self.outputs {
            let row = &mut matrix[*channel];
            for (gain, input) in inputs {
                // One line is used for files of many layouts, so a channel that
                // this one lacks is silent, as it is in ffmpeg.
                match input.place(from) {
                    Some(place) => row[place] += gain,
                    None => note!("`pan`: {}: it is taken as silent", input.missing_in(from)),
                }
            }
            let sum: f64 = row.iter().map(|gain| gain.abs()).sum();
            if *is_even && sum > 0.0 {
                row.iter_mut().for_each(|gain| *gain /= sum);
            }
        }
        matrix
    }
}

/// `0.5*c0+c1-0.1*FC`.
fn terms(text: &str) -> Result<Vec<(f64, Channel)>, String> {
    let mut terms = Vec::new();
    let mut rest = text.trim();
    let mut sign = 1.0;
    if let Some(behind) = rest.strip_prefix('-') {
        (rest, sign) = (behind, -1.0);
    }
    loop {
        let end = rest.find(['+', '-']).unwrap_or(rest.len());
        let term = &rest[..end];
        let (gain, name) = term.split_once('*').unwrap_or(("1", term));
        let gain: f64 = gain.trim().parse().map_err(|_| format!("`{gain}` is not a number"))?;
        if !gain.is_finite() {
            return Err(format!("`{gain}` is not a number"));
        }
        terms.push((sign * gain, channel(name)?));
        if end == rest.len() {
            return Ok(terms);
        }
        sign = if rest[end..].starts_with('-') { -1.0 } else { 1.0 };
        rest = &rest[end + 1..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What filters make of one sample in each channel of stereo sound.
    fn made(text: &str, samples: [f32; 2]) -> Vec<f32> {
        let filters = SoundFilters::new(text).unwrap_or_else(|e| panic!("{text}: {e}"));
        let Some((mixer, layout)) = filters.mixer(ChannelLayout::Stereo).unwrap() else {
            return samples.to_vec();
        };
        let mut output = Vec::new();
        mixer.process(&samples, &mut output).unwrap();
        assert_eq!(output.len(), layout.channels());
        output
    }

    #[test]
    fn samples_are_louder_and_go_where_they_should() {
        for (text, expected) in [
            ("volume=0.5", &[0.25, -0.125][..]),
            ("volume=volume=2*1.5,volume=0.5", &[0.75, -0.375]),
            ("volume=1", &[0.5, -0.25]),
            ("volume", &[0.5, -0.25]),
            ("volume=-1", &[-0.5, 0.25]),
            ("aresample=8000", &[0.5, -0.25]),
            ("aresample=async=1:first_pts=0:resampler=soxr", &[0.5, -0.25]),
            ("pan=stereo|c0=c1|c1=c0", &[-0.25, 0.5]),
            ("pan=stereo|FL=FR|FR=0.5*FL", &[-0.25, 0.25]),
            ("pan=mono|c0=0.5*c0+0.5*c1", &[0.125]),
            ("pan=mono|c0=c0-c1", &[0.75]),
            ("pan=1c|c0=-c0", &[-0.5]),
            ("pan=mono|c0<c0+c1", &[0.125]),
            ("pan=mono|FC<3*FL+FR", &[0.3125]),
            // A channel that nothing goes into is silent.
            ("pan=3.0|c2=c0,volume=2", &[0.0, 0.0, 1.0]),
            // So is one that the input lacks, and it has no share where the
            // others are made to add up to 1.
            ("pan=mono|c0=LFE", &[0.0]),
            ("pan=stereo|FL=FC+0.3*FL|FR=FC+0.3*FR", &[0.15, -0.075]),
            ("pan=mono|c0<FC+FL", &[0.5]),
        ] {
            assert_eq!(made(text, [0.5, -0.25]), expected, "{text}");
        }
        let louder = made("volume=6.0206dB", [0.25, 0.25]);
        assert!((louder[0] - 0.5).abs() < 1e-5, "{louder:?}");
        for (text, rate) in [
            ("aresample=1,aresample=2", Some(2)),
            ("aresample=async=1000:osr=8000", Some(8000)),
            ("aresample=8000:async=1", Some(8000)),
            ("aresample=async=1", None),
        ] {
            assert_eq!(SoundFilters::new(text).unwrap().sample_rate, rate, "{text}");
        }
        assert!(SoundFilters::new("volume=1").unwrap().mixer(ChannelLayout::Mono).unwrap().is_none());
    }

    #[test]
    fn what_is_wrong_is_named() {
        for (text, reason) in [
            ("echo", "no sound filter `echo`; there are volume, aresample, pan, anull, atempo"),
            ("volume=2,echo", "no sound filter `echo`"),
            ("volume=x,anull", "`x` is not known"),
            ("volume", ""),
            ("volume=t", "`t` is not known"),
            ("volume=1/0", "is not a volume"),
            ("volume=x", "`x` is not known"),
            ("volume=1:precision=9", "there are fixed"),
            ("volume=1:loud=9", "no option `loud`"),
            ("aresample=0", "`0` is not a rate"),
            ("aresample", "sample_rate is missing"),
            ("aresample=async=yes", "async"),
            ("aresample=first_pts=5", "only 0 is known"),
            ("aresample=tsf=fltp", "no option `tsf`"),
            ("pan=mono", ""),
            ("pan=wide|c0=c0", "`wide` is not a layout"),
            ("pan=mono|c1=c0", "no channel c1 in mono"),
            ("pan=mono|c0", "`c0` is not like"),
            ("pan=mono|c0=c0|FC=c1", "`FC` is there twice"),
            ("pan=mono|c0=2*x", "`x` is not a channel"),
            ("pan=mono|c0=x*c0", "`x` is not a number"),
            ("pan=mono|c0=inf*c0", "is not a number"),
            ("pan=mono|c0=c0+", "`` is not a channel"),
            ("pan=mono|c0=c0,pan=mono|c0=c0", "only be one"),
        ] {
            match SoundFilters::new(text) {
                Err(error) => assert!(!reason.is_empty() && error.contains(reason), "{text}: {error}"),
                Ok(_) => assert!(reason.is_empty(), "{text}"),
            }
        }
        assert!(SoundFilters::new("volume=2,volume=3").unwrap().ordered.is_empty());
        assert_eq!(SoundFilters::new("volume=2,anull,volume=3").unwrap().ordered.len(), 3);
    }
}
