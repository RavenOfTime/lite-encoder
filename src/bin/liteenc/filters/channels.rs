//! Which channel goes where: `channelsplit`, `join` and `channelmap`.

use lite_encoder::audio::{ChannelLayout, Mixer, Speaker};

use super::flow::{Ports, Work, Worker};
use super::joints::{Lanes, Merge, Outlook};
use super::more::{JointEntry, Several, Want};
use super::sounds::Stream;
use super::stage::{Sound, SoundLink};
use super::{Names, Options};
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::Failure;
use crate::sound_filters::SPEAKERS;

const fn entry(name: &'static str, options: &'static [Names], new: fn(&Options) -> Result<Several, String>) -> JointEntry {
    JointEntry { name, options, has_enable: false, new }
}

pub const JOINTS: &[JointEntry] = &[
    entry("channelsplit", &[&["channel_layout"], &["channels"]], split),
    entry("join", &[&["inputs"], &["channel_layout"], &["map"]], join),
];

/// The most inputs of `join`: no layout has more channels.
const MOST: f64 = 64.0;

/// How a channel is named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Number(usize),
    Of(Speaker),
}

impl Channel {
    fn new(text: &str) -> Result<Self, String> {
        if let Ok(number) = text.trim().parse() {
            return Ok(Channel::Number(number));
        }
        speaker(text).map(Channel::Of)
    }

    /// Its place in a layout.
    fn place(self, layout: ChannelLayout) -> Result<usize, String> {
        let place = match self {
            Channel::Number(number) => Some(number).filter(|number| *number < layout.channels()),
            Channel::Of(speaker) => layout.speakers().iter().position(|own| *own == speaker),
        };
        place.ok_or_else(|| match self {
            Channel::Number(number) => format!("{} has no channel {number}", layout.name()),
            Channel::Of(speaker) => format!("{} has no {}", layout.name(), name(speaker)),
        })
    }
}

fn speaker(text: &str) -> Result<Speaker, String> {
    let known = SPEAKERS.iter().find(|(name, _)| *name == text.trim());
    known.map(|(_, speaker)| *speaker).ok_or_else(|| {
        let names = SPEAKERS.map(|(name, _)| name).join(", ");
        format!("`{}` is not a channel; there are {names}", text.trim())
    })
}

fn name(speaker: Speaker) -> &'static str {
    SPEAKERS.iter().find(|(_, known)| *known == speaker).map_or("such channel", |(name, _)| name)
}

fn layout(options: &Options, name: &str, usual: ChannelLayout) -> Result<ChannelLayout, String> {
    options.get(name).map_or(Ok(usual), |text| {
        let layout = ChannelLayout::from_name(text);
        layout.ok_or_else(|| options.wrong(name, &format!("`{text}` is not a layout like stereo")))
    })
}

// -------------------------------------------------------------- channelsplit --

fn split(options: &Options) -> Result<Several, String> {
    let layout = layout(options, "channel_layout", ChannelLayout::Stereo)?;
    let speakers = match options.get("channels").filter(|text| *text != "all") {
        None => layout.speakers().to_vec(),
        Some(text) => match ChannelLayout::from_name(text) {
            Some(some) => some.speakers().to_vec(),
            None => {
                let speakers = text.split('+').map(speaker).collect::<Result<Vec<_>, _>>();
                speakers.map_err(|e| options.wrong("channels", &e))?
            }
        },
    };
    let places = speakers.iter().map(|speaker| Channel::Of(*speaker).place(layout));
    let places: Vec<usize> =
        places.collect::<Result<_, _>>().map_err(|e| options.wrong("channels", &e))?;
    let outputs = vec![Kind::Audio; places.len()];
    let split = Several::new(vec![(Kind::Audio, Want::Any)], outputs, move |given, _| {
        let (AnyLink::Sound(link), is_endless) = given[0] else {
            return Err("`channelsplit` is for sound".into());
        };
        let mixer = (link.layout != layout).then(|| Mixer::new(link.layout, layout));
        let one = AnyLink::Sound(SoundLink { layout: ChannelLayout::Mono, ..link });
        let split = Split { mixer, channels: layout.channels(), places: places.clone() };
        Ok((Box::new(split) as Box<dyn Worker>, vec![(one, is_endless); places.len()]))
    });
    Ok(split)
}

struct Split {
    /// For sound with other speakers than those to be split.
    mixer: Option<Mixer>,
    channels: usize,
    /// The channel for each output.
    places: Vec<usize>,
}

impl Worker for Split {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        let outputs = 0..self.places.len();
        if outputs.clone().all(|number| ports.output(number).is_closed) {
            ports.input(0).close();
            return Ok(Work::Done);
        }
        let Some(sound) = ports.input(0).pop::<Sound>() else {
            let Some(end) = ports.input(0).end else {
                return Ok(Work::Needs(0));
            };
            outputs.for_each(|number| ports.output(number).end = Some(end));
            return Ok(Work::Done);
        };
        let Sound { mut samples, start, tags } = sound;
        if let Some(mixer) = &self.mixer {
            let given = std::mem::take(&mut samples);
            mixer.process(&given, &mut samples)?;
        }
        for (number, place) in self.places.iter().enumerate() {
            let own = samples.iter().skip(*place).step_by(self.channels).copied().collect();
            ports.output(number).push(Sound { samples: own, start, tags: tags.clone() });
        }
        Ok(Work::Some)
    }
}

// ---------------------------------------------------------------------- join --

/// `0.1-FL`: a channel of an input, and where it goes.
#[derive(Debug, Clone, Copy)]
struct Way {
    input: usize,
    from: Channel,
    to: Speaker,
}

fn join(options: &Options) -> Result<Several, String> {
    let inputs = options.number("inputs", 2.0, 1.0, MOST)? as usize;
    let layout = layout(options, "channel_layout", ChannelLayout::Stereo)?;
    let way = |text: &str| {
        let (from, to) = text.split_once('-')?;
        let (input, from) = from.split_once('.')?;
        let input = input.trim().parse().ok().filter(|input| *input < inputs)?;
        Some(Way { input, from: Channel::new(from).ok()?, to: speaker(to).ok()? })
    };
    let ways = options.get("map").unwrap_or("").split('|').filter(|text| !text.trim().is_empty());
    let ways = ways.map(|text| {
        way(text).ok_or_else(|| {
            options.wrong("map", &format!("`{text}` is not like 0.1-FL: input, channel and place"))
        })
    });
    let ways = ways.collect::<Result<Vec<Way>, String>>()?;
    for way in &ways {
        Channel::Of(way.to).place(layout).map_err(|e| options.wrong("map", &e))?;
    }
    let all = vec![(Kind::Audio, Want::Any); inputs];
    let join = Several::new(all, vec![Kind::Audio], move |given, _| {
        let sounds: Vec<SoundLink> = given
            .iter()
            .filter_map(|(link, _)| match link {
                AnyLink::Sound(link) => Some(*link),
                AnyLink::Pictures(_) => None,
            })
            .collect();
        let layouts: Vec<ChannelLayout> = sounds.iter().map(|link| link.layout).collect();
        let places = joined(&layouts, layout, &ways).map_err(|e| format!("`join`: {e}"))?;
        let is_endless = given.iter().all(|(_, is_endless)| *is_endless);
        let link = AnyLink::Sound(SoundLink { layout, ..sounds[0] });
        let merge = Merge { lanes: Lanes::new(&sounds), places: Some(places) };
        Ok((Box::new(merge) as Box<dyn Worker>, vec![(link, is_endless)] as Vec<Outlook>))
    });
    Ok(join.with_own_layouts())
}

/// Where each channel of `layout` is among those of all inputs, one after the
/// other. What is not said goes to the speaker of the same name, and then
/// whatever is left over goes into the holes.
fn joined(inputs: &[ChannelLayout], layout: ChannelLayout, ways: &[Way]) -> Result<Vec<usize>, String> {
    let all: Vec<(usize, usize)> = (0..inputs.len())
        .flat_map(|input| (0..inputs[input].channels()).map(move |channel| (input, channel)))
        .collect();
    let mut is_used = vec![false; all.len()];
    let mut places = vec![None; layout.channels()];
    for way in ways {
        let channel = way.from.place(inputs[way.input])?;
        let place = all.iter().position(|one| *one == (way.input, channel));
        places[Channel::Of(way.to).place(layout)?] = place;
        place.into_iter().for_each(|place| is_used[place] = true);
    }
    for by_name in [true, false] {
        for (place, speaker) in places.iter_mut().zip(layout.speakers()) {
            if place.is_none() {
                let is_fine = |&(input, channel): &(usize, usize)| {
                    !by_name || inputs[input].speakers()[channel] == *speaker
                };
                *place = (0..all.len()).find(|&one| !is_used[one] && is_fine(&all[one]));
                place.iter().for_each(|&place| is_used[place] = true);
            }
        }
    }
    let speakers = places.into_iter().zip(layout.speakers());
    speakers.map(|(place, s)| place.ok_or_else(|| format!("nothing is left for {}", name(*s)))).collect()
}

// ---------------------------------------------------------------- channelmap --

/// `channelmap` as it was asked for: for each channel of the output the one that
/// it comes from.
#[derive(Debug, Clone, PartialEq)]
pub struct Map {
    from: Vec<Channel>,
    layout: ChannelLayout,
}

impl Map {
    pub const OPTIONS: &'static [Names] = &[&["map"], &["channel_layout"]];

    pub fn new(options: &Options) -> Result<Self, String> {
        let text = options.get("map").unwrap_or("");
        let given = options.get("channel_layout");
        let wrong = |e: String| options.wrong("map", &e);
        let mut ways = Vec::new();
        for text in text.split('|').filter(|text| !text.trim().is_empty()) {
            let (from, to) = match text.split_once('-') {
                Some((from, to)) => (from, Some(Channel::new(to).map_err(wrong)?)),
                None => (text, None),
            };
            ways.push((Channel::new(from).map_err(wrong)?, to));
        }
        let usual = u16::try_from(ways.len()).ok().and_then(ChannelLayout::for_channels);
        if ways.is_empty() && given.is_none() {
            return Err("`channelmap`: it needs a map like FL-FR|FR-FL, or a layout".into());
        }
        // All speakers that are named make a layout of their own.
        let named: Vec<Speaker> = ways
            .iter()
            .filter_map(|(_, to)| match to {
                Some(Channel::Of(speaker)) => Some(*speaker),
                _ => None,
            })
            .collect();
        let of_these = || {
            let is_like = |layout: &ChannelLayout| {
                let own = layout.speakers();
                own.len() == named.len() && own.iter().all(|speaker| named.contains(speaker))
            };
            ChannelLayout::ALL.into_iter().find(is_like)
        };
        let guessed = if named.is_empty() { usual } else { of_these() };
        let layout = layout(options, "channel_layout", guessed.unwrap_or(ChannelLayout::Mono))?;
        if given.is_none() && guessed.is_none() {
            return Err("`channelmap`: no layout has these channels; `channel_layout` can name one".into());
        }
        if ways.is_empty() {
            ways = (0..layout.channels()).map(|number| (Channel::Number(number), None)).collect();
        }
        if ways.len() != layout.channels() {
            let (count, all) = (ways.len(), layout.channels());
            return Err(format!("`channelmap`: {} has {all} channels, not {count}", layout.name()));
        }
        let mut from = vec![None; ways.len()];
        for (number, (own, to)) in ways.into_iter().enumerate() {
            let place = to.unwrap_or(Channel::Number(number)).place(layout).map_err(wrong)?;
            from[place] = Some(own);
        }
        let from = from.into_iter().collect::<Option<_>>();
        Ok(Map { from: from.ok_or_else(|| wrong("a channel is there twice".into()))?, layout })
    }

    /// What it does with sound like that of `link`, and what comes out.
    pub fn stream(&self, link: SoundLink) -> Result<(impl Stream + 'static, SoundLink), String> {
        let places = self.from.iter().map(|from| from.place(link.layout));
        let places = places.collect::<Result<_, _>>().map_err(|e| format!("`channelmap`: {e}"))?;
        Ok((Picked { channels: link.channels(), places }, SoundLink { layout: self.layout, ..link }))
    }
}

struct Picked {
    channels: usize,
    places: Vec<usize>,
}

impl Stream for Picked {
    fn take(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<(), Failure> {
        for frame in samples.chunks_exact(self.channels) {
            out.extend(self.places.iter().map(|&place| frame[place]));
        }
        Ok(())
    }

    fn finish(&mut self, _: &mut Vec<f32>) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use ChannelLayout::{Mono, Quad, Stereo, Stereo21, Surround51};

    /// The channel for each output, as ffmpeg takes them.
    #[test]
    fn channels_find_their_places() {
        let way = |input, from, to| Way { input, from, to };
        let (left, right) = (Speaker::FrontLeft, Speaker::FrontRight);
        let first = Channel::Number(0);
        for (inputs, layout, ways, expected) in [
            (&[Mono, Mono][..], Stereo, &[][..], &[0, 1][..]),
            (&[Stereo, Stereo], Stereo, &[], &[0, 1]),
            (&[Stereo, Stereo], Stereo, &[way(0, first, right), way(1, first, left)], &[2, 0]),
            (&[Mono, Stereo], Stereo, &[way(1, Channel::Number(1), left)], &[2, 0]),
            (&[Mono, Mono, Stereo], Quad, &[], &[2, 3, 0, 1]),
            (&[Stereo, Quad], Surround51, &[], &[0, 1, 2, 3, 4, 5]),
            (&[Mono; 6], Surround51, &[], &[1, 2, 0, 3, 4, 5]),
        ] {
            assert_eq!(joined(inputs, layout, ways).unwrap(), expected, "{inputs:?} to {layout:?}");
        }
        assert_eq!(joined(&[Mono, Mono], Stereo21, &[]).unwrap_err(), "nothing is left for LFE");
    }
}
