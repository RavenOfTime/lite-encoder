//! `-filter_complex`: filters whose inputs and outputs have names, such as
//! `[0:v]scale=320:-2[small];[1:v][small]overlay=10:10[out]`.
//!
//! This is only the text. [`crate::graph`] puts the filters to work.

use std::collections::HashMap;

use crate::filters::joints::{self, Joint};
use crate::filters::sounds::SoundFilter;
use crate::filters::Filter;
use crate::maps::{Kind, Map};
use crate::sound_filters::SoundFilters;
use crate::sources::Made;

/// Something that takes streams and gives others.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Pictures(Box<Filter>),
    /// Several that make one when they are together.
    Sound(Vec<SoundFilter>),
    Joint(Box<Joint>),
    Made(Box<Made>),
}

/// Where an input of a filter comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum Origin {
    /// An output of another one: the number of that, and which of its outputs.
    Step(usize, usize),
    /// A stream of an input, such as `0:v`.
    Stream(Map),
    /// The first stream of this kind that no other filter has.
    Unused(Kind),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub piece: Piece,
    /// The filter without its options.
    pub name: String,
    /// Which one it is in the text.
    pub number: usize,
    pub inputs: Vec<Origin>,
}

/// An output of a filter that no other one takes.
#[derive(Debug, Clone, PartialEq)]
pub struct Exit {
    pub step: usize,
    pub output: usize,
    /// Its name, without which it goes into the output file on its own.
    pub label: Option<String>,
}

/// All filters, each behind those that it takes something from.
#[derive(Debug, Clone, PartialEq)]
pub struct Complex {
    pub steps: Vec<Step>,
    pub exits: Vec<Exit>,
}

impl Complex {
    /// Gives the inputs of the program other numbers, if that works out for each.
    pub fn renumber(
        &mut self,
        place: &dyn Fn(usize) -> Result<usize, usize>,
    ) -> Result<(), usize> {
        for origin in self.steps.iter_mut().flat_map(|step| &mut step.inputs) {
            if let Origin::Stream(map) = origin {
                map.renumber(place)?;
            }
        }
        Ok(())
    }
}

/// A filter as it is written: the names in front of it and behind it.
#[derive(Debug, Default)]
struct Written {
    inputs: Vec<String>,
    text: String,
    outputs: Vec<String>,
    /// Whether a comma stands in front, and not a semicolon.
    is_next: bool,
}

/// Take the text apart. What is between quotes or behind a backslash is no
/// sign for that.
fn read(text: &str) -> Result<Vec<Written>, String> {
    let mut all = vec![Written::default()];
    let mut is_quoted = false;
    let mut characters = text.chars();
    while let Some(c) = characters.next() {
        let Some(last) = all.last_mut() else {
            break;
        };
        match c {
            '\'' => is_quoted = !is_quoted,
            '\\' if !is_quoted => last.text.push(characters.next().unwrap_or('\\')),
            '[' if !is_quoted => {
                let mut label = String::new();
                let mut is_closed = false;
                for c in characters.by_ref() {
                    is_closed = c == ']';
                    if is_closed {
                        break;
                    }
                    label.push(c);
                }
                let label = label.trim().to_string();
                if !is_closed || label.is_empty() || label.contains(['[', ';', ',']) {
                    return Err(format!("a name such as [a] is not complete: `[{label}`"));
                }
                let is_input = last.text.trim().is_empty();
                if is_input { &mut last.inputs } else { &mut last.outputs }.push(label);
            }
            ',' | ';' if !is_quoted => all.push(Written { is_next: c == ',', ..Written::default() }),
            c if c.is_whitespace() && !last.outputs.is_empty() => {}
            c if !last.outputs.is_empty() => {
                return Err(format!(
                    "a `,` or a `;` is missing between `[{}]` and `{c}`",
                    last.outputs[last.outputs.len() - 1]
                ));
            }
            c => last.text.push(c),
        }
    }
    if is_quoted {
        return Err("a `'` is missing".into());
    }
    // A `;` at the end is fine.
    let is_empty = |w: &Written| w.text.trim().is_empty() && w.inputs.is_empty();
    while all.len() > 1 && all.last().is_some_and(is_empty) {
        all.pop();
    }
    match all.iter().any(|written| written.text.trim().is_empty()) {
        true => Err("there is a place without a filter".into()),
        false => Ok(all),
    }
}

impl Piece {
    fn new(text: &str) -> Result<(String, Self), String> {
        let (name, options) = match text.split_once('=') {
            Some((name, options)) => (name.trim(), Some(options)),
            None => (text.trim(), None),
        };
        let piece = if joints::is_known(name) {
            Piece::Joint(Box::new(Joint::new(name, options)?))
        } else if Made::is_known(name) {
            Piece::Made(Box::new(Made::from_options(name, options)?))
        } else if Filter::is_known(name) {
            Piece::Pictures(Box::new(Filter::new(text)?))
        } else {
            match SoundFilters::new(text) {
                Ok(filters) if !filters.ordered.is_empty() => Piece::Sound(filters.ordered),
                Ok(filters) => Piece::Sound(vec![SoundFilter::Simple(Box::new(filters))]),
                // It names all the others.
                Err(reason) if reason.starts_with("there is no sound filter") => {
                    let joints: Vec<&str> = joints::names().collect();
                    return Err(format!(
                        "there is no filter `{name}` here; there are {}, the sources of `-f lavfi`, \
                         and the filters of -vf and -af",
                        joints.join(", ")
                    ));
                }
                Err(reason) => return Err(reason),
            }
        };
        Ok((name.to_string(), piece))
    }

    fn inputs(&self) -> Vec<Kind> {
        match self {
            Piece::Pictures(_) => vec![Kind::Video],
            Piece::Sound(_) => vec![Kind::Audio],
            Piece::Joint(joint) => joint.inputs(),
            Piece::Made(_) => Vec::new(),
        }
    }

    pub fn outputs(&self) -> Vec<Kind> {
        match self {
            Piece::Pictures(_) => vec![Kind::Video],
            Piece::Sound(_) => vec![Kind::Audio],
            Piece::Joint(joint) => joint.outputs(),
            Piece::Made(made) => vec![if made.is_sound() { Kind::Audio } else { Kind::Video }],
        }
    }
}

/// An input before it is known what the names are.
enum Given {
    Label(String),
    Step(usize, usize),
    Unused(Kind),
}

/// Whether filters are written with names or in several rows, so that no plain
/// list can hold them.
pub fn is_graph(text: &str) -> bool {
    let mut is_quoted = false;
    let mut is_plain = false;
    text.chars().any(|c| {
        let is_sign = matches!(c, '[' | ';') && !is_quoted && !is_plain;
        is_quoted ^= c == '\'' && !is_plain;
        is_plain = c == '\\' && !is_quoted && !is_plain;
        is_sign
    })
}

impl Complex {
    pub fn new(text: &str) -> Result<Self, String> {
        Complex::of(read(text)?)
    }

    /// The filters of -vf or -af, which have one stream coming in and one going
    /// out. Those can have the names `[in]` and `[out]`.
    pub fn alone(text: &str, kind: Kind) -> Result<Self, String> {
        let mut all = read(text)?;
        let is_made = all.iter().any(|written| written.outputs.iter().any(|name| name == "in"));
        for written in &mut all {
            // An input without a name is what comes in.
            written.inputs.retain(|name| is_made || name != "in");
        }
        let mut complex = Complex::of(all)?;
        let open = complex.steps.iter().flat_map(|step| &step.inputs);
        let open: Vec<bool> = open
            .filter(|origin| !matches!(origin, Origin::Step(..)))
            .map(|origin| matches!(origin, Origin::Unused(own) if *own == kind))
            .collect();
        if open != [true] && !open.is_empty() || complex.exits.len() != 1 {
            return Err(format!(
                "one stream comes in and one goes out here, not {} and {}; -filter_complex can \
                 have others",
                open.len(),
                complex.exits.len()
            ));
        }
        if complex.kinds().any(|own| own != kind) {
            return Err("something else comes out than goes in".into());
        }
        complex.exits[0].label = None;
        Ok(complex)
    }

    fn of(all: Vec<Written>) -> Result<Self, String> {
        let mut pieces = Vec::new();
        let mut given: Vec<Vec<Given>> = Vec::new();
        // Each output by its name.
        let mut labels: HashMap<String, (usize, usize)> = HashMap::new();
        // Those that nobody has taken.
        let mut exits: Vec<Exit> = Vec::new();
        // Outputs without a name, for the next filter behind a comma.
        let mut loose: Vec<(usize, usize)> = Vec::new();
        for (number, written) in all.into_iter().enumerate() {
            let (name, piece) = Piece::new(written.text.trim())?;
            if !written.is_next {
                loose.clear();
            }
            let mut inputs: Vec<Given> = written.inputs.into_iter().map(Given::Label).collect();
            let kinds = piece.inputs();
            if inputs.len() > kinds.len() {
                return Err(format!(
                    "`{name}` takes {} and gets {}",
                    count(kinds.len(), "input"),
                    inputs.len()
                ));
            }
            let taken = loose.len().min(kinds.len() - inputs.len());
            for (step, output) in loose.drain(..taken) {
                exits.retain(|exit| (exit.step, exit.output) != (step, output));
                inputs.push(Given::Step(step, output));
            }
            inputs.extend(kinds[inputs.len()..].iter().map(|kind| Given::Unused(*kind)));
            let outputs = piece.outputs().len();
            if written.outputs.len() > outputs {
                return Err(format!(
                    "`{name}` has {}, and {} names",
                    count(outputs, "output"),
                    written.outputs.len()
                ));
            }
            let mut names = written.outputs.into_iter();
            for output in 0..outputs {
                let label = names.next();
                match &label {
                    None => loose.push((number, output)),
                    Some(label) => {
                        if labels.insert(label.clone(), (number, output)).is_some() {
                            return Err(format!("two outputs have the name `[{label}]`"));
                        }
                    }
                }
                exits.push(Exit { step: number, output, label });
            }
            pieces.push((name, piece));
            given.push(inputs);
        }
        let mut inputs = Vec::with_capacity(given.len());
        for given in given {
            let mut origins = Vec::with_capacity(given.len());
            for given in given {
                origins.push(match given {
                    Given::Step(step, output) => Origin::Step(step, output),
                    Given::Unused(kind) => Origin::Unused(kind),
                    Given::Label(label) => match labels.get(&label) {
                        Some(&(step, output)) => {
                            let is_it = |exit: &Exit| (exit.step, exit.output) == (step, output);
                            let place = exits.iter().position(is_it).ok_or_else(|| {
                                format!(
                                    "`[{label}]` goes into two filters; `split` or `asplit` makes \
                                     two of it"
                                )
                            })?;
                            exits.remove(place);
                            Origin::Step(step, output)
                        }
                        None => Origin::Stream(
                            Map::of_stream(&label)
                                .ok_or_else(|| format!("no filter has an output `[{label}]`"))?,
                        ),
                    },
                });
            }
            inputs.push(origins);
        }
        let steps = pieces.into_iter().zip(inputs);
        let steps = steps.enumerate();
        let steps = steps.map(|(number, ((name, piece), inputs))| Step { piece, name, number, inputs });
        let steps = steps.collect();
        Complex { steps, exits }.in_order()
    }

    /// Put every filter behind those that it needs.
    fn in_order(self) -> Result<Self, String> {
        let Complex { steps, mut exits } = self;
        let mut places: Vec<Option<usize>> = vec![None; steps.len()];
        let mut waiting: Vec<(usize, Step)> = steps.into_iter().enumerate().collect();
        let mut steps: Vec<Step> = Vec::with_capacity(waiting.len());
        while !waiting.is_empty() {
            let is_ready = |(_, step): &(usize, Step)| {
                step.inputs.iter().all(|origin| match origin {
                    Origin::Step(before, _) => places[*before].is_some(),
                    _ => true,
                })
            };
            let next = waiting.iter().position(is_ready).ok_or_else(|| {
                format!("`{}` needs what comes out of it itself", waiting[0].1.name)
            })?;
            let (number, mut step) = waiting.remove(next);
            for origin in &mut step.inputs {
                if let Origin::Step(before, _) = origin {
                    *before = places[*before].unwrap_or(0);
                }
            }
            places[number] = Some(steps.len());
            steps.push(step);
        }
        for exit in &mut exits {
            exit.step = places[exit.step].unwrap_or(0);
        }
        Ok(Complex { steps, exits })
    }

    /// The kinds of its outputs.
    pub fn kinds(&self) -> impl Iterator<Item = Kind> + '_ {
        self.exits.iter().map(|exit| self.steps[exit.step].piece.outputs()[exit.output])
    }
}

fn count(number: usize, what: &str) -> String {
    format!("{number} {what}{}", if number == 1 { "" } else { "s" })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn complex(text: &str) -> Complex {
        Complex::new(text).unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    fn stream(text: &str) -> Origin {
        Origin::Stream(Map::of_stream(text).unwrap())
    }

    #[test]
    fn names_connect_filters_in_any_order() {
        let graph = complex("[a][1:v] overlay=x=10 [out]; [0:v] scale=64:-2, hflip [a]");
        let names: Vec<&str> = graph.steps.iter().map(|step| step.name.as_str()).collect();
        assert_eq!(names, ["scale", "hflip", "overlay"]);
        assert_eq!(graph.steps[0].inputs, [stream("0:v")]);
        assert_eq!(graph.steps[1].inputs, [Origin::Step(0, 0)]);
        assert_eq!(graph.steps[2].inputs, [Origin::Step(1, 0), stream("1:v")]);
        assert_eq!(graph.exits, [Exit { step: 2, output: 0, label: Some("out".into()) }]);
    }

    #[test]
    fn names_come_before_what_is_handed_on() {
        // As in ffmpeg, where the picture below is [1:v] here.
        let graph = complex("[0:v]null,[1:v]overlay");
        assert_eq!(graph.steps[1].inputs, [stream("1:v"), Origin::Step(0, 0)]);
        assert_eq!(graph.exits, [Exit { step: 1, output: 0, label: None }]);
        let graph = complex("split,hstack;color=d=1;anullsrc,volume=2[quiet];");
        assert_eq!(graph.steps[0].inputs, [Origin::Unused(Kind::Video)]);
        assert_eq!(graph.steps[1].inputs, [Origin::Step(0, 0), Origin::Step(0, 1)]);
        assert_eq!(graph.kinds().collect::<Vec<_>>(), [Kind::Video, Kind::Video, Kind::Audio]);
    }

    #[test]
    fn streams_go_to_their_places_in_concat() {
        let graph = complex("[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]");
        assert_eq!(graph.steps[0].inputs.len(), 4);
        assert_eq!(graph.kinds().collect::<Vec<_>>(), [Kind::Video, Kind::Audio]);
        let labels: Vec<_> = graph.exits.iter().map(|exit| exit.label.as_deref()).collect();
        assert_eq!(labels, [Some("v"), Some("a")]);
    }

    #[test]
    fn quotes_keep_signs_from_being_read() {
        let graph = complex(r"[0:v]select='between(t,1,2)+gt(n\,9)'[a];[a]crop=w=min(iw\,64)");
        assert_eq!(graph.steps.len(), 2);
    }

    #[test]
    fn what_does_not_fit_together_is_an_error() {
        for (text, reason) in [
            ("", "without a filter"),
            ("hflip,,vflip", "without a filter"),
            ("[0:v]hflip[a", "not complete"),
            ("[0:v]hflip[a]vflip", "missing between"),
            ("[0:v]frei0r=glow", "no filter `frei0r`"),
            ("[b]hflip", "no filter has an output `[b]`"),
            ("[0:v][1:v]hflip", "takes 1 input and gets 2"),
            ("[0:v]hflip[a][b]", "has 1 output, and 2 names"),
            ("[0:v]hflip[a];[1:v]vflip[a]", "two outputs"),
            ("[0:v]hflip[a];[a]vflip[b];[a]null[c]", "goes into two filters"),
            ("[a]hflip[b];[b]vflip[a]", "needs what comes out"),
            ("[0:v]select='gt(t,1)", "`'` is missing"),
            ("concat=v=0:a=0", "nothing to do"),
            ("xstack=inputs=3", "needs a layout"),
            ("xstack=inputs=3:layout=0_0|w0_0", "a place for each"),
        ] {
            let error = Complex::new(text).expect_err(text);
            assert!(error.contains(reason), "{text}: {error}");
        }
    }
}
