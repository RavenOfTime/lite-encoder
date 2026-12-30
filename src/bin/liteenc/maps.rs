//! `-map`: which streams of the input go into the output, and in what order.

use lite_encoder::demux::{Demuxer, SkippedKind};
use lite_encoder::media::TrackKind;

use crate::run::Failure;

/// One `-map`, such as `0:a:1?` or `-0:v`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Map {
    /// Whether it takes away what others before it chose.
    removes: bool,
    input: usize,
    kind: Option<Kind>,
    /// The number among those of its kind, or among all.
    number: Option<usize>,
    /// Whether it may be that there is none.
    is_optional: bool,
    /// The name of what comes out of a filter, such as `[out]`, in place of all
    /// that.
    label: Option<String>,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Video,
    Audio,
    Subtitle,
    /// Everything else, which is only left out here.
    Other,
}

impl Map {
    /// Whether it takes the first stream of this kind, and nothing else.
    pub fn is_first(&self, kind: Kind) -> bool {
        let is_one = self.kind == Some(kind) && self.number.unwrap_or(0) == 0;
        is_one && self.input == 0 && !self.removes
    }

    /// The output of a filter that it chooses, if it isn't a stream.
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    pub fn new(text: &str) -> Result<Self, String> {
        let wrong = || {
            format!("`{text}` is not like 0, 0:2, 0:v, 0:a:1, with a `-` in front or a `?` behind")
        };
        if let Some(label) = text.strip_prefix('[').and_then(|rest| rest.strip_suffix(']')) {
            return Ok(Map {
                removes: false,
                input: 0,
                kind: None,
                number: None,
                is_optional: false,
                label: Some(label.trim().to_string()),
                text: text.to_string(),
            });
        }
        let (rest, removes) = text.strip_prefix('-').map_or((text, false), |rest| (rest, true));
        let (rest, is_optional) = rest.strip_suffix('?').map_or((rest, false), |rest| (rest, true));
        let mut fields = rest.split(':');
        let mut next = fields.next();
        // Without a number, `a` and `v:0` are those of the first input.
        let input = match next.and_then(number) {
            Some(input) => {
                next = fields.next();
                input
            }
            None if matches!(next, Some("v" | "V" | "a" | "s" | "d" | "t")) => 0,
            None => return Err(wrong()),
        };
        let kind = match next {
            Some("v" | "V") => Some(Kind::Video),
            Some("a") => Some(Kind::Audio),
            Some("s") => Some(Kind::Subtitle),
            Some("d" | "t") => Some(Kind::Other),
            _ => None,
        };
        if kind.is_some() {
            next = fields.next();
        }
        let number = next.map(|text| number(text).ok_or_else(wrong)).transpose()?;
        if fields.next().is_some() {
            return Err(wrong());
        }
        Ok(Map { removes, input, kind, number, is_optional, label: None, text: text.to_string() })
    }

    /// A stream that a filter takes, such as `0:v`.
    pub fn of_stream(text: &str) -> Option<Self> {
        Map::new(text).ok().filter(|map| !map.removes && !map.is_optional && map.label.is_none())
    }

    /// Gives the input another number, if there is one for it.
    pub fn renumber(
        &mut self,
        place: &dyn Fn(usize) -> Result<usize, usize>,
    ) -> Result<(), usize> {
        if self.label.is_none() {
            self.input = place(self.input)?;
        }
        Ok(())
    }

    /// The first stream that this stands for.
    pub fn first(&self, inputs: &[&[Kind]]) -> Result<Stream, Failure> {
        let kinds = inputs.get(self.input).copied().unwrap_or_default();
        let is_it = |kind: &Kind| self.kind.is_none_or(|wanted| *kind == wanted);
        let mut of_kind = (0..kinds.len()).filter(|&n| is_it(&kinds[n]));
        let found = of_kind.nth(self.number.unwrap_or(0));
        if found.is_some_and(|number| kinds[number] == Kind::Subtitle) {
            return Err(Failure::unsupported(format!(
                "`-filter_complex`: `[{}]` has subtitles, and this build doesn't draw those",
                self.text
            )));
        }
        found.map(|number| (self.input, number)).ok_or_else(|| {
            Failure::usage(format!("`-filter_complex`: there is no stream `[{}]`", self.text))
        })
    }
}

/// Digits only.
fn number(text: &str) -> Option<usize> {
    text.parse().ok().filter(|_| text.bytes().all(|byte| byte.is_ascii_digit()))
}

/// What the streams of an input are, numbered as `liteenc probe` does: first
/// those that can be read, then subtitles, then the others.
pub fn kinds(demuxer: &dyn Demuxer) -> Vec<Kind> {
    let read = demuxer.tracks().iter().map(|track| match track.kind {
        TrackKind::Video { .. } => Kind::Video,
        TrackKind::Audio { .. } => Kind::Audio,
    });
    let skipped = demuxer.skipped().iter().map(|track| match track.kind {
        SkippedKind::Video => Kind::Video,
        SkippedKind::Audio => Kind::Audio,
        SkippedKind::Chapters | SkippedKind::Other => Kind::Other,
    });
    let subtitles = demuxer.subtitle_tracks().iter().map(|_| Kind::Subtitle);
    read.chain(subtitles).chain(skipped).collect()
}

/// Whether the covers of an input go into the output. For ffmpeg they are among
/// the pictures.
pub fn takes_covers(maps: &[Map], input: usize) -> bool {
    let mut takes = maps.is_empty();
    for map in maps.iter().filter(|map| map.input == input && map.number.is_none() && map.label.is_none()) {
        if matches!(map.kind, None | Some(Kind::Video)) {
            takes = !map.removes;
        }
    }
    takes
}

/// A stream: the number of its input, and its own number there.
pub type Stream = (usize, usize);

/// Something that a `-map` chooses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Choice {
    Stream(usize, usize),
    /// What a filter gives that name.
    Label(String),
}

/// The streams that go into the output, in its order, out of those of `inputs`.
/// `None` when that is not up to `maps`: there is none, or none found anything.
pub fn choose(maps: &[Map], inputs: &[&[Kind]]) -> Result<Option<Vec<Choice>>, Failure> {
    let mut chosen: Option<Vec<Choice>> = None;
    for map in maps {
        if let Some(label) = &map.label {
            chosen.get_or_insert_default().push(Choice::Label(label.clone()));
            continue;
        }
        let (input, text) = (map.input, &map.text);
        let Some(kinds) = inputs.get(input) else {
            let last = inputs.len().saturating_sub(1);
            return Err(Failure::usage(match last {
                _ if inputs.is_empty() => format!("`-map {text}` is for input {input}, and there is none"),
                0 => format!("`-map {text}` is for input {input}, and there is only input 0"),
                _ => format!("`-map {text}` is for input {input}, and the last is input {last}"),
            }));
        };
        let of_kind = (0..kinds.len()).filter(|&n| map.kind.is_none_or(|kind| kinds[n] == kind));
        let of_kind = of_kind.map(|n| Choice::Stream(input, n));
        let found: Vec<Choice> = match map.number {
            Some(number) => of_kind.skip(number).take(1).collect(),
            None => of_kind.collect(),
        };
        if map.removes {
            let Some(chosen) = &mut chosen else {
                return Err(Failure::usage(format!(
                    "`-map {text}` takes away from what other `-map` before it chose; put \
                     `-map 0` in front for all the rest"
                )));
            };
            chosen.retain(|n| !found.contains(n));
            continue;
        }
        if found.is_empty() {
            if map.is_optional {
                continue;
            }
            let count = |kind| kinds.iter().filter(|&&k| k == kind).count();
            let subtitles = match count(Kind::Subtitle) {
                0 => " audio".to_string(),
                count => format!(" audio, {count} subtitle"),
            };
            return Err(Failure::usage(format!(
                "`-map {text}` finds nothing: input {input} has {} video, {}{subtitles} and {} \
                 other streams. A `?` behind it lets that pass",
                count(Kind::Video),
                count(Kind::Audio),
                count(Kind::Other)
            )));
        }
        let chosen = chosen.get_or_insert_default();
        if let Some(Choice::Stream(_, twice)) = found.iter().find(|n| chosen.contains(n)) {
            return Err(Failure::unsupported(format!(
                "`-map {text}` chooses stream {input}:{twice} again; each goes into the output once"
            )));
        }
        chosen.extend(found);
    }
    match chosen {
        Some(chosen) if chosen.is_empty() => {
            Err(Failure::usage("the `-map` options leave nothing to write"))
        }
        chosen => Ok(chosen),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [Kind; 6] =
        [Kind::Video, Kind::Audio, Kind::Video, Kind::Audio, Kind::Audio, Kind::Subtitle];

    fn numbers(chosen: Option<Vec<Choice>>) -> Option<Vec<Stream>> {
        let stream = |choice| match choice {
            Choice::Stream(input, number) => (input, number),
            Choice::Label(label) => panic!("{label} is no stream"),
        };
        Some(chosen?.into_iter().map(stream).collect())
    }

    fn chosen(maps: &[&str]) -> Result<Option<Vec<usize>>, String> {
        let maps: Result<Vec<Map>, String> = maps.iter().map(|text| Map::new(text)).collect();
        let chosen = choose(&maps?, &[&KINDS]).map_err(|failure| failure.message)?;
        Ok(numbers(chosen).map(|streams| streams.into_iter().map(|(_, n)| n).collect()))
    }

    #[test]
    fn streams_of_the_first_input_need_no_number() {
        assert_eq!(Map::new("a").unwrap().kind, Some(Kind::Audio));
        let map = Map::new("v:1?").unwrap();
        assert_eq!((map.input, map.kind, map.number), (0, Some(Kind::Video), Some(1)));
        assert!(map.is_optional);
        assert!(Map::new("x").is_err() && Map::new("").is_err());
    }

    #[test]
    fn streams_are_chosen_in_the_order_given() {
        for (maps, streams) in [
            (&["0"][..], &[0, 1, 2, 3, 4, 5][..]),
            (&["0:2"], &[2]),
            (&["0:v"], &[0, 2]),
            (&["0:V:1"], &[2]),
            (&["0:a:1"], &[3]),
            (&["0:s"], &[5]),
            (&["0:a", "0:v"], &[1, 3, 4, 0, 2]),
            (&["0", "-0:a"], &[0, 2, 5]),
            (&["0", "-0:a:0"], &[0, 2, 3, 4, 5]),
            (&["0", "-0:a", "0:a:2"], &[0, 2, 5, 4]),
            (&["0", "-0:9", "-0:v:7"], &[0, 1, 2, 3, 4, 5]),
            (&["0:v:0", "0:v:5?", "0:a:0?"], &[0, 1]),
        ] {
            assert_eq!(chosen(maps), Ok(Some(streams.to_vec())), "{maps:?}");
        }
        // As if nothing had been said.
        assert_eq!(chosen(&[]), Ok(None));
        assert_eq!(chosen(&["0:v:5?"]), Ok(None));
    }

    #[test]
    fn outputs_of_filters_go_by_their_names() {
        let maps = ["[v]", "0:a:0", "[a b]"].map(|text| Map::new(text).unwrap());
        let label = |name: &str| Choice::Label(name.into());
        let chosen = choose(&maps, &[&KINDS]).map_err(|failure| failure.message);
        assert_eq!(chosen, Ok(Some(vec![label("v"), Choice::Stream(0, 1), label("a b")])));
        assert!(Map::of_stream("[v]").is_none() && Map::of_stream("-0:v").is_none());
        assert!(takes_covers(&[Map::new("0").unwrap()], 0) && !takes_covers(&maps, 0));
    }

    #[test]
    fn streams_are_chosen_from_several_inputs() {
        let chosen = |maps: &[&str]| {
            let maps: Vec<Map> = maps.iter().map(|text| Map::new(text).unwrap()).collect();
            choose(&maps, &[&KINDS, &[Kind::Audio], &[Kind::Other, Kind::Video]])
                .map(numbers)
                .map_err(|failure| failure.message)
        };
        assert_eq!(chosen(&["2:v", "0:a:1", "1"]), Ok(Some(vec![(2, 1), (0, 3), (1, 0)])));
        assert_eq!(chosen(&["0:v", "1", "-1:a", "1:v?"]), Ok(Some(vec![(0, 0), (0, 2)])));
        assert!(chosen(&["1:v"]).unwrap_err().contains("input 1 has 0 video, 1 audio"));
        assert!(chosen(&["3:v?"]).unwrap_err().contains("the last is input 2"));
        assert!(chosen(&["1:a", "1:0"]).unwrap_err().contains("stream 1:0 again"));
    }

    #[test]
    fn what_cannot_be_chosen_is_refused() {
        for (maps, reason) in [
            (&["0:v:2"][..], "2 video, 3 audio, 1 subtitle and 0 other"),
            (&["0:d"], "`-map 0:d` finds nothing"),
            (&["0:9"], "`-map 0:9` finds nothing"),
            (&["0", "0:1"], "stream 0:1 again"),
            (&["-0:a"], "put `-map 0` in front"),
            (&["0:a", "-0:a"], "leave nothing"),
            (&["1:0"], "only input 0"),
            (&[""], "`` is not like"),
            (&["0:x"], "`0:x` is not like"),
            (&["0:a:-1"], "is not like"),
            (&["0:a:+1"], "is not like"),
            (&["0:a:1:2"], "is not like"),
            (&["0:1:2"], "is not like"),
            (&["0:"], "is not like"),
            (&["[out"], "is not like"),
            (&["99999999999999999999"], "is not like"),
        ] {
            let error = chosen(maps).unwrap_err();
            assert!(error.contains(reason), "{maps:?}: {error}");
        }
    }
}
