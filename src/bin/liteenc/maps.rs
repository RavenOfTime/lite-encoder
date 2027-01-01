//! `-map`: which streams of the input go into the output, and in what order.

use lite_encoder::demux::{Demuxer, SkippedKind};
use lite_encoder::media::tags::language;
use lite_encoder::media::{TrackInfo, TrackKind};

use crate::run::Failure;

/// One `-map`, such as `0:a:1?` or `-0:v`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Map {
    /// Whether it takes away what others before it chose.
    removes: bool,
    input: usize,
    kind: Option<Kind>,
    /// What the file has to say about the stream.
    conditions: Vec<Condition>,
    /// The number among those that all this is true of.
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
    /// A file that goes along. It is not in the lists of streams: see [`attached`].
    Attached,
    /// Everything else, which is only left out here.
    Other,
}

/// Something that a file says about its stream.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Condition {
    /// `m:language:eng`, or `m:title` if there only has to be one.
    Tag(String, Option<String>),
    /// `disp:default+forced`.
    Flags(Vec<Flag>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flag {
    Default,
    Forced,
    Comment,
}

/// What a file says about the stream with these numbers: that of the input and
/// its own.
pub type Described<'a> = &'a dyn Fn(usize, usize) -> Option<&'a TrackInfo>;

impl Condition {
    /// Of `m:`, whose name and value have a `\` in front of what is no end.
    fn tag(text: &str) -> Option<Self> {
        let mut parts = vec![String::new()];
        let mut letters = text.chars();
        while let Some(letter) = letters.next() {
            match letter {
                ':' if parts.len() < 2 => parts.push(String::new()),
                ':' => return None,
                '\\' => parts.last_mut()?.push(letters.next()?),
                _ => parts.last_mut()?.push(letter),
            }
        }
        let mut parts = parts.into_iter();
        let name = parts.next().filter(|name| !name.is_empty())?;
        Some(Condition::Tag(name, parts.next()))
    }

    fn flags(text: &str) -> Option<Self> {
        let flag = |name| {
            Some(match name {
                "default" => Flag::Default,
                "forced" => Flag::Forced,
                "comment" => Flag::Comment,
                _ => return None,
            })
        };
        text.split('+').map(flag).collect::<Option<_>>().map(Condition::Flags)
    }

    fn is_true_of(&self, info: Option<&TrackInfo>) -> bool {
        let Some(info) = info else {
            return false;
        };
        match self {
            Condition::Tag(name, value) => match (&name[..], value) {
                ("language", None) => info.language.is_some(),
                ("language", Some(value)) => {
                    info.language.as_ref().is_some_and(|own| language::is_same(own, value))
                }
                // What it is called depends on the format.
                ("title" | "handler_name" | "name", None) => info.title.is_some(),
                ("title" | "handler_name" | "name", value) => info.title == *value,
                _ => false,
            },
            Condition::Flags(flags) => flags.iter().all(|flag| match flag {
                Flag::Default => info.is_default,
                Flag::Forced => info.is_forced,
                Flag::Comment => info.is_commentary,
            }),
        }
    }
}

impl Map {
    /// Which of the streams of its input it is about, before the number counts.
    fn all_of(&self, kinds: &[Kind], described: Described) -> Vec<usize> {
        let is_kind = |n: usize| self.kind.is_none_or(|wanted| kinds[n] == wanted);
        let is_so = |n: usize| {
            self.conditions.iter().all(|condition| condition.is_true_of(described(self.input, n)))
        };
        (0..kinds.len()).filter(|&n| is_kind(n) && is_so(n)).collect()
    }

    /// Whether it takes the first stream of this kind, and nothing else.
    pub fn is_first(&self, kind: Kind) -> bool {
        let is_one = self.kind == Some(kind)
            && self.number.unwrap_or(0) == 0
            && self.conditions.is_empty();
        is_one && self.input == 0 && !self.removes
    }

    /// The output of a filter that it chooses, if it isn't a stream.
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    pub fn new(text: &str) -> Result<Self, String> {
        let wrong = || {
            format!(
                "`{text}` is not like 0, 0:2, 0:v, 0:a:1, 0:m:language:eng or 0:s:disp:forced, with a \
                 `-` in front or a `?` behind"
            )
        };
        if let Some(label) = text.strip_prefix('[').and_then(|rest| rest.strip_suffix(']')) {
            return Ok(Map {
                removes: false,
                input: 0,
                kind: None,
                conditions: Vec::new(),
                number: None,
                is_optional: false,
                label: Some(label.trim().to_string()),
                text: text.to_string(),
            });
        }
        let (rest, removes) = text.strip_prefix('-').map_or((text, false), |rest| (rest, true));
        let (rest, is_optional) = rest.strip_suffix('?').map_or((rest, false), |rest| (rest, true));
        // What comes next, and what is behind that. There is always something.
        let split = |rest: &'_ str| match rest.split_once(':') {
            Some((next, rest)) => (next.to_string(), Some(rest.to_string())),
            None => (rest.to_string(), None),
        };
        let (first, behind) = split(rest);
        // Without a number, `a` and `v:0` are those of the first input.
        let (input, mut rest) = match number(&first) {
            Some(input) => (input, behind),
            None if matches!(&first[..], "v" | "V" | "a" | "s" | "d" | "t" | "m" | "disp") => {
                (0, Some(rest.to_string()))
            }
            None => return Err(wrong()),
        };
        let mut map = Map {
            removes,
            input,
            kind: None,
            conditions: Vec::new(),
            number: None,
            is_optional,
            label: None,
            text: text.to_string(),
        };
        while let Some(text) = rest {
            let (next, mut behind) = split(&text);
            let kind = match &next[..] {
                "v" | "V" => Some(Kind::Video),
                "a" => Some(Kind::Audio),
                "s" => Some(Kind::Subtitle),
                "d" => Some(Kind::Other),
                "t" => Some(Kind::Attached),
                _ => None,
            };
            if map.number.is_some() || kind.is_some() && map.kind.is_some() {
                return Err(wrong());
            }
            match &next[..] {
                _ if kind.is_some() => map.kind = kind,
                // Whatever is behind belongs to it.
                "m" => {
                    let tag = behind.take().and_then(|text| Condition::tag(&text));
                    map.conditions.push(tag.ok_or_else(wrong)?);
                }
                "disp" => {
                    let (flags, after) = split(&behind.take().ok_or_else(wrong)?);
                    map.conditions.push(Condition::flags(&flags).ok_or_else(wrong)?);
                    behind = after;
                }
                _ => map.number = Some(number(&next).ok_or_else(wrong)?),
            }
            rest = behind;
        }
        Ok(map)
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
    pub fn first(&self, inputs: &[&[Kind]], described: Described) -> Result<Stream, Failure> {
        let kinds = inputs.get(self.input).copied().unwrap_or_default();
        let found = self.all_of(kinds, described).get(self.number.unwrap_or(0)).copied();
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
    let is_for_all = |map: &&Map| {
        map.number.is_none() && map.label.is_none() && map.conditions.is_empty()
    };
    for map in maps.iter().filter(|map| map.input == input).filter(is_for_all) {
        if matches!(map.kind, None | Some(Kind::Video)) {
            takes = !map.removes;
        }
    }
    takes
}

/// Which of the `count` attached files of an input go into the output: those that
/// `-map 0` or `-map 0:t` names. ffmpeg leaves them out when nobody says so.
pub fn attached(maps: &[Map], input: usize, count: usize) -> Result<Vec<usize>, Failure> {
    let mut chosen = Vec::new();
    let is_for_files = |map: &&Map| map.label.is_none() && map.conditions.is_empty();
    for map in maps.iter().filter(|map| map.input == input).filter(is_for_files) {
        let found = match (map.kind, map.number) {
            (None, None) | (Some(Kind::Attached), None) => 0..count,
            (Some(Kind::Attached), Some(number)) => number.min(count)..number.saturating_add(1).min(count),
            _ => continue,
        };
        if map.removes {
            chosen.retain(|number| !found.contains(number));
            continue;
        }
        if found.is_empty() && map.kind.is_some() && !map.is_optional {
            return Err(Failure::usage(format!("`-map {}`: there is no such attached file", map.text)));
        }
        chosen.extend(found);
    }
    Ok(chosen)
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
pub fn choose(
    maps: &[Map],
    inputs: &[&[Kind]],
    described: Described,
) -> Result<Option<Vec<Choice>>, Failure> {
    let mut chosen: Option<Vec<Choice>> = None;
    for map in maps {
        if let Some(label) = &map.label {
            chosen.get_or_insert_default().push(Choice::Label(label.clone()));
            continue;
        }
        let (input, text) = (map.input, &map.text);
        if map.kind == Some(Kind::Attached) && input < inputs.len() {
            chosen.get_or_insert_default();
            continue;
        }
        let Some(kinds) = inputs.get(input) else {
            let last = inputs.len().saturating_sub(1);
            return Err(Failure::usage(match last {
                _ if inputs.is_empty() => format!("`-map {text}` is for input {input}, and there is none"),
                0 => format!("`-map {text}` is for input {input}, and there is only input 0"),
                _ => format!("`-map {text}` is for input {input}, and the last is input {last}"),
            }));
        };
        let of_kind = map.all_of(kinds, described).into_iter().map(|n| Choice::Stream(input, n));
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

    /// The sound of the first input is in English, French and French for the blind,
    /// and its subtitles are forced.
    fn about(input: usize, number: usize) -> Option<&'static TrackInfo> {
        static ALL: std::sync::LazyLock<Vec<TrackInfo>> = std::sync::LazyLock::new(|| {
            let info = |language: &str, title: &str, is_default| TrackInfo {
                language: (!language.is_empty()).then(|| language.into()),
                title: (!title.is_empty()).then(|| title.into()),
                is_default,
                is_forced: language == "ger",
                ..TrackInfo::default()
            };
            vec![
                info("", "", true),
                info("eng", "", true),
                info("", "a: b", false),
                info("fre", "", false),
                info("fre", "Description", false),
                info("ger", "", false),
            ]
        });
        ALL.get(number).filter(|_| input == 0)
    }

    fn numbers(chosen: Option<Vec<Choice>>) -> Option<Vec<Stream>> {
        let stream = |choice| match choice {
            Choice::Stream(input, number) => (input, number),
            Choice::Label(label) => panic!("{label} is no stream"),
        };
        Some(chosen?.into_iter().map(stream).collect())
    }

    fn chosen(maps: &[&str]) -> Result<Option<Vec<usize>>, String> {
        let maps: Result<Vec<Map>, String> = maps.iter().map(|text| Map::new(text)).collect();
        let chosen = choose(&maps?, &[&KINDS], &about).map_err(|failure| failure.message)?;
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
            (&["0:m:language:eng"], &[1]),
            (&["m:language:fra"], &[3, 4]),
            (&["0:a:m:language:fre", "0:v:m:title"], &[3, 4, 2]),
            (&["0", "-0:m:language"], &[0, 2]),
            (&["0:m:title:a\\: b", "0:m:title:none?"], &[2]),
            (&["0:disp:default"], &[0, 1]),
            (&["0:a:disp:default:0", "disp:forced:s"], &[1, 5]),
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
        let chosen = choose(&maps, &[&KINDS], &about).map_err(|failure| failure.message);
        assert_eq!(chosen, Ok(Some(vec![label("v"), Choice::Stream(0, 1), label("a b")])));
        assert!(Map::of_stream("[v]").is_none() && Map::of_stream("-0:v").is_none());
        assert!(takes_covers(&[Map::new("0").unwrap()], 0) && !takes_covers(&maps, 0));
    }

    #[test]
    fn streams_are_chosen_from_several_inputs() {
        let chosen = |maps: &[&str]| {
            let maps: Vec<Map> = maps.iter().map(|text| Map::new(text).unwrap()).collect();
            choose(&maps, &[&KINDS, &[Kind::Audio], &[Kind::Other, Kind::Video]], &about)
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
            (&["0:a:v"], "is not like"),
            (&["0:m"], "is not like"),
            (&["0:m:"], "is not like"),
            (&["0:m:a:b:c"], "is not like"),
            (&["0:m:language:ita"], "`-map 0:m:language:ita` finds nothing"),
            (&["0:disp"], "is not like"),
            (&["0:disp:nice"], "is not like"),
            (&["0:disp:default+forced"], "finds nothing"),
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
