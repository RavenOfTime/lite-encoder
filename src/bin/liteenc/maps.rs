//! `-map`: which streams of the input go into the output, and in what order.

use lite_encoder::demux::{Demuxer, SkippedKind};
use lite_encoder::media::TrackKind;

use crate::run::Failure;

/// One `-map`, such as `0:a:1?` or `-0:v`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Map {
    /// Whether it takes away what others before it chose.
    removes: bool,
    kind: Option<Kind>,
    /// The number among those of its kind, or among all.
    number: Option<usize>,
    /// Whether it may be that there is none.
    is_optional: bool,
    text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Video,
    Audio,
    /// Subtitles and everything else that is only left out here.
    Other,
}

impl Map {
    pub fn new(text: &str) -> Result<Self, String> {
        let wrong = || {
            format!("`{text}` is not like 0, 0:2, 0:v, 0:a:1, with a `-` in front or a `?` behind")
        };
        let (rest, removes) = text.strip_prefix('-').map_or((text, false), |rest| (rest, true));
        let (rest, is_optional) = rest.strip_suffix('?').map_or((rest, false), |rest| (rest, true));
        let mut fields = rest.split(':');
        let input = fields.next().and_then(number).ok_or_else(wrong)?;
        if input != 0 {
            return Err(format!("`{text}` is for input {input}, and there is only input 0"));
        }
        let mut next = fields.next();
        let kind = match next {
            Some("v" | "V") => Some(Kind::Video),
            Some("a") => Some(Kind::Audio),
            Some("s" | "d" | "t") => Some(Kind::Other),
            _ => None,
        };
        if kind.is_some() {
            next = fields.next();
        }
        let number = next.map(|text| number(text).ok_or_else(wrong)).transpose()?;
        if fields.next().is_some() {
            return Err(wrong());
        }
        Ok(Map { removes, kind, number, is_optional, text: text.to_string() })
    }
}

/// Digits only.
fn number(text: &str) -> Option<usize> {
    text.parse().ok().filter(|_| text.bytes().all(|byte| byte.is_ascii_digit()))
}

/// What the streams of an input are, numbered as `liteenc probe` does: first
/// those that can be read, then the others.
pub fn kinds(demuxer: &dyn Demuxer) -> Vec<Kind> {
    let read = demuxer.tracks().iter().map(|track| match track.kind {
        TrackKind::Video { .. } => Kind::Video,
        TrackKind::Audio { .. } => Kind::Audio,
    });
    let skipped = demuxer.skipped().iter().map(|track| match track.kind {
        SkippedKind::Video => Kind::Video,
        SkippedKind::Audio => Kind::Audio,
        SkippedKind::Other => Kind::Other,
    });
    read.chain(skipped).collect()
}

/// The numbers of the streams that go into the output, in its order. `None`
/// when that is not up to `maps`: there is none, or none found anything.
pub fn choose(maps: &[Map], kinds: &[Kind]) -> Result<Option<Vec<usize>>, Failure> {
    let mut chosen: Option<Vec<usize>> = None;
    for map in maps {
        let of_kind = (0..kinds.len()).filter(|&n| map.kind.is_none_or(|kind| kinds[n] == kind));
        let found: Vec<usize> = match map.number {
            Some(number) => of_kind.skip(number).take(1).collect(),
            None => of_kind.collect(),
        };
        let text = &map.text;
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
            return Err(Failure::usage(format!(
                "`-map {text}` finds nothing: the input has {} video, {} audio and {} other \
                 streams. A `?` behind it lets that pass",
                count(Kind::Video),
                count(Kind::Audio),
                count(Kind::Other)
            )));
        }
        let chosen = chosen.get_or_insert_default();
        if let Some(twice) = found.iter().find(|n| chosen.contains(n)) {
            return Err(Failure::unsupported(format!(
                "`-map {text}` chooses stream 0:{twice} again; each goes into the output once"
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
        [Kind::Video, Kind::Audio, Kind::Video, Kind::Audio, Kind::Audio, Kind::Other];

    fn chosen(maps: &[&str]) -> Result<Option<Vec<usize>>, String> {
        let maps: Result<Vec<Map>, String> = maps.iter().map(|text| Map::new(text)).collect();
        choose(&maps?, &KINDS).map_err(|failure| failure.message)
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
    fn what_cannot_be_chosen_is_refused() {
        for (maps, reason) in [
            (&["0:v:2"][..], "2 video, 3 audio and 1 other"),
            (&["0:9"], "`-map 0:9` finds nothing"),
            (&["0", "0:1"], "stream 0:1 again"),
            (&["-0:a"], "put `-map 0` in front"),
            (&["0:a", "-0:a"], "leave nothing"),
            (&["1:0"], "only input 0"),
            (&[""], "`` is not like"),
            (&["a"], "`a` is not like"),
            (&["0:x"], "`0:x` is not like"),
            (&["0:a:-1"], "is not like"),
            (&["0:a:+1"], "is not like"),
            (&["0:a:1:2"], "is not like"),
            (&["0:1:2"], "is not like"),
            (&["0:"], "is not like"),
            (&["[out]"], "is not like"),
            (&["99999999999999999999"], "is not like"),
        ] {
            let error = chosen(maps).unwrap_err();
            assert!(error.contains(reason), "{maps:?}: {error}");
        }
    }
}
