//! What a DASH manifest (`.mpd`, ISO/IEC 23009-1) lists, as the playlists of an HLS
//! stream have it: the segments of the best pictures, and of each language of the
//! sound and of the subtitles the best as well.
//!
//! Of a manifest that is still being written it is what is there at that moment.

use std::ops::Range;

use crate::Error;

use super::playlist::{Rendition, Resource, Segment};
use super::xml::Element;

/// More segments than this are a mistake in a number.
const MOST_SEGMENTS: u64 = 1 << 20;
/// How many are looked for when nothing says how many there are.
const MOST_UNKNOWN: u64 = 1 << 16;

/// What is played together.
#[derive(Debug, Default)]
pub(super) struct Manifest {
    pub(super) pictures: Vec<Listed>,
    pub(super) sound: Vec<Listed>,
    pub(super) subtitles: Vec<Listed>,
}

/// One stream through all periods.
#[derive(Debug)]
pub(super) struct Listed {
    pub(super) about: Rendition,
    pub(super) segments: Vec<Segment>,
    /// Where files may be missing, all behind the first missing one of a range: how many
    /// there are can only be worked out from the length of the period, which many
    /// programs round, and one that is still being written doesn't have a length.
    pub(super) doubtful: Vec<Range<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Pictures,
    Sound,
    Subtitles,
}

/// Whether a file starts like a manifest.
pub(super) fn is_manifest(text: &str) -> bool {
    text.trim_start_matches('\u{feff}').trim_start().starts_with('<')
}

pub(super) fn read(text: &str) -> Result<Manifest, Error> {
    let root = Element::parse(text)?;
    if root.name != "MPD" {
        return Err(Error::Demux("not a DASH manifest: it has no element `MPD`".into()));
    }
    let mut manifest = Manifest::default();
    let whole = root.attribute("mediaPresentationDuration").and_then(seconds);
    let periods: Vec<&Element> = root.all("Period").collect();
    let starts: Vec<Option<f64>> =
        periods.iter().map(|period| period.attribute("start").and_then(seconds)).collect();
    let mut now = 0.0;
    for (n, &period) in periods.iter().enumerate() {
        let start = starts[n].unwrap_or(now);
        let next = starts.get(n + 1).copied().flatten().or(whole.filter(|_| n + 1 == periods.len()));
        let length = period.attribute("duration").and_then(seconds);
        let length = length.or(next.map(|next| next - start)).filter(|length| *length > 0.0);
        now = start + length.unwrap_or(0.0);
        // How many of each kind this period has so far.
        let mut counts = [0; 3];
        let mut best_pictures = None;
        for set in period.all("AdaptationSet") {
            // Single pictures to look for a place with.
            let is_for_seeking = [set.all("EssentialProperty"), set.all("SupplementalProperty")]
                .into_iter()
                .flatten()
                .any(|property| property.attribute("schemeIdUri").is_some_and(|id| id.contains("trickmode")));
            // The first of equals.
            let all: Vec<&Element> = set.all("Representation").collect();
            let best = all.into_iter().rev().max_by_key(|one| rank(set, one));
            let Some(best) = best.filter(|_| !is_for_seeking) else {
                continue;
            };
            let levels = [&root, period, set, best];
            match kind(set, best) {
                Some(Kind::Pictures) => {
                    let rank = rank(set, best);
                    if best_pictures.as_ref().is_none_or(|(other, _)| rank > *other) {
                        best_pictures = Some((rank, levels));
                    }
                }
                Some(Kind::Sound) => add(&mut manifest.sound, &mut counts[0], levels, length)?,
                Some(Kind::Subtitles) => add(&mut manifest.subtitles, &mut counts[1], levels, length)?,
                None => {}
            }
        }
        if let Some((_, levels)) = best_pictures {
            add(&mut manifest.pictures, &mut counts[2], levels, length)?;
        }
    }
    let all = [&manifest.pictures, &manifest.sound, &manifest.subtitles].into_iter().flatten();
    if all.map(|listed| listed.segments.len() as u64).sum::<u64>() > MOST_SEGMENTS {
        return Err(too_many());
    }
    if manifest.pictures.is_empty() && manifest.sound.is_empty() {
        return Err(Error::Demux("the DASH manifest lists neither pictures nor sound".into()));
    }
    Ok(manifest)
}

/// The size of the pictures, and the bits a second.
fn rank(set: &Element, one: &Element) -> (u64, u64) {
    let number = |name| one.number(name).or(set.number(name)).unwrap_or(0);
    (number("width").saturating_mul(number("height")), number("bandwidth"))
}

fn too_many() -> Error {
    Error::Demux("the DASH manifest lists more than a million segments".into())
}

fn kind(set: &Element, one: &Element) -> Option<Kind> {
    let said = |name| one.attribute(name).or(set.attribute(name)).unwrap_or_default();
    let (kind, format) = (said("contentType"), said("mimeType"));
    let is = |what: &str| kind == what || format.starts_with(what) && format[what.len()..].starts_with('/');
    let codecs = said("codecs");
    let is_text = ["stpp", "wvtt"].iter().any(|name| codecs.starts_with(name));
    if is("text") || is_text || format.starts_with("application/ttml") {
        Some(Kind::Subtitles)
    } else if is("video") {
        Some(Kind::Pictures)
    } else if is("audio") {
        Some(Kind::Sound)
    } else {
        None
    }
}

/// Puts the segments of a period behind those that the same stream has already.
fn add(
    all: &mut Vec<Listed>,
    count: &mut usize,
    levels: [&Element; 4],
    length: Option<f64>,
) -> Result<(), Error> {
    let (mut segments, sure) = segments(levels, length)?;
    let place = *count;
    *count += 1;
    if let Some(listed) = all.get_mut(place) {
        if let Some(first) = segments.first_mut() {
            first.is_discontinuous = true;
        }
        let before = listed.segments.len();
        if sure < segments.len() {
            listed.doubtful.push(before + sure..before + segments.len());
        }
        listed.segments.append(&mut segments);
        return Ok(());
    }
    let set = levels[2];
    let role = |wanted: &str| set.all("Role").any(|role| role.attribute("value") == Some(wanted));
    let has_roles = set.first("Role").is_some();
    let label = levels[3].first("Label").or(set.first("Label"));
    all.push(Listed {
        about: Rendition {
            uri: String::new(),
            name: label.map(|label| label.text.clone()).unwrap_or_default(),
            language: set.attribute("lang").map(str::to_string),
            is_default: if has_roles { role("main") } else { place == 0 },
            is_forced: role("forced-subtitle") || role("forced_subtitle"),
        },
        doubtful: Some(sure..segments.len()).filter(|range| !range.is_empty()).into_iter().collect(),
        segments,
    });
    Ok(())
}

/// The segments of a representation in a period that lasts `length` seconds, and how
/// many of them are there for sure.
fn segments(levels: [&Element; 4], length: Option<f64>) -> Result<(Vec<Segment>, usize), Error> {
    let base = levels.iter().fold(String::new(), |base, level| {
        level.first("BaseURL").map_or(base.clone(), |url| joined(&base, &url.text))
    });
    // The innermost counts, and takes from those around it what it doesn't say.
    let find = |name: &'static str| -> Vec<&Element> {
        levels.iter().rev().filter_map(|level| level.first(name)).collect()
    };
    let (templates, lists) = (find("SegmentTemplate"), find("SegmentList"));
    let is_template = !templates.is_empty();
    let own = if is_template { templates } else { lists };
    let said = |name: &str| own.iter().find_map(|level| level.attribute(name));
    let number = |name: &str| said(name).and_then(|text| text.trim().parse::<u64>().ok());
    let inner = |name: &str| own.iter().find_map(|level| level.first(name));

    let timescale = number("timescale").filter(|&scale| scale > 0).unwrap_or(1);
    let first = number("startNumber").unwrap_or(1);
    let one = Names {
        id: levels[3].attribute("id").unwrap_or_default(),
        bandwidth: levels[3].number("bandwidth").unwrap_or(0),
    };
    let init = match (inner("Initialization"), said("initialization")) {
        (Some(init), _) => {
            let uri = init.attribute("sourceURL").map_or(base.clone(), |uri| joined(&base, uri));
            Some(Resource { uri, range: init.attribute("range").and_then(range), key: None })
        }
        (None, Some(template)) => {
            let uri = joined(&base, &one.filled(template, 0, 0));
            Some(Resource { uri, range: None, key: None })
        }
        _ => None,
    };
    let segment = |number: u64, ticks: u64, uri: String, range| Segment {
        resource: Resource { uri, range, key: None },
        init: init.clone(),
        number,
        length: ticks as f64 / timescale as f64,
        is_discontinuous: false,
    };
    let ticks = number("duration");
    let of_period = length.map(|length| length * timescale as f64);
    let timeline = inner("SegmentTimeline").map(|line| timeline(line, number("presentationTimeOffset"), of_period));

    if is_template {
        let media = said("media").ok_or_else(|| {
            Error::Demux("the DASH manifest doesn't say what its segments are called".into())
        })?;
        let named = |number: u64, time: u64, ticks: u64| {
            segment(number, ticks, joined(&base, &one.filled(media, number, time)), None)
        };
        if let Some(times) = timeline {
            let numbered = (first..).zip(times?);
            return Ok(sure(numbered.map(|(n, (time, ticks))| named(n, time, ticks)).collect()));
        }
        let Some(ticks) = ticks.filter(|&ticks| ticks > 0) else {
            // One segment for all.
            return Ok(sure(vec![named(first, 0, of_period.unwrap_or(0.0) as u64)]));
        };
        let count = of_period.map(|all| (all / ticks as f64 - 1e-6).ceil().max(1.0) as u64);
        let last = number("endNumber").and_then(|last| last.checked_sub(first)).map(|more| more + 1);
        let known = last.or(count.map(|count| count - 1)).unwrap_or(0);
        let count = last.or(count).unwrap_or(MOST_UNKNOWN);
        if count > MOST_SEGMENTS {
            return Err(too_many());
        }
        let start = number("presentationTimeOffset").unwrap_or(0);
        let time = |n: u64| start.saturating_add(n.saturating_mul(ticks));
        let all = (0..count).map(|n| named(first.saturating_add(n), time(n), ticks)).collect();
        return Ok((all, known as usize));
    }
    if !own.is_empty() {
        let mut times = timeline.transpose()?.unwrap_or_default().into_iter();
        let mut all = Vec::new();
        let urls = own.iter().find(|list| list.first("SegmentURL").is_some());
        for (n, url) in (first..).zip(urls.iter().flat_map(|list| list.all("SegmentURL"))) {
            let uri = url.attribute("media").map_or(base.clone(), |uri| joined(&base, uri));
            let lasts = times.next().map(|(_, ticks)| ticks).or(ticks).unwrap_or(0);
            all.push(segment(n, lasts, uri, url.attribute("mediaRange").and_then(range)));
        }
        return Ok(sure(all));
    }
    // A file of its own, whose setup data and index are in it.
    if base.is_empty() || base.ends_with('/') {
        return Err(Error::Demux("the DASH manifest doesn't name the files of a stream".into()));
    }
    let resource = Resource { uri: base, range: None, key: None };
    let length = length.unwrap_or(0.0);
    let one = Segment { resource, init: None, number: 0, length, is_discontinuous: false };
    Ok(sure(vec![one]))
}

fn sure(segments: Vec<Segment>) -> (Vec<Segment>, usize) {
    let count = segments.len();
    (segments, count)
}

/// The start and the length of each segment, in ticks. The last may go on to the end
/// of the period, which has so many ticks behind `offset`.
fn timeline(
    line: &Element,
    offset: Option<u64>,
    period: Option<f64>,
) -> Result<Vec<(u64, u64)>, Error> {
    let end = period.map(|ticks| offset.unwrap_or(0).saturating_add(ticks as u64));
    let parts: Vec<&Element> = line.all("S").collect();
    let mut all = Vec::new();
    let mut now = 0_u64;
    for (n, part) in parts.iter().enumerate() {
        now = part.number("t").unwrap_or(now);
        let ticks = part.number("d").unwrap_or(0);
        let more = part.attribute("r").and_then(|text| text.trim().parse::<i64>().ok()).unwrap_or(0);
        let count = match u64::try_from(more) {
            Ok(more) => more.saturating_add(1),
            Err(_) => {
                let next = parts.get(n + 1).and_then(|next| next.number("t")).or(end);
                next.unwrap_or(now).saturating_sub(now).div_ceil(ticks.max(1)).max(1)
            }
        };
        if count.saturating_add(all.len() as u64) > MOST_SEGMENTS {
            return Err(too_many());
        }
        for _ in 0..count {
            all.push((now, ticks));
            now = now.saturating_add(ticks);
        }
    }
    Ok(all)
}

/// What the names of the files of a representation are made of.
struct Names<'a> {
    id: &'a str,
    bandwidth: u64,
}

impl Names<'_> {
    /// `$RepresentationID$`, `$Number%05d$`, `$Time$`, `$Bandwidth$` and `$$` in a
    /// template: 5.3.9.4.4.
    fn filled(&self, template: &str, number: u64, time: u64) -> String {
        let mut out = String::new();
        let mut parts = template.split('$');
        out.push_str(parts.next().unwrap_or_default());
        while let Some(name) = parts.next() {
            let (word, width) = name.split_once('%').unwrap_or((name, ""));
            let width = width.trim_start_matches('0').trim_end_matches('d').parse().unwrap_or(1_usize);
            let width = width.min(64);
            match word {
                "" => out.push('$'),
                "RepresentationID" => out.push_str(self.id),
                "Number" => out += &format!("{number:0width$}"),
                "Time" => out += &format!("{time:0width$}"),
                "Bandwidth" => out += &format!("{:0width$}", self.bandwidth),
                _ => {
                    out.push('$');
                    out.push_str(name);
                    out.push('$');
                }
            }
            out.push_str(parts.next().unwrap_or_default());
        }
        out
    }
}

/// `uri` as seen from `base`: a name, or a folder with a slash behind it.
fn joined(base: &str, uri: &str) -> String {
    let start = uri.split(['/', '?', '#']).next().unwrap_or_default();
    if start.contains(':') || uri.starts_with('/') {
        return uri.to_string();
    }
    let folder = base.rfind('/').map_or("", |at| &base[..=at]);
    format!("{folder}{uri}")
}

/// `FIRST-LAST`, both counted.
fn range(text: &str) -> Option<Range<u64>> {
    let (first, last) = text.split_once('-')?;
    let (first, last) = (first.trim().parse().ok()?, last.trim().parse::<u64>().ok()?);
    Some(first..last.checked_add(1)?).filter(|range| range.start < range.end)
}

/// `P1DT2H3M4.5S`. Years and months have no fixed length, and nothing lasts that long.
fn seconds(text: &str) -> Option<f64> {
    let mut rest = text.trim().strip_prefix('P')?;
    let (mut sum, mut is_time) = (0.0, false);
    while !rest.is_empty() {
        if let Some(more) = rest.strip_prefix('T') {
            (rest, is_time) = (more, true);
            continue;
        }
        let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.'))?;
        let number: f64 = rest[..end].parse().ok()?;
        let unit = match (rest[end..].chars().next()?, is_time) {
            ('D', false) => 86_400.0,
            ('H', true) => 3_600.0,
            ('M', true) => 60.0,
            ('S', true) => 1.0,
            ('Y' | 'M', false) if number == 0.0 => 0.0,
            _ => return None,
        };
        sum += number * unit;
        rest = &rest[end + 1..];
    }
    Some(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(listed: &Listed) -> Vec<&str> {
        listed.segments.iter().map(|segment| &segment.resource.uri[..]).collect()
    }

    fn lengths(listed: &Listed) -> Vec<f64> {
        listed.segments.iter().map(|segment| segment.length).collect()
    }

    #[test]
    fn templates_with_a_timeline_and_with_a_length() {
        let manifest = read(
            r#"<?xml version="1.0"?><MPD mediaPresentationDuration="PT0H0M9.5S"><BaseURL>all/</BaseURL><Period>
            <AdaptationSet contentType="video"><SegmentTemplate timescale="10" startNumber="0"
              initialization="i-$RepresentationID$.mp4" media="$RepresentationID$/$Number%03d$-$Time$$$.m4s">
              <SegmentTimeline><S t="5" d="20" r="1"/><S d="10"/><S t="60" d="10" r="-1"/></SegmentTimeline></SegmentTemplate>
              <Representation id="small" width="64" height="48" bandwidth="900"/>
              <Representation id="large" width="128" height="96" bandwidth="100"/></AdaptationSet>
            <AdaptationSet mimeType="audio/mp4" lang="de"><Label>Ton</Label><Role value="main"/>
              <SegmentTemplate duration="2" media="s$Number$.m4s"/><Representation id="a" bandwidth="1"/></AdaptationSet>
            <AdaptationSet mimeType="video/mp4"><EssentialProperty schemeIdUri="http://dashif.org/guidelines/trickmode"/>
              <Representation id="t" width="999" height="999"/></AdaptationSet>
            <AdaptationSet mimeType="text/vtt" lang="en"><Representation id="w"><BaseURL>/w.vtt</BaseURL></Representation></AdaptationSet>
            </Period></MPD>"#,
        )
        .unwrap();
        let [pictures] = &manifest.pictures[..] else { panic!("{manifest:?}") };
        let expected = ["000-5$", "001-25$", "002-45$", "003-60$", "004-70$", "005-80$", "006-90$"];
        assert_eq!(names(pictures), expected.map(|name| format!("all/large/{name}.m4s")));
        assert_eq!(lengths(pictures), [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(pictures.segments[3].init.as_ref().unwrap().uri, "all/i-large.mp4");
        let [sound] = &manifest.sound[..] else { panic!("{manifest:?}") };
        assert_eq!(names(sound), ["all/s1.m4s", "all/s2.m4s", "all/s3.m4s", "all/s4.m4s", "all/s5.m4s"]);
        assert!(sound.doubtful.len() == 1 && sound.doubtful[0] == (4..5));
        assert_eq!(sound.about.name, "Ton");
        assert_eq!((sound.about.language.as_deref(), sound.about.is_default), (Some("de"), true));
        assert_eq!(names(&manifest.subtitles[0]), ["/w.vtt"]);
    }

    #[test]
    fn lists_single_files_and_several_periods() {
        let manifest = read(
            r#"<MPD><Period duration="PT2S"><AdaptationSet><Representation id="1" mimeType="video/webm">
              <BaseURL>one.webm</BaseURL><SegmentBase indexRange="1-2"/></Representation></AdaptationSet></Period>
            <Period duration="PT3S"><AdaptationSet contentType="video"><Representation id="1"><BaseURL>two.mp4</BaseURL>
              <SegmentList duration="2"><Initialization range="0-99"/><SegmentURL mediaRange="100-199"/>
              <SegmentURL media="other.mp4" mediaRange="5-4"/></SegmentList></Representation></AdaptationSet></Period></MPD>"#,
        )
        .unwrap();
        let [listed] = &manifest.pictures[..] else { panic!("{manifest:?}") };
        assert_eq!(names(listed), ["one.webm", "two.mp4", "other.mp4"]);
        assert_eq!(lengths(listed), [2.0, 2.0, 2.0]);
        let breaks: Vec<_> = listed.segments.iter().map(|segment| segment.is_discontinuous).collect();
        assert_eq!(breaks, [false, true, false]);
        let ranges: Vec<_> = listed.segments.iter().map(|segment| segment.resource.range.clone()).collect();
        assert_eq!(ranges, [None, Some(100..200), None]);
        assert_eq!(listed.segments[1].init.as_ref().unwrap().range, Some(0..100));
    }

    #[test]
    fn numbers_that_make_no_sense() {
        let of = |inside: &str| {
            read(&format!(
                "<MPD><Period duration=\"PT4S\"><AdaptationSet contentType=\"audio\">{inside}\
                 <Representation id=\"1\"/></AdaptationSet></Period></MPD>"
            ))
        };
        let most = u64::MAX;
        assert!(of("").is_err());
        assert!(of("<SegmentTemplate duration=\"1\"/>").is_err());
        assert!(of(&format!(
            "<SegmentTemplate media=\"$Number$\"><SegmentTimeline><S d=\"1\" r=\"{}\"/></SegmentTimeline>\
             </SegmentTemplate>",
            i64::MAX
        ))
        .is_err());
        let long = of(&format!(
            "<SegmentTemplate media=\"$Number%0999999999999d$\" duration=\"{most}\" \
             startNumber=\"{most}\" presentationTimeOffset=\"{most}\"/>"
        ))
        .unwrap();
        assert_eq!(long.sound[0].segments.len(), 1);
        let endless = format!("<SegmentTemplate media=\"$Number$\" timescale=\"{most}\" duration=\"1\"/>");
        assert!(of(&endless).is_err());
        let zero = of("<SegmentTemplate media=\"a\" timescale=\"0\" duration=\"0\"/>").unwrap();
        assert_eq!(names(&zero.sound[0]), ["a"]);
        for text in ["<MPD/>", "<HTML/>", "<MPD><Period/></MPD>", "#EXTM3U"] {
            assert!(read(text).is_err(), "{text}");
        }
        assert_eq!(seconds("P1DT2H3M4.5S"), Some(93_784.5));
        for text in ["", "5", "P1Y", "PT", "PT5", "PTS", "P5S"] {
            assert!(seconds(text).is_none_or(|time| text == "PT" && time == 0.0), "{text}");
        }
    }
}
