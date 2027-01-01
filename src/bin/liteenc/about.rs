//! What the output says about itself: titles, languages, chapters and covers.
//! They are those of the input, but for what `-metadata`, `-map_metadata`,
//! `-map_chapters` and `-disposition` change, which mean what they do in ffmpeg.

use std::ops::Range;
use std::path::PathBuf;
use std::time::Duration;

use lite_encoder::media::tags::language;
use lite_encoder::media::{Chapter, Cover, Metadata, Tags, Timecode, Track, TrackInfo};
use lite_encoder::probe::Container;

use crate::args::TranscodeArgs;
use crate::attached;
use crate::audio::target_codec;
use crate::covers::{self, Placed};
use crate::inputs::Inputs;
use crate::maps::{self, Kind};
use crate::run::{format_size, format_timestamp, Failure};

/// What goes into an output, in the order of its streams.
pub struct Contents<'a> {
    pub tracks: &'a [Track],
    /// The numbers of `tracks` among the tracks of all inputs.
    pub places: &'a [usize],
    /// They come behind the tracks.
    pub subtitles: &'a [TrackInfo],
    /// They stand between the tracks.
    pub covers: Vec<Placed>,
}

/// The options.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AboutArgs {
    /// `-metadata`: where it goes, its name, and its value. An empty one takes
    /// away what the input has.
    texts: Vec<(Place, String, String)>,
    /// `-map_metadata`.
    tags_from: Option<From>,
    /// `-map_chapters`: the number of an input, or none at all.
    chapters_from: Option<Option<usize>>,
    /// `-disposition`.
    flags: Vec<(Streams, Flags)>,
    /// `-attach`.
    attach: Vec<PathBuf>,
}

/// Where the tags of the file come from.
#[derive(Debug, Clone, Copy, PartialEq)]
enum From {
    /// Nowhere, and those of the streams are left out as well.
    Nowhere,
    Input(usize),
    /// From a stream, which is where ffmpeg has the tags of an Ogg file.
    Stream(usize, Streams),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Place {
    File,
    Streams(Streams),
    Chapter(usize),
}

/// Such as `a:1`, `v` or `2`. Without either, all.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Streams {
    kind: Option<Kind>,
    /// Among those of its kind, or among all.
    number: Option<usize>,
}

/// `default+forced` says what a stream is, `+forced-default` what changes.
#[derive(Debug, Clone, Default, PartialEq)]
struct Flags {
    starts_over: bool,
    /// In order, and whether each is put on or taken off.
    changes: Vec<(Flag, bool)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Flag {
    Default,
    Forced,
    Comment,
    /// `attached_pic`.
    Cover,
    /// One that nothing here writes.
    Other,
}

/// Those that ffmpeg has as well.
const OTHER_FLAGS: [&str; 15] = [
    "dub",
    "original",
    "lyrics",
    "karaoke",
    "hearing_impaired",
    "visual_impaired",
    "clean_effects",
    "timed_thumbnails",
    "non_diegetic",
    "captions",
    "descriptions",
    "metadata",
    "dependent",
    "still_image",
    "multilayer",
];

/// What only the program that made the input can say.
const OF_THE_FILE: [&str; 5] =
    ["encoder", "major_brand", "minor_version", "compatible_brands", "duration"];
/// What is only copied when `-map_metadata` asks for it: when and with what the
/// input was made.
const OF_THE_MAKER: [&str; 4] =
    ["creation_time", "company_name", "product_name", "product_version"];

impl Streams {
    /// The fields behind an option's `:s`, or in front of nothing.
    fn new<'a>(fields: impl Iterator<Item = &'a str>) -> Option<Self> {
        let mut fields = fields.peekable();
        let kind = fields.peek().and_then(|field| match *field {
            "v" | "V" => Some(Kind::Video),
            "a" => Some(Kind::Audio),
            "s" => Some(Kind::Subtitle),
            "d" => Some(Kind::Other),
            "t" => Some(Kind::Attached),
            _ => None,
        });
        if kind.is_some() {
            fields.next();
        }
        let number = match fields.next() {
            Some(field) => Some(number(field)?),
            None => None,
        };
        fields.next().is_none().then_some(Streams { kind, number })
    }

    /// Whether stream `n` of `kinds` is one of these.
    fn has(&self, kinds: &[Kind], n: usize) -> bool {
        if self.kind.is_some_and(|kind| kinds[n] != kind) {
            return false;
        }
        let of_kind = |k: &&Kind| self.kind.is_none_or(|kind| **k == kind);
        self.number.is_none_or(|number| kinds[..n].iter().filter(of_kind).count() == number)
    }
}

fn number(text: &str) -> Option<usize> {
    text.parse().ok().filter(|_| text.bytes().all(|byte| byte.is_ascii_digit()))
}

impl Flags {
    /// ffmpeg's `default`, `default+forced`, `+forced-comment`, or 0 for none.
    fn new(text: &str) -> Result<Self, String> {
        let mut flags = Flags { starts_over: !text.starts_with(['+', '-']), changes: Vec::new() };
        if text == "0" {
            return Ok(flags);
        }
        let mut rest = text;
        while !rest.is_empty() {
            let is_on = !rest.starts_with('-');
            rest = rest.strip_prefix(['+', '-']).unwrap_or(rest);
            let end = rest.find(['+', '-']).unwrap_or(rest.len());
            let flag = match &rest[..end] {
                "default" => Flag::Default,
                "forced" => Flag::Forced,
                "comment" => Flag::Comment,
                "attached_pic" => Flag::Cover,
                name if OTHER_FLAGS.contains(&name) => Flag::Other,
                name => return Err(format!("there is no `{name}`, but default, forced and comment")),
            };
            flags.changes.push((flag, is_on));
            rest = &rest[end..];
        }
        Ok(flags)
    }

    fn change(&self, info: &mut TrackInfo) {
        if self.starts_over {
            (info.is_default, info.is_forced, info.is_commentary) = (false, false, false);
        }
        for &(flag, is_on) in &self.changes {
            match flag {
                Flag::Default => info.is_default = is_on,
                Flag::Forced => info.is_forced = is_on,
                Flag::Comment => info.is_commentary = is_on,
                Flag::Cover | Flag::Other => {}
            }
        }
    }
}

/// Whether [`AboutArgs::take`] is for this option.
pub fn is_option(arg: &str) -> bool {
    let name = arg.split(':').next().unwrap_or(arg);
    matches!(name, "-metadata" | "-map_metadata" | "-map_chapters" | "-disposition" | "-attach")
}

impl AboutArgs {
    pub fn take(&mut self, arg: &str, value: &str) -> Result<(), String> {
        let mut fields = arg.split(':');
        let name = fields.next().unwrap_or(arg);
        let unknown = || format!("`{}` is not known here", &arg[name.len()..]);
        match name {
            "-metadata" => {
                let place = match fields.next() {
                    None | Some("g") => Some(Place::File),
                    Some("s") => Streams::new(fields).map(Place::Streams),
                    Some("c") => fields.next().and_then(number).map(Place::Chapter),
                    Some(_) => None,
                };
                let (name, text) = value
                    .split_once('=')
                    .filter(|(name, _)| !name.is_empty())
                    .ok_or_else(|| format!("`{value}` is not like title=Something"))?;
                let place = place.ok_or_else(unknown)?;
                let is_language = name.eq_ignore_ascii_case("language") && !text.is_empty();
                let is_stream = matches!(place, Place::Streams(_));
                if is_stream && is_language && language::read(text).is_none() && text != "und" {
                    return Err(format!("`{text}` is not the code of a language, such as eng"));
                }
                self.texts.push((place, name.to_string(), text.to_string()));
            }
            "-attach" => self.attach.push(value.into()),
            "-disposition" => {
                let streams = Streams::new(fields).ok_or_else(unknown)?;
                self.flags.push((streams, Flags::new(value)?));
            }
            "-map_metadata" => {
                if !matches!(fields.next(), None | Some("g")) {
                    return Err("only the tags of the whole file can be taken from elsewhere; \
                                -metadata:s:a:0 sets one of a stream"
                        .into());
                }
                self.tags_from = Some(from(value).ok_or_else(|| {
                    format!("`{value}` is not -1, or the number of an input such as 0")
                })?);
            }
            _ => {
                let from = match value {
                    "-1" => None,
                    _ => Some(number(value).ok_or_else(|| {
                        format!("`{value}` is not -1, or the number of an input such as 0")
                    })?),
                };
                self.chapters_from = Some(from);
            }
        }
        Ok(())
    }

    /// Gives the inputs other numbers, if that works out for each.
    pub fn renumber(
        &mut self,
        place: &dyn Fn(usize) -> Result<usize, usize>,
    ) -> Result<(), usize> {
        if let Some(From::Input(input) | From::Stream(input, _)) = &mut self.tags_from {
            *input = place(*input)?;
        }
        if let Some(Some(input)) = &mut self.chapters_from {
            *input = place(*input)?;
        }
        Ok(())
    }

    /// Whether `-disposition` makes stream `n` of `kinds` a cover.
    pub fn is_cover(&self, kinds: &[Kind], n: usize) -> bool {
        let of_stream = self.flags.iter().filter(|(streams, _)| streams.has(kinds, n));
        let mut changes = of_stream.flat_map(|(_, flags)| &flags.changes);
        changes.rfind(|(flag, _)| *flag == Flag::Cover).is_some_and(|&(_, is_on)| is_on)
    }

    /// What the output says about itself.
    ///
    /// The times of chapters are those of the packets that `inputs` gives.
    pub fn settle(
        &self,
        inputs: &Inputs,
        contents: Contents,
        args: &TranscodeArgs,
        container: Container,
    ) -> Result<Metadata, Failure> {
        let Contents { tracks, places, subtitles, covers } = contents;
        // Filters can make all of a film themselves.
        let nothing = Metadata::default();
        let input = |option: &str, number: usize| match args.inputs.len().checked_sub(1) {
            None if number == 0 => Ok(&nothing),
            None => Err(Failure::usage(format!("`{option} {number}`: there is no input"))),
            Some(last) => inputs.about(number).ok_or_else(|| {
                Failure::usage(format!("`{option} {number}`: the last input is input {last}"))
            }),
        };
        let mut converts_sound = false;
        let mut kinds = Vec::with_capacity(tracks.len());
        for track in tracks {
            let is_sound = !track.codec.is_video();
            converts_sound |= is_sound && target_codec(args, container, track)?.is_some();
            kinds.push(if is_sound { Kind::Audio } else { Kind::Video });
        }
        kinds.extend(subtitles.iter().map(|_| Kind::Subtitle));
        let mut about = Metadata::default();

        match self.tags_from {
            None => {
                // Files with subtitles alone have none.
                about.tags = inputs.about(0).map(|about| about.tags.clone()).unwrap_or_default();
                about.tags.retain(|name| !is_one_of(&OF_THE_MAKER, name));
            }
            Some(From::Nowhere) => {}
            Some(From::Input(number)) => about.tags = input("-map_metadata", number)?.tags.clone(),
            Some(From::Stream(number, streams)) => {
                let file = input("-map_metadata", number)?;
                let kinds = inputs.kinds();
                let kinds = kinds.get(number).copied().unwrap_or_default();
                let stream = (0..kinds.len()).find(|&n| streams.has(kinds, n));
                let stream = stream.ok_or_else(|| {
                    Failure::usage("`-map_metadata`: the input has no such stream".to_string())
                })?;
                if inputs.container(number) == Container::Ogg {
                    about.tags = file.tags.clone();
                } else if let Some(info) = inputs.stream_info(number, stream) {
                    about.tags.set("title", info.title.as_deref().unwrap_or(""));
                    about.tags.set("language", info.language.as_deref().unwrap_or(""));
                }
            }
        }
        about.tags.retain(|name| {
            !is_one_of(&OF_THE_FILE, name) && !(converts_sound && is_about_loudness(name))
                // How much of the sound of this one file is padding.
                && !name.eq_ignore_ascii_case("iTunSMPB")
        });

        let number = match self.tags_from {
            Some(From::Input(number)) => number,
            _ => 0,
        };
        if maps::takes_covers(&args.maps, number) && !args.inputs.is_empty() {
            about.covers = input("-map_metadata", number)?.covers.clone();
        }

        let has_chapters =
            |&number: &usize| inputs.about(number).is_some_and(|about| !about.chapters.is_empty());
        let number = match self.chapters_from {
            Some(from) => from,
            None => (0..args.inputs.len()).find(has_chapters),
        };
        if let Some(number) = number.filter(|&number| number > 0 || !args.inputs.is_empty()) {
            let chapters = input("-map_chapters", number)?.chapters.clone();
            // On the timeline of all inputs together.
            about.chapters = cut(chapters, Duration::ZERO..Duration::MAX, inputs.shift(number));
        }

        let info = |&track: &usize| inputs.track_info(track).cloned().unwrap_or_default();
        about.tracks = places.iter().map(info).chain(subtitles.iter().cloned()).collect();
        let is_bare = matches!(self.tags_from, Some(From::Nowhere | From::Stream(..)));
        if is_bare {
            for info in &mut about.tracks {
                (info.title, info.language, info.timecode) = (None, None, None);
            }
        }
        if self.tags_from == Some(From::Nowhere) {
            about.chapters.iter_mut().for_each(|chapter| chapter.title.clear());
        }
        for &(place, _) in &covers {
            kinds.insert(place.min(kinds.len()), Kind::Video);
            about.tracks.insert(place.min(about.tracks.len()), TrackInfo::default());
        }
        self.change(&mut about, &kinds);
        if !self.attach.is_empty() && container != Container::Matroska {
            return Err(attached::no_place(container));
        }
        about.attachments = attached::collect(inputs, args, &self.attach)?;
        for (place, name, value) in &self.texts {
            let Place::Streams(Streams { kind: Some(Kind::Attached), number }) = place else {
                continue;
            };
            let files = about.attachments.iter_mut().enumerate();
            for (_, file) in files.filter(|(n, _)| number.is_none_or(|number| number == *n)) {
                attached::change(file, name, value);
            }
        }
        // From the last on, so that the places of the others stay right.
        let first = about.covers.len();
        for (place, cover) in covers.into_iter().rev() {
            let place = place.min(about.tracks.len() - 1);
            let title = about.tracks.remove(place).title;
            let shows = self.texts.iter().rev().find_map(|(at, name, value)| match at {
                Place::Streams(streams) if streams.has(&kinds, place) => {
                    covers::kind(value).filter(|_| name.eq_ignore_ascii_case("comment"))
                }
                _ => None,
            });
            let description = title.unwrap_or_default();
            let kind = shows.unwrap_or(cover.kind);
            about.covers.insert(first, Cover { description, kind, ..cover });
        }
        Ok(about)
    }

    /// Does what `-metadata` and `-disposition` say.
    fn change(&self, about: &mut Metadata, kinds: &[Kind]) {
        for (place, name, value) in &self.texts {
            match place {
                Place::File => about.tags.set(name, value),
                Place::Chapter(number) => {
                    let chapter = about.chapters.get_mut(*number);
                    if let Some(chapter) = chapter.filter(|_| name.eq_ignore_ascii_case("title")) {
                        chapter.title.clone_from(value);
                    }
                }
                Place::Streams(streams) => {
                    let infos = about.tracks.iter_mut().enumerate();
                    for (_, info) in infos.filter(|(n, _)| streams.has(kinds, *n)) {
                        if name.eq_ignore_ascii_case("title") {
                            info.title = Some(value.clone()).filter(|value| !value.is_empty());
                        } else if name.eq_ignore_ascii_case("language") {
                            info.language = language::read(value);
                        } else if name.eq_ignore_ascii_case("timecode") {
                            info.timecode = Timecode::parse(value);
                        }
                    }
                }
            }
        }
        for (streams, flags) in &self.flags {
            for (_, info) in about.tracks.iter_mut().enumerate().filter(|(n, _)| streams.has(kinds, *n))
            {
                flags.change(info);
            }
        }
        if !self.flags.is_empty() {
            return;
        }
        // Of several streams of a kind a player has to know which one to start
        // with.
        for kind in [Kind::Video, Kind::Audio] {
            let of_kind: Vec<usize> = (0..kinds.len()).filter(|&n| kinds[n] == kind).collect();
            if of_kind.len() > 1 && !of_kind.iter().any(|&n| about.tracks[n].is_default) {
                about.tracks[of_kind[0]].is_default = true;
            }
        }
    }
}

/// `-1`, `1`, `1:g`, or `0:s:0` for the tags of a stream.
fn from(text: &str) -> Option<From> {
    if text == "-1" {
        return Some(From::Nowhere);
    }
    let mut fields = text.split(':');
    let input = number(fields.next()?)?;
    match fields.next() {
        None => Some(From::Input(input)),
        Some("g") if fields.next().is_none() => Some(From::Input(input)),
        Some("s") => Some(From::Stream(input, Streams::new(fields)?)),
        _ => None,
    }
}

fn is_one_of(names: &[&str], name: &str) -> bool {
    names.iter().any(|other| other.eq_ignore_ascii_case(name))
}

/// Whether a tag says how loud the sound is, which is only right for the sound it
/// was measured on.
fn is_about_loudness(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    ["replaygain_", "r128_", "mp3gain_"].iter().any(|start| name.starts_with(start))
        || name == "itunnorm"
}

/// The chapters of `part`, with their times made `later`.
pub fn cut(chapters: Vec<Chapter>, part: Range<Duration>, later: Duration) -> Vec<Chapter> {
    let chapters = chapters.into_iter().filter_map(|chapter| {
        let start = chapter.start.max(part.start);
        let end = chapter.end.min(part.end);
        // One without a length may still name a place.
        let is_in = start < end || chapter.start == chapter.end && part.contains(&chapter.start);
        let moved = |time: Duration| time.saturating_add(later);
        is_in.then(|| Chapter { start: moved(start), end: moved(end), title: chapter.title })
    });
    chapters.collect()
}

/// What `liteenc probe` says in front of the duration.
pub fn describe_tags(tags: &Tags) -> String {
    let mut text = String::new();
    for (name, values) in tags.groups() {
        text += if text.is_empty() { "  Metadata:\n" } else { "" };
        text += &format!("    {}: {}\n", printable(name), printable(&values.join("; ")));
    }
    text
}

/// What it says in front of the streams.
pub fn describe_chapters(chapters: &[Chapter]) -> String {
    let mut text = String::new();
    for (n, Chapter { start, end, title }) in chapters.iter().enumerate() {
        text += if text.is_empty() { "  Chapters:\n" } else { "" };
        text += &format!("    {}: {} to ", n + 1, format_timestamp(*start));
        text += &match end {
            &Duration::MAX => "the end".to_string(),
            end => format_timestamp(*end),
        };
        text += &if title.is_empty() { "\n".into() } else { format!(", {}\n", printable(title)) };
    }
    text
}

/// What it says behind the streams.
pub fn describe_files(about: &Metadata) -> String {
    let mut text = String::new();
    for cover in &about.covers {
        let size = match cover.dimensions() {
            (0, ..) | (_, 0, _) => String::new(),
            (width, height, _) => format!(", {width}x{height}"),
        };
        let bytes = format_size(cover.data.len() as u64);
        text += &format!("    Cover: {}{size}, {bytes}\n", printable(&cover.mime));
    }
    for file in &about.attachments {
        let (name, mime) = (printable(&file.name), printable(&file.mime));
        text += &format!("    Attached: {name}, {mime}, {}\n", format_size(file.data.len() as u64));
    }
    text
}

/// What it says at the end of a stream's line.
pub fn describe_track(info: &TrackInfo) -> String {
    let mut parts = Vec::new();
    parts.extend(info.language.as_deref().map(printable));
    parts.extend(info.timecode.map(|timecode| format!("timecode {timecode}")));
    parts.extend(info.title.as_deref().map(|title| format!("\"{}\"", printable(title))));
    let flags = [
        (info.is_default, "default"),
        (info.is_forced, "forced"),
        (info.is_commentary, "comment"),
    ];
    parts.extend(flags.iter().filter(|(is_set, _)| *is_set).map(|(_, name)| name.to_string()));
    parts.iter().map(|part| format!(", {part}")).collect()
}

/// Text from a file, which must not tell a terminal what to do. What goes on on
/// another line is moved to the right.
fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.replace("\r\n", "\n").chars() {
        match c {
            '\n' => out += "\n      ",
            c if c.is_control() => out.push('\u{fffd}'),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [Kind; 4] = [Kind::Video, Kind::Audio, Kind::Audio, Kind::Audio];

    fn changed(options: &[(&str, &str)]) -> Metadata {
        let mut args = AboutArgs::default();
        for (option, value) in options {
            assert!(is_option(option), "{option}");
            args.take(option, value).unwrap();
        }
        let info = |title: &str| TrackInfo { title: Some(title.into()), ..TrackInfo::default() };
        let mut about = Metadata {
            tracks: ["v", "a", "b", "c"].map(info).to_vec(),
            ..Metadata::default()
        };
        args.change(&mut about, &KINDS);
        about
    }

    #[test]
    fn options_find_their_streams() {
        let titles = |option: &str| -> String {
            let about = changed(&[(option, "title=x")]);
            about.tracks.iter().flat_map(|track| track.title.clone()).collect()
        };
        assert_eq!(titles("-metadata"), "vabc");
        assert_eq!(titles("-metadata:s"), "xxxx");
        assert_eq!(titles("-metadata:s:a"), "vxxx");
        assert_eq!(titles("-metadata:s:a:1"), "vaxc");
        assert_eq!(titles("-metadata:s:1"), "vxbc");
        assert_eq!(titles("-metadata:s:v:0"), "xabc");
        assert_eq!(titles("-metadata:s:a:7"), "vabc");
        let about = changed(&[("-metadata:s:a:0", "language=en"), ("-metadata:s:a:1", "title=")]);
        assert_eq!(about.tracks[1].language.as_deref(), Some("eng"));
        assert_eq!(about.tracks[2].title, None);
    }

    #[test]
    fn flags_are_set_added_and_taken_away() {
        let flags = |options: &[(&str, &str)]| -> Vec<String> {
            let about = changed(options);
            let letters = |t: &TrackInfo| {
                let flags = [(t.is_default, 'd'), (t.is_forced, 'f'), (t.is_commentary, 'c')];
                flags.iter().filter(|(is_set, _)| *is_set).map(|(_, letter)| *letter).collect()
            };
            about.tracks.iter().map(letters).collect()
        };
        // The first of several sound tracks, if nobody says anything.
        assert_eq!(flags(&[]), ["", "d", "", ""]);
        assert_eq!(flags(&[("-disposition:a:1", "default")]), ["", "", "d", ""]);
        assert_eq!(flags(&[("-disposition:a", "0")]), ["", "", "", ""]);
        let two = [("-disposition:2", "default+forced"), ("-disposition:a:1", "-default+comment")];
        assert_eq!(flags(&two), ["", "", "fc", ""]);
        assert_eq!(flags(&[("-disposition:a:2", "+dub+forced")]), ["", "", "", "f"]);
    }

    #[test]
    fn chapters_are_cut_with_the_film() {
        let s = Duration::from_secs;
        let chapter = |start, end| Chapter { start, end, title: String::new() };
        let all = vec![chapter(s(0), s(5)), chapter(s(5), s(5)), chapter(s(5), s(9)), chapter(s(9), Duration::MAX)];
        let times = |part| -> Vec<(Duration, Duration)> {
            cut(all.clone(), part, s(1)).iter().map(|c| (c.start, c.end)).collect()
        };
        assert_eq!(times(s(2)..s(7)), [(s(3), s(6)), (s(6), s(6)), (s(6), s(8))]);
        assert_eq!(times(s(9)..Duration::MAX), [(s(10), Duration::MAX)]);
        assert_eq!(times(s(5)..s(5)), []);
    }

    #[test]
    fn texts_from_a_file_do_nothing_to_a_terminal() {
        let mut tags = Tags::new();
        tags.add("comment", "a\r\nb\u{1b}[2J");
        tags.add("artist", "One");
        tags.add("artist", "Two");
        let text = "  Metadata:\n    comment: a\n      b\u{fffd}[2J\n    artist: One; Two\n";
        assert_eq!(describe_tags(&tags), text);
        assert_eq!(describe_tags(&Tags::new()), "");
    }
}
