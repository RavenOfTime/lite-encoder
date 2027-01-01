//! `-f tee`: the same packets into several files, so that pictures and sound are
//! encoded once: `"a.mp4|[f=mpegts:select=v]b.ts"`.

use std::time::Duration;

use lite_encoder::media::{Cover, Metadata, Packet, Track, TrackId};
use lite_encoder::mux::{Muxer, Trim};
use lite_encoder::subtitle::SubtitleTrack;
use lite_encoder::Error;

use crate::args::TranscodeArgs;
use crate::output::Output;
use crate::run::{output_container, Failure};
use crate::say::caution;

/// Options of one output that change how a file is written and not what is in it.
const OPTIONS: [&str; 24] = [
    "f",
    "movflags",
    "id3v2_version",
    "write_id3v1",
    "segment_time",
    "segment_format",
    "segment_start_number",
    "segment_list",
    "segment_list_type",
    "reset_timestamps",
    "hls_time",
    "hls_list_size",
    "hls_flags",
    "hls_segment_type",
    "hls_segment_filename",
    "hls_playlist_type",
    "hls_base_url",
    "seg_duration",
    "init_seg_name",
    "media_seg_name",
    "window_size",
    "single_file",
    "adaptation_sets",
    "hls_playlist",
];

/// One of the files.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    /// Its name and format, and what else there is in its brackets.
    pub args: Box<TranscodeArgs>,
    /// `select`: which of the streams it gets, or `None` for all.
    select: Option<Vec<Selection>>,
    /// `onfail=ignore`: the others go on without it.
    is_optional: bool,
}

/// `v`, `a:1`, or the number of a stream.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Selection {
    is_video: Option<bool>,
    number: Option<usize>,
}

impl Selection {
    fn new(text: &str) -> Option<Self> {
        let (kind, number) = match text.split_once(':') {
            Some((kind, number)) => (kind, Some(number.parse().ok()?)),
            None => match text.parse() {
                Ok(number) => return Some(Selection { is_video: None, number: Some(number) }),
                Err(_) => (text, None),
            },
        };
        let is_video = match kind {
            "v" => true,
            "a" => false,
            _ => return None,
        };
        Some(Selection { is_video: Some(is_video), number })
    }

    /// `number` counts all streams, and `of_kind` those before it of its kind.
    fn takes(self, is_video: bool, number: usize, of_kind: usize) -> bool {
        match self.is_video {
            Some(kind) => kind == is_video && self.number.is_none_or(|wanted| wanted == of_kind),
            None => self.number == Some(number),
        }
    }
}

/// Splits at `separator`, but not behind a `\` or within `'`. Both stay where
/// they are.
fn split(text: &str, separator: char) -> Vec<&str> {
    let (mut parts, mut start) = (Vec::new(), 0);
    let (mut is_quoted, mut is_escaped) = (false, false);
    for (at, c) in text.char_indices() {
        if is_escaped {
            is_escaped = false;
        } else if c == '\'' {
            is_quoted = !is_quoted;
        } else if !is_quoted && c == '\\' {
            is_escaped = true;
        } else if !is_quoted && c == separator {
            parts.push(&text[start..at]);
            start = at + c.len_utf8();
        }
    }
    parts.push(&text[start..]);
    parts
}

/// Without its quotes and its `\`.
fn plain(text: &str) -> String {
    let (mut out, mut is_quoted, mut chars) = (String::new(), false, text.chars());
    while let Some(c) = chars.next() {
        match c {
            '\'' => is_quoted = !is_quoted,
            // In a name from Windows it stands in front of a letter.
            '\\' if !is_quoted => match chars.next() {
                Some(next) if next.is_alphanumeric() => out.extend([c, next]),
                Some(next) => out.push(next),
                None => out.push(c),
            },
            c => out.push(c),
        }
    }
    out
}

/// The outputs in `text`. `parse` reads a command line for one output.
pub fn parts(
    text: &str,
    parse: impl Fn(&[String]) -> Result<TranscodeArgs, String>,
) -> Result<Vec<Part>, String> {
    let mut parts = Vec::new();
    for part in split(text, '|') {
        // The brackets are read once more without these quotes, as in ffmpeg:
        // `[select=\'v,a:0\']`.
        let part = plain(part);
        let (options, name) = match part.trim_start().strip_prefix('[') {
            Some(rest) => {
                let close = split(rest, ']')[0].len();
                let name = rest.get(close + 1..).ok_or_else(|| format!("`{part}` has no `]`"))?;
                (&rest[..close], name)
            }
            None => ("", part.as_str()),
        };
        if name.is_empty() {
            return Err(format!("`{text}` has an output without a name"));
        }
        let mut line: Vec<String> = ["-i", "input"].map(String::from).into();
        let (mut select, mut is_optional) = (None, false);
        for option in split(options, ':').into_iter().filter(|option| !option.is_empty()) {
            let (key, value) = option.split_once('=').ok_or_else(|| format!("`{option}` has no value"))?;
            let value = plain(value);
            match key {
                "select" => {
                    let wrong = || format!("`select={value}` needs streams like `v,a:0`");
                    let list = value.split(',').map(|one| Selection::new(one.trim()));
                    select = Some(list.collect::<Option<Vec<_>>>().ok_or_else(wrong)?);
                }
                "onfail" if value == "abort" || value == "ignore" => is_optional = value == "ignore",
                "bsfs" | "bsfs/v" | "bsfs/a" => {
                    line.extend([key.replace("bsfs/", "-bsf:").replace("bsfs", "-bsf"), value]);
                }
                _ if OPTIONS.contains(&key) => line.extend([format!("-{key}"), value]),
                _ => return Err(format!("an output of `tee` has no option `{option}` here")),
            }
        }
        line.push(name.to_string());
        let args = Box::new(parse(&line)?);
        let container = output_container(&args).map_err(|failure| failure.message)?;
        if container.is_for_pictures() || container.is_for_tests() {
            return Err(format!("`tee` can't write {container}"));
        }
        parts.push(Part { args, select, is_optional });
    }
    Ok(parts)
}

struct Branch {
    /// `None` once it failed.
    output: Option<Output>,
    is_optional: bool,
    /// Which of the streams it gets. In its file they count from 0.
    tracks: Vec<TrackId>,
}

impl Branch {
    fn track(&self, track: TrackId) -> Option<TrackId> {
        let place = self.tracks.iter().position(|own| *own == track)?;
        Some(TrackId(place as u32))
    }

    /// Do something with the output, if it is still there. If that fails and
    /// nobody needs the output, it is given up.
    fn with(&mut self, act: impl FnOnce(&mut Output) -> Result<(), Error>) -> Result<(), Error> {
        let Some(output) = &mut self.output else {
            return Ok(());
        };
        match act(output) {
            Err(error) if self.is_optional => {
                caution!("one output of `tee` is given up: {error}");
                self.output = None;
                Ok(())
            }
            result => result,
        }
    }
}

pub struct Tee {
    branches: Vec<Branch>,
}

impl Tee {
    pub fn new(
        args: &TranscodeArgs,
        parts: &[Part],
        tracks: &[Track],
        trims: &[(TrackId, Trim)],
        origin: Duration,
        about: &Metadata,
        frame_rate: Option<(u32, u32)>,
    ) -> Result<Self, Failure> {
        let mut branches = Vec::with_capacity(parts.len());
        for part in parts {
            let own = &part.args;
            let args = TranscodeArgs {
                output: own.output.clone(),
                output_format: own.output_format,
                is_quicktime: own.is_quicktime,
                programme: own.programme,
                brand: own.brand,
                fragmented: own.fragmented,
                index_first: own.index_first,
                tag_version: own.tag_version,
                segments: own.segments.clone(),
                hls: own.hls.clone(),
                dash: own.dash.clone(),
                tee: Vec::new(),
                bitstream: own.bitstream.clone(),
                stats: Some(false),
                progress: None,
                size_limit: None,
                ..args.clone()
            };
            let (mut chosen, mut counts) = (Vec::new(), [0, 0]);
            for (number, track) in tracks.iter().enumerate() {
                let is_video = track.codec.is_video();
                let of_kind = &mut counts[usize::from(is_video)];
                let takes = |list: &Vec<Selection>| {
                    list.iter().any(|selection| selection.takes(is_video, number, *of_kind))
                };
                if part.select.as_ref().is_none_or(takes) {
                    chosen.push(track.clone());
                }
                *of_kind += 1;
            }
            if chosen.is_empty() {
                let name = args.output_name();
                return Err(Failure::usage(format!("`select` leaves no stream for '{name}'")));
            }
            let mut branch = Branch {
                output: None,
                is_optional: part.is_optional,
                tracks: chosen.iter().map(|track| track.id).collect(),
            };
            for (number, track) in chosen.iter_mut().enumerate() {
                track.id = TrackId(number as u32);
            }
            let trims = trims.iter().filter_map(|&(id, trim)| Some((branch.track(id)?, trim)));
            let container = output_container(&args)?;
            let output =
                Output::new(container, &args, chosen, trims.collect(), origin, about.clone(), frame_rate);
            branch.output = match output {
                Err(failure) if part.is_optional => {
                    caution!("one output of `tee` is left out: {}", failure.message);
                    None
                }
                output => Some(output?),
            };
            branches.push(branch);
        }
        Ok(Tee { branches })
    }

    pub fn write(&mut self, packet: &Packet, padding: Option<u32>) -> Result<(), Error> {
        for branch in &mut self.branches {
            if let Some(track) = branch.track(packet.track) {
                branch.with(|output| output.write(Packet { track, ..packet.clone() }, padding))?;
            }
        }
        Ok(())
    }

    pub fn hide_before(&mut self, track: TrackId, time: Duration) -> Result<(), Error> {
        for branch in &mut self.branches {
            if let Some(track) = branch.track(track) {
                branch.with(|output| output.hide_before(track, time))?;
            }
        }
        Ok(())
    }

    pub fn set_extra_data(&mut self, track: TrackId, extra_data: &[u8]) -> Result<(), Error> {
        for branch in &mut self.branches {
            if let Some(track) = branch.track(track) {
                branch.with(|output| output.set_extra_data(track, extra_data.to_vec()))?;
            }
        }
        Ok(())
    }

    /// Returns the bytes of all files.
    pub fn finalize(self) -> Result<u64, Error> {
        let mut bytes = 0;
        for mut branch in self.branches {
            if let Some(output) = branch.output.take() {
                match output.finalize() {
                    Err(error) if branch.is_optional => {
                        caution!("one output of `tee` is not complete: {error}");
                    }
                    result => bytes += result?.1,
                }
            }
        }
        Ok(bytes)
    }
}

/// What an [`Output`] asks of any file. Its packets come through [`Tee::write`],
/// and each branch has got its metadata when it was made.
impl Muxer for Tee {
    fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        self.write(packet, None)
    }

    /// Each does it when it ends.
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn add_subtitles(&mut self, track: SubtitleTrack) -> Result<(), Error> {
        for branch in &mut self.branches {
            branch.with(|output| {
                if !output.takes_subtitles(&track.format) {
                    caution!("one output of `tee` has no place for {} subtitles", track.format.name());
                    return Ok(());
                }
                output.add_subtitles(vec![track.clone()])
            })?;
        }
        Ok(())
    }

    fn end_subtitles(&mut self) {
        for output in self.branches.iter_mut().filter_map(|branch| branch.output.as_mut()) {
            output.end_subtitles();
        }
    }

    fn takes_cover(&self, _cover: &Cover) -> bool {
        // Each branch has said what it thinks of it.
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outputs_are_split_where_nothing_is_quoted() {
        assert_eq!(split(r"a.mp4|[select=\'v,a\']b.mkv|c\|d.ts", '|').len(), 3);
        assert_eq!(plain(r"[select=\'v,a:0\']b.mkv"), "[select='v,a:0']b.mkv");
        assert_eq!(split("a|'b|c'|d", '|'), ["a", "'b|c'", "d"]);
        assert_eq!(plain(r"c\|d'e:f'"), "c|de:f");
        assert_eq!(plain(r"C:\films\a.mp4"), r"C:\films\a.mp4");
    }

    #[test]
    fn a_selection_goes_by_kind_or_number() {
        let takes = |text, is_video, number, of_kind| {
            Selection::new(text).unwrap().takes(is_video, number, of_kind)
        };
        assert!(takes("v", true, 0, 0) && takes("v", true, 3, 1) && !takes("v", false, 1, 0));
        assert!(takes("a:1", false, 2, 1) && !takes("a:1", false, 1, 0) && !takes("a:1", true, 2, 1));
        assert!(takes("2", false, 2, 1) && !takes("2", true, 1, 0));
        assert_eq!([Selection::new("x"), Selection::new("a:b"), Selection::new("")], [None; 3]);
    }
}
