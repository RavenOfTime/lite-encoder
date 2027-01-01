//! `-f segment`: one file after the other, each of which starts with a key
//! picture and can be played on its own.

use std::path::PathBuf;
use std::time::Duration;

use lite_encoder::demux::images::NamePattern;
use lite_encoder::media::{Metadata, Packet, Track, TrackId};
use lite_encoder::mux::Trim;
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::args::TranscodeArgs;
use crate::output::Output;
use crate::run::Failure;

/// Times that were rounded to milliseconds may be this much too early.
const TOLERANCE: Duration = Duration::from_millis(2);

/// How `-segment_list` lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListFormat {
    /// A name on each line.
    Flat,
    /// The name, the start and the end.
    Csv,
    /// For `-f concat`.
    Concat,
    M3u8,
}

impl ListFormat {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "flat" | "txt" => ListFormat::Flat,
            "csv" => ListFormat::Csv,
            "ffconcat" | "ext_ffconcat" => ListFormat::Concat,
            "m3u8" | "hls" => ListFormat::M3u8,
            _ => return None,
        })
    }
}

/// The `-segment_` options.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SegmentArgs {
    /// Two seconds, if nobody says otherwise.
    pub time: Option<Duration>,
    pub first: u32,
    pub list: Option<PathBuf>,
    /// By default it goes by the name of the list.
    pub list_format: Option<ListFormat>,
}

pub struct Segments {
    /// Those of a file, but for its name.
    args: TranscodeArgs,
    options: SegmentArgs,
    names: NamePattern,
    container: Container,
    tracks: Vec<Track>,
    about: Metadata,
    frame_rate: Option<(u32, u32)>,
    /// The track whose key packets start a file.
    lead: TrackId,
    current: Box<Output>,
    name: PathBuf,
    /// Where everything starts, and where this file does.
    origin: Duration,
    start: Duration,
    /// The last time in it.
    last: Duration,
    done: Vec<(PathBuf, Duration, Duration)>,
    bytes: u64,
}

impl Segments {
    pub fn new(
        args: &TranscodeArgs,
        container: Container,
        tracks: Vec<Track>,
        trims: Vec<(TrackId, Trim)>,
        origin: Duration,
        about: Metadata,
        frame_rate: Option<(u32, u32)>,
    ) -> Result<Self, Failure> {
        let names = args.output.to_str().map(NamePattern::new).transpose()?;
        let names = names.filter(NamePattern::is_numbered).ok_or_else(|| {
            Failure::usage("the name of the segments needs a `%d` for their number: part%03d.mp4")
        })?;
        let options = args.segments.clone().unwrap_or_default();
        let name = names.path(options.first);
        let mut args = TranscodeArgs {
            output: name.clone(),
            segments: None,
            stats: Some(false),
            progress: None,
            size_limit: None,
            // They are through that already.
            bitstream: Vec::new(),
            ..args.clone()
        };
        let lead = tracks.iter().find(|track| track.codec.is_video()).or(tracks.first());
        let lead = lead.map_or(TrackId(0), |track| track.id);
        let current =
            Output::new(container, &args, tracks.clone(), trims, origin, about.clone(), frame_rate)?;
        // It is only the first that starts within a packet, and what goes for
        // times goes for that one.
        args.output_part = Default::default();
        Ok(Segments {
            args,
            options,
            names,
            container,
            tracks,
            about: Metadata { chapters: Vec::new(), ..about },
            frame_rate,
            lead,
            current: Box::new(current),
            name,
            origin,
            start: origin,
            last: origin,
            done: Vec::new(),
            bytes: 0,
        })
    }

    pub fn write(&mut self, packet: Packet, padding: Option<u32>) -> Result<(), Error> {
        let target = self.options.time.unwrap_or(Duration::from_secs(2));
        // Counted from the start of everything, so that long ones are made up
        // for by the next.
        let count = u32::try_from(self.done.len() + 1).unwrap_or(u32::MAX);
        let due = self.origin.saturating_add(target.saturating_mul(count));
        let is_key = packet.keyframe && packet.track == self.lead;
        if is_key && packet.pts + TOLERANCE >= due && packet.pts > self.start {
            self.go_on(packet.pts)?;
        }
        self.last = self.last.max(packet.pts);
        self.current.write(packet, padding)
    }

    /// End this file, and start the next one at `time`.
    fn go_on(&mut self, time: Duration) -> Result<(), Error> {
        let number = u32::try_from(self.done.len() + 1).unwrap_or(u32::MAX);
        let name = self.names.path(self.options.first.saturating_add(number));
        self.args.output.clone_from(&name);
        let next = Output::new(
            self.container,
            &self.args,
            self.tracks.clone(),
            Vec::new(),
            time,
            self.about.clone(),
            self.frame_rate,
        );
        let next = next.map_err(|failure| Error::Mux(failure.message))?;
        let old = std::mem::replace(&mut self.current, Box::new(next));
        self.bytes += old.finalize()?.1;
        let name = std::mem::replace(&mut self.name, name);
        self.done.push((name, self.start, time));
        self.start = time;
        Ok(())
    }

    /// What follows is for the file that is open.
    pub fn output(&mut self) -> &mut Output {
        &mut self.current
    }

    /// Returns the bytes of all files.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.bytes += self.current.finalize()?.1;
        self.done.push((self.name, self.start, self.last));
        if let Some(path) = &self.options.list {
            let format = self.options.list_format.unwrap_or_else(|| {
                let extension = path.extension().and_then(|extension| extension.to_str());
                extension.and_then(ListFormat::from_name).unwrap_or(ListFormat::Flat)
            });
            let text = list(&self.done, self.origin, format);
            std::fs::write(path, text)?;
        }
        Ok(self.bytes)
    }
}

/// The files by their names without a folder, as ffmpeg has them.
fn list(files: &[(PathBuf, Duration, Duration)], origin: Duration, format: ListFormat) -> String {
    let mut text = String::new();
    let length = |(_, start, end): &(PathBuf, Duration, Duration)| (*end - *start).as_secs_f64();
    match format {
        ListFormat::Concat => text.push_str("ffconcat version 1.0\n"),
        ListFormat::M3u8 => {
            let longest = files.iter().map(length).fold(0.0, f64::max).ceil();
            text = format!(
                "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-MEDIA-SEQUENCE:0\n#EXT-X-TARGETDURATION:{longest}\n"
            );
        }
        ListFormat::Flat | ListFormat::Csv => {}
    }
    for file in files {
        let (path, start, end) = file;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let time = |time: Duration| time.saturating_sub(origin).as_secs_f64();
        text += &match format {
            ListFormat::Flat => format!("{name}\n"),
            ListFormat::Csv => format!("{name},{:.6},{:.6}\n", time(*start), time(*end)),
            ListFormat::Concat => format!("file '{}'\n", name.replace('\'', "'\\''")),
            ListFormat::M3u8 => format!("#EXTINF:{:.6},\n{name}\n", length(file)),
        };
    }
    if format == ListFormat::M3u8 {
        text.push_str("#EXT-X-ENDLIST\n");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_listed_in_four_ways() {
        let seconds = Duration::from_secs;
        let files = [
            (PathBuf::from("out/it's0.ts"), seconds(1), seconds(3)),
            (PathBuf::from("out/it's1.ts"), seconds(3), seconds(8)),
        ];
        let of = |format| list(&files, seconds(1), format);
        assert_eq!(of(ListFormat::Flat), "it's0.ts\nit's1.ts\n");
        assert_eq!(
            of(ListFormat::Csv),
            "it's0.ts,0.000000,2.000000\nit's1.ts,2.000000,7.000000\n"
        );
        assert_eq!(
            of(ListFormat::Concat),
            "ffconcat version 1.0\nfile 'it'\\''s0.ts'\nfile 'it'\\''s1.ts'\n"
        );
        let playlist = of(ListFormat::M3u8);
        assert!(playlist.contains("#EXT-X-TARGETDURATION:5\n#EXTINF:2.000000,\nit's0.ts\n"));
        assert!(playlist.ends_with("#EXT-X-ENDLIST\n"));
    }
}
