//! Subtitles: the text files `.srt`, `.vtt` and `.ass`, and how containers store the same.
//!
//! A track is small, so it is read and written as a whole and never comes as packets.
//! [`crate::demux::Demuxer::subtitles`] gives those of a container, and
//! [`crate::mux::Muxer::add_subtitles`] takes them.
//!
//! [`SubtitleTrack::convert`] makes one format out of another. What the new one can't say is
//! left out, and never shown as signs that make no sense.

use std::time::Duration;

use bytes::Bytes;

use crate::media::tags::TrackInfo;
use crate::Error;

pub(crate) mod ass;
mod colours;
mod encoding;
pub(crate) mod mov_text;
mod srt;
pub mod text;
mod times;
pub(crate) mod vtt;

pub use text::{Look, Piece, Place, Text};

/// How the cues of a track are stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Format {
    /// SubRip. A cue is its lines, with a few tags as in HTML.
    Srt,
    /// Advanced SubStation Alpha, or the older SubStation Alpha. A cue has the fields of a
    /// `Dialogue:` line without the times, and the header is what stands before them.
    Ass,
    /// A cue has its name, its settings and its text, each on a new line. The header is
    /// what stands before the first one.
    WebVtt,
    /// 3GPP timed text, as in MP4 files. A cue is a sample, and the header is what the
    /// sample description says about fonts and colours.
    MovText,
    /// Pictures and other things that can only be copied, by the name that Matroska has for
    /// them, such as `S_HDMV/PGS`.
    Other(String),
}

impl Format {
    /// The name that ffmpeg has for it.
    pub fn name(&self) -> &str {
        match self {
            Format::Srt => "subrip",
            Format::Ass => "ass",
            Format::WebVtt => "webvtt",
            Format::MovText => "mov_text",
            Format::Other(id) => match &id[..] {
                "S_HDMV/PGS" => "hdmv_pgs_subtitle",
                "S_HDMV/TEXTST" => "hdmv_text_subtitle",
                "S_VOBSUB" => "dvd_subtitle",
                "S_DVBSUB" => "dvb_subtitle",
                "S_ARIBSUB" => "arib_caption",
                id => id,
            },
        }
    }

    /// The CodecID of what is only copied, and nothing for the others.
    pub(crate) fn name_in_matroska(&self) -> &str {
        match self {
            Format::Other(id) => id,
            _ => "",
        }
    }

    /// Whether this can be turned into the other formats that are text.
    pub fn is_text(&self) -> bool {
        !matches!(self, Format::Other(_))
    }

    /// The format of a text file, from what stands at its start.
    pub fn sniff(start: &[u8]) -> Option<Format> {
        let start = encoding::decode(&start[..start.len().min(4096)]);
        let mut lines = start.lines().map(str::trim).filter(|line| !line.is_empty());
        let first = lines.next()?.trim_start_matches('\u{feff}');
        let is_section = |name: &str| first.eq_ignore_ascii_case(name);
        if first.strip_prefix("WEBVTT").is_some_and(|rest| !rest.starts_with(char::is_alphanumeric)) {
            Some(Format::WebVtt)
        } else if is_section("[Script Info]") {
            Some(Format::Ass)
        } else {
            let is_cue = |line: &str| times::read_range(line).is_some();
            let is_srt = is_cue(first) || first.parse::<u64>().is_ok() && lines.next().is_some_and(is_cue);
            is_srt.then_some(Format::Srt)
        }
    }
}

/// Something that is shown for a while.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cue {
    pub start: Duration,
    /// `None` if it stays until the next one.
    pub duration: Option<Duration>,
    pub data: Bytes,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtitleTrack {
    /// No other track of the file has it, whether subtitles or not.
    pub id: u32,
    pub format: Format,
    pub header: Bytes,
    pub info: TrackInfo,
    /// In the order of their starts.
    pub cues: Vec<Cue>,
}

/// Text that is stored in a container, where it should be UTF-8 already.
pub(crate) fn plain_text(data: Bytes) -> Bytes {
    match std::str::from_utf8(&data) {
        Ok(text) if !text.contains(['\r', '\0']) => data,
        _ => encoding::decode(&data).into(),
    }
}

/// How long the last cue stays if nothing says so.
const LAST: Duration = Duration::from_secs(5);

/// The lines of a cue, each with a line end, but for the empty ones: in a file those would
/// end the cue.
fn push_lines(words: &str, out: &mut String) {
    for line in words.lines().filter(|line| !line.trim().is_empty()) {
        out.push_str(line);
        out.push('\n');
    }
}

impl SubtitleTrack {
    /// Reads a text file, whichever way its letters are stored.
    pub fn read(format: Format, file: &[u8]) -> Result<Self, Error> {
        // WebVTT says that a zero is a letter that can't be shown. So a time with one in it
        // is none.
        let zero = if format == Format::WebVtt { "\u{fffd}" } else { "" };
        let text = encoding::decode_with(file, zero);
        let (header, cues) = match format {
            Format::Srt => (String::new(), srt::read(&text)),
            Format::Ass => ass::read(&text).map(|(header, cues)| (header, Some(cues))).unwrap_or_default(),
            Format::WebVtt => vtt::read(&text).map(|(header, cues)| (header, Some(cues))).unwrap_or_default(),
            _ => return Err(Error::Spec(format!("there are no {} files", format.name()))),
        };
        let cues = cues.ok_or_else(|| {
            Error::Demux(format!("this is no {} file: it has no times", format.name()))
        })?;
        Ok(SubtitleTrack { id: 0, format, header: header.into(), info: TrackInfo::default(), cues })
    }

    /// The text file that has this track, in UTF-8. [`SubtitleTrack::convert`] it first if
    /// it is MP4's kind of text.
    pub fn write(&self) -> Result<String, Error> {
        let header = String::from_utf8_lossy(&self.header);
        let ends = self.ends();
        Ok(match self.format {
            Format::Srt => srt::write(&self.cues, &ends),
            Format::Ass => ass::write(&header, &self.cues, &ends),
            Format::WebVtt => vtt::write(&header, &self.cues, &ends),
            _ => return Err(Error::Spec(format!("there are no {} files", self.format.name()))),
        })
    }

    /// When each cue ends. One that doesn't say so ends when the next one starts.
    pub fn ends(&self) -> Vec<Duration> {
        let mut ends = vec![Duration::ZERO; self.cues.len()];
        // The start of the next cue that starts later, not together with this one.
        let mut next: Option<Duration> = None;
        let mut last = None;
        for (cue, end) in self.cues.iter().zip(&mut ends).rev() {
            if last.is_some_and(|last| last > cue.start) {
                next = last;
            }
            last = Some(cue.start);
            *end = match (cue.duration, next) {
                (Some(duration), _) => cue.start.saturating_add(duration),
                (None, Some(next)) => next,
                (None, None) => cue.start.saturating_add(LAST),
            };
        }
        ends
    }

    /// What each cue shows. Pictures show no text.
    pub fn texts(&self) -> Vec<Text> {
        let header = || String::from_utf8_lossy(&self.header);
        let words = |data| String::from_utf8_lossy(data);
        let cues = self.cues.iter().map(|cue| &cue.data[..]);
        match self.format {
            Format::Srt => cues.map(|data| srt::text(&words(data))).collect(),
            Format::WebVtt => cues.map(|data| vtt::text(&words(data))).collect(),
            Format::Ass => {
                let styles = ass::Styles::read(&header());
                cues.map(|data| ass::text(&styles, &words(data))).collect()
            }
            Format::MovText => {
                let usual = mov_text::Usual::read(&self.header);
                cues.map(|data| mov_text::text(&usual, data)).collect()
            }
            Format::Other(_) => cues.map(|_| Text::default()).collect(),
        }
    }

    /// The same in another format. Cues with nothing to read in them are left out.
    pub fn convert(&self, format: &Format) -> Result<Self, Error> {
        if self.format == *format {
            return Ok(self.clone());
        }
        if !self.format.is_text() || !format.is_text() {
            let (from, to) = (self.format.name(), format.name());
            return Err(Error::Spec(format!("{from} subtitles can't be turned into {to}")));
        }
        let usual = mov_text::Usual::read(&[]);
        let mut cues = Vec::with_capacity(self.cues.len());
        for (cue, text) in self.cues.iter().zip(self.texts()) {
            if text.is_blank() {
                continue;
            }
            let data = match format {
                Format::Srt => srt::data(&text.without_blank_lines()).into(),
                Format::WebVtt => vtt::data(&text.without_blank_lines()).into(),
                Format::Ass => ass::data(cues.len(), &text).into(),
                _ => mov_text::data(&usual, &text),
            };
            cues.push(Cue { data, ..cue.clone() });
        }
        let header = match format {
            Format::Ass => ass::plain_header().into(),
            Format::MovText => mov_text::plain_header(),
            _ => Bytes::new(),
        };
        let (id, info) = (self.id, self.info.clone());
        Ok(SubtitleTrack { id, format: format.clone(), header, info, cues })
    }

    /// Everything comes this much later.
    pub fn delay(&mut self, by: Duration) {
        for cue in &mut self.cues {
            cue.start = cue.start.saturating_add(by);
        }
    }

    /// Only what is shown between two times, counted from the first of them. A cue that is
    /// on the screen at one of them is shortened.
    pub fn cut(&mut self, from: Duration, to: Option<Duration>) {
        let ends = self.ends();
        let is_vtt = self.format == Format::WebVtt;
        let mut cues = Vec::new();
        for (cue, end) in self.cues.drain(..).zip(ends) {
            if to.is_some_and(|to| cue.start >= to) || cue.start < from && end <= from {
                continue;
            }
            let start = cue.start.max(from);
            let is_over = to.is_some_and(|to| end > to);
            let duration = match (cue.duration, to) {
                (_, Some(to)) if is_over => Some(to - start),
                (Some(_), _) => Some(end - start),
                (None, _) => None,
            };
            let missing = start - cue.start;
            let data = match std::str::from_utf8(&cue.data) {
                Ok(data) if is_vtt && !missing.is_zero() => {
                    vtt::move_times(data, |time| time.saturating_sub(missing)).into()
                }
                _ => cue.data,
            };
            cues.push(Cue { start: start - from, duration, data });
        }
        self.cues = cues;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: &str = "1\n00:00:01,000 --> 00:00:03,000\n{\\an8}<b>One</b> &lt; <i>two</i>\n\
                       <font color=\"#ff0000\">C:\\New</font>\n\n\
                       2\n00:00:02,000 --> 00:00:04,000\n{x} a > b\n\n";

    fn ms(time: u64) -> Duration {
        Duration::from_millis(time)
    }

    #[test]
    fn every_format_can_become_every_other() {
        let formats = [Format::Srt, Format::Ass, Format::WebVtt, Format::MovText];
        let track = SubtitleTrack::read(Format::Srt, SRT.as_bytes()).unwrap();
        assert_eq!(track.write().unwrap(), SRT);
        for first in &formats {
            let one = track.convert(first).unwrap();
            assert_eq!(one.format, *first);
            for second in &formats {
                let two = one.convert(second).unwrap();
                let back = two.convert(&Format::Srt).unwrap().write().unwrap();
                // MP4 has nothing to say where a cue stands.
                let has_place = ![first, second].contains(&&Format::MovText);
                let srt = if has_place { SRT.to_string() } else { SRT.replace("{\\an8}", "") };
                assert_eq!(back, srt, "{first:?} {second:?}");
            }
        }
    }

    #[test]
    fn files_are_known_by_their_start() {
        for (start, format) in [
            (&b"\xef\xbb\xbfWEBVTT\n"[..], Some(Format::WebVtt)),
            (b"WEBVTT - x", Some(Format::WebVtt)),
            (b"WEBVTTX", None),
            (b"\r\n[script info]\r\n", Some(Format::Ass)),
            (b"\n1\n00:00:01,000 --> 00:00:02,000\n", Some(Format::Srt)),
            (b"00:00:01,000 --> 00:00:02,000\n", Some(Format::Srt)),
            (b"1\nand 2", None),
            (b"\xff\xfe1\0\n\x000\x000\0:\x000\x001\0-\0>\x000\0:\x000\x002\0", Some(Format::Srt)),
            (b"", None),
            (b"\0\0\0\x18ftypisom", None),
        ] {
            assert_eq!(Format::sniff(start), format, "{start:?}");
        }
    }

    #[test]
    fn what_is_no_subtitle_file_is_an_error() {
        for format in [Format::Srt, Format::Ass, Format::WebVtt, Format::MovText] {
            assert!(SubtitleTrack::read(format, b"Only a letter.").is_err());
        }
        let mut track = SubtitleTrack::read(Format::Srt, b"").unwrap();
        assert_eq!(track.write().unwrap(), "");
        track.format = Format::Other("S_HDMV/PGS".to_string());
        assert!(track.write().is_err() && track.convert(&Format::Srt).is_err());
        assert_eq!(track.convert(&track.format).unwrap(), track);
    }

    fn track(cues: &[(u64, Option<u64>)]) -> SubtitleTrack {
        let cue = |&(start, duration): &(u64, Option<u64>)| Cue {
            start: ms(start),
            duration: duration.map(ms),
            data: Bytes::from_static(b"\n\n<00:00:01.500>a"),
        };
        SubtitleTrack {
            id: 1,
            format: Format::WebVtt,
            header: Bytes::new(),
            info: TrackInfo::default(),
            cues: cues.iter().map(cue).collect(),
        }
    }

    #[test]
    fn a_cue_without_an_end_stays_until_the_next() {
        let track = track(&[(1000, None), (1000, Some(200)), (3000, None), (4000, None)]);
        assert_eq!(track.ends(), [ms(3000), ms(1200), ms(4000), ms(9000)]);
    }

    #[test]
    fn a_cut_shortens_what_is_on_the_screen() {
        let all = [(1000, Some(500)), (2000, Some(4000)), (3000, None), (6000, Some(9000)), (20_000, Some(1))];
        let mut cut = track(&all);
        cut.cut(ms(4000), Some(ms(10_000)));
        let times: Vec<_> = cut.cues.iter().map(|cue| (cue.start, cue.duration)).collect();
        assert_eq!(times, [
            (ms(0), Some(ms(2000))),
            (ms(0), None),
            (ms(2000), Some(ms(4000))),
        ]);
        // The words in it still light up when they did.
        assert_eq!(&cut.cues[0].data[..], b"\n\n<00:00:00.000>a");
        assert_eq!(&cut.cues[1].data[..], b"\n\n<00:00:00.500>a");
        assert_eq!(&cut.cues[2].data[..], b"\n\n<00:00:01.500>a");
        let mut same = track(&all);
        same.cut(ms(0), None);
        assert_eq!(same, track(&all));
        same.delay(ms(10));
        assert_eq!(same.cues[0].start, ms(1010));
    }
}
