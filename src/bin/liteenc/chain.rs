//! Several files played one after the other, or one file several times:
//! `-f concat` and `-stream_loop`.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::demux::{Audible, Demuxer, PacketInfo, SkippedTrack, Source};
use lite_encoder::media::{Codec, Metadata, Packet, Track, TrackId, TrackKind};
use lite_encoder::probe::Container;
use lite_encoder::subtitle::SubtitleTrack;
use lite_encoder::Error;

use crate::args::InputArgs;
use crate::cut::{length, play_time};
use crate::images;
use crate::run::{input_container, open_demuxer, read_input, resolve_input_frame_rate, Failure};

/// A file of the chain.
#[derive(Debug, Clone)]
pub struct Link {
    args: InputArgs,
    /// `None` for one that is opened when it is its turn: a list can have more
    /// files than a program can have open.
    source: Option<Source>,
    container: Container,
    frame_rate: (u32, u32),
    /// What the first and last thing in it is, in its own time.
    extent: Range<Duration>,
    /// How long it is played.
    length: Duration,
    /// Whether that is what a list says.
    is_stated: bool,
}

impl Link {
    pub fn new(
        args: InputArgs,
        source: Source,
        container: Container,
        frame_rate: (u32, u32),
    ) -> Result<Self, Failure> {
        let mut link = Link {
            args,
            source: Some(source),
            container,
            frame_rate,
            extent: Duration::ZERO..Duration::ZERO,
            length: Duration::ZERO,
            is_stated: false,
        };
        link.extent = play_time(&mut *link.open()?)?;
        link.length = link.extent.end - link.extent.start;
        Ok(link)
    }

    fn of_file(path: PathBuf) -> Result<Self, Failure> {
        let args = InputArgs { path, ..Default::default() };
        let source = read_input(&args)?;
        let container = input_container(&source, &args.path, None)?;
        let rate = resolve_input_frame_rate(container, &source, None)?;
        Ok(Link { source: None, ..Link::new(args, source, container, rate)? })
    }

    fn open(&self) -> Result<Box<dyn Demuxer>, Failure> {
        if self.container == Container::Image {
            return Ok(Box::new(images::open(&self.args, None)?));
        }
        let opened;
        let source = match &self.source {
            Some(source) => source,
            None => {
                opened = read_input(&self.args)?;
                &opened
            }
        };
        open_demuxer(self.container, &self.args, source, self.frame_rate)
    }
}

/// Everything there is to play, `rounds` times.
#[derive(Debug, Clone)]
pub struct Chain {
    links: Vec<Link>,
    rounds: u64,
}

impl Chain {
    pub fn new(link: Link) -> Self {
        Chain { links: vec![link], rounds: 1 }
    }

    /// `-stream_loop`. Without an end, [`Self::until`] says how often.
    pub fn repeat(&mut self, repeats: i32) {
        self.rounds = 1 + u64::try_from(repeats).unwrap_or(0);
    }

    /// ffmpeg's `concat:one.ts|two.ts`.
    pub fn from_names(names: &str) -> Result<Self, Failure> {
        let links: Result<Vec<Link>, Failure> =
            names.split('|').map(|name| Link::of_file(PathBuf::from(name))).collect();
        Ok(Chain { links: links?, rounds: 1 })
    }

    /// The files that a list names, as ffmpeg's `concat` format has it.
    pub fn from_list(path: &Path, text: &str) -> Result<Self, Failure> {
        let wrong = |line: usize, what: &str| {
            Failure::usage(format!("'{}', line {}: {what}", path.display(), line + 1))
        };
        let mut links: Vec<Link> = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim_start_matches('\u{feff}').trim();
            let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            match word {
                "" | "ffconcat" => {}
                _ if word.starts_with('#') => {}
                "file" => {
                    let name = unquoted(rest.trim()).ok_or_else(|| wrong(number, "an open quote"))?;
                    let name = name.strip_prefix("file:").unwrap_or(&name);
                    // Names are from where the list is.
                    links.push(Link::of_file(path.parent().unwrap_or(Path::new("")).join(name))?);
                }
                "duration" => {
                    let time = crate::args::read_time(rest.trim())
                        .ok_or_else(|| wrong(number, "`duration` needs a time"))?;
                    let link = links
                        .last_mut()
                        .ok_or_else(|| wrong(number, "`duration` goes behind a `file`"))?;
                    (link.length, link.is_stated) = (time, true);
                }
                _ => return Err(wrong(number, &format!("there is no `{word}` here, only file and duration"))),
            }
        }
        if links.is_empty() {
            return Err(Failure::usage(format!("'{}' lists no files", path.display())));
        }
        Ok(Chain { links, rounds: 1 })
    }

    pub fn container(&self) -> Container {
        self.links[0].container
    }

    /// Where it ends, if a list says so for the last file.
    pub fn stated_end(&self) -> Option<Duration> {
        self.links.last().filter(|link| link.is_stated).map(|_| self.end())
    }

    fn end(&self) -> Duration {
        let rounds = u32::try_from(self.rounds).unwrap_or(u32::MAX);
        self.links[0].extent.start.saturating_add(self.round().saturating_mul(rounds))
    }

    /// The subtitles number `n` of all files, one behind the other as the packets are.
    fn subtitles(&self, n: usize) -> Result<SubtitleTrack, Error> {
        // Nobody reads that many, and without an end they would need all of the memory.
        const MOST: usize = 4_000_000;
        let failed = |failure: Failure| Error::Demux(failure.message);
        let mut parts = Vec::with_capacity(self.links.len());
        for (place, link) in self.links.iter().enumerate() {
            let mut demuxer = link.open().map_err(failed)?;
            let id = demuxer.subtitle_tracks().get(n).map(|track| track.id);
            // A file without them has nothing to show.
            let track = id.map(|id| demuxer.read_subtitles(id)).transpose()?;
            if let (0, None) = (place, &track) {
                return Err(Error::Demux(format!("there are no subtitles number {n}")));
            }
            parts.push(track);
        }
        let mut all = parts[0].clone().map(|track| SubtitleTrack { cues: Vec::new(), ..track });
        let all = all.as_mut().expect("the first file has them");
        let mut shift = Duration::ZERO;
        for (place, (link, part)) in (0..self.rounds).flat_map(|_| self.links.iter().zip(&parts)).enumerate() {
            let is_first = place == 0;
            let start = if is_first { Duration::ZERO } else { link.extent.start };
            let end = link.extent.start + link.length;
            if let Some(part) = part {
                let mut part = part.convert(&all.format)?;
                part.cut(start, Some(end));
                part.delay(shift);
                all.cues.append(&mut part.cues);
            }
            if all.cues.len() > MOST {
                return Err(Error::Demux("there are too many subtitles".into()));
            }
            shift += end - start;
        }
        Ok(all.clone())
    }

    /// How long one round of it is.
    fn round(&self) -> Duration {
        self.links.iter().map(|link| link.length).sum()
    }

    /// Play it as often as it takes to get to `end`.
    pub fn until(&mut self, end: Duration) {
        let round = self.round().max(Duration::from_millis(1));
        self.rounds = (end.as_nanos() / round.as_nanos()) as u64 + 1;
    }

    pub fn demuxer(&self) -> Result<Box<dyn Demuxer>, Failure> {
        let first = self.links[0].open()?;
        Ok(Box::new(ChainDemuxer {
            tracks: first.tracks().to_vec(),
            skipped: first.skipped().to_vec(),
            subtitles: first.subtitle_tracks().to_vec(),
            audible: first.tracks().iter().map(|track| first.audible(track.id)).collect(),
            current: Current::first(first),
            chain: self.clone(),
            place: 0,
            shift: Duration::ZERO,
            end: self.end(),
            damage: None,
        }))
    }
}

/// `'a file'` and `a\ file`, as a shell has them.
fn unquoted(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut is_quoted = false;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\'' => is_quoted = !is_quoted,
            '\\' if !is_quoted => out.extend(chars.next()),
            c => out.push(c),
        }
    }
    (!is_quoted).then_some(out)
}

struct ChainDemuxer {
    /// Those of the first file. The others have to be like them.
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    subtitles: Vec<SubtitleTrack>,
    audible: Vec<Audible>,
    current: Current,
    chain: Chain,
    /// How many files are behind.
    place: u64,
    /// How long those were.
    shift: Duration,
    /// Where all of it ends.
    end: Duration,
    /// The first that is wrong with any of the files, and with which.
    damage: Option<String>,
}

/// The file that is being read.
struct Current {
    demuxer: Box<dyn Demuxer>,
    tracks: Vec<Track>,
    /// Parameter sets that stand in front of a track's next packet.
    sets: Vec<Option<Vec<u8>>>,
}

impl Current {
    fn first(demuxer: Box<dyn Demuxer>) -> Self {
        let tracks = demuxer.tracks().to_vec();
        Current { sets: vec![None; tracks.len()], tracks, demuxer }
    }

    /// The same for a file that isn't the first. `like` are the tracks of the
    /// one before it.
    fn later(demuxer: Box<dyn Demuxer>, link: &Link, like: &[Track]) -> Result<Self, Error> {
        let name = link.args.path.display();
        let other = |what: String| {
            Error::Demux(format!("'{name}' does not go behind the file before it: {what}"))
        };
        let mut tracks = Vec::with_capacity(like.len());
        let mut sets = Vec::with_capacity(like.len());
        for (n, wanted) in like.iter().enumerate() {
            let is_video = wanted.codec.is_video();
            let of_kind = |track: &&Track| track.codec.is_video() == is_video;
            let place = like[..n].iter().filter(of_kind).count();
            let kind = if is_video { "video" } else { "audio" };
            let track = demuxer.tracks().iter().filter(of_kind).nth(place);
            let track = track.ok_or_else(|| other(format!("it has no {kind} track {place}")))?;
            if track.codec != wanted.codec {
                let (is, was) = (track.codec.name(), wanted.codec.name());
                return Err(other(format!("its {kind} is {is}, not {was}")));
            }
            let sound = |track: &Track| match track.kind {
                TrackKind::Audio { sample_rate, channels } => Some((sample_rate, channels)),
                TrackKind::Video { .. } => None,
            };
            if let (Some((rate, channels)), Some(first)) = (sound(track), sound(wanted)) {
                if (rate, channels) != first {
                    return Err(other(format!(
                        "its sound has {rate} Hz and {channels} channels, not {} Hz and {}",
                        first.0, first.1
                    )));
                }
            }
            sets.push(parameter_sets(track, wanted).map_err(|_| {
                other("its pictures are stored in another way".into())
            })?);
            tracks.push(track.clone());
        }
        Ok(Current { demuxer, tracks, sets })
    }
}

/// What has to stand in front of the first packet of `track` where the track
/// so far was `before`: a decoder has the parameter sets of that one.
fn parameter_sets(track: &Track, before: &Track) -> Result<Option<Vec<u8>>, Error> {
    if track.extra_data == before.extra_data || track.codec != Codec::H264 {
        return Ok(None);
    }
    let [ours, theirs] = [track, before].map(|track| avcc::is_avcc_record(&track.extra_data));
    if ours != theirs {
        return Err(Error::Demux("one with sizes, one with start codes".into()));
    }
    if !ours {
        return Ok(None);
    }
    if [track, before].iter().any(|track| !matches!(avcc::nal_length_size(&track.extra_data), Ok(4))) {
        return Err(Error::Demux("sizes of another length".into()));
    }
    let mut sets = Vec::new();
    for set in annexb::nal_units(&avcc::annexb_parameter_sets(&track.extra_data)?) {
        sets.extend((set.len() as u32).to_be_bytes());
        sets.extend(set);
    }
    Ok(Some(sets))
}

impl Demuxer for ChainDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let count = self.chain.links.len() as u64;
        loop {
            let link = &self.chain.links[(self.place % count) as usize];
            let is_last = self.place + 1 == count * self.chain.rounds;
            // Where it starts goes to where the one before it ends.
            let start = if self.place == 0 { Duration::ZERO } else { link.extent.start };
            let end = link.extent.start + link.length;
            let shift = self.shift;
            let Current { demuxer, tracks, sets } = &mut self.current;
            let place = |id: TrackId| tracks.iter().position(|track| track.id == id);
            let mut is_read = false;
            let packet = demuxer.read_packet_if(&mut |info| {
                let Some(n) = place(info.track) else {
                    return false;
                };
                let pts = (info.pts + shift).saturating_sub(start);
                is_read = wants(&PacketInfo { track: self.tracks[n].id, pts, ..*info });
                is_read
            })?;
            if let (None, Some(damage)) = (&self.damage, demuxer.damage()) {
                self.damage = Some(format!("in '{}': {damage}", link.args.path.display()));
            }
            let Some(mut packet) = packet else {
                if is_last {
                    return Ok(None);
                }
                self.shift += if self.place == 0 { end } else { link.length };
                self.place += 1;
                let next = &self.chain.links[(self.place % count) as usize];
                let demuxer = next.open().map_err(|failure| Error::Demux(failure.message))?;
                self.current = Current::later(demuxer, next, &self.current.tracks)?;
                continue;
            };
            let Some(n) = place(packet.track) else {
                continue;
            };
            // What a decoder only warms up with, and what is cut off at the
            // end, would be heard in the middle.
            let is_before = packet.pts < start && !tracks[n].codec.is_video();
            if is_before && packet.pts + length(&tracks[n], &packet) <= start
                || packet.pts >= end && !is_last
            {
                continue;
            }
            packet.track = self.tracks[n].id;
            packet.pts = (packet.pts + shift).saturating_sub(start);
            if let (Some(sets), true) = (sets[n].take(), is_read) {
                packet.data = [&sets[..], &packet.data].concat().into();
            }
            return Ok(Some(packet));
        }
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        &self.subtitles
    }

    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        let place = self.subtitles.iter().position(|track| track.id == id);
        let place = place
            .ok_or_else(|| Error::Demux(format!("there are no subtitles with the number {id}")))?;
        self.chain.subtitles(place)
    }

    /// Of a list only the tracks: the title and the chapters of its first file
    /// don't stand for the others.
    fn metadata(&mut self) -> Result<Metadata, Error> {
        let about = self.current.demuxer.metadata()?;
        let is_list = self.chain.links.iter().any(|link| link.source.is_none());
        Ok(if is_list { Metadata { tracks: about.tracks, ..Metadata::default() } } else { about })
    }

    fn damage(&self) -> Option<&str> {
        self.damage.as_deref()
    }

    fn audible(&self, track: TrackId) -> Audible {
        let place = self.tracks.iter().position(|own| own.id == track);
        let first = place.map_or(Audible::ALL, |n| self.audible[n]);
        Audible { from: first.from, to: first.to.map(|_| self.end) }
    }
}
