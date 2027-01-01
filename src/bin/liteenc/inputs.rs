//! The input files of a job: one, or several whose streams are played together.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use lite_encoder::demux::{
    Audible, Demuxer, PacketInfo, Pipe, SkippedKind, SkippedTrack, Source,
};
use lite_encoder::media::{Metadata, Packet, Track, TrackId, TrackInfo, TrackKind};
use lite_encoder::probe::Container;
use lite_encoder::subtitle::SubtitleTrack;
use lite_encoder::Error;

use crate::args::{scaled, InputArgs, Part, TranscodeArgs, STDIN};
use crate::chain::{Chain, Link};
use crate::changed::{ChangedDemuxer, Turn};
use crate::cut::{extent, reach, Joined};
use crate::filters;
use crate::graph::{self, Graph};
use crate::images;
use crate::maps::{self, Kind};
use crate::run::{
    cannot_read, input_container, open_demuxer, open_input, output_container,
    resolve_input_frame_rate, Failure, Opened,
};
use crate::say::caution;
use crate::sources::Made;

/// The files, which can be read again and again.
pub struct Inputs<'a> {
    files: Vec<File<'a>>,
    /// With several files, or with filters that need more than one row of
    /// pictures.
    joined: Option<Joined>,
    /// Those filters, whose outputs are tracks like those of the files.
    graph: Option<Graph>,
}

struct File<'a> {
    args: &'a InputArgs,
    source: Source,
    /// Where `source` is only the start of something longer.
    is_start: bool,
    /// What the rest comes from, if it is read.
    pipe: Option<Pipe>,
    container: Container,
    /// Pictures, and the seconds they take, where the file doesn't say.
    frame_rate: (u32, u32),
    /// How many picture files are read at most.
    pictures: Option<u64>,
    /// How much later everything is among the other files than in this one.
    shift: Duration,
    /// The streams that can be read, then `subtitles`, and then the others.
    kinds: Vec<Kind>,
    readable: usize,
    /// Without what they show.
    subtitles: Vec<SubtitleTrack>,
    /// What it says about itself.
    about: Metadata,
    /// Whether somebody has heard of the damage in it.
    is_damage_told: Arc<AtomicBool>,
    /// For an input that is played more than once, or is a list of files.
    chain: Option<Chain>,
    /// For what isn't read at all.
    made: Option<Made>,
    /// Whether that is still without an end.
    is_endless: bool,
}

impl<'a> Inputs<'a> {
    /// The files, and what reads them for the first time.
    pub fn open(args: &'a TranscodeArgs) -> Result<(Self, Box<dyn Demuxer>), Failure> {
        let has_graph = graph::is_needed(args);
        let whole = has_graph.then(|| graph::unbounded(args));
        let mut files = Vec::with_capacity(args.inputs.len());
        for input in &args.inputs {
            files.push(File::open(input, whole.as_ref().unwrap_or(args))?);
        }
        let mut inputs = Inputs { files, joined: None, graph: None };
        let demuxer = match &mut inputs.files[..] {
            [] => Box::new(Nothing),
            [file] if !has_graph => {
                if file.is_endless() {
                    return Err(endless(file.args));
                }
                let mut demuxer = file.demuxer()?;
                file.note_streams(&mut *demuxer);
                demuxer
            }
            _ => {
                inputs.join(args)?;
                inputs.demuxer()?
            }
        };
        Ok((inputs, demuxer))
    }

    /// Find out how the times of the files go together.
    fn join(&mut self, args: &TranscodeArgs) -> Result<(), Failure> {
        // Where the wanted part of each file starts in it, and where it ends
        // in the output.
        let mut starts = Vec::with_capacity(self.files.len());
        let mut last = Duration::ZERO;
        for file in &mut self.files {
            let mut demuxer = file.demuxer()?;
            file.note_streams(&mut *demuxer);
            let part = file.args.part.range();
            if file.is_endless() {
                starts.push(part.start);
                continue;
            }
            let extent = extent(&mut *demuxer)?;
            let start = extent.start.saturating_add(part.start);
            if start > extent.end {
                return Err(Failure::usage(format!(
                    "nothing is left of '{}': it ends at about {:.3} s, before the start at \
                     {:.3} s",
                    file.args.path.display(),
                    (extent.end - extent.start).as_secs_f64(),
                    part.start.as_secs_f64()
                )));
            }
            let end = extent.end.min(extent.start.saturating_add(part.end));
            let length = end.saturating_sub(start).saturating_add(file.args.later);
            last = last.max(length.saturating_sub(file.args.earlier));
            starts.push(start);
        }
        // Everything moves back so far that no time is before 0.
        let zero = starts.iter().zip(&self.files).map(|(start, file)| {
            start.saturating_add(file.args.earlier).saturating_sub(file.args.later)
        });
        let zero = zero.max().unwrap_or_default();
        let mut parts = Vec::with_capacity(self.files.len());
        for (file, start) in self.files.iter_mut().zip(starts) {
            let &InputArgs { part, later, earlier, .. } = file.args;
            let place = zero.saturating_add(later).saturating_sub(earlier);
            file.shift = place.saturating_sub(start);
            let part = part.range();
            // A file that isn't cut may have pictures in front that aren't
            // shown.
            let from = if part.start.is_zero() { Duration::ZERO } else { place };
            parts.push(from..place.saturating_add(part.end.saturating_sub(part.start)));
            // The graph knows how much of it is needed.
            if file.is_endless() && !graph::is_needed(args) {
                if !args.shortest || last.is_zero() {
                    return Err(endless(file.args));
                }
                let behind = last.saturating_add(earlier).saturating_add(part.start);
                match (&mut file.chain, &mut file.made) {
                    (Some(chain), _) => {
                        chain.until(behind);
                        file.is_endless = false;
                    }
                    (None, Some(made)) => {
                        made.until(behind);
                        file.is_endless = false;
                    }
                    (None, None) => file.pictures = Some(images::until(behind, file.args)),
                }
            }
        }
        self.joined = Some(Joined { start: zero, parts });
        Ok(())
    }

    /// Read them from the start. What a graph makes has the right times then, but
    /// is empty.
    pub fn demuxer(&self) -> Result<Box<dyn Demuxer>, Failure> {
        let files = self.files_demuxer()?;
        match &self.graph {
            Some(graph) => graph.demuxer(self, files, false),
            None => Ok(files),
        }
    }

    /// The same for the last time, with all that a graph makes.
    pub fn last_demuxer(&self) -> Result<Option<Box<dyn Demuxer>>, Failure> {
        let Some(graph) = &self.graph else {
            return Ok(None);
        };
        graph.demuxer(self, self.files_demuxer()?, true).map(Some)
    }

    fn files_demuxer(&self) -> Result<Box<dyn Demuxer>, Failure> {
        if let ([file], None) = (&self.files[..], &self.joined) {
            return file.demuxer();
        }
        let mut lanes = Vec::with_capacity(self.files.len());
        for file in &self.files {
            let demuxer = file.demuxer()?;
            lanes.push(match file.is_endless() {
                true => (Box::new(Unread(demuxer)) as Box<dyn Demuxer>, file.shift),
                false => (demuxer, file.shift),
            });
        }
        Ok(Box::new(JoinDemuxer::new(lanes)))
    }

    /// Put filters between the files and everything else.
    pub fn set_graph(&mut self, graph: Graph) {
        self.graph = Some(graph);
    }

    /// Refuse a graph that has no end, going by the tracks of the output.
    pub fn check_end(&self, tracks: &[Track]) -> Result<(), Failure> {
        let has_others = tracks.iter().any(|track| graph::maker(track.id).is_none());
        self.graph.as_ref().map_or(Ok(()), |graph| graph.check_end(has_others))
    }

    /// Why reading failed, if that was in a filter.
    pub fn failure(&self) -> Option<Failure> {
        self.graph.as_ref()?.failure()
    }

    /// Read one of the files, with its own times.
    pub fn open_alone(&self, file: usize) -> Result<Box<dyn Demuxer>, Failure> {
        self.files[file].demuxer()
    }

    /// Whether what reads them is nothing but the demuxer of the only file.
    pub fn is_lone(&self) -> bool {
        self.files.len() == 1 && self.joined.is_none() && self.graph.is_none()
    }

    pub fn args_of(&self, file: usize) -> &InputArgs {
        self.files[file].args
    }

    /// Whether a file goes on for ever.
    pub fn is_endless(&self, file: usize) -> bool {
        self.files[file].is_endless()
    }

    /// The file that a track is from that can be read, and its number there.
    pub fn place_of(&self, track: usize) -> (usize, usize) {
        let file = self.file_of(track);
        let before: usize = self.files[..file].iter().map(|file| file.readable).sum();
        (file, track - before)
    }

    /// Whether the demuxers so far give only the start of a pipe.
    pub fn is_going_on(&self) -> bool {
        self.files.iter().any(|file| file.pipe.is_some())
    }

    /// If they do, read the pipe from the start to its end, however far that
    /// is. This works once.
    pub fn go_on(&self) -> Result<Option<Box<dyn Demuxer>>, Failure> {
        let [file] = &self.files[..] else {
            return Ok(None);
        };
        let Some(pipe) = &file.pipe else {
            return Ok(None);
        };
        let demuxer = open_demuxer(file.container, file.args, &pipe.go_on(), file.frame_rate)?;
        pipe.forget();
        Ok(Some(file.telling(demuxer, false)))
    }

    /// What the streams of each file are.
    pub fn kinds(&self) -> Vec<&[Kind]> {
        self.files.iter().map(|file| &file.kinds[..]).collect()
    }

    /// The subtitles of a file, without what they show.
    pub fn subtitles(&self, file: usize) -> &[SubtitleTrack] {
        &self.files[file].subtitles
    }

    /// How many streams of a file can be read. Behind them come its subtitles.
    pub fn tracks_of(&self, file: usize) -> usize {
        self.files[file].readable
    }

    /// What a file says about its stream `number`.
    pub fn stream_info(&self, file: usize, number: usize) -> Option<&TrackInfo> {
        let File { readable, subtitles, about, .. } = &self.files[file];
        match number.checked_sub(*readable) {
            Some(n) if n < subtitles.len() => Some(&subtitles[n].info),
            Some(_) => about.tracks.get(number - subtitles.len()),
            None => about.tracks.get(number),
        }
    }

    /// The number of stream `number` of a file when those of all files are
    /// counted: first all that can be read, then the others. Subtitles are not
    /// among them.
    pub fn number(&self, file: usize, number: usize) -> usize {
        let (before, from) = self.files.split_at(file);
        let readable = |files: &[File]| files.iter().map(|file| file.readable).sum::<usize>();
        if number < from[0].readable {
            return readable(before) + number;
        }
        let first = |file: &File| file.readable + file.subtitles.len();
        let others = before.iter().map(|file| file.kinds.len() - first(file)).sum::<usize>();
        readable(&self.files) + others + number - first(&from[0])
    }

    /// From which file a track that can be read is. What a graph makes counts as
    /// one more file.
    pub fn file_of(&self, mut track: usize) -> usize {
        for (number, file) in self.files.iter().enumerate() {
            match track.checked_sub(file.readable) {
                Some(rest) => track = rest,
                None => return number,
            }
        }
        self.files.len()
    }

    /// What an input says about itself, if there are that many.
    pub fn about(&self, file: usize) -> Option<&Metadata> {
        self.files.get(file).map(|file| &file.about)
    }

    /// What is known about a track that can be read.
    pub fn track_info(&self, track: usize) -> Option<&TrackInfo> {
        let files: usize = self.files.iter().map(|file| file.readable).sum();
        let track = match (track.checked_sub(files), &self.graph) {
            (Some(number), Some(graph)) => graph.outlets.get(number)?.origin?,
            _ => track,
        };
        let file = self.file_of(track);
        let before: usize = self.files[..file].iter().map(|file| file.readable).sum();
        self.files[file].about.tracks.get(track - before)
    }

    /// How much later the times of a file are in what [`Self::demuxer`] gives.
    pub fn shift(&self, file: usize) -> Duration {
        self.files[file].shift
    }

    pub fn container(&self, file: usize) -> Container {
        self.files[file].container
    }

    /// Whether the times of a file are its own, and not made up.
    pub fn has_times(&self, file: usize) -> bool {
        self.files.get(file).is_none_or(|file| file.container != Container::AnnexB)
    }

    pub fn containers(&self) -> impl Iterator<Item = Container> + '_ {
        self.files.iter().map(|file| file.container)
    }

    /// Where the only input ends, if a list says so.
    pub fn stated_end(&self) -> Option<Duration> {
        match &self.files[..] {
            [file] => file.chain.as_ref()?.stated_end(),
            _ => None,
        }
    }

    pub fn joined(&self) -> Option<Joined> {
        let mut joined = self.joined.clone()?;
        joined.parts.extend(self.graph.as_ref().map(|_| Duration::ZERO..Duration::MAX));
        Some(joined)
    }

    /// The streams that go into the output when nobody said which, as in ffmpeg:
    /// of pictures and of sound one each. Of a file that is the one it marks to be
    /// played, or the largest pictures and the sound with the most channels, and of
    /// those of several files the largest. `None` where one file has no more.
    pub fn best(&self, demuxer: &dyn Demuxer, wants: [bool; 2]) -> Option<Vec<usize>> {
        let size = |track: &Track| match track.kind {
            TrackKind::Video { width, height, .. } => (0, u64::from(width) * u64::from(height)),
            TrackKind::Audio { channels, .. } => (1, u64::from(channels)),
        };
        let tracks = demuxer.tracks();
        let numbers = |kind| (0..tracks.len()).filter(move |&n| size(&tracks[n]).0 == kind);
        let unread = |kind: usize| {
            let kind = [SkippedKind::Video, SkippedKind::Audio][kind];
            let skipped = demuxer.skipped().iter().enumerate();
            skipped.filter(move |(_, track)| track.kind == kind).map(|(n, _)| tracks.len() + n)
        };
        let is_single = |kind| numbers(kind).count() + unread(kind).count() < 2;
        if self.files.len() < 2 && (0..2).all(is_single) {
            return None;
        }
        let is_default = |n| self.track_info(n).is_some_and(|info| info.is_default);
        let mut chosen = Vec::new();
        for kind in (0..2).filter(|&kind| wants[kind]) {
            // The first of those that are the same, here and there.
            let of_file = |file| {
                let own = numbers(kind).rev().filter(|&n| self.file_of(n) == file);
                own.max_by_key(|&n| (is_default(n), size(&tracks[n]).1))
            };
            let of_files = (0..=self.files.len()).rev().filter_map(of_file);
            let best = of_files.max_by_key(|&n| size(&tracks[n]).1);
            // One that can't be read is better than silence without a word.
            chosen.extend(best.or_else(|| unread(kind).next()));
        }
        Some(chosen)
    }

    /// How `-map` calls a stream.
    pub fn name(&self, stream: usize) -> String {
        for (file, kinds) in self.kinds().iter().enumerate() {
            let mut numbers = (0..kinds.len()).filter(|&n| kinds[n] != Kind::Subtitle);
            if let Some(n) = numbers.find(|&n| self.number(file, n) == stream) {
                return format!("{file}:{n}");
            }
        }
        unreachable!("a stream is from one of the files")
    }
}

/// Turn every `-sseof` into the `-ss` that it is for this file.
pub fn count_from_end(args: &mut TranscodeArgs) -> Result<(), Failure> {
    for number in 0..args.inputs.len() {
        let Some(back) = args.inputs[number].from_end.take() else {
            continue;
        };
        if args.inputs[number].path == Path::new(STDIN) {
            return Err(Failure::usage("`-sseof` needs a file: where a pipe ends is not known"));
        }
        // All of it counts, whatever part of it is wanted then.
        let whole = InputArgs { part: Part::default(), ..args.inputs[number].clone() };
        let file = File::open(&whole, args)?;
        if file.is_endless() {
            return Err(endless(&whole));
        }
        let extent = extent(&mut *file.demuxer()?)?;
        args.inputs[number].part.start = Some((extent.end - extent.start).saturating_sub(back));
    }
    Ok(())
}

pub fn endless(input: &InputArgs) -> Failure {
    Failure::usage(if input.is_made {
        "a source without `d=` has no end; say how long with -t, or add another input and -shortest"
    } else if input.repeats < 0 {
        "`-stream_loop -1` has no end; say how long with -t, or add another input and -shortest"
    } else {
        "`-loop 1` has no end; say how long with -t, or how many pictures with -frames:v, or \
         add another input and -shortest"
    })
}

impl<'a> File<'a> {
    fn open(input: &'a InputArgs, args: &TranscodeArgs) -> Result<Self, Failure> {
        if let Some(names) = input.path.to_str().and_then(|path| path.strip_prefix("concat:")) {
            let mut chain = Chain::from_names(names)?;
            chain.repeat(input.repeats);
            return Ok(Self::chained(input, args, Source::from(bytes::Bytes::new()), chain));
        }
        if input.is_made {
            return Self::made(input, args);
        }
        let mut start = if input.is_glob {
            let first = InputArgs { path: images::glob_files(input)?.swap_remove(0), ..input.clone() };
            Start::open(&first)?
        } else {
            Start::open(input)?
        };
        if input.is_list {
            start = start.whole(input)?;
        }
        let source = start.source.clone();
        if input.is_list {
            let text = source.read_all()?;
            let mut chain = Chain::from_list(&input.path, &String::from_utf8_lossy(&text))?;
            chain.repeat(input.repeats);
            return Ok(Self::chained(input, args, source, chain));
        }
        let container = input_container(&source, &input.path, input.format)?;
        if container.subtitles().is_some() {
            return Err(Failure::usage(format!(
                "subtitles that come through a pipe need `-f {container}` in front of their -i"
            )));
        }
        let Start { source, pipe, is_start } = start.reaching(input, container, args)?;
        if container != Container::Image {
            let wrong = [
                (input.start_number.is_some(), "`-start_number` is for picture files"),
                (input.is_looped, "`-loop` before -i is for picture files"),
            ];
            if let Some((_, message)) = wrong.into_iter().find(|(is_wrong, _)| *is_wrong) {
                return Err(Failure::usage(message));
            }
        }
        let is_raw_video = container == Container::RawVideo;
        let is_raw_sound = matches!(container, Container::Pcm(_) | Container::G711(_));
        let wrong = [
            (input.size.is_some() && !is_raw_video, "-s", "with -f rawvideo"),
            (input.pixel_format.is_some() && !is_raw_video, "-pix_fmt", "with -f rawvideo"),
            (input.sample_rate.is_some() && !is_raw_sound, "-ar", "with samples such as -f s16le"),
            (input.channels.is_some() && !is_raw_sound, "-ac", "with samples such as -f s16le"),
        ];
        if let Some((_, flag, place)) = wrong.into_iter().find(|(is_wrong, ..)| *is_wrong) {
            return Err(Failure::usage(format!(
                "`{flag}` before -i describes an input {place}; for the output it goes after -i"
            )));
        }
        let frame_rate = resolve_input_frame_rate(container, &source, input.frame_rate)?;
        if input.repeats != 0 {
            if container == Container::Image {
                return Err(Failure::usage("picture files are repeated with `-loop 1`"));
            }
            let link = Link::new(input.clone(), source.clone(), container, frame_rate)?;
            let mut chain = Chain::new(link);
            chain.repeat(input.repeats);
            return Ok(Self::chained(input, args, source, chain));
        }
        Ok(File {
            args: input,
            is_start,
            pipe,
            chain: None,
            made: None,
            is_damage_told: Arc::default(),
            is_endless: false,
            frame_rate,
            source,
            container,
            pictures: images::count(args, input),
            shift: Duration::ZERO,
            kinds: Vec::new(),
            readable: 0,
            subtitles: Vec::new(),
            about: Metadata::default(),
        })
    }

    /// The same for several files, or one that is played several times.
    fn chained(input: &'a InputArgs, args: &TranscodeArgs, source: Source, chain: Chain) -> Self {
        let mut chain = chain;
        let end = args.part_of(input).end;
        let is_endless = input.repeats < 0 && end == Duration::MAX;
        if input.repeats < 0 && !is_endless {
            chain.until(end);
        }
        File {
            args: input,
            source,
            is_start: false,
            pipe: None,
            container: chain.container(),
            frame_rate: (crate::args::DEFAULT_FRAME_RATE, 1),
            pictures: None,
            shift: Duration::ZERO,
            kinds: Vec::new(),
            readable: 0,
            subtitles: Vec::new(),
            about: Metadata::default(),
            chain: Some(chain),
            made: None,
            is_damage_told: Arc::default(),
            is_endless,
        }
    }

    /// The same for `-f lavfi`.
    fn made(input: &'a InputArgs, args: &TranscodeArgs) -> Result<Self, Failure> {
        let text = input.path.to_string_lossy();
        let mut made = Made::new(&text).map_err(|e| Failure::usage(format!("`{text}`: {e}")))?;
        let wrong = [
            (input.repeats != 0, "-stream_loop", "a source goes on as long as `d=` says"),
            (input.frame_rate.is_some(), "-r", "a source has `r=`"),
            (input.size.is_some(), "-s", "a source has `s=`"),
            (input.pixel_format.is_some(), "-pix_fmt", "for the output it goes after -i"),
            (input.sample_rate.is_some(), "-ar", "a source has `r=`"),
            (input.channels.is_some(), "-ac", "a source has `cl=`"),
        ];
        if let Some((_, flag, reason)) = wrong.into_iter().find(|(is_wrong, ..)| *is_wrong) {
            return Err(Failure::usage(format!("`{flag}` before -i is for files; {reason}")));
        }
        made.limit(args, input);
        Ok(File {
            args: input,
            source: Source::from(bytes::Bytes::new()),
            is_start: false,
            pipe: None,
            container: made.container(),
            frame_rate: made.frame_rate(),
            pictures: None,
            shift: Duration::ZERO,
            kinds: Vec::new(),
            readable: 0,
            subtitles: Vec::new(),
            about: Metadata::default(),
            chain: None,
            is_damage_told: Arc::default(),
            is_endless: made.is_endless(),
            made: Some(made),
        })
    }

    fn is_endless(&self) -> bool {
        self.is_endless || self.args.is_looped && self.pictures.is_none()
    }

    fn demuxer(&self) -> Result<Box<dyn Demuxer>, Failure> {
        Ok(self.telling(self.bare_demuxer()?, self.is_start))
    }

    /// With `is_start` it is no damage that the end is missing.
    fn telling(&self, demuxer: Box<dyn Demuxer>, is_start: bool) -> Box<dyn Demuxer> {
        if is_start {
            return Box::new(StartDemuxer::new(demuxer));
        }
        let (path, is_told) = (self.args.path.clone(), self.is_damage_told.clone());
        Box::new(TellingDemuxer { demuxer, path, is_told })
    }

    fn bare_demuxer(&self) -> Result<Box<dyn Demuxer>, Failure> {
        let demuxer = self.unscaled_demuxer()?;
        let InputArgs { turn, has_only_keys, .. } = *self.args;
        let demuxer = match (turn, has_only_keys) {
            (turn, false) if turn == Turn::default() => demuxer,
            _ => Box::new(ChangedDemuxer::new(demuxer, turn, has_only_keys)),
        };
        Ok(match self.args.second {
            Some(second) => Box::new(ScaledDemuxer { demuxer, second }),
            None => demuxer,
        })
    }

    fn unscaled_demuxer(&self) -> Result<Box<dyn Demuxer>, Failure> {
        if let Some(chain) = &self.chain {
            return chain.demuxer();
        }
        if let Some(made) = &self.made {
            return Ok(made.demuxer());
        }
        if self.container != Container::Image {
            return open_demuxer(self.container, self.args, &self.source, self.frame_rate);
        }
        Ok(Box::new(images::open(self.args, self.pictures)?))
    }

    fn note_streams(&mut self, demuxer: &mut dyn Demuxer) {
        // The sound and the pictures are there without it.
        self.about = demuxer.metadata().unwrap_or_default();
        self.kinds = maps::kinds(demuxer);
        self.readable = demuxer.tracks().len();
        self.subtitles = demuxer.subtitle_tracks().to_vec();
    }
}

/// As much of an input as is needed before the job starts.
struct Start {
    /// Everything, unless `is_start` is set.
    source: Source,
    is_start: bool,
    pipe: Option<Pipe>,
}

impl Start {
    /// Enough to tell the format.
    const PIECE: u64 = 1 << 16;
    /// The same time and size as in ffmpeg: what is in the input, and how fast
    /// the pictures come, shows in the first five seconds.
    const TIME: Duration = Duration::from_secs(5);
    const SIZE: u64 = 5_000_000;
    /// Pictures that aren't compressed can be larger than all of that.
    const PICTURES: usize = 3;
    /// Nobody waits for more than this before the start.
    const MOST: u64 = 200_000_000;

    fn open(input: &InputArgs) -> Result<Self, Failure> {
        match open_input(input)? {
            Opened::File(source) => Ok(Start { source, is_start: false, pipe: None }),
            Opened::Pipe(pipe) => Self::of_pipe(pipe, Self::PIECE, input),
        }
    }

    fn of_pipe(pipe: Pipe, size: u64, input: &InputArgs) -> Result<Self, Failure> {
        let source = pipe.start(size).map_err(|error| cannot_read(&input.path, &error))?;
        let is_start = !pipe.has_ended();
        Ok(Start { source, is_start, pipe: is_start.then_some(pipe) })
    }

    fn whole(self, input: &InputArgs) -> Result<Self, Failure> {
        let Some(pipe) = self.pipe else {
            return Ok(self);
        };
        let source = pipe.whole().map_err(|error| cannot_read(&input.path, &error))?;
        Ok(Start { source, is_start: false, pipe: None })
    }

    /// Read a pipe as far as the job needs it now: to its end, or as far as
    /// the output goes, or until it shows what is in it. In the last case the
    /// rest is read when its turn comes, so that it can go on without end.
    fn reaching(
        mut self,
        input: &InputArgs,
        container: Container,
        args: &TranscodeArgs,
    ) -> Result<Self, Failure> {
        let is_bare = matches!(
            container,
            Container::ImagePipe | Container::Y4m | Container::RawVideo | Container::Wav | Container::Aiff | Container::Pcm(_) | Container::G711(_)
        );
        let can_go_on = is_bare
            || matches!(
                container,
                Container::MpegTs
                    | Container::MpegPs
                    | Container::Flv
                    | Container::Matroska
                    | Container::WebM
            );
        let is_alone = args.inputs.len() == 1 && input.repeats == 0 && !graph::is_needed(args);
        let cut = args.cut();
        let to = cut.clone().map_or(Duration::MAX, |cut| cut.end);
        let count = args.pictures.count.map(|count| usize::try_from(count).unwrap_or(usize::MAX));
        // Which pictures are the first ones shows only behind such a filter.
        let is_counted_late =
            args.output_frame_rate.is_some() || filters::rate_of(&args.filters).is_some();
        let has_end = to < Duration::MAX || count.is_some() && !is_counted_late;
        // One is made in two readings.
        let is_gif = matches!(output_container(args), Ok(Container::Gif));
        let has_known_end = has_end || cut.is_none() && count.is_none();
        if !can_go_on || !is_alone || args.shortest || is_gif || !has_known_end {
            return self.whole(input);
        }
        let mut size = Self::PIECE;
        while let Some(pipe) = self.pipe.take() {
            size *= 2;
            self = Self::of_pipe(pipe, size, input)?;
            if self.pipe.is_none() || size > Self::MOST && !has_end {
                break;
            }
            let demuxer = resolve_input_frame_rate(container, &self.source, input.frame_rate)
                .and_then(|rate| open_demuxer(container, input, &self.source, rate));
            let (time, pictures) = match demuxer {
                Ok(mut demuxer) => reach(&mut *demuxer)?,
                // More of it doesn't change what is wrong with the options.
                Err(error) if is_bare => return Err(error),
                Err(_) => continue,
            };
            if has_end {
                // Packets don't come in the order of their times.
                let margin = Duration::from_secs(2);
                if time > to.saturating_add(margin)
                    || pictures.zip(count).is_some_and(|(there, count)| there > count + 100)
                {
                    self.pipe = None;
                    return Ok(self);
                }
                continue;
            }
            let has_pictures = pictures.is_none_or(|count| count >= Self::PICTURES);
            if has_pictures && (is_bare || time >= Self::TIME || size >= Self::SIZE) {
                return Ok(self);
            }
        }
        self.whole(input)
    }
}

/// What there is to read next to files that are nothing but subtitles.
struct Nothing;

impl Demuxer for Nothing {
    fn tracks(&self) -> &[Track] {
        &[]
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(None)
    }
}

/// An input that has no end. Its tracks only go into filters.
struct Unread(Box<dyn Demuxer>);

impl Demuxer for Unread {
    fn tracks(&self) -> &[Track] {
        self.0.tracks()
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(None)
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.0.skipped()
    }
}

/// Reads what there is so far of an input that goes on.
///
/// It ends where no picture is missing among those before: a picture that is
/// shown after all others so far comes first, and then those between them. With
/// a hole in it the start would seem to have fewer pictures a second.
struct StartDemuxer {
    demuxer: Box<dyn Demuxer>,
    /// The latest picture, and all that came since.
    held: VecDeque<Packet>,
    /// How many of `held` can be given.
    ready: usize,
    latest: Option<Duration>,
}

impl StartDemuxer {
    fn new(demuxer: Box<dyn Demuxer>) -> Self {
        StartDemuxer { demuxer, held: VecDeque::new(), ready: 0, latest: None }
    }
}

impl Demuxer for StartDemuxer {
    fn tracks(&self) -> &[Track] {
        self.demuxer.tracks()
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let video = self.tracks().iter().find(|track| track.codec.is_video());
        let video = video.map(|track| track.id);
        while self.ready == 0 {
            let Some(packet) = self.demuxer.read_packet_if(wants)? else {
                return Ok(None);
            };
            let is_later = self.latest.is_none_or(|latest| packet.pts > latest);
            if video.is_none() || video == Some(packet.track) && is_later {
                self.ready = self.held.len();
                self.latest = Some(packet.pts);
            }
            self.held.push_back(packet);
        }
        self.ready -= 1;
        Ok(self.held.pop_front())
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.demuxer.skipped()
    }

    fn audible(&self, track: TrackId) -> Audible {
        self.demuxer.audible(track)
    }
}

/// Plays an input faster or slower, by its times alone.
struct ScaledDemuxer {
    demuxer: Box<dyn Demuxer>,
    /// How long a second of it is played.
    second: Duration,
}

impl Demuxer for ScaledDemuxer {
    fn tracks(&self) -> &[Track] {
        self.demuxer.tracks()
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let second = self.second;
        let packet = self.demuxer.read_packet_if(&mut |info| {
            wants(&PacketInfo { pts: scaled(info.pts, second), ..*info })
        })?;
        Ok(packet.map(|packet| Packet { pts: scaled(packet.pts, second), ..packet }))
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.demuxer.skipped()
    }

    fn damage(&self) -> Option<&str> {
        self.demuxer.damage()
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        let mut about = self.demuxer.metadata()?;
        for chapter in &mut about.chapters {
            chapter.start = scaled(chapter.start, self.second);
            chapter.end = scaled(chapter.end, self.second);
        }
        Ok(about)
    }

    fn audible(&self, track: TrackId) -> Audible {
        let Audible { from, to } = self.demuxer.audible(track);
        Audible { from: scaled(from, self.second), to: to.map(|to| scaled(to, self.second)) }
    }
}

/// Says once per file what is wrong with it: some readers find out only on the
/// way, and a file may be read twice.
struct TellingDemuxer {
    demuxer: Box<dyn Demuxer>,
    path: PathBuf,
    is_told: Arc<AtomicBool>,
}

impl Demuxer for TellingDemuxer {
    fn tracks(&self) -> &[Track] {
        self.demuxer.tracks()
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.read_packet_if(&mut |_| true)
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let packet = self.demuxer.read_packet_if(wants);
        if let Some(damage) = self.demuxer.damage() {
            if !self.is_told.swap(true, Ordering::Relaxed) {
                caution!("'{}': {damage}", self.path.display());
            }
        }
        packet
    }

    fn upcoming(&self, count: usize) -> Option<Vec<PacketInfo>> {
        self.demuxer.upcoming(count)
    }

    fn skipped(&self) -> &[SkippedTrack] {
        self.demuxer.skipped()
    }

    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        self.demuxer.subtitle_tracks()
    }

    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        self.demuxer.read_subtitles(id)
    }

    fn damage(&self) -> Option<&str> {
        self.demuxer.damage()
    }

    fn metadata(&mut self) -> Result<Metadata, Error> {
        self.demuxer.metadata()
    }

    fn audible(&self, track: TrackId) -> Audible {
        self.demuxer.audible(track)
    }
}

/// Several inputs as one. Their tracks get new numbers, and their packets come
/// about in the order of their times.
struct JoinDemuxer {
    tracks: Vec<Track>,
    skipped: Vec<SkippedTrack>,
    lanes: Vec<Lane>,
}

struct Lane {
    demuxer: Box<dyn Demuxer>,
    /// Goes on top of all its times.
    shift: Duration,
    /// Its tracks have the numbers behind this one.
    before: u32,
    /// The latest time so far, `None` at the end.
    reached: Option<Duration>,
}

impl Lane {
    /// The number of a track among all.
    fn outer(&self, track: TrackId) -> TrackId {
        let place = self.demuxer.tracks().iter().position(|t| t.id == track);
        TrackId(place.map_or(u32::MAX, |place| self.before + place as u32 + 1))
    }
}

impl JoinDemuxer {
    fn new(inputs: Vec<(Box<dyn Demuxer>, Duration)>) -> Self {
        let mut join = JoinDemuxer { tracks: Vec::new(), skipped: Vec::new(), lanes: Vec::new() };
        for (demuxer, shift) in inputs {
            let before = join.tracks.len() as u32;
            let lane = Lane { demuxer, shift, before, reached: Some(Duration::ZERO) };
            for track in lane.demuxer.tracks() {
                join.tracks.push(Track { id: lane.outer(track.id), ..track.clone() });
            }
            join.skipped.extend_from_slice(lane.demuxer.skipped());
            join.lanes.push(lane);
        }
        join
    }
}

impl Demuxer for JoinDemuxer {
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
        loop {
            // The one that is furthest behind, and the first of several.
            let behind = self.lanes.iter_mut().filter(|lane| lane.reached.is_some());
            let Some(lane) = behind.min_by_key(|lane| lane.reached) else {
                return Ok(None);
            };
            let ids: Vec<TrackId> = lane.demuxer.tracks().iter().map(|track| track.id).collect();
            let (before, shift) = (lane.before, lane.shift);
            let mut is_wanted = |info: &PacketInfo| {
                let place = ids.iter().position(|id| *id == info.track);
                place.is_some_and(|place| {
                    let track = TrackId(before + place as u32 + 1);
                    wants(&PacketInfo { track, pts: info.pts.saturating_add(shift), ..*info })
                })
            };
            let Some(mut packet) = lane.demuxer.read_packet_if(&mut is_wanted)? else {
                lane.reached = None;
                continue;
            };
            packet.track = lane.outer(packet.track);
            packet.pts = packet.pts.saturating_add(shift);
            lane.reached = lane.reached.max(Some(packet.pts));
            return Ok(Some(packet));
        }
    }

    fn skipped(&self) -> &[SkippedTrack] {
        &self.skipped
    }

    fn audible(&self, track: TrackId) -> Audible {
        let lane = self.lanes.iter().rfind(|lane| lane.before < track.0);
        let inner = lane.and_then(|lane| {
            let place = (track.0 - lane.before - 1) as usize;
            Some((lane, lane.demuxer.tracks().get(place)?.id))
        });
        let Some((lane, id)) = inner else {
            return Audible::ALL;
        };
        let Audible { from, to } = lane.demuxer.audible(id);
        Audible {
            // From 0 on means all of it, however late it starts.
            from: if from.is_zero() { from } else { from.saturating_add(lane.shift) },
            to: to.map(|to| to.saturating_add(lane.shift)),
        }
    }
}
