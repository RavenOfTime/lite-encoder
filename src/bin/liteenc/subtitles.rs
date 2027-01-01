//! Subtitles: which ones go into the output, and what they become there.
//!
//! They are read as a whole and go into the output before the first packet, so none of
//! what is done with pictures and sound knows of them. Files that are nothing but
//! subtitles are taken from the other inputs in advance ([`TextFiles::take`]): a film is
//! copied as it is without them.

use std::io::{Cursor, Write};
use std::ops::Range;
use std::time::Duration;

use lite_encoder::demux::{Demuxer, PacketInfo};
use lite_encoder::media::tags::ffmetadata;
use lite_encoder::media::{Metadata, TrackInfo};
use lite_encoder::mux::{MkvMuxer, Mp4Muxer, Muxer, WebmMuxer};
use lite_encoder::probe::{self, Container};
use lite_encoder::registry::{holds_subtitles, usual_subtitles};
use lite_encoder::subtitle::{Format, SubtitleTrack};
use lite_encoder::Error;

use crate::about::{cut, Contents};
use crate::args::{InputArgs, TranscodeArgs};
use crate::images;
use crate::inputs::Inputs;
use crate::maps::{Choice, Kind, Map};
use crate::run::{create_output, open_input, read_input, report, Failure, Opened, EXIT_ERROR};
use crate::say::{caution, note};

/// `-c:s`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Spec {
    Copy,
    To(Format),
}

impl Spec {
    /// By ffmpeg's names.
    pub fn new(name: &str) -> Option<Self> {
        Some(match &name.to_ascii_lowercase()[..] {
            "copy" => Spec::Copy,
            "srt" | "subrip" => Spec::To(Format::Srt),
            "ass" | "ssa" => Spec::To(Format::Ass),
            "webvtt" | "vtt" => Spec::To(Format::WebVtt),
            "mov_text" | "tx3g" => Spec::To(Format::MovText),
            _ => return None,
        })
    }
}

/// The inputs that are nothing but subtitles.
#[derive(Default)]
pub struct TextFiles {
    files: Vec<TextFile>,
    /// The numbers of the other inputs on the command line.
    others: Vec<usize>,
}

struct TextFile {
    /// On the command line.
    number: usize,
    args: InputArgs,
    track: SubtitleTrack,
}

/// Subtitles that go into the output.
pub struct Stream {
    from: From,
    /// What `-map` calls it.
    name: String,
    /// What it becomes.
    format: Format,
    info: TrackInfo,
}

enum From {
    /// The number of the input among those that aren't text, and of the track there.
    Input(usize, u32),
    Text(usize),
}

/// The format of an input if it is nothing but subtitles.
fn text_format(input: &InputArgs) -> Result<Option<Format>, Failure> {
    if let Some(container) = input.format {
        return Ok(container.subtitles());
    }
    let is_one_file = !(input.is_list || input.is_made || input.is_glob)
        && !images::is_numbered(&input.path)
        && input.path.is_file();
    if !is_one_file {
        return Ok(None);
    }
    // Whatever is wrong with it is said when it is opened for good.
    let Ok(Opened::File(source)) = open_input(input) else {
        return Ok(None);
    };
    let start = source.read_up_to(0, 1 << 16)?;
    Ok(probe::probe(&start, Some(&input.path)).ok().and_then(Container::subtitles))
}

impl TextFiles {
    /// Takes them out of `args`, where the numbers of all others change with that.
    pub fn take(args: &mut TranscodeArgs) -> Result<Self, Failure> {
        let mut texts = TextFiles::default();
        for (number, input) in args.inputs.iter().enumerate() {
            let Some(format) = text_format(input)? else {
                texts.others.push(number);
                continue;
            };
            if input.repeats != 0 {
                return Err(Failure::usage("`-stream_loop` is not for files with subtitles"));
            }
            let name = input.path.display();
            let file = read_input(input)?.read_all()?;
            let track = SubtitleTrack::read(format, &file)
                .map_err(|error| Failure::new(EXIT_ERROR, format!("'{name}': {error}")))?;
            if track.cues.is_empty() {
                caution!("'{name}' has no subtitles in it");
            }
            let mut args = input.clone();
            if let Some(back) = args.from_end.take() {
                let end = track.ends().into_iter().max().unwrap_or_default();
                args.part.start = Some(end.saturating_sub(back));
            }
            texts.files.push(TextFile { number, args, track });
        }
        if texts.files.is_empty() {
            return Ok(texts);
        }
        let count = args.inputs.len();
        args.inputs = texts.others.iter().map(|&number| args.inputs[number].clone()).collect();
        let place = |number: usize| match texts.others.iter().position(|&other| other == number) {
            // There is no such input at all.
            None if number >= count => Ok(number),
            place => place.ok_or(number),
        };
        let is_wrong = |number: usize| {
            Failure::usage(format!(
                "input {number} has nothing but subtitles: no pictures, sound, tags or chapters"
            ))
        };
        args.about.renumber(&place).map_err(is_wrong)?;
        if let Some(complex) = &mut args.complex {
            complex.renumber(&place).map_err(is_wrong)?;
        }
        Ok(texts)
    }

    /// The streams of all inputs, as `-map` counts them. `others` are those of the
    /// inputs that aren't text.
    pub fn kinds<'a>(&self, others: &[&'a [Kind]]) -> Vec<&'a [Kind]> {
        let count = others.len() + self.files.len();
        let mut others = others.iter().copied();
        let is_text = |number| self.files.iter().any(|file| file.number == number);
        let streams = |number| match is_text(number) {
            true => Some(&[Kind::Subtitle][..]),
            false => others.next(),
        };
        (0..count).filter_map(streams).collect()
    }

    /// What an input says about its stream `n`, by the numbers of the command line.
    pub fn stream_info<'a>(&'a self, inputs: &'a Inputs, input: usize, n: usize) -> Option<&'a TrackInfo> {
        if let Some(file) = self.files.iter().find(|file| file.number == input) {
            return Some(&file.track.info);
        }
        let inner = self.others.iter().position(|&other| other == input);
        inputs.stream_info(inner.unwrap_or(input), n)
    }

    /// The number on the command line of an input that isn't text.
    fn outer(&self, input: usize) -> usize {
        self.others.get(input).copied().unwrap_or(input)
    }

    /// Lets the `-map` options go by the numbers that the inputs have now. Those for text
    /// are done with.
    pub fn renumber(&self, maps: &mut Vec<Map>) {
        if self.files.is_empty() {
            return;
        }
        let place = |number: usize| self.others.iter().position(|&other| other == number).ok_or(number);
        maps.retain_mut(|map| map.renumber(&place).is_ok());
    }

    /// Takes the subtitles out of what `-map` chose, and gives the others the numbers that
    /// their inputs have now. Without `choices` it is all of them that the output is for.
    pub fn choose(
        &self,
        choices: &mut Option<Vec<Choice>>,
        inputs: &Inputs,
        container: Container,
        args: &TranscodeArgs,
    ) -> Result<Vec<Stream>, Failure> {
        let mut all = Vec::new();
        for input in 0..args.inputs.len() {
            let before = inputs.tracks_of(input);
            for (n, track) in inputs.subtitles(input).iter().enumerate() {
                let place = (self.outer(input), before + n);
                all.push((place, From::Input(input, track.id), track));
            }
        }
        for (n, file) in self.files.iter().enumerate() {
            all.push(((file.number, 0), From::Text(n), &file.track));
        }
        let is_mapped = choices.is_some();
        let usual = usual_for(container, args);
        let mut chosen = Vec::new();
        match choices {
            Some(choices) => {
                let mut rest = Vec::with_capacity(choices.len());
                for choice in choices.drain(..) {
                    let &Choice::Stream(input, n) = &choice else {
                        rest.push(choice);
                        continue;
                    };
                    if let Some(at) = all.iter().position(|(place, ..)| *place == (input, n)) {
                        chosen.push(all.swap_remove(at));
                    } else {
                        let inner = self.others.iter().position(|&other| other == input);
                        rest.push(Choice::Stream(inner.unwrap_or(input), n));
                    }
                }
                *choices = rest;
            }
            // Of all films only the first that the output has a place for, as in ffmpeg.
            // Whoever names a file with subtitles wants them.
            None => {
                let fits = |((input, n), _, track): &((usize, usize), From, &SubtitleTrack)| {
                    let name = format!("{input}:{n}");
                    let made = target(&name, &track.format, container, usual.as_ref(), args);
                    matches!(made, Ok(Ok(_)))
                };
                let films = all.iter().take_while(|(_, from, _)| matches!(from, From::Input(..)));
                let of_films = films.count();
                let taken = all[..of_films].iter().position(fits).unwrap_or(0);
                if of_films > 1 && !args.no_subtitles && fits(&all[taken]) {
                    let (input, n) = all[taken].0;
                    note!("taking the subtitles of stream {input}:{n}; -map chooses others");
                }
                let all = all.into_iter().enumerate();
                let wanted = all.filter(|(n, _)| *n == taken || *n >= of_films);
                chosen = wanted.map(|(_, one)| one).collect();
            }
        }
        if args.no_subtitles {
            return Ok(Vec::new());
        }
        if container.subtitles().is_some() && !is_mapped && chosen.len() > 1 {
            let at = chosen.iter().position(|(.., track)| track.format.is_text()).unwrap_or(0);
            chosen.swap(0, at);
            chosen.truncate(1);
            let (input, n) = chosen[0].0;
            note!("taking stream {input}:{n}; -map chooses others");
        }
        let mut streams = Vec::with_capacity(chosen.len());
        for ((input, n), from, track) in chosen {
            let name = format!("{input}:{n}");
            let format = target(&name, &track.format, container, usual.as_ref(), args)?;
            // Nobody expects them with sound alone, unless they are named.
            let is_named = is_mapped
                || matches!(from, From::Text(_)) && !container.is_for_tests();
            let is_expected = !(container.is_sound_only()
                || container.is_video_only()
                || container.is_for_tests());
            match format {
                Err(reason) if container.subtitles().is_some() => {
                    return Err(Failure::unsupported(format!(
                        "stream {name} ({}): {reason}",
                        track.format.name()
                    )));
                }
                Ok(format) => {
                    streams.push(Stream { from, name, format, info: track.info.clone() });
                }
                Err(reason) if is_named || is_expected => {
                    caution!("leaving out stream {name} ({}): {reason}", track.format.name());
                }
                Err(_) => {}
            }
        }
        if container.subtitles().is_some() {
            for stream in streams.drain(1.min(streams.len())..) {
                caution!(
                    "leaving out stream {}: a file in {container} format holds one track of \
                     subtitles",
                    stream.name
                );
            }
        }
        Ok(streams)
    }

    /// The subtitles with the times of the packets that `inputs` gives, one for each of the
    /// streams. `None` is for those that can't be read.
    pub fn read(
        &self,
        streams: &[Stream],
        films: &mut Films,
        args: &TranscodeArgs,
    ) -> Result<Vec<Option<SubtitleTrack>>, Failure> {
        let inputs = films.inputs;
        let mut tracks = Vec::with_capacity(streams.len());
        for stream in streams {
            let track = match stream.from {
                From::Input(input, id) => {
                    let mut track = match films.of(input)?.read_subtitles(id) {
                        Ok(track) => track,
                        // The rest is worth having without them.
                        Err(error) => {
                            caution!("leaving out stream {}: {error}", stream.name);
                            tracks.push(None);
                            continue;
                        }
                    };
                    if let Some(joined) = inputs.joined() {
                        track.delay(inputs.shift(input));
                        keep(&mut track, &joined.parts[input]);
                    }
                    track
                }
                From::Text(n) => {
                    let TextFile { args: input, track, .. } = &self.files[n];
                    let mut track = track.clone();
                    let own = input.part.range();
                    track.cut(own.start, Some(own.end).filter(|end| *end < Duration::MAX));
                    // The start of the file goes to where the film starts, whatever time
                    // that has there.
                    let start = films.start(args)?;
                    let later = start.later.saturating_add(input.later);
                    shift(&mut track, later, start.earlier.saturating_add(input.earlier));
                    track
                }
            };
            tracks.push(Some(track));
        }
        Ok(tracks)
    }
}

/// What [`TextFiles::read`] gave, as far as it is shown in `part`, and in the format of the
/// output. `infos` is what the streams say about themselves.
pub fn settle(
    tracks: Vec<Option<SubtitleTrack>>,
    streams: &[Stream],
    infos: Vec<TrackInfo>,
    part: &Range<Duration>,
) -> Result<Vec<SubtitleTrack>, Failure> {
    let mut settled = Vec::with_capacity(tracks.len());
    for ((track, stream), info) in tracks.into_iter().zip(streams).zip(infos) {
        if let Some(mut track) = track {
            keep(&mut track, part);
            settled.push(SubtitleTrack { info, ..track.convert(&stream.format)? });
        }
    }
    Ok(settled)
}

/// Where cues are read from. It takes a while to find the packets of a long film, so what is
/// open already isn't opened again.
pub struct Films<'a> {
    inputs: &'a Inputs<'a>,
    /// What gives the packets, if that is a file as it is and nobody has read from it.
    lone: Option<&'a mut dyn Demuxer>,
    /// The file that was opened last, and its number.
    last: Option<(usize, Box<dyn Demuxer>)>,
}

impl<'a> Films<'a> {
    /// `demuxer` is what gives the packets of `inputs`. It stays where it is.
    pub fn new(inputs: &'a Inputs<'a>, demuxer: &'a mut dyn Demuxer) -> Self {
        Films { inputs, lone: inputs.is_lone().then_some(demuxer), last: None }
    }

    /// A file with its own times.
    fn of(&mut self, input: usize) -> Result<&mut dyn Demuxer, Failure> {
        if let Some(demuxer) = &mut self.lone {
            return Ok(&mut **demuxer);
        }
        let last = self.last.take().filter(|(number, _)| *number == input);
        let last = last.map_or_else(|| Ok((input, self.inputs.open_alone(input)?)), Ok::<_, Failure>)?;
        Ok(&mut *self.last.insert(last).1)
    }

    /// Where the film starts that the packets are from.
    fn start(&self, args: &TranscodeArgs) -> Result<Start, Failure> {
        let nothing = Duration::ZERO;
        if let Some(joined) = self.inputs.joined() {
            return Ok(Start { later: joined.start, earlier: nothing });
        }
        let [film] = &args.inputs[..] else {
            return Ok(Start { later: nothing, earlier: nothing });
        };
        let known = self.lone.as_ref().and_then(|demuxer| first_known(&**demuxer));
        let first = known.map_or_else(|| first_time(&mut *self.inputs.open_alone(0)?), Ok)?;
        let start = first.saturating_add(film.part.range().start);
        Ok(Start { later: start.saturating_add(film.earlier), earlier: film.later })
    }
}

/// What subtitles become in the output if nobody says so, or `None` if it has no place for
/// them.
fn usual_for(container: Container, args: &TranscodeArgs) -> Option<Format> {
    let is_in_pieces = args.fragmented || args.segments.is_some();
    usual_subtitles(container).filter(|_| !is_in_pieces)
}

/// What a stream becomes, or why it is left out.
fn target(
    name: &str,
    format: &Format,
    container: Container,
    usual: Option<&Format>,
    args: &TranscodeArgs,
) -> Result<Result<Format, String>, Failure> {
    let Some(usual) = usual else {
        let what = match (args.segments.is_some(), args.fragmented) {
            (true, _) => "this build cannot cut subtitles into segments".to_string(),
            (_, true) => "this build has no subtitles in fragmented files".to_string(),
            _ => format!("this build has no subtitles in {container} files"),
        };
        return Ok(Err(what));
    };
    let fits = holds_subtitles(container, format);
    let wanted = match &args.subtitles {
        Some(Spec::To(wanted)) if !holds_subtitles(container, wanted) => {
            return Err(Failure::unsupported(format!(
                "this build cannot write {} subtitles into {container}; without -c:s they \
                 become {}",
                wanted.name(),
                usual.name()
            )));
        }
        Some(Spec::To(wanted)) => wanted,
        _ if fits => format,
        Some(Spec::Copy) if format.is_text() => {
            return Err(Failure::unsupported(format!(
                "stream {name}: {container} files have no {} subtitles, so they can't be copied; \
                 without -c:s they become {}",
                format.name(),
                usual.name()
            )));
        }
        _ => usual,
    };
    if wanted != format && !format.is_text() {
        return Ok(Err(format!("they are pictures, which can't be turned into {}", wanted.name())));
    }
    // The name of the output says it otherwise.
    let is_said = args.subtitles.is_some() || container.subtitles().is_some();
    if wanted != format && !is_said {
        note!("the subtitles of stream {name} become {}", wanted.name());
    }
    Ok(Ok(wanted.clone()))
}

/// Leaves out what isn't shown in `part`. The times stay.
fn keep(track: &mut SubtitleTrack, part: &Range<Duration>) {
    if *part != (Duration::ZERO..Duration::MAX) {
        track.cut(part.start, Some(part.end).filter(|end| *end < Duration::MAX));
        track.delay(part.start);
    }
}

/// Moves everything. What would come before 0 is left out.
fn shift(track: &mut SubtitleTrack, later: Duration, earlier: Duration) {
    match later.checked_sub(earlier) {
        Some(later) => track.delay(later),
        None => track.cut(earlier - later, None),
    }
}

/// A time on the packets' timeline, which can be before 0.
struct Start {
    later: Duration,
    earlier: Duration,
}

/// So many packets at the start of a film are enough to know where it starts.
const ENOUGH: usize = 300;

/// When the first thing is seen or heard, if `demuxer` knows it without reading.
fn first_known(demuxer: &dyn Demuxer) -> Option<Duration> {
    demuxer.upcoming(ENOUGH).map(|packets| first_of(demuxer, &packets))
}

/// The same for one that has to read, and can't be used for anything else then.
fn first_time(demuxer: &mut dyn Demuxer) -> Result<Duration, Failure> {
    let mut packets = Vec::with_capacity(ENOUGH);
    let mut look = |info: &PacketInfo| {
        packets.push(*info);
        // Nobody needs the bytes.
        false
    };
    for _ in 0..ENOUGH {
        if demuxer.read_packet_if(&mut look)?.is_none() {
            break;
        }
    }
    Ok(first_of(demuxer, &packets))
}

fn first_of(demuxer: &dyn Demuxer, packets: &[PacketInfo]) -> Duration {
    let heard = packets.iter().map(|info| info.pts.max(demuxer.audible(info.track).from));
    heard.min().unwrap_or_default()
}

/// What the subtitles are for whoever looks at the file.
pub fn infos(streams: &[Stream]) -> Vec<TrackInfo> {
    streams.iter().map(|stream| stream.info.clone()).collect()
}

/// Writes an output that has subtitles and nothing else.
pub fn transcode(
    args: &TranscodeArgs,
    texts: &TextFiles,
    films: &mut Films,
    streams: &[Stream],
    container: Container,
) -> Result<(), Failure> {
    let inputs = films.inputs;
    if streams.is_empty() && !matches!(container, Container::Null | Container::Ffmetadata) {
        return Err(Failure::unsupported(match usual_for(container, args) {
            Some(_) => "there are no subtitles to write".to_string(),
            None => format!("there is nothing to write into a file in {container} format"),
        }));
    }
    let infos = infos(streams);
    let contents = Contents { tracks: &[], places: &[], subtitles: &infos, covers: Vec::new() };
    let mut about = args.about.settle(inputs, contents, args, container)?;
    let infos = std::mem::take(&mut about.tracks);
    let start = match args.inputs.is_empty() {
        true => Duration::ZERO,
        false => {
            let start = films.start(args)?;
            start.later.saturating_sub(start.earlier)
        }
    };
    let output = args.output_part.range();
    let part = start.saturating_add(output.start)..start.saturating_add(output.end);
    // There is no film for them to be the cover of.
    about.covers.clear();
    about.chapters = cut(about.chapters, part.clone(), Duration::ZERO);
    let about = about.counted_from(part.start);
    let mut tracks = settle(texts.read(streams, films, args)?, streams, infos, &part)?;
    // Whatever starts first, the output starts at 0.
    tracks.iter_mut().for_each(|track| track.cut(part.start, None));
    let count: usize = tracks.iter().map(|track| track.cues.len()).sum();
    if count == 0 && !tracks.is_empty() {
        caution!("no subtitles are shown in this part");
    }
    let file = file(container, tracks, about)?;
    if container != Container::Null {
        create_output(args)?.write_all(&file).map_err(Error::from)?;
    }
    report(container, args, count as u64, file.len() as u64);
    Ok(())
}

/// All of the file. There is not much in it, and a pipe can't go back in it.
fn file(
    container: Container,
    tracks: Vec<SubtitleTrack>,
    about: Metadata,
) -> Result<Vec<u8>, Failure> {
    if container.subtitles().is_some() || container == Container::Null {
        let mut file = String::new();
        for track in tracks.iter().filter(|track| container.subtitles().as_ref() == Some(&track.format)) {
            file = track.write()?;
        }
        return Ok(file.into_bytes());
    }
    if container == Container::Ffmetadata {
        return Ok(ffmetadata::write(&about).into_bytes());
    }
    let mut out = Cursor::new(Vec::new());
    let fill = |muxer: &mut dyn Muxer| -> Result<(), Error> {
        muxer.set_metadata(about);
        tracks.into_iter().try_for_each(|track| muxer.add_subtitles(track))
    };
    match container {
        Container::Matroska => {
            let mut muxer = MkvMuxer::only_subtitles(&mut out)?.with_index();
            fill(&mut muxer)?;
            muxer.finalize()?;
        }
        Container::WebM => {
            let mut muxer = WebmMuxer::only_subtitles(&mut out)?.with_index();
            fill(&mut muxer)?;
            muxer.finalize()?;
        }
        _ => {
            let mut muxer = Mp4Muxer::only_subtitles(&mut out)?;
            fill(&mut muxer)?;
            muxer.finalize()?;
        }
    }
    Ok(out.into_inner())
}
