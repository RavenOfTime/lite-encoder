//! What each `liteenc` subcommand actually does.
//!
//! Every path here funnels through the same few library pieces: sniff the
//! container ([`lite_encoder::probe`]), open a [`Demuxer`], ask the
//! [`registry`] whether the requested `(container, codec)` pair is something
//! this build can do, and write through a muxer. Anything the registry says no
//! to fails before a single byte is written.

use std::cell::Cell;
use std::fs::File;
use std::path::Path;
use std::time::Duration;

use lite_encoder::codec::alac;
use lite_encoder::codec::flac::metadata;
use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h265::{annexb as hevc_annexb, info as hevc_info};
use lite_encoder::codec::mpeg2_encode::FrameRate;
use lite_encoder::codec::mpeg4::stream as mpeg4;
use lite_encoder::demux::images::ImageFormat;
use lite_encoder::demux::{
    is_plain_file, Ac3Demuxer, AdtsDemuxer, AiffDemuxer, AnnexBDemuxer, AviDemuxer, Demuxer, DtsDemuxer,
    FfmetadataDemuxer, FlacDemuxer, FlvDemuxer, HlsDemuxer, IvfReader, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer,
    MpegVideoDemuxer, OggDemuxer, PacketInfo, PictureStreamDemuxer, Pipe, PsDemuxer, RawVideoDemuxer, SkippedKind, SkippedTrack, Source,
    SubtitleDemuxer, TsDemuxer, WavDemuxer,
};
use lite_encoder::filter::PixelFormat;
use lite_encoder::media::{Codec, Colour, Rotation, Track, TrackKind};
use lite_encoder::probe::{self, Container};
use lite_encoder::subtitle::Format;
use lite_encoder::{registry, Error};

use crate::about::{self, Contents};
use crate::args::{
    CodecSpec, Command, InputArgs, ProbeArgs, TranscodeArgs, DEFAULT_FRAME_RATE, STDIN,
};
use crate::attached;
use crate::audio::{codec_names, target_codec, SoundDecoder, SoundEncoder};
use crate::convert::{convert, Target};
use crate::covers;
use crate::cut::{CutDemuxer, Limits, Use, Wanted, Window};
use crate::inputs::{self, Inputs};
use crate::encode::VideoStage;
use crate::filters::{self, Filter};
use crate::graph::{self, Graph, Outlet};
use crate::images::{self, transcode_to_pictures, GifDemuxer, WebpDemuxer};
use crate::maps::{self, Choice, Kind};
use crate::output::can_trim_sound;
use crate::raw::transcode_to_raw;
use crate::frame_rate::{stated_rate, Times};
use crate::say::{answer, answer_line, caution, note};
use crate::several;
use crate::stills::Stills;
use crate::subtitles::{self, Films, TextFiles};
use crate::tee;
use crate::video::{h264_frame_rate, Stated, VideoDecoder};

pub const EXIT_OK: i32 = 0;
pub const EXIT_ERROR: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_UNSUPPORTED: i32 = 3;
pub const EXIT_OUTPUT_EXISTS: i32 = 4;

/// A failed run: the message to print and the status to exit with.
///
/// The exit code is the part scripts read, so it is chosen at the point the
/// failure is detected rather than derived from the message afterwards.
#[derive(Debug)]
pub struct Failure {
    pub code: i32,
    pub message: String,
}

impl Failure {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Failure {
            code,
            message: message.into(),
        }
    }

    /// A format or codec combination this build does not implement. Distinct
    /// from [`EXIT_ERROR`] on purpose: a script can tell "your file is broken"
    /// apart from "liteenc cannot do this", and only the second is worth
    /// retrying with different flags.
    pub fn unsupported(message: impl Into<String>) -> Self {
        Failure::new(EXIT_UNSUPPORTED, message)
    }

    /// There is a file already where the output goes.
    pub fn output_exists(path: &Path) -> Self {
        let message = format!("'{}' already exists; pass -y to overwrite it", path.display());
        Failure::new(EXIT_OUTPUT_EXISTS, message)
    }

    /// Options that don't go together.
    pub fn usage(message: impl Into<String>) -> Self {
        Failure::new(EXIT_USAGE, message)
    }

    /// An error from reading or decoding a file. When its reason is that this
    /// build doesn't have something, that is what the exit code says.
    pub fn from_input(error: Error) -> Self {
        let failure = Failure::from(error);
        let is_unsupported = ["not decoded", "not supported", "no speaker layout", "no usable track"]
            .iter()
            .any(|reason| failure.message.contains(reason));
        if is_unsupported {
            Failure::unsupported(failure.message)
        } else {
            failure
        }
    }
}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        Failure::new(EXIT_ERROR, e.to_string())
    }
}

pub fn run(command: Command) -> Result<(), Failure> {
    match command {
        Command::Help => {
            answer_line!("{}", crate::args::USAGE);
            Ok(())
        }
        Command::Version => {
            answer_line!("liteenc {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Formats => {
            print_formats();
            Ok(())
        }
        Command::Probe(args) => probe_file(args),
        Command::Transcode(args) => transcode(args),
        Command::Several(jobs) => several::run(jobs),
    }
}

// ---------------------------------------------------------------- formats --

/// Print the support matrix, read straight out of [`registry`] so this can
/// never drift from what the code will actually accept.
fn print_formats() {
    answer_line!("container  direction  codecs");
    for container in Container::ALL {
        for (direction, supported) in [
            ("read", registry::can_read as fn(Container, Codec) -> bool),
            ("write", registry::can_write),
        ] {
            let mut codecs: Vec<&str> = Codec::ALL
                .iter()
                .filter(|c| supported(*container, **c))
                .map(|c| c.name())
                .collect();
            if registry::writes_raw_video(*container) {
                codecs.push("rawvideo");
            }
            let pictures = ["S_HDMV/PGS", "S_VOBSUB"].map(|id| Format::Other(id.into()));
            let formats = [Format::Srt, Format::Ass, Format::WebVtt, Format::MovText];
            let formats: Vec<Format> = formats.into_iter().chain(pictures).collect();
            let of_subtitles = formats.iter().filter(|f| registry::holds_subtitles(*container, f));
            codecs.extend(of_subtitles.map(Format::name));
            let codecs = if codecs.is_empty() {
                "-".to_string()
            } else {
                codecs.join(" ")
            };
            answer_line!("{:<10} {:<10} {codecs}", container.name(), direction);
        }
    }
    answer_line!();
    answer_line!(
        "decode: {} {}",
        codec_names(VideoDecoder::CODECS),
        codec_names(SoundDecoder::CODECS)
    );
    answer_line!("encode: {}", encoders_in_this_build());
}

fn encoders_in_this_build() -> String {
    let video = codec_names(VideoStage::CODECS);
    let sound = codec_names(SoundEncoder::CODECS);
    let hint = if VideoStage::CODECS.contains(&Codec::Av1) {
        ""
    } else {
        " (rebuild with --features av1 for AV1 encode)"
    };
    format!("{video} rawvideo {sound}{hint}")
}

// ------------------------------------------------------------------ probe --

fn probe_file(args: ProbeArgs) -> Result<(), Failure> {
    let input = InputArgs { path: args.input.clone(), ..Default::default() };
    let data = read_input(&input)?;
    let container = input_container(&data, &args.input, args.input_format)?;
    let mut demuxer: Box<dyn Demuxer> = if container == Container::Image {
        Box::new(images::open(&input, None)?)
    } else {
        let frame_rate = resolve_input_frame_rate(container, &data, None)?;
        open_demuxer(container, &input, &data, frame_rate)?
    };

    let tracks: Vec<Track> = demuxer.tracks().to_vec();
    let mut stats = vec![StreamStats::default(); tracks.len()];
    let size = Cell::new(0);
    let mut note_size = |info: &PacketInfo| {
        size.set(info.size);
        false
    };
    while let Some(pkt) = demuxer.read_packet_if(&mut note_size)? {
        let Some(index) = tracks.iter().position(|t| t.id == pkt.track) else {
            // A demuxer that emits packets for a track it never declared is
            // a bug in that demuxer, not a property of the file.
            return Err(Failure::new(
                EXIT_ERROR,
                format!("{container} demuxer emitted a packet for unknown {:?}", pkt.track),
            ));
        };
        stats[index].add(pkt.pts, size.get());
    }

    let mut duration = stats.iter().map(|s| s.last_pts).max().unwrap_or_default();
    let mut subtitles = Vec::new();
    for listed in demuxer.subtitle_tracks().to_vec() {
        let read = demuxer.read_subtitles(listed.id);
        let last = read.as_ref().map_or(Duration::ZERO, |track| {
            track.ends().into_iter().max().unwrap_or_default()
        });
        if tracks.is_empty() {
            duration = duration.max(last);
        }
        subtitles.push((listed, read));
    }
    let total: u64 = stats.iter().map(|s| s.packets).sum();
    let about = demuxer.metadata().unwrap_or_default();
    let skipped = demuxer.skipped();
    if let Some(damage) = demuxer.damage() {
        caution!("{damage}");
    }

    answer_line!(
        "Input #0, {container}, from '{}':",
        args.input.display()
    );
    answer!("{}", about::describe_tags(&about.tags));
    answer_line!(
        "  Duration: {}, streams: {}, packets: {total}, size: {}",
        format_timestamp(duration),
        tracks.len() + subtitles.len() + skipped.len(),
        format_size(data.len()),
    );
    answer!("{}", about::describe_chapters(&about.chapters));
    let info = |index| about.tracks.get(index).map(about::describe_track).unwrap_or_default();
    for (index, (track, stat)) in tracks.iter().zip(&stats).enumerate() {
        answer_line!("    {}{}", describe_stream(index, track, stat), info(index));
    }
    for (offset, (track, read)) in subtitles.iter().enumerate() {
        answer_line!(
            "    Stream #0:{} (track {}): Subtitle: {}, {}{}",
            tracks.len() + offset,
            track.id,
            track.format.name(),
            match read {
                Ok(track) => format!("{} cues", track.cues.len()),
                Err(error) => format!("can't be read: {error}"),
            },
            about::describe_track(&track.info)
        );
    }
    for (offset, track) in skipped.iter().enumerate() {
        let kind = match track.kind {
            SkippedKind::Video => "Video",
            SkippedKind::Audio => "Audio",
            SkippedKind::Chapters => "Chapters",
            SkippedKind::Other => "Other",
        };
        let is_read = track.kind == SkippedKind::Chapters;
        answer_line!(
            "    Stream #0:{} (track {}): {kind}: {}{}{}",
            tracks.len() + subtitles.len() + offset,
            track.id,
            track.format,
            if is_read { "" } else { ", not supported" },
            info(tracks.len() + offset)
        );
    }
    answer!("{}", about::describe_files(&about));
    Ok(())
}

#[derive(Default, Clone)]
struct StreamStats {
    packets: u64,
    bytes: u64,
    last_pts: Duration,
}

impl StreamStats {
    fn add(&mut self, pts: Duration, size: u64) {
        self.packets += 1;
        self.bytes += size;
        self.last_pts = self.last_pts.max(pts);
    }

    /// Average frame rate over the packets seen.
    ///
    /// `n` packets span `n - 1` intervals, so dividing by the last PTS (which
    /// is the start of the last packet, not the end of the stream) is exact
    /// rather than off by one frame.
    fn average_fps(&self) -> Option<f64> {
        if self.packets < 2 || self.last_pts.is_zero() {
            return None;
        }
        Some((self.packets - 1) as f64 / self.last_pts.as_secs_f64())
    }
}

fn describe_stream(index: usize, track: &Track, stat: &StreamStats) -> String {
    let details = match track.codec {
        Codec::H265 => hevc_info::from_extra_data(&track.extra_data)
            .map(|info| format!("hevc ({}, {})", info.profile, info.pixel_format)),
        // Nearly all are 8-bit 4:2:0, and the others are worth a word.
        Codec::H264 => lite_encoder::codec::h264::info::from_extra_data(&track.extra_data)
            .filter(|info| !info.format.is_common())
            .map(|info| format!("h264 ({}, {})", info.profile, info.format.name())),
        _ => None,
    };
    let codec_label = details.unwrap_or_else(|| track.codec.name().to_string());
    let mut parts = vec![format!(
        "Stream #0:{index}(track {}): {}: {}",
        track.id.0,
        match track.kind {
            TrackKind::Video { .. } => "Video",
            TrackKind::Audio { .. } => "Audio",
        },
        codec_label,
    )];
    match track.kind {
        TrackKind::Video {
            width,
            height,
            display,
        } => {
            parts.push(format!("{width}x{height}"));
            let pixel_aspect = display.pixel_aspect;
            if !pixel_aspect.is_square() {
                let (dar_width, dar_height) = pixel_aspect.picture_shape(width, height);
                parts.push(format!(
                    "SAR {}:{} DAR {dar_width}:{dar_height}",
                    pixel_aspect.width(),
                    pixel_aspect.height()
                ));
            }
            match display.rotation {
                Rotation::Clockwise90 => parts.push("turned 90 degrees clockwise".into()),
                Rotation::Half => parts.push("turned 180 degrees".into()),
                Rotation::Clockwise270 => parts.push("turned 270 degrees clockwise".into()),
                Rotation::None | Rotation::Unsupported => {}
            }
            let colour = display.colour;
            match (colour.primaries, colour.transfer, colour.matrix) {
                (1, 1, 1) => parts.push("bt709".into()),
                (Colour::UNSPECIFIED, Colour::UNSPECIFIED, Colour::UNSPECIFIED) => {}
                (primaries, transfer, matrix) => {
                    parts.push(format!("colour {primaries}/{transfer}/{matrix}"));
                }
            }
            if colour.full_range == Some(true) {
                parts.push("full range".into());
            }
        }
        TrackKind::Audio {
            sample_rate,
            channels,
        } => {
            parts.push(format!("{sample_rate} Hz, {channels} ch"));
            if let Some(bits) = sample_bits(track) {
                parts.push(format!("{bits} bits"));
            }
        }
    }
    parts.push(format!("{} packets", stat.packets));
    parts.push(format_size(stat.bytes));
    if let Some(fps) = stat.average_fps() {
        parts.push(format!("avg {fps:.2} fps"));
    }
    parts.join(", ")
}

/// Bits in a sample, for the codecs that keep samples as they are.
fn sample_bits(track: &Track) -> Option<usize> {
    match track.codec {
        Codec::Pcm(format) => Some(format.bytes() * 8),
        Codec::Flac => metadata::read(&track.extra_data)
            .ok()
            .map(|metadata| usize::from(metadata.stream_info.bits_per_sample)),
        Codec::Alac => alac::Setup::read(&track.extra_data).ok().map(|setup| setup.bits.into()),
        _ => None,
    }
}

pub fn format_timestamp(d: Duration) -> String {
    let ms = d.as_millis();
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1_000) % 60,
        ms % 1_000
    )
}

pub fn format_size(bytes: u64) -> String {
    match bytes {
        b if b >= 1 << 20 => format!("{:.1} MiB", b as f64 / (1u64 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.1} KiB", b as f64 / (1u64 << 10) as f64),
        b => format!("{b} B"),
    }
}

// -------------------------------------------------------------- transcode --

/// What can be wrong before the input is read, so that refusing to clobber a file
/// costs nothing and never happens halfway through a job. Returns the format of
/// the output.
pub fn check(args: &TranscodeArgs) -> Result<Container, Failure> {
    let out_container = output_container(args)?;
    check_raw_video(args.video, out_container)?;
    let only_holds = [
        (out_container.is_sound_only() && args.no_audio, "sound, and -an leaves it out"),
        (out_container.is_video_only() && args.no_video, "video, and -vn leaves it out"),
    ];
    if let Some((_, what)) = only_holds.iter().find(|(is_wrong, _)| *is_wrong) {
        return Err(Failure::unsupported(format!(
            "a file in {out_container} format only holds {what}"
        )));
    }
    check_filters(args, out_container)?;
    check_output_free(args)?;
    Ok(out_container)
}

pub fn transcode(args: TranscodeArgs) -> Result<(), Failure> {
    let out_container = check(&args)?;
    let is_picture_output = out_container.is_for_pictures();
    let mut args = args;
    let texts = TextFiles::take(&mut args)?;
    inputs::count_from_end(&mut args)?;
    let wants_covers = !args.no_video;
    let needs_graph = graph::is_needed(&args);
    // What comes behind all other filters.
    let mut last_filters = Vec::new();
    if let Some(rate) = args.output_frame_rate {
        // Copies keep their pictures, and picture files take the first one of
        // each step.
        let is_kept = args.no_video || args.copies_video();
        if !(is_kept || is_picture_output || out_container.is_sound_only()) {
            last_filters.push(Filter::Fps(rate));
        }
    }

    check_picture_options(&args, out_container)?;
    if args.maps.is_empty() {
        // What the output has no place for is not asked for either, as when
        // only the sound of a film is wanted. Matroska files of sound alone
        // are only told apart by name.
        let is_mka = args.output_format.is_none()
            && args.output.extension().is_some_and(|name| name.eq_ignore_ascii_case("mka"));
        args.no_video |= out_container.is_sound_only() || is_mka;
        args.no_audio |= out_container.is_video_only();
    }
    check_complex(&args)?;
    if args.complex.is_some() {
        // Those of the output come behind all that.
        last_filters.splice(..0, std::mem::take(&mut args.filters));
    }
    if !needs_graph {
        args.filters.append(&mut last_filters);
    }
    let args = args;
    let (mut inputs, mut demuxer) = Inputs::open(&args)?;
    attached::dump(&inputs, &args)?;
    if args.only_dumps {
        return Ok(());
    }
    if out_container == Container::Ffmetadata {
        // The streams have no place in it.
        let mut films = Films::new(&inputs, &mut *demuxer);
        return subtitles::transcode(&args, &texts, &mut films, &[], out_container);
    }
    let complex = args.complex.as_ref();
    let complex = complex.map(|c| Graph::of_complex(&inputs, demuxer.tracks(), c, &args));
    let complex = complex.transpose()?;
    let outlets = complex.as_ref().map_or(&[][..], |graph| &graph.outlets);
    let described = |input: usize, n: usize| texts.stream_info(&inputs, input, n);
    let mut choices = maps::choose(&args.maps, &texts.kinds(&inputs.kinds()), &described)?;
    let subtitles = texts.choose(&mut choices, &inputs, out_container, &args)?;
    let has_others = match &choices {
        Some(choices) => !choices.is_empty(),
        None => {
            // A film whose pictures and sound can't be read has more, and that is said below.
            let is_seen_or_heard = |track: &SkippedTrack| {
                matches!(track.kind, SkippedKind::Video | SkippedKind::Audio)
            };
            let is_text_alone = !subtitles.is_empty()
                && demuxer.tracks().is_empty()
                && !demuxer.skipped().iter().any(is_seen_or_heard);
            let is_left_out = args.no_video && args.no_audio;
            let is_text_wanted = out_container.subtitles().is_some();
            if is_left_out && subtitles.is_empty() && !is_text_wanted {
                return Err(Failure::usage(
                    "`-an` and `-vn` together leave nothing to write: there are no subtitles",
                ));
            }
            !(is_left_out || is_text_alone || is_text_wanted)
                && (!args.inputs.is_empty() || needs_graph)
        }
    };
    if !has_others {
        let mut films = Films::new(&inputs, &mut *demuxer);
        return subtitles::transcode(&args, &texts, &mut films, &subtitles, out_container);
    }
    if out_container.subtitles().is_some() {
        return Err(Failure::unsupported(format!(
            "a file in {out_container} format only holds subtitles, and `-map` chooses more"
        )));
    }
    // What comes out of filters goes by its name, and without one comes first.
    let mut made = made_tracks(outlets, choices.as_deref())?;
    let mut chosen = choices.map(|choices| {
        let number = |choice: &Choice| match choice {
            Choice::Stream(file, n) => Some(inputs.number(*file, *n)),
            Choice::Label(_) => None,
        };
        choices.iter().filter_map(number).collect::<Vec<usize>>()
    });
    if chosen.is_none() {
        let has = |is_video: bool| made.iter().any(|(_, t)| t.codec.is_video() == is_video);
        let wants = [
            !args.no_video && !out_container.is_sound_only() && !has(true),
            !args.no_audio && !has(false),
        ];
        chosen = inputs.best(&*demuxer, wants);
        if chosen.is_none() && complex.is_some() {
            let tracks = demuxer.tracks().iter().enumerate();
            let tracks = tracks.filter(|(_, track)| wants[usize::from(!track.codec.is_video())]);
            chosen = Some(tracks.map(|(number, _)| number).collect());
        }
        if let Some(chosen) = chosen.as_ref().filter(|chosen| !chosen.is_empty()) {
            let names: Vec<String> = chosen.iter().map(|&stream| inputs.name(stream)).collect();
            let all = if args.inputs.len() > 1 { "chooses others" } else { "0 takes all" };
            note!("taking stream {}; -map {all}", names.join(" and "));
        }
    }
    let mut covers = Vec::new();
    if let (true, Some(chosen)) = (wants_covers, &mut chosen) {
        covers = covers::take(&inputs, demuxer.tracks(), chosen, out_container, &args)?;
    }
    // The inputs still look at those from before.
    let mut args = args.clone();
    if let (false, true, CodecSpec::To(_)) =
        (covers.is_empty(), out_container.is_sound_only(), args.video)
    {
        note!("-c:v changes nothing: the cover stays as it is");
        args.video = CodecSpec::Copy;
    }
    check_skipped(&*demuxer, chosen.as_deref(), out_container, &args)?;
    let mut tracks = match &chosen {
        None => demuxer.tracks().to_vec(),
        // The numbers behind these are those of streams that are left out.
        Some(chosen) => chosen.iter().filter_map(|&n| demuxer.tracks().get(n).cloned()).collect(),
    };
    for (place, track) in made.drain(..) {
        tracks.insert(place.min(tracks.len()), track);
    }
    let mut tracks = choose_tracks(&tracks, out_container, &args)?;
    if let Some(graph) = complex {
        drop(demuxer);
        inputs.set_graph(graph);
        demuxer = inputs.demuxer()?;
    } else if needs_graph {
        let all = demuxer.tracks().to_vec();
        drop(demuxer);
        inputs.set_graph(Graph::of_tracks(&inputs, &all, &mut tracks, &args)?);
        demuxer = inputs.demuxer()?;
    }
    texts.renumber(&mut args.maps);
    if needs_graph {
        // The graph does the others.
        args.filters = last_filters;
        args.sound_filters = args.sound_filters.filter(|filters| filters.ordered.is_empty());
    }
    let chosen = Chosen { tracks, container: out_container, wants_covers, covers, subtitles };
    let result = transcode_chosen(args, &inputs, &texts, demuxer, chosen);
    result.map_err(|failure| inputs.failure().unwrap_or(failure))
}

/// What comes out of a `-filter_complex`, each with its place among the tracks
/// of the output.
fn made_tracks(
    outlets: &[Outlet],
    choices: Option<&[Choice]>,
) -> Result<Vec<(usize, Track)>, Failure> {
    let unnamed = outlets.iter().filter(|outlet| outlet.label.is_none());
    let mut made: Vec<_> =
        unnamed.enumerate().map(|(place, outlet)| (place, outlet.track.clone())).collect();
    let first = made.len();
    for (place, choice) in choices.unwrap_or_default().iter().enumerate() {
        let Choice::Label(label) = choice else {
            continue;
        };
        let outlet = outlets.iter().find(|outlet| outlet.label.as_ref() == Some(label));
        let outlet = outlet.ok_or_else(|| {
            Failure::usage(format!(
                "`-map [{label}]`: no filter of a -filter_complex has an output of this name that \
                 no other filter takes"
            ))
        })?;
        if made.iter().any(|(_, track)| track.id == outlet.track.id) {
            return Err(Failure::usage(format!(
                "`-map [{label}]` is there twice; `split` or `asplit` makes two of it"
            )));
        }
        made.push((first + place, outlet.track.clone()));
    }
    let is_left = |outlet: &&Outlet| made.iter().all(|(_, track)| track.id != outlet.track.id);
    if let Some(label) = outlets.iter().find(is_left).and_then(|outlet| outlet.label.as_ref()) {
        return Err(goes_nowhere(label));
    }
    Ok(made)
}

pub fn goes_nowhere(label: &str) -> Failure {
    Failure::usage(format!(
        "`-filter_complex`: `[{label}]` goes nowhere; -map \"[{label}]\" puts it into the output"
    ))
}

/// Refuse options that don't go together with `-filter_complex`.
fn check_complex(args: &TranscodeArgs) -> Result<(), Failure> {
    let Some(complex) = &args.complex else {
        return Ok(());
    };
    let kinds: Vec<Kind> = complex.kinds().collect();
    let is_ordered = args.sound_filters.as_ref().is_some_and(|f| !f.ordered.is_empty());
    let is_copied = |kind| match kind {
        Kind::Video => args.copies_video(),
        _ => args.audio == Some(CodecSpec::Copy),
    };
    let reason = if args.filters.iter().any(Filter::is_timing) {
        "this -vf can't go with -filter_complex; write its filters into that"
    } else if is_ordered {
        "this -af can't go with -filter_complex; write its filters into that"
    } else if kinds.contains(&Kind::Video) && is_copied(Kind::Video) {
        "`copy` is not for pictures that filters make; name a codec with -c:v, such as h264"
    } else if kinds.contains(&Kind::Audio) && is_copied(Kind::Audio) {
        "`copy` is not for sound that filters make; name a codec with -c:a, such as aac"
    } else {
        return Ok(());
    };
    Err(Failure::usage(reason))
}

/// What goes into the output.
struct Chosen {
    tracks: Vec<Track>,
    container: Container,
    wants_covers: bool,
    /// Those that were picture files of their own.
    covers: Vec<covers::Placed>,
    subtitles: Vec<subtitles::Stream>,
}

/// The second half of [`transcode`]. Nobody has read from `demuxer` yet.
fn transcode_chosen(
    mut args: TranscodeArgs,
    inputs: &Inputs,
    texts: &TextFiles,
    mut demuxer: Box<dyn Demuxer>,
    chosen: Chosen,
) -> Result<(), Failure> {
    let Chosen { mut tracks, container: out_container, wants_covers, covers, subtitles } = chosen;
    let is_picture_output = out_container.is_for_pictures();
    let open = || inputs.demuxer();
    if !(is_picture_output || registry::writes_raw_video(out_container)) {
        if let Some(codec) = usual_video(&tracks, out_container, &args)? {
            note!("the pictures become {}; -c:v chooses another codec", codec.name());
            args.video = CodecSpec::To(codec);
        }
        let has_pictures = tracks.iter().any(|track| matches!(track.kind, TrackKind::Video { .. }));
        if !has_pictures && !tracks.is_empty() {
            if args.is_video_named && args.video != CodecSpec::Copy && !args.no_video {
                note!("-c:v changes nothing: there are no pictures to encode");
            }
            args.video = CodecSpec::Copy;
        }
    }
    let is_converted = args.video != CodecSpec::Copy || is_picture_output;
    if let (Some(shape), true) = (args.picture_shape, is_converted) {
        args.filters.push(Filter::PictureShape(Some(shape)));
    }
    let args = &args;
    let mut files = Vec::with_capacity(tracks.len());
    let mut places = Vec::with_capacity(tracks.len());
    for track in &mut tracks {
        let place = demuxer.tracks().iter().position(|t| t.id == track.id);
        let place = place.expect("it is one of them");
        let file = inputs.file_of(place);
        places.push(place);
        files.push(file);
        if graph::maker(track.id).is_some() {
            continue;
        }
        if inputs.is_endless(file) {
            return Err(inputs::endless(inputs.args_of(file)));
        }
        if let (TrackKind::Video { display, .. }, true) = (&mut track.kind, is_converted) {
            if args.inputs[file].stays_turned {
                display.rotation = Rotation::None;
            }
        }
        let in_container = inputs.container(file);
        if !registry::can_read(in_container, track.codec) {
            return Err(Failure::unsupported(format!(
                "this build cannot read {} from {in_container}",
                track.codec.name()
            )));
        }
    }
    inputs.check_end(&tracks)?;

    let infos = subtitles::infos(&subtitles);
    let contents = Contents { tracks: &tracks, places: &places, subtitles: &infos, covers };
    let mut about = args.about.settle(inputs, contents, args, out_container)?;
    about.covers.retain(|_| wants_covers);
    let infos = about.tracks.split_off(tracks.len());
    // From here on packets are read.
    let cues = texts.read(&subtitles, &mut Films::new(inputs, &mut *demuxer), args)?;

    let mut args = args.clone();
    if is_converted {
        let rate = rate_to_fill(&args, inputs, &tracks, &files, out_container)?;
        args.filters.extend(rate.map(Filter::Fps));
    }
    let args = &args;

    let mut window = Window::default();
    // Picture files count for themselves.
    let is_counted = inputs.joined().is_some() || inputs.containers().next() != Some(Container::Image);
    let is_counted = is_counted && !is_picture_output;
    let limits = Limits {
        pictures: args
            .pictures
            .count
            .filter(|_| is_counted)
            .map(|count| (count, filters::rate_of(&args.filters))),
        shortest: args.shortest,
        // With a number of pictures, those are the ones to see.
        can_hide: out_container == Container::Mp4
            && !args.fragmented
            && args.pictures.count.is_none(),
    };
    // Pictures at the start can be there only for others to build on.
    let hides_pictures = tracks.iter().any(|track| {
        matches!(track.kind, TrackKind::Video { .. }) && !demuxer.audible(track.id).from.is_zero()
    });
    let has_limits = limits.shortest
        || limits.pictures.is_some()
        || hides_pictures
        || inputs.joined().is_some();
    let has_limits = has_limits || inputs.stated_end().is_some();
    let all = Duration::ZERO..inputs.stated_end().unwrap_or(Duration::MAX);
    // Together the inputs are cut already.
    let cut = args.cut().filter(|_| inputs.joined().is_none() || args.inputs.len() > 1);
    let cut = cut.or(inputs.joined().map(|_| args.output_part.range()));
    if let Some(cut) = cut.or(has_limits.then_some(all)) {
        let mut wanted = Vec::with_capacity(tracks.len());
        for (track, &input) in tracks.iter().zip(&files) {
            let usage = use_of(track, &tracks, out_container, args)?;
            wanted.push(Wanted { track: track.clone(), usage, input });
        }
        // The one with the least exact times counts.
        let is_rounded = |c: &Container| matches!(c, Container::Matroska | Container::WebM);
        let container = inputs.containers().find(is_rounded).or(inputs.containers().next());
        // What filters make has exact times.
        let container = container.unwrap_or(Container::Mp4);
        window = Window::find(&mut *demuxer, cut, container, &wanted, inputs.joined(), limits)?;
        // The old demuxer goes before the new one comes: either can hold its
        // own copy of every packet.
        drop(demuxer);
        demuxer = Box::new(CutDemuxer::new(open()?, &window));
    } else if filters::rate_of(&args.filters).is_some() {
        // The pictures come at even steps from where everything starts.
        window = Window::whole(&mut *demuxer)?;
        drop(demuxer);
        demuxer = open()?;
    }
    let open = || -> Result<Box<dyn Demuxer>, Failure> {
        let demuxer = open()?;
        Ok(if window.is_cut() { Box::new(CutDemuxer::new(demuxer, &window)) } else { demuxer })
    };
    // For the last time, by when a demuxer may be left that nobody has read
    // from. Until then only the start of a pipe is seen.
    let open_all = |unused: Option<Box<dyn Demuxer>>| match (inputs.go_on()?, unused) {
        (Some(demuxer), _) => Ok(demuxer),
        (None, unused) => match (inputs.last_demuxer()?, unused) {
            // Without a graph any demuxer gives everything.
            (Some(demuxer), _) if window.is_cut() => {
                Ok(Box::new(CutDemuxer::new(demuxer, &window)) as Box<dyn Demuxer>)
            }
            (Some(demuxer), _) | (None, Some(demuxer)) => Ok(demuxer),
            (None, None) => open(),
        },
    };

    if is_picture_output {
        // A GIF file takes two readings, for which all of it has to be there.
        let demuxer = open_all(Some(demuxer))?;
        let open = || open_all(None);
        return transcode_to_pictures(demuxer, open, &tracks, out_container, args, &window);
    }
    match args.video {
        CodecSpec::RawVideo => transcode_to_raw(
            demuxer,
            open_all,
            files.iter().all(|&file| inputs.has_times(file)),
            &tracks,
            out_container,
            args,
            &window,
        ),
        // AV1 is refused later, with a word on how to get it.
        CodecSpec::To(codec)
            if !(VideoStage::CODECS.contains(&codec) || Stills::CODECS.contains(&codec))
                && !matches!(codec, Codec::Av1 | Codec::RawVideo(_)) =>
        {
            Err(Failure::unsupported(format!(
                "no {} encoder in this build; encoders: {}",
                codec.name(),
                encoders_in_this_build()
            )))
        }
        CodecSpec::Copy | CodecSpec::To(_) => {
            let has_seen_all = !inputs.is_going_on();
            let part = if window.is_cut() { window.from..window.to } else { Duration::ZERO..Duration::MAX };
            let subtitles = subtitles::settle(cues, &subtitles, infos, &part)?;
            let target = Target { tracks, container: out_container, about, subtitles };
            convert(demuxer, open_all, has_seen_all, target, args, &window)
        }
    }
}

/// A rate for pictures that don't come at an even one, if the output needs that: files
/// of bare pictures have no times, so that a film would run too fast there.
fn rate_to_fill(
    args: &TranscodeArgs,
    inputs: &Inputs,
    tracks: &[Track],
    files: &[usize],
    container: Container,
) -> Result<Option<(u32, u32)>, Failure> {
    let mpeg = match args.video {
        CodecSpec::To(Codec::Mpeg1Video) => Some(true),
        CodecSpec::To(Codec::Mpeg2Video) => Some(false),
        _ => None,
    };
    // Players of MPEG-1 and MPEG-2 go by the rate that the pictures say they have.
    let has_no_times = mpeg.is_some() || matches!(
        container,
        Container::Image
            | Container::ImagePipe
            | Container::AnnexB
            | Container::Y4m
            | Container::RawVideo
    );
    let is_one = args.pictures.count == Some(1);
    let is_wanted = args.has_even_pictures.unwrap_or(has_no_times && !is_one);
    if !is_wanted || filters::rate_of(&args.filters).is_some() || args.output_frame_rate.is_some() {
        return Ok(None);
    }
    let video = tracks.iter().zip(files);
    let mut video = video.filter(|(track, _)| matches!(track.kind, TrackKind::Video { .. }));
    let Some((video, &file)) = video.next() else {
        return Ok(None);
    };
    // Animations have pictures of any length, and each of them counts.
    let is_film = !matches!(
        video.codec,
        Codec::Gif | Codec::Png | Codec::Webp | Codec::Bmp | Codec::Still(_) | Codec::RawVideo(_)
    );
    if !is_film || graph::maker(video.id).is_some() || inputs.is_going_on() {
        return Ok(None);
    }
    if !inputs.has_times(file) || inputs.container(file) == Container::Image {
        return Ok(None);
    }
    let range = args.cut().unwrap_or(Duration::ZERO..Duration::MAX);
    // Packets are not in the order of their times.
    let enough = range.end.saturating_add(Duration::from_secs(2));
    let mut times = Times::default();
    let mut demuxer = inputs.demuxer()?;
    while let Some(packet) = demuxer.read_packet_if(&mut |_| false)? {
        if packet.track != video.id {
            continue;
        }
        if packet.pts > enough {
            break;
        }
        if range.contains(&packet.pts) {
            times.add(packet.pts);
        }
    }
    let stated = Stated::of(video).frame_rate;
    let rate = times.rate_to_fill(stated);
    let Some(is_mpeg1) = mpeg else { return Ok(rate) };
    // Theirs is one of a table.
    let own = rate.unwrap_or_else(|| times.frame_rate(stated));
    if FrameRate::exactly(own, is_mpeg1).is_some() {
        return Ok(rate);
    }
    Ok(Some(FrameRate::nearest(own, true)))
}

/// What pictures become when nobody named a codec, and the output can't hold
/// them as they are or an option says how they are to be changed.
fn usual_video(
    tracks: &[Track],
    container: Container,
    args: &TranscodeArgs,
) -> Result<Option<Codec>, Failure> {
    let holder = args.packet_container(container);
    let video = tracks.iter().find(|track| matches!(track.kind, TrackKind::Video { .. }));
    // Without a name, tests of the pictures are made on what they decode to.
    let Some(video) = video.filter(|_| !args.is_video_named && !container.is_for_tests()) else {
        return Ok(None);
    };
    let is_mpeg = matches!(holder, Container::MpegPs | Container::MpegVideo);
    let scale = args.pictures.scale.filter(|_| is_mpeg).map(|_| "-q:v");
    let change = args.picture_change().or(scale);
    // What cameras and archives keep in MOV files, and the pictures of DVDs, few
    // players know in an MP4.
    let is_rare = matches!(
        video.codec,
        Codec::ProRes | Codec::FFV1 | Codec::Mpeg1Video | Codec::Mpeg2Video | Codec::Mjpeg | Codec::Png
    );
    let is_for_players = args.output.extension().is_some_and(|name| {
        ["mp4", "m4v", "3gp", "3g2", "f4v"].iter().any(|known| name.eq_ignore_ascii_case(known))
    });
    // And few that read MPEG programme streams expect anything but MPEG video.
    let is_new = is_mpeg && matches!(video.codec, Codec::H264 | Codec::H265);
    let is_odd = is_rare && is_for_players || is_new;
    if change.is_none() && registry::can_write(holder, video.codec) && !is_odd {
        return Ok(None);
    }
    if is_mpeg {
        let is_first = args.programme.is_mpeg1(&args.output);
        return Ok(Some(if is_first { Codec::Mpeg1Video } else { Codec::Mpeg2Video }));
    }
    let mut encoders = VideoStage::CODECS.iter().copied();
    match (encoders.find(|&codec| registry::can_write(holder, codec)), change) {
        (None, Some(flag)) => Err(Failure::unsupported(format!(
            "`{flag}` needs pictures that are encoded anew, and this build has no encoder for \
             {container} files; encoders: {}",
            encoders_in_this_build()
        ))),
        (codec, _) => Ok(codec),
    }
}

/// Whether a track of the input is copied. Only the first video track is ever
/// converted.
fn use_of(
    track: &Track,
    tracks: &[Track],
    container: Container,
    args: &TranscodeArgs,
) -> Result<Use, Failure> {
    let is_video = |track: &&Track| matches!(track.kind, TrackKind::Video { .. });
    let is_copied = if container.is_for_pictures()
        || registry::writes_raw_video(container)
    {
        false
    } else if is_video(&track) {
        let first = tracks.iter().find(is_video).map(|track| track.id);
        args.video == CodecSpec::Copy || first != Some(track.id)
    } else {
        target_codec(args, container, track)?.is_none()
    };
    let trims = can_trim_sound(container, args);
    Ok(if is_copied { Use::Copy { trims } } else { Use::Decode })
}

/// Refuse filters where no picture is decoded.
fn check_filters(args: &TranscodeArgs, output: Container) -> Result<(), Failure> {
    let is_picture_output = output.is_for_pictures();
    let reason = if args.filters.is_empty() {
        return Ok(());
    } else if args.no_video {
        "`-vn` leaves out the pictures that `-vf` and `-s` are for".to_string()
    } else if output.is_sound_only() {
        format!("`-vf` and `-s` are for pictures, and a {output} file only holds sound")
    } else if args.copies_video() && !is_picture_output {
        "`-vf` and `-s` change the pictures, which `copy` leaves as they are; name a codec with \
         -c:v, such as h264"
            .to_string()
    } else {
        return Ok(());
    };
    Err(Failure::usage(reason))
}

/// Refuse options for picture files where the output is none.
fn check_picture_options(args: &TranscodeArgs, output: Container) -> Result<(), Failure> {
    let pictures = &args.pictures;
    let wrong = [
        (
            output != Container::Image && pictures.output_start.is_some(),
            "`-start_number` is for picture files",
        ),
        (
            !matches!(output, Container::Gif | Container::Webp) && pictures.repeats.is_some(),
            "`-loop` after -i is for .gif and .webp",
        ),
        (
            (args.no_video || output.is_sound_only()) && pictures.count.is_some(),
            "`-frames:v` counts pictures, and there are none in the output",
        ),
    ];
    if let Some((_, message)) = wrong.into_iter().find(|(is_wrong, _)| *is_wrong) {
        return Err(Failure::usage(message));
    }
    let format = ImageFormat::from_path(&args.output).filter(|_| output.is_for_pictures());
    if output == Container::Webp || format == Some(ImageFormat::Webp) {
        return Ok(());
    }
    if pictures.lossless == Some(true) {
        note!("`-lossless` is for .webp files and changes nothing here");
    }
    let with_scale = [Codec::Mjpeg, Codec::Mpeg4, Codec::Mpeg2Video, Codec::Mpeg1Video];
    let has_scale = with_scale.map(CodecSpec::To).contains(&args.video)
        || !args.is_video_named && matches!(output, Container::MpegPs | Container::MpegVideo);
    if !has_scale && output != Container::Image && pictures.scale.is_some() {
        note!(
            "`-q:v` is for JPEG pictures and MPEG-1, -2 and -4 and changes nothing here; the quality of \
             video is -crf"
        );
    }
    Ok(())
}

/// The tracks that go into the output.
fn choose_tracks(
    tracks: &[Track],
    out_container: Container,
    args: &TranscodeArgs,
) -> Result<Vec<Track>, Failure> {
    let is_sound = |track: &&Track| matches!(track.kind, TrackKind::Audio { .. });
    if let (true, CodecSpec::To(codec)) = (out_container.is_sound_only(), args.video) {
        return Err(Failure::unsupported(format!(
            "a file in {out_container} format only holds sound; leave out -c:v {}",
            codec.name()
        )));
    }
    let only_sound = args.no_video || out_container.is_sound_only();
    if only_sound && !tracks.iter().any(|track| is_sound(&track)) {
        return Err(Failure::unsupported(match args.maps.is_empty() {
            true => "the input has no sound",
            false => "`-map` chooses no sound",
        }));
    }
    // Pictures have no sound, and nobody expects any.
    let holds_sound = !out_container.is_for_pictures();
    let mut chosen: Vec<Track> = tracks
        .iter()
        .filter(|track| if is_sound(track) { !args.no_audio && holds_sound } else { !args.no_video })
        .cloned()
        .collect();
    if chosen.is_empty() {
        if out_container.is_video_only() {
            return Err(Failure::unsupported("the input has no pictures"));
        }
        return Err(Failure::unsupported(match (args.maps.is_empty(), tracks.is_empty()) {
            (true, true) => "the input has neither pictures nor sound that can be read",
            (true, false) if args.no_video => "the input only has pictures, and -vn leaves them out",
            (true, false) => "the input only has sound, and -an leaves it out",
            (false, true) => "nothing of what `-map` chooses can be read",
            (false, false) => "`-map` chooses only what is left out",
        }));
    }
    let kind = if out_container.is_sound_only() { "sound" } else { "video" };
    if out_container.is_sound_only() || out_container.is_video_only() {
        let fits = |track: &Track| is_sound(&track) == out_container.is_sound_only();
        // Only `-map` can have chosen these.
        if let Some(other) = chosen.iter().find(|track| !fits(track)) {
            return Err(Failure::unsupported(format!(
                "a file in {out_container} format only holds {kind}, and `-map` chooses track {} \
                 ({}) too",
                other.id.0,
                other.codec.name()
            )));
        }
        for track in chosen.drain(1..) {
            caution!(
                "leaving out track {} ({}): a file in {out_container} format holds one {kind} \
                 track",
                track.id.0,
                track.codec.name()
            );
        }
    }
    Ok(chosen)
}

// ------------------------------------------------------------------- plumbing

/// The rate adjacent timestamps are stamped at: an explicit `-r`, else the
/// Annex B SPS VUI timing when the stream declares one, else the historical
/// 25 fps default.
pub fn resolve_input_frame_rate(
    container: Container,
    input: &Source,
    explicit: Option<(u32, u32)>,
) -> Result<(u32, u32), Failure> {
    if let (None, Container::AnnexB) = (explicit, container) {
        return Ok(stated_rate(annexb_frame_rate(&input.read_all()?)));
    }
    Ok(explicit.unwrap_or((DEFAULT_FRAME_RATE, 1)))
}

/// What the parameter sets of an elementary stream state.
fn annexb_frame_rate(stream: &[u8]) -> Option<(u32, u32)> {
    if mpeg4::is_stream(stream) {
        mpeg4::frame_rate(stream)
    } else if hevc_annexb::detect_codec(stream) == Codec::H265 {
        hevc_info::frame_timing_from_extra_data(&hevc_annexb::parameter_sets(stream))
    } else {
        h264_frame_rate(&annexb::parameter_sets(stream))
    }
}

pub fn open_demuxer(
    container: Container,
    args: &InputArgs,
    input: &Source,
    frame_rate: (u32, u32),
) -> Result<Box<dyn Demuxer>, Failure> {
    let all = || input.read_all();
    let samples = |codec| {
        // As in ffmpeg when nothing is said.
        let channels = args.channels.unwrap_or(1);
        let rate = args.sample_rate.unwrap_or(44_100);
        WavDemuxer::bare(input.clone(), codec, channels, rate).map(boxed)
    };
    let opened: Result<Box<dyn Demuxer>, Error> = match container {
        // These read the file as they go. WebM is a Matroska profile; the same
        // element walk reads both.
        Container::Matroska | Container::WebM => {
            MkvDemuxer::from_source(input.clone()).map(boxed)
        }
        Container::Mp4 => Mp4Demuxer::from_source(input.clone()).map(boxed),
        Container::MpegTs => TsDemuxer::from_source(input.clone()).map(boxed),
        Container::MpegPs => PsDemuxer::from_source(input.clone()).map(boxed),
        Container::MpegVideo => MpegVideoDemuxer::from_source(input.clone()).map(boxed),
        Container::Wav => WavDemuxer::from_source(input.clone()).map(boxed),
        Container::Aiff => AiffDemuxer::from_source(input.clone()).map(boxed),
        Container::Ogg => OggDemuxer::from_source(input.clone()).map(boxed),
        Container::Ivf => IvfReader::from_source(input.clone()).map(boxed),
        Container::Avi => AviDemuxer::from_source(input.clone()).map(boxed),
        Container::Flv => FlvDemuxer::from_source(input.clone()).map(boxed),
        Container::AnnexB => {
            all().and_then(|data| AnnexBDemuxer::with_rate(&data, frame_rate)).map(boxed)
        }
        // The segments are found from where the playlist is.
        Container::Hls | Container::Dash => HlsDemuxer::open(&args.path).map(boxed),
        Container::Flac => all().and_then(FlacDemuxer::from_bytes).map(boxed),
        Container::Mp3 => all().and_then(MpegAudioDemuxer::from_bytes).map(boxed),
        Container::Adts => all().and_then(AdtsDemuxer::from_bytes).map(boxed),
        Container::Ac3 => all().and_then(Ac3Demuxer::from_bytes).map(boxed),
        Container::Dts => all().and_then(DtsDemuxer::from_bytes).map(boxed),
        Container::Gif => all().and_then(|data| GifDemuxer::new(&data)).map(boxed),
        Container::Webp => all().and_then(|data| WebpDemuxer::new(&data)).map(boxed),
        Container::Srt | Container::WebVtt | Container::Ass => {
            let format = container.subtitles().expect("it is a file of them");
            all().and_then(|data| SubtitleDemuxer::new(format, &data)).map(boxed)
        }
        Container::Ffmetadata => all().and_then(|data| FfmetadataDemuxer::new(&data)).map(boxed),
        Container::Null | Container::Checksum(_) => {
            Err(Error::Demux(format!("nothing can be read from `{container}`")))
        }
        // Opened by name, since there can be more than one.
        Container::Image => Err(Error::Demux("picture files are opened by name".into())),
        Container::ImagePipe => PictureStreamDemuxer::new(input.clone(), frame_rate).map(boxed),
        Container::Y4m => RawVideoDemuxer::y4m(input.clone()).map(boxed),
        Container::RawVideo => {
            let size = args.size.ok_or_else(|| {
                Failure::usage(
                    "raw video doesn't say how large its pictures are; put -s WIDTHxHEIGHT before \
                     -i, and -pix_fmt if they are not yuv420p",
                )
            })?;
            let format = args.pixel_format.unwrap_or(PixelFormat::Yuv420p);
            RawVideoDemuxer::bare(input.clone(), format, size, frame_rate).map(boxed)
        }
        Container::Pcm(format) => samples(Codec::Pcm(format)),
        Container::G711(law) => samples(law.codec()),
    };
    opened.map_err(Failure::from_input)
}

fn boxed<D: Demuxer + 'static>(demuxer: D) -> Box<dyn Demuxer> {
    Box::new(demuxer)
}

pub fn input_container(
    input: &Source,
    path: &Path,
    forced: Option<Container>,
) -> Result<Container, Failure> {
    if let Some(c) = forced {
        return Ok(c);
    }
    let mut start = input.read_up_to(0, 1 << 20)?;
    if start.starts_with(b"ID3") {
        // What the file is stands behind this tag, which can hold pictures of
        // any size.
        start = input.read_all()?;
    }
    let is_pipe = path == Path::new(STDIN) || std::fs::metadata(path).is_ok_and(|about| !about.is_file());
    let as_stream = |container| match container {
        // By name there is one file, and through a pipe there may be more.
        Container::Image if is_pipe => Container::ImagePipe,
        container => container,
    };
    probe::probe(&start, Some(path)).map(as_stream).map_err(|_| {
        Failure::new(
            EXIT_ERROR,
            format!(
                "could not identify the container in '{}'; force it with -f FORMAT",
                path.display()
            ),
        )
    })
}

pub fn output_container(args: &TranscodeArgs) -> Result<Container, Failure> {
    if let Some(c) = args.output_format {
        return Ok(c);
    }
    probe::container_from_path(&args.output).ok_or_else(|| {
        Failure::new(
            EXIT_USAGE,
            format!(
                "'{}' has no recognised extension; name the format with -f",
                args.output.display()
            ),
        )
    })
}

/// Raw video and YUV4MPEG2 only go together: no other container here holds
/// raw pictures, and it holds nothing else.
fn check_raw_video(video: CodecSpec, container: Container) -> Result<(), Failure> {
    match (video == CodecSpec::RawVideo, registry::writes_raw_video(container)) {
        (true, false) => Err(Failure::unsupported(format!(
            "this build cannot write rawvideo into {container}; \
             name the output .y4m or .yuv, or add -f y4m or -f rawvideo after the input"
        ))),
        (false, true) => Err(Failure::unsupported(format!(
            "a file in {container} format only holds raw video, which is -c:v rawvideo"
        ))),
        _ => Ok(()),
    }
}

/// Refuse to silently drop a picture or sound track, and report tracks
/// that are left out: those that are neither, and sound for which the output
/// has no place next to the track it gets.
fn check_skipped(
    demuxer: &dyn Demuxer,
    chosen: Option<&[usize]>,
    out_container: Container,
    args: &TranscodeArgs,
) -> Result<(), Failure> {
    let is_chosen = |number: usize| chosen.is_none_or(|chosen| chosen.contains(&number));
    let has_sound = demuxer
        .tracks()
        .iter()
        .enumerate()
        .any(|(n, track)| is_chosen(n) && matches!(track.kind, TrackKind::Audio { .. }));
    let first = demuxer.tracks().len();
    let skipped = demuxer.skipped().iter().enumerate();
    for (_, track) in skipped.filter(|(n, _)| is_chosen(first + n)) {
        match track.kind {
            SkippedKind::Other => {
                // Only those of a pipe that goes on are here.
                let is_subtitle = ["S_", "D_WEBVTT"].iter().any(|s| track.format.starts_with(s));
                let reason = if is_subtitle {
                    "subtitles are read from files, not from a pipe that goes on"
                } else {
                    "not video or audio"
                };
                caution!("leaving out track {} ({}): {reason}", track.id, track.format);
            }
            // They go along as what they are, and not as a track.
            SkippedKind::Chapters => {}
            SkippedKind::Audio if args.no_audio => {}
            SkippedKind::Audio if out_container.is_sound_only() && has_sound => {
                caution!(
                    "leaving out track {} ({}): a {out_container} file holds one sound track",
                    track.id, track.format
                );
            }
            SkippedKind::Audio if args.no_video => {
                return Err(Failure::unsupported(format!(
                    "cannot read the {} audio track",
                    track.format
                )));
            }
            SkippedKind::Audio => {
                return Err(Failure::unsupported(format!(
                    "cannot copy the {} audio track; add -an to leave the sound out",
                    track.format
                )));
            }
            SkippedKind::Video if args.no_video => {}
            SkippedKind::Video => {
                return Err(Failure::unsupported(format!(
                    "cannot read the {} video track, only H.264, H.265, AV1, VP8 and VP9; \
                     add -vn to leave the pictures out",
                    track.format
                )));
            }
        }
    }
    Ok(())
}

/// Says on stderr that a track asks for a turn that cannot be carried.
pub fn warn_unsupported_rotation(track: &Track) {
    if let TrackKind::Video { display, .. } = track.kind {
        if display.rotation == Rotation::Unsupported {
            caution!(
                "track {}: only turns of 90, 180 and 270 degrees are supported; \
                 keeping the picture as stored",
                track.id.0
            );
        }
    }
}

/// Says on stderr that players will show a copied track as it is stored.
pub fn warn_lost_rotation(track: &Track, output: Container) {
    if let TrackKind::Video { display, .. } = track.kind {
        if !matches!(display.rotation, Rotation::None | Rotation::Unsupported) {
            caution!(
                "track {}: a file in {output} format cannot say that the pictures are turned; \
                 add -c:v h264 to turn the pictures themselves",
                track.id.0
            );
        }
    }
}

pub fn check_writable(container: Container, codec: Codec) -> Result<(), Failure> {
    if registry::can_write(container, codec) {
        return Ok(());
    }
    if let Codec::RawVideo(_) = codec {
        return Err(Failure::unsupported(format!(
            "the input has raw pictures, which {container} doesn't hold; name a codec with -c:v, \
             such as h264"
        )));
    }
    let name = codec.name();
    let advice = if registry::can_write(Container::Matroska, codec) {
        let flag = if codec.is_video() { "-vn" } else { "-an" };
        format!("a .mkv file can hold it, and {flag} leaves it out")
    } else {
        "run `liteenc formats`".into()
    };
    Err(Failure::unsupported(format!("this build cannot write {name} into {container}; {advice}")))
}

/// An input that was opened, but not read yet.
pub enum Opened {
    File(Source),
    /// Whatever can only be read once.
    Pipe(Pipe),
}

pub fn open_file(path: &Path) -> std::io::Result<File> {
    if path == Path::new(STDIN) { standard_input() } else { File::open(path) }
}

pub fn open_input(input: &InputArgs) -> Result<Opened, Failure> {
    let path = &input.path;
    if let Some(share) = &input.share {
        return Ok(Opened::Pipe(Pipe::new(share.open())));
    }
    if images::is_numbered(path) {
        return Ok(Opened::File(bytes::Bytes::new().into()));
    }
    let opened = open_file(path).and_then(|file| {
        if is_plain_file(&file)? {
            return Source::from_file(file).map(Opened::File);
        }
        Ok(Opened::Pipe(Pipe::new(file)))
    });
    opened.map_err(|error| cannot_read(path, &error))
}

pub fn cannot_read(path: &Path, error: &std::io::Error) -> Failure {
    Failure::new(EXIT_ERROR, format!("cannot read '{}': {error}", path.display()))
}

pub fn cannot_write(path: &Path, error: &std::io::Error) -> Failure {
    Failure::new(EXIT_ERROR, format!("cannot write '{}': {error}", path.display()))
}

/// The input, all of it if it comes through a pipe.
pub fn read_input(input: &InputArgs) -> Result<Source, Failure> {
    match open_input(input)? {
        Opened::File(source) => Ok(source),
        Opened::Pipe(pipe) => pipe.whole().map_err(|error| cannot_read(&input.path, &error)),
    }
}

/// Refuse to clobber an existing output unless `-y` said to.
///
/// Racy against another process by nature, so it is a courtesy check, not a
/// lock — the same guarantee ffmpeg's prompt gives.
///
/// Never write over the input, whatever `-y` says: it is still being read
/// while the output is written.
fn check_output_free(args: &TranscodeArgs) -> Result<(), Failure> {
    // Writing to a pipe or a device overwrites nothing.
    let is_nowhere = args.is_to_stdout() || args.output_format == Some(Container::Null);
    if !args.overwrite && !is_nowhere && args.output.is_file() {
        return Err(Failure::output_exists(&args.output));
    }
    if args.inputs.iter().any(|input| is_same_file(&input.path, &args.output)) {
        return Err(Failure::usage("input and output are the same file"));
    }
    for (number, part) in args.tee.iter().enumerate() {
        let is_named_before = |one: &tee::Part| is_same_place(&one.args.output, &part.args.output);
        if args.tee[..number].iter().any(is_named_before) {
            return Err(Failure::usage(format!("two outputs of `tee` are '{}'", part.args.output_name())));
        }
        let (inputs, overwrite) = (args.inputs.clone(), args.overwrite);
        check_output_free(&TranscodeArgs { inputs, overwrite, ..(*part.args).clone() })?;
    }
    Ok(())
}

/// Whether two outputs would write one file, which need not be there yet.
pub fn is_same_place(one: &Path, other: &Path) -> bool {
    let place = |path: &Path| std::path::absolute(path).ok();
    one == other || place(one).is_some_and(|path| Some(path) == place(other)) || is_same_file(one, other)
}

/// What the shell connected, as it is. Opening `/dev/stdin` or `/dev/stdout`
/// instead would start a file at its beginning, and fail for a socket.
#[cfg(unix)]
fn standard_input() -> std::io::Result<File> {
    use std::os::fd::AsFd;
    std::io::stdin().as_fd().try_clone_to_owned().map(File::from)
}

#[cfg(unix)]
fn standard_output() -> std::io::Result<File> {
    use std::os::fd::AsFd;
    std::io::stdout().as_fd().try_clone_to_owned().map(File::from)
}

#[cfg(windows)]
fn standard_input() -> std::io::Result<File> {
    use std::os::windows::io::AsHandle;
    std::io::stdin().as_handle().try_clone_to_owned().map(File::from)
}

#[cfg(windows)]
fn standard_output() -> std::io::Result<File> {
    use std::os::windows::io::AsHandle;
    std::io::stdout().as_handle().try_clone_to_owned().map(File::from)
}

/// The same for two names that are there. The standard library has no number of
/// a file on Windows. But while somebody has a file open and lets nobody else
/// write, it can't be opened for that by any of its names.
#[cfg(windows)]
fn is_same_on_disk(one: &Path, other: &Path) -> bool {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    // This changes nothing in the file.
    let open_to_write = || File::options().write(true).open(other);
    if open_to_write().is_err() {
        return false;
    }
    let Ok(_held) = File::options().read(true).share_mode(FILE_SHARE_READ).open(one) else {
        return false;
    };
    open_to_write().is_err_and(|error| error.raw_os_error() == Some(ERROR_SHARING_VIOLATION))
}

/// Whether both names lead to one file, through links as well.
pub fn is_same_file(one: &Path, other: &Path) -> bool {
    let (Ok(one), Ok(other)) = (one.canonicalize(), other.canonicalize()) else {
        return false;
    };
    // Devices such as a terminal may well be both.
    if !one.is_file() {
        return false;
    }
    #[cfg(unix)]
    if let (Ok(one), Ok(other)) = (one.metadata(), other.metadata()) {
        use std::os::unix::fs::MetadataExt;
        return (one.dev(), one.ino()) == (other.dev(), other.ino());
    }
    #[cfg(windows)]
    if is_same_on_disk(&one, &other) {
        return true;
    }
    one == other
}

pub fn create_output(args: &TranscodeArgs) -> Result<File, Failure> {
    let file = if args.is_to_stdout() {
        standard_output()
    } else {
        // To move an MP4's packets behind its index they have to be read back.
        File::options()
            .read(args.index_first)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&args.output)
    };
    file.map_err(|error| cannot_write(&args.output, &error))
}

/// ffmpeg-style one-line summary, on stderr so it never pollutes a pipeline
/// that is reading `probe` output.
pub fn report(container: Container, args: &TranscodeArgs, packets: u64, bytes: u64) {
    let size = format_size(bytes);
    if !args.tee.is_empty() {
        let names: Vec<_> = args.tee.iter().map(|part| part.args.output_name().to_string()).collect();
        note!("Output #{}, tee, to '{}': {packets} packets, {size}", args.number, names.join("|"));
        return;
    }
    note!("Output #{}, {container}, to '{}': {packets} packets, {size}", args.number, args.output_name());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_are_formatted_like_ffprobe() {
        assert_eq!(format_timestamp(Duration::ZERO), "00:00:00.000");
        assert_eq!(format_timestamp(Duration::from_millis(136)), "00:00:00.136");
        assert_eq!(format_timestamp(Duration::from_secs(3_723)), "01:02:03.000");
    }

    #[test]
    fn sizes_step_through_binary_units() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(2048), "2.0 KiB");
        assert_eq!(format_size(3 << 20), "3.0 MiB");
    }

    #[test]
    fn average_fps_needs_at_least_two_packets_and_a_span() {
        let mut stats = StreamStats::default();
        assert_eq!(stats.average_fps(), None);

        for i in 0..4u64 {
            stats.add(Duration::from_millis(i * 1000 / 22), 10);
        }
        assert_eq!(stats.packets, 4);
        assert_eq!(stats.bytes, 40);
        // Three intervals across the 136 ms to the last packet's PTS.
        let fps = stats.average_fps().unwrap();
        assert!((fps - 22.0).abs() < 0.5, "expected ~22 fps, got {fps}");
    }

    #[test]
    fn unsupported_write_targets_get_the_unsupported_exit_code() {
        let failure = check_writable(Container::AnnexB, Codec::Vp9).unwrap_err();
        assert_eq!(failure.code, EXIT_UNSUPPORTED);
        assert!(failure.message.contains("annexb"), "{}", failure.message);

        assert!(check_writable(Container::Matroska, Codec::H264).is_ok());
    }
}
