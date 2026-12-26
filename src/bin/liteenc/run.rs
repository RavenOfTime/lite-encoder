//! What each `liteenc` subcommand actually does.
//!
//! Every path here funnels through the same few library pieces: sniff the
//! container ([`lite_encoder::probe`]), open a [`Demuxer`], ask the
//! [`registry`] whether the requested `(container, codec)` pair is something
//! this build can do, and write through a muxer. Anything the registry says no
//! to fails before a single byte is written.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use lite_encoder::codec::flac::metadata;
use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h265::{annexb as hevc_annexb, info as hevc_info};
use lite_encoder::demux::{
    AdtsDemuxer, AnnexBDemuxer, Demuxer, FlacDemuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer,
    HlsDemuxer, SkippedKind, TsDemuxer, WavDemuxer,
};
use lite_encoder::media::{Codec, Colour, Packet, Rotation, Track, TrackKind};
use lite_encoder::probe::{self, Container};
use lite_encoder::{registry, Error};

use crate::args::{CodecSpec, Command, ProbeArgs, TranscodeArgs};
use crate::audio::{codec_names, target_codec, SoundDecoder, SoundEncoder};
use crate::convert::convert;
use crate::cut::{CutDemuxer, Limits, Use, Window};
use crate::encode::VideoStage;
use crate::filters::{self, Filter};
use crate::images::{self, transcode_to_pictures, GifDemuxer, PictureDemuxer};
use crate::maps;
use crate::output::can_trim_sound;
use crate::raw::transcode_to_raw;
use crate::video::VideoDecoder;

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
    fn new(code: i32, message: impl Into<String>) -> Self {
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
            println!("{}", crate::args::USAGE);
            Ok(())
        }
        Command::Version => {
            println!("liteenc {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Formats => {
            print_formats();
            Ok(())
        }
        Command::Probe(args) => probe_file(args),
        Command::Transcode(args) => transcode(args),
    }
}

// ---------------------------------------------------------------- formats --

/// Print the support matrix, read straight out of [`registry`] so this can
/// never drift from what the code will actually accept.
fn print_formats() {
    println!("container  direction  codecs");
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
            if direction == "write" && registry::writes_raw_video(*container) {
                codecs.push("rawvideo");
            }
            let codecs = if codecs.is_empty() {
                "-".to_string()
            } else {
                codecs.join(" ")
            };
            println!("{:<10} {:<10} {codecs}", container.name(), direction);
        }
    }
    println!();
    println!(
        "decode: {} {}",
        codec_names(VideoDecoder::CODECS),
        codec_names(SoundDecoder::CODECS)
    );
    println!("encode: {}", encoders_in_this_build());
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
    let data = read_input(&args.input)?;
    let container = input_container(&data, &args.input, args.input_format)?;
    let mut demuxer: Box<dyn Demuxer> = if container == Container::Image {
        Box::new(PictureDemuxer::open(&args.input, &Default::default(), None)?)
    } else {
        let frame_rate = resolve_input_frame_rate(container, &data, None);
        open_demuxer(container, &args.input, &data, frame_rate)?
    };

    let tracks: Vec<Track> = demuxer.tracks().to_vec();
    let mut stats = vec![StreamStats::default(); tracks.len()];
    while let Some(pkt) = demuxer.read_packet()? {
        let Some(index) = tracks.iter().position(|t| t.id == pkt.track) else {
            // A demuxer that emits packets for a track it never declared is
            // a bug in that demuxer, not a property of the file.
            return Err(Failure::new(
                EXIT_ERROR,
                format!("{container} demuxer emitted a packet for unknown {:?}", pkt.track),
            ));
        };
        stats[index].add(&pkt);
    }

    let duration = stats.iter().map(|s| s.last_pts).max().unwrap_or_default();
    let total: u64 = stats.iter().map(|s| s.packets).sum();
    let skipped = demuxer.skipped();

    println!(
        "Input #0, {container}, from '{}':",
        args.input.display()
    );
    println!(
        "  Duration: {}, streams: {}, packets: {total}, size: {}",
        format_timestamp(duration),
        tracks.len() + skipped.len(),
        format_size(data.len() as u64),
    );
    for (index, (track, stat)) in tracks.iter().zip(&stats).enumerate() {
        println!("    {}", describe_stream(index, track, stat));
    }
    for (offset, track) in skipped.iter().enumerate() {
        let kind = match track.kind {
            SkippedKind::Video => "Video",
            SkippedKind::Audio => "Audio",
            SkippedKind::Other => "Other",
        };
        println!(
            "    Stream #0:{} (track {}): {kind}: {}, not supported",
            tracks.len() + offset,
            track.id,
            track.format
        );
    }
    Ok(())
}

#[derive(Default, Clone)]
struct StreamStats {
    packets: u64,
    bytes: u64,
    last_pts: Duration,
}

impl StreamStats {
    fn add(&mut self, pkt: &Packet) {
        self.packets += 1;
        self.bytes += pkt.data.len() as u64;
        self.last_pts = self.last_pts.max(pkt.pts);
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
    let codec_label = if track.codec == Codec::H265 {
        match hevc_info::from_extra_data(&track.extra_data) {
            Some(info) => format!("hevc ({}, {})", info.profile, info.pixel_format),
            None => track.codec.name().to_string(),
        }
    } else {
        track.codec.name().to_string()
    };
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
        _ => None,
    }
}

fn format_timestamp(d: Duration) -> String {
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

fn transcode(args: TranscodeArgs) -> Result<(), Failure> {
    // All of these are settled before the input is read, so refusing to
    // clobber a file costs nothing and never happens halfway through a job.
    let out_container = output_container(&args)?;
    check_raw_video(args.video, out_container)?;
    if out_container.is_sound_only() && args.no_audio {
        return Err(Failure::unsupported(format!(
            "a {out_container} file only holds sound, and -an leaves it out"
        )));
    }
    check_filters(&args, out_container)?;
    check_output_free(&args)?;

    let is_picture_output = matches!(out_container, Container::Image | Container::Gif);
    let mut args = args;
    if let Some(rate) = args.output_frame_rate {
        // Copies keep their pictures, and picture files take the first one of
        // each step.
        let is_kept = args.no_video || args.video == CodecSpec::Copy;
        if !(is_kept || is_picture_output || out_container.is_sound_only()) {
            args.filters.push(Filter::Fps(rate));
        }
    }

    let data = read_input(&args.input)?;
    let in_container = input_container(&data, &args.input, args.input_format)?;

    let input_frame_rate = resolve_input_frame_rate(in_container, &data, args.input_frame_rate);
    let open = || -> Result<Box<dyn Demuxer>, Failure> {
        if in_container != Container::Image {
            return open_demuxer(in_container, &args.input, &data, input_frame_rate);
        }
        let options = images::reader_options(&args);
        Ok(Box::new(PictureDemuxer::open(&args.input, &options, images::count(&args))?))
    };
    check_picture_options(&args, in_container, out_container)?;
    let mut demuxer = open()?;
    let chosen = maps::choose(&args.maps, &maps::kinds(&*demuxer))?;
    check_skipped(&*demuxer, chosen.as_deref(), out_container, &args)?;
    let tracks = match &chosen {
        None => demuxer.tracks().to_vec(),
        // The numbers behind these are those of streams that are left out.
        Some(chosen) => chosen.iter().filter_map(|&n| demuxer.tracks().get(n).cloned()).collect(),
    };
    let tracks = choose_tracks(&tracks, out_container, &args)?;
    for track in &tracks {
        if !registry::can_read(in_container, track.codec) {
            return Err(Failure::unsupported(format!(
                "this build cannot read {} from {in_container}",
                track.codec.name()
            )));
        }
    }

    let mut window = Window::default();
    // Picture files count for themselves.
    let is_counted = in_container != Container::Image && !is_picture_output;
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
    let has_limits = limits.shortest || limits.pictures.is_some() || hides_pictures;
    if let Some(cut) = args.cut().or(has_limits.then_some(Duration::ZERO..Duration::MAX)) {
        let mut uses = Vec::with_capacity(tracks.len());
        for track in &tracks {
            uses.push((track.clone(), use_of(track, &tracks, out_container, &args)?));
        }
        window = Window::find(&mut *demuxer, cut, in_container, &uses, limits)?;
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

    if is_picture_output {
        return transcode_to_pictures(demuxer, open, &tracks, out_container, &args, &window);
    }
    match args.video {
        CodecSpec::RawVideo => transcode_to_raw(
            demuxer,
            open,
            in_container != Container::AnnexB,
            &tracks,
            &args,
            &window,
        ),
        CodecSpec::Copy | CodecSpec::To(Codec::H264 | Codec::Av1) => {
            convert(demuxer, open, tracks, out_container, &args, &window)
        }
        CodecSpec::To(codec) => Err(Failure::unsupported(format!(
            "no {} encoder in this build; encoders: {}",
            codec.name(),
            encoders_in_this_build()
        ))),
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
    let is_copied = if matches!(container, Container::Y4m | Container::Image | Container::Gif) {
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
    let is_picture_output = matches!(output, Container::Image | Container::Gif);
    let reason = if args.filters.is_empty() {
        return Ok(());
    } else if args.no_video {
        "`-vn` leaves out the pictures that `-vf` and `-s` are for".to_string()
    } else if output.is_sound_only() {
        format!("`-vf` and `-s` are for pictures, and a {output} file only holds sound")
    } else if args.video == CodecSpec::Copy && !is_picture_output {
        "`-vf` and `-s` change the pictures, which `copy` leaves as they are; name a codec with \
         -c:v, such as h264"
            .to_string()
    } else {
        return Ok(());
    };
    Err(Failure::usage(reason))
}

/// Refuse options for picture files where there are none, and a loop without
/// an end.
fn check_picture_options(
    args: &TranscodeArgs,
    input: Container,
    output: Container,
) -> Result<(), Failure> {
    let pictures = &args.pictures;
    let is_input = input == Container::Image;
    let wrong = [
        (!is_input && pictures.input_start.is_some(), "`-start_number` is for picture files"),
        (!is_input && pictures.is_looped, "`-loop` before -i is for picture files"),
        (
            output != Container::Image && pictures.output_start.is_some(),
            "`-start_number` is for picture files",
        ),
        (output != Container::Gif && pictures.repeats.is_some(), "`-loop` after -i is for .gif"),
        (output != Container::Image && pictures.scale.is_some(), "`-q:v` is for .jpg files"),
        (
            (args.no_video || output.is_sound_only()) && pictures.count.is_some(),
            "`-frames:v` counts pictures, and there are none in the output",
        ),
        (
            pictures.is_looped && images::count(args).is_none(),
            "`-loop 1` has no end; say how long with -t, or how many pictures with -frames:v",
        ),
    ];
    match wrong.into_iter().find(|(is_wrong, _)| *is_wrong) {
        Some((_, message)) => Err(Failure::usage(message)),
        None => Ok(()),
    }
}

/// The tracks that go into the output.
fn choose_tracks(
    tracks: &[Track],
    out_container: Container,
    args: &TranscodeArgs,
) -> Result<Vec<Track>, Failure> {
    let is_sound = |track: &&Track| matches!(track.kind, TrackKind::Audio { .. });
    let only_sound = args.no_video || out_container.is_sound_only();
    if only_sound && !tracks.iter().any(|track| is_sound(&track)) {
        return Err(Failure::unsupported(match args.maps.is_empty() {
            true => "the input has no sound",
            false => "`-map` chooses no sound",
        }));
    }
    // Pictures have no sound, and nobody expects any.
    let holds_sound = !matches!(out_container, Container::Image | Container::Gif);
    let mut chosen: Vec<Track> = tracks
        .iter()
        .filter(|track| if is_sound(track) { !args.no_audio && holds_sound } else { !args.no_video })
        .cloned()
        .collect();
    if chosen.is_empty() {
        return Err(Failure::unsupported(match (args.maps.is_empty(), tracks.is_empty()) {
            (true, _) => "the input only has sound, and -an leaves it out",
            (false, true) => "nothing of what `-map` chooses can be read",
            (false, false) => "`-map` chooses only what is left out",
        }));
    }
    if out_container.is_sound_only() {
        if chosen.iter().any(|track| !is_sound(&track)) {
            return Err(Failure::unsupported(format!(
                "a {out_container} file cannot hold pictures; add -vn to leave them out"
            )));
        }
        for track in chosen.drain(1..) {
            eprintln!(
                "leaving out track {} ({}): a {out_container} file holds one sound track",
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
fn resolve_input_frame_rate(
    container: Container,
    data: &[u8],
    explicit: Option<u32>,
) -> u32 {
    explicit
        .or_else(|| {
            if container != Container::AnnexB {
                return None;
            }
            if hevc_annexb::detect_codec(data) == Codec::H265 {
                hevc_info::stream_frame_rate(data)
            } else {
                annexb::sps_frame_rate(data)
            }
        })
        .unwrap_or(crate::args::DEFAULT_FRAME_RATE)
}

fn open_demuxer(
    container: Container,
    path: &Path,
    data: &bytes::Bytes,
    frame_rate: u32,
) -> Result<Box<dyn Demuxer>, Failure> {
    let data = data.clone();
    let opened: Result<Box<dyn Demuxer>, Error> = match container {
        Container::AnnexB => AnnexBDemuxer::new(&data, frame_rate).map(boxed),
        // WebM is a Matroska profile; the same element walk reads both.
        Container::Matroska | Container::WebM => MkvDemuxer::from_bytes(data).map(boxed),
        Container::Mp4 => Mp4Demuxer::from_bytes(data).map(boxed),
        Container::MpegTs => TsDemuxer::from_bytes(data).map(boxed),
        // The segments are found from where the playlist is.
        Container::Hls => HlsDemuxer::open(path).map(boxed),
        Container::Wav => WavDemuxer::from_bytes(data).map(boxed),
        Container::Flac => FlacDemuxer::from_bytes(data).map(boxed),
        Container::Mp3 => MpegAudioDemuxer::from_bytes(data).map(boxed),
        Container::Adts => AdtsDemuxer::from_bytes(data).map(boxed),
        Container::Gif => GifDemuxer::new(&data).map(boxed),
        // Opened by name, since there can be more than one.
        Container::Image => Err(Error::Demux("picture files are opened by name".into())),
        Container::Y4m => {
            return Err(Failure::unsupported(
                "this build writes .y4m files but cannot read them",
            ))
        }
    };
    opened.map_err(Failure::from_input)
}

fn boxed<D: Demuxer + 'static>(demuxer: D) -> Box<dyn Demuxer> {
    Box::new(demuxer)
}

fn input_container(
    data: &[u8],
    path: &Path,
    forced: Option<Container>,
) -> Result<Container, Failure> {
    if let Some(c) = forced {
        return Ok(c);
    }
    probe::probe(data, Some(path)).map_err(|_| {
        Failure::new(
            EXIT_ERROR,
            format!(
                "could not identify the container in '{}'; force it with -f FORMAT",
                path.display()
            ),
        )
    })
}

fn output_container(args: &TranscodeArgs) -> Result<Container, Failure> {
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
             name the output .y4m, or add -f y4m after the input"
        ))),
        (false, true) => Err(Failure::unsupported(
            "a .y4m file only holds raw video; add -c:v rawvideo",
        )),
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
                eprintln!(
                    "leaving out track {} ({}): not video or audio",
                    track.id, track.format
                );
            }
            SkippedKind::Audio if args.no_audio => {}
            SkippedKind::Audio if out_container.is_sound_only() && has_sound => {
                eprintln!(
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
                    "cannot read the {} video track, only H.264, H.265, AV1 and VP9; \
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
            eprintln!(
                "track {}: only turns of 90, 180 and 270 degrees are supported; \
                 keeping the picture as stored",
                track.id.0
            );
        }
    }
}

/// Says on stderr that players will show a copied track as it is stored.
pub fn warn_lost_rotation(track: &Track) {
    if let TrackKind::Video { display, .. } = track.kind {
        if !matches!(display.rotation, Rotation::None | Rotation::Unsupported) {
            eprintln!(
                "track {}: an MPEG transport stream cannot say that the pictures are turned; \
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
    Err(Failure::unsupported(format!(
        "this build cannot write {} into {container}; run `liteenc formats`",
        codec.name()
    )))
}

fn read_input(path: &Path) -> Result<bytes::Bytes, Failure> {
    if images::is_numbered(path) {
        return Ok(bytes::Bytes::new());
    }
    // Every demuxer here parses a whole buffer rather than streaming, so the
    // file is read in one go. Fine for the file-sized inputs this tool takes.
    std::fs::read(path).map(bytes::Bytes::from).map_err(|e| {
        Failure::new(
            EXIT_ERROR,
            format!("cannot read '{}': {e}", path.display()),
        )
    })
}

/// Refuse to clobber an existing output unless `-y` said to.
///
/// Racy against another process by nature, so it is a courtesy check, not a
/// lock — the same guarantee ffmpeg's prompt gives.
fn check_output_free(args: &TranscodeArgs) -> Result<(), Failure> {
    if !args.overwrite && args.output.exists() {
        return Err(Failure::output_exists(&args.output));
    }
    Ok(())
}

pub fn create_output(args: &TranscodeArgs) -> Result<File, Failure> {
    let mut options = File::options();
    // To move an MP4's packets behind its index they have to be read back.
    options.read(args.index_first).write(true).create(true).truncate(true);
    options.open(&args.output).map_err(|e| {
        Failure::new(
            EXIT_ERROR,
            format!("cannot write '{}': {e}", args.output.display()),
        )
    })
}

/// ffmpeg-style one-line summary, on stderr so it never pollutes a pipeline
/// that is reading `probe` output.
pub fn report(container: Container, args: &TranscodeArgs, packets: u64, bytes: u64) {
    let _ = writeln!(
        std::io::stderr(),
        "Output #0, {container}, to '{}': {packets} packets, {}",
        args.output.display(),
        format_size(bytes)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use lite_encoder::media::TrackId;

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
            stats.add(&Packet {
                track: TrackId(1),
                pts: Duration::from_millis(i * 1000 / 22),
                keyframe: i == 0,
                data: bytes::Bytes::from_static(&[0; 10]),
            });
        }
        assert_eq!(stats.packets, 4);
        assert_eq!(stats.bytes, 40);
        // Three intervals across the 136 ms to the last packet's PTS.
        let fps = stats.average_fps().unwrap();
        assert!((fps - 22.0).abs() < 0.5, "expected ~22 fps, got {fps}");
    }

    #[test]
    fn unsupported_write_targets_get_the_unsupported_exit_code() {
        let failure = check_writable(Container::AnnexB, Codec::H264).unwrap_err();
        assert_eq!(failure.code, EXIT_UNSUPPORTED);
        assert!(failure.message.contains("annexb"), "{}", failure.message);

        assert!(check_writable(Container::Matroska, Codec::H264).is_ok());
    }
}
