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
    SkippedKind, TsDemuxer, WavDemuxer,
};
use lite_encoder::media::{Codec, Colour, Packet, Rotation, Track, TrackKind};
use lite_encoder::probe::{self, Container};
use lite_encoder::{registry, Error};

use crate::args::{CodecSpec, Command, ProbeArgs, TranscodeArgs};
use crate::audio::{codec_names, SoundDecoder, SoundEncoder};
use crate::convert::convert;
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
    let sound = codec_names(SoundEncoder::CODECS);
    if cfg!(feature = "av1") {
        format!("av1 rawvideo {sound}")
    } else {
        format!("rawvideo {sound} (rebuild with --features av1 for AV1 encode)")
    }
}

// ------------------------------------------------------------------ probe --

fn probe_file(args: ProbeArgs) -> Result<(), Failure> {
    let data = read_input(&args.input)?;
    let container = input_container(&data, &args.input, args.input_format)?;
    let frame_rate = resolve_input_frame_rate(container, &data, None);
    let mut demuxer = open_demuxer(container, &data, frame_rate)?;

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
    check_output_free(&args)?;

    let data = read_input(&args.input)?;
    let in_container = input_container(&data, &args.input, args.input_format)?;

    let input_frame_rate = resolve_input_frame_rate(in_container, &data, args.input_frame_rate);
    let open = || open_demuxer(in_container, &data, input_frame_rate);
    let demuxer = open()?;
    check_skipped(&*demuxer, out_container, &args)?;
    let tracks = choose_tracks(demuxer.tracks(), out_container, &args)?;
    for track in &tracks {
        if !registry::can_read(in_container, track.codec) {
            return Err(Failure::unsupported(format!(
                "this build cannot read {} from {in_container}",
                track.codec.name()
            )));
        }
    }

    match args.video {
        CodecSpec::RawVideo => transcode_to_raw(
            demuxer,
            open,
            in_container != Container::AnnexB,
            &tracks,
            &args,
        ),
        CodecSpec::To(codec) if codec != Codec::Av1 => Err(Failure::unsupported(format!(
            "no {} encoder in this build; encoders: {}",
            codec.name(),
            encoders_in_this_build()
        ))),
        CodecSpec::Copy | CodecSpec::To(_) => {
            convert(demuxer, open, tracks, out_container, &args, input_frame_rate)
        }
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
        return Err(Failure::unsupported("the input has no sound"));
    }
    let mut chosen: Vec<Track> = tracks
        .iter()
        .filter(|track| if is_sound(track) { !args.no_audio } else { !args.no_video })
        .cloned()
        .collect();
    if chosen.is_empty() {
        return Err(Failure::unsupported(
            "the input only has sound, and -an leaves it out",
        ));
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
    data: &bytes::Bytes,
    frame_rate: u32,
) -> Result<Box<dyn Demuxer>, Failure> {
    let data = data.clone();
    let opened: Result<Box<dyn Demuxer>, Error> = match container {
        Container::AnnexB => AnnexBDemuxer::new(&data, frame_rate).map(boxed),
        // WebM is a Matroska profile; the same element walk reads both.
        Container::Matroska | Container::WebM => MkvDemuxer::from_bytes(data).map(boxed),
        Container::Mp4 => Mp4Demuxer::from_bytes(data).map(boxed),
        Container::MpegTs => TsDemuxer::new(&data).map(boxed),
        Container::Wav => WavDemuxer::from_bytes(data).map(boxed),
        Container::Flac => FlacDemuxer::from_bytes(data).map(boxed),
        Container::Mp3 => MpegAudioDemuxer::from_bytes(data).map(boxed),
        Container::Adts => AdtsDemuxer::from_bytes(data).map(boxed),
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
    out_container: Container,
    args: &TranscodeArgs,
) -> Result<(), Failure> {
    let has_sound = demuxer
        .tracks()
        .iter()
        .any(|track| matches!(track.kind, TrackKind::Audio { .. }));
    for track in demuxer.skipped() {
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
        return Err(Failure::new(
            EXIT_OUTPUT_EXISTS,
            format!(
                "'{}' already exists; pass -y to overwrite it",
                args.output.display()
            ),
        ));
    }
    Ok(())
}

pub fn create_output(args: &TranscodeArgs) -> Result<File, Failure> {
    File::create(&args.output).map_err(|e| {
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
        let failure = check_writable(Container::MpegTs, Codec::H264).unwrap_err();
        assert_eq!(failure.code, EXIT_UNSUPPORTED);
        assert!(failure.message.contains("mpegts"), "{}", failure.message);

        assert!(check_writable(Container::Matroska, Codec::H264).is_ok());
    }
}
