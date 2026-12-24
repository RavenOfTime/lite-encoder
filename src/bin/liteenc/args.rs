//! `liteenc` argument parsing.
//!
//! Hand-rolled rather than derived from a parser crate. ffmpeg's surface is
//! not the shape argument crates model: `-c:v` is not a valid long or short
//! option name anywhere, and the meaning of `-f` and `-r` depends on whether
//! they appear before or after `-i`. Encoding those rules directly is smaller
//! than fighting a crate into them, and costs no dependency.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use lite_encoder::media::Codec;
use lite_encoder::probe::Container;

/// Frame rate assumed for an elementary Annex B input, which carries no
/// timestamps of its own. ffmpeg's default for the same case.
pub const DEFAULT_FRAME_RATE: u32 = 25;

/// Default target video bitrate in bits per second. Matches the camera-scale
/// 1080p bitrate the AV1 encoder settings were tuned against.
pub const DEFAULT_VIDEO_BITRATE: i32 = 1_000_000;

pub const USAGE: &str = "\
usage:
  liteenc [INPUT OPTIONS] -i INPUT [OUTPUT OPTIONS] OUTPUT
  liteenc probe [-f FORMAT] INPUT
  liteenc formats
  liteenc --help | --version

A Rust-native ffmpeg alternative: demux, decode, encode, mux.

transcode options:
  -i PATH      input file (required)
  -o PATH      output file; a trailing positional argument means the same
  -f FORMAT    container format. Before -i it forces the input's, after -i the
               output's. By default the input is sniffed from its bytes and
               the output taken from its file extension.
  -r FPS       frame rate. Before -i, the rate used to synthesize timestamps
               for an elementary Annex B input (default: the SPS VUI timing
               when present, else 25). After -i, the rate the encoder is
               configured with, or the one a .y4m file states (default: the
               input's).
  -c SPEC      codec for every stream; `-c copy` remuxes without decoding
  -c:v SPEC    video codec: `copy`, `rawvideo` for decoded pictures in a
               .y4m file, or `av1` on a build with --features av1
  -c:a SPEC    audio codec: `copy`, `flac`, or for a .wav file `pcm_u8`,
               `pcm_s16le`, `pcm_s24le`, `pcm_s32le`, `pcm_f32le` or
               `pcm_f64le`
  -an          leave out every sound track
  -vn          leave out every video track
  -ar RATE     sample rate of converted sound, in Hz (default: the input's)
  -ac N        channels of converted sound, 1 to 8 (default: the input's)
  -sample_fmt s16|s32
               how fine FLAC samples are: `s16` for 16 bits, `s32` for 24.
               Default: 16 for a source of up to 16 bits, 24 for all others,
               compressed ones included
  -b:v RATE    target video bitrate, e.g. `1M`, `800k` (default 1M)
  -jobs N      how many 2-second AV1 segments to encode at once. More is
               faster but takes more memory: 4 at 1080p30 use about 2.1 GB.
               1 encodes the video in one piece. Default: one per 4 CPU
               cores, fewer when large frames would take more than 2 GB.
  -movflags frag_keyframe
               write a fragmented MP4, which can be played while it is
               being written and needs no second pass
  -y           overwrite OUTPUT if it already exists
  -n           never overwrite OUTPUT (the default)
  -v           log to stderr

Streams are copied unless a codec is named, so `-i in.mp4 out.mkv` and
`-i in.mp4 -c copy out.mkv` do the same thing. Sound that a .wav or .flac
file cannot hold as it is becomes `pcm_s16le` or `flac`. `liteenc formats`
lists what this build can read and write.

exit codes:
  0  success
  1  the input could not be read, or processing failed
  2  bad usage
  3  this build cannot do what was asked (unsupported container or codec)
  4  OUTPUT exists and -y was not given

examples:
  liteenc -i clip.h264 -c copy clip.mkv
  liteenc -i clip.mp4 -c:v av1 -b:v 800k clip.webm
  liteenc -i clip.mp4 -c:v av1 -jobs 2 clip.webm
  liteenc -i clip.mp4 -c:v av1 -an clip.webm
  liteenc -i clip.mp4 -an -c:v rawvideo clip.y4m
  liteenc -i clip.mp4 -vn sound.wav
  liteenc -i clip.mp4 -vn -c:a copy sound.m4a
  liteenc -i clip.mp4 -c:v copy -c:a flac clip.mkv
  liteenc -i song.mp3 -ar 48000 -ac 1 song.wav
  liteenc probe clip.mkv";

/// What the user asked for.
#[derive(Debug, PartialEq)]
pub enum Command {
    Help,
    Version,
    Formats,
    Probe(ProbeArgs),
    Transcode(TranscodeArgs),
}

#[derive(Debug, PartialEq)]
pub struct ProbeArgs {
    pub input: PathBuf,
    pub input_format: Option<Container>,
    pub verbose: bool,
}

/// What to do with one stream: pass its packets through untouched, decode
/// and re-encode them to `To`'s codec, or decode them and write the pictures
/// as they are. Raw video is not a [`Codec`], and only video can ask for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecSpec {
    Copy,
    To(Codec),
    RawVideo,
}

/// `-sample_fmt`: how fine the samples of a FLAC track are. ffmpeg's names,
/// where `s32` means 24 bits, because that is what its FLAC encoder makes of
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleSize {
    S16,
    S32,
}

#[derive(Debug, PartialEq)]
pub struct TranscodeArgs {
    pub input: PathBuf,
    pub output: PathBuf,
    pub input_format: Option<Container>,
    pub output_format: Option<Container>,
    pub video: CodecSpec,
    /// `None` when no codec was named for the sound: then it depends on what
    /// the output can hold.
    pub audio: Option<CodecSpec>,
    /// Explicit `-r` before `-i`, overriding the Annex B SPS VUI timing and
    /// the fallback rate for streams that carry none.
    pub input_frame_rate: Option<u32>,
    /// `None` means "reuse the resolved input rate".
    pub output_frame_rate: Option<u32>,
    pub video_bitrate: i32,
    /// Explicit `-jobs`; `None` lets the encoder pick from the CPU count and
    /// frame size.
    pub jobs: Option<NonZeroUsize>,
    /// `-an`: leave out every sound track.
    pub no_audio: bool,
    /// `-vn`: leave out every video track.
    pub no_video: bool,
    /// `-ar`, in Hz.
    pub sample_rate: Option<u32>,
    /// `-ac`.
    pub channels: Option<u8>,
    pub sample_size: Option<SampleSize>,
    /// `-movflags frag_keyframe`: write a fragmented MP4.
    pub fragmented: bool,
    pub overwrite: bool,
    pub verbose: bool,
}

impl TranscodeArgs {
    /// Frame rate the encoder is configured with.
    ///
    /// Only an encode reads this, so a build without an encoder feature has
    /// no caller for it outside the tests below.
    #[cfg_attr(not(feature = "av1"), allow(dead_code))]
    pub fn encoder_frame_rate(&self, input_frame_rate: u32) -> u32 {
        self.output_frame_rate.unwrap_or(input_frame_rate)
    }

    /// The first option given that only converted sound can follow.
    pub fn sound_change(&self) -> Option<&'static str> {
        [
            (self.sample_rate.is_some(), "-ar"),
            (self.channels.is_some(), "-ac"),
            (self.sample_size.is_some(), "-sample_fmt"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
    }
}

/// A usage error. Always exit code 2; the caller prints [`USAGE`] alongside.
#[derive(Debug, PartialEq)]
pub struct UsageError(pub String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, UsageError> {
    Err(UsageError(msg.into()))
}

/// Parse `argv` *without* the program name.
pub fn parse(argv: &[String]) -> Result<Command, UsageError> {
    let Some(first) = argv.first() else {
        return err("no arguments given");
    };
    match first.as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "formats" => {
            if argv.len() > 1 {
                return err("`formats` takes no arguments");
            }
            Ok(Command::Formats)
        }
        "probe" => parse_probe(&argv[1..]).map(Command::Probe),
        _ => parse_transcode(argv).map(Command::Transcode),
    }
}

fn parse_probe(argv: &[String]) -> Result<ProbeArgs, UsageError> {
    let mut input: Option<PathBuf> = None;
    let mut input_format = None;
    let mut verbose = false;

    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            // `-i` is accepted so `probe -i clip.mkv` works for anyone who
            // types it out of transcode habit; ffprobe takes a bare path.
            "-i" => input = Some(PathBuf::from(value(&mut it, "-i")?)),
            "-f" => input_format = Some(container(value(&mut it, "-f")?)?),
            "-v" | "--verbose" => verbose = true,
            other if other.starts_with('-') => return err(format!("unknown option `{other}`")),
            other if input.is_none() => input = Some(PathBuf::from(other)),
            other => return err(format!("unexpected argument `{other}`; probe takes one file")),
        }
    }

    match input {
        Some(input) => Ok(ProbeArgs {
            input,
            input_format,
            verbose,
        }),
        None => err("probe needs an input file"),
    }
}

fn parse_transcode(argv: &[String]) -> Result<TranscodeArgs, UsageError> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut input_format = None;
    let mut output_format = None;
    let mut video = None;
    let mut audio = None;
    let mut input_frame_rate = None;
    let mut output_frame_rate = None;
    let mut video_bitrate = DEFAULT_VIDEO_BITRATE;
    let mut jobs = None;
    let mut no_audio = false;
    let mut fragmented = false;
    let mut audio_flag = false;
    let mut no_video = false;
    let mut video_flag = None;
    let mut sample_rate = None;
    let mut channels = None;
    let mut sample_size = None;
    let mut overwrite = false;
    let mut verbose = false;

    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        // ffmpeg scopes an option to the next file on the command line. We
        // have exactly one input and one output, so "have we passed -i yet"
        // is the whole rule.
        let for_output = input.is_some();
        match arg.as_str() {
            "-i" => {
                if input.is_some() {
                    return err("only one input (-i) is supported");
                }
                input = Some(PathBuf::from(value(&mut it, "-i")?));
            }
            "-o" => set_output(&mut output, value(&mut it, "-o")?)?,
            "-f" => {
                let c = container(value(&mut it, "-f")?)?;
                *if for_output {
                    &mut output_format
                } else {
                    &mut input_format
                } = Some(c);
            }
            "-r" => {
                let fps = frame_rate(value(&mut it, "-r")?)?;
                *if for_output {
                    &mut output_frame_rate
                } else {
                    &mut input_frame_rate
                } = Some(fps);
            }
            "-c" | "-codec" => {
                let name = value(&mut it, arg)?;
                let spec = video_codec_spec(name)?;
                match spec {
                    CodecSpec::Copy => audio = Some(spec),
                    // Raw video says nothing about the sound, which is
                    // refused later unless -an leaves it out.
                    CodecSpec::RawVideo => audio = None,
                    // No codec is for both.
                    CodecSpec::To(codec) => {
                        let flag = if codec.is_video() { "-c:v" } else { "-c:a" };
                        return err(format!("`-c` is for every stream; use `{flag} {name}`"));
                    }
                }
                video = Some(spec);
            }
            "-c:v" | "-vcodec" => {
                let name = value(&mut it, arg)?;
                let spec = video_codec_spec(name)?;
                if matches!(spec, CodecSpec::To(codec) if !codec.is_video()) {
                    return err(format!("`{name}` is an audio codec; use `-c:a {name}`"));
                }
                video = Some(spec);
                video_flag = Some(arg);
            }
            "-c:a" | "-acodec" => {
                let name = value(&mut it, arg)?;
                let spec = codec_spec(name)?;
                if matches!(spec, CodecSpec::To(codec) if codec.is_video()) {
                    return err(format!("`{name}` is a video codec; use `-c:v {name}`"));
                }
                audio = Some(spec);
                audio_flag = true;
            }
            "-an" => no_audio = true,
            "-vn" => no_video = true,
            "-ar" => {
                sample_rate = Some(positive(value(&mut it, "-ar")?, "-ar", "sample rate in Hz")?);
            }
            "-ac" => {
                channels = Some(positive(value(&mut it, "-ac")?, "-ac", "number of channels")?);
            }
            "-sample_fmt" => {
                sample_size = Some(match value(&mut it, "-sample_fmt")? {
                    "s16" => SampleSize::S16,
                    "s32" => SampleSize::S32,
                    other => {
                        return err(format!("`-sample_fmt` is s16 or s32, not `{other}`"));
                    }
                });
            }
            "-movflags" => match value(&mut it, "-movflags")? {
                "frag_keyframe" | "+frag_keyframe" => fragmented = true,
                other => {
                    return err(format!("`-movflags` knows only frag_keyframe, not `{other}`"))
                }
            },
            "-b:v" => video_bitrate = bitrate(value(&mut it, "-b:v")?)?,
            "-jobs" => jobs = Some(job_count(value(&mut it, "-jobs")?)?),
            "-y" => overwrite = true,
            "-n" => overwrite = false,
            "-v" | "--verbose" => verbose = true,
            other if other.starts_with('-') => return err(format!("unknown option `{other}`")),
            other => set_output(&mut output, other)?,
        }
    }

    let Some(input) = input else {
        return err("no input given; use -i PATH");
    };
    let Some(output) = output else {
        return err("no output given; pass a path, or -o PATH");
    };
    if input == output {
        return err("input and output are the same file");
    }
    if no_audio && audio_flag {
        return err("`-an` cannot be combined with `-c:a`");
    }
    if no_audio && no_video {
        return err("`-an` and `-vn` together leave nothing to write");
    }
    if let (true, Some(flag)) = (no_video, video_flag) {
        return err(format!("`-vn` cannot be combined with `{flag}`"));
    }

    let args = TranscodeArgs {
        input,
        output,
        input_format,
        output_format,
        // Copying is the default: it is the one thing every supported
        // container pair can do, and it never silently spends CPU.
        video: video.unwrap_or(CodecSpec::Copy),
        audio,
        input_frame_rate,
        output_frame_rate,
        video_bitrate,
        jobs,
        no_audio,
        no_video,
        sample_rate,
        channels,
        sample_size,
        fragmented,
        overwrite,
        verbose,
    };
    if let Some(flag) = args.sound_change() {
        if no_audio {
            return err(format!("`-an` cannot be combined with `{flag}`"));
        }
        if args.audio == Some(CodecSpec::Copy) {
            return err(format!(
                "`{flag}` changes the sound, which `copy` leaves as it is; name a codec with -c:a"
            ));
        }
    }
    if args.sample_size.is_some()
        && !matches!(args.audio, None | Some(CodecSpec::To(Codec::Flac)))
    {
        return err("`-sample_fmt` is for FLAC; a pcm_ codec has its sample size in its name");
    }
    Ok(args)
}

fn set_output(slot: &mut Option<PathBuf>, path: &str) -> Result<(), UsageError> {
    if let Some(existing) = slot {
        return err(format!(
            "two outputs given (`{}` and `{path}`); liteenc writes one file",
            existing.display()
        ));
    }
    *slot = Some(PathBuf::from(path));
    Ok(())
}

fn value<'a>(
    it: &mut impl Iterator<Item = &'a String>,
    flag: &str,
) -> Result<&'a str, UsageError> {
    match it.next() {
        Some(v) => Ok(v.as_str()),
        None => err(format!("`{flag}` needs a value")),
    }
}

fn container(name: &str) -> Result<Container, UsageError> {
    Container::from_name(name).ok_or_else(|| {
        UsageError(format!(
            "unknown format `{name}`; run `liteenc formats` for the list"
        ))
    })
}

fn video_codec_spec(name: &str) -> Result<CodecSpec, UsageError> {
    if name.eq_ignore_ascii_case("rawvideo") {
        return Ok(CodecSpec::RawVideo);
    }
    codec_spec(name)
}

fn codec_spec(name: &str) -> Result<CodecSpec, UsageError> {
    if name.eq_ignore_ascii_case("copy") {
        return Ok(CodecSpec::Copy);
    }
    Codec::from_name(name).map(CodecSpec::To).ok_or_else(|| {
        UsageError(format!(
            "unknown codec `{name}`; run `liteenc formats` for the list"
        ))
    })
}

fn frame_rate(value: &str) -> Result<u32, UsageError> {
    match value.parse::<u32>() {
        Ok(fps) if fps > 0 => Ok(fps),
        _ => err(format!("`-r` needs a positive whole frame rate, got `{value}`")),
    }
}

/// A whole number from 1 up.
fn positive<T: std::str::FromStr + Default + PartialOrd>(
    value: &str,
    flag: &str,
    what: &str,
) -> Result<T, UsageError> {
    match value.parse::<T>() {
        Ok(number) if number > T::default() => Ok(number),
        _ => err(format!("`{flag}` needs a {what}, got `{value}`")),
    }
}

fn job_count(value: &str) -> Result<NonZeroUsize, UsageError> {
    value.parse().map_err(|_| {
        UsageError(format!(
            "`-jobs` needs a positive whole number, got `{value}`"
        ))
    })
}

/// Parse a bitrate with ffmpeg's `k`/`M` suffixes, which are powers of ten,
/// not of two.
fn bitrate(value: &str) -> Result<i32, UsageError> {
    let (digits, scale) = match value.as_bytes().last() {
        Some(b'k') | Some(b'K') => (&value[..value.len() - 1], 1_000),
        Some(b'm') | Some(b'M') => (&value[..value.len() - 1], 1_000_000),
        _ => (value, 1),
    };
    match digits.parse::<i32>() {
        Ok(n) if n > 0 => n
            .checked_mul(scale)
            .ok_or_else(|| UsageError(format!("bitrate `{value}` is too large"))),
        _ => err(format!(
            "`-b:v` needs a positive bitrate like `800k` or `1M`, got `{value}`"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_args(args: &[&str]) -> Result<Command, UsageError> {
        let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        parse(&owned)
    }

    fn transcode(args: &[&str]) -> TranscodeArgs {
        match parse_args(args).unwrap() {
            Command::Transcode(t) => t,
            other => panic!("expected a transcode, got {other:?}"),
        }
    }

    #[test]
    fn output_is_positional_or_dash_o() {
        let positional = transcode(&["-i", "in.h264", "out.mkv"]);
        let flagged = transcode(&["-i", "in.h264", "-o", "out.mkv"]);
        assert_eq!(positional.output, PathBuf::from("out.mkv"));
        assert_eq!(flagged.output, positional.output);
    }

    #[test]
    fn streams_are_copied_when_no_codec_is_named() {
        let t = transcode(&["-i", "in.h264", "out.mkv"]);
        assert_eq!(t.video, CodecSpec::Copy);
        // Which depends on the output.
        assert_eq!(t.audio, None);
    }

    #[test]
    fn dash_c_sets_both_streams_and_per_stream_flags_override_it() {
        let t = transcode(&["-i", "in.mp4", "-c", "copy", "-c:v", "av1", "out.webm"]);
        assert_eq!(t.video, CodecSpec::To(Codec::Av1));
        assert_eq!(t.audio, Some(CodecSpec::Copy));
    }

    #[test]
    fn rawvideo_is_a_video_choice_only() {
        for flags in [["-c:v", "rawvideo"], ["-vcodec", "RawVideo"], ["-c", "rawvideo"]] {
            let t = transcode(&["-i", "in.mp4", flags[0], flags[1], "out.y4m"]);
            assert_eq!(t.video, CodecSpec::RawVideo, "{flags:?}");
            assert_eq!(t.audio, None, "{flags:?}");
        }
        assert!(parse_args(&["-i", "in.mp4", "-c:a", "rawvideo", "out.y4m"]).is_err());
    }

    #[test]
    fn format_and_rate_are_scoped_by_where_they_sit_relative_to_input() {
        let t = transcode(&[
            "-f", "annexb", "-r", "30", "-i", "in.bin", "-f", "mkv", "-r", "15", "out.bin",
        ]);
        assert_eq!(t.input_format, Some(Container::AnnexB));
        assert_eq!(t.output_format, Some(Container::Matroska));
        assert_eq!(t.input_frame_rate, Some(30));
        assert_eq!(t.output_frame_rate, Some(15));
        assert_eq!(t.encoder_frame_rate(30), 15);
    }

    #[test]
    fn encoder_frame_rate_falls_back_to_the_input_rate() {
        let t = transcode(&["-r", "30", "-i", "in.h264", "-c:v", "av1", "out.webm"]);
        assert_eq!(t.input_frame_rate, Some(30));
        assert_eq!(t.output_frame_rate, None);
        assert_eq!(t.encoder_frame_rate(30), 30);
        let detected = transcode(&["-i", "in.h264", "-c:v", "av1", "out.webm"]);
        assert_eq!(detected.input_frame_rate, None);
        assert_eq!(detected.encoder_frame_rate(30), 30);
        assert_eq!(detected.encoder_frame_rate(DEFAULT_FRAME_RATE), 25);
    }

    #[test]
    fn defaults_match_the_documented_ones() {
        let t = transcode(&["-i", "in.h264", "out.mkv"]);
        assert_eq!(t.input_frame_rate, None);
        assert_eq!(t.video_bitrate, DEFAULT_VIDEO_BITRATE);
        assert_eq!(t.jobs, None);
        assert!(!t.no_audio);
        assert!(!t.overwrite);
        assert!(!t.verbose);
    }

    #[test]
    fn bitrate_suffixes_are_powers_of_ten() {
        assert_eq!(bitrate("1000").unwrap(), 1_000);
        assert_eq!(bitrate("800k").unwrap(), 800_000);
        assert_eq!(bitrate("2M").unwrap(), 2_000_000);
        assert!(bitrate("0").is_err());
        assert!(bitrate("-5").is_err());
        assert!(bitrate("fast").is_err());
        assert!(bitrate("9999M").is_err(), "must not wrap around i32");
    }

    #[test]
    fn jobs_takes_a_positive_whole_number() {
        let t = transcode(&["-i", "a.h264", "-c:v", "av1", "-jobs", "3", "b.webm"]);
        assert_eq!(t.jobs, NonZeroUsize::new(3));
        for bad in ["0", "-1", "2.5", "many", ""] {
            assert!(
                parse_args(&["-i", "a.h264", "-jobs", bad, "b.webm"]).is_err(),
                "-jobs {bad:?} must be rejected"
            );
        }
        assert!(parse_args(&["-i", "a.h264", "b.webm", "-jobs"]).is_err());
    }

    #[test]
    fn dash_an_leaves_out_sound_and_conflicts_with_c_a() {
        let t = transcode(&["-i", "in.mp4", "-c:v", "av1", "-an", "out.webm"]);
        assert!(t.no_audio);
        assert_eq!(t.audio, None);
        assert!(parse_args(&["-i", "in.mp4", "-an", "-c:a", "copy", "out.mkv"]).is_err());
        assert!(parse_args(&["-i", "in.mp4", "-c:a", "copy", "-an", "out.mkv"]).is_err());
    }

    fn usage_error(args: &[&str]) -> String {
        let all = [&["-i", "in.mp4"][..], args].concat();
        parse_args(&all).unwrap_err().0
    }

    #[test]
    fn sound_options_are_read() {
        let t = transcode(&[
            "-i", "in.mp4", "-vn", "-c:a", "flac", "-ar", "48000", "-ac", "1", "-sample_fmt",
            "s32", "out.flac",
        ]);
        assert!(t.no_video);
        assert_eq!(t.audio, Some(CodecSpec::To(Codec::Flac)));
        assert_eq!(t.sample_rate, Some(48_000));
        assert_eq!(t.channels, Some(1));
        assert_eq!(t.sample_size, Some(SampleSize::S32));
        // They do without a codec, which the output's name may give.
        let t = transcode(&["-i", "in.mp3", "-ar", "48000", "-sample_fmt", "s16", "out.flac"]);
        assert_eq!(t.audio, None);
        assert_eq!(t.sound_change(), Some("-ar"));
        assert_eq!(t.sample_size, Some(SampleSize::S16));
        for (flag, bad) in [
            ("-ar", "0"),
            ("-ar", "44.1k"),
            ("-ac", "0"),
            ("-ac", "-2"),
            ("-ac", "stereo"),
            ("-sample_fmt", "s24"),
        ] {
            assert!(usage_error(&[flag, bad, "out.wav"]).contains(flag), "{flag} {bad}");
        }
    }

    #[test]
    fn copied_sound_cannot_be_changed() {
        for change in [["-ar", "48000"], ["-ac", "1"], ["-sample_fmt", "s16"]] {
            for copy in ["-c", "-c:a"] {
                let error = usage_error(&[copy, "copy", change[0], change[1], "out.mkv"]);
                assert!(error.contains(change[0]) && error.contains("copy"), "{error}");
            }
            assert!(usage_error(&["-an", change[0], change[1], "out.mkv"]).contains("-an"));
        }
        assert!(usage_error(&["-c:a", "pcm_s16le", "-sample_fmt", "s32", "out.wav"])
            .contains("-sample_fmt"));
    }

    #[test]
    fn dash_vn_leaves_out_pictures_and_conflicts_with_an_and_c_v() {
        assert!(transcode(&["-i", "in.mp4", "-vn", "out.wav"]).no_video);
        assert!(transcode(&["-i", "in.mp4", "-vn", "-c", "copy", "out.mka"]).no_video);
        assert!(usage_error(&["-vn", "-an", "out.mkv"]).contains("-an"));
        assert!(usage_error(&["-vn", "-c:v", "av1", "out.mkv"]).contains("-c:v"));
        assert!(usage_error(&["-vcodec", "copy", "-vn", "out.mkv"]).contains("-vcodec"));
    }

    #[test]
    fn a_codec_has_to_suit_its_flag() {
        assert!(usage_error(&["-c:v", "flac", "out.mkv"]).contains("-c:a flac"));
        assert!(usage_error(&["-c:a", "av1", "out.mkv"]).contains("-c:v av1"));
        assert!(usage_error(&["-c", "flac", "out.flac"]).contains("-c:a flac"));
        assert!(usage_error(&["-c", "av1", "out.mkv"]).contains("-c:v av1"));
        assert!(usage_error(&["-c:a", "pcm_s20le", "out.wav"]).contains("unknown codec"));
    }

    #[test]
    fn movflags_asks_for_a_fragmented_file_and_knows_one_flag() {
        assert!(!transcode(&["-i", "in.mp4", "out.mp4"]).fragmented);
        for flag in ["frag_keyframe", "+frag_keyframe"] {
            assert!(transcode(&["-i", "in.mp4", "-movflags", flag, "out.mp4"]).fragmented);
        }
        assert!(parse_args(&["-i", "in.mp4", "-movflags", "faststart", "out.mp4"]).is_err());
        assert!(parse_args(&["-i", "in.mp4", "out.mp4", "-movflags"]).is_err());
    }

    #[test]
    fn overwrite_flags_take_the_last_one_given() {
        assert!(transcode(&["-i", "a.h264", "-n", "-y", "b.mkv"]).overwrite);
        assert!(!transcode(&["-i", "a.h264", "-y", "-n", "b.mkv"]).overwrite);
    }

    #[test]
    fn probe_takes_one_bare_path() {
        let Command::Probe(p) = parse_args(&["probe", "clip.mkv"]).unwrap() else {
            panic!("expected a probe");
        };
        assert_eq!(p.input, PathBuf::from("clip.mkv"));
        assert_eq!(p.input_format, None);

        let Command::Probe(p) = parse_args(&["probe", "-f", "ts", "-i", "clip.bin"]).unwrap()
        else {
            panic!("expected a probe");
        };
        assert_eq!(p.input_format, Some(Container::MpegTs));
    }

    #[test]
    fn help_version_and_formats_are_recognised() {
        for flag in ["-h", "--help", "help"] {
            assert_eq!(parse_args(&[flag]).unwrap(), Command::Help);
        }
        for flag in ["-V", "--version", "version"] {
            assert_eq!(parse_args(&[flag]).unwrap(), Command::Version);
        }
        assert_eq!(parse_args(&["formats"]).unwrap(), Command::Formats);
        assert!(parse_args(&["formats", "mp4"]).is_err());
    }

    #[test]
    fn bad_usage_is_rejected_rather_than_guessed_at() {
        // Every one of these has a plausible "did you mean" reading that
        // would silently do the wrong thing to someone's file.
        assert!(parse_args(&[]).is_err(), "no arguments");
        assert!(parse_args(&["-i", "in.h264"]).is_err(), "no output");
        assert!(parse_args(&["out.mkv"]).is_err(), "no input");
        assert!(parse_args(&["-i"]).is_err(), "-i with no value");
        assert!(parse_args(&["-i", "a.h264", "-b:v"]).is_err(), "-b:v alone");
        assert!(parse_args(&["-i", "a.h264", "--turbo", "b.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.h264", "b.mkv", "c.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.h264", "-i", "b.h264", "c.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.mkv", "a.mkv"]).is_err(), "in == out");
        assert!(parse_args(&["-i", "a.h264", "-c", "mp3", "b.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.h264", "-f", "ogg", "b.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.h264", "-r", "0", "b.mkv"]).is_err());
    }

    #[test]
    fn codec_and_format_names_accept_the_usual_aliases() {
        assert_eq!(codec_spec("COPY").unwrap(), CodecSpec::Copy);
        assert_eq!(codec_spec("avc1").unwrap(), CodecSpec::To(Codec::H264));
        assert_eq!(container("mkv").unwrap(), Container::Matroska);
    }
}
