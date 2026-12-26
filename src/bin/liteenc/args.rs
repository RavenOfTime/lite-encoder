//! `liteenc` argument parsing.
//!
//! Hand-rolled rather than derived from a parser crate. ffmpeg's surface is
//! not the shape argument crates model: `-c:v` is not a valid long or short
//! option name anywhere, and the meaning of `-f` and `-r` depends on whether
//! they appear before or after `-i`. Encoding those rules directly is smaller
//! than fighting a crate into them, and costs no dependency.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::PathBuf;
use std::time::Duration;

use lite_encoder::codec::h264_encode::{Effort, Profile};
use lite_encoder::media::Codec;
use lite_encoder::mux::hls::{HlsOptions, PlaylistKind, SegmentFormat};
use lite_encoder::probe::Container;

use crate::filters::{self, Filter};
use crate::maps::Map;
use crate::sound_filters::SoundFilters;

/// Frame rate assumed for an elementary Annex B input, which carries no
/// timestamps of its own. ffmpeg's default for the same case.
pub const DEFAULT_FRAME_RATE: u32 = 25;

/// Target bitrate of AV1 video in bits per second when none is given. Matches
/// the camera-scale 1080p bitrate the encoder's settings were tuned against.
#[cfg_attr(not(feature = "av1"), allow(dead_code))]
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
               when present, else 25). After -i, the rate of the output
               like `25`, `29.97` or `30000/1001`: pictures are left out or
               repeated for it, as with the filter `fps` behind all others
               (default: the input's pictures at their own times).
  -framerate FPS
               before -i, for numbered picture files: how many there are to a
               second (default: 25)
  -start_number N
               the number of the first picture file. Before -i that of the
               input (default: the first of 0 to 4 that is there), after -i
               that of the output (default: 1)
  -ss TIME     where to start, in seconds or as [HH:]MM:SS[.m]. Before -i or after
               it, the output starts with the first picture at or after TIME
               and the sample at TIME. Copied pictures start at the last key
               picture that is not after TIME, and the sound with them
  -t TIME      how long the output is
  -to TIME     where to stop, in place of -t. After -i, counted from what
               -ss before -i gives
  -loop N      before -i, 1 shows the input's picture files over and over;
               -t or -frames:v says how long. After -i, how often a .gif file starts
               again: 0 for without end (the default), -1 for never
  -vf FILTERS  change the pictures, one filter after the other. They are separated
               by commas, and their options by colons, with or without names:
               scale=W:H        another size. W and H can be sums such as iw/2,
                                and -2 is the even number that keeps the shape.
                                flags=neighbor, bilinear, bicubic (the default),
                                lanczos or spline;
                                force_original_aspect_ratio=decrease, increase
               crop=W:H:X:Y     a part, from the middle without X and Y
               pad=W:H:X:Y:color=black
                                on a larger picture
               fps=RATE         a constant rate, such as 25 or 30000/1001;
                                pictures are left out or repeated
               transpose=clock  turned to the right; cclock to the left,
                                clock_flip and cclock_flip mirrored as well
               hflip, vflip     mirrored, or upside down
               setsar=N, setdar=N
                                the shape of a pixel, or of the picture
  -s WxH       the size of the pictures: a scale after all filters
  -frames:v N  stop after N pictures, and the sound with them
  -shortest    stop when the first of the streams ends
  -q:v N       quality of .jpg files, from 1 (best) to 31 (default: 2)
  -c SPEC      codec for every stream; `-c copy` remuxes without decoding
  -c:v SPEC    video codec: `copy`, `h264`, `rawvideo` for decoded pictures
               in a .y4m file, or `av1` on a build with --features av1
  -c:a SPEC    audio codec: `copy`, `aac`, `opus`, `flac`, or for a .wav file
               `pcm_u8`, `pcm_s16le`, `pcm_s24le`, `pcm_s32le`, `pcm_f32le`
               or `pcm_f64le`
  -map 0:N, -map 0:v, -map 0:a:1
               only these streams, in this order: number N as `liteenc probe`
               shows it, all video, the second sound track. `-map 0` is for
               all, `-map -0:a` then takes the sound away again, and a `?`
               behind it, as in 0:a?, lets it pass if there is none
  -an          leave out every sound track
  -vn          leave out every video track
  -af FILTERS  change the sound: `volume=0.5` or `volume=-6dB`; `aresample=RATE`
               as -ar; `pan=stereo|c0=c1|c1=0.5*c0+0.5*FC` to say what goes into
               each channel
  -ar RATE     sample rate of converted sound, in Hz (default: the input's)
  -ac N        channels of converted sound, 1 to 8 (default: the input's)
  -sample_fmt s16|s32
               how fine FLAC samples are: `s16` for 16 bits, `s32` for 24.
               Default: 16 for a source of up to 16 bits, 24 for all others,
               compressed ones included
  -crf N       the same quality for all H.264 pictures, from 0 (best) to 51
               (smallest); 18 to 28 is usual. The default, with 23
  -b:v RATE    average video bitrate instead, e.g. `1M`, `800k` (for AV1 the
               default, with 1M)
  -maxrate RATE -bufsize SIZE
               for either: H.264 that plays over a line of this rate, with a
               buffer of this many bits in the player
  -qp N        the same quantizer for all of the H.264 video, 0 to 51
  -preset NAME how long to look for a smaller H.264 result: `veryfast`,
               `medium` (the default) or `slow`. ffmpeg's other names stand
               for the nearest of these
  -g N         at most N pictures from one H.264 key picture to the next
               (default 250)
  -profile:v NAME
               H.264 for decoders of this kind: `baseline`, `main` or `high`
               (the default)
  -b:a RATE    bitrate of AAC or Opus sound, all channels together, e.g.
               `192k` (default: 64k per channel)
  -q:a N       quality of AAC sound in place of a bitrate, from 0 (smallest)
               to 1 (best), e.g. `0.5`
  -threads N   how many threads decode H.264 or H.265, and how many encode. The
               output is the same for any number. 0, the default, keeps all
               CPU cores busy.
  -jobs N      how many 2-second AV1 segments to encode at once. More is
               faster but takes more memory: 4 at 1080p30 use about 2.1 GB.
               1 encodes the video in one piece. Default: one per 4 CPU
               cores, fewer when large frames would take more than 2 GB.
  -movflags faststart
               put an MP4's index at its front, so that it starts to play
               before all of it is there
  -movflags frag_keyframe
               write a fragmented MP4, which can be played while it is
               being written and needs no second pass
  -hls_time S  for .m3u8 output: seconds that a segment lasts at least. It ends
               at the next key picture after that (default 6)
  -hls_segment_type mpegts|fmp4
               what the segments are (default mpegts)
  -hls_playlist_type vod|event
               write the playlist at the end (vod, the default), or after each
               segment (event)
  -hls_list_size N
               a live playlist, written after each segment, with the last N.
               0 lists all of them
  -hls_flags delete_segments
               delete segments once they are off a live playlist for so long
               that no player needs them
  -y           overwrite OUTPUT if it already exists
  -n           never overwrite OUTPUT (the default)
  -v           log to stderr

Streams are copied unless a codec is named, so `-i in.mp4 out.mkv` and
`-i in.mp4 -c copy out.mkv` do the same thing. Sound that the output cannot
hold as it is becomes `aac` in .mp4, .m4a, .ts, .m3u8 and .aac files, `flac`
in .flac and `pcm_s16le` in .wav. `liteenc formats` lists what this build can
read and write.

exit codes:
  0  success
  1  the input could not be read, or processing failed
  2  bad usage
  3  this build cannot do what was asked (unsupported container or codec)
  4  OUTPUT exists and -y was not given

PATH may stand for numbered picture files: `shot%04d.png` is shot0001.png,
shot0002.png and so on. JPEG, PNG and BMP files are read and written that way.

examples:
  liteenc -i clip.h264 -c copy clip.mkv
  liteenc -i clip.mkv -c:v h264 -crf 21 -c:a aac clip.mp4
  liteenc -i clip.mp4 -c:v av1 -b:v 800k clip.webm
  liteenc -i clip.mp4 -c:v av1 -jobs 2 clip.webm
  liteenc -i clip.mp4 -c:v av1 -an clip.webm
  liteenc -i clip.mp4 -an -c:v rawvideo clip.y4m
  liteenc -i film.mkv -map 0:v:0 -map 0:a:1 -c copy film.mp4
  liteenc -i clip.mp4 -vn sound.wav
  liteenc -i clip.mp4 -vn -c:a copy sound.m4a
  liteenc -i clip.mp4 -c:v copy -c:a flac clip.mkv
  liteenc -i clip.mp4 -c:v h264 -hls_segment_type fmp4 clip.m3u8
  liteenc -i song.mp3 -ar 48000 -ac 1 song.wav
  liteenc -i song.flac -b:a 192k song.m4a
  liteenc -i song.flac -b:a 128k song.webm
  liteenc -framerate 24 -i shot%04d.png -c:v h264 shots.mp4
  liteenc -loop 1 -i cover.jpg -t 10 -c:v h264 cover.mp4
  liteenc -ss 1:30 -to 2:15.5 -i clip.mp4 -c:v h264 -c:a aac scene.mp4
  liteenc -i clip.mp4 -vf scale=1280:-2,fps=30 -c:v h264 small.mp4
  liteenc -i clip.mp4 -frames:v 1 cover.jpg
  liteenc -i clip.mp4 -r 1 frame%04d.png
  liteenc -i clip.mp4 -r 12 clip.gif
  liteenc probe clip.mkv";

/// What the user asked for.
// There is one of these in a run.
#[allow(clippy::large_enum_variant)]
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

/// The options for picture files, on both sides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PictureOptions {
    /// `-start_number` before `-i`.
    pub input_start: Option<u32>,
    /// `-start_number` after `-i`.
    pub output_start: Option<u32>,
    /// `-loop 1` before `-i`.
    pub is_looped: bool,
    /// `-loop` after `-i`: how often a GIF file starts again, -1 for never and
    /// 0 for without end.
    pub repeats: Option<i32>,
    /// `-frames:v`.
    pub count: Option<u64>,
    /// `-q:v`.
    pub scale: Option<u8>,
}

/// `-ss`, `-t` and `-to` on one side of `-i`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Part {
    pub start: Option<Duration>,
    pub length: Option<Duration>,
    /// Does not count when there is a `length`.
    pub end: Option<Duration>,
}

impl Part {
    /// From where to where, with [`Duration::MAX`] for no end.
    fn range(&self) -> Range<Duration> {
        let start = self.start.unwrap_or_default();
        let end = self.length.map(|length| start.saturating_add(length)).or(self.end);
        start..end.unwrap_or(Duration::MAX)
    }
}

/// The options that only our H.264 encoder takes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H264Options {
    /// `-crf`.
    pub quality: Option<f32>,
    /// `-qp`.
    pub quantizer: Option<u8>,
    /// `-maxrate`, in bits per second. Never without `buffer`.
    pub max_rate: Option<u64>,
    /// `-bufsize`, in bits. Never without `max_rate`.
    pub buffer: Option<u64>,
    /// `-preset`.
    pub effort: Option<Effort>,
    /// `-g`.
    pub keyframe_interval: Option<u32>,
    /// `-profile:v`.
    pub profile: Option<Profile>,
}

impl H264Options {
    /// The first of them that was given.
    pub fn first(&self) -> Option<&'static str> {
        [
            (self.quality.is_some(), "-crf"),
            (self.quantizer.is_some(), "-qp"),
            (self.max_rate.is_some(), "-maxrate"),
            (self.buffer.is_some(), "-bufsize"),
            (self.effort.is_some(), "-preset"),
            (self.keyframe_interval.is_some(), "-g"),
            (self.profile.is_some(), "-profile:v"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
    }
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
    pub output_frame_rate: Option<(u32, u32)>,
    /// `-b:v`, in bits per second.
    pub video_bitrate: Option<i32>,
    pub h264: H264Options,
    pub pictures: PictureOptions,
    /// `-vf` and `-s`.
    pub filters: Vec<Filter>,
    /// `-map`. Without any, all streams go into the output.
    pub maps: Vec<Map>,
    /// The part of the input to read.
    pub input_part: Part,
    /// The part of that to write.
    pub output_part: Part,
    /// `-shortest`: end with the stream that ends first.
    pub shortest: bool,
    /// Explicit `-jobs`; `None` lets the encoder pick from the CPU count and
    /// frame size.
    pub jobs: Option<NonZeroUsize>,
    /// `-threads`: how many threads decode H.264 or H.265 and how many encode,
    /// 0 for all CPU cores.
    pub threads: usize,
    /// `-an`: leave out every sound track.
    pub no_audio: bool,
    /// `-vn`: leave out every video track.
    pub no_video: bool,
    /// `-af`. Its sample rate is that of `-ar`, unless that is given too.
    pub sound_filters: Option<SoundFilters>,
    /// `-ar`, in Hz.
    pub sample_rate: Option<u32>,
    /// `-ac`.
    pub channels: Option<u8>,
    pub sample_size: Option<SampleSize>,
    /// `-b:a`, in bits per second for all channels together.
    pub audio_bitrate: Option<u32>,
    /// `-q:a`, from 0 to 1.
    pub audio_quality: Option<f32>,
    /// `-movflags frag_keyframe`: write a fragmented MP4.
    pub fragmented: bool,
    /// `-movflags faststart`: put an MP4's index in front of its packets.
    pub index_first: bool,
    /// The `-hls_` options, if there is any.
    pub hls: Option<HlsArgs>,
    pub overwrite: bool,
    pub verbose: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HlsArgs {
    pub time: Option<Duration>,
    pub is_mp4: bool,
    pub is_event: bool,
    /// How many segments a live playlist lists. `None` lists all.
    pub live: Option<usize>,
    pub deletes: bool,
}

impl TranscodeArgs {
    pub fn has_mp4_segments(&self) -> bool {
        self.hls.as_ref().is_some_and(|hls| hls.is_mp4)
    }

    /// The container that packets for `output` go into: for a playlist, the
    /// one its segments have.
    pub fn packet_container(&self, output: Container) -> Container {
        match output {
            Container::Hls if self.has_mp4_segments() => Container::Mp4,
            Container::Hls => Container::MpegTs,
            other => other,
        }
    }

    /// What to write for a .m3u8 output.
    pub fn hls_options(&self) -> HlsOptions {
        let args = self.hls.clone().unwrap_or_default();
        let usual = HlsOptions::default();
        HlsOptions {
            target: args.time.unwrap_or(usual.target),
            format: if args.is_mp4 { SegmentFormat::Mp4 } else { SegmentFormat::Ts },
            kind: match args.live {
                Some(segments) => PlaylistKind::Live {
                    segments,
                    delete: args.deletes,
                },
                None if args.is_event => PlaylistKind::Event,
                None => PlaylistKind::OnDemand,
            },
            ..usual
        }
    }

    /// The frame rate that was given for the output's pictures. Without one
    /// they have the input's.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        self.output_frame_rate.or(self.input_frame_rate.map(|fps| (fps, 1)))
    }

    /// The part of the input that the output gets, counted from where the input
    /// starts, or `None` for all of it. It has [`Duration::MAX`] for no end.
    pub fn cut(&self) -> Option<Range<Duration>> {
        let (input, output) = (self.input_part.range(), self.output_part.range());
        let after = |time: Duration| input.start.saturating_add(time);
        let cut = after(output.start)..after(output.end).min(input.end);
        (cut != (Duration::ZERO..Duration::MAX)).then_some(cut)
    }

    /// The first option given that only converted sound can follow.
    pub fn sound_change(&self) -> Option<&'static str> {
        [
            (self.sound_filters.is_some(), "-af"),
            (self.sample_rate.is_some(), "-ar"),
            (self.channels.is_some(), "-ac"),
            (self.sample_size.is_some(), "-sample_fmt"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
        .or(self.sound_rate())
    }

    /// The option given that sets the size of AAC sound.
    pub fn sound_rate(&self) -> Option<&'static str> {
        let quality = self.audio_quality.map(|_| "-q:a");
        self.audio_bitrate.map(|_| "-b:a").or(quality)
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
    let mut video_bitrate = None;
    let mut h264 = H264Options::default();
    let mut pictures = PictureOptions::default();
    let mut filters = Vec::new();
    let mut size = None;
    let mut maps = Vec::new();
    let mut shortest = false;
    let mut parts = [Part::default(); 2];
    let mut jobs = None;
    let mut threads = 0;
    let mut no_audio = false;
    let mut fragmented = false;
    let mut hls: Option<HlsArgs> = None;
    let mut playlist_type = None;
    let mut index_first = false;
    let mut audio_flag = false;
    let mut no_video = false;
    let mut video_flag = None;
    let mut sound_filters: Option<SoundFilters> = None;
    let mut sample_rate = None;
    let mut channels = None;
    let mut sample_size = None;
    let mut audio_bitrate = None;
    let mut audio_quality = None;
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
            "-r" if for_output => {
                output_frame_rate =
                    Some(filters::rate(value(&mut it, "-r")?).map_err(|e| in_option("-r", &e))?);
            }
            "-r" => input_frame_rate = Some(frame_rate(value(&mut it, "-r")?)?),
            "-framerate" => {
                if for_output {
                    return err("`-framerate` goes before -i; after it, use -r");
                }
                input_frame_rate = Some(frame_rate(value(&mut it, "-framerate")?)?);
            }
            "-ss" | "-t" | "-to" => {
                let time = Some(time(value(&mut it, arg)?, arg)?);
                let part = &mut parts[usize::from(for_output)];
                match arg.as_str() {
                    "-ss" => part.start = time,
                    "-t" => part.length = time,
                    _ => part.end = time,
                }
            }
            "-start_number" => {
                let start = whole(value(&mut it, "-start_number")?, "-start_number", 0, i32::MAX)?;
                *if for_output {
                    &mut pictures.output_start
                } else {
                    &mut pictures.input_start
                } = Some(start.unsigned_abs());
            }
            "-loop" => {
                let text = value(&mut it, "-loop")?;
                if for_output {
                    pictures.repeats = Some(whole(text, "-loop", -1, 65_534)?);
                } else {
                    pictures.is_looped = whole(text, "-loop", 0, 1)? == 1;
                }
            }
            "-vf" | "-filter:v" | "-s" | "-af" | "-filter:a" | "-map" if !for_output => {
                return err(format!("`{arg}` goes after -i: it is for the output"));
            }
            "-vf" | "-filter:v" => {
                filters = filters::parse(value(&mut it, arg)?).map_err(|e| in_option(arg, &e))?;
            }
            "-s" => {
                size = Some(filters::scale_to(value(&mut it, "-s")?).map_err(|e| in_option(arg, &e))?);
            }
            "-af" | "-filter:a" => {
                let filters = SoundFilters::new(value(&mut it, arg)?);
                sound_filters = Some(filters.map_err(|e| in_option(arg, &e))?);
            }
            "-map" => {
                maps.push(Map::new(value(&mut it, "-map")?).map_err(|e| in_option(arg, &e))?);
            }
            "-frames:v" | "-vframes" => {
                pictures.count = Some(positive(value(&mut it, arg)?, arg, "number of pictures")?);
            }
            "-q:v" | "-qscale:v" => {
                pictures.scale = Some(whole(value(&mut it, arg)?, arg, 1, 31)? as u8);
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
            "-shortest" => shortest = true,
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
            "-movflags" => {
                let flags = value(&mut it, "-movflags")?;
                for flag in flags.strip_prefix('+').unwrap_or(flags).split('+') {
                    match flag {
                        "faststart" => index_first = true,
                        "frag_keyframe" => fragmented = true,
                        other => {
                            return err(format!(
                                "`-movflags` knows faststart and frag_keyframe, not `{other}`"
                            ));
                        }
                    }
                }
            }
            "-hls_time" => {
                let text = value(&mut it, "-hls_time")?;
                let time = text.parse().ok().and_then(|s| Duration::try_from_secs_f64(s).ok());
                hls.get_or_insert_default().time = Some(time.ok_or_else(|| {
                    UsageError(format!("`-hls_time` needs a number of seconds, got `{text}`"))
                })?);
            }
            "-hls_segment_type" => {
                hls.get_or_insert_default().is_mp4 = match value(&mut it, "-hls_segment_type")? {
                    "mpegts" => false,
                    "fmp4" => true,
                    other => {
                        return err(format!(
                            "`-hls_segment_type` is mpegts or fmp4, not `{other}`"
                        ));
                    }
                };
            }
            "-hls_playlist_type" => {
                let name = value(&mut it, "-hls_playlist_type")?;
                hls.get_or_insert_default().is_event = match name {
                    "vod" => false,
                    "event" => true,
                    other => {
                        return err(format!(
                            "`-hls_playlist_type` is vod or event, not `{other}`"
                        ));
                    }
                };
                playlist_type = Some(name);
            }
            "-hls_list_size" => {
                let text = value(&mut it, "-hls_list_size")?;
                let count: usize = text.parse().map_err(|_| {
                    UsageError(format!("`-hls_list_size` needs a number, got `{text}`"))
                })?;
                hls.get_or_insert_default().live = (count > 0).then_some(count);
            }
            "-hls_flags" => match value(&mut it, "-hls_flags")? {
                "delete_segments" | "+delete_segments" => {
                    hls.get_or_insert_default().deletes = true;
                }
                other => {
                    return err(format!("`-hls_flags` knows only delete_segments, not `{other}`"))
                }
            },
            "-b:v" => video_bitrate = Some(bitrate(value(&mut it, "-b:v")?, "-b:v")?),
            "-crf" => h264.quality = Some(quality(value(&mut it, "-crf")?)?),
            "-qp" => h264.quantizer = Some(quantizer(value(&mut it, "-qp")?)?),
            "-maxrate" | "-maxrate:v" => {
                let rate = bitrate(value(&mut it, arg)?, arg)?;
                h264.max_rate = Some(u64::from(rate.unsigned_abs()));
            }
            "-bufsize" | "-bufsize:v" => {
                let size = bitrate(value(&mut it, arg)?, arg)?;
                h264.buffer = Some(u64::from(size.unsigned_abs()));
            }
            "-preset" | "-preset:v" => h264.effort = Some(effort(value(&mut it, arg)?)?),
            "-g" => {
                let count = positive(value(&mut it, "-g")?, "-g", "number of pictures")?;
                h264.keyframe_interval = Some(count);
            }
            "-profile:v" => h264.profile = Some(profile(value(&mut it, "-profile:v")?)?),
            "-b:a" | "-ab" => {
                audio_bitrate = Some(bitrate(value(&mut it, arg)?, arg)?.unsigned_abs());
            }
            "-q:a" | "-aq" => audio_quality = Some(sound_quality(value(&mut it, arg)?)?),
            "-jobs" => jobs = Some(job_count(value(&mut it, "-jobs")?)?),
            "-threads" => threads = thread_count(value(&mut it, "-threads")?)?,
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

    if let Some(hls) = &hls {
        if let (Some(name), Some(_)) = (playlist_type, hls.live) {
            return err(format!(
                "a playlist of the last segments only (`-hls_list_size`) is never `{name}`"
            ));
        }
        if hls.deletes && hls.live.is_none() {
            return err("`-hls_flags delete_segments` needs `-hls_list_size`");
        }
    }

    filters.extend(size);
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
        h264,
        pictures,
        filters,
        maps,
        input_part: parts[0],
        output_part: parts[1],
        shortest,
        jobs,
        threads,
        no_audio,
        no_video,
        sample_rate: sample_rate.or(sound_filters.as_ref().and_then(|f| f.sample_rate)),
        sound_filters,
        channels,
        sample_size,
        audio_bitrate,
        audio_quality,
        fragmented,
        hls,
        index_first,
        overwrite,
        verbose,
    };
    let is_empty = |range: Range<Duration>| range.start >= range.end;
    if parts.iter().any(|part| is_empty(part.range())) || args.cut().is_some_and(is_empty) {
        return err("`-ss`, `-t` and `-to` leave nothing: the end is not after the start");
    }
    let h264 = &args.h264;
    if let (Some(flag), false) = (h264.first(), matches!(args.video, CodecSpec::To(_))) {
        return err(format!("`{flag}` is for making H.264; add -c:v h264"));
    }
    let sizes = [
        (h264.quality.is_some(), "-crf"),
        (h264.quantizer.is_some(), "-qp"),
        (args.video_bitrate.is_some(), "-b:v"),
    ];
    let sizes: Vec<&str> = sizes.iter().filter(|(given, _)| *given).map(|(_, f)| *f).collect();
    if let [first, second, ..] = sizes[..] {
        return err(format!(
            "`{first}` and `{second}` are two ways to set the same thing; give one of them"
        ));
    }
    if h264.max_rate.is_some() != h264.buffer.is_some() {
        return err("`-maxrate` and `-bufsize` only mean something together");
    }
    if h264.max_rate.is_some() && h264.quantizer.is_some() {
        return err("`-maxrate` cannot be kept with `-qp`; use -crf or -b:v");
    }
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
    if args.audio_bitrate.is_some() && args.audio_quality.is_some() {
        return err("`-b:a` and `-q:a` are two ways to set the same thing; give one of them");
    }
    Ok(args)
}

fn in_option(flag: &str, reason: &str) -> UsageError {
    UsageError(format!("`{flag}`: {reason}"))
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

fn time(value: &str, flag: &str) -> Result<Duration, UsageError> {
    read_time(value).ok_or_else(|| {
        UsageError(format!("`{flag}` needs a time like `12.5` or `1:02:03.5`, got `{value}`"))
    })
}

/// Seconds or `[HH:]MM:SS`, either with a fraction. ffmpeg's units `s`, `ms`
/// and `us` may follow a plain number.
fn read_time(value: &str) -> Option<Duration> {
    let unit = |name| value.strip_suffix(name).filter(|_| !value.contains(':'));
    let (number, per_second) = if let Some(number) = unit("ms") {
        (number, 1_000)
    } else if let Some(number) = unit("us") {
        (number, 1_000_000)
    } else {
        (unit("s").unwrap_or(value), 1)
    };
    let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
    let is_number = |text: &str| text.bytes().all(|byte| byte.is_ascii_digit());
    let fields: Vec<&str> = whole.split(':').collect();
    if fields.len() > 3 || !is_number(fraction) || (whole.is_empty() && fraction.is_empty()) {
        return None;
    }
    let mut seconds = 0_u64;
    for (place, field) in fields.iter().enumerate() {
        let field = if whole.is_empty() { "0" } else { field };
        let number: u64 = field.parse().ok().filter(|_| is_number(field))?;
        if place > 0 && number > 59 {
            return None;
        }
        seconds = seconds.checked_mul(60)?.checked_add(number)?;
    }
    let nanos = format!("{fraction:0<9}")[..9].parse().ok()?;
    // More than any file has, and far from the most a `Duration` holds.
    (seconds < 1 << 40).then(|| Duration::new(seconds, nanos) / per_second)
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

/// A whole number between two others.
fn whole(value: &str, flag: &str, least: i32, most: i32) -> Result<i32, UsageError> {
    match value.parse() {
        Ok(number) if (least..=most).contains(&number) => Ok(number),
        _ => err(format!("`{flag}` needs a number from {least} to {most}, got `{value}`")),
    }
}

fn job_count(value: &str) -> Result<NonZeroUsize, UsageError> {
    value.parse().map_err(|_| {
        UsageError(format!(
            "`-jobs` needs a positive whole number, got `{value}`"
        ))
    })
}

/// More than this are never of use, and each one is a thread of the system.
const MAX_THREADS: usize = 256;

fn thread_count(value: &str) -> Result<usize, UsageError> {
    match value.parse() {
        Ok(count) if count <= MAX_THREADS => Ok(count),
        _ => err(format!(
            "`-threads` needs a whole number from 0 to {MAX_THREADS}, got `{value}`"
        )),
    }
}

/// Parse a bitrate with ffmpeg's `k`/`M` suffixes, which are powers of ten,
/// not of two.
fn bitrate(value: &str, flag: &str) -> Result<i32, UsageError> {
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
            "`{flag}` needs a positive bitrate like `800k` or `1M`, got `{value}`"
        )),
    }
}

fn quality(value: &str) -> Result<f32, UsageError> {
    match value.parse() {
        Ok(number) if (0.0..=51.0).contains(&number) => Ok(number),
        _ => err(format!("`-crf` needs a number from 0 to 51, got `{value}`")),
    }
}

fn quantizer(value: &str) -> Result<u8, UsageError> {
    match value.parse() {
        Ok(number) if number <= 51 => Ok(number),
        _ => err(format!("`-qp` needs a whole number from 0 to 51, got `{value}`")),
    }
}

/// ffmpeg has ten presets, our encoder three.
fn effort(name: &str) -> Result<Effort, UsageError> {
    match name {
        "ultrafast" | "superfast" | "veryfast" => Ok(Effort::Fast),
        "faster" | "fast" | "medium" => Ok(Effort::Normal),
        "slow" | "slower" | "veryslow" | "placebo" => Ok(Effort::Slow),
        _ => err(format!("`-preset` is veryfast, medium or slow, not `{name}`")),
    }
}

fn profile(name: &str) -> Result<Profile, UsageError> {
    match name {
        "baseline" => Ok(Profile::Baseline),
        "main" => Ok(Profile::Main),
        "high" => Ok(Profile::High),
        _ => err(format!("`-profile:v` is baseline, main or high, not `{name}`")),
    }
}

fn sound_quality(value: &str) -> Result<f32, UsageError> {
    match value.parse() {
        Ok(quality) if (0.0..=1.0).contains(&quality) => Ok(quality),
        _ => err(format!("`-q:a` needs a quality from 0 to 1, got `{value}`")),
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
    fn options_for_picture_files_go_by_their_side() {
        let t = transcode(&[
            "-framerate", "24", "-start_number", "3", "-loop", "1", "-i", "a%d.png",
            "-start_number", "0", "-frames:v", "9", "-q:v", "5", "-loop", "-1", "b%d.jpg",
        ]);
        assert_eq!(t.input_frame_rate, Some(24));
        let expected = PictureOptions {
            input_start: Some(3),
            output_start: Some(0),
            is_looped: true,
            repeats: Some(-1),
            count: Some(9),
            scale: Some(5),
        };
        assert_eq!(t.pictures, expected);
        for wrong in [
            &["-i", "a.mp4", "-framerate", "24", "b.jpg"][..],
            &["-loop", "2", "-i", "a.jpg", "b.mp4"],
            &["-i", "a.mp4", "-q:v", "32", "b.jpg"],
            &["-i", "a.mp4", "-frames:v", "0", "b.jpg"],
        ] {
            assert!(parse_args(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn times_are_seconds_or_a_clock() {
        for (text, millis) in [
            ("12", 12_000),
            ("12.5", 12_500),
            (".25", 250),
            ("3.", 3_000),
            ("1:02", 62_000),
            ("01:02:03.004", 3_723_004),
            ("90:00", 5_400_000),
            ("250ms", 250),
            ("1.5s", 1_500),
            ("2000us", 2),
        ] {
            assert_eq!(time(text, "-ss"), Ok(Duration::from_millis(millis)), "{text}");
        }
        assert_eq!(time("0.0333666669", "-t"), Ok(Duration::from_nanos(33_366_666)));
        for wrong in ["", ".", "-1", "+1", "1:60", "1:2:3:4", ":5", "1:", "1:2ms", "1e3", "x"] {
            assert!(time(wrong, "-to").unwrap_err().0.contains("`-to`"), "{wrong}");
        }
        assert!(time("99999999999999999999", "-ss").is_err());
        assert!(time("1099511627775", "-ss").is_ok() && time("1099511627776", "-ss").is_err());
    }

    #[test]
    fn both_places_of_a_cut_count() {
        let cut = |args: &[&str]| {
            let cut = transcode(args).cut()?;
            let end = Some(cut.end).filter(|&end| end < Duration::MAX);
            Some((cut.start.as_secs(), end.map(|end| end.as_secs())))
        };
        assert_eq!(cut(&["-i", "a", "b.mkv"]), None);
        assert_eq!(cut(&["-ss", "0", "-i", "a", "b.mkv"]), None);
        assert_eq!(cut(&["-ss", "5", "-i", "a", "b.mkv"]), Some((5, None)));
        assert_eq!(cut(&["-to", "5", "-i", "a", "b.mkv"]), Some((0, Some(5))));
        assert_eq!(cut(&["-ss", "3", "-i", "a", "-to", "5", "b.mkv"]), Some((3, Some(8))));
        assert_eq!(cut(&["-i", "a", "-ss", "3", "-to", "5", "b.mkv"]), Some((3, Some(5))));
        let both = ["-ss", "3", "-t", "6", "-i", "a", "-ss", "1", "-t", "7", "b.mkv"];
        assert_eq!(cut(&both), Some((4, Some(9))));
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
        assert_eq!(t.output_frame_rate, Some((15, 1)));
        assert_eq!(t.frame_rate(), Some((15, 1)));
    }

    #[test]
    fn the_output_has_the_frame_rate_given_for_the_input() {
        let t = transcode(&["-r", "30", "-i", "in.h264", "-c:v", "av1", "out.webm"]);
        assert_eq!((t.input_frame_rate, t.output_frame_rate), (Some(30), None));
        assert_eq!(t.frame_rate(), Some((30, 1)));
        let detected = transcode(&["-i", "in.h264", "-c:v", "av1", "out.webm"]);
        assert_eq!(detected.frame_rate(), None);
    }

    #[test]
    fn defaults_match_the_documented_ones() {
        let t = transcode(&["-i", "in.h264", "out.mkv"]);
        assert_eq!(t.input_frame_rate, None);
        assert_eq!((t.video_bitrate, t.h264), (None, H264Options::default()));
        assert_eq!(t.jobs, None);
        assert_eq!(t.threads, 0);
        assert!(!t.no_audio);
        assert!(!t.overwrite);
        assert!(!t.verbose);
    }

    #[test]
    fn bitrate_suffixes_are_powers_of_ten() {
        assert_eq!(bitrate("1000", "-b:v").unwrap(), 1_000);
        assert_eq!(bitrate("800k", "-b:v").unwrap(), 800_000);
        assert_eq!(bitrate("2M", "-b:v").unwrap(), 2_000_000);
        assert!(bitrate("0", "-b:v").is_err());
        assert!(bitrate("-5", "-b:v").is_err());
        assert!(bitrate("fast", "-b:v").is_err());
        assert!(bitrate("9999M", "-b:v").is_err(), "must not wrap around i32");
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

    /// ffmpeg takes it before or after the input.
    #[test]
    fn threads_takes_a_whole_number_or_zero_for_all_cores() {
        let t = transcode(&["-threads", "4", "-i", "a.h264", "b.mkv"]);
        assert_eq!(t.threads, 4);
        let t = transcode(&["-i", "a.h264", "-threads", "0", "b.mkv"]);
        assert_eq!(t.threads, 0);
        for bad in ["-1", "2.5", "all", "", "257", "99999999999999999999"] {
            assert!(
                parse_args(&["-i", "a.h264", "-threads", bad, "b.mkv"]).is_err(),
                "-threads {bad:?} must be rejected"
            );
        }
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
            ("-b:a", "0"),
            ("-b:a", "loud"),
            ("-q:a", "1.1"),
            ("-q:a", "-0.1"),
            ("-q:a", "NaN"),
        ] {
            assert!(usage_error(&[flag, bad, "out.wav"]).contains(flag), "{flag} {bad}");
        }
    }

    #[test]
    fn h264_options_are_read_and_checked() {
        let t = transcode(&[
            "-i", "in.mp4", "-c:v", "h264", "-crf", "20.5", "-maxrate", "4M", "-bufsize", "8M",
            "-preset", "slow", "-g", "48", "-profile:v", "main", "out.mp4",
        ]);
        let expected = H264Options {
            quality: Some(20.5),
            quantizer: None,
            max_rate: Some(4_000_000),
            buffer: Some(8_000_000),
            effort: Some(Effort::Slow),
            keyframe_interval: Some(48),
            profile: Some(Profile::Main),
        };
        assert_eq!(t.h264, expected);
        for (flag, bad) in [
            ("-crf", "52"),
            ("-crf", "-1"),
            ("-crf", "NaN"),
            ("-qp", "52"),
            ("-qp", "20.5"),
            ("-maxrate", "0"),
            ("-bufsize", "big"),
            ("-preset", "quick"),
            ("-g", "0"),
            ("-profile:v", "high10"),
        ] {
            let error = usage_error(&["-c:v", "h264", flag, bad, "out.mp4"]);
            assert!(error.contains(flag) && error.contains(bad), "{error}");
        }
    }

    #[test]
    fn h264_options_that_do_not_go_together_are_refused() {
        for (options, reason) in [
            (&["-crf", "20"][..], "add -c:v h264"),
            (&["-c", "copy", "-preset", "slow"], "add -c:v h264"),
            (&["-c:v", "h264", "-crf", "20", "-b:v", "1M"], "one of them"),
            (&["-c:v", "h264", "-crf", "20", "-qp", "20"], "one of them"),
            (&["-c:v", "h264", "-maxrate", "1M"], "together"),
            (&["-c:v", "h264", "-bufsize", "1M"], "together"),
            (&["-c:v", "h264", "-qp", "20", "-maxrate", "1M", "-bufsize", "1M"], "-qp"),
        ] {
            let error = usage_error(&[options, &["out.mp4"]].concat());
            assert!(error.contains(reason), "{options:?}: {error}");
        }
    }

    #[test]
    fn aac_has_a_bit_rate_or_a_quality() {
        let t = transcode(&["-i", "in.wav", "-b:a", "192k", "out.m4a"]);
        assert_eq!((t.audio_bitrate, t.audio_quality), (Some(192_000), None));
        assert_eq!((t.sound_rate(), t.sound_change()), (Some("-b:a"), Some("-b:a")));
        let t = transcode(&["-i", "in.wav", "-c:a", "aac", "-q:a", "0.5", "out.m4a"]);
        assert_eq!((t.audio_bitrate, t.audio_quality), (None, Some(0.5)));
        assert_eq!(t.sound_rate(), Some("-q:a"));
        assert!(usage_error(&["-q:a", "0.5", "-b:a", "64k", "out.m4a"]).contains("one of them"));
    }

    #[test]
    fn copied_sound_cannot_be_changed() {
        for change in [["-ar", "48000"], ["-ac", "1"], ["-sample_fmt", "s16"], ["-b:a", "96k"]] {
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
    fn hls_options_go_together() {
        let args = |options: &[&str]| {
            let all = [&["-i", "in.mp4"], options, &["out.m3u8"]].concat();
            transcode(&all).hls_options()
        };
        assert_eq!(args(&[]).target, Duration::from_secs(6));
        assert_eq!(args(&[]).kind, PlaylistKind::OnDemand);
        assert_eq!(args(&["-hls_time", "2.5"]).target, Duration::from_millis(2500));
        assert_eq!(args(&["-hls_segment_type", "fmp4"]).format, SegmentFormat::Mp4);
        assert_eq!(args(&["-hls_playlist_type", "event"]).kind, PlaylistKind::Event);
        assert_eq!(args(&["-hls_list_size", "0"]).kind, PlaylistKind::OnDemand);
        let live = args(&["-hls_list_size", "5", "-hls_flags", "delete_segments"]);
        let kind = PlaylistKind::Live {
            segments: 5,
            delete: true,
        };
        assert_eq!(live.kind, kind);
        for wrong in [
            &["-hls_time", "-1"][..],
            &["-hls_time", "x"],
            &["-hls_segment_type", "aac"],
            &["-hls_flags", "delete_segments"],
            &["-hls_flags", "append_list"],
            &["-hls_list_size", "5", "-hls_playlist_type", "vod"],
        ] {
            assert!(parse_args(&[&["-i", "in.mp4"], wrong, &["out.m3u8"]].concat()).is_err());
        }
    }

    #[test]
    fn movflags_knows_two_flags() {
        assert!(!transcode(&["-i", "in.mp4", "out.mp4"]).fragmented);
        for flag in ["frag_keyframe", "+frag_keyframe"] {
            assert!(transcode(&["-i", "in.mp4", "-movflags", flag, "out.mp4"]).fragmented);
        }
        for (flags, expected) in [
            ("faststart", (true, false)),
            ("+faststart", (true, false)),
            ("+frag_keyframe+faststart", (true, true)),
        ] {
            let t = transcode(&["-i", "in.mp4", "-movflags", flags, "out.mp4"]);
            assert_eq!((t.index_first, t.fragmented), expected, "{flags}");
        }
        for flags in ["", "+", "fast", "faststart+", "faststart,frag_keyframe"] {
            assert!(usage_error(&["-movflags", flags, "out.mp4"]).contains("-movflags"));
        }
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
