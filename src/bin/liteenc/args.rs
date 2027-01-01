//! `liteenc` argument parsing.
//!
//! Hand-rolled rather than derived from a parser crate. ffmpeg's surface is
//! not the shape argument crates model: `-c:v` is not a valid long or short
//! option name anywhere, and the meaning of `-f` and `-r` depends on whether
//! they appear before or after `-i`. Encoding those rules directly is smaller
//! than fighting a crate into them, and costs no dependency.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

use lite_encoder::codec::{bitstream, deflate};
use lite_encoder::codec::h264_encode::{Effort, Profile};
use lite_encoder::codec::prores;
use lite_encoder::codec::still::TiffPacking;
use lite_encoder::demux::images::NamePattern;
use lite_encoder::filter::PixelFormat;
use lite_encoder::media::{Codec, Colour, Id3Version, PixelAspect, Timecode};
use lite_encoder::mux::checksum::Digest;
use lite_encoder::mux::dash::DashOptions;
use lite_encoder::mux::hls::{HlsOptions, PlaylistKind, SegmentFormat, SegmentNames};
use lite_encoder::probe::{container_from_path, Container};
use lite_encoder::registry;

use crate::about::{self, AboutArgs};
use crate::colours;
use crate::complex::{self, Complex};
use crate::dash;
use crate::filters::{self, Filter};
use crate::maps::{Kind, Map};
use crate::mpeg2::Mpeg2Args;
use crate::programme::{self, ProgrammeArgs};
use crate::say::Level;
use crate::attached::{self, Dump};
use crate::changed::Turn;
use crate::segments::{ListFormat, SegmentArgs};
use crate::tee;
use crate::several::Share;
use crate::sound_filters::SoundFilters;
use crate::subtitles;

/// Frame rate assumed for an elementary Annex B input, which carries no
/// timestamps of its own. ffmpeg's default for the same case.
pub const DEFAULT_FRAME_RATE: u32 = 25;

/// Target bitrate of AV1 video in bits per second when none is given. Matches
/// the camera-scale 1080p bitrate the encoder's settings were tuned against.
#[cfg_attr(not(feature = "av1"), allow(dead_code))]
pub const DEFAULT_VIDEO_BITRATE: i32 = 1_000_000;

/// ffmpeg's names for writing one file after the other.
const SEGMENT_FORMATS: [&str; 3] = ["segment", "stream_segment", "ssegment"];

/// Bitstream filters of ffmpeg whose work is done here wherever it is needed.
const NEEDLESS_FILTERS: [&str; 9] = [
    "h264_mp4toannexb",
    "hevc_mp4toannexb",
    "aac_adtstoasc",
    "mpeg4_unpack_bframes",
    "extract_extradata",
    "vp9_superframe",
    "vp9_superframe_split",
    "av1_frame_merge",
    "null",
];

/// Options of ffmpeg's that take a value, for things that need no option here:
/// how much of the input is looked at, how streams wait for each other, and
/// what is let through.
const NO_EFFECT: [&str; 29] = [
    "-application",
    "-apply_phase_inv",
    "-mapping_family",
    "-packet_loss",
    "-strict",
    "-fflags",
    "-err_detect",
    "-analyzeduration",
    "-probesize",
    "-thread_queue_size",
    "-max_muxing_queue_size",
    "-max_interleave_delta",
    "-avoid_negative_ts",
    "-muxdelay",
    "-muxpreload",
    "-flush_packets",
    "-hwaccel",
    "-hwaccel_device",
    "-hwaccel_output_format",
    "-video_track_timescale",
    "-hls_allow_cache",
    "-filter_threads",
    "-filter_complex_threads",
    "-max_alloc",
    "-passlogfile",
    "-segment_list_flags",
    "-max_delay",
    "-ignore_chapters",
    "-pkt_size",
];

/// The same for those that take none.
const NO_EFFECT_ALONE: [&str; 9] = [
    "-hide_banner",
    "-nostdin",
    "-stdin",
    // There is no data.
    "-dn",
    "-autorotate",
    "-benchmark",
    "-ignore_unknown",
    "-copy_unknown",
    "-accurate_seek",
];

pub const USAGE: &str = "\
usage:
  liteenc [INPUT OPTIONS] -i INPUT [[INPUT OPTIONS] -i INPUT]...
          [OUTPUT OPTIONS] OUTPUT [[OUTPUT OPTIONS] OUTPUT]...
  liteenc probe [-f FORMAT] INPUT
  liteenc formats
  liteenc --help | --version

A Rust-native ffmpeg alternative: demux, decode, encode, mux.

transcode options:
  -i PATH      input file (required). With several, the streams of all go into
               one output, all starting together. Without -map those are one
               video, one sound and one track of subtitles: what a file marks
               to be played, or else the largest video, the sound with the
               most channels and the first subtitles. What is said to go
               before -i here goes before that of its input, all else behind
               the last one
  -itsoffset S
               before -i: play this input S seconds later than the others, or
               earlier with a minus
  -itsscale N  before -i: all its times are N times as long, so that 2 plays
               it at half the speed. With `-c copy` nothing is converted
  -o PATH      output file; a trailing positional argument means the same.
               For both, `-` is standard input or output; name the output's
               format with -f then. With several outputs, each has the options
               in front of it, back to the one before: -i in.mov film.mp4
               -s 640x360 small.mp4 -vn sound.mp3. They are written at the
               same time, and an output of -filter_complex goes into the file
               whose -map names it
  -f FORMAT    container format. Before -i it forces the input's, after -i the
               output's. By default the input is sniffed from its bytes and
               the output taken from its file extension.
  -r FPS       frame rate. Before -i, the rate used to synthesize timestamps
               for an elementary Annex B input (default: the SPS VUI timing
               when present, else 25). After -i, the rate of the output
               like `25`, `29.97` or `30000/1001`: pictures are left out or
               repeated for it, as with the filter `fps` behind all others
               (default: the input's pictures at their own times)
  -fps_mode cfr|vfr
               whether pictures that come unevenly are repeated or left out to
               get an even rate, that of the input (default: cfr for numbered
               pictures and other files that have no times, vfr for the rest)
  -framerate FPS
               before -i, for numbered picture files and raw video: how many
               pictures there are to a second (default: 25)
  -f rawvideo -s WxH [-pix_fmt FMT]
               before -i: an input of nothing but pictures, of this size
  -f s16le [-ar RATE] [-ac N]
               before -i: an input of nothing but samples (default: 44100 Hz
               and 1 channel). u8, s24le, s32le, f32le and f64le are others,
               and so are the alaw and mulaw of telephones.
               After -i this is an output of nothing but samples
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
  -pattern_type glob
               before -i: the input is all picture files that a name such as
               'shot*.png' goes with, in the order of their names
  -sseof -TIME before -i: start so long before the end
  -re          before -i: read no faster than it plays
  -noautorotate
               before -i: converted pictures stay as they are stored, even if
               the file says to turn them
  -display_rotation DEGREES [-display_hflip] [-display_vflip]
               before -i: turn this input against the clock, whatever the file
               says. Copied pictures are not touched: the output says it too
  -skip_frame nokey
               before -i: only key pictures, which is fast for thumbnails
  -stream_loop N
               before -i: play this input N times more, or with -1 without end;
               -t, -shortest or -frames:v says how long then
  -f concat    before -i: the input is a list, with a line `file 'NAME'` for
               each of the files that are played one behind the other. A line
               `duration S` below it says how long that one lasts. Without
               converting, all of them need the same codecs and settings
               `concat:one.ts|two.ts` as the INPUT is the same without a list
  -f lavfi     before -i: the INPUT says what to make instead of a file to read:
               color=black:s=1280x720:r=30:d=5, smptebars, testsrc, testsrc2 or
               nullsrc for pictures, sine=440:d=5, anullsrc=r=48000:cl=stereo
               or aevalsrc=sin(440*2*PI*t) for sound. Without d= it goes on
               until -t, -frames:v or, with -shortest, another input ends it
  -loop N      before -i, 1 shows the input's picture files over and over;
               -t, -frames:v or, next to other inputs, -shortest says how
               long. After -i, how often a .gif file starts
               again: 0 for without end (the default), -1 for never; or how
               often a .webp file plays: 0 for without end, 1 is the default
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
               setpts=0.5*PTS   other times: this is twice as fast
               trim=START:END, select='not(mod(n,5))', reverse, loop=N:SIZE,
               tile=4x3         some of the pictures, backwards, again, or many
                                in one
               fade=out:st=9:d=1, eq=contrast=1.1:brightness=0.05:saturation=1.2,
               hue=h=30, negate, colorchannelmixer, format=gray
                                other light and colours
               boxblur=5, gblur=3, unsharp, hqdn3d, yadif, bwdif
                                softer, sharper, without noise, without the
                                combs of interlaced pictures
               rotate=PI/6, drawbox=x=10:y=10:w=99:h=50:color=red@0.5
               drawtext=text='Hello':x=(w-tw)/2:y=h-th-20:fontsize=48:fontcolor=white
                                words, with fontfile=F.ttf or font=Arial, borderw,
                                shadowx, box=1, and %{pts\\:hms}, %{n} or
                                %{localtime} in the text
               subtitles=FILE, ass=FILE.ass
                                subtitles drawn into the picture, also those of a
                                film: si=1 is its second track, and
                                force_style='FontSize=30,Outline=2' another look
               curves=preset=vintage, lutyuv=y=negval, lutrgb, lut3d=LOOK.cube,
               colorbalance=rs=.3, colorlevels=rimin=0.06, colortemperature=5000,
               vibrance=0.5, exposure=1, colorhold=red:0.3, vignette, noise=alls=20
                                a look for the film
               colorkey=0x00ff00:0.3:0.1, chromakey=green:0.2
                                one colour becomes transparent, for overlay
               split[a][b];[a]palettegen[p];[b][p]paletteuse
                                the best colours for a .gif file; stats_mode=diff,
                                max_colors=64, dither=bayer:bayer_scale=3
               thumbnail=100, select='gt(scene,0.4)'
                                the best picture of so many, or the new scenes
               blackdetect, blackframe, freezedetect, cropdetect, scdet, showinfo,
               signalstats, idet, metadata=print:file=-
                                say what they find, and change nothing
               zoompan=z='min(zoom+0.0015,1.5)':d=125:s=hd720
                                a slow move into a still picture
               minterpolate=fps=60, framestep=5, tblend=all_mode=average
                                more pictures, fewer, or each with the last one
               avgblur=5, smartblur, deband, delogo=x=10:y=10:w=90:h=40,
               perspective, lenscorrection=k1=-0.2, scroll=h=0.01, sobel,
               edgedetect, random, shuffleframes=0 2 1, drawgrid=w=40:h=40,
               geq=lum='255-p(X,Y)', mpdecimate
                                other ways to work on pictures
               Their options are those of ffmpeg, and most take
               enable='between(t,2,5)' to work for that long only
  -s WxH       the size of the pictures: a scale after all filters
  -aspect W:H  the shape that the pictures are shown in, copied ones as well
  -color_primaries NAME, -color_trc NAME, -colorspace NAME
               what converted pictures say of their colours, such as bt709.
               They are not changed for it
  -fs SIZE     write no more once there are this many bytes, e.g. `10M`
  -frames:v N  stop after N pictures, and the sound with them
  -shortest    stop when the first of the streams ends
  -q:v N       quality of .jpg files and of `mjpeg`, `mpeg4`, `mpeg2video` and
               `mpeg1video`, from 1 (best) to 31 (default: 2, and 4 of the
               last three), or of .webp files, from 0 to
               100 (best; default: 75)
  -lossless 1  .webp files that keep every pixel as it is
  -compression_algo packbits|raw|lzw|deflate
               how .tiff files are packed (default: lzw)
  -compression_level N
               how long to look for smaller .png and .webp files, from 0 to 9
               for the first and from 0 to 6 for the second
  -c SPEC      codec for every stream; `-c copy` remuxes without decoding
  -c:v SPEC    video codec: `copy`, `h264`, `hevc`, which takes longer and
               makes smaller files, `vp9`, `vp8`, `mpeg4` for old players, whose quality
               is -q:v or -b:v, `mpeg2video` for DVDs and `mpeg1video` for what
               is older still, with the same, `mjpeg` (.avi and .mkv), `png`
               (.avi), `ffv1` (.mkv, .avi and .mov), which loses nothing,
               `prores` (.mov, .mkv and .avi), which cutting programs like,
               or `av1` on a build with --features av1. .y4m and .yuv files get decoded pictures, `rawvideo`
  -pix_fmt FMT how the pictures in a .yuv file or of -f rawvideo are stored:
               yuv420p (the default), rgb24, bgr24, rgba, bgra, gray, nv12,
               yuv422p, yuv444p or yuv420p10le. Before -i the same for an input.
               `yuv422p` also goes with `-c:v mpeg2video`, for studios
  -c:a SPEC    audio codec: `copy`, `aac`, `mp3`, `mp2`, `opus`, `vorbis`, `ac3`,
               `flac`, `alac`, or for a .wav, .aiff, .mov or .mkv file
               `pcm_u8`, `pcm_s16le`, `pcm_s24le`, `pcm_s32le`, `pcm_f32le`,
               `pcm_f64le`, and `pcm_alaw` or `pcm_mulaw` as telephones have it
  -c:s SPEC    codec of subtitles: `copy`, `srt`, `ass`, `webvtt` or `mov_text`.
               By default they stay as they are where the output can hold that.
               In .mp4 files they become `mov_text`, in .webm files `webvtt`.
               Those that are pictures can only be copied, into .mkv files.
               Files of subtitles, .srt, .vtt and .ass, are inputs like any
               other, starting together with the film, and outputs, with the
               first subtitles or those that -map chooses
  -map 0:N, -map 0:v, -map 0:a:1
               only these streams, in this order: number N as `liteenc probe`
               shows it, all video, the second sound track; 0:s is for
               subtitles, which come behind all others. `-map 0` is for
               all, `-map -0:a` then takes the sound away again, and a `?`
               behind it, as in 0:a?, lets it pass if there is none.
               1:a is the sound of the second input, 0:a:m:language:eng the
               English sound, and 0:s:disp:forced the forced subtitles
  -metadata NAME=TEXT
               a tag of the output, such as title, artist, album, track or date.
               Those of the input stay, unless TEXT is empty. With `:s:a:0`
               behind it, as in -metadata:s:a:0 language=eng, it is the title or
               the language of the first sound track, and with `:c:0` the title
               of the first chapter
  -timecode HH:MM:SS:FF
               what the first picture is counted as, for editors, in .mov, .mp4,
               .mkv and .avi files; with a `;` in front of the last number where
               numbers are left out to keep up with the clock. Without it that
               of the input stays
  -brand NAME  what an .mp4 file calls itself (default: by its name: M4A, M4V,
               3gp and so on, or isom)
  -update 1    write one picture file again and again, not numbered ones
  -attach FILE  put a file, such as a font, into a .mkv; -metadata:s:t:0
               mimetype=TYPE says what it is, where its name doesn't. -map 0
               and -map 0:t keep those of the input
  -dump_attachment:t FILE
               before -i: write the file that is attached to this input, or with
               `t:1` the second, or with an empty name all of them by their names
  -f ffmetadata FILE
               the tags and chapters as text. Such a file is an input too, for
               -map_metadata 1
  -map_metadata N, -map_chapters N
               take the tags and the cover, or the chapters, from input N and not
               from the first, or with -1 from none
  -disposition:a:1 default
               start with the second sound track; `forced` and `comment` are
               others, `+` in front adds one, and 0 is for none
  -disposition:v:1 attached_pic
               a picture file among the inputs is the cover, as it always is in
               files that hold only sound
  -an          leave out every sound track
  -vn          leave out every video track
  -sn          leave out all subtitles
  -filter_complex GRAPH
               filters with names for what goes in and comes out, for several
               inputs or outputs: \"[0:v][1:v]overlay=10:10[v]\" -map \"[v]\".
               `,` hands on to the next filter, and `;` starts another row. All
               of -vf and -af, the sources of `-f lavfi`, and
               overlay=X:Y       one picture on top of another, such as a logo;
                                 with shortest=1, enable='between(t,1,5)'
                                 [0:v][0:s]overlay draws in the subtitles of a DVD
                                 or a Blu-ray disc
               hstack, vstack, xstack=grid=2x2
                                 next to each other: inputs=N
               concat=n=2:v=1:a=1
                                 parts behind each other, each with its video and
                                 then its sound
               amix=inputs=2     sounds together; with duration=first, weights=1 2,
                                 normalize=0
               xfade=transition=wipeleft:duration=1:offset=4, acrossfade=d=1
                                from one film to the next, and from sound to sound
               blend=all_mode=multiply, maskedmerge, alphamerge
                                two pictures into one
               showwaves=s=1280x240, showspectrum, showwavespic, showspectrumpic
                                pictures of a sound: \"[0:a]showwaves[v]\"
               psnr, ssim=f=FILE how near two films are to each other
               amerge, join, channelsplit, split, asplit
                                 channels side by side or each alone, and the same
                                 twice
  -af FILTERS  change the sound: `volume=0.5` or `volume=-6dB`; `aresample=RATE`
               as -ar; `pan=stereo|c0=c1|c1=0.5*c0+0.5*FC` to say what goes into
               each channel; `atempo=1.5` for the speed at the same pitch;
               `afade=t=out:st=8:d=2`, `atrim=1:5`, `asetpts=PTS-STARTPTS`,
               `asetrate`, `adelay=500|500`, `areverse`; and `highpass=f=200`,
               `lowpass`, `equalizer=f=1000:t=q:w=1:g=6`, `bass=g=5`, `treble`.
               `loudnorm=I=-16:TP=-1.5` makes it as loud as it should be (with
               `print_format=json` for a second run), `dynaudnorm`,
               `acompressor` and `alimiter` even it out, `silenceremove` takes
               pauses out, `apad` puts silence behind it, `aecho` repeats it,
               `aformat` says how it should be; and `volumedetect`, `ebur128`
               and `silencedetect` say what they hear, best with `-f null -`
  -ar RATE     sample rate of converted sound, in Hz (default: the input's)
  -ac N        channels of converted sound, 1 to 8 (default: the input's)
  -sample_fmt s16|s32
               how fine FLAC and ALAC samples are: `s16` for 16 bits, `s32`
               for 24.
               Default: 16 for a source of up to 16 bits, 24 for all others,
               compressed ones included
  -crf N       the same quality for all H.264 or H.265 pictures, from 0 (best)
               to 51 (smallest); 18 to 28 is usual. The default, with 23 for
               H.264 and 28 for H.265. For VP9 and VP8 it goes to 63, with 32
               as the default and 24 to 40 as usual
  -b:v RATE    average video bitrate instead, e.g. `1M`, `800k` (for AV1 the
               default, with 1M). For VP9 and VP8 it may go with -crf, as the
               most the video takes on average
  -maxrate RATE -bufsize SIZE
               for either: video that plays over a line of this rate, with a
               buffer of this many bits in the player. With MPEG-1 and MPEG-2
               `-minrate` of the same rate keeps it the same all the time
  -flags +ildct+ilme, -top 1|0
               for MPEG-2: pictures are two fields, taken one after the other as
               cameras for television do. The first of them has the upper line
               (1, the default) or the lower one
  -dc N        for MPEG-2: 8, 9 or 10 bits for the mean of a block, instead of
               what goes with its quality
  -qp N        the same quantizer for all of the video, 0 to 51
  -preset NAME how long to look for a smaller H.264 or H.265 result:
               `veryfast`, `medium` (the default) or `slow`. ffmpeg's other
               names stand for the nearest of these. VP9 and VP8 take it too, or
  -deadline good|best|realtime, -cpu-used N
               as libvpx has them: `good` with 4 or more is `veryfast`, with 2
               or 3 `medium`, with 0 or 1 `slow`, and so is `best`; `realtime`
               is `veryfast`, and no picture waits for a later one
  -lag-in-frames N, -tile-columns N
               for VP9: at most N pictures wait for later ones (up to 16 help),
               and 2 to the power of N columns that decoders can work on at the
               same time. VP8 has the first of them, and
  -auto-alt-ref 0, -qmin N, -qmax N, -slices N
               for VP8: no pictures that are sent ahead and not shown, the
               finest and the coarsest quantizer (0 to 63), and how many parts
               decoders can work on at the same time (1, 2, 4 or 8)
  -g N         at most N pictures from one key picture to the next
               (default 250)
  -keyint_min N, -sc_threshold 0
               a change of scene only makes a key picture N pictures after the
               last one, or never
  -force_key_frames TIMES
               key pictures at these times, as in `0,4.5,1:20`, or every 2
               seconds with `expr:gte(t,n_forced*2)`
  -profile:v NAME
               H.264 for decoders of this kind: `baseline`, `main` or `high`
               (the default)
  -b:a RATE    bitrate of AAC, MP3, MP2, Opus, Vorbis or AC-3 sound, all channels
               together, e.g. `192k` (default: 64k per channel, of MP2 192k; of
               AC-3 96k for mono, 192k for stereo, 448k for 5.1; for Vorbis see
               -q:a)
  -q:a N       quality in place of a bitrate: of MP3 from 0 (best) to 9
               (smallest) and of Vorbis from -1 (smallest) to 10 (best, default
               3), both as ffmpeg has them; of AAC from 0 (smallest) to 1 (best)
  -dialnorm N  how loud speech is in AC-3 sound, from -31 to -1 dB below full
               scale. Receivers play sound softer by what it is above -31, the
               default
  -bf N        at most N B pictures in a row, 0 to 3 in H.264, to 7 in H.265
               and to 4 in MPEG-4, where 0 is the default, and in MPEG-1 and
               MPEG-2, where 2 is
  -target KIND everything that a disc for this kind of player asks for:
               pal-dvd, ntsc-dvd or film-dvd, for 25, 30 and 24 pictures a
               second, or the same with `svcd` and `vcd` behind it. What is
               named after it counts more
  -f mpeg, vob, dvd, svcd, vcd
               which kind of .mpg or .vob file. `mpeg` is the older one
  -muxrate RATE, -preload MICROSECONDS, -packetsize N
               of such a file: how fast it is read, how long before the first
               picture reading starts (default: 500000), and bytes in a pack
  -vtag xvid   makes `mpeg4` video that players take for one from XviD.
               `-c:v libxvid` does the same
  -flags +qpel quarter samples in `mpeg4` video: much smaller where detail moves
               slowly, sometimes larger, and slower to play
  -refs N      how many pictures one is predicted from, 1 to 4
  -level L     say so if the video needs a higher level than this one, such as
               `4.1`. The file always states the lowest that is enough
  -profile:v proxy|lt|standard|hq
               of prores, also as 0 to 3: how large and how good (default:
               standard). At 1080p25 they are about 40, 90, 130 and 195 Mbit/s;
               -bits_per_mb N sets another size, and -q:v N, from 1 (best), how
               coarse all of it is
  -slices N, -context 1, -slicecrc 0
               of ffv1: in how many parts pictures are encoded, one per CPU
               core for a start (default: by their size); a little smaller and
               slower; and without the checksums that find damage
  -coder 0     of H.264: without CABAC, for old players
  -tune NAME   `zerolatency`: no B pictures; `fastdecode`: none, and no CABAC.
               The other names of x264 are taken and change nothing
  -x264-params A=B:C=D, -x265-params A=B:C=D
               those of x264's options that there are here: crf, qp, bitrate,
               vbv-maxrate, vbv-bufsize, keyint, bframes, ref, level, cabac.
               Others are named and left out
  -bsf:v h264_metadata=OPTION=VALUE:..., -bsf:v hevc_metadata=...
               change what H.264 or H.265 video says about itself, also with
               -c copy: sample_aspect_ratio=4/3, video_full_range_flag,
               colour_primaries, transfer_characteristics, matrix_coefficients,
               tick_rate, level, crop_left, crop_right, crop_top, crop_bottom,
               aud=insert or remove, delete_filler, sei_user_data. After a
               comma: filter_units=remove_types=6 leaves out NAL units, and
               dump_extra repeats the parameter sets at each key picture
  -f null -    write nothing: decode all of it, to find damage or to see how
               fast it goes
  -f tee 'a.mp4|[f=mpegts:select=v]b.ts'
               several files with the same packets, encoded once. In brackets:
               f, select=v or a:0, onfail=ignore, movflags, bsfs/v and the
               options of segments and playlists
  -f md5 -, -f framemd5 -, -f framecrc -
               a checksum of all decoded pictures and samples, or one of each,
               as ffmpeg has them; with -c copy of the packets
  -f hash -, -f streamhash -, -f framehash - [-hash NAME]
               the same with SHA-256 or another sum: sha512, sha160, crc32,
               md5, ...; streamhash has one for each stream
  -f segment [-segment_time S] [-segment_list FILE] part%03d.mp4
               one file after the other: each starts with the first key picture
               that is S seconds (default 2) after the last start, or more. The
               list is a .csv, .m3u8, .ffconcat or a plain one
  -threads N   how many threads decode, scale, filter and encode, picture files
               too. The output is the same for any number. 0, the default, keeps
               all CPU cores busy.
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
  -id3v2_version 3
               for MP3: tags of version 2.3, which Windows and old players
               read (default 4)
  -hls_time S  for .m3u8 output: seconds that a segment lasts at least. It ends
               at the next key picture after that (default 6)
  -seg_duration S, -window_size N, -single_file 1, -hls_playlist 1
               for .mpd output (DASH): seconds that a segment lasts at least
               (default 5); only the last N segments, for a live stream; one
               file for each stream; and playlists for HLS with the same
               segments. -init_seg_name, -media_seg_name, -extra_window_size,
               -use_timeline and -adaptation_sets are as in ffmpeg
  -hls_segment_type mpegts|fmp4
               what the segments are (default mpegts)
  -hls_playlist_type vod|event
               write the playlist at the end (vod, the default), or after each
               segment (event)
  -hls_list_size N
               a live playlist, written after each segment, with the last N.
               0 lists all of them
  -hls_segment_filename NAME, -hls_base_url URL, -start_number N
               what the segments are called, such as part%03d.ts, what stands
               in front of that in the playlist, and the first number
  -hls_flags delete_segments
               delete segments once they are off a live playlist for so long
               that no player needs them
  -y           overwrite OUTPUT if it already exists
  -n           never overwrite OUTPUT (the default)
  -loglevel LEVEL, -v LEVEL
               what is said on stderr: `quiet` for nothing, `error` for why it
               failed, `warning`, `info` (the default) or `verbose` for a log.
               -v alone is verbose
  -stats, -nostats
               say how far it is, or never do
  -progress FILE
               the same for a program: lines like `frame=60`, twice a second

ffmpeg's other options that change nothing here are taken and left out, some of
them with a word about it.

Streams are copied unless a codec is named, so `-i in.mp4 out.mkv` and
`-i in.mp4 -c copy out.mkv` do the same thing. Pictures that the output cannot
hold as they are, or that -vf, -s, -r, -b:v or -crf are to change, become `h264`, or `vp9` in .webm and .ivf files, `mpeg1video` in
.mpg files and `mpeg2video` in .vob and .m2v files. Sound that it
cannot hold becomes `aac` in .mp4, .m4a, .ts, .m3u8 and .aac files, `opus` in
.opus, .ogg, .oga and .webm, `mp3` in .mp3 and .avi, `mp2` in .mpg, .vob and
.mp2, `ac3` in .ac3, `flac` in .flac and `pcm_s16le` in .wav and .aiff.
`liteenc formats` lists what this build can read and write.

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
  liteenc -i clip.mp4 clip.webm
  liteenc -i clip.mp4 -c:v av1 -b:v 800k clip.webm
  liteenc -i clip.mp4 -c:v av1 -jobs 2 clip.webm
  liteenc -i clip.mp4 -c:v av1 -an clip.webm
  liteenc -i clip.mp4 clip.y4m
  liteenc -i film.mkv -map 0:v:0 -map 0:a:1 -c copy film.mp4
  liteenc -i clip.mp4 sound.wav
  liteenc -i clip.mp4 -vn -c:a copy sound.m4a
  liteenc -i clip.mp4 -c:v copy -c:a flac clip.mkv
  liteenc -i clip.mp4 -c:v h264 -hls_segment_type fmp4 clip.m3u8
  liteenc -i song.mp3 -ar 48000 -ac 1 song.wav
  liteenc -i song.flac -b:a 192k song.m4a
  liteenc -i song.flac -c:a alac song.m4a
  liteenc -i song.flac -q:a 2 song.mp3
  liteenc -i song.flac -b:a 128k song.opus
  liteenc -i song.flac -c:a vorbis -q:a 5 song.ogg
  liteenc -framerate 24 -i shot%04d.png -c:v h264 shots.mp4
  liteenc -loop 1 -i cover.jpg -t 10 -c:v h264 cover.mp4
  liteenc -loop 1 -i cover.jpg -i song.mp3 -c:v h264 -shortest song.mp4
  liteenc -i song.flac -i cover.jpg -b:a 320k song.mp3
  liteenc -i clip.mp4 -i voice.wav -map 0:v -map 1:a -c:v copy new.mp4
  liteenc -ss 1:30 -to 2:15.5 -i clip.mp4 -c:v h264 -c:a aac scene.mp4
  liteenc -i clip.mp4 -vf scale=1280:-2,fps=30 -c:v h264 small.mp4
  liteenc -i clip.mp4 -frames:v 1 cover.jpg
  liteenc -i clip.mp4 -r 1 frame%04d.png
  liteenc -i clip.mp4 -r 12 clip.gif
  liteenc -i clip.mp4 -r 12 -loop 0 clip.webp
  liteenc -i - -c copy -f mpegts - < clip.mkv > clip.ts
  liteenc -i clip.mp4 -ar 16000 -ac 1 -f s16le - | other-program
  other-program | liteenc -f rawvideo -s 640x480 -pix_fmt bgr24 -r 30 -i - out.mp4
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
    /// The same for each of several outputs.
    Several(Vec<TranscodeArgs>),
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

/// `-sample_fmt`: how fine the samples of a FLAC or ALAC track are. ffmpeg's names,
/// where `s32` means 24 bits, because that is what its FLAC encoder makes of
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleSize {
    S16,
    S32,
}

/// An input file and the options in front of its `-i`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputArgs {
    pub path: PathBuf,
    /// `-f`.
    pub format: Option<Container>,
    /// `-r`, overriding the Annex B SPS VUI timing and the fallback rate for
    /// streams that carry none.
    pub frame_rate: Option<(u32, u32)>,
    /// `-s`, `-pix_fmt`, `-ar` and `-ac`, for raw pictures and samples, which
    /// don't say what they are.
    pub size: Option<(u32, u32)>,
    pub pixel_format: Option<PixelFormat>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u8>,
    /// The part of it to read.
    pub part: Part,
    /// `-itsoffset`: how much later than the other inputs it is played, or how
    /// much earlier. One of them is 0.
    pub later: Duration,
    pub earlier: Duration,
    /// `-itsscale`: how long a second of it is played.
    pub second: Option<Duration>,
    /// `-start_number`, for picture files.
    pub start_number: Option<u32>,
    /// `-loop 1`, for picture files.
    pub is_looped: bool,
    /// `-stream_loop`: how often it is played again. -1 is for without end.
    pub repeats: i32,
    /// `-f concat`: a list of files that are played one after the other.
    pub is_list: bool,
    /// `-f lavfi`: `path` says what to make instead of reading it.
    pub is_made: bool,
    /// `-pattern_type glob`: `path` stands for all files that it goes with.
    pub is_glob: bool,
    /// `-sseof`: how long before its end it starts.
    pub from_end: Option<Duration>,
    /// `-display_rotation` and the like.
    pub turn: Turn,
    /// `-skip_frame nokey`: only decode pictures that need no other.
    pub has_only_keys: bool,
    /// `-noautorotate`: converted pictures stay as they are stored.
    pub stays_turned: bool,
    /// `-re`: read no faster than it plays.
    pub is_paced: bool,
    /// `-dump_attachment`.
    pub dumps: Vec<Dump>,
    /// What comes through a pipe that other outputs read as well.
    pub share: Option<Share>,
}

/// `-force_key_frames`: where pictures start that need no other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyTimes {
    At(Vec<Duration>),
    /// From the start on, again and again.
    Every(Duration),
}

/// The options for picture files behind `-i`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PictureOptions {
    /// `-start_number`.
    pub output_start: Option<u32>,
    /// `-loop`: how often a GIF file starts again, -1 for never and
    /// 0 for without end. For WebP it is how often it plays.
    pub repeats: Option<i32>,
    /// `-frames:v`.
    pub count: Option<u64>,
    /// `-q:v`.
    pub scale: Option<u8>,
    /// `-quality`, which only WebP has.
    pub quality: Option<u8>,
    /// `-compression_level`.
    pub level: Option<u8>,
    /// `-lossless`.
    pub lossless: Option<bool>,
    /// `-compression_algo`, for TIFF.
    pub tiff: TiffPacking,
    /// `-update`: every picture goes into the same file.
    pub overwrites: bool,
}

impl PictureOptions {
    /// The quality of WebP pictures, or nothing if they are to lose nothing. The
    /// default is that of ffmpeg.
    pub fn webp_quality(&self) -> Option<f32> {
        (self.lossless != Some(true)).then(|| self.scale.or(self.quality).unwrap_or(75).into())
    }

    /// How long to look for a smaller file. `most` is the highest level that the
    /// format has in ffmpeg.
    pub fn effort(&self, most: u8) -> deflate::Effort {
        match self.level {
            Some(level) if level >= most => deflate::Effort::Slow,
            Some(level) if level <= most / 4 => deflate::Effort::Fast,
            _ => deflate::Effort::Normal,
        }
    }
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
    pub fn range(&self) -> Range<Duration> {
        let start = self.start.unwrap_or_default();
        let end = self.length.map(|length| start.saturating_add(length)).or(self.end);
        start..end.unwrap_or(Duration::MAX)
    }
}

/// What our VP9 and VP8 encoders take besides [`H264Options`], by libvpx's names.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vp9Options {
    /// `-deadline`, or `-quality` with a word.
    pub deadline: Option<Deadline>,
    /// `-cpu-used` or `-speed`.
    pub speed: Option<u8>,
    /// `-tile-columns`, as a power of two.
    pub tile_columns: Option<u8>,
    /// `-lag-in-frames`: how many pictures may wait for later ones.
    pub lag: Option<u32>,
    /// `-auto-alt-ref`: whether there may be hidden pictures, in VP8.
    pub hidden: Option<bool>,
    /// `-qmin` and `-qmax`, for VP8.
    pub finest: Option<u8>,
    pub coarsest: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Deadline {
    Best,
    Good,
    Realtime,
}

impl Vp9Options {
    /// The first of them that was given.
    pub fn first(&self) -> Option<&'static str> {
        [
            (self.deadline.is_some(), "-deadline"),
            (self.speed.is_some(), "-cpu-used"),
            (self.tile_columns.is_some(), "-tile-columns"),
            (self.lag.is_some(), "-lag-in-frames"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
    }
}

impl Vp9Options {
    /// The first of those that only VP8 has a use for.
    pub fn first_of_vp8(&self) -> Option<&'static str> {
        let own = [
            (self.hidden.is_some(), "-auto-alt-ref"),
            (self.finest.is_some(), "-qmin"),
            (self.coarsest.is_some(), "-qmax"),
        ];
        own.into_iter().find_map(|(given, flag)| given.then_some(flag))
    }
}

/// The options that only our H.264, H.265, VP9, VP8 and MPEG-4 encoders take.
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
    /// `-keyint_min`, or `u32::MAX` for `-sc_threshold 0`: at least how far a
    /// change of scene is from the last key picture to make another.
    pub scene_distance: Option<u32>,
    /// `-profile:v`, of H.264. Our H.265 always has the Main profile.
    pub profile: Option<Profile>,
    /// `-bf`: B pictures in a row, which may be more than an encoder makes.
    pub b_pictures: Option<u8>,
    /// `-refs`.
    pub references: Option<u8>,
    /// `-level`, times ten.
    pub level: Option<u8>,
    /// Whether arithmetic coding is not allowed.
    pub no_cabac: bool,
    /// `-vtag xvid` or `-c:v libxvid`: whether MPEG-4 video says that it comes
    /// from XviD.
    pub is_like_xvid: bool,
    /// `-flags +qpel`: whether vectors of MPEG-4 video count quarter samples.
    pub has_quarter_samples: bool,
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
            (self.scene_distance.is_some(), "-keyint_min"),
            (self.profile.is_some(), "-profile:v"),
            (self.b_pictures.is_some(), "-bf"),
            (self.references.is_some(), "-refs"),
            (self.level.is_some(), "-level"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
    }
}

/// The options that only our FFV1 and ProRes encoders take.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StudioOptions {
    /// `-coder`: whether it is one of the numbers for Golomb-Rice codes. For H.264
    /// it is CAVLC then.
    pub has_plain_coder: Option<bool>,
    /// `-context`: whether it is the larger one.
    pub has_wide_context: Option<bool>,
    /// `-slices`.
    pub slices: Option<u32>,
    /// `-slicecrc`.
    pub has_crc: Option<bool>,
    /// `-profile:v`, if it is one of ProRes. 0 is one of VP9 as well.
    pub profile: Option<prores::Profile>,
    /// `-bits_per_mb`, of ProRes.
    pub bits_per_mb: Option<u32>,
}

impl StudioOptions {
    /// The first of them that was given.
    pub fn first(&self) -> Option<&'static str> {
        [
            (self.has_wide_context.is_some(), "-context"),
            (self.slices.is_some(), "-slices"),
            (self.has_crc.is_some(), "-slicecrc"),
            (self.bits_per_mb.is_some(), "-bits_per_mb"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranscodeArgs {
    /// At least one.
    pub inputs: Vec<InputArgs>,
    pub output: PathBuf,
    pub output_format: Option<Container>,
    /// Whether an MP4 file is to be Apple's kind, `.mov`.
    pub is_quicktime: bool,
    /// What there is to say about an MPEG programme stream.
    pub programme: ProgrammeArgs,
    /// What there is to say about MPEG-2 video.
    pub mpeg2: Mpeg2Args,
    /// What an MP4 file says that it is made for, if that is something special.
    pub brand: Option<[u8; 4]>,
    /// `-hash`, for the checksum formats that leave it open.
    pub digest: Option<Digest>,
    /// What is done to coded pictures on their way into the output.
    pub bitstream: Vec<bitstream::Filter>,
    /// The options for .mpd output.
    pub dash: Option<DashOptions>,
    /// Whether somebody said what `video` is.
    pub is_video_named: bool,
    pub video: CodecSpec,
    /// `-pix_fmt`: how raw pictures are written.
    pub pixel_format: PixelFormat,
    /// `None` when no codec was named for the sound: then it depends on what
    /// the output can hold.
    pub audio: Option<CodecSpec>,
    /// `-c:s`. Without it, what they become depends on what the output can hold.
    pub subtitles: Option<subtitles::Spec>,
    /// `None` means "reuse the resolved input rate".
    pub output_frame_rate: Option<(u32, u32)>,
    /// `-fps_mode`: whether pictures are shown twice or left out so that they come at
    /// an even rate. Unless it says something, that is so where the output has no
    /// times.
    pub has_even_pictures: Option<bool>,
    /// `-b:v`, in bits per second.
    pub video_bitrate: Option<i32>,
    pub h264: H264Options,
    pub vp9: Vp9Options,
    pub studio: StudioOptions,
    pub pictures: PictureOptions,
    /// `-vf`, `-s` and `-aspect`.
    pub filters: Vec<Filter>,
    /// `-filter_complex`.
    pub complex: Option<Complex>,
    /// `-aspect`, for pictures that are copied.
    pub picture_shape: Option<PixelAspect>,
    /// `-color_primaries`, `-color_trc`, `-colorspace` and `-color_range`: what
    /// converted pictures say of themselves.
    pub colour: Colour,
    pub key_times: Option<KeyTimes>,
    /// `-fs`: write no more once there are this many bytes.
    pub size_limit: Option<u64>,
    /// `-map`. Without any, one stream of each kind goes into the output.
    pub maps: Vec<Map>,
    /// The part of what the inputs give to write.
    pub output_part: Part,
    /// `-shortest`: end with the stream that ends first.
    pub shortest: bool,
    /// Explicit `-jobs`; `None` lets the encoder pick from the CPU count and
    /// frame size.
    pub jobs: Option<NonZeroUsize>,
    /// `-threads`: how many threads decode video and how many encode, 0 for all
    /// CPU cores.
    pub threads: usize,
    /// `-an`: leave out every sound track.
    pub no_audio: bool,
    /// `-vn`: leave out every video track.
    pub no_video: bool,
    /// `-sn`: leave out all subtitles.
    pub no_subtitles: bool,
    /// `-af`. Its sample rate is that of `-ar`, unless that is given too.
    pub sound_filters: Option<SoundFilters>,
    /// `-ar`, in Hz.
    pub sample_rate: Option<u32>,
    /// `-ac`.
    pub channels: Option<u8>,
    pub sample_size: Option<SampleSize>,
    /// `-dialnorm`, as dB below full scale: from 1 to 31.
    pub dialogue_level: Option<u8>,
    /// `-b:a`, in bits per second for all channels together.
    pub audio_bitrate: Option<u32>,
    /// `-q:a`, from -1 to 10. What it means and how far it goes depends on the
    /// codec.
    pub audio_quality: Option<f32>,
    /// `-movflags frag_keyframe`: write a fragmented MP4.
    pub fragmented: bool,
    /// `-movflags faststart`: put an MP4's index in front of its packets.
    pub index_first: bool,
    /// `-id3v2_version`, of an MP3 file.
    pub tag_version: Id3Version,
    /// The `-segment_` options, with `-f segment`.
    pub segments: Option<SegmentArgs>,
    /// The `-hls_` options, if there is any.
    pub hls: Option<HlsArgs>,
    /// With `-f tee`, all files that get the same packets. `output` and
    /// `output_format` are those of the first.
    pub tee: Vec<tee::Part>,
    /// There is no output but what `-dump_attachment` writes.
    pub only_dumps: bool,
    pub overwrite: bool,
    pub verbose: bool,
    /// Whether to say how far it is, or `None` where somebody looks.
    pub stats: Option<bool>,
    /// `-progress`: where to say the same for a program.
    pub progress: Option<PathBuf>,
    /// `-loglevel`.
    pub says: Level,
    /// What the output says about itself.
    pub about: AboutArgs,
    /// What there is to say about the options.
    pub notes: Vec<String>,
    /// Which of the outputs of the command it is.
    pub number: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HlsArgs {
    pub time: Option<Duration>,
    pub is_mp4: bool,
    pub is_event: bool,
    /// How many segments a live playlist lists. `None` lists all.
    pub live: Option<usize>,
    pub deletes: bool,
    /// The segments, with `%d` for their number.
    pub files: Option<NamePattern>,
    pub base_url: String,
    pub first: u32,
}

impl TranscodeArgs {
    /// The output's name for a message.
    pub fn output_name(&self) -> std::path::Display<'_> {
        let is_nowhere = self.is_to_stdout() || self.output_format == Some(Container::Null);
        if is_nowhere { Path::new("-") } else { &self.output }.display()
    }

    /// Whether nothing is written, or only into a device that keeps nothing.
    pub fn is_to_nowhere(&self) -> bool {
        self.output_format == Some(Container::Null) || self.output == Path::new("/dev/null")
    }

    /// Whether the output goes to whatever the shell connected.
    pub fn is_to_stdout(&self) -> bool {
        self.output == Path::new(STDOUT)
    }

    pub fn has_mp4_segments(&self) -> bool {
        self.hls.as_ref().is_some_and(|hls| hls.is_mp4)
    }

    /// The container that packets for `output` go into: for a playlist, the
    /// one its segments have.
    pub fn packet_container(&self, output: Container) -> Container {
        match output {
            Container::Hls if self.has_mp4_segments() => Container::Mp4,
            Container::Hls => Container::MpegTs,
            Container::Dash => Container::Mp4,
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
            names: SegmentNames {
                files: args.files,
                base_url: args.base_url,
                first: args.first.into(),
            },
            ..usual
        }
    }

    /// Whether somebody said that the pictures stay as they are.
    pub fn copies_video(&self) -> bool {
        self.is_video_named && self.video == CodecSpec::Copy
    }

    /// Whether pictures that are converted become VP9 or VP8.
    fn makes_vpx(&self) -> bool {
        let container = || self.output_format.or_else(|| container_from_path(&self.output));
        match self.video {
            CodecSpec::To(codec) => matches!(codec, Codec::Vp9 | Codec::Vp8),
            _ => !self.is_video_named && matches!(container(), Some(Container::WebM | Container::Ivf)),
        }
    }

    /// The first option given that only converted pictures can follow.
    pub fn picture_change(&self) -> Option<&'static str> {
        [
            (!self.filters.is_empty(), "-vf"),
            (self.output_frame_rate.is_some(), "-r"),
            (self.video_bitrate.is_some(), "-b:v"),
            (self.key_times.is_some(), "-force_key_frames"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
        .or(self.h264.first())
    }

    /// The frame rate that was given for the output's pictures. Without one
    /// they have the input's.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        let input = match &self.inputs[..] {
            [input] => input.frame_rate,
            // Which of them the pictures are from shows later, in their times.
            _ => None,
        };
        self.output_frame_rate.or(input)
    }

    /// The part of `input` that the output gets, counted from where the input
    /// starts. It has [`Duration::MAX`] for no end.
    pub fn part_of(&self, input: &InputArgs) -> Range<Duration> {
        let output = self.output_part.range();
        let part = input.part.range();
        let after = |time: Duration| part.start.saturating_add(input.earlier).saturating_add(time);
        after(output.start)..after(output.end).min(part.end)
    }

    /// The part of the only input that the output gets, or `None` for all of
    /// it. Next to others an input is cut on its own, and this is the part of
    /// them all together.
    pub fn cut(&self) -> Option<Range<Duration>> {
        let cut = match &self.inputs[..] {
            [input] => self.part_of(input),
            _ => self.output_part.range(),
        };
        (cut != (Duration::ZERO..Duration::MAX)).then_some(cut)
    }

    /// The first option given that only converted sound can follow.
    pub fn sound_change(&self) -> Option<&'static str> {
        [
            (self.sound_filters.is_some(), "-af"),
            (self.sample_rate.is_some(), "-ar"),
            (self.channels.is_some(), "-ac"),
            (self.sample_size.is_some(), "-sample_fmt"),
            (self.dialogue_level.is_some(), "-dialnorm"),
        ]
        .into_iter()
        .find_map(|(given, flag)| given.then_some(flag))
        .or(self.sound_rate())
    }

    /// The option given that sets the size of the sound.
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
        "-V" | "--version" | "-version" | "version" => Ok(Command::Version),
        "formats" => {
            if argv.len() > 1 {
                return err("`formats` takes no arguments");
            }
            Ok(Command::Formats)
        }
        "probe" => parse_probe(&argv[1..]).map(Command::Probe),
        _ => parse_jobs(argv),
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
            "-i" => {
                let name = value(&mut it, "-i")?;
                input = Some(input_file(name));
            }
            "-f" => input_format = Some(container(value(&mut it, "-f")?)?),
            "-v" | "--verbose" => verbose = true,
            other if other.starts_with('-') && other != "-" => {
                return err(format!("unknown option `{other}`"))
            }
            other if input.is_none() => input = Some(input_file(other)),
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

/// What a command line asks for.
enum Parsed {
    One(Box<TranscodeArgs>),
    /// A command line for each output.
    Several(Vec<Vec<String>>),
}

/// The jobs of a command line: one for each output.
fn parse_jobs(argv: &[String]) -> Result<Command, UsageError> {
    let lines = match parse_transcode(argv)? {
        Parsed::One(args) => return Ok(Command::Transcode(*args)),
        Parsed::Several(lines) => lines,
    };
    let mut jobs: Vec<TranscodeArgs> = Vec::with_capacity(lines.len());
    for line in &lines {
        let Parsed::One(mut args) = parse_transcode(line)? else {
            unreachable!("each has one output")
        };
        // How far it is is said once.
        if !jobs.is_empty() {
            args.stats = Some(false);
            args.progress = None;
        }
        jobs.push(*args);
    }
    Ok(Command::Several(jobs))
}

/// Options that are not for one file but for all, wherever they stand.
const FOR_ALL: [&str; 14] = [
    "-y",
    "-n",
    "-v",
    "-loglevel",
    "--verbose",
    "-hide_banner",
    "-stats",
    "-nostats",
    "-stats_period",
    "-progress",
    "-filter_complex",
    "-lavfi",
    "-filter_complex_threads",
    "-shortest_buf_duration",
];

/// The command line of each output: all inputs, the options in front of the
/// output, and those that are for all.
///
/// `options` says where each option starts, with its values up to the next one.
/// `outputs` are those of them that name an output, and `inputs` how many go up
/// to the last input.
fn split(argv: &[String], options: &[usize], outputs: &[usize], inputs: usize) -> Vec<Vec<String>> {
    let text = |option: usize| {
        let end = options.get(option + 1).copied().unwrap_or(argv.len());
        &argv[options[option]..end]
    };
    let mut from = inputs;
    let last = outputs.last().copied();
    let mut lines = Vec::with_capacity(outputs.len());
    for &output in outputs {
        // What stands behind the last one is for that.
        let end = if Some(output) == last { options.len() } else { output + 1 };
        let own = from..end;
        let kept = (0..options.len()).filter(|option| {
            let is_for_all = || FOR_ALL.contains(&argv[options[*option]].as_str());
            *option < inputs || own.contains(option) || is_for_all()
        });
        lines.push(kept.flat_map(text).cloned().collect());
        from = end;
    }
    lines
}

fn parse_transcode(argv: &[String]) -> Result<Parsed, UsageError> {
    if let Some(argv) = programme::without_targets(argv).map_err(UsageError)? {
        return parse_transcode(&argv);
    }
    // Where each option starts, and which of them name an output.
    let mut options: Vec<usize> = Vec::new();
    let mut outputs: Vec<usize> = Vec::new();
    let mut input_count = 0;
    let mut inputs: Vec<InputArgs> = Vec::new();
    // What stands in front of the next `-i`.
    let mut input = InputArgs::default();
    let mut output: Option<PathBuf> = None;
    let mut output_format = None;
    let mut is_quicktime = false;
    let mut programme = ProgrammeArgs::default();
    let mut mpeg2 = Mpeg2Args::default();
    let mut brand = None;
    let mut digest = None;
    let mut bitstream = Vec::new();
    let mut dash: Option<DashOptions> = None;
    let mut video = None;
    let mut audio = None;
    let mut output_frame_rate = None;
    let mut video_bitrate = None;
    let mut h264 = H264Options::default();
    let mut vp9 = Vp9Options::default();
    let mut studio = StudioOptions::default();
    let mut wants_prores = None;
    let mut pictures = PictureOptions::default();
    let mut filters = Vec::new();
    let mut complex = None;
    // The filters of -vf or -af, if they have names.
    let mut alone: Option<(&str, &str, Kind)> = None;
    let mut output_pixels = None;
    let mut size = None;
    let mut maps = Vec::new();
    let mut shortest = false;
    let mut output_part = Part::default();
    let mut jobs = None;
    let mut threads = 0;
    let mut no_audio = false;
    let mut fragmented = false;
    let mut tag_version = Id3Version::default();
    let mut hls: Option<HlsArgs> = None;
    let mut segments: Option<SegmentArgs> = None;
    let mut is_segmented = false;
    let mut is_tee = false;
    let mut playlist_type = None;
    let mut index_first = false;
    let mut audio_flag = false;
    let mut no_video = false;
    let mut no_subtitles = false;
    let mut subtitles = None;
    let mut video_flag = None;
    let mut sound_filters: Option<SoundFilters> = None;
    let mut sample_rate = None;
    let mut channels = None;
    let mut sample_size = None;
    let mut dialogue_level = None;
    let mut audio_bitrate = None;
    let mut audio_quality = None;
    let mut overwrite = false;
    let mut verbose = false;
    let mut says = Level::Everything;
    let mut about = AboutArgs::default();
    let mut notes = Vec::new();
    let mut has_even_pictures = None;
    let mut aspect = None;
    let mut colour = Colour::default();
    let mut key_times = None;
    let mut size_limit = None;
    let mut stats = None;
    let mut progress = None;

    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        // ffmpeg scopes an option to the next file on the command line. The
        // output comes last, so what no `-i` follows is for that.
        let for_output = !it.as_slice().iter().any(|arg| arg == "-i");
        options.push(argv.len() - it.as_slice().len() - 1);
        if about::is_option(arg) {
            if !for_output {
                return err(format!("`{arg}` goes after -i: it is for the output"));
            }
            about.take(arg, value(&mut it, arg)?).map_err(|e| in_option(arg, &e))?;
            continue;
        }
        if attached::is_dump(arg) {
            if for_output {
                return err(format!("`{arg}` goes before the -i of the file with it"));
            }
            input.dumps.push(Dump::new(arg, value(&mut it, arg)?).map_err(UsageError)?);
            continue;
        }
        // There is one of each that can be converted.
        let is_first = arg.starts_with('-')
            && [":v:0", ":a:0", ":s:0"].iter().any(|end| arg.ends_with(end));
        let arg = if is_first { &arg[..arg.len() - 2] } else { arg.as_str() };
        // What stands behind an option of one of its names alone.
        let arg = match arg {
            "-codec:v" => "-c:v",
            "-codec:a" => "-c:a",
            "-codec:s" | "-scodec" => "-c:s",
            "-codec:" | "-c:" => "-c",
            "-vb" | "-b" => "-b:v",
            "-vframes" => "-frames:v",
            "-g:v" => "-g",
            "-r:v" => "-r",
            "-s:v" => "-s",
            "-ar:a" => "-ar",
            "-ac:a" => "-ac",
            "-vprofile" | "-profile" => "-profile:v",
            "-vbsf" => "-bsf:v",
            "-absf" => "-bsf:a",
            other => other,
        };
        match arg {
            "-i" => {
                input.path = input_file(value(&mut it, "-i")?);
                input.turn.check().map_err(UsageError)?;
                if let Some(second) = input.second {
                    // As in ffmpeg: where it starts is a time in the file, and
                    // how much of it there is counts as it is played.
                    let part = &mut input.part;
                    let start = part.start.unwrap_or_default();
                    part.length = part.length.or(part.end.map(|end| end.saturating_sub(start)));
                    part.start = part.start.map(|start| scaled(start, second));
                }
                inputs.push(std::mem::take(&mut input));
                input_count = options.len();
            }
            "-o" => {
                output = Some(file(value(&mut it, "-o")?, ["-", "pipe:", "pipe:1"], STDOUT));
                outputs.push(options.len() - 1);
            }
            "-f" if !for_output && it.as_slice().first().is_some_and(|name| name == "concat") => {
                it.next();
                input.is_list = true;
            }
            "-f" if !for_output && it.as_slice().first().is_some_and(|name| name == "lavfi") => {
                it.next();
                input.is_made = true;
            }
            // A list may name any files here.
            "-safe" => {
                value(&mut it, arg)?;
            }
            "-stream_loop" => {
                if for_output {
                    return err("`-stream_loop` goes before the -i of the input that it repeats");
                }
                input.repeats = whole(value(&mut it, arg)?, arg, -1, i32::MAX)?;
            }
            "-f" if for_output
                && it.as_slice().first().is_some_and(|name| SEGMENT_FORMATS.contains(&&name[..])) =>
            {
                it.next();
                is_segmented = true;
            }
            "-segment_format" => output_format = Some(container(value(&mut it, arg)?)?),
            "-segment_time" => {
                let time = time(value(&mut it, arg)?, arg)?;
                segments.get_or_insert_default().time = Some(time);
            }
            "-segment_start_number" => {
                let first = whole(value(&mut it, arg)?, arg, 0, i32::MAX)?.unsigned_abs();
                segments.get_or_insert_default().first = first;
            }
            "-segment_list" => {
                let name = value(&mut it, arg)?;
                segments.get_or_insert_default().list = Some(PathBuf::from(name));
            }
            "-segment_list_type" => {
                let name = value(&mut it, arg)?;
                let format = ListFormat::from_name(name).ok_or_else(|| {
                    UsageError(format!("`{arg}` is flat, csv, ffconcat or m3u8, not `{name}`"))
                })?;
                segments.get_or_insert_default().list_format = Some(format);
            }
            "-reset_timestamps" => {
                // Every file here starts at 0.
                whole(value(&mut it, arg)?, arg, 0, 1)?;
            }
            "-f" if for_output && it.as_slice().first().is_some_and(|name| name == "tee") => {
                it.next();
                is_tee = true;
            }
            "-f" => {
                let name = value(&mut it, "-f")?;
                let c = container(name)?;
                if for_output {
                    is_quicktime = name.eq_ignore_ascii_case("mov");
                    programme.set_format(name);
                    brand = brand.or(usual_brand(name));
                }
                *if for_output {
                    &mut output_format
                } else {
                    &mut input.format
                } = Some(c);
            }
            "-r" if for_output => {
                output_frame_rate =
                    Some(filters::rate(value(&mut it, "-r")?).map_err(|e| in_option("-r", &e))?);
            }
            "-framerate" if for_output => {
                return err("`-framerate` goes before -i; after it, use -r");
            }
            "-r" | "-framerate" => {
                let rate = filters::rate(value(&mut it, arg)?).map_err(|e| in_option(arg, &e))?;
                input.frame_rate = Some(rate);
            }
            "-s" | "-video_size" if !for_output => {
                input.size = Some(picture_size(value(&mut it, arg)?, arg)?);
            }
            // What ProRes always has.
            "-pix_fmt" if for_output && it.clone().next().is_some_and(|name| name.starts_with("yuv422p10")) => {
                wants_prores = Some(value(&mut it, arg)?);
            }
            "-pix_fmt" | "-pixel_format" => {
                let format = pixel_format(value(&mut it, arg)?, arg)?;
                *if for_output {
                    &mut output_pixels
                } else {
                    &mut input.pixel_format
                } = Some(format);
            }
            "-itsoffset" => {
                if for_output {
                    return err("`-itsoffset` goes before the -i of the input that it moves");
                }
                let text = value(&mut it, arg)?;
                (input.later, input.earlier) = match text.strip_prefix('-') {
                    Some(text) => (Duration::ZERO, time(text, arg)?),
                    None => (time(text, arg)?, Duration::ZERO),
                };
            }
            "-itsscale" => {
                if for_output {
                    return err("`-itsscale` goes before the -i of the input that it changes");
                }
                let text = value(&mut it, arg)?;
                let second = text.parse().ok().and_then(|n: f64| Duration::try_from_secs_f64(n).ok());
                let limits = Duration::from_micros(1)..=Duration::from_secs(1_000_000);
                input.second = Some(second.filter(|n| limits.contains(n)).ok_or_else(|| {
                    UsageError(format!("`-itsscale` needs a number above 0, as in 0.5, got `{text}`"))
                })?);
            }
            "-ss" | "-t" | "-to" => {
                let time = Some(time(value(&mut it, arg)?, arg)?);
                let part = if for_output { &mut output_part } else { &mut input.part };
                match arg {
                    "-ss" => part.start = time,
                    "-t" => part.length = time,
                    _ => part.end = time,
                }
            }
            "-sseof" => {
                if for_output {
                    return err("`-sseof` goes before the -i of the input that it is for");
                }
                let text = value(&mut it, arg)?;
                let time = text.strip_prefix('-').map(|text| time(text, arg)).transpose()?;
                input.from_end = Some(time.ok_or_else(|| {
                    UsageError(format!("`-sseof` counts back from the end, as in -10, got `{text}`"))
                })?);
            }
            "-pattern_type" => {
                input.is_glob = match value(&mut it, arg)? {
                    "glob" => true,
                    "sequence" | "none" => false,
                    other => return err(format!("`{arg}` is glob or sequence, not `{other}`")),
                };
            }
            "-noautorotate" => input.stays_turned = !for_output,
            "-display_rotation" | "-display_hflip" | "-display_vflip" | "-skip_frame" if for_output => {
                return err(format!("`{arg}` goes before the -i of the file that it is for"));
            }
            "-display_rotation" => {
                input.turn.set_angle(value(&mut it, arg)?).map_err(|e| in_option(arg, &e))?;
            }
            "-display_hflip" => input.turn.mirrors[0] = true,
            "-display_vflip" => input.turn.mirrors[1] = true,
            "-skip_frame" => {
                input.has_only_keys = match value(&mut it, arg)? {
                    "none" | "default" => false,
                    "nokey" | "nointra" => true,
                    other => {
                        return err(format!("`{arg}` is nokey or none here, not `{other}`"));
                    }
                };
            }
            "-re" => input.is_paced = true,
            "-readrate" => {
                let rate = value(&mut it, arg)?;
                match rate.parse() {
                    Ok(0.0) => {}
                    Ok(1.0) => input.is_paced = true,
                    _ => return err(format!("`{arg}` is 1, as fast as it plays, or 0, not `{rate}`")),
                }
            }
            "-start_number" => {
                let start = whole(value(&mut it, "-start_number")?, "-start_number", 0, i32::MAX)?;
                *if for_output {
                    &mut pictures.output_start
                } else {
                    &mut input.start_number
                } = Some(start.unsigned_abs());
            }
            "-loop" => {
                let text = value(&mut it, "-loop")?;
                if for_output {
                    pictures.repeats = Some(whole(text, "-loop", -1, 65_534)?);
                } else {
                    input.is_looped = whole(text, "-loop", 0, 1)? == 1;
                }
            }
            "-vf" | "-filter:v" | "-af" | "-filter:a" | "-map" | "-aspect" if !for_output => {
                return err(format!("`{arg}` goes after -i: it is for the output"));
            }
            "-aspect" => {
                let text = value(&mut it, arg)?;
                aspect = Some(picture_shape(text).ok_or_else(|| {
                    UsageError(format!("`{arg}` needs a shape like 16:9 or 1.85, got `{text}`"))
                })?);
            }
            "-color_primaries" | "-color_trc" | "-colorspace" | "-color_range" => {
                let name = value(&mut it, arg)?;
                // An input that says something else is wrong, and there is no
                // way yet to say so here.
                if !for_output {
                    return err(format!("`{arg}` goes after -i: it is for the output"));
                }
                colours::take(&mut colour, arg, name).map_err(|e| in_option(arg, &e))?;
            }
            "-force_key_frames" | "-force_key_frames:v" => {
                key_times = Some(self::key_times(value(&mut it, arg)?, arg)?);
            }
            "-fs" => size_limit = Some(byte_count(value(&mut it, arg)?, arg)?),
            "-vf" | "-filter:v" => {
                let text = value(&mut it, arg)?;
                if complex::is_graph(text) {
                    alone = Some((text, arg, Kind::Video));
                } else {
                    filters = filters::parse(text).map_err(|e| in_option(arg, &e))?;
                }
            }
            "-s" => {
                size = Some(filters::scale_to(value(&mut it, "-s")?).map_err(|e| in_option(arg, &e))?);
            }
            "-af" | "-filter:a" => {
                let text = value(&mut it, arg)?;
                if complex::is_graph(text) {
                    alone = Some((text, arg, Kind::Audio));
                    continue;
                }
                let filters = SoundFilters::new(text);
                sound_filters = Some(filters.map_err(|e| in_option(arg, &e))?);
            }
            "-filter_complex" | "-lavfi" => {
                let text = value(&mut it, arg)?;
                complex = Some(Complex::new(text).map_err(|e| in_option(arg, &e))?);
            }
            "-map" => {
                maps.push(Map::new(value(&mut it, "-map")?).map_err(|e| in_option(arg, &e))?);
            }
            "-frames:v" => {
                pictures.count = Some(positive(value(&mut it, arg)?, arg, "number of pictures")?);
            }
            "-q:v" | "-qscale:v" => {
                pictures.scale = Some(whole(value(&mut it, arg)?, arg, 0, 100)? as u8);
            }
            "-compression_level" | "-compression_level:v" => {
                pictures.level = Some(whole(value(&mut it, arg)?, arg, 0, 12)? as u8);
            }
            "-compression_algo" | "-compression_algo:v" => {
                pictures.tiff = match value(&mut it, arg)? {
                    "raw" => TiffPacking::None,
                    "packbits" => TiffPacking::PackBits,
                    "lzw" => TiffPacking::Lzw,
                    "deflate" => TiffPacking::Deflate,
                    other => {
                        let known = "packbits, raw, lzw or deflate";
                        return Err(UsageError(format!("{arg} is {known}, not `{other}`")));
                    }
                };
            }
            // Those of libvpx are words.
            "-quality" | "-quality:v" if it.clone().next().is_some_and(|value| value.parse::<f32>().is_ok()) => {
                pictures.quality = Some(whole(value(&mut it, arg)?, arg, 0, 100)? as u8);
            }
            "-lossless" | "-lossless:v" => {
                pictures.lossless = Some(whole(value(&mut it, arg)?, arg, 0, 1)? == 1);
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
                h264.is_like_xvid |= name.eq_ignore_ascii_case("libxvid");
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
            "-c:s" => {
                let name = value(&mut it, arg)?;
                subtitles = Some(subtitles::Spec::new(name).ok_or_else(|| {
                    UsageError(format!(
                        "`-c:s` is copy, srt, ass, webvtt or mov_text, not `{name}`"
                    ))
                })?);
            }
            "-timecode" => {
                let text = value(&mut it, arg)?;
                let timecode = Timecode::parse(text).ok_or_else(|| {
                    UsageError(format!(
                        "`{arg}` is like 01:02:03:04, hours to pictures, or 01:02:03;04 where \
                         numbers are left out to keep up with the clock, not `{text}`"
                    ))
                })?;
                about.take("-metadata", &format!("timecode={timecode}")).map_err(UsageError)?;
            }
            "-shortest" => shortest = true,
            "-an" => no_audio = true,
            "-vn" => no_video = true,
            "-sn" => no_subtitles = true,
            "-ar" => {
                let rate = positive(value(&mut it, "-ar")?, "-ar", "sample rate in Hz")?;
                *if for_output { &mut sample_rate } else { &mut input.sample_rate } = Some(rate);
            }
            "-ac" | "-channel_layout" | "-ch_layout" => {
                let count = match (arg, value(&mut it, arg)?) {
                    ("-ac", count) => positive(count, "-ac", "number of channels")?,
                    (_, "mono") => 1,
                    (_, "stereo") => 2,
                    (_, "5.1" | "5.1(side)") => 6,
                    (_, "7.1") => 8,
                    (_, other) => {
                        return err(format!(
                            "`{arg}` is mono, stereo, 5.1 or 7.1, not `{other}`; -ac takes a number"
                        ));
                    }
                };
                *if for_output { &mut channels } else { &mut input.channels } = Some(count);
            }
            "-sample_fmt" => {
                sample_size = Some(match value(&mut it, "-sample_fmt")? {
                    // ffmpeg's ALAC encoder has names of its own for the same.
                    "s16" | "s16p" => SampleSize::S16,
                    "s32" | "s32p" => SampleSize::S32,
                    other => {
                        return err(format!("`-sample_fmt` is s16 or s32, not `{other}`"));
                    }
                });
            }
            "-dialnorm" => {
                let level = whole(value(&mut it, arg)?, arg, -31, -1)?;
                dialogue_level = Some(level.unsigned_abs() as u8);
            }
            "-id3v2_version" => {
                tag_version = match value(&mut it, arg)? {
                    "3" => Id3Version::V3,
                    "4" => Id3Version::V4,
                    other => return err(format!("`{arg}` is 3 or 4, not `{other}`")),
                };
            }
            // The tag of 1996, of 128 bytes at the end.
            "-write_id3v1" => {
                if whole(value(&mut it, arg)?, arg, 0, 1)? == 1 {
                    notes.push(format!("`{arg} 1` changes nothing here: the tag at the start has it all"));
                }
            }
            "-movflags" => {
                let flags = value(&mut it, "-movflags")?;
                for flag in flags.strip_prefix('+').unwrap_or(flags).split('+') {
                    match flag {
                        "faststart" => index_first = true,
                        // All of these are ways to write fragments, and there is
                        // one here, which is what they ask for together.
                        "frag_keyframe" | "empty_moov" | "default_base_moof" | "cmaf" | "dash"
                        | "delay_moov" | "separate_moof" | "frag_every_frame" | "omit_tfhd_offset" => {
                            fragmented = true;
                        }
                        // Tags, colours and times are there anyway.
                        "use_metadata_tags" | "write_colr" | "negative_cts_offsets"
                        | "disable_chpl" | "skip_trailer" | "" => {}
                        other => {
                            return err(format!(
                                "`-movflags` knows faststart and frag_keyframe, not `{other}`"
                            ));
                        }
                    }
                }
            }
            name if dash::is_option(name) => {
                let options = dash.get_or_insert_default();
                dash::take(options, arg, value(&mut it, arg)?).map_err(|e| in_option(arg, &e))?;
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
            "-hls_flags" => {
                for flag in value(&mut it, arg)?.split('+').filter(|flag| !flag.is_empty()) {
                    let hls = hls.get_or_insert_default();
                    match flag {
                        "delete_segments" => hls.deletes = true,
                        // Segments are, and say so. No player ever sees half of
                        // a playlist, and all is one file or none.
                        "independent_segments" | "temp_file" => {}
                        other => {
                            return err(format!(
                                "`{arg}` knows delete_segments and independent_segments, not \
                                 `{other}`"
                            ))
                        }
                    }
                }
            }
            "-hls_segment_filename" => {
                let name = NamePattern::new(value(&mut it, arg)?);
                let name = name.map_err(|error| in_option(arg, &error.to_string()))?;
                hls.get_or_insert_default().files = Some(name);
            }
            "-hls_base_url" => {
                hls.get_or_insert_default().base_url = value(&mut it, arg)?.to_string();
            }
            "-b:v" => {
                // For VP9 and AV1, 0 is to say that only the quality counts.
                let rate = value(&mut it, arg)?;
                video_bitrate = if rate == "0" { None } else { Some(bitrate(rate, arg)?) };
            }
            "-crf" => h264.quality = Some(quality(value(&mut it, "-crf")?)?),
            "-qp" => h264.quantizer = Some(quantizer(value(&mut it, "-qp")?)?),
            "-muxrate" => {
                programme.mux_rate = Some(bitrate(value(&mut it, arg)?, arg)?.unsigned_abs());
            }
            "-preload" => {
                let wait = whole(value(&mut it, arg)?, arg, 0, i32::MAX)?.unsigned_abs();
                programme.preload = Some(Duration::from_micros(wait.into()));
            }
            "-packetsize" => {
                programme.pack_size = Some(whole(value(&mut it, arg)?, arg, 512, 65_000)?.unsigned_abs());
            }
            "-maxrate" | "-maxrate:v" => {
                let rate = bitrate(value(&mut it, arg)?, arg)?;
                h264.max_rate = Some(u64::from(rate.unsigned_abs()));
            }
            "-bufsize" | "-bufsize:v" => {
                let size = bitrate(value(&mut it, arg)?, arg)?;
                h264.buffer = Some(u64::from(size.unsigned_abs()));
            }
            "-preset" | "-preset:v" => {
                let name = value(&mut it, arg)?;
                if name.parse::<u8>().is_ok() {
                    // The ones of SVT-AV1.
                    notes.push(format!("`{arg} {name}` changes nothing here"));
                } else {
                    h264.effort = Some(effort(name)?);
                }
            }
            "-g" => {
                let count = positive(value(&mut it, "-g")?, "-g", "number of pictures")?;
                h264.keyframe_interval = Some(count);
            }
            "-keyint_min" => {
                let count = whole(value(&mut it, arg)?, arg, 0, i32::MAX)?.unsigned_abs();
                h264.scene_distance = h264.scene_distance.max(Some(count));
            }
            "-sc_threshold" => {
                if whole(value(&mut it, arg)?, arg, 0, i32::MAX)? == 0 {
                    h264.scene_distance = Some(u32::MAX);
                }
            }
            "-pass" | "-pass:v" => {
                whole(value(&mut it, arg)?, arg, 1, 3)?;
                notes.push(format!(
                    "`{arg}` changes nothing here: every pass makes the whole file, and the last \
                     is as good on its own"
                ));
            }
            // 0 is that of VP9 with 8 bits, the only one it is written with.
            "-profile:v" => {
                let name = value(&mut it, arg)?;
                studio.profile = prores_profile(name)?;
                h264.profile = if studio.profile.is_none() { Some(profile(name)?) } else { None };
            }
            "-bits_per_mb" => {
                studio.bits_per_mb = Some(whole(value(&mut it, arg)?, arg, 1, 8192)?.unsigned_abs());
            }
            "-vendor" | "-quant_mat" | "-alpha_bits" => {
                notes.push(format!("`{arg} {}` changes nothing here", value(&mut it, arg)?));
            }
            "-level" | "-level:v" => h264.level = Some(h264_level(value(&mut it, arg)?)?),
            "-bf" | "-bf:v" => {
                h264.b_pictures = Some(whole(value(&mut it, arg)?, arg, 0, 16)? as u8);
            }
            "-refs" | "-refs:v" => {
                h264.references = Some(whole(value(&mut it, arg)?, arg, 1, 16)?.min(4) as u8);
            }
            "-coder" | "-coder:v" => {
                let is_plain = match value(&mut it, arg)? {
                    "0" | "rice" | "vlc" | "cavlc" => true,
                    "1" | "2" | "ac" | "cabac" | "range_def" | "range_tab" => false,
                    other => return err(format!("`{arg}` is 0 or 1, not `{other}`")),
                };
                (studio.has_plain_coder, h264.no_cabac) = (Some(is_plain), is_plain);
            }
            "-context" => studio.has_wide_context = Some(whole(value(&mut it, arg)?, arg, 0, 1)? == 1),
            "-slices" | "-slices:v" => {
                studio.slices = Some(whole(value(&mut it, arg)?, arg, 1, 1024)?.unsigned_abs());
            }
            // -1 is what suits the version, and ours has them.
            "-slicecrc" => studio.has_crc = Some(whole(value(&mut it, arg)?, arg, -1, 2)? != 0),
            "-tune" | "-tune:v" => {
                let name = value(&mut it, arg)?;
                for name in name.split(',') {
                    match name {
                        "zerolatency" => h264.b_pictures = Some(0),
                        "fastdecode" => (h264.b_pictures, h264.no_cabac) = (Some(0), true),
                        "film" | "animation" | "grain" | "stillimage" | "psnr" | "ssim" => {
                            notes.push(format!("`{arg} {name}` changes nothing here"));
                        }
                        other => return err(format!("`{arg}` does not know `{other}`")),
                    }
                }
            }
            "-x264-params" | "-x264opts" | "-x265-params" => {
                let text = value(&mut it, arg)?;
                let unknown = x264_params(text, arg, &mut h264, &mut video_bitrate)?;
                if !unknown.is_empty() {
                    notes.push(format!("of `{arg}`, {} changes nothing here", unknown.join(", ")));
                }
            }
            "-vsync" | "-fps_mode" => match value(&mut it, arg)? {
                "auto" | "-1" => has_even_pictures = None,
                "vfr" | "passthrough" | "0" | "2" => has_even_pictures = Some(false),
                "cfr" | "1" => has_even_pictures = Some(true),
                other => return err(format!("`{arg}` is cfr, vfr or passthrough, not `{other}`")),
            },
            // What these do in ffmpeg happens here where it is needed.
            "-bsf" | "-bsf:v" | "-bsf:a" => {
                let filters = bitstream_filters(value(&mut it, arg)?).map_err(|e| in_option(arg, &e))?;
                if let (Some(filter), "-bsf:a") = (filters.first(), arg) {
                    return err(format!("`{}` is for pictures: `-bsf:v`", filter.name()));
                }
                if arg != "-bsf:a" {
                    bitstream = filters;
                }
            }
            "-brand" => {
                let name = value(&mut it, arg)?;
                let letters = format!("{name:<4}");
                let is_brand = |b: &&[u8; 4]| b.iter().all(|byte| (0x20..0x7F).contains(byte));
                brand = Some(*letters.as_bytes().as_array().filter(is_brand).ok_or_else(|| {
                    UsageError(format!("`{arg}` has up to four letters, unlike `{name}`"))
                })?);
            }
            "-hash" => {
                let name = value(&mut it, arg)?;
                digest = Some(Digest::from_name(name).ok_or_else(|| {
                    let names = Digest::ALL.map(Digest::name).join(", ");
                    UsageError(format!("`{arg}` is one of {names}, not `{name}`"))
                })?);
            }
            "-update" => {
                pictures.overwrites = whole(value(&mut it, arg)?, arg, 0, 1)? == 1;
            }
            "-vbr" => match value(&mut it, arg)? {
                "on" | "constrained" => {}
                "0" | "off" => {
                    notes.push(format!("`{arg}`: the rate always goes up and down a little here"));
                }
                // The steps of the Fraunhofer encoder, as qualities of ours.
                step => {
                    let step = whole(step, arg, 1, 5)?;
                    audio_quality = Some([0.2, 0.35, 0.5, 0.65, 0.85][step as usize - 1]);
                }
            },
            "-tag:v" | "-vtag" => {
                let name = value(&mut it, arg)?;
                if name.eq_ignore_ascii_case("xvid") {
                    h264.is_like_xvid = true;
                } else if !["avc1", "hvc1", "av01", "vp09", "mp4v", "FMP4"].contains(&name) {
                    notes.push(format!("`{arg} {name}` changes nothing: the name goes with the codec"));
                }
            }
            "-flags" | "-flags:v" => {
                // The others need nothing here.
                let flags = value(&mut it, arg)?;
                if let Some(at) = flags.find("qpel") {
                    h264.has_quarter_samples = !flags[..at].ends_with('-');
                }
                mpeg2.set_flags(flags);
            }
            "-minrate" | "-minrate:v" => match value(&mut it, arg)? {
                "0" => mpeg2.set_least_rate(0),
                rate => mpeg2.set_least_rate(bitrate(rate, arg)?.unsigned_abs()),
            },
            name if Mpeg2Args::knows(name) => {
                let value = value(&mut it, arg)?;
                mpeg2.set(arg, value).map_err(UsageError)?;
                if Mpeg2Args::is_idle(name) {
                    notes.push(format!("`{arg} {value}` changes nothing here"));
                }
            }
            name if NO_EFFECT.contains(&name) => {
                value(&mut it, arg)?;
            }
            "-b:a" | "-ab" => {
                audio_bitrate = Some(bitrate(value(&mut it, arg)?, arg)?.unsigned_abs());
            }
            "-q:a" | "-aq" => audio_quality = Some(sound_quality(value(&mut it, arg)?)?),
            "-jobs" => jobs = Some(job_count(value(&mut it, "-jobs")?)?),
            "-threads" => threads = thread_count(value(&mut it, "-threads")?)?,
            "-y" => overwrite = true,
            "-n" => overwrite = false,
            // Alone it means more here, and with a level what it does in ffmpeg.
            "-v" if it.as_slice().first().is_none_or(|next| level(next).is_none()) => {
                verbose = true;
            }
            "-v" | "-loglevel" => {
                let name = value(&mut it, arg)?;
                (says, verbose) = level(name).ok_or_else(|| {
                    UsageError(format!(
                        "`{arg}` is quiet, error, warning, info or verbose, not `{name}`"
                    ))
                })?;
            }
            "--verbose" => verbose = true,
            "-stats" => stats = Some(true),
            "-nostats" => stats = Some(false),
            "-progress" => {
                let name = value(&mut it, arg)?;
                progress = Some(match name.strip_prefix("file:").unwrap_or(name) {
                    "pipe:2" => PathBuf::from("/dev/stderr"),
                    name => file(name, ["-", "pipe:", "pipe:1"], STDOUT),
                });
            }
            "-stats_period" => {
                value(&mut it, arg)?;
            }
            "-qmin" => vp9.finest = Some(bound_of_quantizers(value(&mut it, arg)?, arg)?),
            "-qmax" => vp9.coarsest = Some(bound_of_quantizers(value(&mut it, arg)?, arg)?),
            "-auto-alt-ref" => vp9.hidden = Some(whole(value(&mut it, arg)?, arg, -1, 6)? != 0),
            "-qdiff" | "-qcomp" | "-trellis" | "-me_range" | "-subq"
            // Of libvpx and libaom.
            | "-tile-rows" => {
                let value = value(&mut it, arg)?;
                notes.push(format!("`{arg} {value}` changes nothing here"));
            }
            "-deadline" | "-quality" => {
                vp9.deadline = Some(match value(&mut it, arg)? {
                    "best" => Deadline::Best,
                    "good" => Deadline::Good,
                    "realtime" | "rt" => Deadline::Realtime,
                    other => return err(format!("`{arg}` is best, good or realtime, not `{other}`")),
                });
            }
            "-cpu-used" | "-speed" => {
                // libvpx does not look at the sign either.
                vp9.speed = Some(whole(value(&mut it, arg)?, arg, -16, 16)?.unsigned_abs() as u8);
            }
            // -1 leaves these two to the encoder.
            "-tile-columns" => {
                vp9.tile_columns = u8::try_from(whole(value(&mut it, arg)?, arg, -1, 6)?).ok();
            }
            "-lag-in-frames" => vp9.lag = u32::try_from(whole(value(&mut it, arg)?, arg, -1, i32::MAX)?).ok(),
            // Several threads always share a tile here.
            "-row-mt" => {
                whole(value(&mut it, arg)?, arg, -1, 1)?;
            }
            "-report" => notes.push("`-report` writes no file here; --verbose says more".into()),
            "-copyts" | "-start_at_zero" => {
                notes.push(format!("`{arg}` changes nothing here: every output starts at 0"));
            }
            // Gaps in the sound are always filled, which is all it does now.
            "-async" => {
                whole(value(&mut it, arg)?, arg, 0, i32::MAX)?;
            }
            name if NO_EFFECT_ALONE.contains(&name) => {}
            other if other.starts_with('-') && other != "-" => {
                return err(format!("unknown option `{other}`"));
            }
            other => {
                output = Some(file(other, ["-", "pipe:", "pipe:1"], STDOUT));
                outputs.push(options.len() - 1);
            }
        }
    }
    if outputs.len() > 1 {
        if outputs[0] < input_count {
            return err("an output goes behind all inputs");
        }
        return Ok(Parsed::Several(split(argv, &options, &outputs, input_count)));
    }

    if let Some((text, arg, kind)) = alone {
        if complex.is_some() {
            return err(format!("this {arg} can't go with -filter_complex; write its filters into that"));
        }
        let mut graph = Complex::alone(text, kind).map_err(|e| in_option(arg, &e))?;
        if !maps.is_empty() {
            // What comes out goes where the stream itself would have gone.
            let place = maps.iter().position(|map: &Map| map.is_first(kind));
            let place = place.ok_or_else(|| {
                UsageError(format!("{arg} with names needs `-map 0:v` or `-map 0:a` for its stream"))
            })?;
            maps[place] = Map::new(&format!("[{arg}]")).map_err(|e| in_option(arg, &e))?;
            graph.exits[0].label = Some(arg.to_string());
        }
        complex = Some(graph);
    }
    let is_moved = |input: &InputArgs| !(input.later + input.earlier).is_zero();
    match &inputs[..] {
        [] if complex.is_none() => return err("no input given; use -i PATH"),
        [input] if is_moved(input) && !is_of_subtitles(input) => {
            return err("`-itsoffset` moves an input against the others, and there is only one");
        }
        _ => {}
    }
    let only_dumps = output.is_none() && inputs.iter().any(|input| !input.dumps.is_empty());
    if only_dumps {
        output = Some("-".into());
        output_format = Some(Container::Null);
    }
    let Some(mut output) = output else {
        return err("no output given; pass a path, or -o PATH");
    };
    let mut tee = Vec::new();
    if is_tee {
        let text = output.to_str().ok_or_else(|| UsageError("`-f tee` needs names in UTF-8".into()))?;
        let one = |line: &[String]| match parse_transcode(line) {
            Ok(Parsed::One(args)) => Ok(*args),
            Ok(Parsed::Several(_)) => Err("an output of `tee` has one name".to_string()),
            Err(UsageError(reason)) => Err(reason),
        };
        tee = tee::parts(text, one).map_err(|e| in_option("-f tee", &e))?;
        // What is made for the first is what all of them get.
        let first = &tee[0].args;
        (output, output_format, is_quicktime) =
            (first.output.clone(), first.output_format, first.is_quicktime);
        programme = first.programme;
    }
    if inputs.iter().any(|input| input.path == output) {
        return err("input and output are the same file");
    }
    // That of WebP is a quality from 0 to 100.
    let is_webp = output.extension().is_some_and(|ending| ending.eq_ignore_ascii_case("webp"));
    if let Some(scale) = pictures.scale.filter(|scale| !is_webp && !(1..=31).contains(scale)) {
        return err(format!("`-q:v` is a number from 1 (best) to 31, not {scale}"));
    }
    let holder = output_format.or_else(|| container_from_path(&output));
    if no_audio && no_video && (no_subtitles || holder.and_then(registry::usual_subtitles).is_none()) {
        return err("`-an` and `-vn` together leave nothing to write");
    }
    // What is left out needs no options, but scripts give them all the same.
    let mut is_idle = |flag: &str, reason: &str| {
        notes.push(format!("`{flag}` changes nothing: {reason}"));
    };
    let is_sound = maps.is_empty() && holder.is_some_and(Container::is_sound_only);
    if no_video || is_sound {
        let reason = match holder.filter(|_| !no_video) {
            Some(container) => format!("a {container} file only holds sound"),
            None => "`-vn` leaves out the pictures".to_string(),
        };
        // The cover of a song can be one that is made.
        let is_cover = matches!(video, Some(CodecSpec::To(codec)) if codec.is_picture());
        if let Some(flag) = video_flag.filter(|_| no_video || !is_cover) {
            is_idle(flag, &reason);
            video = None;
        }
        let idle = [
            (!filters.is_empty(), "-vf"),
            (size.take().is_some(), "-s"),
            (pictures.count.take().is_some(), "-frames:v"),
        ];
        idle.iter().filter(|(given, _)| *given).for_each(|(_, flag)| is_idle(flag, &reason));
        filters.clear();
    }
    if no_subtitles && subtitles.take().is_some() {
        is_idle("-c:s", "`-sn` leaves out the subtitles");
    }
    if no_audio && audio.take().is_some() && audio_flag {
        is_idle("-c:a", "`-an` leaves out the sound");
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

    if output_format == Some(Container::RawVideo) && video == Some(CodecSpec::Copy) {
        // Coded pictures and nothing around them.
        output_format = Some(Container::AnnexB);
    }
    let output_container = output_format.or_else(|| container_from_path(&output));
    if output_format.is_none() {
        let ending = output.extension().and_then(|ending| ending.to_str()).unwrap_or_default();
        is_quicktime = ending.eq_ignore_ascii_case("mov");
        brand = brand.or(usual_brand(ending));
    }
    if video.is_none() || video == Some(CodecSpec::Copy) {
        // That is for a decoder, and there is none for copies. Without a codec it is not
        // known yet, and whoever wants fewer pictures doesn't copy them.
        let is_copy = video.is_some();
        inputs.iter_mut().for_each(|input| input.has_only_keys &= !is_copy);
    }
    if segments.is_some() && !is_segmented {
        return err("the `-segment_` options are for `-f segment`");
    }
    let segments = is_segmented.then(|| segments.unwrap_or_default());
    if let (Some(Container::Hls), Some(first)) = (output_container, pictures.output_start) {
        hls.get_or_insert_default().first = first;
        pictures.output_start = None;
    }
    if let Some(files) = hls.as_mut().and_then(|hls| hls.files.as_mut()) {
        *files = files.seen_from(output.parent().unwrap_or(Path::new("")));
    }
    let is_raw = output_container.is_some_and(registry::writes_raw_video);
    let is_for_tests = output_container.is_some_and(Container::is_for_tests);
    if let Some(name) = wants_prores.filter(|_| video != Some(CodecSpec::To(Codec::ProRes))) {
        return err(format!("`-pix_fmt {name}` is for `-c:v prores`; everything else gets yuv420p"));
    }
    match output_pixels {
        None | Some(PixelFormat::Yuv420p) => {}
        Some(_) if output_container == Some(Container::RawVideo) => {}
        Some(PixelFormat::Yuv422p) if video == Some(CodecSpec::To(Codec::Mpeg2Video)) => {
            // Its encoder makes them from what all others get.
            (mpeg2.is_422, output_pixels) = (true, None);
        }
        Some(format) => {
            return err(format!(
                "`-pix_fmt {}` is for raw pictures (.yuv or -f rawvideo); everything else gets \
                 yuv420p",
                format.name()
            ));
        }
    }

    filters.extend(size);
    let picture_shape = aspect;
    let args = TranscodeArgs {
        inputs,
        output,
        output_format,
        is_quicktime,
        programme,
        mpeg2,
        brand,
        digest,
        bitstream,
        dash,
        // Copying is the default: it is the one thing every supported
        // container pair can do, and it never silently spends CPU. Raw
        // pictures can only be decoded ones.
        is_video_named: video.is_some(),
        video: match video {
            None | Some(CodecSpec::RawVideo) if is_for_tests => {
                CodecSpec::To(Codec::RawVideo(PixelFormat::Yuv420p))
            }
            // As packets like any other, and not as a file of its own.
            Some(CodecSpec::RawVideo) if output_container == Some(Container::Avi) => {
                CodecSpec::To(Codec::RawVideo(PixelFormat::Yuv420p))
            }
            None if is_raw => CodecSpec::RawVideo,
            video => video.unwrap_or(CodecSpec::Copy),
        },
        pixel_format: output_pixels.unwrap_or(PixelFormat::Yuv420p),
        audio,
        subtitles,
        output_frame_rate,
        has_even_pictures,
        video_bitrate,
        h264,
        vp9,
        studio,
        pictures,
        filters,
        complex,
        picture_shape,
        colour,
        key_times,
        size_limit,
        maps,
        output_part,
        shortest,
        jobs,
        threads,
        no_audio,
        no_video,
        no_subtitles,
        sample_rate: sample_rate.or(sound_filters.as_ref().and_then(|f| f.sample_rate)),
        sound_filters,
        channels,
        sample_size,
        dialogue_level,
        audio_bitrate,
        audio_quality,
        fragmented,
        tag_version,
        segments,
        hls,
        tee,
        only_dumps,
        index_first,
        overwrite,
        verbose,
        stats,
        progress,
        says,
        about,
        notes,
        number: 0,
    };
    let mut args = args;
    let is_empty = |range: Range<Duration>| range.start >= range.end;
    let mut parts = args.inputs.iter().map(|input| input.part).chain([output_part]);
    if parts.any(|part| is_empty(part.range())) || args.cut().is_some_and(is_empty) {
        return err("`-ss`, `-t` and `-to` leave nothing: the end is not after the start");
    }
    let is_vpx = args.makes_vpx();
    if let (true, Some(max_rate), None) = (is_vpx, args.h264.max_rate, args.h264.buffer) {
        // As much as with libvpx.
        args.h264.buffer = Some(max_rate.saturating_mul(6));
    }
    let h264 = &args.h264;
    let profile = args.studio.profile.map(|_| "-profile:v");
    let flag = h264.first().or(args.vp9.first()).or(args.studio.first()).or(profile);
    if let (Some(flag), CodecSpec::Copy, true) = (flag, args.video, args.is_video_named) {
        args.notes.push(format!("`{flag}` changes nothing: the pictures are copied"));
    }
    if let (CodecSpec::To(codec @ (Codec::H264 | Codec::H265)), Some(quality)) = (args.video, h264.quality) {
        if quality > 51.0 {
            return err(format!("`-crf` goes from 0 to 51 in {}, got `{quality}`", codec.name()));
        }
    }
    let sizes = [
        (h264.quality.is_some(), "-crf"),
        (h264.quantizer.is_some(), "-qp"),
        // With VP9 and VP8 it is the most that `-crf` may take.
        (args.video_bitrate.is_some() && !(is_vpx && h264.quality.is_some()), "-b:v"),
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
        let is_copy = args.audio == Some(CodecSpec::Copy);
        if is_copy && args.sound_filters.is_some() {
            return err(format!(
                "`{flag}` changes the sound, which `copy` leaves as it is; name a codec with -c:a"
            ));
        }
        if no_audio || is_copy {
            let reason = if no_audio { "`-an` leaves out the sound" } else { "the sound is copied" };
            args.notes.push(format!("`{flag}` changes nothing: {reason}"));
            (args.sound_filters, args.sample_rate, args.channels) = (None, None, None);
            (args.sample_size, args.dialogue_level) = (None, None);
            (args.audio_bitrate, args.audio_quality) = (None, None);
        }
    }
    if args.sample_size.is_some()
        && !matches!(args.audio, None | Some(CodecSpec::To(Codec::Flac | Codec::Alac)))
    {
        return err("`-sample_fmt` is for FLAC and ALAC; a pcm_ codec has its sample size in its name");
    }
    if args.audio_bitrate.is_some() && args.audio_quality.is_some() {
        return err("`-b:a` and `-q:a` are two ways to set the same thing; give one of them");
    }
    Ok(Parsed::One(Box::new(args)))
}

/// The changes to coded pictures that `-bsf` names, without those that happen here
/// where they are needed.
fn bitstream_filters(text: &str) -> Result<Vec<bitstream::Filter>, String> {
    let names = text.split(',').filter(|name| !NEEDLESS_FILTERS.contains(name));
    let filters = names.map(|text| {
        let name = text.split('=').next().unwrap_or(text);
        bitstream::Filter::parse(text)
            .unwrap_or_else(|| Err(format!("there is no bitstream filter `{name}`")))
    });
    filters.collect()
}

/// What MP4 files of this format or with this ending say that they are.
fn usual_brand(name: &str) -> Option<[u8; 4]> {
    Some(match &name.to_ascii_lowercase()[..] {
        "m4a" | "ipod" => *b"M4A ",
        "m4b" => *b"M4B ",
        "m4v" => *b"M4V ",
        "3gp" => *b"3gp6",
        "3g2" => *b"3g2b",
        "f4v" => *b"f4v ",
        _ => return None,
    })
}

fn in_option(flag: &str, reason: &str) -> UsageError {
    UsageError(format!("`{flag}`: {reason}"))
}

/// What a shell connects, by the names that Linux has for it. `run` opens them
/// itself, so they work on other systems too.
pub const STDIN: &str = "/dev/stdin";
pub const STDOUT: &str = "/dev/stdout";

fn input_file(name: &str) -> PathBuf {
    file(name, ["-", "pipe:", "pipe:0"], STDIN)
}

/// A file by its name, where `standard` are ffmpeg's names for the input or
/// output that a shell connects.
fn file(name: &str, standard: [&str; 3], device: &str) -> PathBuf {
    PathBuf::from(if standard.contains(&name) { device } else { name })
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

/// Whether an input has subtitles and nothing else, going by its name.
fn is_of_subtitles(input: &InputArgs) -> bool {
    let container = input.format.or_else(|| container_from_path(&input.path));
    container.is_some_and(|container| container.subtitles().is_some())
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

/// ffmpeg's names for how much is said, and whether that includes the log.
fn level(name: &str) -> Option<(Level, bool)> {
    Some(match name {
        "quiet" => (Level::Nothing, false),
        "panic" | "fatal" | "error" => (Level::Errors, false),
        "warning" => (Level::Warnings, false),
        "info" => (Level::Everything, false),
        "verbose" | "debug" | "trace" => (Level::Everything, true),
        _ => return None,
    })
}

/// ffmpeg's `16:9` or `1.7777`.
fn picture_shape(text: &str) -> Option<PixelAspect> {
    if let Some((width, height)) = text.split_once(':') {
        return PixelAspect::new(width.parse().ok()?, height.parse().ok()?);
    }
    let shape: f64 = text.parse().ok().filter(|shape| (0.01..=100.0).contains(shape))?;
    PixelAspect::new((shape * 100_000.0).round() as u64, 100_000)
}

/// `-force_key_frames`, as times between commas or, from ffmpeg's expressions,
/// the one that everybody uses.
fn key_times(text: &str, flag: &str) -> Result<KeyTimes, UsageError> {
    let wrong = || {
        UsageError(format!(
            "`{flag}` needs times like `0,4.5,1:20`, or `expr:gte(t,n_forced*2)` for every 2 \
             seconds, got `{text}`"
        ))
    };
    let Some(expression) = text.strip_prefix("expr:") else {
        let times: Option<Vec<Duration>> = text.split(',').map(|time| read_time(time.trim())).collect();
        let mut times = times.ok_or_else(wrong)?;
        times.sort_unstable();
        return Ok(KeyTimes::At(times));
    };
    let bare: String = expression.chars().filter(|c| !c.is_whitespace() && *c != '\\').collect();
    let product = bare.strip_prefix("gte(t,").and_then(|rest| rest.strip_suffix(')'));
    let every = product.and_then(|product| {
        let number = product.strip_prefix("n_forced*").or(product.strip_suffix("*n_forced"))?;
        read_time(number).filter(|time| !time.is_zero())
    });
    every.map(KeyTimes::Every).ok_or_else(wrong)
}

/// A number of bytes, with `k`, `M` and `G` for thousands of them.
fn byte_count(text: &str, flag: &str) -> Result<u64, UsageError> {
    let digits = text.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let scale = match &text[digits.len()..] {
        "" => Some(1),
        "k" | "K" | "kB" => Some(1_000),
        "M" | "MB" => Some(1_000_000),
        "G" | "GB" => Some(1_000_000_000),
        "Ki" | "KiB" => Some(1 << 10),
        "Mi" | "MiB" => Some(1 << 20),
        "Gi" | "GiB" => Some(1 << 30),
        _ => None,
    };
    let count = digits.parse().ok().filter(|&count: &u64| count > 0);
    let count = count.zip(scale).and_then(|(count, scale)| count.checked_mul(scale));
    count.ok_or_else(|| UsageError(format!("`{flag}` needs a size like `10M`, got `{text}`")))
}

fn picture_size(value: &str, flag: &str) -> Result<(u32, u32), UsageError> {
    let size = value.split_once('x').and_then(|(width, height)| {
        let side = |text: &str| text.parse().ok().filter(|&side: &u32| side > 0);
        side(width).zip(side(height))
    });
    size.ok_or_else(|| {
        UsageError(format!("`{flag}` before -i needs a size like 1280x720, got `{value}`"))
    })
}

fn pixel_format(value: &str, flag: &str) -> Result<PixelFormat, UsageError> {
    PixelFormat::from_name(value).ok_or_else(|| {
        let names = PixelFormat::ALL.map(PixelFormat::name).join(", ");
        UsageError(format!("`{flag}` knows {names}, not `{value}`"))
    })
}

fn time(value: &str, flag: &str) -> Result<Duration, UsageError> {
    read_time(value).ok_or_else(|| {
        UsageError(format!("`{flag}` needs a time like `12.5` or `1:02:03.5`, got `{value}`"))
    })
}

/// Seconds or `[HH:]MM:SS`, either with a fraction. ffmpeg's units `s`, `ms`
/// and `us` may follow a plain number.
pub fn read_time(value: &str) -> Option<Duration> {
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
        Some(b'k') | Some(b'K') => (&value[..value.len() - 1], 1e3),
        Some(b'm') | Some(b'M') => (&value[..value.len() - 1], 1e6),
        _ => (value, 1.0),
    };
    // Not `inf`, `1e3` and the like, which are numbers for `parse` too.
    let is_plain = digits.bytes().all(|byte| byte.is_ascii_digit() || byte == b'.');
    match digits.parse::<f64>() {
        Ok(n) if is_plain && n * scale >= 1.0 => match (n * scale).round() {
            rate if rate <= f64::from(i32::MAX) => Ok(rate as i32),
            _ => err(format!("bitrate `{value}` is too large")),
        },
        _ => err(format!(
            "`{flag}` needs a positive bitrate like `800k` or `1.5M`, got `{value}`"
        )),
    }
}

/// How long this is played, if a second is played this long.
pub fn scaled(time: Duration, second: Duration) -> Duration {
    // No product of two times is too large for this.
    let nanos = time.as_nanos().saturating_mul(second.as_nanos()) / 1_000_000_000;
    u64::try_from(nanos).map_or(Duration::MAX, Duration::from_nanos)
}

fn quality(value: &str) -> Result<f32, UsageError> {
    match value.parse() {
        Ok(number) if (0.0..=63.0).contains(&number) => Ok(number),
        _ => err(format!("`-crf` needs a number from 0 to 51, or for VP9 and AV1 to 63, got `{value}`")),
    }
}

fn quantizer(value: &str) -> Result<u8, UsageError> {
    match value.parse() {
        Ok(number) if number <= 51 => Ok(number),
        _ => err(format!("`-qp` needs a whole number from 0 to 51, got `{value}`")),
    }
}

/// x264 and x265 have ten presets and NVENC seven, our encoders three.
fn effort(name: &str) -> Result<Effort, UsageError> {
    match name {
        "ultrafast" | "superfast" | "veryfast" | "p1" | "p2" | "p3" => Ok(Effort::Fast),
        "faster" | "fast" | "medium" | "p4" | "p5" => Ok(Effort::Normal),
        "slow" | "slower" | "veryslow" | "placebo" | "p6" | "p7" => Ok(Effort::Slow),
        _ => err(format!("`-preset` is veryfast, medium or slow, not `{name}`")),
    }
}

/// The profiles of ProRes, or `None` if it is none of them.
fn prores_profile(name: &str) -> Result<Option<prores::Profile>, UsageError> {
    Ok(Some(match name {
        "proxy" | "0" => prores::Profile::Proxy,
        "lt" | "1" => prores::Profile::Light,
        "standard" | "2" => prores::Profile::Standard,
        "hq" | "3" => prores::Profile::High,
        "4444" | "4444xq" | "4" | "5" => {
            return err(format!(
                "there is no `-profile:v {name}`: our ProRes is proxy, lt, standard or hq, all with 4:2:2"
            ));
        }
        _ => return Ok(None),
    }))
}

fn profile(name: &str) -> Result<Profile, UsageError> {
    match name {
        "baseline" => Ok(Profile::Baseline),
        "main" => Ok(Profile::Main),
        "high" => Ok(Profile::High),
        _ => err(format!("`-profile:v` is baseline, main or high, not `{name}`")),
    }
}

/// Levels of H.264 and H.265 as in 4, 4.1 or 41.
fn h264_level(value: &str) -> Result<u8, UsageError> {
    let number = match value.split_once('.') {
        Some((whole, tenth)) if tenth.len() == 1 => format!("{whole}{tenth}").parse().ok(),
        Some(_) => None,
        None => value.parse().ok().map(|n: u8| if n < 10 { n * 10 } else { n }),
    };
    number.filter(|number| (10..=62).contains(number)).ok_or_else(|| {
        UsageError(format!("`-level` is a level such as 3.1 or 4.0, not `{value}`"))
    })
}

/// What `key=value:key=value` for x264 or x265 has that our encoders can do as
/// well.
/// Gives back the keys of the rest.
fn x264_params(
    text: &str,
    flag: &str,
    h264: &mut H264Options,
    video_bitrate: &mut Option<i32>,
) -> Result<Vec<String>, UsageError> {
    let mut unknown = Vec::new();
    for pair in text.split(':').filter(|pair| !pair.is_empty()) {
        let (key, value) = pair.split_once('=').unwrap_or((pair, "1"));
        // Rates are in thousands of bits.
        let thousands = || bitrate(&format!("{value}k"), flag);
        match key {
            "crf" => h264.quality = Some(quality(value)?),
            "qp" => h264.quantizer = Some(quantizer(value)?),
            "bitrate" => *video_bitrate = Some(thousands()?),
            "vbv-maxrate" => h264.max_rate = Some(u64::from(thousands()?.unsigned_abs())),
            "vbv-bufsize" => h264.buffer = Some(u64::from(thousands()?.unsigned_abs())),
            "min-keyint" | "keyint_min" => {
                let count = whole(value, flag, 0, i32::MAX)?.unsigned_abs();
                h264.scene_distance = h264.scene_distance.max(Some(count));
            }
            "scenecut" if value == "0" => h264.scene_distance = Some(u32::MAX),
            "no-scenecut" if value != "0" => h264.scene_distance = Some(u32::MAX),
            "scenecut" | "no-scenecut" => {}
            "keyint" => h264.keyframe_interval = Some(positive(value, flag, "number of pictures")?),
            "bframes" => h264.b_pictures = Some(whole(value, flag, 0, 16)? as u8),
            "ref" => h264.references = Some(whole(value, flag, 0, 16)?.clamp(1, 4) as u8),
            "level" | "level-idc" => h264.level = Some(h264_level(value)?),
            "cabac" => h264.no_cabac = value == "0",
            "no-cabac" => h264.no_cabac = value != "0",
            _ => unknown.push(key.to_string()),
        }
    }
    Ok(unknown)
}

fn sound_quality(value: &str) -> Result<f32, UsageError> {
    match value.parse() {
        Ok(quality) if (-1.0..=10.0).contains(&quality) => Ok(quality),
        _ => err(format!(
            "`-q:a` needs a quality from 0 to 9 for MP3, 0 to 1 for AAC or -1 to 10 for \
             Vorbis, got `{value}`"
        )),
    }
}

/// A bound for quantizers. Codecs differ in how far theirs go, and most have no use
/// for it here.
fn bound_of_quantizers(value: &str, flag: &str) -> Result<u8, UsageError> {
    whole(value, flag, -1, 1024).map(|bound| bound.clamp(0, 63) as u8)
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
    fn everyday_options_are_known_by_all_their_names() {
        let of = |options: &[&str]| transcode(&[&["-i", "in.mp4"], options, &["o.mp4"]].concat());
        assert_eq!(of(&["-codec:", "copy"]).video, CodecSpec::Copy);
        assert_eq!(of(&["-vb", "1M"]).video_bitrate, Some(1_000_000));
        assert_eq!(of(&["-c:v", "h264_nvenc"]).video, CodecSpec::To(Codec::H264));
        assert_eq!(of(&["-b:v", "0", "-crf", "30"]).video_bitrate, None);
        assert_eq!(of(&["-preset", "p1"]).h264.effort, Some(Effort::Fast));
        assert_eq!(of(&["-sc_threshold", "0", "-keyint_min", "48"]).h264.scene_distance, Some(u32::MAX));
        assert!(of(&["-sn", "-dn", "-flush_packets", "1"]).notes.is_empty());
        assert_eq!((of(&["-nostats"]).stats, of(&["-stats"]).stats), (Some(false), Some(true)));
        assert_eq!(of(&["-fs", "10M"]).size_limit, Some(10_000_000));
        assert_eq!(of(&["-fs", "1KiB"]).size_limit, Some(1024));
        let shape = |text| of(&["-aspect", text]).picture_shape.map(|s| (s.width(), s.height()));
        assert_eq!((shape("16:9"), shape("1.5")), (Some((16, 9)), Some((3, 2))));
        for (options, reason) in [
            (&["-fs", "10X"][..], "10M"),
            (&["-aspect", "wide"], "16:9"),
            (&["-colorspace", "red"], "bt709"),
            (&["-sseof", "-3"], "before the -i"),
            (&["-force_key_frames", "expr:gt(t,3)"], "n_forced"),
        ] {
            let error = usage_error(&[options, &["o.mp4"]].concat());
            assert!(error.contains(reason), "{options:?}: {error}");
        }
    }

    #[test]
    fn key_pictures_come_when_they_are_asked_for() {
        let times = |text| transcode(&["-i", "a", "-force_key_frames", text, "b.mp4"]).key_times;
        let seconds = Duration::from_secs;
        assert_eq!(times("4,0,1:00"), Some(KeyTimes::At(vec![seconds(0), seconds(4), seconds(60)])));
        for text in ["expr:gte(t,n_forced*2)", "expr:gte(t, 2*n_forced)", "expr:gte(t\\,n_forced*2)"] {
            assert_eq!(times(text), Some(KeyTimes::Every(seconds(2))), "{text}");
        }
    }

    #[test]
    fn segments_have_names_as_seen_from_their_playlist() {
        let of = |options: &[&str]| {
            let line = [&["-i", "in.mp4", "-c", "copy"], options, &["-y", "out/list.m3u8"]].concat();
            transcode(&line).hls_options().names
        };
        let names = of(&["-start_number", "5", "-hls_segment_filename", "out/s%03d.ts"]);
        assert_eq!(names.first, 5);
        assert_eq!(names.files.unwrap().path(5), PathBuf::from("s005.ts"));
        assert_eq!(of(&["-hls_base_url", "http://a/"]).base_url, "http://a/");
        assert!(of(&["-hls_flags", "independent_segments"]).files.is_none());
    }

    #[test]
    fn inputs_can_start_from_their_end_or_be_many_files() {
        let t = transcode(&[
            "-sseof", "-3.5", "-noautorotate", "-re", "-i", "a.mp4", "-pattern_type", "glob", "-i",
            "*.png", "b.mp4",
        ]);
        assert_eq!(t.inputs[0].from_end, Some(Duration::from_millis(3500)));
        assert!(t.inputs[0].stays_turned && t.inputs[0].is_paced && !t.inputs[0].is_glob);
        assert!(t.inputs[1].is_glob && !t.inputs[1].is_paced);
    }

    #[test]
    fn a_level_says_how_much_is_said() {
        let level = |argv: &[&str]| {
            let t = transcode(&[argv, &["-i", "a", "b.mkv"]].concat());
            (t.says, t.verbose)
        };
        assert_eq!(level(&[]), (Level::Everything, false));
        assert_eq!(level(&["-v"]), (Level::Everything, true));
        assert_eq!(level(&["-hide_banner", "-v", "error", "-nostdin"]), (Level::Errors, false));
        assert_eq!(level(&["-loglevel", "quiet"]), (Level::Nothing, false));
        assert_eq!(level(&["-loglevel", "debug"]), (Level::Everything, true));
        assert!(transcode(&["-i", "a", "b.mkv", "-v"]).verbose);
        assert!(parse_args(&["-loglevel", "loud", "-i", "a", "b.mkv"]).is_err());
    }

    #[test]
    fn raw_inputs_are_described_before_them() {
        let t = transcode(&[
            "-f", "rawvideo", "-s", "64x48", "-pix_fmt", "bgr24", "-r", "30000/1001", "-i", "-", "-f",
            "f32le", "-ar", "16000", "-ac", "2", "-i", "b", "-ar", "48000", "-pix_fmt", "yuv420p",
            "c.mp4",
        ]);
        let [video, sound] = &t.inputs[..] else { panic!("{t:?}") };
        assert_eq!(video.format, Some(Container::RawVideo));
        assert_eq!(video.size, Some((64, 48)));
        assert_eq!(video.pixel_format, Some(PixelFormat::Bgr24));
        assert_eq!(video.frame_rate, Some((30_000, 1001)));
        assert_eq!((sound.sample_rate, sound.channels), (Some(16_000), Some(2)));
        assert_eq!((t.sample_rate, t.channels), (Some(48_000), None));
        assert_eq!(t.video, CodecSpec::Copy);
        // Raw pictures can only be decoded ones.
        for output in [&["a.y4m"][..], &["a.yuv"], &["-f", "rawvideo", "-"]] {
            let argv = [&["-i", "a.mp4"], output].concat();
            assert_eq!(transcode(&argv).video, CodecSpec::RawVideo, "{output:?}");
        }
        let format = |argv: &[&str]| transcode(argv).pixel_format;
        assert_eq!(format(&["-i", "a", "-pix_fmt", "rgb24", "a.yuv"]), PixelFormat::Rgb24);
        for (argv, reason) in [
            (&["-i", "a", "-pix_fmt", "rgb24", "a.mp4"][..], "is for raw pictures"),
            (&["-i", "a", "-pix_fmt", "yuv", "a.yuv"], "nv12"),
            (&["-s", "64", "-i", "a", "a.mp4"], "1280x720"),
            (&["-s", "0x64", "-i", "a", "a.mp4"], "1280x720"),
            (&["-r", "0", "-i", "a", "a.mp4"], "pictures per second"),
        ] {
            let UsageError(message) = parse_args(argv).unwrap_err();
            assert!(message.contains(reason), "{argv:?}: {message}");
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
    fn a_dash_is_what_the_shell_connects() {
        for (input, output) in [("-", "-"), ("pipe:", "pipe:"), ("pipe:0", "pipe:1")] {
            let t = transcode(&["-i", input, "-f", "matroska", output]);
            assert_eq!(t.inputs[0].path, PathBuf::from("/dev/stdin"));
            assert_eq!(t.output, PathBuf::from("/dev/stdout"));
            assert!(t.is_to_stdout());
            for argv in [&["probe", input][..], &["probe", "-i", input]] {
                let argv: Vec<String> = argv.iter().map(|word| word.to_string()).collect();
                match parse(&argv).unwrap() {
                    Command::Probe(probe) => assert_eq!(probe.input, PathBuf::from("/dev/stdin")),
                    other => panic!("{other:?}"),
                }
            }
        }
        assert_eq!(transcode(&["-i", "a", "-o", "-"]).output, PathBuf::from("/dev/stdout"));
        assert_eq!(transcode(&["-i", "pipe:1", "b"]).inputs[0].path, PathBuf::from("pipe:1"));
    }

    #[test]
    fn options_go_to_the_next_file() {
        let t = transcode(&[
            "-ss", "3", "-i", "a.mp4", "-f", "mp3", "-itsoffset", "-1.5", "-t", "4", "-i", "b",
            "-itsoffset", "2", "-i", "c.h264", "-f", "mp4", "-t", "9", "-ss", "1", "d",
        ]);
        let seconds = Duration::from_secs;
        let part = |start, length| Part { start, length, end: None };
        let expected = [
            InputArgs {
                path: "a.mp4".into(),
                part: part(Some(seconds(3)), None),
                ..InputArgs::default()
            },
            InputArgs {
                path: "b".into(),
                format: Some(Container::Mp3),
                part: part(None, Some(seconds(4))),
                earlier: Duration::from_millis(1_500),
                ..InputArgs::default()
            },
            InputArgs { path: "c.h264".into(), later: seconds(2), ..InputArgs::default() },
        ];
        assert_eq!(t.inputs, expected);
        assert_eq!((t.output_format, t.output), (Some(Container::Mp4), "d".into()));
        assert_eq!(t.output_part, part(Some(seconds(1)), Some(seconds(9))));
        for wrong in [
            &["-i", "a", "-vf", "hflip", "-i", "b", "c.mp4"][..],
            &["-i", "a", "-itsoffset", "1", "c.mp4"],
            &["-itsoffset", "1", "-i", "a", "c.mp4"],
            &["-itsoffset", "--1", "-i", "a", "-i", "b", "c.mp4"],
            &["-i", "a", "-i", "b", "b"],
        ] {
            assert!(parse_args(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn options_for_picture_files_go_by_their_side() {
        let t = transcode(&[
            "-framerate", "24", "-start_number", "3", "-loop", "1", "-i", "a%d.png",
            "-start_number", "0", "-frames:v", "9", "-q:v", "5", "-loop", "-1", "b%d.jpg",
        ]);
        assert_eq!(t.inputs[0].frame_rate, Some((24, 1)));
        assert_eq!((t.inputs[0].start_number, t.inputs[0].is_looped), (Some(3), true));
        let expected = PictureOptions {
            output_start: Some(0),
            repeats: Some(-1),
            count: Some(9),
            scale: Some(5),
            ..PictureOptions::default()
        };
        assert_eq!(t.pictures, expected);
        for wrong in [
            &["-i", "a.mp4", "-framerate", "24", "b.jpg"][..],
            &["-loop", "2", "-i", "a.jpg", "b.mp4"],
            &["-i", "a.mp4", "-q:v", "32", "b.jpg"],
            &["-i", "a.mp4", "-frames:v", "0", "b.jpg"],
            &["-i", "a.png", "-lossless", "2", "b.webp"],
        ] {
            assert!(parse_args(wrong).is_err(), "{wrong:?}");
        }
        let webp = transcode(&["-i", "a.png", "-q:v", "80", "-lossless", "1", "b.webp"]).pictures;
        assert_eq!((webp.scale, webp.lossless), (Some(80), Some(true)));
    }

    #[test]
    fn a_compression_level_is_one_of_three_efforts() {
        let of = |level: &str, most| {
            let args = ["-i", "a.png", "-compression_level", level, "b.webp"];
            transcode(&args).pictures.effort(most)
        };
        use deflate::Effort::{Fast, Normal, Slow};
        assert_eq!([of("0", 6), of("1", 6), of("2", 6), of("6", 6)], [Fast, Fast, Normal, Slow]);
        assert_eq!([of("2", 9), of("6", 9), of("8", 9), of("9", 9)], [Fast, Normal, Normal, Slow]);
        assert_eq!(PictureOptions::default().effort(6), Normal);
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
        assert_eq!(t.inputs[0].format, Some(Container::AnnexB));
        assert_eq!(t.output_format, Some(Container::Matroska));
        assert_eq!(t.inputs[0].frame_rate, Some((30, 1)));
        assert_eq!(t.output_frame_rate, Some((15, 1)));
        assert_eq!(t.frame_rate(), Some((15, 1)));
    }

    #[test]
    fn the_output_has_the_frame_rate_given_for_the_input() {
        let t = transcode(&["-r", "30", "-i", "in.h264", "-c:v", "av1", "out.webm"]);
        assert_eq!((t.inputs[0].frame_rate, t.output_frame_rate), (Some((30, 1)), None));
        assert_eq!(t.frame_rate(), Some((30, 1)));
        let detected = transcode(&["-i", "in.h264", "-c:v", "av1", "out.webm"]);
        assert_eq!(detected.frame_rate(), None);
    }

    #[test]
    fn defaults_match_the_documented_ones() {
        let t = transcode(&["-i", "in.h264", "out.mkv"]);
        assert_eq!(t.inputs[0].frame_rate, None);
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
        assert_eq!(bitrate("1.5M", "-b:v").unwrap(), 1_500_000);
        assert_eq!(bitrate("12.2k", "-b:a").unwrap(), 12_200);
        for bad in ["0", "0.0001k", ".", "1.2.3k", "1e3", "inf", "k", ""] {
            assert!(bitrate(bad, "-b:v").is_err(), "{bad}");
        }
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
    fn dash_an_leaves_out_sound_whatever_is_said_of_it() {
        let t = transcode(&["-i", "in.mp4", "-c:v", "av1", "-an", "out.webm"]);
        assert!(t.no_audio);
        assert_eq!(t.audio, None);
        for args in [["-an", "-c:a", "aac"], ["-c:a", "copy", "-an"], ["-an", "-ar", "48000"]] {
            let t = transcode(&[&["-i", "in.mp4"][..], &args, &["out.mkv"]].concat());
            assert!(t.no_audio && t.sound_change().is_none() && t.audio.is_none(), "{args:?}");
            assert!(t.notes[0].contains("`-an` leaves out the sound"), "{:?}", t.notes);
        }
        assert!(transcode(&["-i", "in.mp4", "-an", "-c", "copy", "out.mkv"]).notes.is_empty());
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
        let t = transcode(&["-i", "in.wav", "-dialnorm", "-27", "out.ac3"]);
        assert_eq!((t.dialogue_level, t.sound_change()), (Some(27), Some("-dialnorm")));
        for (flag, bad) in [
            ("-dialnorm", "0"),
            ("-dialnorm", "-32"),
            ("-dialnorm", "27"),
            ("-ar", "0"),
            ("-ar", "44.1k"),
            ("-ac", "0"),
            ("-ac", "-2"),
            ("-ac", "stereo"),
            ("-sample_fmt", "s24"),
            ("-b:a", "0"),
            ("-b:a", "loud"),
            ("-q:a", "10.1"),
            ("-q:a", "-1.1"),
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
            ..Default::default()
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
            ("-profile:v", "4444"),
            ("-pix_fmt", "yuv422p10le"),
            ("-coder", "3"),
            ("-slices", "0"),
        ] {
            let error = usage_error(&["-c:v", "h264", flag, bad, "out.mp4"]);
            assert!(error.contains(flag) && error.contains(bad), "{error}");
        }
    }

    #[test]
    fn what_x264_is_told_our_encoder_is_told_too() {
        let h264 = |args: &[&str]| {
            transcode(&[&["-i", "in.mp4", "-c:v", "libx264"], args, &["out.mp4"]].concat())
        };
        let t = h264(&["-bf", "5", "-refs", "2", "-level", "4.1", "-tune", "film"]).h264;
        assert_eq!((t.b_pictures, t.references, t.level), (Some(5), Some(2), Some(41)));
        assert_eq!(h264(&["-level:v", "4"]).h264.level, Some(40));
        assert_eq!(h264(&["-tune", "zerolatency"]).h264.b_pictures, Some(0));
        assert!(h264(&["-tune", "fastdecode"]).h264.no_cabac);

        let t = h264(&[
            "-x264-params",
            "keyint=50:min-keyint=5:aq-mode=3:bframes=0:ref=9:vbv-maxrate=2000:vbv-bufsize=4000:no-cabac",
        ]);
        let expected = H264Options {
            max_rate: Some(2_000_000),
            buffer: Some(4_000_000),
            keyframe_interval: Some(50),
            scene_distance: Some(5),
            b_pictures: Some(0),
            references: Some(4),
            no_cabac: true,
            ..Default::default()
        };
        assert_eq!(t.h264, expected);
        assert_eq!(t.notes, ["of `-x264-params`, aq-mode changes nothing here"]);

        let hevc = ["-i", "in.mp4", "-c:v", "libx265", "-x265-params", "crf=20:bframes=6:level-idc=5.1", "out.mp4"];
        let t = transcode(&hevc);
        let expected = H264Options {
            quality: Some(20.0),
            b_pictures: Some(6),
            level: Some(51),
            ..Default::default()
        };
        assert_eq!((t.video, t.h264), (CodecSpec::To(Codec::H265), expected));
        assert!(usage_error(&["-c:v", "hevc", "-crf", "52", "out.mp4"]).contains("51"));

        for (flag, bad) in [("-level", "4.15"), ("-level", "9.0"), ("-tune", "speed"), ("-bf", "x")]
        {
            let error = usage_error(&["-c:v", "h264", flag, bad, "out.mp4"]);
            assert!(error.contains(flag) && error.contains(bad), "{error}");
        }
    }

    #[test]
    fn options_that_need_nothing_here_are_let_through() {
        let t = transcode(&[
            "-fflags", "+genpts", "-analyzeduration", "10M", "-i", "in.mp4", "-c:v:0", "copy",
            "-c:a:0", "aac", "-strict", "-2", "-max_muxing_queue_size", "1024", "-bsf:v",
            "h264_mp4toannexb", "-tag:v", "avc1", "-vsync", "vfr", "out.ts",
        ]);
        assert_eq!(t.video, CodecSpec::Copy);
        assert_eq!(t.audio, Some(CodecSpec::To(Codec::Aac)));
        assert!(t.notes.is_empty());
        assert_eq!(t.has_even_pictures, Some(false));
        assert!(transcode(&["-i", "in.mp4", "-tag:v", "divx", "o.mp4"]).notes[0].contains("divx"));
        for args in [&["-bsf:v", "noise"][..], &["-vsync", "often"]] {
            assert!(usage_error(&[args, &["out.ts"]].concat()).contains(args[1]));
        }
    }

    #[test]
    fn an_input_can_be_a_list_or_played_again() {
        let t = transcode(&["-f", "concat", "-safe", "0", "-i", "list.txt", "out.mp4"]);
        assert!(t.inputs[0].is_list && t.inputs[0].format.is_none());
        let t = transcode(&["-stream_loop", "-1", "-i", "a.mp4", "-i", "b.mp3", "-shortest", "o.mp4"]);
        assert_eq!((t.inputs[0].repeats, t.inputs[1].repeats), (-1, 0));
        assert!(usage_error(&["-stream_loop", "2", "out.mp4"]).contains("before the -i"));
    }

    #[test]
    fn what_goes_nowhere_is_decoded_all_the_same() {
        let video = |args: &[&str]| {
            transcode(&[&["-i", "in.mp4"], args, &["-f", "null", "-"]].concat()).video
        };
        assert_eq!(video(&[]), CodecSpec::To(Codec::RawVideo(PixelFormat::Yuv420p)));
        assert_eq!(video(&["-c", "copy"]), CodecSpec::Copy);
        assert_eq!(video(&["-c:v", "h264"]), CodecSpec::To(Codec::H264));
    }

    #[test]
    fn vp8_has_options_of_its_own() {
        let of = |options: &[&str], output: &str| transcode(&[&["-i", "in.mp4"], options, &[output]].concat());
        let given = of(&["-c:v", "libvpx", "-crf", "10", "-b:v", "1M", "-qmin", "4", "-qmax", "50"], "o.webm");
        assert_eq!(given.video, CodecSpec::To(Codec::Vp8));
        assert_eq!((given.h264.quality, given.video_bitrate), (Some(10.0), Some(1_000_000)));
        assert_eq!((given.vp9.finest, given.vp9.coarsest, given.vp9.first()), (Some(4), Some(50), None));
        assert_eq!(of(&["-c:v", "vp8", "-auto-alt-ref", "0"], "o.webm").vp9.hidden, Some(false));
        // As much as with VP9 if nobody says.
        assert_eq!(of(&["-c:v", "vp8", "-maxrate", "1M"], "o.mkv").h264.buffer, Some(6_000_000));
        for bad in [["-qmin", "-2"], ["-qmax", "many"], ["-auto-alt-ref", "yes"]] {
            assert!(parse_args(&["-i", "in.mp4", bad[0], bad[1], "o.webm"]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn vp9_takes_a_quality_and_a_rate_together() {
        let of = |options: &[&str], output: &str| transcode(&[&["-i", "in.mp4"], options, &[output]].concat());
        let both = ["-crf", "30", "-b:v", "1M"];
        let given = of(&both, "o.webm");
        assert_eq!((given.h264.quality, given.video_bitrate), (Some(30.0), Some(1_000_000)));
        of(&["-c:v", "vp9", "-crf", "30", "-b:v", "1M"], "o.mkv");
        for (codec, output) in [("h264", "o.mkv"), ("av1", "o.webm")] {
            let line = ["-i", "in.mp4", "-c:v", codec, "-crf", "30", "-b:v", "1M", output];
            assert!(parse_args(&line).unwrap_err().to_string().contains("one of them"), "{codec}");
        }
        let given = of(&["-row-mt", "1", "-cpu-used", "4", "-profile:v", "0", "-tile-columns", "-1"], "o.webm");
        assert_eq!((given.vp9.speed, given.vp9.tile_columns, given.h264.profile), (Some(4), None, None));
        assert!(given.notes.is_empty(), "{:?}", given.notes);
        for bad in [["-deadline", "soon"], ["-cpu-used", "fast"], ["-tile-columns", "7"], ["-lag-in-frames", "-2"]] {
            assert!(parse_args(&["-i", "in.mp4", bad[0], bad[1], "o.webm"]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn h264_options_that_do_not_go_together_are_refused() {
        for (options, reason) in [
            (&["-c:v", "h264", "-crf", "20", "-b:v", "1M"][..], "one of them"),
            (&["-crf", "20", "-b:v", "1M"], "one of them"),
            (&["-c:v", "h264", "-crf", "20", "-qp", "20"], "one of them"),
            (&["-c:v", "h264", "-maxrate", "1M"], "together"),
            (&["-c:v", "h264", "-bufsize", "1M"], "together"),
            (&["-c:v", "h264", "-qp", "20", "-maxrate", "1M", "-bufsize", "1M"], "-qp"),
        ] {
            let error = usage_error(&[options, &["out.mp4"]].concat());
            assert!(error.contains(reason), "{options:?}: {error}");
        }
        // They say what the pictures are to become, or come too late.
        let of = |options: &[&str]| transcode(&[&["-i", "in.mp4"], options, &["out.mp4"]].concat());
        assert_eq!(of(&["-crf", "20"]).picture_change(), Some("-crf"));
        assert!(of(&["-crf", "20"]).notes.is_empty());
        assert_eq!(of(&["-c", "copy"]).picture_change(), None);
        assert!(of(&["-c", "copy", "-preset", "slow"]).notes[0].contains("copied"));
    }

    #[test]
    fn aac_has_a_bit_rate_or_a_quality() {
        let t = transcode(&["-i", "in.wav", "-b:a", "192k", "out.m4a"]);
        assert_eq!((t.audio_bitrate, t.audio_quality), (Some(192_000), None));
        assert_eq!((t.sound_rate(), t.sound_change()), (Some("-b:a"), Some("-b:a")));
        let t = transcode(&["-i", "in.wav", "-c:a", "aac", "-q:a", "0.5", "out.m4a"]);
        assert_eq!((t.audio_bitrate, t.audio_quality), (None, Some(0.5)));
        assert_eq!(t.sound_rate(), Some("-q:a"));
        let t = transcode(&["-i", "in.wav", "-q:a", "9", "out.mp3"]);
        assert_eq!(t.audio_quality, Some(9.0));
        assert!(usage_error(&["-q:a", "0.5", "-b:a", "64k", "out.m4a"]).contains("one of them"));
    }

    #[test]
    fn copied_sound_stays_as_it_is() {
        for change in [["-ar", "48000"], ["-ac", "1"], ["-sample_fmt", "s16"], ["-b:a", "96k"]] {
            for copy in ["-c", "-c:a"] {
                let t = transcode(&["-i", "in.mp4", copy, "copy", change[0], change[1], "out.mkv"]);
                assert!(t.sound_change().is_none() && t.audio == Some(CodecSpec::Copy));
                assert_eq!(t.notes, [format!("`{}` changes nothing: the sound is copied", change[0])]);
            }
        }
        // Whoever writes a filter expects something of it.
        let error = usage_error(&["-c:a", "copy", "-af", "volume=2", "out.mkv"]);
        assert!(error.contains("-af") && error.contains("copy"), "{error}");
        assert!(usage_error(&["-c:a", "pcm_s16le", "-sample_fmt", "s32", "out.wav"])
            .contains("-sample_fmt"));
    }

    #[test]
    fn dash_vn_leaves_out_pictures_whatever_is_said_of_them() {
        assert!(transcode(&["-i", "in.mp4", "-vn", "out.wav"]).no_video);
        assert!(transcode(&["-i", "in.mp4", "-vn", "-c", "copy", "out.mka"]).no_video);
        assert!(usage_error(&["-vn", "-an", "out.ts"]).contains("-an"));
        for change in [["-c:v", "av1"], ["-vcodec", "copy"], ["-vf", "hflip"], ["-s", "64x48"]] {
            let t = transcode(&["-i", "in.mp4", "-vn", change[0], change[1], "out.mkv"]);
            assert!(t.no_video && t.video == CodecSpec::Copy && t.filters.is_empty(), "{change:?}");
            assert!(!t.is_video_named && t.notes[0].contains(change[0]), "{:?}", t.notes);
        }
    }

    #[test]
    fn subtitles_have_options_like_the_others() {
        let of = |args: &[&str]| transcode(&[&["-i", "in.mkv"], args].concat());
        let srt = Some(subtitles::Spec::To(lite_encoder::subtitle::Format::Srt));
        for flag in ["-c:s", "-scodec", "-codec:s", "-c:s:0"] {
            assert_eq!(of(&[flag, "srt", "out.mkv"]).subtitles, srt);
        }
        assert_eq!(of(&["-c", "copy", "out.mkv"]).subtitles, None);
        assert_eq!(of(&["-c:s", "copy", "out.mkv"]).subtitles, Some(subtitles::Spec::Copy));
        assert!(of(&["-sn", "out.mkv"]).no_subtitles);
        // What is left then are the subtitles.
        assert!(of(&["-vn", "-an", "out.mkv"]).no_video && of(&["-vn", "-an", "out.srt"]).no_audio);
        assert!(usage_error(&["-vn", "-an", "-sn", "out.mkv"]).contains("-an"));
        assert_eq!(of(&["-sn", "-c:s", "srt", "out.mkv"]).subtitles, None);
        assert!(usage_error(&["-c:s", "pgs", "out.mkv"]).contains("mov_text"));
        assert!(parse_args(&["-itsoffset", "2", "-i", "a.srt", "b.srt"]).is_ok());
        assert!(parse_args(&["-itsoffset", "2", "-i", "a.mkv", "b.srt"]).is_err());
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
    fn movflags_choose_between_two_things() {
        assert!(!transcode(&["-i", "in.mp4", "out.mp4"]).fragmented);
        for flag in ["frag_keyframe", "+frag_keyframe"] {
            assert!(transcode(&["-i", "in.mp4", "-movflags", flag, "out.mp4"]).fragmented);
        }
        for (flags, expected) in [
            ("faststart", (true, false)),
            ("+faststart", (true, false)),
            ("+frag_keyframe+faststart", (true, true)),
            ("frag_keyframe+empty_moov+default_base_moof", (false, true)),
            ("+use_metadata_tags", (false, false)),
        ] {
            let t = transcode(&["-i", "in.mp4", "-movflags", flags, "out.mp4"]);
            assert_eq!((t.index_first, t.fragmented), expected, "{flags}");
        }
        for flags in ["fast", "faststart,frag_keyframe"] {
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
        for flag in ["-V", "--version", "-version", "version"] {
            assert_eq!(parse_args(&[flag]).unwrap(), Command::Version);
        }
        assert_eq!(parse_args(&["formats"]).unwrap(), Command::Formats);
        assert!(parse_args(&["formats", "mp4"]).is_err());
    }

    #[test]
    fn every_output_takes_the_options_in_front_of_it() {
        let several = |args: &str| {
            let args: Vec<&str> = args.split(' ').collect();
            match parse_args(&args).unwrap() {
                Command::Several(jobs) => jobs,
                other => panic!("expected several, got {other:?}"),
            }
        };
        let jobs = several("-ss 1 -i a.mkv -i b.wav -t 2 -y -an c.mp4 -vn -c:a mp3 d.mp3 e.mp4 -ac 1");
        assert_eq!(jobs.len(), 3);
        for job in &jobs {
            assert_eq!(job.inputs.len(), 2);
            assert_eq!(job.inputs[0].part.start, Some(Duration::from_secs(1)));
            assert!(job.overwrite);
        }
        let names: Vec<_> = jobs.iter().map(|job| job.output.to_str().unwrap()).collect();
        assert_eq!(names, ["c.mp4", "d.mp3", "e.mp4"]);
        let has = |job: &TranscodeArgs| (job.no_audio, job.no_video, job.channels);
        assert_eq!(has(&jobs[0]), (true, false, None));
        assert_eq!(has(&jobs[1]), (false, true, None));
        // What stands behind the last one is for that.
        assert_eq!(has(&jobs[2]), (false, false, Some(1)));
        assert_ne!(jobs[0].output_part, jobs[2].output_part);
        // Only one of them says how far it is.
        assert_eq!([&jobs[0], &jobs[1], &jobs[2]].map(|job| job.stats), [None, Some(false), Some(false)]);

        // A value that looks like an option of its own is still a value.
        let jobs = several("-i a.mkv -metadata title=-y b.mp4 -o c.mp4");
        assert!(jobs.iter().all(|job| !job.overwrite));
        assert_eq!(jobs[1].about, AboutArgs::default());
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
        assert!(parse_args(&["-i", "a.h264", "b.mkv", "-i", "b.h264", "c.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.h264", "-i", "b.mkv"]).is_err(), "two inputs, no output");
        assert!(parse_args(&["-i", "a.mkv", "a.mkv"]).is_err(), "in == out");
        assert!(parse_args(&["-i", "a.h264", "-c", "mp3", "b.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.h264", "-f", "nut", "b.mkv"]).is_err());
        assert!(parse_args(&["-i", "a.h264", "-r", "0", "b.mkv"]).is_err());
    }

    #[test]
    fn codec_and_format_names_accept_the_usual_aliases() {
        assert_eq!(codec_spec("COPY").unwrap(), CodecSpec::Copy);
        assert_eq!(codec_spec("avc1").unwrap(), CodecSpec::To(Codec::H264));
        assert_eq!(container("mkv").unwrap(), Container::Matroska);
    }
}
