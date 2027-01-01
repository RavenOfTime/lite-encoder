//! `liteenc` with subtitles: which it keeps, what they become, and that they stay together
//! with the pictures.
//!
//! The fixtures are described in `tests/fixtures/README.md`. The film has twelve pictures,
//! five a second, and every fifth is a key picture.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::TrackId;
use lite_encoder::mux::MkvMuxer;
use lite_encoder::subtitle::{Cue, Format, SubtitleTrack};

const MKV: &[u8] = include_bytes!("fixtures/subtitles.mkv");
const MP4: &[u8] = include_bytes!("fixtures/subtitles.mp4");
const WEBM: &[u8] = include_bytes!("fixtures/subtitles.webm");

const SRT: &str = "1\n00:00:00,500 --> 00:00:01,000\n<i>one</i>\n\n\
                   2\n00:00:01,400 --> 00:00:02,000\ntwo\n\n";
const VTT: &str = "WEBVTT\n\n00:00.100 --> 00:00.300\nthree\n";

/// The times of [`SRT`] in milliseconds.
const TIMES: [(u128, u128); 2] = [(500, 1000), (1400, 2000)];
/// And those of the three tracks in [`MKV`].
const GERMAN: [(u128, u128); 3] = [(300, 900), (1000, 1700), (1500, 2200)];
const ENGLISH: [(u128, u128); 2] = [(400, 1100), (1200, 2000)];
const FRENCH: [(u128, u128); 2] = [(200, 800), (1000, 1900)];

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Subtitles in an output.
#[derive(Debug)]
struct Made {
    format: Format,
    times: Vec<(u128, u128)>,
    text: String,
    language: Option<String>,
    flags: (bool, bool),
}

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-subs-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let folder = Folder(path);
        folder.write("in.mkv", MKV);
        folder.write("in.mp4", MP4);
        folder.write("in.webm", WEBM);
        folder.write("a.srt", SRT.as_bytes());
        folder.write("b.vtt", VTT.as_bytes());
        folder.write("pgs.mkv", &pictures());
        folder
    }

    fn write(&self, name: &str, data: &[u8]) {
        std::fs::write(self.0.join(name), data).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap()
    }

    fn text(&self, name: &str) -> String {
        String::from_utf8(self.read(name)).unwrap()
    }

    fn command(&self, args: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        command.current_dir(&self.0).args(args.split_whitespace());
        command
    }

    /// The exit code, the output and the message of `liteenc`, run in the folder.
    fn run(&self, args: &str) -> (i32, String, String) {
        let run = self.command(args).output().expect("run liteenc");
        let text = |bytes: Vec<u8>| String::from_utf8_lossy(&bytes).into_owned();
        (run.status.code().expect("exit code"), text(run.stdout), text(run.stderr))
    }

    /// What it says when it works.
    fn says(&self, args: &str) -> String {
        let (code, _, message) = self.run(&format!("-y {args}"));
        assert_eq!(code, 0, "{args}: {message}");
        message
    }

    /// The subtitles in the output of a run that works.
    fn made(&self, args: &str) -> Vec<Made> {
        self.says(args);
        let mut demuxer = open(&self.read(args.split_whitespace().last().unwrap()));
        demuxer.subtitles().unwrap().iter().map(made).collect()
    }

    fn times(&self, args: &str) -> Vec<Vec<(u128, u128)>> {
        self.made(args).into_iter().map(|made| made.times).collect()
    }
}

fn open(file: &[u8]) -> Box<dyn Demuxer> {
    match file.get(4..8) == Some(b"ftyp") {
        true => Box::new(Mp4Demuxer::new(file).unwrap()),
        false => Box::new(MkvDemuxer::new(file).unwrap()),
    }
}

fn made(track: &SubtitleTrack) -> Made {
    let ends = track.ends();
    let times = track.cues.iter().zip(ends).map(|(c, end)| (c.start.as_millis(), end.as_millis()));
    let text: Vec<String> = track.texts().iter().map(|text| text.plain()).collect();
    Made {
        format: track.format.clone(),
        times: times.collect(),
        text: text.join("|"),
        language: track.info.language.clone(),
        flags: (track.info.is_default, track.info.is_forced),
    }
}

/// When the pictures of a file are shown, in milliseconds.
fn shown(file: &[u8]) -> Vec<u128> {
    let mut demuxer = open(file);
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap());
    packets.map(|packet| packet.pts.as_millis()).collect()
}

/// All that the packets of a file say.
fn told(file: &[u8]) -> Vec<String> {
    let mut demuxer = open(file);
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).map(|packet| format!("{packet:?}")).collect()
}

/// The pictures of the film, three seconds later.
fn late() -> Vec<u8> {
    let mut film = MkvDemuxer::new(MKV).unwrap();
    let mut file = Vec::new();
    let mut muxer = MkvMuxer::new(&mut file, film.tracks().to_vec()).unwrap();
    while let Some(mut packet) = film.read_packet().unwrap() {
        packet.pts += std::time::Duration::from_secs(3);
        muxer.write_packet(&packet).unwrap();
    }
    muxer.finalize().unwrap();
    file
}

/// The film with subtitles that are pictures, as on a disc.
fn pictures() -> Vec<u8> {
    let mut film = MkvDemuxer::new(MKV).unwrap();
    let mut file = Vec::new();
    let mut muxer = MkvMuxer::new(&mut file, film.tracks().to_vec()).unwrap();
    let cue = Cue { start: std::time::Duration::from_millis(500), duration: None, data: "PG".into() };
    let mut track = film.read_subtitles(2).unwrap();
    (track.format, track.cues) = (Format::Other("S_HDMV/PGS".into()), vec![cue]);
    muxer.add_subtitles(track).unwrap();
    while let Some(packet) = film.read_packet().unwrap() {
        muxer.write_packet(&packet).unwrap();
    }
    muxer.finalize().unwrap();
    file
}

#[test]
fn a_copy_keeps_them_with_their_names_and_flags() {
    let folder = Folder::new("copy");
    for (args, formats) in [
        ("-i in.mkv -map 0 -c copy out.mkv", ["subrip", "ass", "webvtt"]),
        ("-i in.mkv -map 0 -c copy out.mp4", ["mov_text"; 3]),
        ("-i in.mkv -map 0 -c:s webvtt out.mkv", ["webvtt"; 3]),
        ("-i in.mkv -map 0 -c copy -c:s srt out.mkv", ["subrip"; 3]),
    ] {
        let all = folder.made(args);
        let names: Vec<_> = all.iter().map(|made| made.format.name()).collect();
        assert_eq!(names, formats, "{args}");
        assert_eq!(all[0].language.as_deref(), Some("ger"));
        assert_eq!((all[0].flags, all[1].flags), ((false, true), (true, false)), "{args}");
        assert_eq!((&all[1].times[..], &all[2].times[..]), (&ENGLISH[..], &FRENCH[..]), "{args}");
        assert_eq!(all[1].text, "A sign\nwith two lines|later, in italics");
        let name = args.split_whitespace().last().unwrap();
        let without = format!("none-{name}");
        folder.says(&args.replace(name, &format!("-sn {without}")).replace("-c:s webvtt", "").replace("-c:s srt", ""));
        assert_eq!(told(&folder.read(name)), told(&folder.read(&without)), "{args}");
        assert!(open(&folder.read(&without)).subtitle_tracks().is_empty());
    }
    // Without a map it is the first, as in ffmpeg.
    let one = folder.made("-i in.mkv -c copy out.mkv");
    assert_eq!((one.len(), one[0].language.as_deref()), (1, Some("ger")));
    // Back out of the MP4.
    let back = folder.made("-i in.mp4 -map 0 -c copy out.mkv");
    assert_eq!((back[0].format.name(), back.len()), ("subrip", 2));
    assert_eq!(back[1].times, ENGLISH);
}

#[test]
fn a_subtitle_file_goes_beside_a_film() {
    let folder = Folder::new("beside");
    let all = folder.made(
        "-i in.webm -i a.srt -i b.vtt -metadata:s:s:1 language=eng -disposition:s:2 forced out.webm",
    );
    assert_eq!(all.len(), 3);
    assert!(all.iter().all(|made| made.format == Format::WebVtt));
    assert_eq!((all[1].times.as_slice(), &all[1].text[..]), (&TIMES[..], "one|two"));
    assert_eq!((all[1].language.as_deref(), all[2].flags), (Some("eng"), (false, true)));
    // The film is the same as on its own.
    folder.says("-i in.webm -sn alone.webm");
    assert_eq!(told(&folder.read("out.webm")), told(&folder.read("alone.webm")));

    // With numbers as on the command line, whichever comes first.
    let args = "-i a.srt -i in.mkv -map 1:s:2 -map 0 -map 1:v -map_metadata 1 out.mkv";
    assert_eq!(folder.times(args), [&FRENCH[..], &TIMES]);
    let args = "-i a.srt -i in.mkv -i b.vtt -map 0:s -map 2:0 -map 1:0 -c:v copy out.mp4";
    assert_eq!(folder.times(args), [&TIMES[..], &[(100, 300)]]);
    let args = "-i b.vtt -i in.mkv -i a.srt -map 0 -map 1 -map 2 -map -1:s out.mkv";
    assert_eq!(folder.times(args), [&[(100, 300)][..], &TIMES]);
    // Of several films it is the first one, and every file of subtitles.
    let args = "-i in.mkv -i in.mp4 -i a.srt out.mkv";
    assert_eq!(folder.times(args), [&GERMAN[..], &TIMES]);
    assert!(folder.says(args).contains("taking the subtitles of stream 0:1"));
}

#[test]
fn subtitles_are_files_of_their_own() {
    let folder = Folder::new("files");
    folder.says("-i in.mkv out.srt");
    let german = folder.text("out.srt");
    assert!(german.starts_with("1\n00:00:00,300 --> 00:00:00,900\n{\\an8}<i>One</i> & two\n\n2\n"));
    folder.says("-i in.mkv -map 0:s:0 -c:s copy same.srt");
    assert_eq!(folder.text("same.srt"), german);
    folder.says("-i in.mkv -map 0:s:1 out.ass");
    assert!(folder.text("out.ass").contains("Dialogue: 1,0:00:00.40,0:00:01.10,Sign,,0,0,0,,A sign\\N"));
    folder.says("-i a.srt out.vtt");
    let vtt = "WEBVTT\n\n00:00:00.500 --> 00:00:01.000\n<i>one</i>\n\n00:00:01.400 --> 00:00:02.000\ntwo\n\n";
    assert_eq!(folder.text("out.vtt").trim_end(), vtt.trim_end());
    folder.says("-i out.vtt back.srt");
    assert_eq!(folder.text("back.srt"), SRT);
    // The format is known by what is in it.
    folder.write("wrong.vtt", SRT.as_bytes());
    folder.says("-i wrong.vtt right.srt");
    assert_eq!(folder.text("right.srt"), SRT);
    // To and from a pipe.
    let (code, text, _) = folder.run("-i a.srt -f srt -");
    assert_eq!((code, &text[..]), (0, SRT));
    let mut child = folder.command("-y -f srt -i - piped.srt").stdin(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(SRT.as_bytes()).unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(folder.text("piped.srt"), SRT);

    // Containers can have them without a film.
    for args in ["-i a.srt -i b.vtt out.mkv", "-i a.srt -i b.vtt out.mp4", "-i a.srt -i b.vtt out.webm"] {
        assert_eq!(folder.times(args), [&TIMES[..], &[(100, 300)]], "{args}");
    }
    let only = folder.made("-i in.mkv -map 0:s -metadata:s:s:1 title=Signs only.mks");
    assert_eq!((only.len(), &only[0].times[..]), (3, &GERMAN[..]));
    assert_eq!((only[0].language.as_deref(), only[1].flags), (Some("ger"), (true, false)));
    assert_eq!(folder.times("-i only.mks -map 0:s:1 out.mp4"), [ENGLISH]);
}

#[test]
fn a_container_with_nothing_else_is_an_input_too() {
    let folder = Folder::new("alone");
    for name in ["mkv", "webm", "mp4"] {
        folder.says(&format!("-i a.srt alone.{name}"));
        for other in ["mkv", "webm", "mp4"] {
            let made = folder.made(&format!("-i alone.{name} out.{other}"));
            assert_eq!(made.len(), 1, "{name} {other}");
            assert_eq!(made[0].times, TIMES, "{name} {other}");
        }
        folder.says(&format!("-i alone.{name} out.srt"));
        assert_eq!(folder.text("out.srt"), SRT, "{name}");
        // Beside a film they are like a text file.
        assert_eq!(folder.times(&format!("-i in.mkv -i alone.{name} -map 0:v -map 1 -c:v copy both.mkv")), [TIMES]);
    }
}

#[test]
fn cuts_and_offsets_move_them_with_the_pictures() {
    let folder = Folder::new("cuts");
    // The pictures start at the key picture at 1 s, whatever was asked for.
    let args = "-ss 1 -i in.mkv -map 0:v -map 0:s:0 -c copy out.mkv";
    assert_eq!(folder.times(args), [[(0, 700), (500, 1200)]]);
    assert_eq!(shown(&folder.read("out.mkv")), [0, 200, 400, 600, 800, 1000, 1200]);
    let args = "-i in.mkv -map 0:v -map 0:s:0 -c copy -ss 1.2 -t 0.4 out.mkv";
    assert_eq!(folder.times(args), [[(0, 600), (500, 600)]]);
    // An MP4 can hide what is before.
    let args = "-i in.mkv -map 0:v -map 0:s:1 -c copy -ss 1.4 out.mp4";
    let hidden = open(&{ folder.says(args); folder.read("out.mp4") }).audible(TrackId(1)).from.as_millis();
    assert_eq!(folder.times(args), [[(hidden, hidden + 600)]]);
    let args = "-ss 1.4 -i in.mkv -t 0.4 -map 0:v -map 0:s:1 -c:v h264 out.mkv";
    assert_eq!(folder.times(args), [[(0, 400)]]);
    let args = "-i in.mkv -map 0:v -map 0:s:2 -frames:v 5 -c copy out.mkv";
    assert_eq!(folder.times(args), [[(200, 800)]]);

    // A file of subtitles starts with the film, wherever that starts.
    assert_eq!(folder.times("-ss 1 -i in.mkv -i a.srt -map 0:v -map 1 out.mkv"), [TIMES]);
    assert_eq!(folder.times("-ss 1 -i in.mkv -ss 1 -i a.srt -map 0:v -map 1 out.mkv"), [[(400, 1000)]]);
    let args = "-i in.mkv -itsoffset 0.1 -i a.srt -map 0:v -map 1 out.mkv";
    assert_eq!(folder.times(args), [[(600, 1100), (1500, 2100)]]);
    let args = "-i in.mkv -itsoffset -0.6 -i a.srt -map 0:v -map 1 out.mkv";
    assert_eq!(folder.times(args), [[(0, 400), (800, 1400)]]);
    let args = "-itsoffset 0.1 -i in.mkv -i a.srt -map 0:v -map 1 out.mkv";
    assert_eq!(folder.times(args), [[(400, 900), (1300, 1900)]]);

    // A film can start late, and then so does the file of subtitles.
    folder.write("late.mkv", &late());
    folder.says("-i late.mkv -i a.srt -map 0:v -map 1 -c:v copy out.mkv");
    let film = shown(&folder.read("out.mkv"))[0];
    let times = folder.times("-i late.mkv -i a.srt -map 0:v -map 1 -c:v copy out.mkv");
    assert_eq!(times, [TIMES.map(|(start, end)| (film + start, film + end))]);

    // When the size ends the output, what would come later is not in it.
    let args = "-i in.mkv -map 0:v -map 0:s:0 -c copy -fs 1500 out.mkv";
    assert_eq!(folder.times(args), [GERMAN[..2].to_vec()]);
    assert_eq!(shown(&folder.read("out.mkv")).last(), Some(&1400));

    // On their own.
    folder.says("-itsoffset 1 -i a.srt -t 2.6 out.srt");
    assert_eq!(folder.text("out.srt"), "1\n00:00:01,500 --> 00:00:02,000\n<i>one</i>\n\n\
                                        2\n00:00:02,400 --> 00:00:02,600\ntwo\n\n");
    folder.says("-sseof -0.4 -i a.srt out.srt");
    assert_eq!(folder.text("out.srt"), "1\n00:00:00,000 --> 00:00:00,400\ntwo\n\n");
    folder.says("-ss 1 -i in.mkv -map 0:s:1 out.srt");
    assert!(folder.text("out.srt").contains("2\n00:00:00,200 --> 00:00:01,000\nlater"));
}

#[test]
fn a_film_that_is_played_again_shows_them_again() {
    let folder = Folder::new("again");
    let length = 2400;
    let twice = |times: &[(u128, u128)]| {
        let later = times.iter().map(|(start, end)| (start + length, end + length));
        times.iter().copied().chain(later).collect::<Vec<_>>()
    };
    let args = "-stream_loop 1 -i in.mkv -map 0:v -map 0:s:1 -c copy out.mkv";
    assert_eq!(folder.times(args), [twice(&ENGLISH)]);
    // Files that have them in another way go behind each other too.
    folder.write("list.txt", b"file in.mkv\nfile in.mp4\n");
    let made = folder.made("-f concat -i list.txt -map 0:v -map 0:s:1 -c copy out.mkv");
    assert_eq!((&made[0].times, made[0].format.name()), (&twice(&ENGLISH), "ass"));
    assert_eq!(made[0].text, ["A sign\nwith two lines|later, in italics"; 2].join("|"));
    assert!(folder.run("-stream_loop 1 -i a.srt out.vtt").2.contains("-stream_loop"));
}

#[test]
fn what_an_output_cannot_hold_is_said() {
    let folder = Folder::new("cannot");
    // The pictures and the sound are worth having without them.
    for (args, reason) in [
        ("-i pgs.mkv out.mp4", "they are pictures, which can't be turned into mov_text"),
        ("-i pgs.mkv -c:s srt out.mkv", "they are pictures, which can't be turned into subrip"),
        ("-i in.mkv -map 0:v -map 0:s:0 out.ts", "stream 0:1 (subrip): this build has no"),
        ("-i in.mkv -movflags frag_keyframe out.mp4", "fragmented"),
    ] {
        let message = folder.says(args);
        assert!(message.contains("leaving out") && message.contains(reason), "{args}: {message}");
        assert!(!folder.read(args.split_whitespace().last().unwrap()).is_empty());
    }
    assert_eq!(folder.made("-i pgs.mkv -c copy out.mkv")[0].format.name(), "hdmv_pgs_subtitle");
    for (args, code, reason) in [
        ("-i in.mkv -c:s copy no.mp4", 3, "mp4 files have no subrip subtitles"),
        ("-i in.mkv -c:s ass no.webm", 3, "cannot write ass subtitles into webm"),
        ("-i a.srt -c:s ass no.srt", 3, "cannot write ass"),
        ("-i pgs.mkv no.srt", 3, "stream 0:1 (hdmv_pgs_subtitle): they are pictures"),
        ("-i a.srt no.mp3", 3, "nothing to write into a file in mp3 format"),
        ("-i in.mkv -sn no.srt", 3, "no subtitles to write"),
        ("-i in.mkv -map 0 no.srt", 3, "only holds subtitles"),
        ("-i in.mkv -map 0:s:3 no.mkv", 2, "1 video, 0 audio, 3 subtitle and 0 other"),
        ("-i in.mkv -i a.srt -map_metadata 1 no.mkv", 2, "input 1 has nothing but subtitles"),
        ("-i in.mkv -filter_complex [0:v][0:s]overlay no.mkv", 3, "the filter `subtitles=in.mkv` draws text"),
        ("-i a.srt a.srt", 2, "same file"),
        ("-i in.mkv in.mp4", 4, "already exists"),
    ] {
        let (is, _, message) = folder.run(args);
        assert_eq!(is, code, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
        let name = args.split_whitespace().last().unwrap();
        assert!(!name.starts_with("no.") || !folder.0.join(name).exists(), "{args}");
    }
}

#[test]
fn probe_lists_them() {
    let folder = Folder::new("probe");
    let (code, text, _) = folder.run("probe in.mkv");
    assert_eq!(code, 0);
    for line in [
        "streams: 4,",
        "Stream #0:1 (track 2): Subtitle: subrip, 3 cues, ger, \"Deutsch\", forced\n",
        "Stream #0:2 (track 3): Subtitle: ass, 2 cues, eng, default\n",
        "Stream #0:3 (track 4): Subtitle: webvtt, 2 cues\n",
    ] {
        assert!(text.contains(line), "{text}");
    }
    assert!(folder.run("probe in.mp4").1.contains("Subtitle: mov_text, 3 cues, ger"));
    let text = folder.run("probe a.srt").1;
    assert!(text.contains("Input #0, srt,") && text.contains("00:00:02.000, streams: 1"), "{text}");
    assert!(folder.run("formats").1.contains("srt        write      subrip\n"));
}
