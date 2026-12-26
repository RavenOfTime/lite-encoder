//! What `liteenc` keeps of titles, names, chapters and covers, and the options
//! that change them.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::demux::{
    Demuxer, FlacDemuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer, OggDemuxer, TsDemuxer,
    WavDemuxer,
};
use lite_encoder::media::Metadata;

const FLAC: &[u8] = include_bytes!("fixtures/metadata.flac");
const MP3: &[u8] = include_bytes!("fixtures/metadata.mp3");
const MKV: &[u8] = include_bytes!("fixtures/metadata.mkv");
const MP4: &[u8] = include_bytes!("fixtures/metadata.mp4");
const TS: &[u8] = include_bytes!("fixtures/metadata.ts");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-meta-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let files =
            [("in.flac", FLAC), ("in.mp3", MP3), ("in.mkv", MKV), ("in.mp4", MP4), ("in.ts", TS)];
        for (name, data) in files {
            std::fs::write(path.join(name), data).unwrap();
        }
        Folder(path)
    }

    /// The exit code and the message of `liteenc`, run in the folder.
    fn run(&self, args: &str) -> (i32, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split_whitespace())
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        (run.status.code().expect("exit code"), message)
    }

    /// What the output says about itself.
    fn made(&self, args: &str) -> Metadata {
        let (code, message) = self.run(&format!("-y {args}"));
        assert_eq!(code, 0, "{args}: {message}");
        let name = args.split_whitespace().last().unwrap();
        let data = std::fs::read(self.0.join(name)).unwrap();
        let mut demuxer: Box<dyn Demuxer> = match name.rsplit('.').next().unwrap() {
            "flac" => Box::new(FlacDemuxer::new(&data).unwrap()),
            "ogg" | "opus" => Box::new(OggDemuxer::new(&data).unwrap()),
            "wav" => Box::new(WavDemuxer::new(&data).unwrap()),
            "mp3" => Box::new(MpegAudioDemuxer::new(&data).unwrap()),
            "mkv" | "webm" => Box::new(MkvDemuxer::new(&data).unwrap()),
            "ts" => Box::new(TsDemuxer::new(&data).unwrap()),
            _ => Box::new(Mp4Demuxer::new(&data).unwrap()),
        };
        demuxer.metadata().unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn times(about: &Metadata) -> Vec<(u128, u128, &str)> {
    let chapters = about.chapters.iter();
    chapters.map(|c| (c.start.as_millis(), c.end.as_millis(), c.title.as_str())).collect()
}

#[test]
fn a_song_keeps_its_names_and_its_cover() {
    let folder = Folder::new("song");
    for args in [
        "-i in.flac out.flac",
        "-i in.flac out.ogg",
        "-i in.flac out.opus",
        "-i in.flac out.wav",
        "-i in.flac out.m4a",
        "-i in.flac -movflags frag_keyframe out.mp4",
        "-i in.mp3 -c copy out.mp3",
        "-i in.mp3 -c copy out.m4a",
        "-i in.mp3 out.wav",
    ] {
        let about = folder.made(args);
        assert_eq!(about.tags.get("title"), Some("Größe – 大きい"), "{args}");
        assert_eq!(about.tags.get("album_artist"), Some("Everybody"), "{args}");
        assert_eq!(about.tags.get("track"), Some("3/9"), "{args}");
        assert_eq!(about.tags.get("lyrics"), Some("La la"), "{args}");
        assert_eq!(about.tags.get("MY_OWN"), Some("Kept"), "{args}");
        assert_eq!(about.tags.get("encoder"), None, "{args}");
        assert_eq!(about.covers.len(), 1, "{args}");
        assert_eq!(about.covers[0].dimensions(), (8, 8, 24), "{args}");
        let titles: Vec<&str> = about.chapters.iter().map(|chapter| &*chapter.title).collect();
        assert_eq!(titles, ["Start", "Rest"], "{args}");
        // The loudness is that of the sound it was measured on.
        let is_kept = !args.ends_with(".opus") && !args.ends_with(".wav");
        let gain = about.tags.get("replaygain_track_gain");
        assert_eq!(gain, is_kept.then_some("-6.5 dB"), "{args}");
    }
}

#[test]
fn the_options_change_what_is_kept() {
    let folder = Folder::new("options");
    let about = folder.made(
        "-i in.flac -metadata title=New -metadata comment= -metadata:g GENRE=Rock -metadata \
         mood=a=b -metadata:c:1 title=End out.flac",
    );
    assert_eq!(about.tags.get("title"), Some("New"));
    assert_eq!(about.tags.get("comment"), None);
    assert_eq!(about.tags.values("genre").collect::<Vec<_>>(), ["Rock"]);
    assert_eq!(about.tags.get("mood"), Some("a=b"));
    assert_eq!(about.tags.get("album"), Some("Album"));
    assert_eq!(times(&about), [(0, 100, "Start"), (100, 250, "End")]);

    let about = folder.made("-i in.flac -map_metadata -1 -metadata title=Only out.flac");
    assert_eq!(about.tags.iter().collect::<Vec<_>>(), [("title", "Only")]);
    assert_eq!(times(&about), [(0, 100, ""), (100, 250, "")]);
    assert_eq!(about.covers.len(), 1);

    let about = folder.made("-i in.flac -map_chapters -1 -vn out.flac");
    assert!(about.chapters.is_empty() && about.covers.is_empty());
    assert_eq!(about.tags.get("title"), Some("Größe – 大きい"));
    assert_eq!(folder.made("-i in.flac -map 0:a out.flac").covers, []);
    assert_eq!(folder.made("-i in.flac -map 0 out.flac").covers.len(), 1);

    // Tags of the first input, but of another if somebody says so.
    std::fs::write(folder.0.join("other.flac"), include_bytes!("fixtures/flac-s16-mono8k-bs256.flac")).unwrap();
    let two = "-i other.flac -i in.flac -map 0:a";
    assert_eq!(folder.made(&format!("{two} out.flac")).tags.get("title"), None);
    let about = folder.made(&format!("{two} -map_metadata 1 out.flac"));
    assert_eq!(about.tags.get("title"), Some("Größe – 大きい"));

    for (args, reason) in [
        ("-metadata title", "title=Something"),
        ("-metadata =x", "title=Something"),
        ("-metadata:x title=a", "`:x` is not known"),
        ("-metadata:s:a:0 language=English", "not the code of a language"),
        ("-map_metadata x", "number of an input"),
        ("-map_metadata 3", "the last input is input 0"),
        ("-map_metadata:s:a:0 0:g", "whole file"),
        ("-map_chapters 1", "the last input is input 0"),
        ("-disposition:a:0 loud", "there is no `loud`"),
    ] {
        let (code, message) = folder.run(&format!("-y -i in.flac {args} out.flac"));
        assert_eq!(code, 2, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
    }
    let (code, message) = folder.run("-y -metadata title=x -i in.flac out.flac");
    assert_eq!((code, message.contains("goes after -i")), (2, true), "{message}");
}

#[test]
fn chapters_move_with_a_cut() {
    let folder = Folder::new("cut");
    for (args, chapters) in [
        ("-ss 0.05 -i in.flac", &[(0, 50, "Start"), (50, 200, "Rest")][..]),
        ("-i in.flac -ss 0.05 -t 0.1", &[(0, 50, "Start"), (50, 100, "Rest")]),
        ("-i in.flac -ss 0.1", &[(0, 150, "Rest")]),
        ("-i in.flac -t 0.1", &[(0, 100, "Start")]),
    ] {
        let about = folder.made(&format!("{args} -c:a flac out.flac"));
        assert_eq!(times(&about), chapters, "{args}");
    }
    // A copy starts with the whole packet, and the chapters are where they were
    // in it.
    let about = folder.made("-ss 0.05 -i in.flac -c copy out.flac");
    assert_eq!(times(&about), [(50, 100, "Start"), (100, 250, "Rest")]);
}

#[test]
fn a_cover_without_a_place_is_worth_a_line() {
    let folder = Folder::new("cover");
    let (code, message) = folder.run("-y -i in.flac out.aac");
    assert_eq!((code, message.matches("cover").count()), (0, 1), "{message}");
}

/// Each track as `ger Bild`, with what else is said of it.
fn tracks(about: &Metadata) -> Vec<String> {
    let mut all = Vec::new();
    for track in &about.tracks {
        let mut words = vec![track.language.as_deref().unwrap_or("-")];
        words.extend(track.title.as_deref());
        let flags = [
            (track.is_default, "default"),
            (track.is_forced, "forced"),
            (track.is_commentary, "comment"),
        ];
        words.extend(flags.iter().filter(|(is_set, _)| *is_set).map(|(_, word)| *word));
        all.push(words.join(" "));
    }
    all
}

#[test]
fn a_film_keeps_its_names_languages_and_chapters() {
    let folder = Folder::new("film");
    for args in [
        "-i in.mkv -c copy out.mkv",
        "-i in.mkv -c copy out.mp4",
        "-i in.mkv -c copy -movflags frag_keyframe out.mp4",
        "-i in.mp4 -c copy out.mkv",
        "-i in.mp4 -c copy out.mp4",
        "-i in.mkv -c:v h264 -c:a aac out.mp4",
        "-i in.mp4 -c:v h264 -c:a opus out.mkv",
        // Its times may start anywhere.
        "-i in.ts -i in.mkv -map 1 -map_metadata 1 -c copy out.mkv",
    ] {
        let about = folder.made(args);
        assert_eq!(about.tags.get("title"), Some("Der Film"), "{args}");
        assert_eq!(about.tags.get("artist"), Some("One"), "{args}");
        // That of the copy is another, unless somebody wants it to be the same.
        let time = args.contains("map_metadata").then_some("2024-05-06T07:08:09.000000Z");
        assert_eq!(about.tags.get("creation_time"), time, "{args}");
        let named = tracks(&about);
        assert!(named[0].starts_with("ger Bild"), "{args}: {named:?}");
        assert_eq!(named[1..3], ["eng English", "fre Réalisateur default forced comment"], "{args}");
        let titles: Vec<&str> = about.chapters.iter().map(|chapter| &*chapter.title).collect();
        assert_eq!(titles, ["Anfang", "Rest – 残り"], "{args}");
        // ffmpeg can't put a cover next to a film in MP4 as easily as in Matroska.
        assert_eq!(about.covers.len(), usize::from(args.contains("in.mkv")), "{args}");
    }
    assert_eq!(tracks(&folder.made("-i in.mkv -c copy out.ts")), ["-", "eng", "fre"]);
    assert_eq!(tracks(&folder.made("-i in.ts -c copy out.mkv")), ["-", "eng default", "fre"]);
}

#[test]
fn names_go_with_the_tracks_that_are_chosen() {
    let folder = Folder::new("chosen");
    let about = folder.made("-i in.mkv -map 0:a:1 -map 0:v -c copy out.mkv");
    assert_eq!(tracks(&about), ["fre Réalisateur default forced comment", "ger Bild"]);
    let about = folder.made(
        "-i in.mkv -c copy -metadata:s:a:0 language=pt-BR -metadata:s:1 title= -metadata:s:v \
         title=Film -disposition:a:0 default+forced -disposition:a:1 0 out.mkv",
    );
    let named = ["ger Film", "pt-BR default forced", "fre Réalisateur"];
    assert_eq!(tracks(&about), named);
    // MP4 has no other place to say so either.
    assert_eq!(tracks(&folder.made("-i out.mkv -c copy out.mp4"))[1..3], named[1..]);

    let about = folder.made("-i in.mkv -map_metadata -1 -c copy out.mkv");
    assert_eq!(tracks(&about), ["-", "-", "- default forced comment"]);
    assert_eq!((about.tags.len(), about.chapters.len()), (0, 2));

    // Chapters come from the first input that has some, and tags from the first.
    let two = "-i in.ts -i in.mkv -map 0:v -map 1:a:0 -c copy";
    let about = folder.made(&format!("{two} out.mkv"));
    assert_eq!((about.tags.get("title"), about.chapters.len()), (None, 2));
    assert_eq!(tracks(&about)[1], "eng English");
    let about = folder.made(&format!("{two} -map_chapters 0 out.mkv"));
    assert_eq!(about.chapters, []);
}

#[test]
fn chapters_of_a_film_move_with_a_cut() {
    let folder = Folder::new("film-cut");
    for container in ["mkv", "mp4"] {
        for (args, starts) in [("-ss 0.1 -t 0.3", &[0, 100][..]), ("-ss 0.2", &[0]), ("-t 0.2", &[0])] {
            let args = format!("-i in.mkv {args} -c:v h264 -c:a aac out.{container}");
            let about = folder.made(&args);
            let found: Vec<u128> = times(&about).iter().map(|(start, ..)| *start).collect();
            // Sound that starts before 0 makes everything else later in Matroska.
            let shift = found[0];
            assert!(shift < 150, "{args}: {found:?}");
            assert_eq!(found.iter().map(|start| start - shift).collect::<Vec<_>>(), starts, "{args}");
        }
    }
}

#[test]
fn probe_says_what_a_file_says() {
    let folder = Folder::new("probe");
    let probe = |name: &str| {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&folder.0)
            .args(["probe", name])
            .output()
            .expect("run liteenc");
        String::from_utf8(run.stdout).unwrap() + &String::from_utf8(run.stderr).unwrap()
    };
    let film = probe("in.mkv");
    for line in [
        "    title: Der Film\n",
        "    2: 00:00:00.200 to 00:00:00.500, Rest – 残り\n",
        ", ger, \"Bild\"\n",
        ", fre, \"Réalisateur\", default, forced, comment\n",
        "    Cover: image/png, 8x8, 96 B\n",
    ] {
        assert!(film.contains(line), "{line}: {film}");
    }
    assert!(probe("in.mp4").contains("Chapters: text"));
    // A text of two lines can't look like more of the list.
    let song = probe("in.flac");
    assert!(song.contains("Line 1\n      Line 2\n"), "{song}");
}
