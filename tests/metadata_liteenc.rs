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
use lite_encoder::media::{Metadata, Timecode};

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
        "-i in.mkv -map 0 -c copy out.mkv",
        "-i in.mkv -map 0 -c copy out.mp4",
        "-i in.mkv -map 0 -c copy -movflags frag_keyframe out.mp4",
        "-i in.mp4 -map 0 -c copy out.mkv",
        "-i in.mp4 -map 0 -c copy out.mp4",
        "-i in.mkv -map 0 -c:v h264 -c:a aac out.mp4",
        "-i in.mp4 -map 0 -c:v h264 -c:a opus out.mkv",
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
    assert_eq!(tracks(&folder.made("-i in.mkv -map 0 -c copy out.ts")), ["-", "eng", "fre"]);
    assert_eq!(tracks(&folder.made("-i in.ts -map 0 -c copy out.mkv")), ["-", "eng default", "fre"]);
}

#[test]
fn a_timecode_goes_from_one_file_to_the_next() {
    let folder = Folder::new("timecode");
    let codes = |args: &str| {
        let about = folder.made(args);
        // Behind the pictures and the sound come tracks with chapters and timecodes.
        let of_tracks: Vec<_> = about.tracks.iter().take(2).map(|track| track.timecode).collect();
        (about.tags.get("timecode").map(str::to_string), of_tracks)
    };
    let code = "01:02:03:04";
    let one = Timecode::parse(code);
    for name in ["a.mov", "a.mp4"] {
        let made = codes(&format!("-i in.mp4 -c copy -timecode {code} {name}"));
        assert_eq!(made, (None, vec![one, None]), "{name}");
    }
    for args in ["-i a.mov -c copy b.mov", "-i a.mov -c copy -movflags +faststart b.mp4"] {
        assert_eq!(codes(args).1, [one, None], "{args}");
    }
    assert_eq!(codes("-i a.mov -c copy b.mkv"), (None, vec![one, None]));
    assert_eq!(codes("-i b.mkv -an -c:v h264 c.mov").1[0], one);
    // Matroska has a place for that of the whole file, which comes first.
    let file = codes("-i a.mov -c copy -timecode 10:00:00;00 d.mkv");
    assert_eq!(file, (Some("10:00:00;00".into()), vec![one, None]));
    assert_eq!(codes("-i d.mkv -c copy d.mov").1[0], Timecode::parse("10:00:00;00"));
    // One for a track, and none at all.
    let made = codes("-i in.mp4 -c copy -metadata:s:v timecode=00:00:59:01 e.mov");
    assert_eq!(made.1[0], Timecode::parse("00:00:59:01"));
    assert_eq!(codes("-i a.mov -c copy -map_metadata -1 f.mov").1, [None, None]);

    // What an editor cuts off at the start of the timecode track counts as well.
    let mut file = std::fs::read(folder.0.join("a.mov")).unwrap();
    let place = file.windows(4).rposition(|name| name == b"elst").unwrap();
    let at = file.windows(4).rposition(|name| name == b"tmcd").unwrap();
    let ticks = u32::from_be_bytes(*file[at + 24..].first_chunk().unwrap());
    // Behind the wait until the pictures start, if there is one.
    let edits = usize::from(file[place + 11]);
    let start = place + 12 * edits + 4;
    file[start..start + 4].copy_from_slice(&(ticks * 3).to_be_bytes());
    std::fs::write(folder.0.join("cut.mov"), file).unwrap();
    assert_eq!(codes("-i cut.mov -c copy g.mov").1[0], Timecode::parse("01:02:03:07"));
}

#[test]
fn names_go_with_the_tracks_that_are_chosen() {
    let folder = Folder::new("chosen");
    let about = folder.made("-i in.mkv -map 0:a:1 -map 0:v -c copy out.mkv");
    assert_eq!(tracks(&about), ["fre Réalisateur default forced comment", "ger Bild"]);
    let about = folder.made(
        "-i in.mkv -map 0 -c copy -metadata:s:a:0 language=pt-BR -metadata:s:1 title= -metadata:s:v \
         title=Film -disposition:a:0 default+forced -disposition:a:1 0 out.mkv",
    );
    let named = ["ger Film", "pt-BR default forced", "fre Réalisateur"];
    assert_eq!(tracks(&about), named);
    // MP4 has no other place to say so either.
    assert_eq!(tracks(&folder.made("-i out.mkv -map 0 -c copy out.mp4"))[1..3], named[1..]);

    let about = folder.made("-i in.mkv -map 0 -map_metadata -1 -c copy out.mkv");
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

#[test]
fn tags_and_chapters_go_through_a_text_file() {
    let folder = Folder::new("ffmetadata");
    let (code, message) = folder.run("-i in.mp4 -f ffmetadata about.txt");
    assert_eq!(code, 0, "{message}");
    let text = std::fs::read_to_string(folder.0.join("about.txt")).unwrap();
    assert_eq!(
        text,
        ";FFMETADATA1\ntitle=Der Film\nartist=One\ndate=2024-05-06\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=200\ntitle=Anfang\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=200\nEND=500\ntitle=Rest – 残り\n"
    );

    // As with an editor.
    let text = text.replace("Der Film", "The \\=\nfilm").replace("title=Anfang", "title=Start");
    let text = text.replace("=\nfilm", "=\\\nfilm");
    std::fs::write(folder.0.join("about.txt"), text).unwrap();
    let about = folder.made("-i in.ts -i about.txt -map_metadata 1 -c copy out.mkv");
    assert_eq!(about.tags.get("title"), Some("The =\nfilm"));
    assert_eq!(about.tags.get("artist"), Some("One"));
    let titles: Vec<_> = about.chapters.iter().map(|chapter| &chapter.title[..]).collect();
    assert_eq!(titles, ["Start", "Rest – 残り"]);

    std::fs::write(folder.0.join("no.txt"), "title=X\n").unwrap();
    let (code, message) = folder.run("-y -i in.ts -f ffmetadata -i no.txt -map_metadata 1 -c copy out.mkv");
    assert!(code == 1 && message.contains(";FFMETADATA1"), "{code} {message}");
}

#[test]
fn files_are_attached_taken_over_and_written_out() {
    let folder = Folder::new("attached");
    std::fs::write(folder.0.join("a.ttf"), "a font").unwrap();
    std::fs::write(folder.0.join("b.bin"), "another").unwrap();
    let files = |about: Metadata| -> Vec<(String, String, Vec<u8>)> {
        about.attachments.into_iter().map(|file| (file.name, file.mime, file.data.to_vec())).collect()
    };
    let font = ("a.ttf".to_string(), "application/x-truetype-font".to_string(), b"a font".to_vec());
    let other = ("c.otf".to_string(), "font/otf".to_string(), b"another".to_vec());
    let both = [font.clone(), other.clone()];

    let about = folder.made(
        "-i in.mp4 -attach a.ttf -attach b.bin -metadata:s:t:1 mimetype=font/otf \
         -metadata:s:t:1 filename=c.otf -c copy both.mkv",
    );
    assert_eq!(files(about), both);
    // As in ffmpeg they are only kept when somebody says so.
    assert_eq!(files(folder.made("-i both.mkv -c copy none.mkv")), []);
    assert_eq!(files(folder.made("-i both.mkv -map 0 -c copy all.mkv")), both);
    assert_eq!(files(folder.made("-i both.mkv -map 0:v -map 0:t:1 -c copy one.mkv")), [other]);
    assert_eq!(files(folder.made("-i both.mkv -map 0 -map -0:t:1 -c copy one.mkv")), [font]);

    let (code, message) = folder.run("-dump_attachment:t:1 out.otf -i both.mkv");
    assert_eq!(code, 0, "{message}");
    assert_eq!(std::fs::read(folder.0.join("out.otf")).unwrap(), b"another");

    for (args, code, reason) in [
        ("-dump_attachment:t:1 out.otf -i both.mkv", 4, "'out.otf' already exists"),
        ("-dump_attachment:t:2 x -i both.mkv", 2, "no attached file with the number 2"),
        ("-dump_attachment:t x -i in.mp4", 2, "no attached file"),
        ("-i in.mp4 -attach a.ttf -c copy no.mp4", 3, "mp4 files have no place"),
        ("-i in.mp4 -attach no.ttf -c copy no.mkv", 1, "cannot read 'no.ttf'"),
        ("-i in.mp4 -map 0:v -map 0:t -c copy no.mkv", 2, "there is no such attached file"),
    ] {
        let run = folder.run(args);
        assert!(run.0 == code && run.1.contains(reason), "{args}: {} {}", run.0, run.1);
    }
}
