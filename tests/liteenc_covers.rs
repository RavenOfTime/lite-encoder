//! Picture files that `liteenc` puts into a file as its cover, tags of ID3
//! version 2.3, and inputs whose times are stretched.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::demux::{
    AiffDemuxer, Demuxer, FlacDemuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer,
};
use lite_encoder::media::Metadata;

struct Folder(PathBuf);

impl Folder {
    /// With a second of sound, a clip, and two pictures.
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-cover-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let folder = Folder(path);
        folder.run_well("-f lavfi -i testsrc=s=64x48:d=1 -frames:v 1 front.png");
        folder.run_well("-f lavfi -i color=red:s=32x32:d=1 -frames:v 1 back.jpg");
        folder.run_well("-f lavfi -i sine=d=1 -metadata title=Old in.flac");
        folder
    }

    fn run(&self, args: &str) -> (i32, String) {
        // A tilde stands for a space inside of an argument.
        let args = args.split_whitespace().map(|arg| arg.replace('~', " "));
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .arg("-y")
            .args(args)
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        (run.status.code().expect("exit code"), message)
    }

    fn run_well(&self, args: &str) -> String {
        let (code, message) = self.run(args);
        assert_eq!(code, 0, "{args}: {message}");
        message
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap()
    }

    fn open(&self, name: &str) -> Box<dyn Demuxer> {
        let data = self.read(name);
        match name.rsplit('.').next().unwrap() {
            "flac" => Box::new(FlacDemuxer::new(&data).unwrap()),
            "mp3" => Box::new(MpegAudioDemuxer::new(&data).unwrap()),
            "aiff" => Box::new(AiffDemuxer::new(&data).unwrap()),
            "mkv" | "mka" => Box::new(MkvDemuxer::new(&data).unwrap()),
            _ => Box::new(Mp4Demuxer::new(&data).unwrap()),
        }
    }

    /// What the last file of these options says about itself.
    fn made(&self, args: &str) -> Metadata {
        self.run_well(args);
        self.open(args.split_whitespace().last().unwrap()).metadata().unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The kind of each cover, what is said about it, and which file it is.
fn covers(folder: &Folder, about: &Metadata) -> Vec<(u8, String, &'static str)> {
    let files = ["front.png", "back.jpg"].map(|name| (name, folder.read(name)));
    let covers = about.covers.iter().map(|cover| {
        let file = files.iter().find(|(_, data)| cover.data == data[..]);
        (cover.kind, cover.description.clone(), file.map_or("none of them", |(name, _)| name))
    });
    covers.collect()
}

const FRONT: u8 = 3;

#[test]
fn a_song_gets_a_picture_as_its_cover() {
    let folder = Folder::new("song");
    let both = "-i in.flac -i front.png -map 0:a -map 1:v";
    for args in [
        "-c:a copy a.flac", "-c:v copy a.mp3", "-c:a alac a.m4a", "-c:a copy a.mka", "a.aiff",
        // Without it, too: ffmpeg would convert the picture to PNG.
        "a.mp3",
    ] {
        let about = folder.made(&format!("{both} {args}"));
        assert_eq!(covers(&folder, &about), [(FRONT, String::new(), "front.png")], "{args}");
        assert_eq!(about.tags.get("title"), Some("Old"), "{args}");
        assert_eq!(folder.open(args.split(' ').next_back().unwrap()).tracks().len(), 1, "{args}");
    }
    // Nobody has to choose it.
    let about = folder.made("-i in.flac -i back.jpg a.mp3");
    assert_eq!(covers(&folder, &about), [(FRONT, String::new(), "back.jpg")]);
}

#[test]
fn covers_have_names_and_kinds() {
    let folder = Folder::new("names");
    let options = "-i in.flac -i front.png -i back.jpg -map 0 -map 1 -map 2 -c copy \
                   -metadata:s:v:0 title=The~front -metadata:s:v:1 comment=Cover~(back)";
    let about = folder.made(&format!("{options} two.flac"));
    let expected = [(FRONT, "The front".into(), "front.png"), (4, String::new(), "back.jpg")];
    assert_eq!(covers(&folder, &about), expected);

    // One more, and another instead of it.
    let about = folder.made("-i two.flac -i back.jpg -map 0 -map 1 -c copy three.flac");
    assert_eq!(about.covers.len(), 3);
    let about = folder.made("-i two.flac -i back.jpg -map 0:a -map 1 -c copy one.flac");
    assert_eq!(covers(&folder, &about), [(FRONT, String::new(), "back.jpg")]);
}

#[test]
fn a_film_gets_a_cover_where_the_options_say_so() {
    let folder = Folder::new("film");
    folder.run_well("-f lavfi -i testsrc=s=64x48:d=1:r=5 -c:v h264 film.mp4");
    for name in ["a.mp4", "a.mkv"] {
        let about = folder.made(&format!(
            "-i film.mp4 -i front.png -map 0 -map 1 -c copy -disposition:v:1 attached_pic {name}"
        ));
        assert_eq!(covers(&folder, &about), [(FRONT, String::new(), "front.png")], "{name}");
        assert_eq!(folder.open(name).tracks().len(), 1, "{name}");
    }
}

#[test]
fn an_mp3_gets_the_tag_version_that_it_is_asked_for() {
    let folder = Folder::new("version");
    let tags = "-metadata title=Ähm -metadata date=2020-03-04 -metadata artist=Plain";
    for (options, version) in [("", 4), ("-id3v2_version 4", 4), ("-id3v2_version 3", 3)] {
        let about = folder.made(&format!("-i in.flac -i back.jpg {tags} {options} a.mp3"));
        assert_eq!(folder.read("a.mp3")[..5], [b'I', b'D', b'3', version, 0]);
        assert_eq!(about.tags.get("title"), Some("Ähm"));
        assert_eq!(about.tags.get("artist"), Some("Plain"));
        assert!(about.tags.get("date").unwrap().starts_with("2020-03-04"), "{version}");
        assert_eq!(covers(&folder, &about), [(FRONT, String::new(), "back.jpg")]);
    }
    assert_eq!(folder.run("-i in.flac -id3v2_version 2 a.mp3").0, 2);
}

/// Where the pictures and the sound of a file start and end, in milliseconds.
fn times(folder: &Folder, name: &str) -> Vec<(u32, Vec<u128>)> {
    let mut demuxer = folder.open(name);
    let mut found: Vec<_> = demuxer.tracks().iter().map(|track| (track.id.0, vec![])).collect();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        let track = found.iter_mut().find(|(id, _)| *id == packet.track.0).unwrap();
        track.1.push((packet.pts.as_micros() + 500) / 1000);
    }
    for (_, times) in &mut found {
        times.sort_unstable();
    }
    found
}

#[test]
fn times_of_an_input_can_be_stretched() {
    let folder = Folder::new("scale");
    folder.run_well("-f lavfi -i testsrc=s=64x48:d=2:r=10 -c:v h264 -g 5 -bf 2 film.mp4");
    let every = |step: u128, count: u128| (0..count).map(|n| n * step).collect::<Vec<_>>();
    for (options, expected) in [
        ("-itsscale 2 -i film.mp4 -c copy", every(200, 20)),
        ("-itsscale 0.5 -i film.mp4 -c copy", every(50, 20)),
        // Where it starts is a time in the file, and how long it is one in the output.
        ("-itsscale 2 -ss 1 -i film.mp4 -c copy", every(200, 10)),
        ("-itsscale 2 -ss 1 -t 1 -i film.mp4 -c:v h264", every(200, 5)),
        ("-itsscale 2 -ss 1 -to 2 -i film.mp4 -c:v h264", every(200, 5)),
    ] {
        for name in ["a.mp4", "a.mkv"] {
            folder.run_well(&format!("{options} {name}"));
            assert_eq!(times(&folder, name)[0].1, expected, "{options} {name}");
        }
    }
    for bad in ["0", "-1", "x", "inf", "1e9"] {
        assert_eq!(folder.run(&format!("-itsscale {bad} -i film.mp4 -c copy a.mp4")).0, 2, "{bad}");
    }
    assert_eq!(folder.run("-i film.mp4 -itsscale 2 -c copy a.mp4").0, 2);
}
