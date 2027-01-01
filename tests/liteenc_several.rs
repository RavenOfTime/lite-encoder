//! `liteenc` with several outputs in one command.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use lite_encoder::demux::{Demuxer, Mp4Demuxer, TsDemuxer, WavDemuxer};
use lite_encoder::media::{Codec, TrackKind};

const H264_AAC: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mp4-frag-h264-aac.mp4");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let id = std::process::id();
        let path = std::env::temp_dir().join(format!("liteenc-several-{name}-{id}"));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        command.args(args).current_dir(&self.0);
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn works(&self, args: &[&str]) -> String {
        let run = self.run(args);
        let said = String::from_utf8(run.stderr).unwrap();
        assert!(run.status.success(), "{said}");
        said
    }

    /// Fails with this code and message, and writes nothing.
    fn fails(&self, args: &[&str], code: i32, message: &str) {
        let before = self.names();
        let run = self.run(args);
        let said = String::from_utf8(run.stderr).unwrap();
        assert_eq!(run.status.code(), Some(code), "{said}");
        assert!(said.contains(message), "{said}");
        assert_eq!(self.names(), before);
    }

    fn names(&self) -> Vec<String> {
        let files = std::fs::read_dir(&self.0).unwrap();
        let mut names: Vec<_> =
            files.map(|file| file.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap()
    }

    /// The codecs of an MP4 file, and the size of its pictures.
    fn mp4(&self, name: &str) -> (Vec<Codec>, Option<(u32, u32)>) {
        let demuxer = Mp4Demuxer::new(&self.read(name)).unwrap();
        let size = demuxer.tracks().iter().find_map(|track| match track.kind {
            TrackKind::Video { width, height, .. } => Some((width, height)),
            _ => None,
        });
        (demuxer.tracks().iter().map(|track| track.codec).collect(), size)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn each_output_has_its_own_options() {
    let folder = Folder::new("options");
    let said = folder.works(&[
        "-y", "-i", H264_AAC, "-c", "copy", "copy.mp4", "-vf", "scale=64:48", "-an", "small.mp4",
        "-ar", "22050", "sound.wav",
    ]);
    assert_eq!(folder.names(), ["copy.mp4", "small.mp4", "sound.wav"]);
    let (codecs, size) = folder.mp4("copy.mp4");
    assert_eq!(codecs, [Codec::H264, Codec::Aac]);
    assert_ne!(size, Some((64, 48)));
    assert_eq!(folder.mp4("small.mp4"), (vec![Codec::H264], Some((64, 48))));
    let sound = WavDemuxer::new(&folder.read("sound.wav")).unwrap();
    assert!(matches!(sound.tracks()[0].kind, TrackKind::Audio { sample_rate: 22_050, .. }));
    for number in 0..3 {
        assert_eq!(said.matches(&format!("Output #{number}, ")).count(), 1, "{said}");
    }

    // The same as on its own.
    folder.works(&["-i", H264_AAC, "-vf", "scale=64:48", "-an", "alone.mp4"]);
    assert_eq!(folder.read("small.mp4"), folder.read("alone.mp4"));
}

#[test]
fn nothing_is_written_if_one_cannot_be() {
    let folder = Folder::new("refused");
    let copy = ["-i", H264_AAC, "-c", "copy"];
    let with = |more: &[&'static str]| [&copy[..], more].concat();
    folder.fails(&with(&["a.mp4", "a.mp4"]), 2, "two outputs are 'a.mp4'");
    folder.fails(&with(&["a.mp4", "./a.mp4"]), 2, "two outputs are './a.mp4'");
    folder.fails(&["a.mp4", "-i", H264_AAC, "b.mp4"], 2, "behind all inputs");
    std::fs::write(folder.0.join("there.mp4"), "mine").unwrap();
    let run = folder.run(&with(&["new.mp4", "there.mp4"]));
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("'there.mp4'"));
    assert_eq!(folder.names(), ["there.mp4"]);
    assert_eq!(folder.read("there.mp4"), b"mine");
    // `-y` is for all of them, wherever it is.
    folder.works(&with(&["new.mp4", "there.mp4", "-y"]));
    assert_eq!(folder.read("there.mp4"), folder.read("new.mp4"));
}

#[test]
fn one_that_fails_does_not_stop_the_others() {
    let folder = Folder::new("failure");
    let run = folder.run(&["-i", H264_AAC, "-map", "0:v:7", "a.mp4", "-c", "copy", "b.mp4"]);
    let said = String::from_utf8(run.stderr).unwrap();
    assert!(!run.status.success());
    assert!(said.contains("liteenc: 'a.mp4': "), "{said}");
    assert_eq!(folder.names(), ["b.mp4"]);
    assert_eq!(folder.mp4("b.mp4").0, [Codec::H264, Codec::Aac]);
}

#[test]
fn filters_with_several_outputs_go_into_several_files() {
    let folder = Folder::new("graph");
    let graph = "[0:v]split=3[x][y][z];[x]scale=64:48[a];[y]scale=32:24[b];[z]hflip[c]";
    folder.works(&[
        "-i", H264_AAC, "-filter_complex", graph, "-map", "[a]", "-map", "0:a", "a.mp4", "-map",
        "[b]", "b.mp4", "-map", "[c]", "-frames:v", "2", "c.mp4", "-c", "copy", "d.mp4",
    ]);
    assert_eq!(folder.mp4("a.mp4"), (vec![Codec::H264, Codec::Aac], Some((64, 48))));
    assert_eq!(folder.mp4("b.mp4"), (vec![Codec::H264], Some((32, 24))));
    assert_eq!(folder.mp4("c.mp4").0, [Codec::H264]);
    assert_eq!(folder.mp4("d.mp4").0, [Codec::H264, Codec::Aac]);
    let unused = ["-i", H264_AAC, "-filter_complex", graph, "-map", "[a]", "e.mp4", "-map", "[b]"];
    folder.fails(&[&unused[..], &["f.mp4"]].concat(), 2, "`[c]` goes nowhere");
}

#[test]
fn a_pipe_goes_into_every_output() {
    let folder = Folder::new("pipe");
    folder.works(&["-i", H264_AAC, "-c", "copy", "in.ts"]);
    let input = std::fs::File::open(folder.0.join("in.ts")).unwrap();
    let mut cat = Command::new("cat").stdin(input).stdout(Stdio::piped()).spawn().unwrap();
    let args = ["-i", "-", "-c", "copy", "a.ts", "-vn", "b.wav", "-frames:v", "1", "c.mp4"];
    let run = folder.command(&args).stdin(cat.stdout.take().unwrap()).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    cat.wait().unwrap();
    assert_eq!(folder.names(), ["a.ts", "b.wav", "c.mp4", "in.ts"]);
    folder.works(&["-i", "in.ts", "-c", "copy", "alone.ts", "-vn", "alone.wav"]);
    assert_eq!(folder.read("a.ts"), folder.read("alone.ts"));
    assert_eq!(folder.read("b.wav"), folder.read("alone.wav"));
    assert_eq!(TsDemuxer::new(&folder.read("a.ts")).unwrap().tracks().len(), 2);
    assert!(Path::new(&folder.0).join("c.mp4").metadata().unwrap().len() > 0);
}

#[test]
fn tee_writes_the_same_as_one_command_for_each_file() {
    let folder = Folder::new("tee");
    let alone = |args: &[&str]| folder.works(&[&["-i", H264_AAC][..], args].concat());
    alone(&["-c", "copy", "one.mp4"]);
    alone(&["-c", "copy", "-an", "one.ts"]);
    alone(&["-c", "copy", "-vn", "one.m4a"]);
    alone(&["-c", "copy", "-movflags", "frag_keyframe", "one-frag.mp4"]);

    let outputs = r"all.mp4|[f=mpegts:select=v]all.ts|[select=\'a:0\']all.m4a|[movflags=frag_keyframe]all-frag.mp4";
    let said = alone(&["-c", "copy", "-f", "tee", outputs]);
    assert_eq!(said.matches("Output #").count(), 1, "{said}");
    for (tee, one) in
        [("all.mp4", "one.mp4"), ("all.ts", "one.ts"), ("all.m4a", "one.m4a"), ("all-frag.mp4", "one-frag.mp4")]
    {
        assert_eq!(folder.read(tee), folder.read(one), "{tee}");
    }
}

#[test]
fn an_output_of_tee_may_fail_if_nobody_needs_it() {
    let folder = Folder::new("tee-fails");
    let to = |outputs: &'static str| ["-i", H264_AAC, "-c", "copy", "-f", "tee", outputs];
    let said = folder.works(&to("[onfail=ignore]nowhere/a.mp4|b.mp4"));
    assert!(said.contains("one output of `tee` is left out"), "{said}");
    assert_eq!(folder.names(), ["b.mp4"]);

    folder.fails(&to("nowhere/a.mp4|c.mp4"), 1, "cannot write 'nowhere/a.mp4'");
    // What is there is only written over with -y, whichever of them it is.
    folder.fails(&to("c.mp4|b.mp4"), 4, "'b.mp4' already exists");
    folder.fails(&to("c.mp4|c.mp4"), 2, "two outputs of `tee` are 'c.mp4'");
    folder.fails(&to("[select=x]c.mp4"), 2, "`select=x` needs streams");
    folder.fails(&to(r"[select=\'a:5\']c.mp4"), 2, "leaves no stream for 'c.mp4'");
    folder.fails(&to("[crf=5]c.mp4"), 2, "no option `crf=5`");
    folder.fails(&to("[f=mp4"), 2, "has no `]`");
    folder.fails(&to("c.png"), 2, "`tee` can't write");
}
