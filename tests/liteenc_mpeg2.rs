//! `liteenc` with the files of DVDs and of older cameras: MPEG-1 and MPEG-2
//! video in programme streams, transport streams and bare.

use std::path::PathBuf;
use std::process::{Command, Output};

use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer};
use lite_encoder::media::Codec;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-mpeg2-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    /// `@` stands for the folder with the fixtures.
    fn liteenc(&self, args: &str) -> Output {
        let args = args.replace('@', concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/"));
        Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split(' '))
            .output()
            .expect("run liteenc")
    }

    fn run(&self, args: &str) {
        let run = self.liteenc(args);
        assert!(run.status.success(), "{args}: {}", String::from_utf8_lossy(&run.stderr));
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The samples of all its pictures.
    fn raw(&self, input: &str) -> Vec<u8> {
        self.run(&format!("-y -i {input} -an -f rawvideo raw.yuv"));
        self.read("raw.yuv")
    }

    fn codecs(&self, name: &str) -> Vec<Codec> {
        let data = &self.read(name);
        let demuxer: Box<dyn Demuxer> = match name.rsplit('.').next() {
            Some("mkv") => Box::new(MkvDemuxer::new(data).unwrap()),
            Some("ts") => Box::new(TsDemuxer::new(data).unwrap()),
            _ => Box::new(Mp4Demuxer::new(data).unwrap()),
        };
        demuxer.tracks().iter().map(|track| track.codec).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn pictures_are_the_same_wherever_they_are_copied_to() {
    let folder = Folder::new("copies");
    for (input, size, count, codec, sound) in [
        ("@mpeg2-ps.vob", (64, 48), 10, Codec::Mpeg2Video, &[Codec::Mp2, Codec::Ac3][..]),
        ("@mpeg1-ps.mpg", (48, 32), 8, Codec::Mpeg1Video, &[Codec::Mp2]),
        ("@mpeg2-ts.ts", (48, 32), 8, Codec::Mpeg2Video, &[]),
        ("@mpeg2-fields.m2v", (48, 64), 0, Codec::Mpeg2Video, &[]),
    ] {
        let pictures = folder.raw(input);
        let one = size.0 * size.1 * 3 / 2;
        assert!(!pictures.is_empty() && pictures.len().is_multiple_of(one), "{input}: {}", pictures.len());
        assert!(count == 0 || pictures.len() == count * one, "{input}: {}", pictures.len() / one);
        for copy in ["copy.mkv", "copy.ts", "copy.mp4"] {
            folder.run(&format!("-y -i {input} -c copy {copy}"));
            let codecs: Vec<Codec> = [codec].iter().chain(sound).copied().collect();
            assert_eq!(folder.codecs(copy), codecs, "{input} to {copy}");
            assert!(folder.raw(copy) == pictures, "{input} to {copy}");
        }
    }
}

#[test]
fn an_mp4_gets_what_players_know() {
    let folder = Folder::new("players");
    folder.run("-y -i @mpeg2-ps.vob film.mp4");
    assert_eq!(folder.codecs("film.mp4"), [Codec::H264, Codec::Aac, Codec::Ac3]);
    // MOV is for editing, and Matroska for everything.
    for name in ["film.mov", "film.mkv"] {
        folder.run(&format!("-y -i @mpeg2-ps.vob {name}"));
        assert_eq!(folder.codecs(name)[0], Codec::Mpeg2Video, "{name}");
    }
}

#[test]
fn programme_streams_are_not_written() {
    let folder = Folder::new("refused");
    for (name, format) in [("film.mpg", "mpeg"), ("film.m2v", "mpegvideo")] {
        let run = folder.liteenc(&format!("-y -i @mpeg2-ps.vob -an {name}"));
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(!run.status.success() && message.contains(&format!("into {format}")), "{message}");
        assert!(!folder.0.join(name).exists(), "{name} was begun");
    }
}
