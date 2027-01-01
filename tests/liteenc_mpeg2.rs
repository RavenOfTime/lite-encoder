//! `liteenc` with the files of DVDs and of older cameras: MPEG-1 and MPEG-2
//! video in programme streams, transport streams and bare.

use std::path::PathBuf;
use std::process::{Command, Output};

use lite_encoder::demux::{
    AviDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer, MpegVideoDemuxer, PsDemuxer, TsDemuxer,
};
use lite_encoder::audio::format::SampleFormat;
use lite_encoder::codec::mpeg2::header::Sequence;
use lite_encoder::media::{Codec, Track, TrackKind};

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

    fn tracks(&self, name: &str) -> Vec<Track> {
        let data = &self.read(name);
        let demuxer: Box<dyn Demuxer> = match name.rsplit('.').next() {
            Some("mkv") => Box::new(MkvDemuxer::new(data).unwrap()),
            Some("ts") => Box::new(TsDemuxer::new(data).unwrap()),
            Some("avi") => Box::new(AviDemuxer::new(data).unwrap()),
            Some("mpg" | "vob" | "dvd") => Box::new(PsDemuxer::new(data).unwrap()),
            Some("m2v" | "m1v") => Box::new(MpegVideoDemuxer::new(data).unwrap()),
            Some("mp2") => Box::new(MpegAudioDemuxer::new(data).unwrap()),
            _ => Box::new(Mp4Demuxer::new(data).unwrap()),
        };
        demuxer.tracks().to_vec()
    }

    fn codecs(&self, name: &str) -> Vec<Codec> {
        self.tracks(name).iter().map(|track| track.codec).collect()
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
        for copy in ["copy.mkv", "copy.ts", "copy.mp4", "copy.mpg", "copy.avi"] {
            folder.run(&format!("-y -i {input} -map 0 -c copy {copy}"));
            let codecs: Vec<Codec> = [codec].iter().chain(sound).copied().collect();
            assert_eq!(folder.codecs(copy), codecs, "{input} to {copy}");
            assert!(folder.raw(copy) == pictures, "{input} to {copy}");
        }
    }
}

#[test]
fn an_mp4_gets_what_players_know() {
    let folder = Folder::new("players");
    folder.run("-y -i @mpeg2-ps.vob -map 0 film.mp4");
    assert_eq!(folder.codecs("film.mp4"), [Codec::H264, Codec::Aac, Codec::Ac3]);
    // MOV is for editing, and Matroska for everything.
    for name in ["film.mov", "film.mkv"] {
        folder.run(&format!("-y -i @mpeg2-ps.vob {name}"));
        assert_eq!(folder.codecs(name)[0], Codec::Mpeg2Video, "{name}");
    }
}

/// The first byte behind the start code of the first pack: which of the two kinds of
/// programme stream it is.
fn is_mpeg1_system(file: &[u8]) -> bool {
    assert_eq!(file[..4], [0, 0, 1, 0xba]);
    file[4] >> 4 == 2
}

#[test]
fn mpeg_files_get_the_codecs_that_players_expect_in_them() {
    let folder = Folder::new("written");
    let film = "@x264-aac-352x288.mp4";
    for (name, codecs, is_mpeg1) in [
        ("film.mpg", &[Codec::Mpeg1Video, Codec::Mp2][..], Some(true)),
        ("film.vob", &[Codec::Mpeg2Video, Codec::Mp2], Some(false)),
        ("-q:v 9 film.mpg", &[Codec::Mpeg1Video, Codec::Mp2], Some(true)),
        ("-f mpeg film.vob", &[Codec::Mpeg1Video, Codec::Mp2], Some(true)),
        ("-f vob film.mpg", &[Codec::Mpeg2Video, Codec::Mp2], Some(false)),
        ("-f dvd film.mpg", &[Codec::Mpeg2Video, Codec::Mp2], Some(false)),
        ("-c:v mpeg2video film.mpg", &[Codec::Mpeg2Video, Codec::Mp2], Some(false)),
        ("-c:v copy -c:a ac3 film.mpg", &[Codec::H264, Codec::Ac3], Some(false)),
        ("-c:a pcm_s16le film.vob", &[Codec::Mpeg2Video, Codec::Pcm(SampleFormat::S16)], Some(false)),
        ("film.m2v", &[Codec::Mpeg2Video], None),
        ("film.m1v", &[Codec::Mpeg1Video], None),
        ("film.mp2", &[Codec::Mp2], None),
        ("-c:v mpeg2video -c:a mp2 film.ts", &[Codec::Mpeg2Video, Codec::Mp2], None),
        ("-c:v mpeg1video -c:a mp2 film.mkv", &[Codec::Mpeg1Video, Codec::Mp2], None),
        ("-c:v mpeg2video -c:a mp2 film.avi", &[Codec::Mpeg2Video, Codec::Mp2], None),
        ("-c:v mpeg2video -c:a mp2 film.mp4", &[Codec::Mpeg2Video, Codec::Mp2], None),
    ] {
        folder.run(&format!("-y -i {film} {name}"));
        let name = name.rsplit(' ').next().unwrap();
        assert_eq!(folder.codecs(name), codecs, "{name}");
        if let Some(is_mpeg1) = is_mpeg1 {
            assert_eq!(is_mpeg1_system(&folder.read(name)), is_mpeg1, "{name}");
        }
        if name != "film.mp2" {
            let pictures = folder.raw(name).len() / (352 * 288 * 3 / 2);
            assert_eq!(pictures, folder.raw(film).len() / (352 * 288 * 3 / 2), "{name}");
        }
    }
    // What is there already stays, and MPEG-1 stays in a file of its own kind.
    folder.run("-y -i @mpeg1-ps.mpg copy.mpg");
    assert!(is_mpeg1_system(&folder.read("copy.mpg")));
    folder.run("-y -i @mpeg2-ps.vob -map 0 copy.mpg");
    assert!(!is_mpeg1_system(&folder.read("copy.mpg")));
    assert_eq!(folder.codecs("copy.mpg"), [Codec::Mpeg2Video, Codec::Mp2, Codec::Ac3]);
    folder.run("-y -i @mp4-mp3-44k.mp4 -vn copy.mpg");
    assert_eq!(folder.codecs("copy.mpg"), [Codec::Mp3]);
    folder.run("-y -i @mp4-mp3-44k.mp4 -vn sound.mp2");
    assert_eq!(folder.codecs("sound.mp2"), [Codec::Mp2]);
}

#[test]
fn pictures_look_like_those_they_were_made_from() {
    let folder = Folder::new("quality");
    let film = "@x264-aac-352x288.mp4";
    let given = folder.raw(film);
    let mut last = f64::MAX;
    for (options, least) in [("-q:v 2", 40.0), ("", 36.0), ("-q:v 12", 28.0)] {
        folder.run(&format!("-y -i {film} {options} film.mpg").replace("  ", " "));
        let made = folder.raw("film.mpg");
        let off = given.iter().zip(&made).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2));
        let psnr = 10.0 * (255.0 * 255.0 * given.len() as f64 / off.sum::<f64>()).log10();
        assert!(psnr > least && psnr < last, "{options}: {psnr:.2} dB");
        last = psnr;
    }
}

#[test]
fn pictures_come_at_a_rate_that_the_codec_has() {
    let folder = Folder::new("rates");
    let rate = |name: &str| {
        let tracks = folder.tracks(name);
        Sequence::find(&tracks[0].extra_data).unwrap().frame_rate().unwrap()
    };
    // 12.5 pictures a second: MPEG-2 has that, and MPEG-1 the next that it has.
    folder.run("-y -r 25/2 -i @x264-352x288-bframes.mp4 -r 25/2 -an slow.mkv");
    folder.run("-y -i slow.mkv slow.m2v");
    let (pictures, seconds) = rate("slow.m2v");
    assert_eq!(pictures * 2, seconds * 25);
    folder.run("-y -i slow.mkv slow.m1v");
    assert_eq!(rate("slow.m1v"), (24000, 1001));
    // Each is there twice, more or less.
    let count = |name| folder.raw(name).len() as f64 / f64::from(352 * 288 * 3 / 2);
    let ratio = count("slow.m1v") / count("slow.m2v");
    assert!((1.8..2.0).contains(&ratio), "{ratio}");
}

#[test]
fn sound_becomes_mp2_only_with_what_that_has() {
    let folder = Folder::new("mp2");
    let shape = |name: &str| match folder.tracks(name)[0].kind {
        TrackKind::Audio { sample_rate, channels } => (sample_rate, channels),
        _ => panic!("no sound"),
    };
    folder.run("-y -i @wav-f32-mono.wav mono.mp2");
    assert_eq!(shape("mono.mp2").1, 1);
    // The rate is that of ffmpeg, and stands in the header.
    folder.run("-y -i @wav-f32-mono.wav -ar 48000 -ac 2 -b:a 160k a.mp2");
    assert_eq!(shape("a.mp2"), (48_000, 2));
    assert_eq!(folder.read("a.mp2")[2] >> 4, 9);
    folder.run("-y -i @wav-f32-mono.wav -ar 48000 -ac 2 a.mp2");
    assert_eq!(folder.read("a.mp2")[2] >> 4, 14);
    for (options, reason) in [
        ("-b:a 100k", "100"),
        ("-ar 96000", "48000"),
        ("-ac 6", "1 or 2 channels"),
        ("-q:a 3", "`-q:a` is for"),
    ] {
        let run = folder.liteenc(&format!("-y -i @wav-f32-mono.wav {options} bad.mp2"));
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(!run.status.success() && message.contains(reason), "{options}: {message}");
    }
    let run = folder.liteenc("-y -i @wav-f32-mono.wav -c:a opus bad.mpg");
    assert!(!run.status.success());
}

#[test]
fn the_rate_of_the_file_and_its_packs_can_be_chosen() {
    let folder = Folder::new("packs");
    folder.run("-y -i @x264-aac-352x288.mp4 -f vob -muxrate 8M -preload 200000 -packetsize 2324 a.mpg");
    let file = folder.read("a.mpg");
    assert_eq!(file.len() % 2324, 0);
    assert!(file.chunks(2324).all(|pack| pack[..4] == [0, 0, 1, 0xba]));
    assert_eq!(u32::from_be_bytes([0, file[10], file[11], file[12]]) >> 2, 8_000_000 / 400);
    // A rate that is too low is said to be.
    let run = folder.liteenc("-y -i @x264-aac-352x288.mp4 -q:v 1 -f vob -muxrate 1M a.mpg");
    let message = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(run.status.success() && message.contains("later than they are due"), "{message}");
}

/// Whether a stream is progressive, how much chroma it has, and which field of its
/// first picture comes first, as its headers say.
fn scan_of(stream: &[u8]) -> (bool, u8, bool) {
    let extension = |id: u8| {
        let at = stream.windows(5).position(|word| word[..4] == [0, 0, 1, 0xb5] && word[4] >> 4 == id);
        &stream[at.expect("an extension") + 4..]
    };
    let (sequence, picture) = (extension(1), extension(8));
    (sequence[1] & 8 != 0, sequence[1] >> 1 & 3, picture[3] & 0x80 != 0)
}

/// What the headers of the pictures say about the buffer of a player.
fn delays(stream: &[u8]) -> Vec<u16> {
    let headers = stream.windows(8).filter(|word| word[..4] == [0, 0, 1, 0]);
    headers.map(|word| (u32::from_be_bytes([0, word[5], word[6], word[7]]) >> 3) as u16).collect()
}

#[test]
fn fields_and_all_lines_of_chroma_can_be_asked_for() {
    let folder = Folder::new("fields");
    let film = "@x264-aac-352x288.mp4";
    let given = folder.raw(film);
    for (options, expected) in [
        ("", (true, 1, false)),
        ("-flags +ildct+ilme ", (false, 1, true)),
        ("-flags +ildct+ilme -top 0 ", (false, 1, false)),
        ("-pix_fmt yuv422p ", (true, 2, false)),
        ("-pix_fmt yuv422p -flags +ilme -dc 10 ", (false, 2, true)),
    ] {
        folder.run(&format!("-y -i {film} -c:v mpeg2video -q:v 2 {options}film.m2v"));
        assert_eq!(scan_of(&folder.read("film.m2v")), expected, "{options}");
        // What one of the two ways of chroma to the other loses is little.
        let made = folder.raw("film.m2v");
        let off = given.iter().zip(&made).map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2));
        let psnr = 10.0 * (255.0 * 255.0 * given.len() as f64 / off.sum::<f64>()).log10();
        assert!(made.len() == given.len() && psnr > 38.0, "{options}: {psnr:.2} dB");
    }
    for (line, reason) in [
        ("-c:v mpeg1video -pix_fmt yuv422p bad.m1v", "yuv422p"),
        ("-c:v h264 -pix_fmt yuv422p bad.mp4", "yuv422p"),
        ("-c:v mpeg2video -dc 12 bad.m2v", "`-dc`"),
        ("-c:v mpeg2video -top both bad.m2v", "`-top`"),
    ] {
        let run = folder.liteenc(&format!("-y -i {film} {line}"));
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(!run.status.success() && message.contains(reason), "{line}: {message}");
    }
    let run = folder.liteenc(&format!("-y -i {film} -flags +ildct -mbd rd film.m1v"));
    let message = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(run.status.success() && message.contains("has no fields"), "{message}");
    assert!(message.contains("`-mbd rd` changes nothing"), "{message}");
}

#[test]
fn a_rate_can_stay_the_same_all_the_time() {
    let folder = Folder::new("constant");
    let film = "-y -i @x264-aac-352x288.mp4 -an -r 25 -b:v 900k -maxrate 1M -bufsize 400k";
    let count = (folder.raw("@x264-aac-352x288.mp4").len() / (352 * 288 * 3 / 2)) as f64;
    for name in ["film.m2v", "film.m1v"] {
        folder.run(&format!("{film} {name}"));
        assert!(delays(&folder.read(name)).iter().all(|delay| *delay == 0xffff), "{name}");
        folder.run(&format!("{film} -minrate 1M {name}"));
        let stream = folder.read(name);
        let delays = delays(&stream);
        // Whatever has come when the last picture is due has come at that rate,
        // and that was full to nine tenths at the start.
        let rest = f64::from(*delays.last().unwrap()) / 90_000.0;
        let time = f64::from(delays[0]) / 90_000.0 + (delays.len() - 1) as f64 / 25.0 - rest;
        let last = stream.windows(4).rposition(|word| *word == [0, 0, 1, 0]).unwrap();
        assert!((delays.len() as f64 - count).abs() <= count * 0.1, "{name}: {}", delays.len());
        assert!((last as f64 * 8.0 / time - 1e6).abs() < 1e4, "{name}: {last} bytes in {time} s");
    }
    // Without a rate it is the limit that says how good the pictures can be.
    folder.run("-y -i @x264-aac-352x288.mp4 -an -maxrate 500k -bufsize 400k film.m2v");
    let size = folder.read("film.m2v").len() as f64;
    folder.run("-y -i @x264-aac-352x288.mp4 -an -maxrate 1M -bufsize 400k film.m2v");
    assert!(size < 0.8 * folder.read("film.m2v").len() as f64);
}
