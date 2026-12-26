//! `liteenc` with several inputs: which streams it takes, and that they play
//! together as the options say.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lite_encoder::demux::{Demuxer, MkvDemuxer, WavDemuxer};
use lite_encoder::media::Codec;

/// 16 pictures, 30 a second. The first and the ninth are key pictures.
const VIDEO: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
const FILM: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const PICTURE: &[u8] = include_bytes!("fixtures/png-palette-37x23.png");

const RATE: usize = 8_000;

/// Two seconds of sound in which each sample tells its number.
fn sound(channels: usize) -> Vec<u8> {
    let mut file = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0".to_vec();
    let samples = 2 * RATE;
    let width = 2 * channels;
    file.extend((channels as u16).to_le_bytes());
    file.extend((RATE as u32).to_le_bytes());
    file.extend(((RATE * width) as u32).to_le_bytes());
    file.extend((width as u16).to_le_bytes());
    file.extend(b"\x10\0data");
    file.extend(((samples * width) as u32).to_le_bytes());
    for number in 0..samples as i16 {
        (0..channels).for_each(|_| file.extend(number.to_le_bytes()));
    }
    let size = (file.len() - 8) as u32;
    file[4..8].copy_from_slice(&size.to_le_bytes());
    file
}

struct Folder(PathBuf);

/// What came out.
#[derive(Debug, PartialEq)]
struct Made {
    /// The milliseconds of the pictures, sorted.
    pictures: Vec<u128>,
    /// When the sound starts in milliseconds, with which sample, and how many
    /// there are.
    sound: (u128, i16, usize),
}

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("liteenc-inputs-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).unwrap();
        for (name, data) in [
            ("video.mp4", VIDEO),
            ("film.mp4", FILM),
            ("picture.png", PICTURE),
            ("mono.wav", &sound(1)),
            ("stereo.wav", &sound(2)),
        ] {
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

    fn ok(&self, args: &str) -> String {
        let (code, message) = self.run(args);
        assert_eq!(code, 0, "{args}: {message}");
        message
    }

    /// Makes a file with one of the wave files as FLAC.
    fn make(&self, args: &str) -> Made {
        self.ok(&format!("-y {args} -c:a flac out.mkv"));
        let file = std::fs::read(self.0.join("out.mkv")).unwrap();
        let mut demuxer = MkvDemuxer::new(&file).unwrap();
        let flac = demuxer.tracks().iter().find(|t| t.codec == Codec::Flac).unwrap().id;
        let (mut pictures, mut start) = (Vec::new(), None);
        while let Some(packet) = demuxer.read_packet().unwrap() {
            match packet.track == flac {
                true => _ = start.get_or_insert(packet.pts.as_millis()),
                false => pictures.push(packet.pts.as_millis()),
            }
        }
        pictures.sort_unstable();
        self.ok("-y -i out.mkv -vn -c:a pcm_s16le out.wav");
        let file = std::fs::read(self.0.join("out.wav")).unwrap();
        let mut demuxer = WavDemuxer::from_bytes(file.into()).unwrap();
        let mut samples = Vec::new();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            samples.extend_from_slice(&packet.data);
        }
        let first = i16::from_le_bytes([samples[0], samples[1]]);
        Made { pictures, sound: (start.unwrap(), first, samples.len() / 2) }
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn sound_from_one_file_goes_under_the_pictures_of_another() {
    let folder = Folder::new("together");
    let all: Vec<u128> = (0..16).map(|n| (n * 1_000 + 15) / 30).collect();
    let make = |args: &str| folder.make(&format!("{args} -map 0:v -map 1:a"));
    let video = "-i video.mp4";
    for (args, pictures, sound) in [
        (format!("{video} -i mono.wav"), &all[..], (0, 0, 16_000)),
        // The sound from 0.75 s on, or only the start of it.
        (format!("{video} -ss 0.75 -i mono.wav"), &all, (0, 6_000, 10_000)),
        (format!("{video} -t 0.5 -i mono.wav"), &all, (0, 0, 4_000)),
        (format!("{video} -ss 0.5 -to 1.25 -i mono.wav"), &all, (0, 4_000, 6_000)),
        // Later and earlier than the pictures.
        (format!("{video} -itsoffset 0.25 -i mono.wav"), &all, (250, 0, 16_000)),
        (format!("{video} -itsoffset -0.5 -i mono.wav"), &all, (0, 4_000, 12_000)),
        (format!("{video} -itsoffset 0.25 -ss 1 -i mono.wav"), &all, (250, 8_000, 8_000)),
        // The end of the pictures is that of the sound.
        (format!("{video} -i mono.wav -shortest"), &all, (0, 0, 4_267)),
        // What is said last is about both. The picture at 0.4 s comes along,
        // because those before it build on it.
        (format!("{video} -i mono.wav -t 0.4"), &all[..13], (0, 0, 3_200)),
    ] {
        let made = make(&args);
        assert_eq!(made, Made { pictures: pictures.to_vec(), sound }, "{args}");
    }
}

#[test]
fn copied_pictures_from_the_key_picture_on_keep_their_place() {
    let folder = Folder::new("key");
    // The pictures from 0.3 s on are wanted, and the key picture before is the
    // one at 0.267 s. So the sound of the other file starts a little later.
    let made = folder.make("-ss 0.3 -i video.mp4 -i mono.wav -map 0:v -map 1:a");
    let pictures: Vec<u128> = (0..8).map(|n| (n * 1_000 + 15) / 30).collect();
    assert_eq!(made, Made { pictures, sound: (33, 0, 16_000) });
}

#[test]
fn a_still_picture_lasts_as_long_as_the_sound() {
    let folder = Folder::new("still");
    let made = folder.make(
        "-loop 1 -framerate 5 -i picture.png -ss 0.6 -i mono.wav -c:v h264 -vf scale=36:22 \
         -shortest",
    );
    let pictures: Vec<u128> = (0..7).map(|n| n * 200).collect();
    assert_eq!(made, Made { pictures, sound: (0, 4_800, 11_200) });
}

#[test]
fn the_largest_pictures_and_the_most_channels_are_taken() {
    let folder = Folder::new("taken");
    for (args, taken) in [
        ("-i film.mp4 -i mono.wav -i stereo.wav -c:a flac", "0:0 and 2:0"),
        ("-i mono.wav -i video.mp4 -i film.mp4 -c:a flac", "1:0 and 0:0"),
        ("-i mono.wav -i film.mp4 -vn -c:a flac", "0:0"),
        ("-i mono.wav -i film.mp4 -an", "1:0"),
        ("-i mono.wav -i film.mp4 -map 0:v? -c:a flac", "1:0 and 0:0"),
    ] {
        let message = folder.ok(&format!("-y {args} out.mkv"));
        assert!(message.contains(&format!("taking stream {taken};")), "{args}: {message}");
    }
    // Nobody has to be told what they said.
    let message = folder.ok("-y -i film.mp4 -i mono.wav -map 1 -map 0 -c:a flac out.mkv");
    assert!(!message.contains("taking"), "{message}");
    let file = std::fs::read(folder.0.join("out.mkv")).unwrap();
    let demuxer = MkvDemuxer::new(&file).unwrap();
    let codecs: Vec<Codec> = demuxer.tracks().iter().map(|track| track.codec).collect();
    assert_eq!(codecs, [Codec::Flac, Codec::H264, Codec::Flac]);
    assert_eq!(demuxer.audible(demuxer.tracks()[0].id).from, Duration::ZERO);
}

/// The milliseconds of the packets of each track in a file, sorted.
fn times(folder: &Folder, name: &str) -> Vec<Vec<u128>> {
    let file = std::fs::read(folder.0.join(name)).unwrap();
    let mut demuxer = MkvDemuxer::new(&file).unwrap();
    let ids: Vec<_> = demuxer.tracks().iter().map(|track| track.id).collect();
    let mut times = vec![Vec::new(); ids.len()];
    while let Some(packet) = demuxer.read_packet().unwrap() {
        let place = ids.iter().position(|&id| id == packet.track).unwrap();
        times[place].push(packet.pts.as_millis());
    }
    times.iter_mut().for_each(|times| times.sort_unstable());
    times
}

#[test]
fn an_input_plays_again_right_where_it_ends() {
    let folder = Folder::new("again");
    folder.ok("-y -stream_loop 2 -i video.mp4 -c copy out.mkv");
    let expected: Vec<u128> = (0..48).map(|n| (n * 1_000 + 15) / 30).collect();
    assert_eq!(times(&folder, "out.mkv"), [&expected[..]]);
    // As long as is asked for, and as long as another input.
    folder.ok("-y -stream_loop -1 -i video.mp4 -t 1 -c:v h264 out.mkv");
    assert_eq!(times(&folder, "out.mkv"), [&expected[..30]]);
    let made = folder.make("-stream_loop -1 -i video.mp4 -i mono.wav -shortest");
    assert_eq!(made.sound, (0, 0, 16_000));
    let last = *made.pictures.last().unwrap();
    assert!((1_900..=2_000).contains(&last), "{last}");

    let (code, message) = folder.run("-y -stream_loop -1 -i video.mp4 out.mkv");
    assert!(code == 2 && message.contains("has no end"), "{message}");
}

#[test]
fn the_files_of_a_list_play_one_after_the_other() {
    let folder = Folder::new("list");
    // Made by another encoder, so its parameter sets are others.
    folder.ok("-y -i video.mp4 -c:v h264 -bf 0 other.mp4");
    let list = |text: &str| std::fs::write(folder.0.join("list.txt"), text).unwrap();
    list("ffconcat version 1.0\n# Two of them\nfile 'video.mp4'\nfile other.mp4\nfile video.mp4\n");
    let expected: Vec<u128> = (0..48).map(|n| (n * 1_000 + 15) / 30).collect();
    for codec in ["copy", "h264"] {
        folder.ok(&format!("-y -f concat -safe 0 -i list.txt -c:v {codec} out.mkv"));
        assert_eq!(times(&folder, "out.mkv"), [&expected[..]], "{codec}");
        // Every picture of it can be decoded.
        let message = folder.ok("-y -i out.mkv -f null -");
        assert!(message.contains("48 packets"), "{message}");
    }

    list("file picture.png\nduration 0.4\nfile picture.png\nduration 0.2\n");
    folder.ok("-y -f concat -i list.txt -r 10 -s 32x16 -c:v h264 out.mkv");
    assert_eq!(times(&folder, "out.mkv"), [[0, 100, 200, 300, 400, 500]]);

    for (text, reason) in [
        ("file video.mp4\nfile film.mp4\nfile mono.wav\n", "it has no video track 0"),
        ("file 'video.mp4\n", "line 1: an open quote"),
        ("file video.mp4\nplay it\n", "line 2: there is no `play`"),
        ("# nothing\n", "lists no files"),
    ] {
        list(text);
        let (code, message) = folder.run("-y -f concat -i list.txt -c copy out.mkv");
        assert!(code != 0 && message.contains(reason), "{text:?}: {message}");
    }
}

#[test]
fn what_makes_no_sense_with_several_inputs_is_refused() {
    let folder = Folder::new("refused");
    for (args, code, reason) in [
        ("-i film.mp4 -i none.wav out.mkv", 1, "cannot read 'none.wav'"),
        ("-i film.mp4 -ss 5 -i mono.wav out.mkv", 2, "nothing is left of 'mono.wav'"),
        ("-i film.mp4 -i mono.wav -map 2:a out.mkv", 2, "the last is input 1"),
        ("-loop 1 -i picture.png -i mono.wav out.mkv", 2, "`-loop 1` has no end"),
        ("-loop 1 -i picture.png -loop 1 -i picture.png -shortest out.mkv", 2, "has no end"),
        ("-i film.mp4 -loop 1 -i mono.wav out.mkv", 2, "is for picture files"),
        ("-i film.mp4 -i mono.wav -y mono.wav", 2, "the same file"),
    ] {
        let (exit, message) = folder.run(args);
        assert_eq!(exit, code, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
        assert!(!folder.0.join("out.mkv").exists(), "{args}");
    }
    assert_eq!(std::fs::read(folder.0.join("mono.wav")).unwrap(), sound(1));
}
