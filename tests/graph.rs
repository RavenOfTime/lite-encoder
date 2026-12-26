//! `liteenc` with filters that change times, or that have several inputs or
//! outputs. What goes in is made here: pictures of one grey each, so that a
//! picture in the output shows which one it was, and simple samples.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::codec::h264::{avcc, decoder::Frontend};
use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::media::{Codec, Decoder, Packet, Track, TrackKind};

const WIDTH: usize = 64;
const HEIGHT: usize = 48;

/// How much brighter each picture is than the one before.
const STEP: usize = 5;

struct Folder(PathBuf);

impl Folder {
    /// With `a.y4m`, 40 pictures at 25 a second from black to white.
    fn new(name: &str) -> Self {
        let name = format!("liteenc-graph-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).unwrap();
        let folder = Folder(path);
        folder.film("a.y4m", 40, 25, |n| (16 + STEP * n) as u8);
        folder
    }

    fn film(&self, name: &str, count: usize, rate: u32, grey: impl Fn(usize) -> u8) {
        let mut file = format!("YUV4MPEG2 W{WIDTH} H{HEIGHT} F{rate}:1 Ip A1:1 C420jpeg\n").into_bytes();
        for n in 0..count {
            file.extend(b"FRAME\n");
            file.extend(vec![grey(n); WIDTH * HEIGHT]);
            file.extend(vec![128; WIDTH * HEIGHT / 2]);
        }
        std::fs::write(self.0.join(name), file).unwrap();
    }

    fn run(&self, args: &[&str]) -> (i32, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        (run.status.code().expect("exit code"), message)
    }

    /// The tracks of a Matroska file made with these options.
    fn made(&self, args: &[&str]) -> Vec<(Track, Vec<Packet>)> {
        let args = [&["-y"], args, &["-c:v", "h264", "-qp", "4", "out.mkv"]].concat();
        let (code, message) = self.run(&args);
        assert_eq!(code, 0, "{args:?}: {message}");
        let file = std::fs::read(self.0.join("out.mkv")).unwrap();
        let mut demuxer = MkvDemuxer::new(&file).unwrap();
        let mut streams: Vec<_> =
            demuxer.tracks().iter().map(|track| (track.clone(), Vec::new())).collect();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            let (_, packets) = streams.iter_mut().find(|(t, _)| t.id == packet.track).unwrap();
            packets.push(packet);
        }
        streams
    }

    /// The numbers of the pictures that these options leave, going by the
    /// middle, and their times in milliseconds.
    fn pictures(&self, args: &[&str]) -> (Vec<usize>, Vec<u128>) {
        let made = self.made(args);
        let video = made.iter().find(|(track, _)| track.codec == Codec::H264);
        let (track, packets) = video.expect("a video track");
        let mut decoder = Frontend::new();
        let mut frames = Vec::new();
        for packet in packets {
            let mut unit = avcc::annexb_parameter_sets(&track.extra_data).unwrap();
            unit.extend(avcc::access_unit_to_annexb(&packet.data, 4).unwrap());
            frames.extend(decoder.decode_access_unit(&unit, packet.pts).unwrap());
        }
        frames.extend(decoder.flush().unwrap());
        let number = |frame: &lite_encoder::media::Frame| {
            let middle = frame.strides[0] * (frame.height as usize / 2) + frame.width as usize / 2;
            (usize::from(frame.planes[0][middle]) + STEP / 2 - 16) / STEP
        };
        let times = frames.iter().map(|frame| frame.pts.as_millis()).collect();
        (frames.iter().map(number).collect(), times)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn pictures_come_when_the_filters_say() {
    let folder = Folder::new("times");
    let row = |numbers: std::ops::Range<usize>| numbers.collect::<Vec<usize>>();
    let every = |count: usize, step: f64, first: f64| -> Vec<u128> {
        (0..count).map(|n| (first + step * n as f64).round() as u128).collect()
    };
    let twice: Vec<usize> = [row(0..10), row(5..40)].concat();
    let sixth: Vec<usize> = (0..7).map(|n| 6 * n).collect();
    for (filter, numbers, times) in [
        ("setpts=2*PTS", row(0..40), every(40, 80.0, 0.0)),
        ("setpts=0.5*PTS", row(0..40), every(40, 20.0, 0.0)),
        ("setpts=N/(10*TB)", row(0..40), every(40, 100.0, 0.0)),
        ("setpts=PTS+1/TB", row(0..40), every(40, 40.0, 1000.0)),
        // What is before 0 is not seen.
        ("setpts=PTS-0.4/TB", row(10..40), every(30, 40.0, 0.0)),
        ("setpts=2*PTS,fps=25", (0..80).map(|n| n / 2).collect(), every(80, 40.0, 0.0)),
        ("trim=0.2:0.6", row(5..15), every(10, 40.0, 200.0)),
        ("trim=start_frame=5:end_frame=8,setpts=PTS-STARTPTS", row(5..8), every(3, 40.0, 0.0)),
        ("trim=start=1:duration=0.2", row(25..30), every(5, 40.0, 1000.0)),
        ("select=not(mod(n\\,4))", (0..10).map(|n| 4 * n).collect(), every(10, 160.0, 0.0)),
        ("select='between(t,0.4,0.6)'", row(10..16), every(6, 40.0, 400.0)),
        ("select='eq(n,7)+gte(n,38)'", vec![7, 38, 39], vec![280, 1520, 1560]),
        ("reverse", (0..40).rev().collect(), every(40, 40.0, 0.0)),
        // `loop` starts one picture early, as in ffmpeg.
        ("loop=1:5:6", twice, every(45, 40.0, 0.0)),
        ("trim=end_frame=3,loop=2:9:0", vec![0, 1, 2, 0, 1, 2, 0, 1, 2], every(9, 40.0, 0.0)),
        // The middle of 2x3 pictures is where the fourth starts.
        ("tile=2x3", sixth.iter().map(|n| (n + 3).min(39)).collect(), every(7, 240.0, 0.0)),
        ("yadif=1", (0..80).map(|n| n / 2).collect(), every(80, 20.0, 0.0)),
        ("yadif", row(0..40), every(40, 40.0, 0.0)),
        ("bwdif=mode=send_frame", row(0..40), every(40, 40.0, 0.0)),
    ] {
        let (made, at) = folder.pictures(&["-i", "a.y4m", "-vf", filter]);
        assert_eq!(made, numbers, "{filter}");
        assert_eq!(at, times, "{filter}");
    }
}

#[test]
fn other_options_count_from_what_the_filters_made() {
    let folder = Folder::new("options");
    let pictures = |args: &[&str]| folder.pictures(&[&["-i", "a.y4m"], args].concat());
    let row = |numbers: std::ops::Range<usize>| numbers.collect::<Vec<usize>>();
    // At half the speed 1.6 s is the 20th picture.
    let (numbers, times) = pictures(&["-vf", "setpts=2*PTS", "-ss", "1.6", "-t", "0.4"]);
    assert_eq!((numbers, times), (row(20..25), vec![0, 80, 160, 240, 320]));
    let numbers = |args: &[&str]| pictures(args).0;
    assert_eq!(numbers(&["-vf", "reverse", "-frames:v", "3"]), [39, 38, 37]);
    assert_eq!(numbers(&["-vf", "reverse", "-r", "5"]).len(), 8);
    assert_eq!(numbers(&["-vf", "loop=-1:4:0", "-t", "0.4"]), [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]);
    assert_eq!(numbers(&["-vf", "loop=-1:3:0", "-frames:v", "5"]), [0, 1, 2, 0, 1]);
    // The part of the input is cut before the filters see it.
    let (made, times) =
        folder.pictures(&["-ss", "0.4", "-t", "0.2", "-i", "a.y4m", "-vf", "reverse"]);
    assert_eq!((made, times), (row(10..15).into_iter().rev().collect(), vec![0, 40, 80, 120, 160]));
    // A filter that counts pictures counts those that the output leaves out.
    let (made, _) = pictures(&["-vf", "drawbox=t=fill:c=white:enable='lt(n,30)'", "-ss", "1"]);
    assert_eq!((made[0], made[4], made[5]), (44, 44, 30));
}

#[test]
fn what_has_no_end_needs_one() {
    let folder = Folder::new("end");
    for (args, reason) in [
        (&["-i", "a.y4m", "-vf", "loop=-1:4:0"][..], "has no end; say how long with -t"),
        (&["-i", "a.y4m", "-vf", "loop=-1:4:0,reverse", "-t", "1"], "starts with the last picture"),
        (&["-i", "a.y4m", "-vf", "setpts=1/0"], "gets no time"),
        (&["-i", "a.y4m", "-vf", "tile=9000x9000"], "is too large"),
        (&["-i", "a.y4m", "-vf", "trim=x"], "is not a time"),
        (&["-i", "a.y4m", "-vf", "select=foo(n)"], "`select`"),
        (&["-i", "a.y4m", "-vf", "yadif=deint=interlaced"], "which pictures are interlaced"),
        (&["-i", "a.y4m", "-vf", "yadif=9"], "`9` is not known"),
    ] {
        let args = [&["-y"], args, &["-c:v", "h264", "out.mp4"]].concat();
        let (code, message) = folder.run(&args);
        assert_eq!(code, 2, "{args:?}: {message}");
        assert!(message.contains(reason), "{args:?}: {message}");
        assert!(!folder.0.join("out.mp4").exists(), "{args:?}");
    }
    let TrackKind::Video { width, .. } = folder.made(&["-i", "a.y4m"])[0].0.kind else {
        panic!("no pictures")
    };
    assert_eq!(width as usize, WIDTH);
}
