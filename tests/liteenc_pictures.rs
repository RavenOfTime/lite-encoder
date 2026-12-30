//! `liteenc` with picture files: numbered ones into a video, a video into
//! numbered ones, one still, and GIF in both directions.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use lite_encoder::codec::gif::GifReader;
use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::demux::images::StillImage;
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, TrackKind};

const VIDEO: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("in.mp4"), VIDEO).unwrap();
        Folder(path)
    }

    /// The exit code and the message of `liteenc`, run in the folder.
    fn run(&self, args: &str) -> (i32, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split(' '))
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        (run.status.code().expect("exit code"), message)
    }

    fn make(&self, args: &str) {
        let (code, message) = self.run(args);
        assert_eq!(code, 0, "{args}: {message}");
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// The names of the files that end with `ending`, in order.
    fn names(&self, ending: &str) -> Vec<String> {
        let files = std::fs::read_dir(&self.0).unwrap();
        let mut names: Vec<String> = files
            .map(|file| file.unwrap().file_name().into_string().unwrap())
            .filter(|name| Path::new(name).extension().is_some_and(|e| e == ending))
            .collect();
        names.sort();
        names
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The codec, the size, the times of the pictures in the order they are shown,
/// and the setup data of an MP4 file.
fn pictures(file: &[u8]) -> (Codec, (u32, u32), Vec<Duration>, Vec<u8>) {
    let mut demuxer = Mp4Demuxer::new(file).unwrap();
    let track = demuxer.tracks()[0].clone();
    let TrackKind::Video { width, height, .. } = track.kind else {
        panic!("no video track");
    };
    let mut times = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        times.push(packet.pts);
    }
    // Packets come in decoding order: a B picture after the one shown behind it.
    times.sort_unstable();
    (track.codec, (width, height), times, track.extra_data)
}

#[test]
fn a_video_becomes_numbered_pictures_and_a_video_again() {
    let folder = Folder::new("numbered");
    folder.make("-i in.mp4 -an shot%03d.png");
    let names = folder.names("png");
    assert_eq!((names.len(), names[0].as_str()), (25, "shot001.png"));
    assert_eq!(StillImage::decode(&folder.read(&names[24])).unwrap().size(), (352, 288));

    folder.make("-framerate 50 -start_number 6 -i shot%03d.png -c:v h264 out.mp4");
    let (codec, size, times, setup) = pictures(&folder.read("out.mp4"));
    assert_eq!((codec, size), (Codec::H264, (352, 288)));
    let expected: Vec<Duration> = (0..20).map(|n| Duration::from_millis(20 * n)).collect();
    assert_eq!(times, expected);
    let sets = avcc::annexb_parameter_sets(&setup).unwrap();
    assert_eq!(annexb::sps_frame_rate(&sets), Some(50));
    // Pictures have no YUV matrix of their own; the video says which it got.
    let colour = annexb::sps_colour(&sets);
    assert_eq!((colour.matrix, colour.full_range), (1, Some(false)));
}

#[test]
fn one_picture_can_be_taken_and_repeated() {
    let folder = Folder::new("still");
    folder.make("-i in.mp4 -an -frames:v 1 -q:v 3 still.jpg");
    assert_eq!(folder.names("jpg"), ["still.jpg"]);
    folder.make("-loop 1 -framerate 10 -i still.jpg -frames:v 15 -c:v h264 out.mp4");
    let (_, _, times, _) = pictures(&folder.read("out.mp4"));
    assert_eq!((times.len(), times[14]), (15, Duration::from_millis(1400)));
}

#[test]
fn a_gif_is_made_and_read() {
    let folder = Folder::new("gif");
    folder.make("-i in.mp4 -an -r 5 out.gif");
    let file = folder.read("out.gif");
    let mut reader = GifReader::new(&file).unwrap();
    let mut starts = Vec::new();
    while let Some(frame) = reader.next_frame().unwrap() {
        starts.push(frame.start);
    }
    assert_eq!(starts, [0, 200, 400, 600, 800].map(Duration::from_millis));
    folder.make("-i out.gif -c:v h264 out.mp4");
    let (codec, size, times, _) = pictures(&folder.read("out.mp4"));
    assert_eq!((codec, size, times), (Codec::H264, (352, 288), starts));
}

#[test]
fn what_makes_no_sense_with_pictures_is_refused() {
    let folder = Folder::new("refused");
    folder.make("-i in.mp4 -an -frames:v 2 a%d.png");
    for (args, code, reason) in [
        ("-loop 1 -i a1.png -c:v h264 out.mp4", 2, "-frames:v"),
        ("-start_number 2 -i in.mp4 out.mkv", 2, "-start_number"),
        ("-i in.mp4 -an a%d.png", 4, "a1.png"),
    ] {
        let (got, message) = folder.run(args);
        assert_eq!(got, code, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
        assert!(folder.names("mkv").is_empty());
    }
}

/// Files of bare pictures have no times. Where some are missing in the input others
/// stand in for them, as in ffmpeg, and the film stays as long as it is.
#[test]
fn gaps_are_filled_where_there_are_no_times() {
    let folder = Folder::new("pictures-gaps");
    // 25 pictures but for five of them.
    folder.make(
        "-i in.mp4 -an -vf select='not(between(n,7,9)+eq(n,14)+eq(n,20))',scale=48:32 -c:v h264 gaps.mp4",
    );
    let (_, _, times, _) = pictures(&folder.read("gaps.mp4"));
    assert_eq!(times.len(), 20);
    let size = 48 * 32 * 3 / 2;
    let count = |how: &str| {
        folder.make(&format!("-y -i gaps.mp4 {how} out.yuv"));
        folder.read("out.yuv").len() / size
    };
    assert_eq!([count("-an"), count("-fps_mode vfr"), count("-vsync passthrough")], [25, 20, 20]);
    assert_eq!([count("-t 0.5"), count("-frames:v 10")], [13, 10]);
    let raw = folder.read("out.yuv");
    let shown: Vec<&[u8]> = raw.chunks_exact(size).collect();
    // The sixth is there for the three behind it, and the first is not.
    assert!(shown[6] == shown[7] && shown[6] == shown[9] && shown[5] != shown[6]);
    folder.make("-i gaps.mp4 p%d.png");
    folder.make("-i gaps.mp4 -fps_mode vfr q%d.bmp");
    assert_eq!((folder.names("png").len(), folder.names("bmp").len()), (25, 20));
    // One that has times takes them as they are, unless told otherwise.
    folder.make("-i gaps.mp4 -c:v h264 same.mp4");
    folder.make("-i gaps.mp4 -c:v h264 -fps_mode cfr even.mp4");
    let count = |name: &str| pictures(&folder.read(name)).2.len();
    assert_eq!((count("same.mp4"), count("even.mp4")), (20, 25));
}

/// Several pictures are encoded at the same time, and written in their order.
#[test]
fn the_number_of_threads_changes_no_file() {
    let folder = Folder::new("picture-threads");
    let small = "-an -frames:v 9 -vf scale=48:40";
    for (threads, name) in [("1", "one"), ("2", "two"), ("7", "seven"), ("0", "all")] {
        for output in ["png", "bmp", "jpg", "webp"] {
            let options = format!("-y -threads {threads} -i in.mp4 {small}");
            folder.make(&format!("{options} {name}%02d.{output}"));
        }
        for (options, ending) in [
            ("-r 10", "gif"),
            ("-c:v mjpeg", "mkv"),
            ("-c:v png", "avi"),
            ("-f rawvideo -pix_fmt rgb24", "raw"),
        ] {
            let options = format!("-threads {threads} -i in.mp4 {small} {options}");
            folder.make(&format!("{options} {name}.{ending}"));
        }
    }
    for ending in ["png", "bmp", "jpg", "webp", "gif", "avi", "mkv", "raw"] {
        let of = |name: &str| -> Vec<Vec<u8>> {
            let names = folder.names(ending).into_iter().filter(|file| file.starts_with(name));
            names.map(|file| folder.read(&file)).collect()
        };
        let alone = of("one");
        assert!(!alone.is_empty(), "{ending}");
        for name in ["two", "seven", "all"] {
            assert!(of(name) == alone, "{ending} with {name} threads");
        }
    }
}
