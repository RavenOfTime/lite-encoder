//! `liteenc` writing VP8: every container it can be in, the options that libvpx's
//! commands have, and times that stay those of the source.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use lite_encoder::codec::vp8::frontend::Frontend;
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::demux::{AviDemuxer, Demuxer, MkvDemuxer};
use lite_encoder::media::{Codec, Packet, TrackKind};

/// 24 small pictures at 25 a second, with a cut among them.
const SIZE: (usize, usize) = (96, 64);
const PICTURES: usize = 24;
const CUT: usize = 14;

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Diagonal stripes that drift, and rings after the cut.
fn sample(index: usize, plane: usize, x: usize, y: usize) -> u8 {
    let (x, y) = if plane == 0 { (x, y) } else { (2 * x, 2 * y) };
    if index >= CUT {
        let (x, y) = ((x + index) as i32 - 50, y as i32 - 30);
        return (200 - (x * x + y * y) / 24 % 150) as u8;
    }
    let x = x + 2 * index;
    let stripes = ((x * 3 + y * 2) % 64) as u8;
    40 * plane as u8 + 60 + stripes + if (x / 16 + y / 16).is_multiple_of(2) { 30 } else { 0 }
}

fn clip() -> Vec<u8> {
    let (width, height) = SIZE;
    let mut data = format!("YUV4MPEG2 W{width} H{height} F25:1 Ip A1:1 C420jpeg\n").into_bytes();
    for index in 0..PICTURES {
        data.extend(b"FRAME\n");
        for (plane, half) in [(0, 1), (1, 2), (2, 2)] {
            for y in 0..height / half {
                data.extend((0..width / half).map(|x| sample(index, plane, x, y)));
            }
        }
    }
    data
}

/// Runs `liteenc -i clip.y4m OPTIONS OUTPUT` in a folder of its own. The result is
/// what it said, and the file unless it was refused.
fn liteenc(options: &[&str], output: &str) -> (String, Option<Vec<u8>>) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let name = format!("liteenc-vp8-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
    let dir = TempDir(std::env::temp_dir().join(name));
    std::fs::create_dir_all(&dir.0).expect("create temp dir");
    let input = dir.0.join("clip.y4m");
    std::fs::write(&input, clip()).expect("write input");
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input)
        .args(options)
        .arg(dir.0.join(output))
        .output()
        .expect("run liteenc");
    let said = String::from_utf8_lossy(&run.stderr).into_owned();
    let file = std::fs::read(dir.0.join(output)).ok().filter(|_| run.status.success());
    (said, file)
}

fn converted(options: &[&str], output: &str) -> Vec<u8> {
    let (said, file) = liteenc(options, output);
    assert!(!said.contains("changes nothing"), "{options:?}: {said}");
    file.unwrap_or_else(|| panic!("{options:?} {output}: {said}"))
}

fn video_of(mut demuxer: Box<dyn Demuxer>) -> Vec<Packet> {
    let tracks = demuxer.tracks();
    assert_eq!((tracks.len(), tracks[0].codec), (1, Codec::Vp8));
    let TrackKind::Video { width, height, .. } = tracks[0].kind else { panic!("no video") };
    assert_eq!((width as usize, height as usize), SIZE);
    std::iter::from_fn(|| demuxer.read_packet().expect("a sound file")).collect()
}

fn webm(file: &[u8]) -> Vec<Packet> {
    video_of(Box::new(MkvDemuxer::new(file).expect("a WebM file")))
}

/// How many of the packets show nothing.
fn hidden(packets: &[Packet]) -> usize {
    // The bit after the version, in the first byte.
    packets.iter().filter(|packet| packet.data[0] & 0x10 == 0).count()
}

/// Every picture of the source once, at its time and close to it. In between there
/// may be packets that show nothing.
fn check(packets: &[Packet]) {
    assert_eq!(packets.len() - hidden(packets), PICTURES);
    assert!(packets[0].keyframe);
    let mut decoder = Frontend::with_threads(1);
    let mut last = Duration::ZERO;
    let shown = packets.iter().filter_map(|packet| {
        assert!(packet.pts >= last, "{:?} after {last:?}", packet.pts);
        last = packet.pts;
        let mut frames = decoder.decode_packet(&packet.data, packet.pts).expect("a good stream");
        assert_eq!(frames.len(), 1 - hidden(std::slice::from_ref(packet)));
        frames.pop()
    });
    for (index, frame) in shown.enumerate() {
        let off = frame.pts.abs_diff(Duration::from_millis(40 * index as u64));
        assert!(off < Duration::from_millis(1), "{index}: {:?}", frame.pts);
        for (plane, half) in [(0, 1), (1, 2), (2, 2)] {
            let (width, height) = (SIZE.0 / half, SIZE.1 / half);
            let rows = frame.planes[plane].chunks(frame.strides[plane]).take(height);
            let errors = rows.enumerate().flat_map(|(y, row)| {
                row[..width].iter().enumerate().map(move |(x, &got)| f64::from(got.abs_diff(sample(index, plane, x, y))))
            });
            let error = errors.map(|error| error * error).sum::<f64>() / (width * height) as f64;
            assert!(error < 80.0, "picture {index}, plane {plane}: {error}");
        }
    }
}

#[test]
fn every_container_gets_the_same_stream() {
    let named = ["-c:v", "libvpx"];
    let packets = webm(&converted(&named, "out.webm"));
    check(&packets);
    assert!(hidden(&packets) > 0);
    for (output, options) in [("out.ivf", &["-c:v", "vp8", "-preset", "medium"][..]), ("out.mkv", &named)] {
        let file = converted(options, output);
        let demuxer: Box<dyn Demuxer> = match output {
            "out.ivf" => Box::new(IvfReader::new(&file[..]).expect("an IVF file")),
            _ => Box::new(MkvDemuxer::new(&file).expect("an MKV file")),
        };
        let other = video_of(demuxer);
        assert_eq!(other.len(), packets.len(), "{output}");
        for (a, b) in other.iter().zip(&packets) {
            assert_eq!((&a.data, a.keyframe), (&b.data, b.keyframe), "{output}");
            assert!(a.pts.abs_diff(b.pts) < Duration::from_millis(1), "{output}: {:?} {:?}", a.pts, b.pts);
        }
    }
}

/// An AVI file has one time for each packet, so all of them have to show something.
#[test]
fn nothing_is_hidden_where_it_cannot_be() {
    let file = converted(&["-c:v", "vp8"], "out.avi");
    let packets = video_of(Box::new(AviDemuxer::new(&file).expect("an AVI file")));
    check(&packets);
    assert_eq!(hidden(&packets), 0);
    let packets = webm(&converted(&["-c:v", "vp8", "-auto-alt-ref", "0"], "out.webm"));
    check(&packets);
    assert_eq!(hidden(&packets), 0);
}

#[test]
fn key_pictures_are_where_they_are_asked_for() {
    let keys = |options: &[&str]| -> Vec<usize> {
        let packets = webm(&converted(&[&["-c:v", "vp8"], options].concat(), "out.webm"));
        check(&packets);
        let shown = packets.iter().filter(|packet| hidden(std::slice::from_ref(packet)) == 0);
        shown.enumerate().filter_map(|(index, packet)| packet.keyframe.then_some(index)).collect()
    };
    assert_eq!(keys(&[]), [0, CUT]);
    assert_eq!(keys(&["-g", "8", "-preset", "veryfast"]), [0, 8, CUT, 22]);
    assert_eq!(keys(&["-force_key_frames", "0.4", "-sc_threshold", "0", "-cpu-used", "5"]), [0, 10]);
}

#[test]
fn the_size_follows_the_options() {
    let size = |options: &[&str]| {
        let packets = webm(&converted(&[options, &["-c:v", "libvpx"]].concat(), "out.webm"));
        assert_eq!(packets.len() - hidden(&packets), PICTURES, "{options:?}");
        packets.iter().map(|packet| packet.data.len()).sum::<usize>()
    };
    let fine = size(&["-crf", "20", "-b:v", "0", "-cpu-used", "4"]);
    assert!(2 * fine > 3 * size(&["-crf", "50", "-cpu-used", "4"]));
    // No more than the rate, whatever the quality.
    let rate = (fine * 8 * 25 / PICTURES / 2).to_string();
    assert!(size(&["-crf", "20", "-b:v", &rate, "-cpu-used", "4"]) < fine * 6 / 10);
    // The bounds of the quantizers hold, and leave only one here.
    assert_eq!(size(&["-qmin", "40", "-qmax", "40"]), size(&["-qmin", "40", "-qmax", "40", "-crf", "20"]));
    // A command as people write it for libvpx.
    let line = "-quality good -cpu-used 0 -b:v 600k -qmin 10 -qmax 42 -maxrate 900k -bufsize 1200k -threads 8 \
                -slices 4 -auto-alt-ref 1 -lag-in-frames 16 -pix_fmt yuv420p";
    size(&line.split_whitespace().collect::<Vec<_>>());
    size(&["-deadline", "realtime", "-cpu-used", "8"]);
}

/// Cutting on the way in, another size and another frame rate change what the
/// encoder gets, not how it works.
#[test]
fn filters_go_with_it() {
    let file = converted(&["-c:v", "vp8", "-vf", "scale=66:50", "-r", "12.5", "-deadline", "realtime"], "out.webm");
    let mut demuxer = MkvDemuxer::new(&file).expect("a WebM file");
    let TrackKind::Video { width, height, .. } = demuxer.tracks()[0].kind else { panic!("no video") };
    assert_eq!((width, height), (66, 50));
    let packets: Vec<Packet> = std::iter::from_fn(|| demuxer.read_packet().expect("a sound file")).collect();
    assert_eq!(packets.len() - hidden(&packets), PICTURES / 2);
}

#[test]
fn what_does_not_go_together_is_said() {
    let (said, _) = liteenc(&["-c:v", "vp8", "-refs", "3"], "out.webm");
    assert!(said.contains("`-refs`") && said.contains("changes nothing in vp8"), "{said}");
    let (said, _) = liteenc(&["-c:v", "vp8", "-tile-columns", "2"], "out.webm");
    assert!(said.contains("`-tile-columns` changes nothing in vp8"), "{said}");
    let (said, _) = liteenc(&["-c:v", "vp9", "-auto-alt-ref", "0"], "out.webm");
    assert!(said.contains("`-auto-alt-ref` changes nothing in vp9"), "{said}");
    let (said, file) = liteenc(&["-c:v", "vp8"], "out.ts");
    assert!(file.is_none() && said.contains("cannot write vp8 into"), "{said}");
}
