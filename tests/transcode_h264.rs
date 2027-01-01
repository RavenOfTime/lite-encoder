//! `liteenc -c:v h264`: every picture is there, on time and like its source,
//! and the options do what they say.

mod display_tools;

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use lite_encoder::codec::av1_decode::{Av1Decoder, Planes};
use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{
    Codec, Colour, Display, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use lite_encoder::mux::Mp4Muxer;

use display_tools::turned_fixture;

const AVC_AAC: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const HEVC_AAC: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const B_FRAMES: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
const WIDE_PIXELS: &[u8] = include_bytes!("fixtures/x264-aac-352x288-sar16x11.mp4");
const LATE_SOUND: &[u8] = include_bytes!("fixtures/x264-flac-late-64x48.mkv");
const VP9: &[u8] = include_bytes!("fixtures/mp4-vp9.mp4");
const AV1_OPUS: &[u8] = include_bytes!("fixtures/mp4-av1-opus.mp4");
const AV1_TEN_BIT: &[u8] = include_bytes!("fixtures/av1-inter-10bit-176x144.ivf");
const AV1_444: &[u8] = include_bytes!("fixtures/av1-inter-444-176x144.ivf");
const RATE_30: &[u8] = include_bytes!("fixtures/x264-352x288-p4x4-cabac.h264");

fn run(input: &[u8], args: &[&str], output: &str) -> (i32, String, Option<Vec<u8>>) {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let number = COUNT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("liteenc-h264-{}-{number}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input_path, output_path) = (dir.join("input"), dir.join(output));
    std::fs::write(&input_path, input).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input_path)
        .args(args)
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    let written = std::fs::read(&output_path).ok();
    std::fs::remove_dir_all(&dir).unwrap();
    let message = String::from_utf8_lossy(&run.stderr).into_owned();
    (run.status.code().expect("exit code"), message, written)
}

fn convert(input: &[u8], args: &[&str], output: &str) -> Vec<u8> {
    let (code, message, written) = run(input, args, output);
    assert_eq!(code, 0, "{args:?} {output}: {message}");
    written.expect("an output file")
}

fn refused(input: &[u8], args: &[&str], output: &str, code: i32) -> String {
    let (got, message, written) = run(input, args, output);
    assert_eq!(got, code, "{args:?} {output}: {message}");
    assert!(written.is_none(), "{args:?} {output} left a file");
    message.lines().next().unwrap_or_default().to_owned()
}

struct Streams {
    tracks: Vec<Track>,
    packets: Vec<Packet>,
}

impl Streams {
    fn new(file: &[u8]) -> Self {
        let mut demuxer: Box<dyn Demuxer> = if file.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
            Box::new(MkvDemuxer::new(file).unwrap())
        } else {
            Box::new(Mp4Demuxer::new(file).unwrap())
        };
        let mut packets = Vec::new();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            packets.push(packet);
        }
        Streams {
            tracks: demuxer.tracks().to_vec(),
            packets,
        }
    }

    fn video(&self) -> &Track {
        self.tracks.iter().find(|track| track.codec.is_video()).unwrap()
    }

    fn pictures(&self) -> impl Iterator<Item = &Packet> {
        let id = self.video().id;
        self.packets.iter().filter(move |packet| packet.track == id)
    }

    /// The times of the pictures from the first one, in the order shown.
    fn times(&self) -> Vec<Duration> {
        let mut times: Vec<Duration> = self.pictures().map(|packet| packet.pts).collect();
        times.sort();
        times.iter().map(|&time| time - times[0]).collect()
    }

    fn display(&self) -> (u32, u32, Display) {
        match self.video().kind {
            TrackKind::Video {
                width,
                height,
                display,
            } => (width, height, display),
            _ => unreachable!(),
        }
    }

    /// The H.264 parameter sets with start codes.
    fn sets(&self) -> Vec<u8> {
        avcc::annexb_parameter_sets(&self.video().extra_data).unwrap()
    }
}

/// The size and the luma samples of each decoded picture.
fn luma(file: &[u8]) -> ((usize, usize), Vec<Vec<u8>>) {
    let raw = convert(file, &["-an", "-c:v", "rawvideo"], "out.y4m");
    let end = raw.iter().position(|&byte| byte == b'\n').unwrap();
    let header = std::str::from_utf8(&raw[..end]).unwrap();
    let field = |name: char| -> usize {
        let field = header.split(' ').skip(1).find(|field| field.starts_with(name)).unwrap();
        field[1..].parse().unwrap()
    };
    let (width, height) = (field('W'), field('H'));
    let size = width * height + 2 * (width.div_ceil(2) * height.div_ceil(2));
    let frames = raw[end + 1..].chunks_exact(b"FRAME\n".len() + size);
    assert!(frames.remainder().is_empty());
    let pictures = frames.map(|frame| frame[6..6 + width * height].to_vec()).collect();
    ((width, height), pictures)
}

/// The lowest PSNR of all pictures, in dB.
fn worst_match(file: &[u8], source: &[u8]) -> f64 {
    let ((size, pictures), (source_size, expected)) = (luma(file), luma(source));
    assert_eq!((size, pictures.len()), (source_size, expected.len()));
    let psnr = |a: &Vec<u8>, b: &Vec<u8>| {
        let error: u64 = a.iter().zip(b).map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2)).sum();
        10.0 * (255.0 * 255.0 * a.len() as f64 / error.max(1) as f64).log10()
    };
    pictures.iter().zip(&expected).map(|(a, b)| psnr(a, b)).fold(f64::MAX, f64::min)
}

#[test]
fn every_picture_is_there_on_time_and_like_its_source() {
    for (input, output) in [
        (AVC_AAC, "out.mp4"),
        (AVC_AAC, "out.mkv"),
        (HEVC_AAC, "out.mp4"),
        (B_FRAMES, "out.mp4"),
        (B_FRAMES, "out.mkv"),
        (LATE_SOUND, "out.mp4"),
        (VP9, "out.mp4"),
        (AV1_OPUS, "out.mp4"),
        (AV1_OPUS, "out.mkv"),
    ] {
        let file = convert(input, &["-c:v", "h264", "-crf", "16", "-c:a", "aac"], output);
        let (made, source) = (Streams::new(&file), Streams::new(input));
        assert_eq!(made.video().codec, Codec::H264);
        assert_eq!(made.tracks.len(), source.tracks.len());
        assert!(made.tracks.iter().all(|t| matches!(t.codec, Codec::H264 | Codec::Aac)));

        let (times, expected) = (made.times(), source.times());
        assert_eq!(times.len(), expected.len());
        for (time, expected) in times.iter().zip(&expected) {
            assert!(time.abs_diff(*expected) <= Duration::from_millis(1), "{time:?} {expected:?}");
        }
        let worst = worst_match(&file, input);
        assert!(worst > 38.0, "{output}: {worst:.1} dB");
    }
}

/// The units of an AV1 IVF file, and an MP4 with them at 25 a second.
fn av1_mp4(ivf: &[u8]) -> (Vec<Vec<u8>>, Vec<u8>) {
    let mut units = Vec::new();
    let mut rest = &ivf[32..];
    while let Some((size, after)) = rest.split_first_chunk::<4>() {
        let (unit, after) = after[8..].split_at(u32::from_le_bytes(*size) as usize);
        units.push(unit.to_vec());
        rest = after;
    }
    // Behind the two bytes of a temporal delimiter comes the sequence header.
    let sequence = &units[0][2..][..2 + usize::from(units[0][3])];
    let track = Track {
        id: TrackId(1),
        codec: Codec::Av1,
        kind: TrackKind::Video {
            width: 176,
            height: 144,
            display: Display::default(),
        },
        extra_data: [&[0x81, 0, 0x0c, 0], sequence].concat(),
    };
    let mut file = Vec::new();
    let mut mux = Mp4Muxer::new(&mut file, vec![track]).unwrap();
    for (n, unit) in units.iter().enumerate() {
        let packet = Packet {
            track: TrackId(1),
            pts: Duration::from_millis(40 * n as u64),
            keyframe: n == 0,
            data: unit.clone().into(),
        };
        mux.write_packet(&packet).unwrap();
    }
    mux.finalize().unwrap();
    (units, file)
}

#[test]
fn ten_bit_pictures_become_eight_bit_without_steps() {
    let (units, file) = av1_mp4(AV1_TEN_BIT);
    let (_, pictures) = luma(&file);
    let mut decoder = Av1Decoder::new();
    let frames = units.iter().flat_map(|unit| decoder.decode(unit).unwrap());
    let mut count = 0;
    for (frame, picture) in frames.zip(&pictures) {
        count += 1;
        let Planes::Deep(planes) = &frame.planes else { panic!("10 bits") };
        let rows = planes[0].chunks(frame.strides[0]).take(144);
        let fine: Vec<i32> = rows.flat_map(|row| &row[..176]).map(|&s| i32::from(s)).collect();
        let differences = fine.iter().zip(picture).map(|(&fine, &made)| 4 * i32::from(made) - fine);
        assert!(differences.clone().all(|difference| difference.abs() < 4));
        // On average nothing gets darker or lighter, apart from the half step
        // between rounding and cutting off.
        let mean = f64::from(differences.sum::<i32>()) / fine.len() as f64;
        assert!(mean.abs() < 0.3, "{mean}");
    }
    assert_eq!((count, pictures.len()), (units.len(), units.len()));

    let message = refused(&av1_mp4(AV1_444).1, &["-c:v", "h264"], "out.mp4", 3);
    assert!(message.contains("4:4:4"), "{message}");
}

#[test]
fn turned_and_coloured_pictures_stay_so() {
    let source = turned_fixture();
    let (_, _, before) = Streams::new(&source).display();
    assert_eq!(before.rotation, Rotation::Clockwise90);
    for output in ["out.mp4", "out.mkv"] {
        let made = Streams::new(&convert(&source, &["-an", "-c:v", "h264"], output));
        let (width, height, display) = made.display();
        assert_eq!((width, height), (288, 352));
        assert_eq!((display.rotation, display.colour), (Rotation::None, before.colour));
        assert_ne!(display.colour, Colour::default());
        let sets = made.sets();
        assert_eq!(annexb::sps_dimensions(&sets), Some((288, 352)));
        assert_eq!(annexb::sps_colour(&sets), before.colour);
    }

    let made = Streams::new(&convert(WIDE_PIXELS, &["-an", "-c:v", "h264"], "out.mp4"));
    let shape = PixelAspect::new(16, 11).unwrap();
    assert_eq!(made.display().2.pixel_aspect, shape);
    assert_eq!(annexb::sps_pixel_aspect(&made.sets()), Some(shape));
}

#[test]
fn the_stream_states_its_frame_rate() {
    let rate = |input: &[u8], args: &[&str]| {
        let args = [&["-an", "-c:v", "h264"], args].concat();
        annexb::sps_frame_rate(&Streams::new(&convert(input, &args, "out.mp4")).sets())
    };
    assert_eq!(rate(RATE_30, &[]), Some(30));
    assert_eq!(rate(AVC_AAC, &[]), Some(25));
    assert_eq!(rate(AVC_AAC, &["-r", "50"]), Some(50));

    // The times count, not what the source's own stream states: 25 here.
    let source = Streams::new(AVC_AAC);
    let mut file = Vec::new();
    let mut mux = Mp4Muxer::new(&mut file, vec![source.video().clone()]).unwrap();
    for packet in source.pictures() {
        mux.write_packet(&Packet { pts: packet.pts / 2, ..packet.clone() }).unwrap();
    }
    mux.finalize().unwrap();
    assert_eq!(rate(&file, &[]), Some(50));
}

#[test]
fn the_options_set_size_and_key_pictures() {
    let make = |args: &[&str]| {
        let args = [&["-an", "-c:v", "h264"], args].concat();
        let streams = Streams::new(&convert(HEVC_AAC, &args, "out.mp4"));
        let size: usize = streams.pictures().map(|packet| packet.data.len()).sum();
        let keys: Vec<bool> = streams.pictures().map(|packet| packet.keyframe).collect();
        (size, keys, streams)
    };
    let (usual, keys, _) = make(&[]);
    assert_eq!(keys.iter().filter(|&&key| key).count(), 1);
    assert_eq!(make(&["-crf", "23"]).0, usual);
    assert!(make(&["-crf", "18"]).0 > usual);
    assert!(make(&["-crf", "35"]).0 < usual);
    assert!(make(&["-qp", "10"]).0 > 2 * make(&["-qp", "30"]).0);

    let (_, keys, _) = make(&["-g", "10"]);
    let at: Vec<usize> = (0..keys.len()).filter(|&n| keys[n]).collect();
    assert_eq!(at, [0, 10, 20]);

    // One second, so these are bits a second.
    for rate in [200_000, 600_000] {
        let bits = 8 * make(&["-b:v", &rate.to_string()]).0;
        assert!(bits.abs_diff(rate) < rate / 4, "{bits} for {rate}");
    }
    let limited = make(&["-crf", "10", "-maxrate", "200k", "-bufsize", "100k"]).0;
    assert!(8 * limited <= 300_000, "{limited} bytes");

    for (name, profile) in [("baseline", 66), ("main", 77), ("high", 100)] {
        assert_eq!(make(&["-profile:v", name]).2.sets()[5], profile);
    }
    assert_ne!(make(&["-preset", "veryfast"]).0, usual);
}

#[test]
fn what_cannot_be_done_is_refused_by_name() {
    for (input, args, output, code, reason) in [
        (AVC_AAC, &["-an", "-c:v", "h264"][..], "out.webm", 3, "cannot write h264 into webm"),
        (AVC_AAC, &["-map", "0", "-c:v", "h264"], "out.wav", 3, "wav format only holds sound"),
        (AVC_AAC, &["-c:v", "theora"], "out.mp4", 3, "no theora encoder"),
        (
            AVC_AAC,
            &["-c:v", "h264", "-b:v", "2M", "-maxrate", "1M", "-bufsize", "1M"],
            "out.mp4",
            3,
            "above the limit",
        ),
    ] {
        let message = refused(input, args, output, code);
        assert!(message.contains(reason), "{args:?} {output}: {message}");
    }
}

#[cfg(feature = "av1")]
#[test]
fn av1_has_a_quality_but_none_of_the_h264_options() {
    let size = |quality| {
        let args = ["-an", "-c:v", "av1", "-t", "0.2", "-crf", quality];
        convert(AVC_AAC, &args, "out.mkv").len()
    };
    let (good, poor) = (size("20"), size("60"));
    assert!(good > 2 * poor, "{good} {poor}");
    let args = ["-an", "-c:v", "av1", "-t", "0.2", "-refs", "2"];
    let (code, message, _) = run(AVC_AAC, &args, "out.mkv");
    assert_eq!(code, 0, "{message}");
    assert!(message.contains("`-refs` is for H.264"), "{message}");
}

#[cfg(not(feature = "av1"))]
#[test]
fn av1_needs_its_feature() {
    let message = refused(AVC_AAC, &["-c:v", "av1"], "out.mkv", 3);
    assert!(message.contains("--features av1"), "{message}");
}

#[test]
fn an_mp4_can_have_its_index_in_front() {
    let args = ["-c:v", "h264", "-c:a", "aac"];
    let usual = convert(HEVC_AAC, &args, "out.mp4");
    let args = [&args[..], &["-movflags", "+faststart"]].concat();
    let fast = convert(HEVC_AAC, &args, "out.mp4");
    let place = |file: &[u8], name: &[u8]| file.windows(4).position(|b| b == name).unwrap();
    assert!(place(&usual, b"mdat") < place(&usual, b"moov"));
    assert!(place(&fast, b"moov") < place(&fast, b"mdat"));
    assert_eq!(usual.len(), fast.len());
    let (usual, fast) = (Streams::new(&usual), Streams::new(&fast));
    assert_eq!(usual.packets.len(), fast.packets.len());
    for (a, b) in usual.packets.iter().zip(&fast.packets) {
        assert!((a.track, a.pts, a.keyframe, &a.data) == (b.track, b.pts, b.keyframe, &b.data));
    }
    let message = refused(HEVC_AAC, &["-movflags", "faststart"], "out.mkv", 3);
    assert!(message.contains("-movflags"), "{message}");
}
