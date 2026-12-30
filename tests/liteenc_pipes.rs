//! `liteenc` reading what a shell connects to it, and writing to that.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::fs::File;
use std::io::Write;
use std::process::{Command, Stdio};

use lite_encoder::codec::flac::FlacReader;
use lite_encoder::demux::{
    AdtsDemuxer, AnnexBDemuxer, Demuxer, FlacDemuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer,
    WavDemuxer,
};
use lite_encoder::media::{Packet, TrackKind};

const FILM: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const VP9: &[u8] = include_bytes!("fixtures/mp4-vp9.mp4");
const MP3: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.mp3");
const FLAC: &[u8] = include_bytes!("fixtures/flac-s16-stereo-c8.flac");

/// What `liteenc` writes when `input` is piped into it. Its output is a pipe,
/// or `file` if there is one.
fn run(args: &str, input: &[u8], file: Option<File>) -> (Vec<u8>, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .args(args.split_whitespace())
        .stdin(Stdio::piped())
        .stdout(file.map_or_else(Stdio::piped, Stdio::from))
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    std::thread::scope(|scope| {
        // It may stop before it has read everything.
        scope.spawn(move || drop(stdin.write_all(input)));
        let run = child.wait_with_output().unwrap();
        let message = String::from_utf8(run.stderr).unwrap();
        assert!(run.status.success(), "{args}: {message}");
        (run.stdout, message)
    })
}

/// The same with a file at the end.
fn run_into_file(args: &str, input: &[u8], name: &str) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!("liteenc-pipes-{}-{name}", std::process::id()));
    run(&format!("{args} -y {}", path.display()), input, None);
    let data = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    data
}

fn packets(mut demuxer: impl Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

fn samples(packets: &[Packet]) -> Vec<u8> {
    packets.iter().flat_map(|packet| packet.data.to_vec()).collect()
}

#[test]
fn files_written_from_front_to_back_are_the_same_in_a_pipe() {
    for format in ["mpegts", "mp4", "mp4 -movflags frag_keyframe", "h264"] {
        let args = format!("-i pipe:0 -c copy -f {format}");
        let (piped, _) = run(&format!("{args} -"), FILM, None);
        let written = run_into_file(&args, FILM, "film");
        assert!(!piped.is_empty());
        assert!(piped == written, "{format}");
    }
}

/// Going back to the start is what a pipe can't do.
#[test]
fn matroska_in_a_pipe_has_no_index() {
    const CUES: &[u8] = &[0x1C, 0x53, 0xBB, 0x6B];
    let args = "-i pipe:0 -c copy -f matroska";
    let (piped, _) = run(&format!("{args} -"), FILM, None);
    let written = run_into_file(args, FILM, "film.mkv");
    let has_index = |file: &[u8]| file.windows(4).any(|bytes| bytes == CUES);
    assert!(has_index(&written) && !has_index(&piped));
    let (piped, written) = [&piped, &written].map(|file| packets(MkvDemuxer::new(file).unwrap())).into();
    assert_eq!(samples(&piped), samples(&written));
    assert!(piped.iter().zip(&written).all(|(one, other)| one.pts == other.pts));
}

#[test]
fn one_can_feed_the_next() {
    let (stream, _) = run("-i - -c copy -f mpegts -", FILM, None);
    let (film, _) = run("-i pipe: -c copy -f matroska pipe:1", &stream, None);
    let (about, _) = run("probe -", &film, None);
    let about = String::from_utf8(about).unwrap();
    assert!(about.contains("h264") && about.contains("aac"), "{about}");
}

#[test]
fn wav_in_a_pipe_lasts_until_its_end() {
    let (piped, _) = run("-i - -f wav -", FLAC, None);
    let written = run_into_file("-i - -f wav", FLAC, "sound.wav");
    assert_eq!(piped[4..8], [0xff; 4]);
    let expected = samples(&packets(WavDemuxer::new(&written).unwrap()));
    assert!(!expected.is_empty());
    assert!(samples(&packets(WavDemuxer::new(&piped).unwrap())) == expected);
}

#[test]
fn flac_in_a_pipe_says_that_its_length_is_unknown() {
    let (piped, _) = run("-i - -c copy -f flac -", FLAC, None);
    let mut reader = FlacReader::new(&piped).unwrap();
    let info = reader.stream_info();
    assert_eq!((info.total_samples, info.md5), (0, [0; 16]));
    assert_eq!((info.min_frame_size, info.max_frame_size), (0, 0));
    while reader.next_block().unwrap().is_some() {}
    let source = packets(FlacDemuxer::new(FLAC).unwrap());
    let copy = packets(FlacDemuxer::new(&piped).unwrap());
    assert!(samples(&copy) == samples(&source));
}

#[test]
fn mp3_in_a_pipe_has_its_frames_and_no_more() {
    let (piped, _) = run("-i - -c copy -f mp3 -", MP3, None);
    let source = packets(MpegAudioDemuxer::new(MP3).unwrap());
    assert!(piped == samples(&source));
}

/// As with `>>`, or a group of commands with one output.
#[test]
fn what_an_output_holds_already_stays() {
    let path = std::env::temp_dir().join(format!("liteenc-pipes-{}-group", std::process::id()));
    let mut file = File::create(&path).unwrap();
    file.write_all(b"before").unwrap();
    let (_, message) = run("-i - -f wav -", FLAC, Some(file.try_clone().unwrap()));
    file.write_all(b"after").unwrap();
    let written = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let (piped, _) = run("-i - -f wav -", FLAC, None);
    assert!(written == [b"before", &piped[..], b"after"].concat(), "{message}");
}

/// Files that are one track's frames take that track of a film, without being
/// told to leave out the rest.
#[test]
fn bare_streams_come_out_of_a_film() {
    let same = |args: &str, input: &[u8]| {
        let (data, message) = run(args, input, None);
        assert!(!message.contains("taking stream"), "{args}: {message}");
        data
    };
    let film = packets(Mp4Demuxer::new(FILM).unwrap());
    let pictures = same("-i - -f h264 -", FILM);
    let read = packets(AnnexBDemuxer::new(&pictures, 30).unwrap());
    let keys = |packets: &[Packet]| packets.iter().map(|p| p.keyframe).collect::<Vec<_>>();
    let expected: Vec<Packet> = film.iter().filter(|p| p.track.0 == 1).cloned().collect();
    assert_eq!(keys(&read), keys(&expected));
    // Encoded ones too.
    let encoded = same("-i - -c:v h264 -f h264 pipe:", FILM);
    assert_eq!(packets(AnnexBDemuxer::new(&encoded, 30).unwrap()).len(), expected.len());

    let sound = same("-i - -f adts -", FILM);
    let read = packets(AdtsDemuxer::new(&sound).unwrap());
    let expected: Vec<Packet> = film.iter().filter(|p| p.track.0 == 2).cloned().collect();
    assert!(samples(&read) == samples(&expected));
    assert!(same("-i - -f wav -", FILM).starts_with(b"RIFF"));

    for file in [&include_bytes!("fixtures/mp4-av1-opus.mp4")[..], VP9] {
        let ivf = same("-i - -f ivf -", file);
        let mut expected = packets(Mp4Demuxer::new(file).unwrap());
        expected.retain(|packet| packet.track.0 == 1);
        // And back into a file with everything around it.
        let mp4 = same("-i - -c copy -f mp4 -", &ivf);
        let read = packets(Mp4Demuxer::new(&mp4).unwrap());
        assert!(samples(&read) == samples(&expected));
        assert_eq!(keys(&read), keys(&expected));
        // A file starts with its first picture.
        let times = |packets: &[Packet]| {
            packets.iter().map(|p| p.pts - packets[0].pts).collect::<Vec<_>>()
        };
        assert_eq!(times(&read), times(&expected));
    }
}

#[test]
fn raw_pictures_go_out_and_in_again() {
    const SIZE: usize = 352 * 288;
    let raw = |args: &str, input: &[u8]| run(args, input, None).0;
    let yuv = raw("-i - -f rawvideo -", FILM);
    assert_eq!(yuv.len(), 25 * SIZE * 3 / 2);
    // Y4M has the same pictures between its lines.
    let y4m = raw("-i - -f y4m -", FILM);
    assert_eq!(y4m[y4m.len() - SIZE * 3 / 2..], yuv[24 * SIZE * 3 / 2..]);
    assert!(raw("-i - -f rawvideo -", &y4m) == yuv);
    let is = "-f rawvideo -s 352x288 -framerate 30000/1001";
    assert!(raw(&format!("{is} -i - -f rawvideo -"), &yuv) == yuv);
    // Encoded pictures are the same whichever way they come.
    let encoded = |input: &[u8]| {
        raw("-i - -f rawvideo -", &raw("-i - -c:v h264 -f h264 -", input))
    };
    assert!(encoded(&y4m) == encoded(FILM));

    let film = raw(&format!("{is} -i - -c:v h264 -f matroska -"), &yuv);
    let times: Vec<_> = packets(MkvDemuxer::new(&film).unwrap()).iter().map(|p| p.pts).collect();
    assert_eq!(times.len(), 25);
    assert_eq!(times.iter().max().unwrap().as_millis(), 801);

    // The colours come back from every other layout.
    let distance = |one: &[u8], other: &[u8]| {
        assert_eq!(one.len(), other.len());
        let sum: u64 = one.iter().zip(other).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
        sum as f64 / one.len() as f64
    };
    for (format, bytes) in
        [("rgb24", 3.0), ("bgr24", 3.0), ("rgba", 4.0), ("nv12", 1.5), ("yuv444p", 3.0)]
    {
        let other = raw(&format!("-i - -pix_fmt {format} -f rawvideo -"), FILM);
        assert_eq!(other.len() as f64, 25.0 * SIZE as f64 * bytes, "{format}");
        let again = raw(&format!("{is} -pix_fmt {format} -i - -pix_fmt {format} -f rawvideo -"), &other);
        assert!(distance(&again, &other) < 1.5, "{format}: {}", distance(&again, &other));
    }
}

#[test]
fn bare_samples_go_out_and_in_again() {
    let raw = |args: &str, input: &[u8]| run(args, input, None).0;
    let wav = raw("-i - -c:a pcm_s16le -f wav -", FLAC);
    let bare = raw("-i - -f s16le -", FLAC);
    assert!(samples(&packets(WavDemuxer::new(&wav).unwrap())) == bare);
    let TrackKind::Audio { sample_rate, channels } =
        FlacDemuxer::new(FLAC).unwrap().tracks()[0].kind
    else {
        panic!("no sound")
    };
    let is = format!("-f s16le -ar {sample_rate} -ac {channels}");
    assert!(raw(&format!("{is} -i - -f wav -"), &bare) == wav);
    let floats = raw("-i - -f f32le -", FLAC);
    assert_eq!(floats.len(), 2 * bare.len());
    let is = is.replace("s16le", "f32le");
    assert!(raw(&format!("{is} -i - -f s16le -"), &floats) == bare);
}

/// A pipe whose other end is closed already, as after `| head -1`.
fn unread() -> Stdio {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    writer.into()
}

#[test]
fn a_reader_that_has_seen_enough_is_no_error() {
    let film = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/x264-aac-352x288.mp4");
    for args in [&["--help"][..], &["-version"], &["formats"], &["probe", film]] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        let run = command.args(args).stdout(unread()).stderr(Stdio::piped()).output().unwrap();
        let message = String::from_utf8(run.stderr).unwrap();
        assert!(run.status.success() && message.is_empty(), "{args:?}: {} {message}", run.status);
    }
}

#[test]
fn a_film_is_finished_even_if_nobody_reads_the_messages() {
    let film = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/x264-aac-352x288.mp4");
    let path = std::env::temp_dir().join(format!("liteenc-pipes-{}-unread.mkv", std::process::id()));
    let mut command = Command::new(env!("CARGO_BIN_EXE_liteenc"));
    command.args(["-y", "-i", film, "-frames:v", "5"]).arg(&path);
    let run = command.stderr(unread()).status().unwrap();
    assert!(run.success(), "{run}");
    let data = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(!packets(MkvDemuxer::new(&data).unwrap()).is_empty());
    // What is wrong with the arguments is in the exit code too.
    let wrong = Command::new(env!("CARGO_BIN_EXE_liteenc")).arg("-nonsense").stderr(unread()).status().unwrap();
    assert_eq!(wrong.code(), Some(2));
}
