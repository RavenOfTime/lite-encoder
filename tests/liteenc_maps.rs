//! `liteenc` with `-map`: which streams go into the output, and in what order.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackId};
use lite_encoder::mux::MkvMuxer;

const H264: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
const H265_AAC: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const FLAC: &[u8] = include_bytes!("fixtures/x264-flac-late-64x48.mkv");

/// The track of a codec with its packets.
fn stream(mut demuxer: impl Demuxer, codec: Codec) -> (Track, Vec<Packet>) {
    let track = demuxer.tracks().iter().find(|track| track.codec == codec).unwrap().clone();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        if packet.track == track.id {
            packets.push(packet);
        }
    }
    (track, packets)
}

/// A Matroska file with H.264, AAC, H.265 and FLAC, in this order.
fn input() -> Vec<u8> {
    let mut streams = [
        stream(Mp4Demuxer::new(H264).unwrap(), Codec::H264),
        stream(Mp4Demuxer::new(H265_AAC).unwrap(), Codec::Aac),
        stream(Mp4Demuxer::new(H265_AAC).unwrap(), Codec::H265),
        stream(MkvDemuxer::new(FLAC).unwrap(), Codec::Flac),
    ];
    let mut packets = Vec::new();
    for (n, (track, own)) in streams.iter_mut().enumerate() {
        track.id = TrackId(n as u32 + 1);
        // By time, but every stream in its own order.
        let mut latest = Duration::ZERO;
        for mut packet in own.drain(..) {
            packet.track = track.id;
            latest = latest.max(packet.pts);
            packets.push((latest, packet));
        }
    }
    packets.sort_by_key(|(latest, _)| *latest);
    let mut file = Vec::new();
    let tracks = streams.map(|(track, _)| track).to_vec();
    let mut muxer = MkvMuxer::new(&mut file, tracks).unwrap();
    packets.iter().for_each(|(_, packet)| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    file
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-maps-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("in"), input()).unwrap();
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

    /// The codecs in a .mkv file made with these options, and how many packets
    /// each has.
    fn streams(&self, args: &str) -> Vec<(Codec, usize)> {
        let (code, message) = self.run(&format!("-y -i in {args} out.mkv"));
        assert_eq!(code, 0, "{args}: {message}");
        let file = std::fs::read(self.0.join("out.mkv")).unwrap();
        let mut demuxer = MkvDemuxer::new(&file).unwrap();
        let mut streams: Vec<_> =
            demuxer.tracks().iter().map(|track| (track.id, track.codec, 0)).collect();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            streams.iter_mut().find(|(id, ..)| *id == packet.track).unwrap().2 += 1;
        }
        streams.into_iter().map(|(_, codec, count)| (codec, count)).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn streams_are_copied_in_the_order_given() {
    let folder = Folder::new("copied");
    let all = folder.streams("-map 0");
    let codecs: Vec<Codec> = all.iter().map(|(codec, _)| *codec).collect();
    assert_eq!(codecs, [Codec::H264, Codec::Aac, Codec::H265, Codec::Flac]);
    for (maps, streams) in [
        ("-map 0", &[0, 1, 2, 3][..]),
        ("-map 0:v:0", &[0]),
        ("-map 0:a", &[1, 3]),
        ("-map 0:2", &[2]),
        ("-map 0 -map -0:a", &[0, 2]),
        ("-map 0:a:1 -map 0:v:1", &[3, 2]),
        ("-map 0:v -map 0:s? -map 0:a:7?", &[0, 2]),
        ("-map 0:s?", &[0, 1]),
        ("-map 0 -an", &[0, 2]),
        ("-map 0:a -map 0:v -vn", &[1, 3]),
    ] {
        let expected: Vec<_> = streams.iter().map(|&n| all[n]).collect();
        assert_eq!(folder.streams(maps), expected, "{maps}");
    }
}

/// As ffmpeg does.
#[test]
fn without_a_map_one_stream_of_each_kind_goes_along() {
    let folder = Folder::new("alone");
    let codecs = |args: &str| -> Vec<Codec> {
        folder.streams(args).into_iter().map(|(codec, _)| codec).collect()
    };
    // Where all are the same it is the first.
    assert_eq!(codecs(""), [Codec::H264, Codec::Aac]);
    let (_, message) = folder.run("-y -i in out.mkv");
    assert!(message.contains("taking stream 0:0 and 0:1; -map 0 takes all"), "{message}");
    assert_eq!(codecs("-an"), [Codec::H264]);
    assert_eq!(codecs("-vn"), [Codec::Aac]);
    // What the file marks to be played comes before that.
    let marked = "-map 0 -c copy -disposition:v:0 0 -disposition:a:0 0 -disposition:v:1 default \
                  -disposition:a:1 default";
    folder.streams(marked);
    std::fs::rename(folder.0.join("out.mkv"), folder.0.join("in")).unwrap();
    assert_eq!(codecs(""), [Codec::H265, Codec::Flac]);
    // The one in the first file is as good.
    std::fs::write(folder.0.join("other"), input()).unwrap();
    assert_eq!(codecs("-i other"), [Codec::H265, Codec::Flac]);
}

#[test]
fn the_first_chosen_video_is_the_one_converted() {
    let folder = Folder::new("converted");
    // The input has 16 pictures in the first and 25 in the second.
    let made = folder.streams("-map 0:a:1 -map 0:v:1 -c:v h264 -c:a flac");
    assert_eq!((made[0].0, made[1]), (Codec::Flac, (Codec::H264, 25)));
    let made = folder.streams("-map 0:v:0 -map 0:a:0 -c:v copy -c:a flac");
    assert_eq!((made[0], made[1].0, made.len()), ((Codec::H264, 16), Codec::Flac, 2));
    // Where there is one stream only.
    let (code, message) = folder.run("-i in -map 0:v:1 -c:v rawvideo -s 32x32 out.y4m");
    assert_eq!(code, 0, "{message}");
    let size = std::fs::metadata(folder.0.join("out.y4m")).unwrap().len();
    assert_eq!(size / (32 * 32 * 3 / 2), 25);
    let (code, message) = folder.run("-i in -map 0:a:1 -c copy out.flac");
    assert_eq!((code, message.contains("leaving out")), (0, false), "{message}");
}

#[test]
fn a_stream_that_cannot_be_read_only_matters_when_chosen() {
    let folder = Folder::new("unread");
    let mut file = input();
    let place = file.windows(6).position(|name| name == b"A_FLAC").unwrap();
    file[place..place + 6].copy_from_slice(b"A_NONE");
    std::fs::write(folder.0.join("in"), file).unwrap();
    let codecs = |args| folder.streams(args).iter().map(|(codec, _)| *codec).collect::<Vec<_>>();
    assert_eq!(codecs("-c copy"), [Codec::H264, Codec::Aac]);
    assert_eq!(codecs("-map 0:v:0 -map 0:a:0"), [Codec::H264, Codec::Aac]);
    assert_eq!(codecs("-map 0 -map -0:a:1"), [Codec::H264, Codec::Aac, Codec::H265]);
    for maps in ["-map 0:3", "-map 0:a", "-map 0"] {
        let (code, message) = folder.run(&format!("-i in {maps} -c copy no.mkv"));
        assert_eq!(code, 3, "{maps}: {message}");
        assert!(message.contains("A_NONE"), "{maps}: {message}");
    }
}

#[test]
fn a_map_that_chooses_nothing_is_refused() {
    let folder = Folder::new("refused");
    for (args, code, reason) in [
        ("-i in -map 0:v:2 out.mkv", 2, "2 video, 2 audio and 0 other"),
        ("-i in -map -0:a out.mkv", 2, "put `-map 0` in front"),
        ("-i in -map 0:a -an out.mkv", 3, "only what is left out"),
        ("-i in -map 0:v out.wav", 3, "`-map` chooses no sound"),
        ("-i in -map 0 -map 0:1 out.mkv", 3, "stream 0:1 again"),
        ("-i in -map x out.mkv", 2, "`-map`: `x` is not like"),
        ("-map 0 -i in out.mkv", 2, "`-map` goes after -i"),
    ] {
        let (got, message) = folder.run(args);
        assert_eq!(got, code, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
        assert!(!folder.0.join("out.mkv").exists() && !folder.0.join("out.wav").exists(), "{args}");
    }
}
