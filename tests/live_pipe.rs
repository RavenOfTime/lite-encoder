//! Inputs that come through a pipe and are not over yet: what demuxers read
//! from them, and that `liteenc` writes while it still waits for more.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use lite_encoder::demux::{
    Demuxer, FlvDemuxer, MkvDemuxer, Mp4Demuxer, Pipe, RawVideoDemuxer, Source, TsDemuxer,
    WavDemuxer,
};
use lite_encoder::media::Packet;
use lite_encoder::mux::FlvMuxer;
use lite_encoder::Error;

const MP4: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const TS: &[u8] = include_bytes!("fixtures/ts-h264-aac-wrap.ts");
const TS_OPUS: &[u8] = include_bytes!("fixtures/ts-opus.ts");
const WEBM: &[u8] = include_bytes!("fixtures/opus-celt-stereo.webm");
const MKV: &[u8] = include_bytes!("fixtures/x264-aac-352x288-codecdelay.mkv");

/// Gives a few bytes at a time.
struct Slow(Vec<u8>, usize);

impl Read for Slow {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = buffer.len().min(777).min(self.0.len() - self.1);
        buffer[..count].copy_from_slice(&self.0[self.1..self.1 + count]);
        self.1 += count;
        Ok(count)
    }
}

fn packets(mut demuxer: Box<dyn Demuxer>) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

fn flv() -> Vec<u8> {
    let mut demuxer = Mp4Demuxer::new(MP4).unwrap();
    let mut file = std::io::Cursor::new(Vec::new());
    let mut muxer = FlvMuxer::new_stream(&mut file, demuxer.tracks().to_vec()).unwrap();
    lite_encoder::remux::copy_remux(&mut demuxer, &mut muxer).unwrap();
    muxer.finalize().unwrap();
    file.into_inner()
}

const Y4M_LINE: &[u8] = b"YUV4MPEG2 W16 H16 F25:1 C420jpeg\n";

/// 200 pictures of 16x16, 25 a second.
fn y4m() -> Vec<u8> {
    let mut file = Y4M_LINE.to_vec();
    for number in 0..200u8 {
        file.extend(b"FRAME\n");
        file.extend([number; 16 * 16 * 3 / 2]);
    }
    file
}

/// 50 000 samples, and no length, as in what comes from another program.
fn wav() -> Vec<u8> {
    let mut file = b"RIFF\xff\xff\xff\xffWAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
    file.extend(8_000u32.to_le_bytes());
    file.extend(16_000u32.to_le_bytes());
    file.extend(b"\x02\0\x10\0data\xff\xff\xff\xff");
    (0..50_000u16).for_each(|number| file.extend(number.to_le_bytes()));
    file
}

type Open = fn(Source) -> Result<Box<dyn Demuxer>, Error>;

fn boxed<D: Demuxer + 'static>(demuxer: D) -> Box<dyn Demuxer> {
    Box::new(demuxer)
}

#[test]
fn a_pipe_gives_the_packets_of_the_file() {
    let ts: Open = |source| TsDemuxer::from_source(source).map(boxed);
    let mkv: Open = |source| MkvDemuxer::from_source(source).map(boxed);
    let flv_file: Open = |source| FlvDemuxer::from_source(source).map(boxed);
    let y4m_file: Open = |source| RawVideoDemuxer::y4m(source).map(boxed);
    let wav_file: Open = |source| WavDemuxer::from_source(source).map(boxed);
    for (name, file, open) in [
        ("ts", TS.to_vec(), ts),
        ("ts with opus", TS_OPUS.to_vec(), ts),
        ("webm", WEBM.to_vec(), mkv),
        ("mkv", MKV.to_vec(), mkv),
        ("flv", flv(), flv_file),
        ("y4m", y4m(), y4m_file),
        ("wav", wav(), wav_file),
        // They end inside a packet.
        ("cut ts", TS[..TS.len() - 500].to_vec(), ts),
        ("cut mkv", MKV[..MKV.len() - 500].to_vec(), mkv),
        ("cut flv", flv()[..20_000].to_vec(), flv_file),
        ("cut y4m", y4m()[..50_000].to_vec(), y4m_file),
        ("cut wav", wav()[..90_001].to_vec(), wav_file),
    ] {
        let whole = packets(open(file.clone().into_source()).unwrap());
        assert!(whole.len() > 2, "{name}");
        for part in [2, 3] {
            let pipe = Pipe::new(Slow(file.clone(), 0));
            pipe.start((file.len() * part / 4) as u64).unwrap();
            assert!(!pipe.has_ended(), "{name}");
            let demuxer = open(pipe.go_on()).unwrap_or_else(|error| panic!("{name}: {error}"));
            pipe.forget();
            let read = packets(demuxer);
            assert_eq!(read.len(), whole.len(), "{name}");
            for (n, (read, whole)) in read.iter().zip(&whole).enumerate() {
                assert_eq!((read.track, read.pts), (whole.track, whole.pts), "{name}: {n}");
                assert!(read.data == whole.data && read.keyframe == whole.keyframe, "{name}: {n}");
            }
        }
    }
}

trait IntoSource {
    fn into_source(self) -> Source;
}

impl IntoSource for Vec<u8> {
    fn into_source(self) -> Source {
        bytes::Bytes::from(self).into()
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("live-pipe-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn wait_for(what: &str, mut is_there: impl FnMut() -> bool) {
    let start = Instant::now();
    while !is_there() {
        assert!(start.elapsed() < Duration::from_secs(60), "{what} never came");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Pictures of a pipe that stays open are written all the same, and with `-t`
/// or `-frames:v` nobody waits for its end.
#[test]
fn liteenc_does_not_wait_for_the_end() {
    let folder = Folder::new("open");
    let output = folder.0.join("out.y4m");
    let start = |options: &[&str]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .args(["-y", "-i", "-"])
            .args(options)
            .arg(&output)
            .stdin(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        // Enough for every buffer on the way.
        stdin.write_all(&y4m()).unwrap();
        for _ in 0..4 {
            // With `-t` it may be gone already.
            let _ = stdin.write_all(&y4m()[Y4M_LINE.len()..]);
        }
        (child, stdin)
    };

    let (mut child, mut stdin) = start(&[]);
    wait_for("a picture", || std::fs::metadata(&output).is_ok_and(|file| file.len() > 50_000));
    assert!(child.try_wait().unwrap().is_none());
    stdin.write_all(&y4m()[Y4M_LINE.len()..]).unwrap();
    drop(stdin);
    assert!(child.wait().unwrap().success());
    let written = std::fs::read(&output).unwrap();
    let pictures = RawVideoDemuxer::y4m(written.into_source()).unwrap();
    assert_eq!(packets(boxed(pictures)).len(), 1_200);

    for (options, count) in [(["-t", "2"], 50), (["-frames:v", "7"], 7)] {
        let (mut child, stdin) = start(&options);
        wait_for("the end", || child.try_wait().unwrap().is_some());
        drop(stdin);
        let written = std::fs::read(&output).unwrap();
        let pictures = RawVideoDemuxer::y4m(written.into_source()).unwrap();
        assert_eq!(packets(boxed(pictures)).len(), count, "{options:?}");
    }
}
