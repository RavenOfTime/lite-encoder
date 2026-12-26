//! MP4, Matroska, WAV and transport streams read from a file, piece by piece, must give exactly what
//! they give from memory, for whole, damaged and cut off files. And a file
//! that is still being read must not be written over.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::path::{Path, PathBuf};
use std::process::Command;

use bytes::Bytes;
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer, Source, TsDemuxer, WavDemuxer};
use lite_encoder::Error;

const MP4: &[&[u8]] = &[
    include_bytes!("fixtures/x264-352x288-bframes.mp4"),
    include_bytes!("fixtures/x264-aac-352x288-co64.mp4"),
    // Fragments, with one `moof` for both tracks and one for each.
    include_bytes!("fixtures/mp4-frag-h264-aac.mp4"),
    include_bytes!("fixtures/mp4-frag-separate.mp4"),
    // The first packet says what kind of sound it is.
    include_bytes!("fixtures/mp4-mp3-44k.mp4"),
    include_bytes!("fixtures/mp4-av1-opus.mp4"),
];
const MATROSKA: &[&[u8]] = &[
    include_bytes!("fixtures/x264-aac-352x288-codecdelay.mkv"),
    include_bytes!("fixtures/x264-flac-late-64x48.mkv"),
    // Padding at the end, for which all packets are counted.
    include_bytes!("fixtures/opus-celt-stereo.webm"),
];

const TRANSPORT_STREAMS: &[&[u8]] = &[
    include_bytes!("fixtures/ts-h264-aac-wrap.ts"),
    // Packets of 192 bytes.
    include_bytes!("fixtures/ts-h265-mp2.m2ts"),
    include_bytes!("fixtures/ts-opus.ts"),
];

/// A file that is deleted at the end.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let name = format!("read-from-file-{}-{name}", std::process::id());
        Scratch(std::env::temp_dir().join(name))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

type Open = fn(Source) -> Result<Box<dyn Demuxer>, Error>;

fn mp4(source: Source) -> Result<Box<dyn Demuxer>, Error> {
    Ok(Box::new(Mp4Demuxer::from_source(source)?))
}

fn transport_stream(source: Source) -> Result<Box<dyn Demuxer>, Error> {
    Ok(Box::new(TsDemuxer::from_source(source)?))
}

fn wav(source: Source) -> Result<Box<dyn Demuxer>, Error> {
    Ok(Box::new(WavDemuxer::from_source(source)?))
}

fn matroska(source: Source) -> Result<Box<dyn Demuxer>, Error> {
    Ok(Box::new(MkvDemuxer::from_source(source)?))
}

/// How packets are asked for.
#[derive(Clone, Copy)]
enum Ask {
    All,
    /// All, and the bytes of two in three are thrown away here.
    AllForSome,
    /// Only the bytes of one in three.
    Some,
}

/// Everything a reader gives, up to its first error.
fn contents(open: Open, source: Source, ask: Ask) -> Vec<String> {
    let mut demuxer = match open(source) {
        Ok(demuxer) => demuxer,
        Err(error) => return vec![error.to_string()],
    };
    let mut all: Vec<String> = demuxer
        .tracks()
        .iter()
        .map(|track| format!("{track:?} {:?}", demuxer.audible(track.id)))
        .collect();
    all.push(format!("{:?}", demuxer.skipped()));
    for number in 0.. {
        let mut size = 0;
        let mut next = match ask {
            Ask::Some => demuxer.read_packet_if(&mut |info| {
                size = info.size;
                number % 3 == 0
            }),
            _ => demuxer.read_packet(),
        };
        if let (Ask::All | Ask::AllForSome, Ok(Some(packet))) = (ask, &mut next) {
            size = packet.data.len() as u64;
            if matches!(ask, Ask::AllForSome) && number % 3 != 0 {
                packet.data = Bytes::new();
            }
        }
        match next {
            Ok(Some(packet)) => all.push(format!("{size} {packet:?}")),
            Ok(None) => return all,
            Err(error) => {
                all.push(error.to_string());
                return all;
            }
        }
    }
    unreachable!("a file ends")
}

fn compare(open: Open, data: &[u8], path: &Path, what: &str) -> usize {
    std::fs::write(path, data).unwrap();
    let memory = || Source::from(Bytes::copy_from_slice(data));
    let file = || Source::open(path).unwrap();
    let from_memory = contents(open, memory(), Ask::All);
    assert_eq!(from_memory, contents(open, file(), Ask::All), "{what}");
    let some = contents(open, memory(), Ask::AllForSome);
    assert_eq!(some, contents(open, memory(), Ask::Some), "{what}, some of it");
    assert_eq!(some, contents(open, file(), Ask::Some), "{what}, some of it from the file");
    from_memory.len()
}

fn compare_copies(open: Open, files: &[&[u8]], name: &str) {
    let scratch = Scratch::new(name);
    let mut random = 0x2545_f491_4f6c_dd1du64;
    let mut below = |limit: usize| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        (random >> 11) as usize % limit
    };
    for (number, &file) in files.iter().enumerate() {
        let packets = compare(open, file, &scratch.0, &format!("file {number}"));
        assert!(packets > 10, "file {number} gives something");
        for copy in 0..60 {
            let mut data = file.to_vec();
            // What describes the packets is near the start or the end.
            let near = data.len().min(3_000);
            let end = data.len();
            for at in [below(near), end - 1 - below(near), below(end)] {
                data[at] = below(256) as u8;
            }
            if copy % 3 == 0 {
                data.truncate(below(end));
            }
            compare(open, &data, &scratch.0, &format!("file {number}, copy {copy}"));
        }
    }
}

#[test]
fn an_mp4_file_gives_what_it_gives_from_memory() {
    compare_copies(mp4, MP4, "mp4");
}

#[test]
fn a_matroska_file_gives_what_it_gives_from_memory() {
    compare_copies(matroska, MATROSKA, "mkv");
}

#[test]
fn a_transport_stream_gives_what_it_gives_from_memory() {
    compare_copies(transport_stream, TRANSPORT_STREAMS, "ts");
}

#[test]
fn a_wav_file_gives_what_it_gives_from_memory() {
    compare_copies(wav, &[&long_wav()], "wav");
}

/// Sound in 20 packets and a bit.
fn long_wav() -> Vec<u8> {
    let head = include_bytes!("fixtures/wav-s24-ext-stereo.wav");
    let data = head.windows(4).position(|id| id == b"data").unwrap();
    let length = 6 * (20 * 4096 + 100);
    let mut file = head[..data + 4].to_vec();
    file.extend_from_slice(&(length as u32).to_le_bytes());
    file.extend((0..length).map(|i| (i % 251) as u8));
    file
}

#[test]
fn the_input_is_never_written_over() {
    let input = Scratch::new("input.mp4");
    std::fs::write(&input.0, MP4[0]).unwrap();
    let link = Scratch::new("link.mp4");
    std::fs::hard_link(&input.0, &link.0).unwrap();
    let folder = input.0.parent().unwrap();
    let roundabout = folder.join(".").join(input.0.file_name().unwrap());

    for output in [&input.0, &roundabout, &link.0] {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .arg("-y")
            .arg("-i")
            .arg(&input.0)
            .args(["-c", "copy"])
            .arg(output)
            .output()
            .unwrap();
        let message = String::from_utf8_lossy(&run.stderr);
        assert!(!run.status.success(), "{output:?}");
        assert!(message.contains("the same file"), "{output:?}: {message}");
        assert!(std::fs::read(&input.0).unwrap() == MP4[0], "{output:?}");
    }
}
