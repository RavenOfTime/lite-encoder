//! Sound that isn't compressed, in every kind of file that holds it. The files
//! `raw-*` were made by ffmpeg out of the samples that [`samples`] gives.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::audio::format::SampleFormat;
use lite_encoder::codec::g711::Law;
use lite_encoder::demux::{
    AiffDemuxer, AviDemuxer, Demuxer, FlvDemuxer, MkvDemuxer, Mp4Demuxer, WavDemuxer,
};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{AiffMuxer, AviMuxer, MkvMuxer, Mp4Muxer, WavMuxer};
use lite_encoder::Error;

/// Samples of a channel in each file.
const LENGTH: usize = 240;

fn samples(channels: usize) -> Vec<i16> {
    let count = (LENGTH * channels) as i32;
    (0..count).map(|n| ((n * 25173 + 13849) % 65536 - 32768) as i16).collect()
}

/// The same as `codec` has them.
fn stored(codec: Codec, samples: &[i16]) -> Vec<u8> {
    let bytes = |sample: i16| match codec {
        Codec::Pcm(SampleFormat::U8) => vec![((sample >> 8) as u8) ^ 0x80],
        Codec::Pcm(SampleFormat::S16) => sample.to_le_bytes().to_vec(),
        Codec::Pcm(SampleFormat::S24) => (i32::from(sample) << 8).to_le_bytes()[..3].to_vec(),
        Codec::Pcm(SampleFormat::S32) => (i32::from(sample) << 16).to_le_bytes().to_vec(),
        Codec::Pcm(SampleFormat::F32) => (f32::from(sample) / 32768.0).to_le_bytes().to_vec(),
        Codec::Pcm(SampleFormat::F64) => (f64::from(sample) / 32768.0).to_le_bytes().to_vec(),
        codec => vec![Law::of(codec).unwrap().compress(sample)],
    };
    samples.iter().flat_map(|&sample| bytes(sample)).collect()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn open(name: &str, file: &[u8]) -> Result<Box<dyn Demuxer>, Error> {
    Ok(match name.rsplit_once('.').unwrap().1 {
        "mov" | "mp4" => Box::new(Mp4Demuxer::new(file)?),
        "mka" => Box::new(MkvDemuxer::new(file)?),
        "flv" => Box::new(FlvDemuxer::new(file)?),
        "avi" => Box::new(AviDemuxer::new(file)?),
        "aiff" | "aifc" => Box::new(AiffDemuxer::new(file)?),
        _ => Box::new(WavDemuxer::new(file)?),
    })
}

/// The first track, and all of its bytes.
fn read(demuxer: &mut dyn Demuxer) -> (Track, Vec<u8>) {
    let track = demuxer.tracks()[0].clone();
    let mut data = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        data.extend_from_slice(&packet.data);
    }
    (track, data)
}

fn shape(track: &Track) -> (u32, u8) {
    match track.kind {
        TrackKind::Audio { sample_rate, channels } => (sample_rate, channels),
        TrackKind::Video { .. } => panic!("a track of pictures"),
    }
}

#[test]
fn every_kind_is_read_as_it_was_stored() {
    let pcm = Codec::Pcm;
    // The speakers of 5.1 with the last two at the sides, and at the back.
    let (none, side, back) = (&[][..], &[0x0f, 6, 0, 0][..], &[0x3f, 0, 0, 0][..]);
    for (name, codec, rate, channels, speakers) in [
        ("raw-in24.mov", pcm(SampleFormat::S24), 48_000, 2, &[3, 0, 0, 0][..]),
        ("raw-lpcm-96k.mov", pcm(SampleFormat::S24), 96_000, 2, &[3, 0, 0, 0]),
        ("raw-sowt-5.1.mov", pcm(SampleFormat::S16), 48_000, 6, back),
        ("raw-twos.mov", pcm(SampleFormat::S16), 48_000, 2, &[3, 0, 0, 0]),
        ("raw-fl32.mov", pcm(SampleFormat::F32), 48_000, 2, &[3, 0, 0, 0]),
        ("raw-ulaw.mov", Codec::Pcmu, 8_000, 1, &[4, 0, 0, 0]),
        ("raw-ipcm-96k.mp4", pcm(SampleFormat::S16), 96_000, 2, &[3, 0, 0, 0]),
        ("raw-fpcm-5.1.mp4", pcm(SampleFormat::F32), 48_000, 6, back),
        ("raw-acm.mka", Codec::Pcma, 8_000, 1, none),
        ("raw-big.mka", pcm(SampleFormat::S16), 48_000, 2, none),
        ("raw-ulaw.flv", Codec::Pcmu, 8_000, 1, none),
        ("raw-5.1.aiff", pcm(SampleFormat::S16), 48_000, 6, side),
        ("raw-fl64.aifc", pcm(SampleFormat::F64), 48_000, 2, none),
        ("raw-sowt.aifc", pcm(SampleFormat::S16), 48_000, 2, none),
        ("raw-alaw.wav", Codec::Pcma, 8_000, 1, none),
    ] {
        let file = std::fs::read(fixture(name)).unwrap();
        let (track, data) = read(&mut *open(name, &file).unwrap());
        assert_eq!((track.codec, shape(&track)), (codec, (rate, channels)), "{name}");
        assert_eq!(track.extra_data, speakers, "{name}");
        let wanted = samples(channels.into());
        if let Some(law) = Law::of(codec) {
            // Which of two steps is nearer to one in the middle is up to the program.
            assert_eq!(data.len(), wanted.len(), "{name}");
            for (byte, sample) in data.iter().zip(wanted) {
                let off = (i32::from(law.expand(*byte)) - i32::from(sample)).abs();
                assert!(off <= 700, "{name}: {byte:#x} for {sample}");
            }
        } else {
            assert!(data == stored(codec, &wanted), "{name}");
        }
    }
}

#[test]
fn channels_in_another_order_are_put_in_place() {
    let mut file = std::fs::read(fixture("raw-sowt-5.1.mov")).unwrap();
    let at = file.windows(4).position(|name| name == b"chan").unwrap() + 8;
    // Centre, left, right, both surrounds, low: `kAudioChannelLayoutTag_MPEG_5_1_D`.
    file[at..at + 8].copy_from_slice(&[0, 124, 0, 6, 0, 0, 0, 0]);
    let (track, data) = read(&mut Mp4Demuxer::new(&file).unwrap());
    assert_eq!(track.extra_data, [0x0f, 6, 0, 0]);
    let samples = samples(6);
    let wanted: Vec<i16> =
        samples.as_chunks::<6>().0.iter().flat_map(|all| [1, 2, 0, 5, 3, 4].map(|place| all[place])).collect();
    assert!(data == stored(track.codec, &wanted));
}

fn sound_track(codec: Codec, rate: u32, channels: u8, speakers: &[u8]) -> Track {
    let kind = TrackKind::Audio { sample_rate: rate, channels };
    Track { id: TrackId(1), codec, kind, extra_data: speakers.to_vec() }
}

/// A file with `data` in packets of 100 samples and one shorter one. The packets from
/// `late` on come that much later.
fn write(name: &str, track: &Track, data: &[u8], late: Option<(usize, Duration)>) -> Vec<u8> {
    let (rate, channels) = shape(track);
    let width = track.codec.sample_bytes().unwrap() * usize::from(channels);
    let packets = data.chunks(100 * width).enumerate().map(|(number, data)| {
        let gap = late.filter(|&(from, _)| number >= from).map_or(Duration::ZERO, |(_, gap)| gap);
        let pts = Duration::from_nanos(number as u64 * 100 * 1_000_000_000 / u64::from(rate)) + gap;
        Packet { track: track.id, pts, keyframe: true, data: Bytes::copy_from_slice(data) }
    });
    let (mut out, tracks) = (Cursor::new(Vec::new()), vec![track.clone()]);
    macro_rules! write_all {
        ($muxer:expr) => {{
            let mut muxer = $muxer.unwrap();
            packets.for_each(|packet| muxer.write_packet(&packet).unwrap());
            muxer.finalize().unwrap();
        }};
    }
    match name.rsplit_once('.').unwrap().1 {
        "mov" => write_all!(Mp4Muxer::quicktime_seekable(&mut out, tracks)),
        "mp4" => write_all!(Mp4Muxer::new_seekable(&mut out, tracks)),
        "mka" => write_all!(MkvMuxer::new(&mut out, tracks)),
        "avi" => write_all!(AviMuxer::new(&mut out, tracks, (25, 1))),
        "aiff" => write_all!(AiffMuxer::new(&mut out, tracks)),
        _ => write_all!(WavMuxer::new(&mut out, tracks)),
    }
    out.into_inner()
}

#[test]
fn every_kind_of_file_gives_back_what_went_in() {
    let kinds = Codec::ALL.iter().filter(|codec| codec.sample_bytes().is_some());
    for &codec in kinds {
        for (rate, channels, speakers) in [(8_000, 1, &[][..]), (96_000, 6, &[0x3f, 0, 0, 0])] {
            let data = stored(codec, &samples(channels.into()));
            let track = sound_track(codec, rate, channels, speakers);
            for name in ["a.mov", "a.mp4", "a.mka", "a.avi", "a.aiff", "a.wav"] {
                let is_law = Law::of(codec).is_some();
                if name == "a.mp4" && codec == Codec::Pcm(SampleFormat::U8) {
                    assert!(Mp4Muxer::new(Vec::new(), vec![track.clone()]).is_err());
                    continue;
                }
                let file = write(name, &track, &data, None);
                let (read, back) = read(&mut *open(name, &file).unwrap());
                assert_eq!((read.codec, shape(&read)), (codec, (rate, channels)), "{name}");
                assert!(back == data, "{codec:?} in {name}");
                // Nobody gave G.711 a place to say it, but in AIFF.
                if channels == 6 && !(is_law && name != "a.aiff") {
                    assert_eq!(read.extra_data, speakers, "{codec:?} in {name}");
                }
            }
        }
    }
}

#[test]
fn a_gap_stays_where_it_was() {
    let codec = Codec::Pcm(SampleFormat::S16);
    let data = stored(codec, &samples(2));
    let track = sound_track(codec, 48_000, 2, &[]);
    let gap = Duration::from_millis(500);
    for name in ["a.mov", "a.mp4", "a.mka"] {
        let file = write(name, &track, &data, Some((1, gap)));
        let mut demuxer = open(name, &file).unwrap();
        let packets: Vec<Packet> = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
        assert_eq!(packets.len(), 3, "{name}");
        let wanted = gap + Duration::from_nanos(100 * 1_000_000_000 / 48_000);
        let off = packets[1].pts.abs_diff(wanted);
        assert!(off <= Duration::from_micros(600), "{name}: {:?}", packets[1].pts);
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-raw-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn run(&self, input: &str, options: &[&str], output: &str) -> (Track, Vec<u8>) {
        let to = self.0.join(output);
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .args(["-y", "-i"])
            .arg(fixture(input))
            .args(options)
            .arg(&to)
            .output()
            .unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        read(&mut *open(output, &std::fs::read(to).unwrap()).unwrap())
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn liteenc_keeps_raw_sound_where_it_is_expected() {
    let folder = Folder::new("keep");
    let s24 = Codec::Pcm(SampleFormat::S24);
    let data = stored(s24, &samples(2));
    for output in ["a.wav", "a.aiff", "a.mka"] {
        let options: &[&str] = if output == "a.mka" { &[] } else { &["-c:a", "copy"] };
        let (track, copy) = folder.run("raw-in24.mov", options, output);
        assert_eq!(track.codec, s24, "{output}");
        assert!(copy == data, "{output}");
    }
    // Players expect AAC in these.
    for output in ["a.mov", "a.mp4"] {
        assert_eq!(folder.run("raw-in24.mov", &[], output).0.codec, Codec::Aac, "{output}");
        let (track, copy) = folder.run("raw-in24.mov", &["-c:a", "copy"], output);
        assert_eq!(track.codec, s24, "{output}");
        assert!(copy == data, "{output}");
    }
    // The name says which byte comes first in ffmpeg. The file does here.
    let (track, made) = folder.run("raw-in24.mov", &["-c:a", "pcm_s16be"], "b.mov");
    assert_eq!(track.codec, Codec::Pcm(SampleFormat::S16));
    assert!(made == stored(track.codec, &samples(2)));
}

#[test]
fn liteenc_makes_and_reads_telephone_sound() {
    let folder = Folder::new("telephone");
    let (track, bytes) = folder.run("raw-twos.mov", &["-c:a", "pcm_mulaw"], "a.wav");
    assert_eq!((track.codec, shape(&track)), (Codec::Pcmu, (48_000, 2)));
    assert!(bytes == stored(Codec::Pcmu, &samples(2)));
    // Bytes with nothing around them, through a pipe and back.
    let bare = |args: &[&str], input: &[u8]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        std::io::Write::write_all(&mut child.stdin.take().unwrap(), input).unwrap();
        child.wait_with_output().unwrap().stdout
    };
    let file = std::fs::read(fixture("raw-twos.mov")).unwrap();
    assert!(bare(&["-i", "-", "-f", "mulaw", "-"], &file) == bytes);
    let from = ["-f", "mulaw", "-ar", "48000", "-ac", "2", "-i", "-"];
    let wav = bare(&[&from[..], &["-f", "aiff", "-"]].concat(), &bytes);
    let (track, back) = read(&mut AiffDemuxer::new(&wav).unwrap());
    assert_eq!(shape(&track), (48_000, 2));
    let expanded = bytes.iter().flat_map(|&byte| Law::Mu.expand(byte).to_le_bytes());
    assert!(back == expanded.collect::<Vec<u8>>());
}
