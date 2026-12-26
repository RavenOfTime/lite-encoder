//! AC-3 and E-AC-3 in every container that carries them: what goes in comes
//! out again, with the same times, and `liteenc` copies and decodes it.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

mod ts_tools;

use std::cell::RefCell;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::time::Duration;

use lite_encoder::demux::{
    Ac3Demuxer, Demuxer, HlsDemuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer, WavDemuxer,
};
use lite_encoder::media::{Codec, Packet, Track, TrackKind};
use lite_encoder::mux::mp4::{FragmentOptions, FragmentedMp4Muxer};
use lite_encoder::mux::{MkvMuxer, Mp4Muxer, TsMuxer};
use ts_tools::Builder;

/// 5.1 at 48 kHz: six packets of 768 bytes and 32 ms.
const FIVE: &[u8] = include_bytes!("fixtures/ac3-tools-5.1.ac3");
/// Stereo at 44.1 kHz: seven packets of 1536 samples.
const STEREO: &[u8] = include_bytes!("fixtures/ac3-tools-stereo-44k.ac3");
/// E-AC-3 in 7.1 at 48 kHz: six packets of 16 ms, each of two frames with 520
/// bytes.
const SEVEN: &[u8] = include_bytes!("fixtures/eac3-short-frames-7.1.eac3");

type Contents = (Vec<Track>, Vec<Packet>);

fn read(demuxer: &mut dyn Demuxer) -> Contents {
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        packets.push(packet);
    }
    (demuxer.tracks().to_vec(), packets)
}

fn read_raw(file: &[u8]) -> Contents {
    read(&mut Ac3Demuxer::new(file).unwrap())
}

/// `finalize` only gives the number of bytes; this buffer can be read anyway.
#[derive(Clone, Default)]
struct SharedBuf(Rc<RefCell<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// `contents` written into a container and read out of it, and the file.
fn through(container: &str, (tracks, packets): &Contents) -> (Contents, Vec<u8>) {
    let out = SharedBuf::default();
    macro_rules! write_with {
        ($muxer:expr) => {{
            let mut muxer = $muxer.unwrap();
            for packet in packets {
                muxer.write_packet(packet).unwrap();
            }
            muxer.finalize().unwrap();
        }};
    }
    let to = out.clone();
    match container {
        "mkv" => write_with!(MkvMuxer::new(to, tracks.clone())),
        "mp4" => write_with!(Mp4Muxer::new(to, tracks.clone())),
        "ts" => write_with!(TsMuxer::new(to, tracks.clone())),
        _ => {
            let options = FragmentOptions::default();
            write_with!(FragmentedMp4Muxer::new(to, tracks.clone(), options))
        }
    }
    let file = out.0.take();
    let contents = match container {
        "mkv" => read(&mut MkvDemuxer::new(&file).unwrap()),
        "ts" => read(&mut TsDemuxer::new(&file).unwrap()),
        _ => read(&mut Mp4Demuxer::new(&file).unwrap()),
    };
    (contents, file)
}

fn assert_track(track: &Track, codec: Codec, rate: u32, count: u8) {
    assert_eq!(track.codec, codec);
    let TrackKind::Audio { sample_rate, channels } = track.kind else {
        panic!("not a sound track");
    };
    assert_eq!((sample_rate, channels), (rate, count));
}

/// Checks that `packets` are `file` cut into parts of `size` bytes, which
/// follow each other every `step` seconds.
fn assert_packets(packets: &[Packet], file: &[u8], size: usize, step: f64) {
    let bytes: Vec<&[u8]> = packets.iter().map(|packet| &packet.data[..]).collect();
    assert!(bytes == file.chunks(size).collect::<Vec<_>>(), "other packets");
    let start = packets[0].pts;
    for (index, packet) in packets.iter().enumerate() {
        let time = (packet.pts - start).as_secs_f64();
        let expected = index as f64 * step;
        // Matroska has whole milliseconds.
        assert!((time - expected).abs() < 0.0011, "packet {index} at {time}, not {expected}");
        assert!(packet.keyframe);
    }
}

const CONTAINERS: [&str; 4] = ["mkv", "mp4", "ts", "fragments"];

#[test]
fn ac3_keeps_its_packets_and_times_in_every_container() {
    let five = read_raw(FIVE);
    let stereo = read_raw(STEREO);
    let step = 1536.0 / 44_100.0;
    // A frame at 44.1 kHz can be one word longer than another, here none is.
    let size = STEREO.len() / 7;
    assert_track(&five.0[0], Codec::Ac3, 48_000, 6);
    assert_packets(&five.1, FIVE, 768, 0.032);
    assert_track(&stereo.0[0], Codec::Ac3, 44_100, 2);
    assert_packets(&stereo.1, STEREO, size, step);
    for container in CONTAINERS {
        let ((tracks, packets), _) = through(container, &five);
        assert_track(&tracks[0], Codec::Ac3, 48_000, 6);
        assert_packets(&packets, FIVE, 768, 0.032);

        let ((tracks, packets), _) = through(container, &stereo);
        assert_track(&tracks[0], Codec::Ac3, 44_100, 2);
        assert_packets(&packets, STEREO, size, step);
    }
}

#[test]
fn frames_with_more_channels_stay_with_theirs() {
    let raw = read_raw(SEVEN);
    assert_track(&raw.0[0], Codec::Eac3, 48_000, 8);
    assert_packets(&raw.1, SEVEN, 1040, 0.016);
    for container in CONTAINERS {
        let ((tracks, packets), _) = through(container, &raw);
        assert_track(&tracks[0], Codec::Eac3, 48_000, 8);
        // A sample of an MP4 has six blocks, clause F.2 of the standard: here
        // two packets.
        let is_mp4 = matches!(container, "mp4" | "fragments");
        let joined = if is_mp4 { 2 } else { 1 };
        assert_packets(&packets, SEVEN, 1040 * joined, 0.016 * joined as f64);
        // They come apart again in the other containers.
        if is_mp4 {
            let ((_, packets), _) = through("ts", &(tracks, packets));
            assert_eq!(packets.iter().flat_map(|p| p.data.to_vec()).collect::<Vec<_>>(), SEVEN);
        }
    }
}

/// The contents of the first box of this name, wherever it is.
fn find_box<'a>(file: &'a [u8], name: &[u8; 4]) -> &'a [u8] {
    let at = file.windows(4).position(|window| window == name).expect("no such box");
    let size = u32::from_be_bytes(file[at - 4..at].try_into().unwrap()) as usize;
    &file[at + 4..at - 4 + size]
}

#[test]
fn mp4_boxes_describe_the_sound() {
    for container in ["mp4", "fragments"] {
        // 48 kHz, version 8, complete main, 3/2 with the low frequencies, and
        // code 10 for 192 kbit/s.
        let (_, file) = through(container, &read_raw(FIVE));
        let bits = 8 << 17 | 7 << 11 | 1 << 10 | 10 << 5;
        assert_eq!(find_box(&file, b"dac3"), &u32::to_be_bytes(bits)[1..]);

        // 520 kbit/s for the two frames of each 16 ms; one substream of
        // version 16, 3/2 with the low frequencies, and one more that has
        // `Lrs/Rrs`, bit 1 of `chan_loc`.
        let (_, file) = through(container, &read_raw(SEVEN));
        let dec3 = find_box(&file, b"dec3");
        assert_eq!(u16::from_be_bytes([dec3[0], dec3[1]]), 520 << 3);
        assert_eq!(dec3[2..], [16 << 1, 7 << 1 | 1, 1 << 1, 1 << 1]);
    }
}

#[test]
fn a_transport_stream_names_the_format() {
    for (file, stream_type, name) in [(FIVE, 0x81, b"AC-3"), (SEVEN, 0x87, b"EAC3")] {
        let (_, ts) = through("ts", &read_raw(file));
        // The type, the PID, how long the descriptors are, and the first one:
        // that of the registration, with the name.
        let at = ts.windows(4).position(|window| window == name).expect("no descriptor");
        assert_eq!(ts[at - 7], stream_type);
        assert_eq!(ts[at - 2..at], [5, 4]);
    }
}

/// Every frame in a PES packet of its own, and the first one adds channels to
/// a frame that was before the start of the recording.
#[test]
fn a_transport_stream_may_split_packets() {
    let mut ts = Builder::default();
    ts.pat();
    ts.pmt(&[(0x87, 0x100, &[])]);
    for (index, frame) in SEVEN.chunks(520).enumerate().skip(1) {
        ts.pes(0x100, 0xbd, Some(90_000 + index as i64 / 2 * 1440), frame);
    }
    let (tracks, packets) = read(&mut TsDemuxer::new(&ts.out).unwrap());
    assert_track(&tracks[0], Codec::Eac3, 48_000, 8);
    assert_packets(&packets, &SEVEN[1040..], 1040, 0.016);
}

/// A folder for the files of one test.
struct Folder(PathBuf);

impl Folder {
    fn new(test: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("lite-ac3-{test}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    /// Runs `liteenc -i input ARGS output` in the folder.
    fn liteenc(&self, input: &str, args: &[&str], output: &str) -> Vec<u8> {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(["-i", input])
            .args(args)
            .arg(output)
            .output()
            .expect("run liteenc");
        assert!(run.status.success(), "{output}: {}", String::from_utf8_lossy(&run.stderr));
        std::fs::read(self.0.join(output)).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn liteenc_copies_it_from_one_container_to_the_next() {
    let folder = Folder::new("copy");
    std::fs::write(folder.0.join("0.eac3"), SEVEN).unwrap();
    let mut input = "0.eac3";
    for output in ["1.mkv", "2.ts", "3.mp4", "4.mkv", "5.mp4", "6.ts"] {
        let file = folder.liteenc(input, &["-c", "copy"], output);
        let (tracks, packets) = match &output[2..] {
            "mkv" => read(&mut MkvDemuxer::new(&file).unwrap()),
            "ts" => read(&mut TsDemuxer::new(&file).unwrap()),
            _ => read(&mut Mp4Demuxer::new(&file).unwrap()),
        };
        assert_track(&tracks[0], Codec::Eac3, 48_000, 8);
        let bytes: Vec<u8> = packets.iter().flat_map(|packet| packet.data.to_vec()).collect();
        assert!(bytes == SEVEN, "{output} has other bytes");
        input = output;
    }

}

/// Five packets with three blocks each: the last one does not fill a sample of
/// an MP4, and is not lost for that.
#[test]
fn an_odd_number_of_short_frames_is_kept() {
    let folder = Folder::new("odd");
    let odd = &SEVEN[..5 * 1040];
    std::fs::write(folder.0.join("in.eac3"), odd).unwrap();
    let raw = read_raw(odd);
    for container in CONTAINERS {
        let ((_, packets), _) = through(container, &raw);
        let bytes: Vec<u8> = packets.iter().flat_map(|packet| packet.data.to_vec()).collect();
        assert!(bytes == odd, "{container} has other bytes");
    }
    for (kind, first) in [("mpegts", "ts.m3u8"), ("fmp4", "mp4.m3u8")] {
        let args = ["-c", "copy", "-hls_time", "0.04", "-hls_segment_type", kind];
        folder.liteenc("in.eac3", &args, first);
        let mut playlist = HlsDemuxer::open(folder.0.join(first)).unwrap();
        let (tracks, packets) = read(&mut playlist);
        assert_track(&tracks[0], Codec::Eac3, 48_000, 8);
        let bytes: Vec<u8> = packets.iter().flat_map(|packet| packet.data.to_vec()).collect();
        assert!(bytes == odd, "{first} has other bytes");
    }
}

/// The samples of a WAV file, one vector for each channel.
fn channels(file: &[u8]) -> (Track, Vec<Vec<f32>>) {
    let (tracks, packets) = read(&mut WavDemuxer::new(file).unwrap());
    let track = tracks.into_iter().next().unwrap();
    let TrackKind::Audio { channels: count, .. } = track.kind else {
        panic!("not a sound track");
    };
    let samples: Vec<f32> = packets
        .iter()
        .flat_map(|packet| packet.data.as_chunks::<4>().0)
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    let of = |channel| samples.iter().skip(channel).step_by(count.into()).copied().collect();
    (track, (0..usize::from(count)).map(of).collect())
}

#[test]
fn liteenc_decodes_it() {
    let folder = Folder::new("decode");
    let expected = include_bytes!("fixtures/ac3-tools-5.1.f32-every61").as_chunks::<4>().0;
    std::fs::write(folder.0.join("in.ac3"), FIVE).unwrap();
    let as_floats = ["-c:a", "pcm_f32le"];
    let mut before: Option<Vec<Vec<f32>>> = None;
    for container in ["ac3", "mkv", "mp4", "ts"] {
        let input = format!("in.{container}");
        if container != "ac3" {
            folder.liteenc("in.ac3", &["-c", "copy"], &input);
        }
        let (track, planes) = channels(&folder.liteenc(&input, &as_floats, "out.wav"));
        assert!(matches!(track.kind, TrackKind::Audio { sample_rate: 48_000, channels: 6 }));
        assert!(planes.iter().all(|plane| plane.len() == 6 * 1536));
        for (i, want) in expected.iter().enumerate().map(|(i, want)| (i * 61, want)) {
            let (got, want) = (planes[i % 6][i / 6], f32::from_le_bytes(*want));
            assert!((got - want).abs() < 2e-5, "{input}, sample {i}: {got}, not {want}");
        }
        assert!(before.is_none_or(|before| before == planes), "{container} sounds different");
        before = Some(planes);
        std::fs::remove_file(folder.0.join("out.wav")).unwrap();
    }

    let args = ["-ac", "2", "-c:a", "pcm_f32le"];
    let (_, stereo) = channels(&folder.liteenc("in.ac3", &args, "stereo.wav"));
    assert_eq!(stereo.len(), 2);
    assert_eq!(stereo[0].len(), 6 * 1536);
    assert!(stereo.iter().all(|plane| plane.iter().any(|&sample| sample != 0.0)));
}

/// A damaged packet is silent for as long as it would have played.
#[test]
fn liteenc_puts_silence_in_place_of_a_damaged_frame() {
    let folder = Folder::new("damage");
    let mut damaged = FIVE.to_vec();
    damaged[2 * 768 + 300] ^= 0x40;
    std::fs::write(folder.0.join("good.ac3"), FIVE).unwrap();
    std::fs::write(folder.0.join("bad.ac3"), damaged).unwrap();
    let args = ["-c:a", "pcm_f32le"];
    let (_, good) = channels(&folder.liteenc("good.ac3", &args, "good.wav"));
    let (_, bad) = channels(&folder.liteenc("bad.ac3", &args, "bad.wav"));
    assert_eq!(bad.len(), good.len());
    for (good, bad) in good.iter().zip(&bad) {
        assert_eq!(bad.len(), good.len());
        assert_eq!(bad[..2 * 1536], good[..2 * 1536]);
        assert!(bad[2 * 1536..3 * 1536].iter().all(|&sample| sample == 0.0));
        // The first block after it lacks the end of the one before.
        assert_eq!(bad[3 * 1536 + 256..], good[3 * 1536 + 256..]);
    }
}

#[test]
fn the_time_of_a_raw_file_is_that_of_its_samples() {
    let (_, packets) = read_raw(STEREO);
    let last = packets.last().unwrap().pts;
    let expected = Duration::from_secs_f64(6.0 * 1536.0 / 44_100.0);
    assert!(last.abs_diff(expected) < Duration::from_micros(1));
}
