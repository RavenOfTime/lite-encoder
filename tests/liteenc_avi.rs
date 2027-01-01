//! `liteenc` writing AVI: what the sound becomes, and the frame rate.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::audio::format::SampleFormat;
use lite_encoder::demux::{AviDemuxer, Demuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Packet, TrackKind};
use lite_encoder::mux::MkvMuxer;

const H264_AAC: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mp4-frag-h264-aac.mp4");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-avi-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    /// Run `liteenc` for an AVI file, and read that.
    fn avi(&self, args: &[&str]) -> (AviDemuxer, Vec<u8>) {
        let output = self.0.join("out.avi");
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .arg("-y")
            .args(args)
            .arg(&output)
            .output()
            .unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        let file = std::fs::read(output).unwrap();
        (AviDemuxer::new(&file).unwrap(), file)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn codecs(demuxer: &AviDemuxer) -> Vec<Codec> {
    demuxer.tracks().iter().map(|track| track.codec).collect()
}

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

/// The frame rate that the first stream has, as a fraction.
fn rate(file: &[u8]) -> (u32, u32) {
    let at = file.windows(4).position(|bytes| bytes == b"strh").unwrap() + 8;
    let number = |at| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
    (number(at + 24), number(at + 20))
}

#[test]
fn sound_that_players_do_not_expect_becomes_mp3() {
    let folder = Folder::new("sound");
    let (copy, _) = folder.avi(&["-i", H264_AAC]);
    assert_eq!(codecs(&copy), [Codec::H264, Codec::Mp3]);
    let (copy, _) = folder.avi(&["-i", H264_AAC, "-c", "copy"]);
    assert_eq!(codecs(&copy), [Codec::H264, Codec::Aac]);
    let (copy, _) = folder.avi(&["-i", H264_AAC, "-c:v", "h264", "-c:a", "pcm_s16le"]);
    assert_eq!(codecs(&copy), [Codec::H264, Codec::Pcm(SampleFormat::S16)]);
}

#[test]
fn pictures_can_be_files_of_their_own() {
    let folder = Folder::new("stills");
    let encode = |args: &[&str]| {
        let (mut copy, file) = folder.avi(&[&["-i", H264_AAC, "-an"], args].concat());
        assert_eq!(rate(&file), (25, 1));
        let packets = packets(&mut copy);
        assert_eq!(packets.len(), 50);
        assert!(packets.iter().all(|packet| packet.keyframe) && packets.is_sorted_by_key(|p| p.pts));
        (codecs(&copy)[0], packets)
    };
    let size = |packets: &[Packet]| packets.iter().map(|packet| packet.data.len()).sum::<usize>();
    let (codec, usual) = encode(&["-c:v", "mjpeg"]);
    assert_eq!(codec, Codec::Mjpeg);
    assert!(usual.iter().all(|packet| packet.data.starts_with(&[0xff, 0xd8])));
    let (_, small) = encode(&["-c:v", "mjpeg", "-q:v", "20"]);
    assert!(size(&small) * 3 < size(&usual) * 2, "{} and {}", size(&small), size(&usual));
    // However many are encoded at once.
    let (_, alone) = encode(&["-c:v", "mjpeg", "-threads", "1"]);
    assert!(alone.iter().zip(&usual).all(|(a, b)| (a.pts, &a.data) == (b.pts, &b.data)));

    let (codec, png) = encode(&["-c:v", "png"]);
    assert_eq!(codec, Codec::Png);
    assert!(png.iter().all(|packet| packet.data.starts_with(b"\x89PNG")));
}

#[test]
fn pictures_can_be_left_as_they_are() {
    let folder = Folder::new("raw");
    // A width that isn't a multiple of four, and an odd height.
    let input = ["-i", H264_AAC, "-an", "-frames:v", "3", "-vf", "scale=90:51"];
    let (mut copy, file) = folder.avi(&[&input[..], &["-c:v", "rawvideo"]].concat());
    assert!(matches!(codecs(&copy)[..], [Codec::RawVideo(_)]), "{:?}", codecs(&copy));
    assert_eq!(rate(&file), (25, 1));
    assert!(file.windows(4).any(|bytes| bytes == b"I420"));
    let packets = packets(&mut copy);

    let plain = folder.0.join("out.yuv");
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .args(input)
        .args(["-f", "rawvideo"])
        .arg(&plain)
        .status();
    assert!(run.unwrap().success());
    let plain = std::fs::read(plain).unwrap();
    assert_eq!(plain.len(), 3 * (90 * 51 + 2 * 45 * 26));
    assert!(packets.iter().map(|packet| &packet.data[..]).eq(plain.chunks(plain.len() / 3)));
}

#[test]
fn every_picture_has_a_place_at_its_time() {
    let folder = Folder::new("times");
    let mut source = Mp4Demuxer::new(&std::fs::read(H264_AAC).unwrap()).unwrap();
    let track = source.tracks()[0].clone();
    assert!(matches!(track.kind, TrackKind::Video { .. }));
    // The second half comes half a second later.
    let mut sent = packets(&mut source);
    sent.retain(|packet| packet.track == track.id);
    let half = sent.len() / 2;
    let key = (half..sent.len()).find(|&n| sent[n].keyframe).unwrap_or(half);
    for packet in &mut sent[key..] {
        packet.pts += std::time::Duration::from_millis(500);
    }
    let mut mkv = Vec::new();
    let mut muxer = MkvMuxer::new(&mut mkv, vec![track]).unwrap();
    sent.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    let input = folder.0.join("in.mkv");
    std::fs::write(&input, mkv).unwrap();

    let (mut copy, file) = folder.avi(&["-i", input.to_str().unwrap(), "-c", "copy"]);
    let (frames, units) = rate(&file);
    let each = f64::from(units) / f64::from(frames);
    let got = packets(&mut copy);
    assert_eq!(got.len(), sent.len());
    for (packet, sent) in got.iter().zip(&sent) {
        assert!(packet.pts.abs_diff(sent.pts).as_secs_f64() < each * 0.6, "{:?}", sent.pts);
    }
}
