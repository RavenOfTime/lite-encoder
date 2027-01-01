//! DTS: what the decoder makes of it, and what goes into every container that
//! carries it comes out again. `liteenc` reads, copies and decodes it.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

mod ts_tools;

use std::cell::RefCell;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::time::Duration;

use lite_encoder::audio::Speaker;
use lite_encoder::codec::dts::{DtsDecoder, PacketInfo, PacketReader, Profile, WordFormat};
use lite_encoder::demux::{
    Demuxer, DtsDemuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer, WavDemuxer,
};
use lite_encoder::media::{Codec, Packet, Track, TrackKind};
use lite_encoder::mux::mp4::{FragmentOptions, FragmentedMp4Muxer};
use lite_encoder::mux::{FramesMuxer, MkvMuxer, Mp4Muxer, TsMuxer};
use lite_encoder::probe::{probe, Container};
use ts_tools::Builder;

/// 5.1 at 48 kHz: seven packets of 1024 bytes and 512 samples.
const FIVE: &[u8] = include_bytes!("fixtures/dts-5.1.dts");
/// Stereo at 44.1 kHz with prediction: eight packets of 372 bytes.
const STEREO: &[u8] = include_bytes!("fixtures/dts-stereo-44k.dts");
/// 7.1 at 96 kHz: two packets of noise, whose extension substream has more
/// precise bands, two more channels and the upper half of the frequencies.
const HIGH: &[u8] = include_bytes!("fixtures/dts-made-7.1-96k.dts");
/// Lossless 7.1 at 48 kHz in three sets of channels, with a core: three packets
/// of noise.
const LOSSLESS: &[u8] = include_bytes!("fixtures/dts-made-lossless.dts");

type Contents = (Vec<Track>, Vec<Packet>);

fn read(demuxer: &mut dyn Demuxer) -> Contents {
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        packets.push(packet);
    }
    (demuxer.tracks().to_vec(), packets)
}

fn read_raw(file: &[u8]) -> Contents {
    read(&mut DtsDemuxer::new(file).unwrap())
}

/// The samples of all packets, by speaker, in whole numbers of 24 bits or in
/// floats.
fn decode(file: &[u8], is_exact: bool) -> (Vec<Speaker>, Vec<Vec<f32>>) {
    let mut decoder = DtsDecoder::new();
    decoder.set_exact(is_exact);
    let mut all: Option<(Vec<Speaker>, Vec<Vec<f32>>)> = None;
    for packet in PacketReader::new(file) {
        let block = decoder.decode(packet).unwrap();
        let (speakers, planes) =
            all.get_or_insert_with(|| (block.speakers.clone(), vec![Vec::new(); block.planes.len()]));
        assert_eq!(*speakers, block.speakers);
        for (all, plane) in planes.iter_mut().zip(block.planes) {
            all.extend(plane);
        }
    }
    all.unwrap()
}

/// FNV-1a over the whole numbers, 32 bits each, one speaker after the other.
fn hash(planes: &[Vec<f32>]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for i in 0..planes[0].len() {
        for plane in planes {
            for byte in ((plane[i] * 8_388_608.0) as i32).to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    hash
}

#[test]
fn every_sample_is_that_of_other_decoders() {
    use Speaker::*;
    let five = vec![FrontLeft, FrontRight, FrontCentre, LowFrequency, SideLeft, SideRight];
    // The hashes are of what ffmpeg 8.1 gives with `-flags +bitexact`.
    for (file, speakers, samples, expected) in [
        (FIVE, five, 7 * 512, 0xcd63_7062_984c_c80b),
        (STEREO, vec![FrontLeft, FrontRight], 8 * 512, 0x92ae_759c_8cb6_7223),
    ] {
        let (found, exact) = decode(file, true);
        assert_eq!(found, speakers);
        assert!(exact.iter().all(|plane| plane.len() == samples));
        assert_eq!(hash(&exact), expected);
        let (_, floats) = decode(file, false);
        for ((exact, floats), speaker) in exact.iter().zip(&floats).zip(speakers) {
            // The two filters for low frequencies have different shapes.
            let tolerance = if speaker == LowFrequency { 0.05 } else { 1e-5 };
            let largest = exact.iter().zip(floats).fold(0.0, |most: f32, (a, b)| most.max((a - b).abs()));
            assert!(largest < tolerance, "{speaker:?}: {largest}");
        }
    }
}

#[test]
fn lossless_sound_is_the_same_to_the_last_bit() {
    use Speaker::*;
    let (speakers, mut planes) = decode(LOSSLESS, false);
    let both = [FrontLeft, FrontRight, FrontCentre, LowFrequency, BackLeft, BackRight, SideLeft, SideRight];
    assert_eq!(speakers, both);
    assert!(planes == decode(LOSSLESS, true).1);
    // ffmpeg 8.1 gives no more than the core for the first packet.
    planes.iter_mut().for_each(|plane| drop(plane.drain(..1024)));
    assert_eq!((planes[0].len(), hash(&planes)), (2048, 0x037b_1097_10c6_1761));
}

#[test]
fn a_packet_says_what_is_in_it() {
    let info = PacketInfo::read(FIVE).unwrap();
    assert_eq!(info.profile, Profile::Core);
    assert_eq!((info.sample_rate, info.samples, info.channels()), (48_000, 512, 6));
    let core = info.core.unwrap();
    assert_eq!((core.length, core.arrangement, core.lfe_spread), (1024, 9, 64));
    let info = PacketInfo::read(HIGH).unwrap();
    assert_eq!(info.profile, Profile::HighResolution);
    assert_eq!((info.sample_rate, info.samples, info.channels()), (96_000, 2048, 8));
    let info = PacketInfo::read(LOSSLESS).unwrap();
    assert_eq!((info.profile, info.bits), (Profile::Lossless, 24));
    assert_eq!((info.sample_rate, info.samples, info.channels()), (48_000, 1024, 8));
    assert_eq!(PacketInfo::read(&FIVE[1..]), None);
    assert_eq!(PacketInfo::read(&[]), None);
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

/// `contents` written into a container.
fn write(container: &str, (tracks, packets): &Contents) -> Vec<u8> {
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
        "dts" => write_with!(FramesMuxer::new(to, tracks.clone())),
        _ => {
            let options = FragmentOptions::default();
            write_with!(FragmentedMp4Muxer::new(to, tracks.clone(), options))
        }
    }
    out.0.take()
}

fn open(container: &str, file: &[u8]) -> Contents {
    match container {
        "mkv" => read(&mut MkvDemuxer::new(file).unwrap()),
        "ts" => read(&mut TsDemuxer::new(file).unwrap()),
        "dts" => read_raw(file),
        _ => read(&mut Mp4Demuxer::new(file).unwrap()),
    }
}

fn assert_track(track: &Track, rate: u32, count: u8) {
    assert_eq!(track.codec, Codec::DTS);
    let TrackKind::Audio { sample_rate, channels } = track.kind else {
        panic!("not a sound track");
    };
    assert_eq!((sample_rate, channels), (rate, count));
}

/// Checks that the packets are `expected`, and follow each other every `step`
/// seconds.
fn assert_packets(packets: &[Packet], expected: &[&[u8]], step: f64, name: &str) {
    assert_eq!(packets.len(), expected.len(), "{name}");
    let start = packets[0].pts;
    for (index, (packet, expected)) in packets.iter().zip(expected).enumerate() {
        assert!(packet.data == *expected, "{name}: packet {index} has other bytes");
        let time = (packet.pts - start).as_secs_f64();
        // Matroska has whole milliseconds.
        assert!((time - index as f64 * step).abs() < 0.0011, "{name}: packet {index} at {time}");
        assert!(packet.keyframe);
    }
}

/// Times and bytes.
fn plain(packets: &[Packet]) -> Vec<(Duration, &[u8])> {
    packets.iter().map(|packet| (packet.pts, &packet.data[..])).collect()
}

const CONTAINERS: [&str; 5] = ["dts", "mkv", "mp4", "ts", "fragments"];

#[test]
fn packets_and_times_stay_the_same_in_every_container() {
    for (file, rate, channels, samples) in [
        (FIVE, 48_000, 6, 512),
        (STEREO, 44_100, 2, 512),
        (HIGH, 96_000, 8, 2048),
        (LOSSLESS, 48_000, 8, 1024),
    ] {
        let raw = read_raw(file);
        let expected: Vec<&[u8]> = PacketReader::new(file).collect();
        assert_eq!(expected.concat(), file);
        let step = f64::from(samples) / f64::from(rate);
        for container in CONTAINERS {
            let (tracks, packets) = open(container, &write(container, &raw));
            assert_track(&tracks[0], rate, channels);
            assert_packets(&packets, &expected, step, container);
        }
        assert_eq!(write("dts", &raw), file);
    }
}

/// MP4 has four names for DTS, by what is in it, and a box of its own for each.
#[test]
fn mp4_files_can_name_it_in_four_ways() {
    let raw = read_raw(LOSSLESS);
    let file = write("mp4", &raw);
    let find = |name: &[u8]| file.windows(4).position(|bytes| bytes == name).unwrap();
    let (entry, setup) = (find(b"mp4a"), find(b"esds"));
    let (_, expected) = open("mp4", &file);
    assert_eq!(expected.len(), raw.1.len());
    for name in [b"dtsc", b"dtsh", b"dtsl", b"dtse"] {
        let mut file = file.clone();
        file[entry..][..4].copy_from_slice(name);
        file[setup..][..4].copy_from_slice(b"ddts");
        let (tracks, packets) = open("mp4", &file);
        assert_track(&tracks[0], 48_000, 8);
        assert!(plain(&packets) == plain(&expected));
    }
}

/// An extension substream of `length` bytes that has a sound header, and
/// nothing in it that anybody knows.
fn substream(length: usize) -> Vec<u8> {
    let mut bits = 0u128;
    // The sync word, a byte for users, number 0, short sizes, those of the
    // header and of everything, and no fields that never change. An asset with
    // a size, a descriptor with a size, and nothing more.
    let header = 20u32;
    let asset = length as u32 - header;
    let fields = [
        (0x6458_2025, 32), (0, 8), (0, 2), (0, 1), (header - 1, 8), (length as u32 - 1, 16),
        (0, 1), (asset - 1, 16), (7, 9),
    ];
    let mut count = 0;
    for (value, size) in fields {
        bits = bits << size | u128::from(value);
        count += size;
    }
    let mut out = (bits << (128 - count)).to_be_bytes().to_vec();
    out.resize(header as usize - 2, 0);
    // The check word: CRC-16 of CCITT over all behind the first five bytes.
    let crc = out[5..].iter().fold(0xffffu16, |crc, &byte| {
        (0..8).rev().fold(crc, |crc, bit| {
            let top = crc >> 15 ^ u16::from(byte >> bit & 1);
            (crc << 1) ^ (top * 0x1021)
        })
    });
    out.extend(crc.to_be_bytes());
    out.resize(length, 0x55);
    out
}

/// As on a Blu-ray disc: a core frame and its extensions are in a PES packet
/// each, and they are one packet of the sound.
#[test]
fn extensions_stay_with_their_core() {
    let extension = substream(300);
    let expected: Vec<Vec<u8>> =
        FIVE.chunks(1024).map(|core| [core, &extension].concat()).collect();
    let expected: Vec<&[u8]> = expected.iter().map(Vec::as_slice).collect();
    let step = 512.0 / 48_000.0;
    let file = expected.concat();
    let raw = read_raw(&file);
    assert_packets(&raw.1, &expected, step, "raw");
    for container in CONTAINERS {
        let (_, packets) = open(container, &write(container, &raw));
        assert_packets(&packets, &expected, step, container);
    }

    for (has_both_times, stream_type, descriptor) in
        [(true, 0x86, &b"\x05\x04HDMV"[..]), (false, 0x06, &[0x7b, 1, 0])]
    {
        let mut ts = Builder::default();
        ts.pat();
        ts.pmt(&[(stream_type, 0x100, descriptor)]);
        // It starts in the middle of a packet.
        ts.pes(0x100, 0xfd, Some(90_000 - 960), &extension);
        for (index, core) in FIVE.chunks(1024).enumerate() {
            let time = 90_000 + index as i64 * 960;
            ts.pes(0x100, 0xfd, Some(time), core);
            ts.pes(0x100, 0xfd, has_both_times.then_some(time), &extension);
        }
        let (tracks, packets) = read(&mut TsDemuxer::new(&ts.out).unwrap());
        assert_track(&tracks[0], 48_000, 6);
        assert_packets(&packets, &expected, step, "transport stream");
    }
}

/// A frame as it is on a CD: words of 14 bits, the low byte first, and zeros
/// up to the bytes that so many samples would take.
fn for_a_cd(file: &[u8], size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for frame in file.chunks(size) {
        let bit = |i: usize| frame.get(i / 8).map_or(0, |byte| byte >> (7 - i % 8) & 1);
        let mut stored = Vec::new();
        for word in 0..(8 * frame.len()).div_ceil(14) {
            let word = (0..14).fold(0, |all, i| all << 1 | i16::from(bit(14 * word + i)));
            // The two bits on top repeat the sign.
            stored.extend((word << 2 >> 2).to_le_bytes());
        }
        stored.resize(2048, 0);
        out.extend(stored);
    }
    out
}

fn wav(data: &[u8]) -> Vec<u8> {
    let mut out = b"RIFF".to_vec();
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt \x10\0\0\0\x01\0\x02\0");
    out.extend(44_100u32.to_le_bytes());
    out.extend((44_100u32 * 4).to_le_bytes());
    out.extend([4, 0, 16, 0]);
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out
}

#[test]
fn files_are_known_by_what_is_in_them() {
    let cd = for_a_cd(STEREO, 372);
    let swapped: Vec<u8> = FIVE.as_chunks::<2>().0.iter().flat_map(|&[a, b]| [b, a]).collect();
    for (name, file) in [("raw", FIVE), ("swapped", &swapped[..]), ("wav", &wav(&cd)[..])] {
        assert_eq!(probe(file, None).unwrap(), Container::Dts, "{name}");
    }
    // One frame is no proof, and neither are samples.
    assert_eq!(probe(&wav(&cd[..3000]), None).unwrap(), Container::Wav);
    assert_eq!(probe(&wav(&[1; 9000]), None).unwrap(), Container::Wav);
    assert!(probe(&FIVE[1..], None).is_err());

    // Whatever the words are like, the packets have those of the standard. The
    // last one of 14 bits can be padded.
    assert_eq!(WordFormat::detect(&cd), Some(WordFormat::Little14));
    let (tracks, packets) = read_raw(&wav(&cd));
    assert_track(&tracks[0], 44_100, 2);
    assert_eq!(packets.len(), 8);
    for (packet, expected) in packets.iter().zip(STEREO.chunks(372)) {
        assert!(packet.data.starts_with(expected) && packet.data.len() < 376);
    }
    assert!(plain(&read_raw(&swapped).1) == plain(&read_raw(FIVE).1));
}

#[test]
fn what_is_missing_takes_its_time() {
    let expected = read_raw(FIVE).1;
    // Something in front, two frames whose starts are damaged, and the end is
    // cut off.
    let mut file = [&b"junk"[..], &FIVE[..FIVE.len() - 100]].concat();
    file[4 + 1024] = 0;
    file[4 + 2 * 1024] = 0;
    let (_, packets) = read_raw(&file);
    assert_eq!(packets.len(), 5);
    assert!(plain(&packets[..1]) == plain(&expected[..1]));
    assert!(plain(&packets[1..4]) == plain(&expected[3..6]));
    assert_eq!((packets[4].pts, packets[4].data.len()), (expected[6].pts, 924));
}

/// A folder for the files of one test.
struct Folder(PathBuf);

impl Folder {
    fn new(test: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("lite-dts-{test}-{}", std::process::id()));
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

/// The samples of a WAV file of floats, one vector for each channel.
fn channels(file: &[u8]) -> Vec<Vec<f32>> {
    let (tracks, packets) = read(&mut WavDemuxer::new(file).unwrap());
    let TrackKind::Audio { channels: count, .. } = tracks[0].kind else {
        panic!("not a sound track");
    };
    let samples: Vec<f32> = packets
        .iter()
        .flat_map(|packet| packet.data.as_chunks::<4>().0)
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    let of = |channel| samples.iter().skip(channel).step_by(count.into()).copied().collect();
    (0..usize::from(count)).map(of).collect()
}

const AS_FLOATS: [&str; 2] = ["-c:a", "pcm_f32le"];

#[test]
fn liteenc_copies_and_decodes_it() {
    let folder = Folder::new("copy");
    let copy = ["-y", "-c", "copy"];
    let floats = ["-y", "-c:a", "pcm_f32le"];
    for file in [HIGH, LOSSLESS, FIVE] {
        std::fs::write(folder.0.join("0.dts"), file).unwrap();
        let expected = decode(file, false).1;
        let mut input = "0.dts";
        for output in ["1.mkv", "2.ts", "3.mp4", "4.mkv", "5.mp4", "6.ts", "7.dts"] {
            folder.liteenc(input, &copy, output);
            let decoded = channels(&folder.liteenc(output, &floats, "out.wav"));
            assert!(decoded == expected, "{output}");
            input = output;
        }
        assert!(std::fs::read(folder.0.join("7.dts")).unwrap() == file);
    }

    let args = ["-ac", "2", "-c:a", "pcm_f32le"];
    let stereo = channels(&folder.liteenc("0.dts", &args, "stereo.wav"));
    assert_eq!((stereo.len(), stereo[0].len()), (2, 7 * 512));
    assert!(stereo.iter().flatten().any(|sample| sample.abs() > 0.1));
}

/// A damaged packet is silent for as long as it would have played.
#[test]
fn liteenc_puts_silence_in_place_of_a_damaged_frame() {
    let folder = Folder::new("damage");
    let mut damaged = FIVE.to_vec();
    // The number of subframes and of channels.
    damaged[2 * 1024 + 13..][..8].fill(0xff);
    std::fs::write(folder.0.join("bad.dts"), damaged).unwrap();
    let good = decode(FIVE, false).1;
    let bad = channels(&folder.liteenc("bad.dts", &AS_FLOATS, "bad.wav"));
    for (good, bad) in good.iter().zip(&bad) {
        assert_eq!(bad.len(), good.len());
        assert_eq!(bad[..2 * 512], good[..2 * 512]);
        assert!(bad[2 * 512..3 * 512].iter().all(|&sample| sample == 0.0));
        // The filters reach back 512 samples, those for low frequencies too.
        assert_eq!(bad[4 * 512..], good[4 * 512..]);
    }
}
