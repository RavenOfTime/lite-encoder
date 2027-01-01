//! HE-AAC: spectral band replication and parametric stereo against ffmpeg's float
//! decoder, the ways to announce them, what containers and `liteenc` make of the
//! doubled rate, and damaged streams.
//!
//! The streams are random ones, so that they have what encoders seldom write. They
//! and the numbers to compare with are described in `tests/fixtures/README.md`.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lite_encoder::codec::aac::adts::AdtsReader;
use lite_encoder::codec::aac::{output_format, AacDecoder};
use lite_encoder::demux::{
    AdtsDemuxer, AviDemuxer, Demuxer, FlvDemuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer,
};
use lite_encoder::media::{Packet, Track, TrackKind};
use lite_encoder::mux::{AdtsMuxer, AviMuxer, FlvMuxer, MkvMuxer, Mp4Muxer, TsMuxer};

const MONO: &[u8] = include_bytes!("fixtures/he-aac-mono-24k.aac");
const MONO_MARKS: &[u8] = include_bytes!("fixtures/he-aac-mono-24k.marks");
const STEREO: &[u8] = include_bytes!("fixtures/he-aac-stereo-22k.aac");
const STEREO_MARKS: &[u8] = include_bytes!("fixtures/he-aac-stereo-22k.marks");
/// The same stream with the output at the rate of the core.
const STEREO_HALF_MARKS: &[u8] = include_bytes!("fixtures/he-aac-stereo-22k-half.marks");
const SURROUND: &[u8] = include_bytes!("fixtures/he-aac-51-24k.aac");
const SURROUND_MARKS: &[u8] = include_bytes!("fixtures/he-aac-51-24k.marks");
const PARAMETRIC: &[u8] = include_bytes!("fixtures/he-aac-v2-24k.aac");
const PARAMETRIC_MARKS: &[u8] = include_bytes!("fixtures/he-aac-v2-24k.marks");
/// With 24 kHz of output and all the numbers of bands.
const PARAMETRIC_LOW: &[u8] = include_bytes!("fixtures/he-aac-v2-12k.aac");
const PARAMETRIC_LOW_MARKS: &[u8] = include_bytes!("fixtures/he-aac-v2-12k.marks");

/// The setup record that the headers stand for, and the packets.
fn read(file: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut reader = AdtsReader::new(file);
    let (mut record, mut packets) = (Vec::new(), Vec::new());
    while let Some(frame) = reader.next_frame().unwrap() {
        record = frame.header.audio_specific_config().unwrap();
        packets.push(frame.raw_data_block.to_vec());
    }
    (record, packets)
}

/// Rate, channels and samples.
fn decode(record: &[u8], packets: &[Vec<u8>]) -> (u32, u16, Vec<f32>) {
    let mut decoder = AacDecoder::new(record).unwrap();
    let mut samples = Vec::new();
    for packet in packets {
        let block = decoder.decode(packet).unwrap();
        assert_eq!((block.sample_rate, block.channels), (decoder.sample_rate(), decoder.channels()));
        samples.extend(block.samples);
    }
    (decoder.sample_rate(), decoder.channels(), samples)
}

/// Samples in one mark.
const MARK: usize = 512;

/// So many marks at the start of parametric stereo are no use. Before the first
/// parameters come, both channels are the same, says the text. In ffmpeg they are silent.
const PARAMETRIC_START: usize = 3 * 2048 / MARK;

/// For every 512 samples of each channel their sum with random signs. A few bytes
/// that no difference in any of the samples gets past.
fn marks(samples: &[f32], channels: usize) -> Vec<f32> {
    let mut marks = Vec::new();
    for part in samples.chunks(MARK * channels) {
        for channel in 0..channels {
            let mut state = 1u32;
            let sum = part[channel..].iter().step_by(channels).map(|&sample| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                f64::from(if state >> 31 == 1 { sample } else { -sample })
            });
            marks.push(sum.sum::<f64>() as f32);
        }
    }
    marks
}

/// Compares with ffmpeg's samples. Differences of 1e-4 of full scale would show up as
/// 2e-3 here, and those that rounding makes stay below 3e-4. The first `from` marks of
/// each channel are left out.
fn check(samples: &[f32], channels: u16, expected: &[u8], from: usize) {
    let ours = marks(samples, channels.into());
    let expected: Vec<f32> =
        expected.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect();
    assert_eq!(ours.len(), expected.len());
    let pairs = ours.iter().zip(&expected).enumerate();
    for (i, (ours, expected)) in pairs.skip(from * usize::from(channels)) {
        let (part, channel) = (i / usize::from(channels), i % usize::from(channels));
        assert!(
            (ours - expected).abs() < 6e-4,
            "samples from {} on, channel {channel}: {ours} instead of {expected}",
            part * MARK
        );
    }
}

#[test]
fn the_high_band_is_that_of_ffmpeg() {
    for (file, expected, format) in [
        (MONO, MONO_MARKS, (48_000, 2)),
        (STEREO, STEREO_MARKS, (44_100, 2)),
        (SURROUND, SURROUND_MARKS, (48_000, 6)),
    ] {
        let (record, packets) = read(file);
        let (rate, channels, samples) = decode(&record, &packets);
        assert_eq!((rate, channels), format);
        assert_eq!(samples.len(), packets.len() * 2048 * usize::from(channels));
        check(&samples, channels, expected, 0);
    }
}

#[test]
fn parametric_stereo_is_that_of_ffmpeg() {
    for (file, expected, rate) in
        [(PARAMETRIC, PARAMETRIC_MARKS, 48_000), (PARAMETRIC_LOW, PARAMETRIC_LOW_MARKS, 24_000)]
    {
        let (record, packets) = read(file);
        let (got, channels, samples) = decode(&record, &packets);
        assert_eq!((got, channels), (rate, 2));
        check(&samples, 2, expected, PARAMETRIC_START);
        // It is no mono sound in both channels.
        assert!(samples.as_chunks::<2>().0.iter().any(|[left, right]| (left - right).abs() > 0.01));
    }
}

/// Pack `(value, bit count)` fields into bytes, most significant bit first.
fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
    let mut bits = Vec::new();
    for &(value, count) in fields {
        bits.extend((0..count).rev().map(|i| (value >> i & 1) as u8));
    }
    let byte = |bits: &[u8]| bits.iter().enumerate().fold(0, |byte, (i, bit)| byte | bit << (7 - i));
    bits.chunks(8).map(byte).collect()
}

/// The core: type 2, 24 kHz, so many channels, 1024 samples.
fn core(channels: u32) -> Vec<(u32, u32)> {
    vec![(2, 5), (6, 4), (channels, 4), (0, 3)]
}

/// The announcement behind it that old decoders don't see, with the index of the output
/// rate.
fn behind(channels: u32, rate: u32) -> Vec<(u32, u32)> {
    [core(channels), vec![(0x2b7, 11), (5, 5), (1, 1), (rate, 4)]].concat()
}

/// The announcement in front, with type 5 or 29.
fn in_front(kind: u32, channels: u32, rate: u32) -> Vec<(u32, u32)> {
    vec![(kind, 5), (6, 4), (channels, 4), (rate, 4), (2, 5), (0, 3)]
}

/// The payloads of all packets taken out: a fill element without any data, as long as
/// before.
fn without_payload(packet: &[u8]) -> Vec<u8> {
    // The payload is the last element. Its type comes behind 3 bits of id and 4 or 12 of
    // length, somewhere in the packet, at any bit.
    let mut bits: Vec<u8> =
        packet.iter().flat_map(|byte| (0..8).rev().map(move |i| byte >> i & 1)).collect();
    let number = |bits: &[u8]| bits.iter().fold(0usize, |all, &bit| all << 1 | usize::from(bit));
    let end = bits.len();
    let start = (0..end - 19)
        .rev()
        .find(|&at| {
            let long = number(&bits[at + 3..at + 7]) == 15;
            let head = if long { 15 } else { 7 };
            let count = if long {
                14 + number(&bits[at + 7..at + 15])
            } else {
                number(&bits[at + 3..at + 7])
            };
            let rest = (at + head + 8 * count).checked_sub(end - 11);
            number(&bits[at..at + 3]) == 6
                && matches!(number(&bits[at + head..at + head + 4]), 13 | 14)
                // Then only the end is left, and what fills up the last byte.
                && rest.is_some_and(|rest| rest < 9)
        })
        .expect("a payload");
    let head = if number(&bits[start + 3..start + 7]) == 15 { 15 } else { 7 };
    bits[start + head..start + head + 4].fill(0);
    bits.chunks(8).map(|bits| number(bits) as u8).collect()
}

#[test]
fn every_way_to_announce_it_gives_the_same_sound() {
    for (file, count) in [(MONO, 1), (PARAMETRIC, 1), (SURROUND, 6)] {
        let (record, packets) = read(file);
        let sound = decode(&record, &packets);
        for record in [behind(count, 3), in_front(5, count, 3), in_front(29, count, 3)] {
            assert!(decode(&pack(&record), &packets) == sound, "{record:x?}");
        }
        // 44.1 kHz is not what comes out of 24 kHz, whatever the record says.
        assert!(decode(&pack(&in_front(5, count, 4)), &packets) == sound);
    }
    // Without parametric stereo there is one channel. Else there are two, even if there
    // is nothing for a second one to be heard.
    let (record, packets) = read(MONO);
    let (rate, _, both) = decode(&record, &packets);
    let alone = decode(&pack(&[behind(1, 3), vec![(0x548, 11), (0, 1)]].concat()), &packets);
    assert_eq!((alone.0, alone.1), (rate, 1));
    assert!(both.as_chunks::<2>().0.iter().map(|[left, _]| left).eq(&alone.2));
    assert!(both.as_chunks::<2>().0.iter().all(|[left, right]| left == right));
}

#[test]
fn an_output_at_the_rate_of_the_core_has_the_lower_half_of_the_bands() {
    // 22.05 kHz over 22.05 kHz.
    let (_, packets) = read(STEREO);
    let record = pack(&[(5, 5), (7, 4), (2, 4), (7, 4), (2, 5), (0, 3)]);
    let (rate, channels, samples) = decode(&record, &packets);
    assert_eq!((rate, channels, samples.len()), (22_050, 2, packets.len() * 2048));
    check(&samples, 2, STEREO_HALF_MARKS, 0);
}

#[test]
fn the_first_packet_decides_where_nothing_is_announced() {
    let (record, packets) = read(MONO);
    let bare: Vec<Vec<u8>> = packets.iter().map(|packet| without_payload(packet)).collect();
    let (rate, channels, plain) = decode(&record, &bare);
    assert_eq!((rate, channels, plain.len()), (24_000, 1, packets.len() * 1024));

    // Payloads that come later are left alone, and so are those of a stream that says
    // it has none.
    let late = [&bare[..1], &packets[1..]].concat();
    assert!(decode(&record, &late) == (24_000, 1, plain.clone()));
    let none = pack(&[core(1), vec![(0x2b7, 11), (5, 5), (0, 1)]].concat());
    assert!(decode(&none, &packets) == (24_000, 1, plain.clone()));

    // Announced, the rate is doubled from the start, and the high band comes later.
    let (rate, channels, samples) = decode(&pack(&behind(1, 3)), &late);
    assert_eq!((rate, channels, samples.len()), (48_000, 2, packets.len() * 4096));

    let format = |record: &[u8], packet: &[u8]| output_format(record, packet).unwrap();
    assert_eq!(format(&record, &packets[0]), (48_000, 2));
    assert_eq!(format(&record, &bare[0]), (24_000, 1));
    assert_eq!(format(&none, &packets[0]), (24_000, 1));
    assert_eq!(format(&pack(&behind(1, 3)), &[]), (48_000, 2));
    assert_eq!(output_format(&[], &packets[0]), None);
}

/// The size of the samples of each frame.
fn levels(samples: &[f32], frame: usize) -> Vec<f32> {
    samples.chunks(frame).map(|part| part.iter().map(|x| x * x).sum::<f32>().sqrt()).collect()
}

#[test]
fn a_lost_payload_costs_its_frame_the_high_band_only() {
    let (record, packets) = read(MONO);
    let (.., whole) = decode(&record, &packets);
    let bare: Vec<Vec<u8>> = packets.iter().map(|packet| without_payload(packet)).collect();
    let (.., plain) = decode(&pack(&behind(1, 3)), &bare);

    // The payloads have a check. In this one, a bit is turned over.
    let mut damaged = packets.clone();
    let place = damaged[3].len() - 6;
    damaged[3][place] ^= 0x10;
    let mut missing = packets.clone();
    missing[3].clone_from(&bare[3]);
    let (.., damaged) = decode(&record, &damaged);
    let (.., missing) = decode(&record, &missing);
    assert!(damaged == missing);

    // Behind the filters' delay, the frame has the core and nothing else.
    let frame = 4096;
    let middle = 3 * frame + 2200..4 * frame;
    let far = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(far(&missing[middle.clone()], &plain[middle.clone()]) < 1e-6);
    assert!(far(&missing[middle.clone()], &whole[middle]) > 1e-3);
    assert!(missing[..3 * frame] == whole[..3 * frame]);
    // Two frames later it is all back, at the same level.
    let (missing, whole) = (levels(&missing, frame), levels(&whole, frame));
    for (after, before) in missing.iter().zip(&whole).skip(5) {
        assert!((after / before - 1.0).abs() < 0.1, "{missing:?} {whole:?}");
    }
}

/// One stream in a container, read back.
fn read_track(demuxer: &mut dyn Demuxer) -> (Track, Vec<Packet>) {
    let track = demuxer.tracks()[0].clone();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        packets.push(packet);
    }
    (track, packets)
}

/// `packets` of `track` in each container that can hold them, and its name.
fn containers(track: &Track, packets: &[Packet]) -> Vec<(&'static str, Vec<u8>)> {
    let tracks = || vec![track.clone()];
    macro_rules! write {
        ($name:literal, $new:expr) => {{
            let mut file = std::io::Cursor::new(Vec::new());
            {
                let mut muxer = $new(&mut file).unwrap();
                for packet in packets {
                    muxer.write_packet(packet).unwrap();
                }
                muxer.finalize().unwrap();
            }
            ($name, file.into_inner())
        }};
    }
    vec![
        write!("mp4", |file| Mp4Muxer::new(file, tracks())),
        write!("mkv", |file| MkvMuxer::new(file, tracks())),
        write!("ts", |file| TsMuxer::new(file, tracks())),
        write!("flv", |file| FlvMuxer::new(file, tracks())),
        write!("avi", |file| AviMuxer::new(file, tracks(), (25, 1))),
        write!("aac", |file| AdtsMuxer::new(file, tracks())),
    ]
}

fn open(name: &str, file: &[u8]) -> Box<dyn Demuxer> {
    match name {
        "mp4" => Box::new(Mp4Demuxer::new(file).unwrap()),
        "mkv" => Box::new(MkvDemuxer::new(file).unwrap()),
        "ts" => Box::new(TsDemuxer::new(file).unwrap()),
        "flv" => Box::new(FlvDemuxer::new(file).unwrap()),
        "avi" => Box::new(AviDemuxer::new(file).unwrap()),
        _ => Box::new(AdtsDemuxer::new(file).unwrap()),
    }
}

#[test]
fn containers_know_the_rate_and_the_channels_of_the_output() {
    for (file, rate, channels) in
        [(MONO, 48_000, 2), (STEREO, 44_100, 2), (SURROUND, 48_000, 6), (PARAMETRIC_LOW, 24_000, 2)]
    {
        let (track, packets) = read_track(&mut AdtsDemuxer::new(file).unwrap());
        let format = |track: &Track| match track.kind {
            TrackKind::Audio { sample_rate, channels } => (sample_rate, channels),
            _ => unreachable!("it is sound"),
        };
        assert_eq!(format(&track), (rate, channels));
        let sound = decode(&track.extra_data, &read(file).1);
        let own = read(file).0;
        let index = u32::from(own[0] & 7) << 1 | u32::from(own[1] >> 7);
        // Type 5 in front of the core, with the output rate three places up in the list.
        let explicit = |kind| {
            let fields = [(kind, 5), (index, 4), (channels.into(), 4), (index - 3, 4), (2, 5), (0, 3)];
            Track { extra_data: pack(&fields), ..track.clone() }
        };
        let tracks = match channels {
            2 if file != STEREO => vec![track.clone()],
            _ => vec![track.clone(), explicit(5)],
        };
        for track in &tracks {
            for (name, file) in containers(track, &packets) {
                let (copy, copies) = read_track(&mut *open(name, &file));
                assert_eq!(format(&copy), (rate, channels), "{name}");
                assert_eq!(copies.len(), packets.len(), "{name}");
                for (i, (copy, packet)) in copies.iter().zip(&packets).enumerate() {
                    assert_eq!(copy.data, packet.data, "{name}");
                    // Matroska and FLV round to milliseconds.
                    let time = Duration::from_nanos(i as u64 * 2048 * 1_000_000_000 / u64::from(rate));
                    let gap = (copy.pts - copies[0].pts).abs_diff(time);
                    assert!(gap <= Duration::from_micros(1100), "{name} {i}: {:?}", copy.pts);
                }
                let data: Vec<Vec<u8>> = copies.iter().map(|packet| packet.data.to_vec()).collect();
                assert!(decode(&copy.extra_data, &data) == sound, "{name}");
            }
        }
    }
}

#[test]
fn matroska_states_both_rates() {
    let (track, packets) = read_track(&mut AdtsDemuxer::new(STEREO).unwrap());
    let mut file = Vec::new();
    let mut muxer = MkvMuxer::new(&mut file, vec![track]).unwrap();
    muxer.write_packet(&packets[0]).unwrap();
    muxer.finalize().unwrap();
    // `SamplingFrequency` and `OutputSamplingFrequency`, 8 bytes each.
    let states = |id: &[u8], rate: f64| {
        let element = [id, &[0x88], &rate.to_be_bytes()].concat();
        file.windows(element.len()).any(|bytes| bytes == element)
    };
    assert!(states(&[0xb5], 22_050.0) && states(&[0x78, 0xb5], 44_100.0));
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-he-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn run(&self, args: &str) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split_whitespace())
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.success(), "{args}: {message}");
    }

    /// The samples of a WAV file with 32-bit floats.
    fn samples(&self, name: &str) -> Vec<f32> {
        let file = std::fs::read(self.0.join(name)).unwrap();
        let data = file.windows(4).position(|name| name == b"data").unwrap();
        file[data + 8..].as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn liteenc_decodes_and_copies_it() {
    let folder = Folder::new("copies");
    std::fs::write(folder.0.join("in.aac"), PARAMETRIC).unwrap();
    folder.run("-y -i in.aac -c:a pcm_f32le direct.wav");
    // Two channels and 48 kHz, says the header of the file.
    let file = std::fs::read(folder.0.join("direct.wav")).unwrap();
    let format = file.windows(4).position(|name| name == b"fmt ").unwrap() + 8;
    assert_eq!(file[format + 2..format + 8], [2, 0, 0x80, 0xbb, 0, 0]);
    let direct = folder.samples("direct.wav");
    check(&direct, 2, PARAMETRIC_MARKS, PARAMETRIC_START);
    // From one container to the next, and the sound of each is still the same.
    let mut from = "in.aac";
    for to in ["1.mp4", "2.mkv", "3.ts", "4.flv", "5.m4a", "6.aac"] {
        folder.run(&format!("-y -i {from} -c copy {to}"));
        folder.run(&format!("-y -i {to} -c:a pcm_f32le out.wav"));
        assert!(folder.samples("out.wav") == direct, "{to}");
        from = to;
    }
}

#[test]
fn without_avx2_the_samples_are_the_same() {
    let folder = Folder::new("plain");
    for (i, file) in [MONO, STEREO, PARAMETRIC, PARAMETRIC_LOW].iter().enumerate() {
        std::fs::write(folder.0.join("in.aac"), file).unwrap();
        folder.run("-y -i in.aac -c:a pcm_f32le fast.wav");
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&folder.0)
            .env("LITE_ENCODER_AVX2", "off")
            .args(["-y", "-i", "in.aac", "-c:a", "pcm_f32le", "plain.wav"])
            .status();
        assert!(run.unwrap().success());
        let bits = |name| folder.samples(name).iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(bits("fast.wav") == bits("plain.wav"), "file {i}");
    }
}

#[test]
fn damaged_streams_never_panic() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 20) as usize % below
    };
    for file in [MONO, STEREO, SURROUND, PARAMETRIC, PARAMETRIC_LOW] {
        let (record, packets) = read(file);
        for _ in 0..30 {
            let mut decoder = AacDecoder::new(&record).unwrap();
            for packet in &packets {
                let mut packet = packet.clone();
                for _ in 0..random(4) {
                    let at = random(packet.len());
                    packet[at] ^= 1 << random(8);
                }
                if random(20) == 0 {
                    packet.truncate(random(packet.len()));
                }
                if let Ok(block) = decoder.decode(&packet) {
                    assert!(block.samples.iter().all(|sample| sample.is_finite()));
                    let format = (block.sample_rate, block.channels);
                    assert_eq!(format, (decoder.sample_rate(), decoder.channels()));
                }
            }
        }
    }
}
