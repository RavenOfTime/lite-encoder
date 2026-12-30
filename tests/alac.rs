//! ALAC in files: what ffmpeg made decodes to the samples it has itself, and
//! what `liteenc` makes comes back bit by bit.
//!
//! That ffmpeg reads our files with 1 to 7 channels to the same samples was
//! checked by hand. The fixtures are described in `tests/fixtures/README.md`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use lite_encoder::audio::{packet_frames, ChannelLayout};
use lite_encoder::codec::alac::{speaker_mask, AlacDecoder, AlacEncoder, Setup, FRAME};
use lite_encoder::codec::flac::md5::Md5;
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackKind};

const STEREO: &[u8] = include_bytes!("fixtures/alac-s24-stereo.m4a");
const SURROUND: &[u8] = include_bytes!("fixtures/alac-s16-51.mov");
const WIDE: &[u8] = include_bytes!("fixtures/alac-s16-71wide.mka");

/// The sound track of an MP4 or Matroska file, and its packets.
fn read(file: &[u8]) -> (Track, Vec<Packet>) {
    let mut demuxer: Box<dyn Demuxer> = if file.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        Box::new(MkvDemuxer::new(file).unwrap())
    } else {
        Box::new(Mp4Demuxer::new(file).unwrap())
    };
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    let [track] = demuxer.tracks() else { panic!("{:?}", demuxer.tracks()) };
    (track.clone(), packets)
}

/// Sample rate and channels, as the file says.
fn format(track: &Track) -> (u32, u8) {
    let TrackKind::Audio { sample_rate, channels } = track.kind else { panic!("{:?}", track.kind) };
    (sample_rate, channels)
}

/// The interleaved samples of all packets, whose lengths are checked.
fn decode(track: &Track, packets: &[Packet]) -> Vec<i32> {
    let mut decoder = AlacDecoder::new(&track.extra_data).unwrap();
    let channels = usize::from(decoder.setup().channels);
    let mut samples = Vec::new();
    for packet in packets {
        let block = decoder.decode(&packet.data).unwrap();
        let length = block.samples.len() / channels;
        assert_eq!(packet_frames(track, &packet.data), Some(length as u32));
        samples.extend(block.samples);
    }
    samples
}

/// The MD5 of samples of `bits` as ffmpeg writes them with `pcm_s24le`.
fn md5(samples: &[i32], bits: u8) -> String {
    let mut md5 = Md5::new();
    for sample in samples {
        md5.update(&(sample << (24 - bits)).to_le_bytes()[..3]);
    }
    md5.finish().iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn files_from_ffmpeg() {
    for (file, rate, channels, bits, length, expected) in [
        (STEREO, 44_100, 2, 24, 9_702, "d05d2c67fac0aabc5400282a83320cb6"),
        (SURROUND, 48_000, 6, 16, 4_800, "f804a543f5c05a8f821ed42bf2717062"),
        (WIDE, 48_000, 8, 16, 4_800, "d713cce7beaa3af2ff2becc8641e6995"),
    ] {
        let (track, packets) = read(file);
        assert_eq!(track.codec, Codec::Alac);
        assert_eq!(format(&track), (rate, channels));
        let setup = Setup::read(&track.extra_data).unwrap();
        assert_eq!((setup.sample_rate, setup.channels, setup.bits), (rate, channels, bits));
        let samples = decode(&track, &packets);
        assert_eq!(samples.len(), length * usize::from(channels));
        assert_eq!(md5(&samples, bits), expected);
    }
}

#[test]
fn every_number_of_channels_has_speakers() {
    for channels in 1..=8 {
        let layout = ChannelLayout::from_mask(speaker_mask(channels)).unwrap();
        assert_eq!(layout.channels(), usize::from(channels));
    }
}

/// Noise, silence and tones of `channels`, `length` samples each.
fn sound(channels: usize, length: usize, bits: u32) -> Vec<i32> {
    let mut state = 1_u32;
    let top = f64::from(1 << (bits - 1)) - 1.0;
    (0..length * channels)
        .map(|n| {
            let (at, channel) = (n / channels, n % channels);
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            match at / 5_000 {
                // As loud as can be, one sign and the other.
                0 => state as i32 >> (32 - bits),
                1 => 0,
                2 => if at % 40 < 20 { top as i32 } else { -top as i32 - 1 },
                _ => {
                    let angle = at as f64 * 0.02 * (1.0 + channel as f64 * 0.37);
                    (angle.sin() * top * 0.7) as i32 + (state >> 27) as i32
                }
            }
        })
        .collect()
}

#[test]
fn what_is_encoded_comes_back() {
    for bits in [16, 24] {
        for channels in 1..=8_u16 {
            let samples = sound(channels.into(), 22_345, bits);
            let mut encoder = AlacEncoder::new(channels, 48_000, bits as u8).unwrap();
            let size = FRAME * usize::from(channels);
            let packets: Vec<Vec<u8>> =
                samples.chunks(size).map(|samples| encoder.encode(samples).unwrap()).collect();
            let setup = encoder.setup();
            assert_eq!(setup.max_packet as usize, packets.iter().map(Vec::len).max().unwrap());
            let mut decoder = AlacDecoder::new(&setup.to_bytes()).unwrap();
            let decoded: Vec<i32> =
                packets.iter().flat_map(|packet| decoder.decode(packet).unwrap().samples).collect();
            assert!(decoded == samples, "{channels} channels of {bits} bits");
        }
    }
}

#[test]
fn an_encoder_refuses_what_alac_does_not_have() {
    for (channels, bits) in [(0, 16), (9, 16), (2, 8), (2, 32)] {
        assert!(AlacEncoder::new(channels, 48_000, bits).is_err());
    }
    let mut encoder = AlacEncoder::new(2, 48_000, 16).unwrap();
    for length in [0, 3, 2 * FRAME + 2] {
        assert!(encoder.encode(&vec![0; length]).is_err(), "{length}");
    }
}

/// Damaged packets are refused or give other samples, and never more than a
/// packet can have.
#[test]
fn damaged_packets() {
    for file in [STEREO, SURROUND, WIDE] {
        let (track, packets) = read(file);
        let mut decoder = AlacDecoder::new(&track.extra_data).unwrap();
        let most = decoder.setup().frame_length as usize * usize::from(decoder.setup().channels);
        let packet = &packets.last().unwrap().data;
        let mut check = |data: &[u8]| {
            if let Ok(block) = decoder.decode(data) {
                assert!(block.samples.len() <= most);
            }
        };
        for length in 0..packet.len().min(600) {
            check(&packet[..length]);
        }
        let mut state = 1_u32;
        for at in (0..200).chain((200..packet.len()).step_by(37)) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let mut damaged = packet.to_vec();
            damaged[at] ^= (state >> 24) as u8 | 1;
            check(&damaged);
            damaged[at] = 0xff;
            check(&damaged);
        }
    }
}

// ----------------------------------------------------------------- liteenc --

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-alac-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn write(&self, name: &str, data: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, data).unwrap();
        path
    }

    /// Run `liteenc -i INPUT ARGS OUTPUT`.
    fn run(&self, input: &Path, args: &[&str], output: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .args(["-y", "-nostats", "-i"])
            .arg(input)
            .args(args)
            .arg(self.0.join(output))
            .output()
            .unwrap()
    }

    /// The same, for what has to work.
    fn convert(&self, input: &Path, args: &[&str], output: &str) -> PathBuf {
        let run = self.run(input, args, output);
        assert!(run.status.success(), "{args:?} {output}: {}", String::from_utf8_lossy(&run.stderr));
        self.0.join(output)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn liteenc_keeps_every_sample() {
    let folder = Folder::new("samples");
    for (name, file, bits) in [("a.m4a", STEREO, 24), ("b.mov", SURROUND, 16), ("c.mka", WIDE, 16)] {
        let (track, packets) = read(file);
        let samples = decode(&track, &packets);
        let input = folder.write(name, file);
        for output in ["out.m4a", "out.mov", "out.mkv"] {
            for flac_between in [false, true] {
                let made = if flac_between && name != "c.mka" {
                    let flac = folder.convert(&input, &["-c:a", "flac"], "between.flac");
                    folder.convert(&flac, &["-c:a", "alac"], output)
                } else {
                    folder.convert(&input, &["-c:a", "alac"], output)
                };
                let (made, packets) = read(&std::fs::read(made).unwrap());
                assert_eq!((made.codec, format(&made)), (Codec::Alac, format(&track)));
                // As fine as the source and no finer.
                let setup = Setup::read(&made.extra_data).unwrap();
                assert_eq!(setup.bits, bits, "{name} to {output}");
                // Final numbers, though they stand in front of the packets.
                if output != "out.mkv" {
                    let most = packets.iter().map(|packet| packet.data.len()).max().unwrap();
                    assert_eq!(setup.max_packet as usize, most, "{name} to {output}");
                }
                assert!(decode(&made, &packets) == samples, "{name} to {output}");
            }
        }
    }
}

#[test]
fn liteenc_says_what_alac_does_not_have() {
    let folder = Folder::new("refused");
    let stereo = folder.write("in.m4a", STEREO);
    let refused = |args: &[&str], output: &str, word: &str| {
        let run = folder.run(&stereo, args, output);
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(!run.status.success() && message.contains(word), "{args:?}: {message}");
        assert!(!folder.0.join(output).exists());
    };
    refused(&["-c:a", "alac", "-ac", "8"], "wide.m4a", "-ac 6");
    refused(&["-c:a", "alac"], "out.webm", "alac");
    refused(&["-c:a", "alac", "-b:a", "128k"], "rate.m4a", "-b:a");
}

#[test]
fn liteenc_takes_the_options_for_the_samples() {
    let folder = Folder::new("options");
    let stereo = folder.write("in.m4a", STEREO);
    for (args, bits, rate, channels) in [
        (&["-sample_fmt", "s16"][..], 16, 44_100, 2),
        (&["-sample_fmt", "s16p"], 16, 44_100, 2),
        (&["-sample_fmt", "s32p", "-ar", "48000"], 24, 48_000, 2),
        (&["-ac", "4"], 24, 44_100, 4),
        (&["-ac", "1", "-ar", "96000"], 24, 96_000, 1),
    ] {
        let made = folder.convert(&stereo, &[&["-c:a", "alac"], args].concat(), "out.m4a");
        let (track, packets) = read(&std::fs::read(made).unwrap());
        let setup = Setup::read(&track.extra_data).unwrap();
        assert_eq!((setup.bits, setup.sample_rate, setup.channels), (bits, rate, channels));
        let length = decode(&track, &packets).len() as u64 / u64::from(channels);
        assert_eq!(length, (9_702 * u64::from(rate)).div_ceil(44_100), "{args:?}");
    }
}
