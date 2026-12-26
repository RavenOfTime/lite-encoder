//! Vorbis decoding: samples against libvorbis, for files that it wrote itself and
//! for made streams with all that the format has, and lost and damaged packets.
//!
//! The fixtures and their expected samples are described in
//! `tests/fixtures/README.md`.

mod vorbis_tools;

use std::time::Duration;

use lite_encoder::audio::SampleClock;
use lite_encoder::codec::vorbis::{lead_in, split_headers, VorbisDecoder};
use lite_encoder::demux::{Demuxer, OggDemuxer};
use lite_encoder::media::{Packet, Track};
use vorbis_tools::{made, Bits, Dice};

const STEREO: &[u8] = include_bytes!("fixtures/ogg-vorbis-stereo.ogg");
const STEREO_EXPECTED: &[u8] = include_bytes!("fixtures/ogg-vorbis-stereo.f32-every61");
const SURROUND: &[u8] = include_bytes!("fixtures/ogg-vorbis-5.1.ogg");
const SURROUND_EXPECTED: &[u8] = include_bytes!("fixtures/ogg-vorbis-5.1.f32-every61");
const MADE_EXPECTED: &[u8] = include_bytes!("fixtures/vorbis-made.f32-every97");

/// The streams in `vorbis-made.f32-every97` and how many packets each has.
const SEEDS: std::ops::RangeInclusive<u64> = 1..=24;
const PACKETS: usize = 10;

fn read(file: &[u8]) -> (Track, Vec<Packet>) {
    let mut demuxer = OggDemuxer::new(file).unwrap();
    let track = demuxer.tracks()[0].clone();
    (track, std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect())
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// All that `packets` give, interleaved.
fn decode<'a>(setup: &[u8], packets: impl IntoIterator<Item = &'a [u8]>) -> Vec<f32> {
    let mut decoder = VorbisDecoder::new(setup).unwrap();
    let mut samples = Vec::new();
    for packet in packets {
        let sound = decoder.decode(packet).unwrap();
        samples.extend((0..sound[0].len()).flat_map(|i| sound.iter().map(move |c| c[i])));
    }
    samples
}

/// Every `step`th sample against libvorbis's, which are floats too. Returns how
/// many expected ones there are.
#[track_caller]
fn compare(samples: &[f32], step: usize, expected: &[f32], what: &str) -> usize {
    let count = samples.len().div_ceil(step);
    // The largest difference between single precision transforms goes with the
    // loudest sample.
    let loudest = samples.iter().fold(0.25f32, |loudest, sample| loudest.max(sample.abs()));
    for (i, (got, want)) in samples.iter().step_by(step).zip(&expected[..count]).enumerate() {
        assert!(
            (got - want).abs() <= loudest / 500_000.0,
            "{what}, sample {}: {got} against libvorbis's {want}",
            i * step,
        );
    }
    count
}

#[track_caller]
fn check_file(file: &[u8], channels: usize, expected: &[u8]) {
    let (track, packets) = read(file);
    let samples = decode(&track.extra_data, packets.iter().map(|packet| &packet.data[..]));
    // The first packet finishes nothing: in this crate, it stands for silence.
    let first = VorbisDecoder::new(&track.extra_data).unwrap().decode(&packets[0].data).unwrap();
    let (silence, sound) = samples.split_at(first[0].len() * channels);
    assert!(silence.iter().all(|&sample| sample == 0.0));
    let count = compare(sound, 61, &floats(expected), "file");
    assert_eq!(count, expected.len() / 4);
}

#[test]
fn files_give_the_samples_of_libvorbis() {
    // Short and long blocks, coupled.
    check_file(STEREO, 2, STEREO_EXPECTED);
    // Six channels, which Vorbis has in an order of its own.
    check_file(SURROUND, 6, SURROUND_EXPECTED);
}

/// Floors and residues of all types, codebooks of all kinds, submaps, and packets
/// that end anywhere.
#[test]
fn made_streams_give_the_samples_of_libvorbis() {
    let expected = floats(MADE_EXPECTED);
    let mut expected = &expected[..];
    for seed in SEEDS {
        let made = made(seed, PACKETS);
        let packets = made.packets.iter().map(|packet| &packet[..]);
        let samples = decode(&made.track.extra_data, packets);
        let first = VorbisDecoder::new(&made.track.extra_data).unwrap();
        let first = { first }.decode(&made.packets[0]).unwrap().concat().len();
        let count = compare(&samples[first..], 97, expected, &format!("stream {seed}"));
        expected = &expected[count..];
    }
    assert!(expected.is_empty(), "{} samples are left", expected.len());
}

/// What a file with several parts gives: header packets between the sound.
#[test]
fn another_stream_can_follow() {
    let [a, b] = [8, 11].map(|seed| made(seed, PACKETS));
    let alone = |made: &vorbis_tools::Made| {
        decode(&made.track.extra_data, made.packets.iter().map(|packet| &packet[..]))
    };
    let kinds = [&a, &b].map(|made| format!("{:?}", made.track.kind));
    assert_eq!(kinds[0], kinds[1], "choose others");
    let headers = split_headers(&b.track.extra_data).unwrap();
    let packets = a.packets.iter().map(|packet| &packet[..]).chain(headers);
    let packets = packets.chain(b.packets.iter().map(|packet| &packet[..]));
    let both = decode(&a.track.extra_data, packets);

    let (first, second) = both.split_at(alone(&a).len());
    assert_eq!(first, alone(&a));
    // The start that the first packet stands for is not there again.
    let silence = alone(&b).len() - second.len();
    let of_first = decode(&b.track.extra_data, [&b.packets[0][..]]);
    assert_eq!(silence, of_first.len());
    assert_eq!(second, &alone(&b)[silence..]);

    // Setup data that is damaged changes nothing.
    let mut decoder = VorbisDecoder::new(&a.track.extra_data).unwrap();
    decoder.decode(headers[0]).unwrap();
    assert!(decoder.decode(&headers[2][..headers[2].len() / 2]).is_err());
    let sound = a.packets.iter().flat_map(|packet| decoder.decode(packet).unwrap().concat());
    assert_eq!(sound.count(), alone(&a).len());
}

/// After a gap, a packet gives as many samples as the first one of a stream, and
/// all is as before from the next one on.
#[test]
fn sound_goes_on_behind_lost_packets() {
    let (track, packets) = read(STEREO);
    let mut whole = VorbisDecoder::new(&track.extra_data).unwrap();
    let whole: Vec<_> = packets.iter().map(|packet| whole.decode(&packet.data).unwrap()).collect();
    let mut decoder = VorbisDecoder::new(&track.extra_data).unwrap();
    for (n, packet) in packets.iter().enumerate() {
        if (20..23).contains(&n) {
            decoder.note_gap();
            continue;
        }
        let sound = decoder.decode(&packet.data).unwrap();
        if n == 23 {
            assert!(sound.iter().flatten().all(|&sample| sample == 0.0));
            assert!(!sound[0].is_empty());
        } else {
            assert!(sound == whole[n], "packet {n}");
        }
    }
}

#[test]
fn damaged_packets_are_told_and_passed_over() {
    let (track, packets) = read(STEREO);
    let mut decoder = VorbisDecoder::new(&track.extra_data).unwrap();
    // Nothing, a comment header and one of an unknown kind.
    for packet in [&b""[..], b"\x03vorbis", b"\x09", b"\xff\xff\xff"] {
        assert_eq!(decoder.decode(packet).unwrap(), [vec![], vec![]]);
    }
    // Long blocks say how long their neighbours are. This one ends before that.
    let long = packets.iter().find(|packet| packet.data[0] & 2 == 2).unwrap();
    assert_eq!(decoder.decode(&long.data).unwrap()[0].len(), 1024);
    // Cut-off packets are allowed, and give all their samples.
    for size in 1..long.data.len() {
        assert_eq!(decoder.decode(&long.data[..size]).unwrap()[0].len(), 1024, "{size}");
    }

    // No bits are too odd to be decoded.
    let dice = &mut Dice::new(1);
    for seed in 1..200 {
        let made = made(seed, 1);
        let mut decoder = VorbisDecoder::new(&made.track.extra_data).unwrap();
        for _ in 0..20 {
            let mut bits = Bits::default();
            (0..dice.below(100)).for_each(|_| {
                bits.put(dice.below(256), 8);
            });
            let _ = decoder.decode(&bits.bytes);
        }
    }
}

/// Every damage to setup data either leaves something that can be used, or is an
/// error.
#[test]
fn damaged_setup_data_is_no_danger() {
    let dice = &mut Dice::new(2);
    let mut refused = 0;
    for seed in 0..600 {
        let mut made = made(seed % 30, 5);
        let setup = &mut made.track.extra_data;
        for _ in 0..dice.from(1..=3) {
            let place = dice.below(setup.len());
            setup[place] = dice.below(256) as u8;
        }
        if dice.one_in(5) {
            setup.truncate(dice.below(setup.len()));
        }
        match VorbisDecoder::new(setup) {
            Ok(mut decoder) => made.packets.iter().for_each(|packet| {
                let _ = decoder.decode(packet);
            }),
            Err(_) => refused += 1,
        }
    }
    assert!((100..600).contains(&refused), "{refused}");
}

/// Some programs that write Matroska give the first two packets the same time, as
/// the first gives nothing.
#[test]
fn the_start_is_found_in_the_times_of_the_first_two_packets() {
    let clock = SampleClock::new(48_000, Duration::ZERO);
    let second = |time| lead_in(&clock, 1024, Duration::from_millis(time));
    assert_eq!([0, 10, 21, 30].map(second), [0, 480, 1024, 1024]);
}
