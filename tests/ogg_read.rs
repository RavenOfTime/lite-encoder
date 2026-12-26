//! Reading Ogg files: packets and times against ffprobe's, several streams and
//! several parts, and files with damage or without their start or end.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

mod ogg_tools;

use std::time::Duration;

use lite_encoder::audio::PacketCounter;
use lite_encoder::codec::opus::{OpusDecoder, OpusHead};
use lite_encoder::codec::vorbis::VorbisDecoder;
use lite_encoder::demux::ogg::is_setup;
use lite_encoder::demux::{Audible, Demuxer, OggDemuxer, SkippedKind, Source};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use ogg_tools::{file, pages, same, Page, CONTINUED, FIRST, LAST};

const VORBIS: &[u8] = include_bytes!("fixtures/ogg-vorbis-stereo.ogg");
const VORBIS_LIST: &str = include_str!("fixtures/ogg-vorbis-stereo.csv");
const SURROUND: &[u8] = include_bytes!("fixtures/ogg-vorbis-5.1.ogg");
const OPUS: &[u8] = include_bytes!("fixtures/ogg-opus-stereo.opus");
const OPUS_LIST: &str = include_str!("fixtures/ogg-opus-stereo.csv");
const MULTIPLEXED: &[u8] = include_bytes!("fixtures/ogg-multiplexed.ogg");
const MULTIPLEXED_LIST: &str = include_str!("fixtures/ogg-multiplexed.csv");

/// An Opus packet of 20 ms, mono, with this last byte.
const TONE: [u8; 4] = [0x78, 1, 2, 3];
const TONE_SAMPLES: i64 = 960;

fn read(data: &[u8]) -> (OggDemuxer, Vec<Packet>) {
    let mut demuxer = OggDemuxer::new(data).unwrap();
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    (demuxer, packets)
}

fn refusal(data: &[u8]) -> String {
    match OggDemuxer::new(data) {
        Ok(_) => panic!("was read"),
        Err(error) => error.to_string(),
    }
}

fn rate(track: &Track) -> u32 {
    match track.kind {
        TrackKind::Audio { sample_rate, .. } => sample_rate,
        TrackKind::Video { .. } => panic!("not sound"),
    }
}

/// Times in samples.
fn samples(time: Duration, rate: u32) -> i64 {
    ((time.as_nanos() * u128::from(rate) + 500_000_000) / 1_000_000_000) as i64
}

fn starts(packets: &[Packet], rate: u32) -> Vec<i64> {
    packets.iter().map(|packet| samples(packet.pts, rate)).collect()
}

/// The CRC-32 of zip, as ffprobe prints it.
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            crc >> 1 ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 }
        })
    })
}

/// The packets of a track are those that ffprobe lists for the stream: the time in
/// samples, how long it is, size and CRC. ffprobe's times start `shift` samples
/// earlier.
#[track_caller]
fn assert_like_ffprobe(data: &[u8], list: &str, id: u32, codec: Codec, shift: i64) {
    let (demuxer, packets) = read(data);
    let track = demuxer.tracks().iter().find(|track| track.id == TrackId(id)).unwrap();
    assert_eq!(track.codec, codec);
    let packets: Vec<_> = packets.iter().filter(|packet| packet.track == track.id).collect();
    let lines: Vec<Vec<&str>> = list
        .lines()
        .map(|line| line.split(',').collect())
        .filter(|fields: &Vec<&str>| fields[0] == (id - 1).to_string())
        .collect();
    assert_eq!(packets.len(), lines.len());
    for (n, (packet, line)) in packets.iter().zip(&lines).enumerate() {
        let number = |field: usize| line[field].parse::<i64>().unwrap();
        let start = samples(packet.pts, rate(track));
        // Between a long and a short block of Vorbis, ffprobe's packets start late,
        // but they end where the next one starts.
        let is_late = codec == Codec::Vorbis && start < number(1) + shift;
        if is_late {
            let next = samples(packets[n + 1].pts, rate(track));
            assert_eq!(next, number(1) + number(2) + shift, "packet {n}");
        } else {
            assert_eq!(start, number(1) + shift, "packet {n}");
        }
        assert_eq!(packet.data.len() as i64, number(3), "packet {n}");
        assert_eq!(format!("CRC32:{:08x}", crc32(&packet.data)), line[4], "packet {n}");
        assert!(packet.keyframe);
    }
}

#[test]
fn packets_are_those_that_ffprobe_lists() {
    assert_like_ffprobe(VORBIS, VORBIS_LIST, 1, Codec::Vorbis, 0);
    assert_like_ffprobe(OPUS, OPUS_LIST, 1, Codec::Opus, 312);
    // The first packet of Vorbis stands for 256 samples, which are 32 ms, so all
    // others are later by that.
    assert_like_ffprobe(MULTIPLEXED, MULTIPLEXED_LIST, 2, Codec::Vorbis, 256);
    assert_like_ffprobe(MULTIPLEXED, MULTIPLEXED_LIST, 3, Codec::Opus, 256 * 6);
    assert_like_ffprobe(MULTIPLEXED, MULTIPLEXED_LIST, 4, Codec::Flac, 256);
}

#[test]
fn tracks_say_what_is_heard() {
    let heard = |demuxer: &OggDemuxer, number: usize| {
        let track = &demuxer.tracks()[number];
        let audible = demuxer.audible(track.id);
        let end = audible.to.map(|to| samples(to, rate(track)));
        (samples(audible.from, rate(track)), end)
    };
    // 0.45 s at 44.1 kHz behind the 128 samples that the first packet stands for.
    assert_eq!(heard(&read(VORBIS).0, 0), (128, Some(128 + 19845)));
    assert_eq!(heard(&read(OPUS).0, 0), (312, Some(312 + 12_000)));
    // Three streams of 0.5 s that start at 32 ms. The packets of FLAC end where
    // the sound does.
    let (demuxer, _) = read(MULTIPLEXED);
    assert_eq!(heard(&demuxer, 0), (256, Some(256 + 4000)));
    assert_eq!(heard(&demuxer, 1), (1536, Some(1536 + 24_000)));
    assert_eq!(demuxer.audible(TrackId(4)), Audible::ALL);
    // The pictures count, though they are not carried.
    let ids: Vec<u32> = demuxer.tracks().iter().map(|track| track.id.0).collect();
    assert_eq!(ids, [2, 3, 4]);
    let [skipped] = demuxer.skipped() else { panic!("{:?}", demuxer.skipped()) };
    assert_eq!((skipped.id, skipped.kind, &skipped.format[..]), (1, SkippedKind::Video, "theora"));
}

/// Any stretch of the file can be read by itself.
#[test]
fn a_source_gives_what_memory_gives() {
    let path = std::env::temp_dir().join(format!("lite-ogg-{}", std::process::id()));
    std::fs::write(&path, MULTIPLEXED).unwrap();
    let mut demuxer = OggDemuxer::from_source(Source::open(&path).unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    let packets: Vec<_> = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    assert!(same(&packets, &read(MULTIPLEXED).1));
}

// ----------------------------------------------------------- several parts --

/// The packets of the second of two parts, with the setup data in front of them.
#[track_caller]
fn check_two_parts(first: &[u8], second: &[u8], headers: usize) {
    let (alone, packets) = read(second);
    let (before, all_before) = read(first);
    let id = before.tracks()[0].id;
    let (codec, rate) = (before.tracks()[0].codec, rate(&before.tracks()[0]));
    let (both, all) = read(&[first, second].concat());
    assert!(both.skipped().is_empty(), "{:?}", both.skipped());

    assert!(same(&all[..all_before.len()], &all_before));
    let (setup, sound) = all[all_before.len()..].split_at(headers);
    // They come at the end of what is heard of the first part, and the sound that
    // is heard of the second starts there too.
    let end = samples(before.audible(id).to.unwrap(), rate);
    assert!(setup.iter().all(|packet| is_setup(codec, &packet.data)));
    assert_eq!(starts(setup, rate), vec![end; headers]);
    assert!(sound.iter().all(|packet| !is_setup(codec, &packet.data)));
    assert_eq!(sound.len(), packets.len());
    let heard = alone.audible(id);
    let shift = end - samples(heard.from, rate);
    for (got, alone) in sound.iter().zip(&packets) {
        assert_eq!(samples(got.pts, rate), (samples(alone.pts, rate) + shift).max(end));
        assert!(got.data == alone.data);
    }
    assert_eq!(both.audible(id).from, before.audible(id).from);
    let to = both.audible(id).to.map(|to| samples(to, rate));
    assert_eq!(to, heard.to.map(|to| samples(to, rate) + shift));
}

#[test]
fn a_part_goes_on_where_the_one_before_ends() {
    check_two_parts(OPUS, OPUS, 1);
    check_two_parts(VORBIS, VORBIS, 3);
}

#[test]
fn a_part_that_no_track_can_go_on_with_is_told() {
    let whole = read(VORBIS).1.len();
    for (other, format) in [
        (OPUS, "opus at 48000 Hz in a later part"),
        (SURROUND, "vorbis at 22050 Hz in a later part"),
    ] {
        let (demuxer, packets) = read(&[VORBIS, other, VORBIS, other].concat());
        let formats: Vec<_> = demuxer.skipped().iter().map(|track| &track.format[..]).collect();
        assert_eq!(formats, [format]);
        // Two parts, the second with its headers.
        assert_eq!(packets.len(), 2 * whole + 3);
    }
    // What a part has besides goes on where all streams of the part before end.
    let (demuxer, packets) = read(&[MULTIPLEXED, OPUS].concat());
    let later: Vec<_> = packets.iter().skip_while(|p| !is_setup(Codec::Opus, &p.data)).collect();
    assert_eq!(later.len(), 1 + read(OPUS).1.len());
    assert!(later.iter().all(|packet| packet.track == TrackId(3)));
    // 32 ms and half a second.
    assert_eq!(samples(later[0].pts, 48_000), 1536 + 24_000);
    assert_eq!(demuxer.audible(TrackId(2)).to, Some(Duration::from_millis(532)));
}

/// The lengths that packets say they have are those that decoders give, in every
/// part.
#[test]
fn counting_and_decoding_agree() {
    let count_all = |track: &Track, packets: &[Packet], decode: &mut dyn FnMut(&[u8]) -> usize| {
        let mut counter: Option<PacketCounter> = None;
        let mut decoded = 0;
        for packet in packets {
            if is_setup(track.codec, &packet.data) {
                // The part before ends here, whatever its last packets hold.
                decoded = samples(packet.pts, rate(track)) as usize;
            }
            decoded += decode(&packet.data);
            match &mut counter {
                Some(counter) => counter.add(track, packet),
                None => counter = Some(PacketCounter::new(track, packet)),
            }
            assert_eq!(counter.as_ref().unwrap().clock().count(), decoded as u64);
        }
        assert!(decoded > 30_000);
    };
    let (demuxer, packets) = read(&[VORBIS, VORBIS].concat());
    let track = &demuxer.tracks()[0];
    let mut decoder = VorbisDecoder::new(&track.extra_data).unwrap();
    count_all(track, &packets, &mut |packet| decoder.decode(packet).unwrap()[0].len());

    let (demuxer, packets) = read(&[OPUS, OPUS, OPUS].concat());
    let track = &demuxer.tracks()[0];
    let mut decoder = OpusDecoder::new(&track.extra_data).unwrap();
    let mut skip = 0;
    count_all(track, &packets, &mut |packet| {
        if is_setup(Codec::Opus, packet) {
            skip = OpusHead::parse(packet).unwrap().pre_skip.into();
            return 0;
        }
        let length = decoder.decode(packet).unwrap().samples();
        length - std::mem::take(&mut skip)
    });
}

// ------------------------------------------------------------ damaged files --

#[test]
fn reading_goes_on_behind_damage() {
    let whole = read(OPUS).1;
    let (audio, headers) = {
        let mut pages = pages(OPUS);
        (pages.split_off(2), pages)
    };
    assert_eq!(audio.len(), 1);
    // One packet per page.
    let mut granule = 0;
    let many: Vec<Page> = whole
        .iter()
        .enumerate()
        .map(|(n, packet)| {
            granule += TONE_SAMPLES;
            let mut page = Page::new(0, granule, n as u32 + 2, &[&packet.data]);
            page.serial = headers[0].serial;
            page
        })
        .collect();
    let all: Vec<Vec<u8>> = headers.iter().chain(&many).map(Page::to_bytes).collect();
    assert!(same(&read(&all.concat()).1, &whole));

    let without = |n: usize| {
        let mut packets = whole.clone();
        packets.remove(n);
        packets
    };
    let junk: Vec<u8> = (0..70_000u32).map(|n| ((n % 251 * n) >> 7) as u8).collect();
    // Without the first page of sound the track would start with the second.
    for n in [3, 5, 9] {
        // Something that is no page, in front of any page.
        let mut pieces = all.clone();
        pieces.insert(n, [&junk[..], b"OggS\0", b"OggOggS"].concat());
        assert!(same(&read(&pieces.concat()).1, &whole), "junk at {n}");
        // One byte is wrong, so the checksum is too. The others keep their times.
        for at in [0, 5, 8, 23, 26, 40] {
            let mut pieces = all.clone();
            pieces[n][at] ^= 0x41;
            assert!(same(&read(&pieces.concat()).1, &without(n - 2)), "byte {at} of page {n}");
        }
        // A page is cut short.
        let mut pieces = all.clone();
        pieces[n].truncate(30);
        assert!(same(&read(&pieces.concat()).1, &without(n - 2)), "page {n} is cut short");
        // It is lost.
        let mut pieces = all.clone();
        pieces.remove(n);
        assert!(same(&read(&pieces.concat()).1, &without(n - 2)), "page {n} is lost");
    }
    // The end is missing, and with it where the sound ends.
    let (demuxer, packets) = read(&all[..all.len() - 3].concat());
    assert!(same(&packets, &whole[..whole.len() - 3]));
    assert_eq!(demuxer.audible(TrackId(1)).to, None);
}

/// Packets go over the ends of pages.
#[test]
fn the_rest_of_a_packet_is_nothing_without_its_start() {
    let head = OpusHead::parse(&read(OPUS).0.tracks()[0].extra_data).unwrap().to_bytes();
    let large = [&TONE[..], &[9; 700]].concat();
    let headers = [
        Page::new(FIRST, 0, 0, &[&head]),
        Page::new(0, 0, 1, &[b"OpusTags\0\0\0\0\0\0\0\0"]),
    ];
    // 255 bytes, 255 bytes and 194 bytes.
    let mut start = Page::new(0, TONE_SAMPLES, 2, &[&TONE, &large[..255]]);
    start.sizes.pop();
    let mut middle = Page::new(CONTINUED, -1, 3, &[&large[255..510]]);
    middle.sizes.pop();
    let end = Page::new(CONTINUED, 3 * TONE_SAMPLES, 4, &[&large[510..], &TONE]);
    let last = Page::new(LAST, 4 * TONE_SAMPLES, 5, &[&TONE]);
    let read_pages = |pages: &[&Page]| {
        let pages: Vec<Page> = headers.iter().chain(pages.iter().copied()).cloned().collect();
        let packets = read(&file(&pages)).1;
        let sizes: Vec<usize> = packets.iter().map(|packet| packet.data.len()).collect();
        (sizes, starts(&packets, 48_000))
    };
    let tone = TONE_SAMPLES;
    let whole = (vec![4, 704, 4, 4], vec![0, tone, 2 * tone, 3 * tone]);
    assert_eq!(read_pages(&[&start, &middle, &end, &last]), whole);
    let without = (vec![4, 4, 4], vec![0, 2 * tone, 3 * tone]);
    assert_eq!(read_pages(&[&start, &end, &last]), without);
    assert_eq!(read_pages(&[&start, &middle, &last]), (vec![4, 4], vec![0, 3 * tone]));
    // The page that goes on doesn't say so.
    let mut unmarked = end.clone();
    unmarked.flags = 0;
    unmarked.body[0] = TONE[0];
    assert_eq!(read_pages(&[&start, &middle, &unmarked, &last]).0, [4, 194, 4, 4]);
    // Without its start, the track starts with the first packet that is whole.
    assert_eq!(read_pages(&[&middle, &end, &last]), (vec![4, 4], vec![0, tone]));
    // Packets without a byte are no packets.
    let mut empty = last.clone();
    empty.sizes.insert(0, 0);
    assert_eq!(read_pages(&[&start, &middle, &end, &empty]), whole);
}

/// A recording that was cut out of a longer one starts at any position, and one
/// that starts below 0 leaves out what is in front.
#[test]
fn the_first_page_with_sound_says_where_the_start_is() {
    let head = OpusHead::parse(&read(OPUS).0.tracks()[0].extra_data).unwrap();
    let check = |first: i64, flags: u8, heard: i64, end: Option<i64>| {
        let tags = b"OpusTags\0\0\0\0\0\0\0\0";
        let mut file = file(&[
            Page::new(FIRST, 0, 0, &[&head.to_bytes()]),
            Page::new(0, 0, 1, &[tags]),
            Page::new(flags, first, 2, &[&TONE, &TONE]),
        ]);
        if flags == 0 {
            file.extend(Page::new(LAST, first + TONE_SAMPLES, 3, &[&TONE]).to_bytes());
        }
        let (demuxer, packets) = read(&file);
        assert_eq!(starts(&packets, 48_000)[..2], [0, TONE_SAMPLES]);
        let audible = demuxer.audible(TrackId(1));
        assert_eq!(samples(audible.from, 48_000), heard, "{first}");
        assert_eq!(audible.to.map(|to| samples(to, 48_000)), end, "{first}");
    };
    let skip = i64::from(head.pre_skip);
    check(2 * TONE_SAMPLES, 0, skip, None);
    check(5_000_000, 0, skip, None);
    check(2 * TONE_SAMPLES - 100, 0, skip + 100, None);
    // On the last page it is the end that is meant.
    check(2 * TONE_SAMPLES - 100, LAST, skip, Some(2 * TONE_SAMPLES - 100));
}

#[test]
fn files_without_sound_say_why() {
    assert!(refusal(b"").contains("no whole page"), "{}", refusal(b""));
    assert!(refusal(&VORBIS[..40]).contains("no whole page"));
    let pictures = Page::new(FIRST, 0, 0, &[b"\x80theora\x03\x02\x01"]);
    let text = Page::new(0, 0, 1, &[b"more"]);
    assert!(refusal(&file(&[pictures, text])).contains("theora"));
    let speech = Page::new(FIRST, 0, 0, &[b"Speex   1.2"]);
    assert!(refusal(&file(&[speech])).contains("speex"));
    // Headers alone are no sound.
    let headers = file(&pages(VORBIS)[..1]);
    assert!(refusal(&headers).contains("vorbis (without sound)"), "{}", refusal(&headers));
    // Setup data that is damaged, but with a checksum that fits.
    let mut damaged = pages(VORBIS);
    damaged[1].body[200..300].fill(0);
    assert!(refusal(&file(&damaged)).contains("vorbis ("), "{}", refusal(&file(&damaged)));
}

/// The mapping that FLAC had first: what a FLAC file has, packet by packet, and
/// nothing about how many headers there are.
#[test]
fn the_oldest_mapping_of_flac_is_read() {
    let (now, sound) = read(&[MULTIPLEXED].concat());
    let track = now.tracks().iter().find(|track| track.codec == Codec::Flac).unwrap();
    let sound: Vec<_> = sound.iter().filter(|packet| packet.track == track.id).collect();
    let info = &track.extra_data[4..];
    let comments = [&[0x84, 0, 0, 8][..], &[0; 8]].concat();
    let mut old = vec![
        Page::new(FIRST, 0, 0, &[b"fLaC"]),
        Page::new(0, 0, 1, &[&[&[0], &info[1..38]].concat(), &comments]),
    ];
    for (n, packet) in sound.iter().enumerate() {
        let end = (576 * (n as i64 + 1)).min(4000);
        old.push(Page::new(0, end, n as u32 + 2, &[&packet.data]));
    }
    let (demuxer, packets) = read(&file(&old));
    let setup = &demuxer.tracks()[0].extra_data;
    assert_eq!((&setup[..4], &setup[8..42]), (&b"fLaC"[..], &track.extra_data[8..42]));
    assert_eq!(rate(&demuxer.tracks()[0]), 8000);
    assert_eq!(packets.len(), sound.len());
    assert_eq!(starts(&packets, 8000), (0..7).map(|n| 576 * n).collect::<Vec<_>>());
    assert!(packets.iter().zip(sound).all(|(new, old)| new.data == old.data));
}
