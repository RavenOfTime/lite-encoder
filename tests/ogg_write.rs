//! Writing Ogg files: what is on the pages, copies from Ogg to Ogg and through
//! Matroska, and conversions by the `liteenc` program to and from Ogg.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

mod ogg_tools;
mod vorbis_tools;

use std::time::Duration;

use lite_encoder::audio::format::{self, ByteOrder, SampleFormat};
use lite_encoder::codec::opus::OpusHead;
use lite_encoder::codec::vorbis::{split_headers, VorbisDecoder};
use lite_encoder::demux::ogg::is_setup;
use lite_encoder::demux::{Audible, Demuxer, FlacDemuxer, MkvDemuxer, OggDemuxer, WavDemuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::OggMuxer;
use ogg_tools::{pages, same, Page, CONTINUED, FIRST, LAST};
use vorbis_tools::made_file;

const VORBIS: &[u8] = include_bytes!("fixtures/ogg-vorbis-stereo.ogg");
const VORBIS_SURROUND: &[u8] = include_bytes!("fixtures/ogg-vorbis-5.1.ogg");
const OPUS: &[u8] = include_bytes!("fixtures/ogg-opus-stereo.opus");
const MULTIPLEXED: &[u8] = include_bytes!("fixtures/ogg-multiplexed.ogg");
const FLAC: &[u8] = include_bytes!("fixtures/flac-s16-stereo-c8.flac");
const FLAC_51: &[u8] = include_bytes!("fixtures/flac-s24-51.flac");
const WAV: &[u8] = include_bytes!("fixtures/wav-s24-ext-stereo.wav");
const AAC_AND_PICTURES: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");

/// An Opus packet of 20 ms, mono.
const TONE: [u8; 4] = [0x78, 1, 2, 3];
const TONE_SAMPLES: u64 = 960;

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

/// The only track of an Ogg file, what is heard of it, and its packets.
fn read(data: &[u8]) -> (Track, Audible, Vec<Packet>) {
    let mut demuxer = OggDemuxer::new(data).unwrap();
    let packets = packets(&mut demuxer);
    let [track] = demuxer.tracks() else { panic!("{:?}", demuxer.tracks()) };
    (track.clone(), demuxer.audible(track.id), packets)
}

fn opus_track() -> Track {
    Track {
        id: TrackId(1),
        codec: Codec::Opus,
        kind: TrackKind::Audio { sample_rate: 48_000, channels: 1 },
        extra_data: OpusHead::parse(b"OpusHead\x01\x01\x38\x01\x80\xbb\0\0\0\0\0").unwrap().to_bytes(),
    }
}

/// The packet `number` of 20 ms.
fn tone(number: u64, data: &[u8]) -> Packet {
    Packet {
        track: TrackId(1),
        pts: Duration::from_millis(20 * number),
        keyframe: true,
        data: data.to_vec().into(),
    }
}

fn write(track: Track, start: Option<u32>, packets: &[Packet], padding: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut muxer = OggMuxer::with_start(&mut out, vec![track], start).unwrap();
    let (last, others) = packets.split_last().unwrap();
    others.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.write_last_packet(last, padding).unwrap();
    let size = muxer.finalize().unwrap();
    assert_eq!(size, out.len() as u64);
    out
}

/// Pages of one stream: numbered, marked at the start and at the end only, and
/// with positions that never go back.
#[track_caller]
fn check_pages(pages: &[Page]) {
    let mut last = 0;
    for (n, page) in pages.iter().enumerate() {
        assert_eq!((page.sequence, page.serial), (n as u32, pages[0].serial));
        assert_eq!(page.flags & FIRST > 0, n == 0, "page {n}");
        assert_eq!(page.flags & LAST > 0, n + 1 == pages.len(), "page {n}");
        // -1 if no packet ends on the page.
        assert_eq!(page.granule == -1, page.ends() == 0, "page {n}");
        if page.granule != -1 {
            assert!(page.granule >= last, "page {n}");
            last = page.granule;
        }
    }
}

// ------------------------------------------------------------------- pages --

#[test]
fn pages_are_as_the_specifications_want_them() {
    let tones: Vec<_> = (0..120).map(|n| tone(n, &TONE)).collect();
    let file = write(opus_track(), None, &tones, 100);
    let pages = pages(&file);
    check_pages(&pages);
    // One header on each of the first two pages, and a second of sound per page.
    assert_eq!(pages[0].body, opus_track().extra_data);
    assert_eq!(pages[1].body, b"OpusTags\x07\0\0\0liteenc\0\0\0\0");
    let ends: Vec<usize> = pages.iter().map(Page::ends).collect();
    assert_eq!(ends, [1, 1, 50, 50, 20]);
    let granules: Vec<i64> = pages.iter().map(|page| page.granule).collect();
    assert_eq!(granules, [0, 0, 48_000, 96_000, 120 * 960 - 100]);

    let (_, audible, all) = read(&file);
    assert!(same(&all, &tones));
    let to = Duration::from_nanos(2_397_916_667);
    assert_eq!(audible, Audible { from: Duration::from_micros(6500), to: Some(to) });

    // A file is the same each time, and another one for other sound.
    assert_eq!(write(opus_track(), None, &tones, 100), file);
    let mut others = tones.clone();
    others[0].data = vec![0x78, 3].into();
    let other = ogg_tools::pages(&write(opus_track(), None, &others, 100));
    assert_ne!(other[0].serial, pages[0].serial);
}

#[test]
fn packets_of_any_size_fit() {
    // Around the ends of segments and pages, and over several pages.
    let sizes = [1, 254, 255, 256, 4095, 65_024, 65_025, 65_026, 200_000, 3];
    let all: Vec<_> = (0..)
        .zip(sizes)
        .map(|(n, size)| tone(n, &(0..size).map(|i| if i == 0 { 0x78 } else { i as u8 }).collect::<Vec<_>>()))
        .collect();
    let file = write(opus_track(), None, &all, 0);
    let pages = pages(&file);
    check_pages(&pages);
    assert!(pages.iter().any(|page| page.flags & CONTINUED > 0 && page.ends() == 0));
    let (_, _, back) = read(&file);
    assert!(same(&back, &all));
    // One packet that fills a page to its last segment, then a short one.
    let all = [tone(0, &[&[0x78][..], &[1; 254 * 255 + 10]].concat()), tone(1, &TONE)];
    assert!(same(&read(&write(opus_track(), None, &all, 0)).2, &all));
}

#[test]
fn missing_sound_stays_missing() {
    let numbers = [0, 1, 2, 7, 8, 30, 31, 32];
    let all: Vec<_> = numbers.map(|n| tone(n, &TONE)).to_vec();
    let file = write(opus_track(), None, &all, 0);
    let pages = pages(&file);
    check_pages(&pages);
    let granules: Vec<u64> = pages[2..].iter().map(|page| page.granule as u64).collect();
    assert_eq!(granules, [3, 9, 33].map(|end| end * TONE_SAMPLES));
    assert!(same(&read(&file).2, &all));
}

#[test]
fn the_start_that_is_not_heard_is_stated() {
    let tones: Vec<_> = (0..4).map(|n| tone(n, &TONE)).collect();
    let (track, audible, _) = read(&write(opus_track(), Some(1000), &tones, 0));
    assert_eq!(OpusHead::parse(&track.extra_data).unwrap().pre_skip, 1000);
    assert_eq!((audible.from, audible.to), (Duration::from_nanos(20_833_333), None));
    let too_much = OggMuxer::with_start(Vec::new(), vec![opus_track()], Some(70_000));
    assert!(too_much.err().unwrap().to_string().contains("70000"));

    // Vorbis: the first packet's 128 samples at least, and what is behind the end.
    let (track, _, all) = read(VORBIS);
    for (start, padding, from) in [(None, 0, 128), (Some(5), 0, 128), (Some(500), 300, 500)] {
        let file = write(track.clone(), start, &all, padding);
        check_pages(&pages(&file));
        let (_, audible, back) = read(&file);
        assert!(same(&back, &all), "{start:?}");
        let samples = |time: Duration| (time.as_secs_f64() * 44_100.0).round() as u32;
        assert_eq!(samples(audible.from), from);
        // All packets have 20096 samples.
        assert_eq!(audible.to.map(samples), (padding > 0).then_some(20_096 - padding));
    }
}

#[test]
fn what_is_no_use_is_refused() {
    let refusal = |tracks| match OggMuxer::new(Vec::new(), tracks) {
        Ok(_) => panic!("was taken"),
        Err(error) => error.to_string(),
    };
    let aac = Track { codec: Codec::Aac, ..opus_track() };
    assert!(refusal(vec![aac]).contains("aac"), "{}", refusal(vec![opus_track(), opus_track()]));
    assert!(refusal(vec![opus_track(), opus_track()]).contains("one"));
    refusal(vec![]);
    refusal(vec![Track { extra_data: b"OpusHead".to_vec(), ..opus_track() }]);
    refusal(vec![Track { codec: Codec::Vorbis, ..opus_track() }]);
    refusal(vec![Track { codec: Codec::Flac, ..opus_track() }]);
    // Packets of a track that is not there.
    let mut muxer = OggMuxer::new(Vec::new(), vec![opus_track()]).unwrap();
    let stray = Packet { track: TrackId(2), ..tone(0, &TONE) };
    assert!(muxer.write_packet(&stray).is_err());
    // A file without a packet still has all headers.
    let mut out = Vec::new();
    OggMuxer::new(&mut out, vec![opus_track()]).unwrap().finalize().unwrap();
    check_pages(&pages(&out));
}

// ----------------------------------------------------------------- liteenc --

struct Run {
    code: i32,
    stderr: String,
    output: Option<Vec<u8>>,
}

/// Run `liteenc -i INPUT ARGS OUTPUT`.
fn run(input: &[u8], args: &[&str], output: &str) -> Run {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let number = COUNT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("liteenc-ogg-{}-{number}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input_path, output_path) = (dir.join("input"), dir.join(output));
    std::fs::write(&input_path, input).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc"))
        // A test can take long enough for it to say how far it is.
        .args(["-nostats", "-i"])
        .arg(&input_path)
        .args(args)
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    let written = std::fs::read(&output_path).ok();
    std::fs::remove_dir_all(&dir).unwrap();
    Run {
        code: run.status.code().expect("exit code"),
        stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
        output: written,
    }
}

/// The output of a run that has to succeed and say nothing but its result.
#[track_caller]
fn convert(input: &[u8], args: &[&str], output: &str) -> Vec<u8> {
    let run = run(input, args, output);
    assert_eq!(run.code, 0, "{args:?} {output}: {}", run.stderr);
    assert_eq!(run.stderr.lines().count(), 1, "{args:?} {output}: {}", run.stderr);
    run.output.expect("an output file")
}

/// The samples of a WAV file with 32-bit floats.
fn wav(file: &[u8]) -> Vec<f32> {
    let mut demuxer = WavDemuxer::new(file).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Pcm(SampleFormat::F32));
    let mut samples = Vec::new();
    for packet in packets(&mut demuxer) {
        format::read(&packet.data, SampleFormat::F32, ByteOrder::Little, &mut samples).unwrap();
    }
    samples
}

/// The same track, packets, times and heard part.
#[track_caller]
fn assert_same_file(a: &[u8], b: &[u8]) {
    let (track_a, audible_a, packets_a) = read(a);
    let (track_b, audible_b, packets_b) = read(b);
    assert_eq!(track_a.codec, track_b.codec);
    if track_a.codec != Codec::Flac {
        assert_eq!(track_a.extra_data, track_b.extra_data);
    }
    assert!(same(&packets_a, &packets_b));
    assert_eq!(audible_a, audible_b);
}

/// A copy has the same packets, also after they were in Matroska, whose times are
/// whole milliseconds.
#[test]
fn copies_have_the_same_packets_and_times() {
    let flac = convert(FLAC, &["-c", "copy"], "a.oga");
    for (name, file) in [
        ("stereo", VORBIS),
        ("surround", VORBIS_SURROUND),
        ("opus", OPUS),
        ("made", &made_file(9, 40)),
        ("flac", &flac),
    ] {
        eprintln!("{name}");
        let copy = convert(file, &["-c", "copy"], "copy.ogg");
        check_pages(&pages(&copy));
        assert_same_file(&copy, file);
        let matroska = convert(file, &["-c", "copy"], "copy.mkv");
        assert_same_file(&convert(&matroska, &["-c", "copy"], "back.ogg"), file);
    }
    // Several parts stay several parts.
    for file in [&[VORBIS, VORBIS, VORBIS].concat(), &[OPUS, OPUS].concat()] {
        let copy = convert(file, &["-c", "copy"], "copy.ogg");
        assert_same_file(&copy, file);
        let starts = |file| pages(file).iter().filter(|page| page.flags & FIRST > 0).count();
        assert_eq!(starts(&copy), starts(file));
        let mut serials: Vec<_> = pages(&copy).iter().map(|page| page.serial).collect();
        serials.dedup();
        assert_eq!(serials.len(), starts(file));
    }
    // Matroska has one setup for the whole track.
    let other = [made_file(8, 40), made_file(11, 40)].concat();
    assert_same_file(&convert(&other, &["-c", "copy"], "copy.ogg"), &other);
    let refused = run(&other, &["-c", "copy"], "copy.mkv");
    assert_ne!(refused.code, 0);
    assert!(refused.stderr.contains("only an Ogg file can hold"), "{}", refused.stderr);
}

/// FLAC in Ogg has what a FLAC file has, but no totals.
#[test]
fn flac_keeps_its_description() {
    let file = convert(FLAC_51, &["-c", "copy"], "a.ogg");
    let first = &pages(&file)[0].body;
    let original = FlacDemuxer::new(FLAC_51).unwrap().tracks()[0].extra_data.clone();
    assert_eq!(first[..13], *b"\x7fFLAC\x01\0\0\x01fLaC");
    assert_eq!(first[13..17], [0, 0, 0, 34]);
    // Sizes, rate, channels and bits, then the unknown total and MD5.
    assert_eq!(first[17..30], original[8..21]);
    assert_eq!(first[30] & 0xf0, original[21] & 0xf0);
    assert_eq!((first[30] & 15, &first[31..]), (0, &[0; 20][..]));
    let (_, _, back) = read(&file);
    let all = packets(&mut FlacDemuxer::new(FLAC_51).unwrap());
    assert!(back.iter().map(|packet| &packet.data).eq(all.iter().map(|packet| &packet.data)));
    // As samples, nothing is lost.
    let args = ["-c:a", "pcm_f32le"];
    assert!(wav(&convert(&file, &args, "a.wav")) == wav(&convert(FLAC_51, &args, "a.wav")));
}

#[test]
fn ogg_files_get_opus_unless_told_otherwise() {
    let codec = |file: &[u8]| read(file).0.codec;
    for name in ["a.opus", "a.ogg", "a.oga", "a.OGG"] {
        assert_eq!(codec(&convert(WAV, &[], name)), Codec::Opus, "{name}");
    }
    assert_eq!(codec(&convert(AAC_AND_PICTURES, &["-vn"], "a.opus")), Codec::Opus);
    assert_eq!(codec(&convert(WAV, &["-c:a", "flac"], "a.oga")), Codec::Flac);
    assert_eq!(codec(&convert(VORBIS, &["-c:a", "copy"], "a.oga")), Codec::Vorbis);
    // A name that says Opus gets nothing else.
    for (input, args) in [(WAV, ["-c:a", "flac"]), (VORBIS, ["-c:a", "copy"])] {
        let run = run(input, &args, "a.opus");
        assert_eq!(run.code, 2, "{}", run.stderr);
        assert!(run.stderr.contains(".ogg or .oga"), "{}", run.stderr);
        assert!(run.output.is_none());
    }
    assert_eq!(codec(&convert(WAV, &["-c:a", "vorbis"], "a.ogg")), Codec::Vorbis);
}

/// Every sample that is meant to be heard and no other, whatever the container.
#[test]
fn sound_from_ogg_has_its_exact_length() {
    let args = ["-c:a", "pcm_f32le"];
    let decode = |file: &[u8]| wav(&convert(file, &args, "a.wav"));
    let whole = decode(VORBIS);
    assert_eq!(whole.len(), 2 * 19_845);
    // As the library gives it, behind the 128 samples of the first packet.
    let (track, _, all) = read(VORBIS);
    let mut decoder = VorbisDecoder::new(&track.extra_data).unwrap();
    let mut left = Vec::new();
    for packet in &all {
        left.extend(decoder.decode(&packet.data).unwrap().swap_remove(0));
    }
    assert!(whole.iter().step_by(2).eq(&left[128..][..19_845]));

    assert_eq!(decode(VORBIS_SURROUND).len(), 6 * 4410);
    assert_eq!(decode(OPUS).len(), 2 * 12_000);
    let matroska = convert(VORBIS, &["-c", "copy"], "a.mkv");
    assert!(MkvDemuxer::new(&matroska).is_ok());
    assert!(decode(&matroska) == whole);
    // What was encoded comes back with the length it had.
    let (length, opus) = (decode(WAV).len(), convert(WAV, &[], "a.opus"));
    let rate = |file: &[u8]| match WavDemuxer::new(file).unwrap().tracks()[0].kind {
        TrackKind::Audio { sample_rate, .. } => sample_rate as usize,
        TrackKind::Video { .. } => 0,
    };
    let back = decode(&opus).len();
    assert_eq!(back, length * 48_000 / rate(WAV), "{length}");

    // Parts follow each other to the sample.
    let twice = decode(&[VORBIS, VORBIS].concat());
    assert!(twice[..whole.len()] == whole && twice[whole.len()..] == whole);
    let twice = decode(&[OPUS, OPUS].concat());
    let once = decode(OPUS);
    assert!(twice[..once.len()] == once && twice[once.len()..] == once);
    let [a, b] = [8, 11].map(|seed| made_file(seed, 40));
    assert!(decode(&[&a[..], &b].concat()) == [decode(&a), decode(&b)].concat());
}

/// Setup data in the middle of a track, which only Ogg can have.
#[test]
fn the_muxer_starts_a_part_with_setup_data() {
    let (track, _, all) = read(&[VORBIS, VORBIS].concat());
    let headers = split_headers(&track.extra_data).unwrap();
    let setup: Vec<_> = all.iter().filter(|p| is_setup(Codec::Vorbis, &p.data)).collect();
    assert!(setup.iter().map(|packet| &packet.data[..]).eq(headers));
    let file = write(track, None, &all, 123);
    let pages = pages(&file);
    let middle = 1 + pages[1..].iter().position(|page| page.flags & FIRST > 0).unwrap();
    check_pages(&pages[..middle]);
    check_pages(&pages[middle..]);
    // The first part ends where the headers of the second are.
    assert_eq!(pages[middle - 1].granule, 19_845);
    assert_ne!(pages[0].serial, pages[middle].serial);
    assert!(same(&read(&file).2, &all));
}

/// Tracks are chosen by their numbers in the file, and what can't be carried is
/// told.
#[test]
fn one_track_of_several_is_used() {
    let one = run(MULTIPLEXED, &["-vn"], "a.ogg");
    assert!(one.stderr.contains("taking stream 0:1; -map 0 takes all"), "{}", one.stderr);
    let run = run(MULTIPLEXED, &["-map", "0:a"], "a.ogg");
    assert_eq!(run.code, 0, "{}", run.stderr);
    for left in ["track 3 (opus)", "track 4 (flac)"] {
        assert!(run.stderr.contains(left), "{}", run.stderr);
    }
    // Which Ogg has room for, so it is copied.
    assert_eq!(read(&run.output.unwrap()).0.codec, Codec::Vorbis);
    let flac = convert(MULTIPLEXED, &["-map", "0:a:2", "-c", "copy"], "a.ogg");
    assert_eq!(read(&flac).0.codec, Codec::Flac);
}
