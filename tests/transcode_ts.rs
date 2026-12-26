//! `liteenc` writing `.ts` and `.m3u8` files: every packet is there, pictures
//! and sound stay together, and the options reach the writer.

mod display_tools;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use lite_encoder::codec::aac::AacDecoder;
use lite_encoder::codec::h264::annexb;
use lite_encoder::demux::{Demuxer, HlsDemuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackKind};

use display_tools::turned_fixture;

const AVC_AAC: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
/// The sound starts 400 ms after the pictures.
const LATE_SOUND: &[u8] = include_bytes!("fixtures/x264-flac-late-64x48.mkv");
const MP3: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.mp3");
const AV1_OPUS: &[u8] = include_bytes!("fixtures/mp4-av1-opus.mp4");

/// A folder of its own for one run, deleted afterwards.
struct Run {
    folder: PathBuf,
    output: PathBuf,
    code: i32,
    message: String,
}

impl Run {
    fn new(input: &[u8], args: &[&str], output: &str) -> Self {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let folder =
            std::env::temp_dir().join(format!("liteenc-ts-{}-{number}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (input_path, output) = (folder.join("input"), folder.join(output));
        std::fs::write(&input_path, input).unwrap();
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .arg("-i")
            .arg(&input_path)
            .args(args)
            .arg(&output)
            .output()
            .expect("run liteenc");
        Run {
            folder,
            output,
            code: run.status.code().expect("exit code"),
            message: String::from_utf8_lossy(&run.stderr).into_owned(),
        }
    }

    fn good(input: &[u8], args: &[&str], output: &str) -> Self {
        let run = Run::new(input, args, output);
        assert_eq!(run.code, 0, "{args:?} {output}: {}", run.message);
        run
    }

    fn streams(&self) -> Streams {
        if self.output.extension().is_some_and(|ending| ending == "ts") {
            Streams::read(TsDemuxer::from_bytes(std::fs::read(&self.output).unwrap().into()))
        } else {
            Streams::read(HlsDemuxer::open(&self.output))
        }
    }

    fn playlist(&self) -> String {
        std::fs::read_to_string(&self.output).unwrap()
    }

    /// The files next to the playlist, in order.
    fn segments(&self) -> Vec<String> {
        let name = |path: &Path| path.file_name().unwrap().to_str().unwrap().to_owned();
        let mut names: Vec<String> = std::fs::read_dir(&self.folder)
            .unwrap()
            .map(|entry| name(&entry.unwrap().path()))
            .filter(|name| name != "input" && !name.ends_with(".m3u8"))
            .collect();
        names.sort();
        names
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

struct Streams {
    tracks: Vec<Track>,
    packets: Vec<Packet>,
}

impl Streams {
    fn read(demuxer: Result<impl Demuxer, lite_encoder::Error>) -> Self {
        let mut demuxer = demuxer.unwrap();
        let mut packets = Vec::new();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            packets.push(packet);
        }
        Streams {
            tracks: demuxer.tracks().to_vec(),
            packets,
        }
    }

    fn track(&self, video: bool) -> &Track {
        self.tracks.iter().find(|track| track.codec.is_video() == video).unwrap()
    }

    fn of(&self, video: bool) -> Vec<&Packet> {
        let id = self.track(video).id;
        self.packets.iter().filter(|packet| packet.track == id).collect()
    }

    /// The time of each packet from the first picture shown, in µs.
    fn times(&self, video: bool) -> Vec<i64> {
        let micros = |time: Duration| time.as_micros() as i64;
        let first = self.of(true).iter().map(|packet| packet.pts).min().unwrap();
        self.of(video).iter().map(|packet| micros(packet.pts) - micros(first)).collect()
    }
}

/// Our H.264 encoder, with a key picture for each fifth of a second.
const ENCODE: [&str; 6] = ["-c:v", "h264", "-preset", "veryfast", "-g", "5"];

/// Every kind of output there is.
const OUTPUTS: [(&[&str], &str); 3] = [
    (&[], "out.ts"),
    (&["-hls_time", "0.2"], "out.m3u8"),
    (&["-hls_time", "0.2", "-hls_segment_type", "fmp4"], "out.m3u8"),
];

fn assert_close(times: &[i64], expected: &[i64], tolerance: i64, what: &str) {
    assert_eq!(times.len(), expected.len(), "{what}");
    for (&time, &right) in times.iter().zip(expected) {
        assert!((time - right).abs() <= tolerance, "{what}: {time} for {right}");
    }
}

#[test]
fn copies_have_every_packet_at_its_time() {
    let source = Streams::read(Mp4Demuxer::new(AVC_AAC));
    let sizes = |streams: &Streams| -> Vec<usize> {
        streams.of(false).iter().map(|packet| packet.data.len()).collect()
    };
    for (args, output) in OUTPUTS {
        let made = Run::good(AVC_AAC, args, output).streams();
        let what = format!("{args:?} {output}");
        // One tick of the clock of a transport stream and 1 µs of rounding, or
        // the whole milliseconds of our MP4 files.
        let tolerance = if args.contains(&"fmp4") { 1_000 } else { 13 };
        assert_close(&made.times(true), &source.times(true), tolerance, &what);
        assert_close(&made.times(false), &source.times(false), tolerance, &what);
        assert_eq!(sizes(&made), sizes(&source), "{what}");
    }
}

/// How like `expected` the samples are, in dB.
fn likeness(samples: &[f32], expected: &[f32]) -> f64 {
    let square = |x: f32| f64::from(x) * f64::from(x);
    let sound: f64 = expected.iter().map(|&x| square(x)).sum();
    let noise: f64 = samples.iter().zip(expected).map(|(&a, &b)| square(a - b)).sum();
    10.0 * (sound / noise).log10()
}

fn decode(streams: &Streams) -> (u32, Vec<f32>) {
    let mut decoder = AacDecoder::new(&streams.track(false).extra_data).unwrap();
    let mut samples = Vec::new();
    for packet in streams.of(false) {
        samples.extend(decoder.decode(&packet.data).unwrap().samples);
    }
    (decoder.sample_rate(), samples)
}

/// Our AAC encoder puts 1024 samples in front of the sound. Neither container
/// can say so, so the first picture has to come that much later.
#[test]
fn encoded_sound_stays_with_the_encoded_pictures() {
    let heard = Run::good(LATE_SOUND, &["-c:a", "aac", "-q:a", "1"], "out.ts").streams();
    let original = Run::good(LATE_SOUND, &["-vn", "-c:a", "pcm_f32le"], "out.wav");
    let wav = std::fs::read(&original.output).unwrap();
    let data = display_tools::find(&wav, b"data") + 8;
    let (values, _) = wav[data..].as_chunks::<4>();
    let expected: Vec<f32> = values.iter().map(|&bytes| f32::from_le_bytes(bytes)).collect();
    let (_, samples) = decode(&heard);
    let channels = match heard.track(false).kind {
        TrackKind::Audio { channels, .. } => usize::from(channels),
        _ => unreachable!(),
    };
    let likeness = likeness(&samples[1024 * channels..], &expected);
    assert!(likeness > 25.0, "{likeness:.1} dB");

    for (input, source, late) in [
        (AVC_AAC, Streams::read(Mp4Demuxer::new(AVC_AAC)), 0),
        (LATE_SOUND, Streams::read(MkvDemuxer::new(LATE_SOUND)), 400_000),
    ] {
        // The larger pictures take a while without optimisation.
        let outputs = if late == 0 { &OUTPUTS[..1] } else { &OUTPUTS };
        for &(args, output) in outputs {
            let args = [&ENCODE[..], &["-c:a", "aac"], args].concat();
            let made = Run::good(input, &args, output).streams();
            let what = format!("{args:?} {output} {late}");
            let codecs = (made.track(true).codec, made.track(false).codec);
            assert_eq!(codecs, (Codec::H264, Codec::Aac), "{what}");

            let mut shown = (made.times(true), source.times(true));
            shown.0.sort();
            shown.1.sort();
            // Matroska has whole milliseconds, and so do our MP4 files.
            assert_close(&shown.0, &shown.1, 1_000, &what);

            let (rate, samples) = decode(&made);
            let delay = 1_024_000_000 / i64::from(rate);
            let start = made.times(false)[0] + delay;
            assert!((start - late).abs() <= 1_000, "{what}: sound at {start}");
            assert!(samples.iter().any(|sample| sample.abs() > 0.01), "{what}");
        }
    }
}

#[test]
fn encoded_segments_start_with_a_key_picture_and_its_sets() {
    let args = [&ENCODE[..], &["-an", "-hls_time", "0.2"]].concat();
    let run = Run::good(LATE_SOUND, &args, "out.m3u8");
    let segments = run.segments();
    assert!(segments.len() > 2, "{segments:?}");
    for name in segments {
        let segment = std::fs::read(run.folder.join(&name)).unwrap();
        let made = Streams::read(TsDemuxer::from_bytes(segment.into()));
        let first = made.of(true)[0];
        assert!(first.keyframe, "{name}");
        let kinds: Vec<u8> = annexb::nal_units(&first.data).map(|nal| nal[0] & 0x1f).collect();
        for kind in [7, 8, 5] {
            assert!(kinds.contains(&kind), "{name}: {kinds:?}");
        }
    }
}

#[test]
fn the_hls_options_reach_the_writer() {
    let with = |args: &[&str]| {
        let args = [&ENCODE[..], &["-an", "-hls_time", "0.2"], args].concat();
        Run::good(LATE_SOUND, &args, "out.m3u8")
    };
    let count = |list: &str| list.matches("#EXTINF").count();

    let all = with(&[]);
    let list = all.playlist();
    assert!(list.contains("#EXT-X-PLAYLIST-TYPE:VOD\n") && list.ends_with("#EXT-X-ENDLIST\n"));
    assert_eq!(all.segments().len(), count(&list));
    assert!(all.segments().iter().all(|name| name.ends_with(".ts")));

    let event = with(&["-hls_playlist_type", "event"]).playlist();
    assert!(event.contains("#EXT-X-PLAYLIST-TYPE:EVENT\n"));

    let mp4 = with(&["-hls_segment_type", "fmp4"]);
    assert!(mp4.playlist().contains("#EXT-X-MAP:URI="));
    assert!(mp4.segments().iter().any(|name| name.ends_with(".m4s")));

    // The clip is too short for a segment to leave the list; tests/hls.rs has
    // longer ones.
    let live = with(&["-hls_list_size", "1"]).playlist();
    assert!(!live.contains("PLAYLIST-TYPE") && live.contains("#EXTINF"));
}

/// Nobody has to know what a format can hold.
#[test]
fn pictures_become_h264_only_where_they_have_to() {
    let codec = |input: &[u8], output: &str| {
        Run::good(input, &[], output).streams().tracks[0].codec
    };
    assert_eq!(codec(AV1_OPUS, "out.ts"), Codec::H264);
    assert_eq!(codec(AV1_OPUS, "out.m3u8"), Codec::H264);
}

/// What the segments are decides, not that it is a playlist.
#[test]
fn sound_becomes_aac_only_where_it_has_to() {
    let codec = |input: &[u8], args: &[&str], output: &str| {
        Run::good(input, args, output).streams().tracks.last().unwrap().codec
    };
    let mp4 = ["-hls_segment_type", "fmp4"];
    assert_eq!(codec(LATE_SOUND, &[], "out.ts"), Codec::Aac);
    assert_eq!(codec(LATE_SOUND, &[], "out.m3u8"), Codec::Aac);
    assert_eq!(codec(LATE_SOUND, &mp4, "out.m3u8"), Codec::Flac);
    assert_eq!(codec(MP3, &[], "out.ts"), Codec::Mp3);
    assert_eq!(codec(MP3, &[], "out.m3u8"), Codec::Mp3);
    assert_eq!(codec(MP3, &mp4, "out.m3u8"), Codec::Aac);
}

#[test]
fn what_cannot_be_done_is_refused_by_name() {
    for (input, args, output, code, reason) in [
        (AV1_OPUS, &["-c:v", "copy"][..], "out.ts", 3, "cannot write av1 into mpegts"),
        (AV1_OPUS, &["-c:v", "copy"], "out.m3u8", 3, "cannot write av1 into mpegts"),
        (MP3, &["-c:a", "flac"], "out.ts", 3, "cannot write flac into mpegts"),
        (AVC_AAC, &["-hls_time", "2"], "out.ts", 3, "`-hls_` options are for .m3u8 output"),
        (AVC_AAC, &["-movflags", "frag_keyframe"], "out.ts", 3, "`-movflags` is for MP4"),
        (AVC_AAC, &["-hls_flags", "delete_segments"], "out.m3u8", 2, "-hls_list_size"),
    ] {
        let run = Run::new(input, args, output);
        assert_eq!(run.code, code, "{args:?} {output}: {}", run.message);
        assert!(run.message.contains(reason), "{}", run.message);
        assert!(!run.output.exists(), "{args:?} {output} left a file");
    }
}

#[test]
fn a_turn_that_gets_lost_is_said() {
    let input = turned_fixture();
    let says = |args: &[&str], output: &str| {
        Run::good(&input, args, output).message.contains("cannot say that the pictures are turned")
    };
    assert!(says(&[], "out.ts") && says(&[], "out.m3u8"));
    assert!(!says(&["-hls_segment_type", "fmp4"], "out.m3u8"));
    assert!(!says(&ENCODE, "out.ts"));
}
