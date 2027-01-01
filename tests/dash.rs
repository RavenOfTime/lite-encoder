//! MPEG-DASH: the segments put together again are the input, and the manifest says where
//! they are and how long.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use lite_encoder::demux::{Demuxer, HlsDemuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Packet, Track};
use lite_encoder::mux::dash::{AdaptationSet, DashMuxer, DashOptions};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("dash-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn text(&self, name: &str) -> String {
        String::from_utf8(self.read(name)).unwrap()
    }

    fn names(&self) -> Vec<String> {
        let files = std::fs::read_dir(&self.0).unwrap();
        let mut names: Vec<String> =
            files.map(|file| file.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    /// The packets of a track, from its setup data and the segments with these numbers.
    fn joined(&self, track: usize, numbers: std::ops::RangeInclusive<u32>) -> Vec<Packet> {
        let mut file = self.read(&format!("init-stream{track}.m4s"));
        for number in numbers {
            let segment = self.read(&format!("chunk-stream{track}-{number:05}.m4s"));
            assert_eq!(&segment[4..12], b"stypmsdh");
            file.extend(segment);
        }
        read(&file).1
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn read(file: &[u8]) -> (Vec<Track>, Vec<Packet>) {
    let mut demuxer = Mp4Demuxer::new(file).unwrap();
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    (demuxer.tracks().to_vec(), packets)
}

fn fixture(name: &str) -> (Vec<Track>, Vec<Packet>) {
    read(&std::fs::read(Path::new(FIXTURES).join(name)).unwrap())
}

fn write(folder: &Folder, tracks: &[Track], packets: &[Packet], options: DashOptions) -> String {
    let mut muxer = DashMuxer::create(folder.0.join("a.mpd"), tracks.to_vec(), options).unwrap();
    packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.finalize().unwrap();
    folder.text("a.mpd")
}

/// The values of an attribute, in order.
fn values<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    let start = format!(" {name}=\"");
    text.split(&start).skip(1).map(|rest| rest.split('"').next().unwrap()).collect()
}

/// The start and the length of each segment of the timeline of one track.
fn timeline(manifest: &str, track: usize) -> Vec<(u64, u64)> {
    let part = manifest.split("<SegmentTimeline>").nth(track + 1).unwrap();
    let part = part.split("</SegmentTimeline>").next().unwrap();
    let (mut segments, mut now) = (Vec::new(), 0);
    for line in part.lines().filter(|line| line.contains("<S")) {
        let number = |name| values(line, name).first().map(|text| text.parse::<u64>().unwrap());
        now = number("t").unwrap_or(now);
        for _ in 0..=number("r").unwrap_or(0) {
            segments.push((now, number("d").unwrap()));
            now += number("d").unwrap();
        }
    }
    segments
}

fn target(millis: u64) -> DashOptions {
    DashOptions { target: Duration::from_millis(millis), ..DashOptions::default() }
}

#[test]
fn segments_hold_the_packets_of_the_input() {
    for (name, codecs, counts) in [
        ("x264-aac-352x288.mp4", ["avc1.64000d", "mp4a.40.2"], [1, 4]),
        ("x265-hevc-aac-352x288.mp4", ["hvc1.1.6.L60.90", "mp4a.40.2"], [3, 4]),
        ("mp4-av1-opus.mp4", ["av01.0.00M.08", "opus"], [2, 6]),
    ] {
        let folder = Folder::new(name);
        let (tracks, packets) = fixture(name);
        let manifest = write(&folder, &tracks, &packets, target(300));
        assert!(manifest.contains(" type=\"static\""), "{manifest}");
        assert_eq!(values(&manifest, "codecs"), codecs, "{name}");
        for (index, track) in tracks.iter().enumerate() {
            let times = timeline(&manifest, index);
            assert_eq!(times.len(), counts[index], "{name}: {times:?}");
            let again = folder.joined(index, 1..=times.len() as u32);
            let own = || packets.iter().filter(|packet| packet.track == track.id);
            assert!(own().map(|packet| &packet.data).eq(again.iter().map(|packet| &packet.data)));
            let apart = |packets: &mut dyn Iterator<Item = &Packet>| {
                let times: Vec<Duration> = packets.map(|packet| packet.pts).collect();
                let first = *times.iter().min().unwrap();
                times.iter().map(|time| (*time - first).as_micros() as u64 / 100).collect::<Vec<_>>()
            };
            assert_eq!(apart(&mut own()), apart(&mut again.iter()), "{name}");
            // One starts where the last one ends.
            assert!(times.windows(2).all(|pair| pair[0].0 + pair[0].1 == pair[1].0), "{times:?}");
        }
    }
}

/// Tracks don't start at the same time, and the first one starts at 0.
#[test]
fn tracks_keep_their_distance() {
    let folder = Folder::new("distance");
    let (tracks, mut packets) = fixture("x264-aac-352x288.mp4");
    let video = tracks.iter().position(|track| track.codec.is_video()).unwrap();
    let start = |packets: &[Packet], is_video: bool| {
        let own = packets.iter().filter(|p| (p.track == tracks[video].id) == is_video);
        own.map(|packet| packet.pts).min().unwrap()
    };
    let sound = start(&packets, false);
    let shift = Duration::from_millis(500) + sound - start(&packets, true).min(sound);
    for packet in packets.iter_mut().filter(|packet| packet.track == tracks[video].id) {
        packet.pts += shift;
    }
    let distance = start(&packets, true) - sound;
    let manifest = write(&folder, &tracks, &packets, target(300));
    let scale: Vec<f64> =
        values(&manifest, "timescale").iter().map(|scale| scale.parse().unwrap()).collect();
    let starts = [0, 1].map(|index| timeline(&manifest, index)[0].0 as f64 / scale[index]);
    assert_eq!(starts[1 - video], 0.0);
    assert!((starts[video] - distance.as_secs_f64()).abs() < 1e-3, "{starts:?} {distance:?}");
}

#[test]
fn a_window_moves_on() {
    let folder = Folder::new("window");
    let (tracks, packets) = fixture("mp4-av1-opus.mp4");
    let options = DashOptions { window: Some(2), extra: 1, ..target(200) };
    let mut muxer = DashMuxer::create(folder.0.join("a.mpd"), tracks.to_vec(), options).unwrap();
    let mut seen = Vec::new();
    for packet in &packets {
        muxer.write_packet(packet).unwrap();
        if let Ok(manifest) = std::fs::read_to_string(folder.0.join("a.mpd")) {
            assert!(manifest.contains(" type=\"dynamic\" minimumUpdatePeriod="), "{manifest}");
            assert!((0..2).all(|track| timeline(&manifest, track).len() <= 2));
            seen.push(values(&manifest, "startNumber").join(" "));
        }
    }
    muxer.finalize().unwrap();
    seen.dedup();
    // The first picture segment is there after some of the sound.
    assert!(seen.len() > 3 && seen[0].starts_with("1 "), "{seen:?}");
    let manifest = folder.text("a.mpd");
    assert!(manifest.contains(" type=\"static\""));
    let first: u32 = values(&manifest, "startNumber")[1].parse().unwrap();
    let mine = |name: &&String| name.starts_with("chunk-stream1");
    let expected: Vec<String> =
        (first - 1..=first + 1).map(|n| format!("chunk-stream1-{n:05}.m4s")).collect();
    assert_eq!(folder.names().iter().filter(mine).cloned().collect::<Vec<_>>(), expected);
}

#[test]
fn one_file_for_each_track_and_playlists() {
    let folder = Folder::new("single");
    let (tracks, packets) = fixture("mp4-av1-opus.mp4");
    let sets = AdaptationSet::parse_all("id=3,streams=v id=5,streams=1").unwrap();
    let options =
        DashOptions { is_single_file: true, has_playlists: false, sets, ..target(300) };
    let manifest = write(&folder, &tracks, &packets, options);
    assert_eq!(folder.names(), ["a-stream0.mp4", "a-stream1.mp4", "a.mpd"]);
    assert!(manifest.contains("<AdaptationSet id=\"5\" contentType=\"audio\""));
    for (index, track) in tracks.iter().enumerate() {
        let file = folder.read(&format!("a-stream{index}.mp4"));
        assert_eq!(
            read(&file).1.len(),
            packets.iter().filter(|packet| packet.track == track.id).count()
        );
    }
    // The ranges follow each other up to the end of the file.
    let mut ends = Vec::new();
    let mut expected = 0;
    let ranges = values(&manifest, "range").len() + values(&manifest, "mediaRange").len();
    for part in manifest.split('"').filter(|part| part.contains('-') && !part.contains(['a', ':'])) {
        let Some((from, to)) = part.split_once('-') else { continue };
        let (Ok(from), Ok(to)) = (from.parse::<usize>(), to.parse::<usize>()) else { continue };
        if from == 0 {
            ends.push(expected);
            expected = 0;
        }
        assert_eq!(from, expected);
        expected = to + 1;
        ends.push(0);
    }
    ends.push(expected);
    let ends: Vec<usize> = ends.into_iter().filter(|&end| end > 0).collect();
    assert_eq!(ends, [0, 1].map(|index| folder.read(&format!("a-stream{index}.mp4")).len()));
    assert!(ranges > 6);

    let folder = Folder::new("lists");
    let options = DashOptions { has_playlists: true, ..target(300) };
    write(&folder, &tracks, &packets, options);
    let master = folder.text("master.m3u8");
    assert!(master.contains("TYPE=AUDIO") && master.contains("AUDIO=\"sound\"\nmedia_0.m3u8"));
    let list = folder.text("media_1.m3u8");
    assert!(list.contains("#EXT-X-MAP:URI=\"init-stream1.m4s\""), "{list}");
    assert!(list.contains("\nchunk-stream1-00001.m4s\n") && list.ends_with("#EXT-X-ENDLIST\n"));
}

#[test]
fn what_makes_no_sense_is_refused() {
    let folder = Folder::new("refused");
    let (tracks, _) = fixture("mp4-av1-opus.mp4");
    let sets = |text| AdaptationSet::parse_all(text).unwrap();
    let usual = DashOptions::default;
    for (options, reason) in [
        (DashOptions { media_name: "a.m4s".into(), ..usual() }, "several segments"),
        (DashOptions { media_name: "a$Number$.m4s".into(), ..usual() }, "several tracks"),
        (DashOptions { media_name: "a$Number.m4s".into(), ..usual() }, "without another"),
        (DashOptions { window: Some(2), is_single_file: true, ..usual() }, "one by one"),
        (DashOptions { sets: sets("id=0,streams=v"), ..usual() }, "in no adaptation set"),
        (DashOptions { sets: sets("id=0,streams=0,1"), ..usual() }, "one kind"),
        (DashOptions { sets: sets("id=0,streams=v id=1,streams=0"), ..usual() }, "no other set"),
    ] {
        let error = DashMuxer::create(folder.0.join("a.mpd"), tracks.clone(), options);
        let message = error.err().expect(reason).to_string();
        assert!(message.contains(reason), "{message}");
    }
}

#[test]
fn liteenc_writes_a_manifest() {
    let folder = Folder::new("program");
    let run = |args: &str| {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&folder.0)
            .args(["-y", "-i"])
            .arg(Path::new(FIXTURES).join("x264-aac-352x288.mp4"))
            .args(args.split(' '))
            .output()
            .expect("run liteenc");
        (run.status.code().unwrap(), String::from_utf8_lossy(&run.stderr).into_owned())
    };
    let (code, message) = run(
        "-c:v h264 -g 5 -c:a copy -metadata title=A&B -metadata:s:a language=deu -seg_duration 0.2 a.mpd",
    );
    assert_eq!(code, 0, "{message}");
    let manifest = folder.text("a.mpd");
    assert!(manifest.contains("<Title>A&amp;B</Title>") && manifest.contains(" lang=\"deu\""));
    assert_eq!(values(&manifest, "frameRate"), ["25"]);
    assert_eq!(timeline(&manifest, 0).len(), 5);
    assert_eq!(folder.joined(0, 1..=5).len(), 25);
    for (args, code, reason) in [
        ("-c copy -seg_duration 2 no.mp4", 3, ".mpd output"),
        ("-c copy -seg_duration x no.mpd", 2, "number of seconds"),
        ("-c copy -dash_segment_type webm no.mpd", 2, "segments are mp4"),
    ] {
        let (got, message) = run(args);
        assert_eq!(got, code, "{message}");
        assert!(message.contains(reason), "{message}");
    }
}

/// Everything that the manifest `a.mpd` of `folder` leads to.
fn read_back(folder: &Folder) -> (HlsDemuxer, Vec<Packet>) {
    let mut demuxer = HlsDemuxer::open(folder.0.join("a.mpd")).unwrap();
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    (demuxer, packets)
}

/// Whether the packets of a kind are the same and as far apart, to 0.1 ms.
fn assert_same(own: &[Packet], own_tracks: &[Track], other: &[Packet], other_tracks: &[Track], is_video: bool) {
    let of = |packets: &[Packet], tracks: &[Track]| -> Vec<(Duration, Vec<u8>)> {
        let track = tracks.iter().find(|track| track.codec.is_video() == is_video).unwrap();
        let own = packets.iter().filter(|packet| packet.track == track.id);
        own.map(|packet| (packet.pts, packet.data.to_vec())).collect()
    };
    let (own, other) = (of(own, own_tracks), of(other, other_tracks));
    assert_eq!(own.len(), other.len());
    let first = |all: &[(Duration, Vec<u8>)]| all.iter().map(|packet| packet.0).min().unwrap();
    let (start, other_start) = (first(&own), first(&other));
    for (own, other) in own.iter().zip(&other) {
        assert!(own.1 == other.1);
        assert!((own.0 - start).abs_diff(other.0 - other_start) < Duration::from_micros(100));
    }
}

#[test]
fn what_was_written_can_be_read() {
    let single = DashOptions { is_single_file: true, ..target(300) };
    let numbered = DashOptions { has_timeline: false, ..target(1000) };
    let sound_first = AdaptationSet::parse_all("id=0,streams=a id=1,streams=v").unwrap();
    let sound_first = DashOptions { sets: sound_first, ..target(300) };
    for name in ["x264-aac-352x288.mp4", "x265-hevc-aac-352x288.mp4", "mp4-av1-opus.mp4"] {
        for (n, options) in [&target(300), &single, &numbered, &sound_first].into_iter().enumerate() {
            let folder = Folder::new(&format!("again-{n}-{name}"));
            let (tracks, packets) = fixture(name);
            write(&folder, &tracks, &packets, options.clone());
            let (demuxer, again) = read_back(&folder);
            assert_eq!(demuxer.tracks().len(), 2);
            assert!(demuxer.tracks()[0].codec.is_video());
            for is_video in [true, false] {
                assert_same(&packets, &tracks, &again, demuxer.tracks(), is_video);
            }
        }
    }
}

/// Setup data and clusters of a WebM file in files of their own, as other programs
/// write them, and the whole file behind them as another period.
#[test]
fn webm_segments_and_a_second_period() {
    let folder = Folder::new("webm");
    let file = std::fs::read(Path::new(FIXTURES).join("opus-celt-stereo.webm")).unwrap();
    let clusters: Vec<usize> =
        (0..file.len()).filter(|&at| file[at..].starts_with(&[0x1F, 0x43, 0xB6, 0x75])).collect();
    assert!(!clusters.is_empty());
    std::fs::write(folder.0.join("whole.webm"), &file).unwrap();
    std::fs::write(folder.0.join("sound-0.webm"), &file[..clusters[0]]).unwrap();
    let ends = clusters.iter().skip(1).copied().chain([file.len()]);
    for (n, (&start, end)) in (1..).zip(clusters.iter().zip(ends)) {
        std::fs::write(folder.0.join(format!("sound-{n}.webm")), &file[start..end]).unwrap();
    }
    let mut demuxer = MkvDemuxer::from_bytes(file.into()).unwrap();
    let packets: Vec<Packet> = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    let length = packets.last().unwrap().pts.as_secs_f64() + 0.02;
    // The length is more than there is, by one segment.
    let each = length / clusters.len() as f64;
    let first_length = length + each / 2.0;
    std::fs::write(
        folder.0.join("a.mpd"),
        format!(
            "<?xml version='1.0'?>\n<!-- by hand -->\n<MPD type='static'>
            <Period duration='PT{first_length}S'><AdaptationSet mimeType='audio/webm' lang='fr'>
              <SegmentTemplate timescale='1000000' duration='{}' media='$RepresentationID$-$Number$.webm'
                initialization='$RepresentationID$-0.webm'/><Representation id='sound'/></AdaptationSet></Period>
            <Period duration='PT{length}S'><AdaptationSet mimeType='audio/webm'><Representation id='1'>
              <BaseURL>whole.webm</BaseURL></Representation></AdaptationSet></Period></MPD>",
            (each * 1e6) as u64
        ),
    )
    .unwrap();
    let (mut again, both) = read_back(&folder);
    assert_eq!(again.tracks()[0].codec, Codec::Opus);
    assert_eq!(again.metadata().unwrap().tracks[0].language.as_deref(), Some("fre"));
    assert_eq!(both.len(), 2 * packets.len());
    let (first, second) = both.split_at(packets.len());
    assert!(first.iter().map(|packet| &packet.data).eq(packets.iter().map(|packet| &packet.data)));
    assert!(second.iter().map(|packet| &packet.data).eq(packets.iter().map(|packet| &packet.data)));
    assert!(both.windows(2).all(|pair| pair[0].pts < pair[1].pts));
    let apart = second[0].pts - first.last().unwrap().pts;
    assert!(apart.abs_diff(Duration::from_millis(20)) < Duration::from_millis(5), "{apart:?}");
}

#[test]
fn a_manifest_with_faults() {
    let folder = Folder::new("faults");
    let (tracks, packets) = fixture("mp4-av1-opus.mp4");
    let whole = write(&folder, &tracks, &packets, target(300));
    let open = |text: &str| {
        std::fs::write(folder.0.join("a.mpd"), text).unwrap();
        HlsDemuxer::open(folder.0.join("a.mpd"))
    };
    let failed = |text: &str| open(text).err().expect(text).to_string();
    for (from, to, reason) in [
        ("chunk-", "../chunk-", "outside of its folder"),
        ("chunk-", "/etc/chunk-", "outside of its folder"),
        ("chunk-", "https://example.com/", "nothing is read from https"),
        ("init-", "inits-", "which is not there"),
        ("<Representation", "<Representations", "neither pictures nor sound"),
        ("<MPD", "<MPDS", "not a DASH manifest"),
        ("</Period>", "", "damaged"),
        ("media=", "medias=", "what its segments are called"),
    ] {
        let message = failed(&whole.replace(from, to));
        assert!(message.contains(reason), "{from}: {message}");
    }
    // Sound that is not there is told about, and so are subtitles.
    let words = "<AdaptationSet mimeType=\"text/vtt\" lang=\"de\"><Label>Worte</Label><Representation id=\"w\">\
                 <BaseURL>w.vtt</BaseURL></Representation></AdaptationSet></Period>";
    let text = whole.replace("$RepresentationID$-$Number", "$RepresentationID$-$Numbers");
    assert!(failed(&text).contains("$Numbers"));
    let text = whole.replace("</Period>", words);
    let demuxer = open(&text).unwrap();
    assert_eq!((demuxer.tracks().len(), demuxer.skipped().len()), (2, 1));
    assert!(demuxer.skipped()[0].format.contains("Worte"), "{:?}", demuxer.skipped());
    std::fs::write(folder.0.join("w.vtt"), "WEBVTT\n\n00:00.100 --> 00:00.500\nHallo\n").unwrap();
    let mut demuxer = open(&text).unwrap();
    let id = demuxer.subtitle_tracks()[0].id;
    let track = demuxer.read_subtitles(id).unwrap();
    assert_eq!(track.info.language.as_deref(), Some("ger"));
    assert_eq!((track.cues.len(), track.cues[0].start), (1, Duration::from_millis(100)));
}

#[test]
fn liteenc_reads_a_manifest() {
    let folder = Folder::new("program-reads");
    let (tracks, packets) = fixture("x264-aac-352x288.mp4");
    write(&folder, &tracks, &packets, target(300));
    // Its first bytes say what it is.
    std::fs::rename(folder.0.join("a.mpd"), folder.0.join("list.txt")).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .current_dir(&folder.0)
        .args(["-y", "-i", "list.txt", "-c", "copy", "b.mp4"])
        .output()
        .expect("run liteenc");
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let (own, again) = read(&folder.read("b.mp4"));
    for is_video in [true, false] {
        assert_same(&packets, &tracks, &again, &own, is_video);
    }
}
