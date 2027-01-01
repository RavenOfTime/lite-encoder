//! HTTP Live Streaming: what is written is cut in the right places, listed
//! right, and is the same stream as before when it is put together again.

use std::path::{Path, PathBuf};
use std::time::Duration;

use lite_encoder::codec::h264::annexb::access_units;
use lite_encoder::demux::hls::{HlsDemuxer, HlsReadOptions};
use lite_encoder::demux::{AdtsDemuxer, Demuxer, Mp4Demuxer, TsDemuxer};
use lite_encoder::media::{Codec, Display, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::dash::{DashMuxer, DashOptions};
use lite_encoder::mux::hls::{
    write_master_playlist, HlsKey, HlsMuxer, HlsOptions, PlaylistKind, SegmentFormat, Summary, Variant,
};

/// Open groups of 20 pictures at 25 a second, with B pictures, and AAC.
const H264_AAC: &[u8] = include_bytes!("fixtures/ts-h264-aac-wrap.ts");
const H265_AAC: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const H264_CAMERA: &[u8] = include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264");
const AAC: &[u8] = include_bytes!("fixtures/aac-stereo-48k.aac");

const FORMATS: [SegmentFormat; 2] = [SegmentFormat::Ts, SegmentFormat::Mp4];

/// A folder that goes away with the test.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("lite-hls-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    fn text(&self) -> String {
        String::from_utf8(self.read("a.m3u8")).unwrap()
    }

    fn files(&self) -> Vec<String> {
        let names = std::fs::read_dir(&self.0).unwrap();
        let mut names: Vec<String> =
            names.map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The value of a tag that has one, once.
fn tag(text: &str, name: &str) -> Option<String> {
    let mut values = text.lines().filter_map(|line| line.strip_prefix(name)?.strip_prefix(':'));
    let value = values.next().map(str::to_owned);
    assert_eq!(values.next(), None, "{name} twice");
    value
}

/// The segments of a playlist: their lengths in seconds and their names.
fn segments(text: &str) -> Vec<(f64, String)> {
    let mut length = None;
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("#EXTINF:") {
            length = Some(value.strip_suffix(',').unwrap().parse().unwrap());
        } else if !line.starts_with('#') {
            out.push((length.take().expect("a length for each"), line.to_owned()));
        }
    }
    out
}

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

fn options(millis: u64, format: SegmentFormat, kind: PlaylistKind) -> HlsOptions {
    HlsOptions {
        target: Duration::from_millis(millis),
        format,
        kind,
        key: None,
        names: Default::default(),
    }
}

fn write(folder: &Folder, tracks: &[Track], packets: &[Packet], options: HlsOptions) -> Summary {
    let mut muxer = HlsMuxer::create(folder.0.join("a.m3u8"), tracks.to_vec(), options).unwrap();
    for packet in packets {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap()
}

/// All of a playlist's segments, one behind the other, as one file.
fn joined(folder: &Folder, format: SegmentFormat) -> Box<dyn Demuxer> {
    let text = folder.text();
    let mut data = Vec::new();
    if let Some(map) = tag(&text, "#EXT-X-MAP") {
        data = folder.read(map.strip_prefix("URI=\"").unwrap().strip_suffix('"').unwrap());
    }
    for (_, name) in segments(&text) {
        data.extend(folder.read(&name));
    }
    match format {
        SegmentFormat::Ts => Box::new(TsDemuxer::new(&data).unwrap()),
        SegmentFormat::Mp4 => Box::new(Mp4Demuxer::new(&data).unwrap()),
    }
}

fn read(folder: &Folder) -> HlsDemuxer {
    HlsDemuxer::open(folder.0.join("a.m3u8")).unwrap()
}

fn refused(folder: &Folder, playlist: &str) -> String {
    std::fs::write(folder.0.join("b.m3u8"), playlist).unwrap();
    match HlsDemuxer::open(folder.0.join("b.m3u8")).map(|mut hls| packets(&mut hls)) {
        Ok(_) => panic!("was read: {playlist}"),
        Err(error) => error.to_string(),
    }
}

/// A packet's NAL units without delimiters and parameter sets, however they
/// are told apart, or the packet of sound as it is.
fn content(packet: &Packet, track: &Track) -> Vec<Vec<u8>> {
    let data = &packet.data[..];
    let codec = track.codec;
    if !codec.is_video() {
        return vec![data.to_vec()];
    }
    let mut nals = Vec::new();
    // An `avcC` or `hvcC` record starts with its version, which is 1.
    if track.extra_data[0] == 0 {
        let starts: Vec<usize> =
            (3..data.len()).filter(|&at| data[at - 3..at] == [0, 0, 1]).collect();
        for (i, &start) in starts.iter().enumerate() {
            let end = starts.get(i + 1).map_or(data.len(), |next| next - 3);
            let nal = &data[start..end];
            let zeros = nal.iter().rev().take_while(|&&byte| byte == 0).count();
            nals.push(nal[..nal.len() - zeros].to_vec());
        }
    } else {
        let mut rest = data;
        while let Some((length, tail)) = rest.split_first_chunk::<4>() {
            let (nal, tail) = tail.split_at(u32::from_be_bytes(*length) as usize);
            nals.push(nal.to_vec());
            rest = tail;
        }
    }
    nals.retain(|nal| match codec {
        Codec::H264 => !matches!(nal[0] & 0x1f, 7..=9),
        _ => !matches!(nal[0] >> 1 & 0x3f, 32..=35),
    });
    nals
}

/// The packets of a track with their times, from the first on, in
/// milliseconds.
fn contents(tracks: &[Track], packets: &[Packet], i: usize) -> Vec<(i64, bool, Vec<Vec<u8>>)> {
    let first = packets.iter().map(|packet| packet.pts).min().unwrap();
    let on_track = packets.iter().filter(|packet| packet.track == tracks[i].id);
    on_track
        .map(|packet| {
            let time = (packet.pts - first).as_secs_f64() * 1000.0;
            (time.round() as i64, packet.keyframe, content(packet, &tracks[i]))
        })
        .collect()
}

fn assert_same(tracks: &[Track], expected: &[Packet], demuxer: &mut dyn Demuxer) {
    let back = demuxer.tracks().to_vec();
    let packets = packets(demuxer);
    assert_eq!(back.len(), tracks.len());
    for i in 0..tracks.len() {
        assert_eq!(back[i].codec, tracks[i].codec);
        let (a, b) = (contents(tracks, expected, i), contents(&back, &packets, i));
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            assert!((a.0 - b.0).abs() <= 1, "{} ms became {}", a.0, b.0);
            assert_eq!((a.1, &a.2), (b.1, &b.2), "at {} ms", a.0);
        }
    }
}

fn h264_aac() -> (Vec<Track>, Vec<Packet>) {
    let mut source = TsDemuxer::new(H264_AAC).unwrap();
    (source.tracks().to_vec(), packets(&mut source))
}

#[test]
fn the_same_stream_in_pieces() {
    let (tracks, h264) = h264_aac();
    let mut source = Mp4Demuxer::new(H265_AAC).unwrap();
    let h265_tracks = source.tracks().to_vec();
    let h265 = packets(&mut source);
    for (tracks, expected) in [(&tracks, &h264), (&h265_tracks, &h265)] {
        for format in FORMATS {
            let folder = Folder::new("same");
            write(&folder, tracks, expected, options(500, format, PlaylistKind::OnDemand));
            assert_same(tracks, expected, &mut *joined(&folder, format));
            assert_same(tracks, expected, &mut read(&folder));
        }
    }
}

#[test]
fn segments_start_at_the_first_key_picture_past_the_target() {
    let (tracks, packets) = h264_aac();
    // Key pictures are shown at 0, 800 and 1600 ms. The last one has a B
    // picture that comes behind it and is shown before it.
    for (target, lengths) in [
        (100, &[800_000, 760_000, 440_000][..]),
        (762, &[800_000, 760_000, 440_000]),
        (770, &[800_000, 1_200_000]),
        (1000, &[1_560_000, 440_000]),
        (6000, &[2_000_000]),
    ] {
        for format in FORMATS {
            let folder = Folder::new("cuts");
            write(&folder, &tracks, &packets, options(target, format, PlaylistKind::OnDemand));
            let text = folder.text();
            let found = segments(&text);
            let micros: Vec<i64> =
                found.iter().map(|(length, _)| (length * 1e6).round() as i64).collect();
            // The last one lasts as long as its sound does, a little more.
            let (last, others) = micros.split_last().unwrap();
            assert_eq!(others, &lengths[..lengths.len() - 1], "{target} ms");
            assert!((0..50_000).contains(&(last - lengths[lengths.len() - 1])), "{last}");
            let longest = micros.iter().max().unwrap();
            let stated: i64 = tag(&text, "#EXT-X-TARGETDURATION").unwrap().parse().unwrap();
            assert_eq!(stated, (longest + 999_999) / 1_000_000);
            assert_eq!(tag(&text, "#EXT-X-PLAYLIST-TYPE").as_deref(), Some("VOD"));
            assert_eq!(tag(&text, "#EXT-X-MEDIA-SEQUENCE").as_deref(), Some("0"));
            assert!(text.ends_with("#EXT-X-ENDLIST\n"));
            // That B picture refers to the segment before.
            let has_leading = lengths[lengths.len() - 1] == 440_000;
            assert_eq!(text.contains("#EXT-X-INDEPENDENT-SEGMENTS"), !has_leading);

            let mut count = 0;
            for (_, name) in &found {
                if format == SegmentFormat::Mp4 {
                    assert_eq!(&folder.read(name)[4..8], b"moof");
                    continue;
                }
                // Each segment can be read without the others, from its first
                // packet on, and starts with a key picture.
                let data = folder.read(name);
                assert_eq!([data[1] & 0x1f, data[2]], [0, 0], "the program table first");
                let mut segment = TsDemuxer::new(&data).unwrap();
                assert_eq!((segment.losses().packets, segment.losses().bytes), (0, 0));
                let video = segment.tracks()[0].id;
                let mut pictures = 0;
                while let Some(packet) = segment.read_packet().unwrap() {
                    if packet.track == video {
                        assert!(pictures > 0 || packet.keyframe);
                        pictures += 1;
                    }
                }
                count += pictures;
            }
            // It is left out by a reader that has only this segment.
            if format == SegmentFormat::Ts {
                assert_eq!(count, 50 - usize::from(has_leading));
            }
        }
    }
}

#[test]
fn the_versions_and_the_files() {
    let (tracks, packets) = h264_aac();
    let folder = Folder::new("files");
    let summary = write(&folder, &tracks, &packets, options(1000, FORMATS[0], PlaylistKind::Event));
    assert_eq!(folder.files(), ["a-00000.ts", "a-00001.ts", "a.m3u8"]);
    let text = folder.text();
    assert_eq!(tag(&text, "#EXT-X-VERSION").as_deref(), Some("3"));
    assert_eq!(tag(&text, "#EXT-X-PLAYLIST-TYPE").as_deref(), Some("EVENT"));
    let sizes: u64 = ["a-00000.ts", "a-00001.ts"].map(|name| folder.read(name).len() as u64).iter().sum();
    assert_eq!(summary.bytes, sizes);
    assert_eq!(summary.resolution, Some((96, 80)));
    assert_eq!(summary.frame_rate, Some(25.0));
    assert!(summary.peak_bandwidth >= summary.average_bandwidth);
    let codecs = summary.codecs.clone().unwrap();
    assert!(codecs.starts_with("avc1.64000a,mp4a.40.2"), "{codecs}");

    let variant = Variant {
        uri: "a.m3u8".into(),
        summary,
    };
    write_master_playlist(folder.0.join("master.m3u8"), &[variant]).unwrap();
    let master = String::from_utf8(folder.read("master.m3u8")).unwrap();
    assert!(master.contains(",RESOLUTION=96x80,FRAME-RATE=25.000\na.m3u8\n"), "{master}");

    let folder = Folder::new("files-mp4");
    write(&folder, &tracks, &packets, options(1000, FORMATS[1], PlaylistKind::OnDemand));
    assert_eq!(folder.files(), ["a-00000.m4s", "a-00001.m4s", "a.m3u8", "a_init.mp4"]);
    let text = folder.text();
    assert_eq!(tag(&text, "#EXT-X-VERSION").as_deref(), Some("6"));
    assert_eq!(tag(&text, "#EXT-X-MAP").as_deref(), Some("URI=\"a_init.mp4\""));
    assert_eq!(&folder.read("a_init.mp4")[4..8], b"ftyp");
}

/// The packets again and again, each time `length` later.
fn repeated(packets: &[Packet], times: u32, length: Duration) -> Vec<Packet> {
    let mut out: Vec<Packet> = Vec::new();
    for i in 0..times {
        out.extend(packets.iter().map(|packet| Packet {
            pts: packet.pts + length * i,
            ..packet.clone()
        }));
    }
    out
}

#[test]
fn a_live_playlist_is_right_after_every_packet() {
    let (tracks, packets) = h264_aac();
    // Two seconds of pictures, without the sound, whose frames wouldn't fit.
    let video: Vec<Packet> =
        packets.into_iter().filter(|packet| packet.track == tracks[0].id).collect();
    let packets = repeated(&video, 12, Duration::from_secs(2));
    for format in FORMATS {
        let folder = Folder::new("live");
        let kind = PlaylistKind::Live {
            segments: 3,
            delete: true,
        };
        let path = folder.0.join("a.m3u8");
        let mut muxer =
            HlsMuxer::create(&path, tracks[..1].to_vec(), options(1000, format, kind)).unwrap();
        let mut before = String::new();
        let mut last: Option<(u64, usize)> = None;
        for packet in &packets {
            muxer.write_packet(packet).unwrap();
            if !path.exists() {
                continue;
            }
            let text = folder.text();
            assert!(!text.contains("#EXT-X-ENDLIST") && !text.contains("#EXT-X-PLAYLIST-TYPE"));
            if text == before {
                continue;
            }
            before.clone_from(&text);
            // One more each time. Once there are more than enough, the first
            // one goes, and the number of the next one is that of the list.
            let first: u64 = tag(&text, "#EXT-X-MEDIA-SEQUENCE").unwrap().parse().unwrap();
            let listed = segments(&text);
            if let Some((number, count)) = last {
                assert_eq!(first + listed.len() as u64, number + count as u64 + 1);
            }
            last = Some((first, listed.len()));
            let (rest, target) = (&listed[1..], tag(&text, "#EXT-X-TARGETDURATION").unwrap());
            let length: f64 = rest.iter().map(|(length, _)| length).sum();
            assert!(first == 0 || listed.len() >= 3);
            assert!(listed.len() <= 3 || length < 3.0 * target.parse::<f64>().unwrap());
            for (i, (_, name)) in (first..).zip(&listed) {
                assert_eq!(*name, format!("a-{i:05}.{}", if format == FORMATS[0] { "ts" } else { "m4s" }));
                assert!(!folder.read(name).is_empty());
            }
            assert!(!folder.files().iter().any(|name| name.ends_with(".tmp")));
        }
        let (first, _) = last.unwrap();
        assert!(first > 5, "{first}");
        muxer.finalize().unwrap();
        assert!(folder.text().ends_with("#EXT-X-ENDLIST\n"));
        assert!(!folder.files().iter().any(|name| name.starts_with("a-00000.")));
        assert!(format == FORMATS[0] || folder.files().contains(&"a_init.mp4".into()));
    }
}

#[test]
fn encrypted_segments() {
    let (tracks, packets) = h264_aac();
    for format in FORMATS {
        let plain = Folder::new("plain");
        let options = options(1000, format, PlaylistKind::OnDemand);
        write(&plain, &tracks, &packets, options.clone());
        let folder = Folder::new("key");
        let key = HlsKey {
            key: *b"sixteen bytes..!",
            uri: None,
        };
        assert!(!format!("{key:?}").contains("115"), "no key in a log");
        let options = HlsOptions {
            key: Some(key),
            ..options
        };
        write(&folder, &tracks, &packets, options);
        assert_eq!(folder.read("a.key"), b"sixteen bytes..!");
        let line = "#EXT-X-KEY:METHOD=AES-128,URI=\"a.key\"\n";
        assert_eq!(folder.text().replace(line, ""), plain.text());
        assert_eq!(folder.text().matches(line).count(), 1);
        for (_, name) in segments(&plain.text()) {
            let (clear, coded) = (plain.read(&name), folder.read(&name));
            // A whole block of padding if there is nothing to fill up.
            assert_eq!(coded.len(), (clear.len() / 16 + 1) * 16);
            assert_ne!(coded[..16], clear[..16]);
        }
        if format == SegmentFormat::Mp4 {
            assert_eq!(folder.read("a_init.mp4"), plain.read("a_init.mp4"));
        }

        assert_same(&tracks, &packets, &mut read(&folder));
        // The caller may have the key, and the playlist a wrong one.
        std::fs::write(folder.0.join("a.key"), b"some other bytes").unwrap();
        let error = refused(&folder, &folder.text());
        assert!(error.contains("can't be decrypted"), "{error}");
        std::fs::write(folder.0.join("a.key"), b"too short").unwrap();
        assert!(refused(&folder, &folder.text()).contains("not a key of 16 bytes"));
        let with_key = HlsReadOptions {
            key: Some(*b"sixteen bytes..!"),
            ..HlsReadOptions::default()
        };
        let mut hls = HlsDemuxer::open_with(folder.0.join("a.m3u8"), with_key).unwrap();
        assert_same(&tracks, &packets, &mut hls);
    }
}

#[test]
fn the_window_of_a_live_stream() {
    let (tracks, packets) = h264_aac();
    for format in FORMATS {
        let folder = Folder::new("window");
        write(&folder, &tracks, &packets, options(100, format, PlaylistKind::OnDemand));
        let text = folder.text();
        // The first segment has left.
        let first = &segments(&text)[0];
        let start = text.find("#EXTINF").unwrap();
        let end = text.find(&first.1).unwrap() + first.1.len() + 1;
        let window = [&text[..start], &text[end..]].concat();
        let window = window.replace("SEQUENCE:0", "SEQUENCE:1");
        std::fs::write(folder.0.join("a.m3u8"), window).unwrap();
        let mut hls = read(&folder);
        let back = self::packets(&mut hls);
        // Pictures 20 to 49. Their times start at 0 now, with sound that comes
        // a little before the first one is shown.
        let pictures: Vec<&Packet> =
            back.iter().filter(|packet| packet.track == hls.tracks()[0].id).collect();
        assert_eq!(pictures.len(), 30);
        let times = back.iter().map(|packet| packet.pts);
        assert_eq!(times.clone().min(), Some(Duration::ZERO));
        let last = times.max().unwrap().as_millis();
        assert!((1160..1290).contains(&last), "{last}");
    }
}

#[test]
fn times_go_on_behind_a_discontinuity() {
    let (tracks, packets) = h264_aac();
    let is_picture = |packet: &&Packet| packet.track == tracks[0].id;
    let expected: Vec<Duration> = {
        let times = packets.iter().filter(is_picture).map(|packet| packet.pts);
        let first = packets.iter().map(|packet| packet.pts).min().unwrap();
        times.map(|time| time - first).collect()
    };
    for format in FORMATS {
        // The same segments again, twice: 2 seconds and a bit each time.
        let folder = Folder::new("again");
        write(&folder, &tracks, &packets, options(1000, format, PlaylistKind::OnDemand));
        let text = folder.text();
        let start = text.find("#EXTINF").unwrap();
        let list = &text[start..text.find("#EXT-X-ENDLIST").unwrap()];
        for is_exact in [true, false] {
            // Whole seconds are not good enough to go by.
            let list = if is_exact {
                list.to_owned()
            } else {
                list.lines()
                    .map(|line| match line.strip_prefix("#EXTINF:") {
                        Some(length) => format!("#EXTINF:{},\n", length.split('.').next().unwrap()),
                        None => format!("{line}\n"),
                    })
                    .collect()
            };
            let again = format!("{}{list}#EXT-X-DISCONTINUITY\n{list}#EXT-X-DISCONTINUITY\n{list}", &text[..start]);
            std::fs::write(folder.0.join("a.m3u8"), again).unwrap();
            let mut hls = read(&folder);
            let id = hls.tracks()[0].id;
            let back = self::packets(&mut hls);
            assert_eq!(back.len(), 3 * packets.len());
            let times: Vec<Duration> =
                back.iter().filter(|packet| packet.track == id).map(|packet| packet.pts).collect();
            for (i, &time) in times.iter().enumerate() {
                let (round, i) = (i / expected.len(), i % expected.len());
                let away = (time.as_secs_f64() - expected[i].as_secs_f64()) / round.max(1) as f64;
                let away = away - if round > 0 { 2.0 } else { 0.0 };
                assert!((-0.0011..0.05).contains(&away), "round {round}, picture {i}: {away}");
            }
        }
    }
}

#[test]
fn names_in_a_playlist() {
    let (tracks, packets) = h264_aac();
    let folder = Folder::new("names");
    std::fs::create_dir_all(folder.0.join("in/deep er")).unwrap();
    let inner = Folder(folder.0.join("in"));
    write(&inner, &tracks, &packets, options(6000, FORMATS[0], PlaylistKind::OnDemand));
    let segment = inner.0.join("a-00000.ts");
    std::fs::copy(&segment, folder.0.join("secret.ts")).unwrap();
    std::fs::copy(&segment, folder.0.join("in/deep er/b.ts")).unwrap();
    let playlist = |name: &str| format!("#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:2,\n{name}\n");
    let open = |name: &str, allow_outside| {
        std::fs::write(folder.0.join("in/b.m3u8"), playlist(name)).unwrap();
        let options = HlsReadOptions {
            allow_outside,
            key: None,
        };
        let hls = HlsDemuxer::open_with(folder.0.join("in/b.m3u8"), options);
        hls.map(|hls| hls.tracks().len()).map_err(|error| error.to_string())
    };
    for name in ["a-00000.ts", "./a-00000.ts", "deep er/b.ts", "deep%20er/b.ts?x=1#y", "deep er/../a-00000.ts"] {
        assert_eq!(open(name, false), Ok(2), "{name}");
    }
    let absolute = folder.0.join("secret.ts").display().to_string();
    for name in ["../secret.ts", "%2e%2e/secret.ts", "deep er/../../secret.ts", &absolute] {
        assert!(open(name, false).unwrap_err().contains("outside of its folder"), "{name}");
        assert_eq!(open(name, true), Ok(2), "{name}");
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("../secret.ts", folder.0.join("in/link.ts")).unwrap();
        assert!(open("link.ts", false).unwrap_err().contains("outside of its folder"));
        assert_eq!(open("link.ts", true), Ok(2));
    }
    for name in ["http://example.com/a.ts", "file:///etc/passwd", "data:,a"] {
        assert!(open(name, true).unwrap_err().contains("nothing is read from"), "{name}");
    }
    assert!(open("none.ts", false).unwrap_err().contains("not there"));
    assert!(open("deep er", false).unwrap_err().contains("not a file"));

    // From a master playlist, the best one, whose names start from its folder.
    let master = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=5\nnone.m3u8\n\
        #EXT-X-STREAM-INF:BANDWIDTH=70000\nin/a.m3u8\n#EXT-X-STREAM-INF:BANDWIDTH=9\nnone.m3u8\n";
    std::fs::write(folder.0.join("a.m3u8"), master).unwrap();
    assert_same(&tracks, &packets, &mut read(&folder));
    // The folder of the one that was opened is the limit.
    std::fs::write(folder.0.join("in/a.m3u8"), playlist("../secret.ts")).unwrap();
    assert_eq!(read(&folder).tracks().len(), 2);
    std::fs::write(folder.0.join("in/a.m3u8"), playlist("../../secret.ts")).unwrap();
    assert!(refused(&folder, master).contains("outside of its folder"));
}

#[test]
fn segments_that_are_parts_of_one_file() {
    let (tracks, packets) = h264_aac();
    for format in FORMATS {
        let folder = Folder::new("ranges");
        write(&folder, &tracks, &packets, options(1000, format, PlaylistKind::OnDemand));
        let mut whole = Vec::new();
        let mut list = String::from("#EXTM3U\n#EXT-X-TARGETDURATION:3\n");
        if format == SegmentFormat::Mp4 {
            whole = folder.read("a_init.mp4");
            list += &format!("#EXT-X-MAP:URI=\"all\",BYTERANGE=\"{}@0\"\n", whole.len());
        }
        for (i, (length, name)) in segments(&folder.text()).iter().enumerate() {
            let data = folder.read(name);
            let start = if i == 0 { format!("@{}", whole.len()) } else { String::new() };
            list += &format!("#EXTINF:{length},\n#EXT-X-BYTERANGE:{}{start}\nall\n", data.len());
            whole.extend(data);
        }
        std::fs::write(folder.0.join("all"), &whole).unwrap();
        std::fs::write(folder.0.join("a.m3u8"), &list).unwrap();
        assert_same(&tracks, &packets, &mut read(&folder));
        std::fs::write(folder.0.join("all"), &whole[..whole.len() - 1]).unwrap();
        assert!(refused(&folder, &list).contains("ends before the byte range"));
    }
}

#[test]
fn other_pictures_are_a_discontinuity() {
    // The camera's pictures, two seconds later than those of the other file.
    let (mut tracks, mut packets) = h264_aac();
    tracks.truncate(1);
    packets.retain(|packet| packet.track == tracks[0].id);
    for (i, unit) in (0..).zip(access_units(H264_CAMERA)) {
        packets.push(Packet {
            track: tracks[0].id,
            pts: Duration::from_millis(2000 + i * 40),
            keyframe: i == 0,
            data: unit.to_vec().into(),
        });
    }
    let count = packets.len();
    for format in FORMATS {
        let folder = Folder::new("change");
        write(&folder, &tracks, &packets, options(60_000, format, PlaylistKind::OnDemand));
        let text = folder.text();
        let found = segments(&text);
        assert_eq!(found.len(), 2, "{text}");
        let tail = text.split_once("#EXT-X-DISCONTINUITY\n").expect("the tag").1;
        assert_eq!(text.matches("#EXT-X-DISCONTINUITY").count(), 1);
        let mut read = 0;
        if format == SegmentFormat::Ts {
            assert!(tail.starts_with("#EXTINF"));
            for (i, (_, name)) in found.iter().enumerate() {
                let mut demuxer = TsDemuxer::new(&folder.read(name)).unwrap();
                read += self::packets(&mut demuxer).len();
                let is_large = matches!(demuxer.tracks()[0].kind, TrackKind::Video { width, .. } if width > 96);
                assert_eq!(is_large, i == 1);
            }
        } else {
            assert!(tail.starts_with("#EXT-X-MAP:URI=\"a_init-1.mp4\"\n#EXTINF"), "{tail}");
            for (init, (_, name)) in ["a_init.mp4", "a_init-1.mp4"].iter().zip(&found) {
                let data = [folder.read(init), folder.read(name)].concat();
                let mut demuxer = Mp4Demuxer::new(&data).unwrap();
                read += self::packets(&mut demuxer).len();
                let is_large = matches!(demuxer.tracks()[0].kind, TrackKind::Video { width, .. } if width > 96);
                // The size in the track is what the caller said of the whole.
                assert!(!is_large);
            }
        }
        assert_eq!(read, count);

        // Read as one stream, with the new parameter sets in the pictures.
        let back = self::packets(&mut self::read(&folder));
        assert_eq!(back.len(), count);
        let first = back.iter().map(|packet| packet.pts).min().unwrap();
        assert_eq!(first, Duration::ZERO);
        let own = packets.iter().map(|packet| packet.pts).min().unwrap();
        for (a, b) in packets.iter().zip(&back) {
            let away = (a.pts - own).abs_diff(b.pts);
            assert!(away <= Duration::from_millis(1), "{away:?} at {:?}", a.pts);
        }
        let camera = &back[count - access_units(H264_CAMERA).len()];
        assert!(camera.keyframe && camera.data.windows(4).any(|part| part == [0x67, 100, 0, 40]));
    }
}

#[test]
fn sound_is_cut_too() {
    // Alone, and going on when the pictures have ended.
    let mut source = AdtsDemuxer::new(AAC).unwrap();
    let mut sound = packets(&mut source);
    let length = sound.last().unwrap().pts + Duration::from_nanos(21_333_333);
    sound = repeated(&sound, 12, length);
    let end = length * 12;
    let track = source.tracks()[0].clone();
    for format in FORMATS {
        let folder = Folder::new("sound");
        let tracks = std::slice::from_ref(&track);
        write(&folder, tracks, &sound, options(1000, format, PlaylistKind::OnDemand));
        let text = folder.text();
        let found = segments(&text);
        let (last, others) = found.split_last().unwrap();
        assert!(others.len() >= 2 && last.0 <= 1.03);
        // The first frame at 1 s or later; a frame lasts 21.3 ms.
        assert!(others.iter().all(|(length, _)| (0.997..1.022).contains(length)), "{text}");
        let sum: f64 = found.iter().map(|(length, _)| length).sum();
        assert!((sum - end.as_secs_f64()).abs() < 0.001, "{sum} {end:?}");
        assert!(text.contains("#EXT-X-INDEPENDENT-SEGMENTS"));
        assert_same(tracks, &sound, &mut *joined(&folder, format));
        // Each has as much sound as it says.
        for (length, name) in &found {
            let data = folder.read(name);
            let count = match format {
                SegmentFormat::Ts => self::packets(&mut TsDemuxer::new(&data).unwrap()).len(),
                SegmentFormat::Mp4 => {
                    let data = [folder.read("a_init.mp4"), data].concat();
                    self::packets(&mut Mp4Demuxer::new(&data).unwrap()).len()
                }
            };
            assert_eq!(count, (length * 48_000.0 / 1024.0).round() as usize, "{name}");
        }
    }

    let (tracks, mut packets) = h264_aac();
    packets.retain(|packet| packet.track == tracks[0].id);
    let mut both = vec![tracks[0].clone(), track.clone()];
    both[1].id = TrackId(7);
    packets.extend(sound.iter().map(|packet| Packet {
        track: TrackId(7),
        ..packet.clone()
    }));
    packets.sort_by_key(|packet| (packet.track != tracks[0].id, packet.pts));
    // In turns, as a muxer wants them.
    let (video, sound) = packets.split_at(50);
    let mut mixed = Vec::new();
    let mut video = video.iter().enumerate().peekable();
    for packet in sound {
        while video.peek().is_some_and(|(i, _)| Duration::from_millis(*i as u64 * 40) <= packet.pts) {
            mixed.extend(video.next().map(|(_, packet)| packet.clone()));
        }
        mixed.push(packet.clone());
    }
    mixed.extend(video.map(|(_, packet)| packet.clone()));
    for format in FORMATS {
        let folder = Folder::new("ended");
        write(&folder, &both, &mixed, options(700, format, PlaylistKind::OnDemand));
        let found = segments(&folder.text());
        assert!(found.iter().all(|(length, _)| *length < 1.6), "{found:?}");
        assert_same(&both, &mixed, &mut *joined(&folder, format));
    }
}

#[test]
fn what_is_refused() {
    let folder = Folder::new("refused");
    let video = |id| Track {
        id: TrackId(id),
        codec: Codec::H264,
        kind: TrackKind::Video {
            width: 16,
            height: 16,
            display: Display::default(),
        },
        extra_data: Vec::new(),
    };
    let refusal = |path: &Path, tracks: Vec<Track>| {
        match HlsMuxer::create(path, tracks, HlsOptions::default()) {
            Ok(_) => panic!("was taken"),
            Err(error) => error.to_string(),
        }
    };
    let path = folder.0.join("a.m3u8");
    assert!(refusal(&path, vec![video(1), video(2)]).contains("one video track"));
    assert!(refusal(&path, vec![]).contains("at least one track"));
    assert!(refusal(Path::new("/"), vec![video(1)]).contains("not a name"));
    let (tracks, packets) = h264_aac();
    let path = folder.0.join("not-there/a.m3u8");
    let mut muxer = HlsMuxer::create(path, tracks, HlsOptions::default()).unwrap();
    let error = packets.iter().find_map(|packet| muxer.write_packet(packet).err());
    let error = error.expect("no such folder").to_string();
    assert!(error.contains("cannot create") && error.contains("a-00000.ts"), "{error}");
}

/// What `#EXT-X-MEDIA` says of sound or subtitles in a playlist of their own.
fn media(kind: &str, name: &str, uri: &str, more: &str) -> String {
    format!("#EXT-X-MEDIA:TYPE={kind},GROUP-ID=\"g\",NAME=\"{name}\",URI=\"{uri}\"{more}\n")
}

/// `a.m3u8`, which says that all of `media` goes with the pictures in `v/a.m3u8`.
fn write_master(folder: &Folder, media: &[String]) {
    let text = format!(
        "#EXTM3U\n{}#EXT-X-STREAM-INF:BANDWIDTH=9,AUDIO=\"g\",SUBTITLES=\"g\"\nv/a.m3u8\n",
        media.concat()
    );
    std::fs::write(folder.0.join("a.m3u8"), text).unwrap();
}

/// A folder in `folder`, which goes away with that one.
fn inner(folder: &Folder, name: &str) -> std::mem::ManuallyDrop<Folder> {
    let path = folder.0.join(name);
    std::fs::create_dir_all(&path).unwrap();
    std::mem::ManuallyDrop::new(Folder(path))
}

#[test]
fn sound_in_playlists_of_its_own() {
    let (tracks, packets) = h264_aac();
    let of = |track: &Track| {
        let own = packets.iter().filter(|packet| packet.track == track.id);
        own.cloned().collect::<Vec<Packet>>()
    };
    let sound = tracks.iter().position(|track| !track.codec.is_video()).unwrap();
    for format in FORMATS {
        let folder = Folder::new(&format!("apart-{format:?}"));
        let apart = [("v", &tracks[1 - sound]), ("s", &tracks[sound])];
        if format == SegmentFormat::Ts {
            for (name, track) in apart {
                let options = options(1000, format, PlaylistKind::OnDemand);
                write(&inner(&folder, name), std::slice::from_ref(track), &of(track), options);
            }
        } else {
            // An MP4 on its own starts when its first packet does. These two share a clock.
            let options = DashOptions {
                target: Duration::from_secs(1),
                has_playlists: true,
                ..DashOptions::default()
            };
            let both = apart.map(|(_, track)| track.clone()).to_vec();
            let mut muxer = DashMuxer::create(folder.0.join("a.mpd"), both, options).unwrap();
            packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
            muxer.finalize().unwrap();
            for (i, (name, _)) in apart.iter().enumerate() {
                let inside = inner(&folder, name);
                for file in folder.files() {
                    let to = if file == format!("media_{i}.m3u8") { "a.m3u8" } else { &file };
                    if file.contains(&format!("stream{i}")) || to != file {
                        std::fs::rename(folder.0.join(&file), inside.0.join(to)).unwrap();
                    }
                }
            }
        }
        let english = media("AUDIO", "First", "s/a.m3u8", ",LANGUAGE=\"en\",DEFAULT=YES");
        write_master(&folder, std::slice::from_ref(&english));
        let expected = [tracks[1 - sound].clone(), tracks[sound].clone()];
        let mut hls = read(&folder);
        assert_same(&expected, &packets, &mut hls);
        let about = hls.metadata().unwrap().tracks;
        assert_eq!((about.len(), about[0].title.as_deref()), (2, None));
        let first = (about[1].language.as_deref(), about[1].title.as_deref(), about[1].is_default);
        assert_eq!(first, (Some("eng"), Some("First"), true));

        // Of the packets of both, the earlier one comes first, as far as pictures
        // that are not in the order of their times allow it.
        let mut latest = Duration::ZERO;
        for packet in self::packets(&mut read(&folder)) {
            assert!(packet.pts + Duration::from_millis(200) > latest, "{:?} after {latest:?}", packet.pts);
            latest = latest.max(packet.pts);
        }

        // The same sound twice is there once, and the pictures are read even if
        // some sound is not there or is none.
        std::fs::write(folder.0.join("none.m3u8"), "#EXTM3U\n#EXTINF:1,\na.m3u8\n").unwrap();
        let others = [
            english.clone(),
            media("AUDIO", "Second", "s/a.m3u8", ""),
            media("AUDIO", "Third", "third.m3u8", ""),
            media("AUDIO", "Fourth", "none.m3u8", ""),
            media("AUDIO", "Fifth", "v/a.m3u8", ""),
        ];
        write_master(&folder, &others);
        let mut hls = read(&folder);
        assert_same(&expected, &packets, &mut hls);
        let lost: Vec<&str> = hls.skipped().iter().map(|track| &track.format[..]).collect();
        assert_eq!(lost.len(), 2, "{lost:?}");
        assert!(lost[0].contains("\"Third\"") && lost[0].contains("not there"), "{lost:?}");
        assert!(lost[1].contains("\"Fourth\"") && lost[1].contains("neither"), "{lost:?}");
    }
}

/// An ID3 tag with the time of what follows, as Apple's programs write it.
fn time_tag(ticks: u64) -> Vec<u8> {
    let mut frame = b"com.apple.streaming.transportStreamTimestamp\0".to_vec();
    frame.extend(ticks.to_be_bytes());
    let mut tag = b"ID3\x04\0\0\0\0\0".to_vec();
    tag.push(frame.len() as u8 + 10);
    tag.extend(b"PRIV\0\0\0");
    tag.push(frame.len() as u8);
    tag.extend(b"\0\0");
    tag.extend(frame);
    tag
}

#[test]
fn segments_of_bare_sound() {
    let folder = Folder::new("bare");
    let mut source = AdtsDemuxer::new(AAC).unwrap();
    let tracks = source.tracks().to_vec();
    let expected = packets(&mut source);
    // Three segments of whole frames, whose headers have 7 bytes here.
    let mut text = String::from("#EXTM3U\n");
    let mut rest = AAC;
    let first = 90_000 * 20;
    for (i, part) in expected.chunks(expected.len().div_ceil(3)).enumerate() {
        let length = part.iter().map(|packet| packet.data.len() + 7).sum();
        let (own, tail) = rest.split_at(length);
        rest = tail;
        let ticks = first + (part[0].pts.as_secs_f64() * 90_000.0).round() as u64;
        std::fs::write(folder.0.join(format!("{i}.aac")), [&time_tag(ticks)[..], own].concat()).unwrap();
        text += &format!("#EXTINF:{},\n{i}.aac\n", part.len() as f64 * 1024.0 / 48000.0);
    }
    assert!(rest.is_empty() && text.contains("2.aac"));
    std::fs::write(folder.0.join("s.m3u8"), &text).unwrap();
    let mut alone = HlsDemuxer::open(folder.0.join("s.m3u8")).unwrap();
    assert_same(&tracks, &expected, &mut alone);

    // With pictures the tag says when the sound starts: here 2 s after them.
    let pictures = h264_aac();
    let video = pictures.0.iter().find(|track| track.codec.is_video()).unwrap();
    let mut own: Vec<Packet> =
        pictures.1.into_iter().filter(|packet| packet.track == video.id).collect();
    let start = own.iter().map(|packet| packet.pts).min().unwrap();
    own.iter_mut().for_each(|packet| packet.pts -= start);
    let inside = inner(&folder, "v");
    let options = options(1000, SegmentFormat::Ts, PlaylistKind::OnDemand);
    write(&inside, std::slice::from_ref(video), &own, options);
    let clock = TsDemuxer::new(&inside.read("a-00000.ts")).unwrap().start_time();
    let ticks = (clock.as_secs_f64() * 90_000.0).round() as u64;
    for (delay, expected) in [(180_000, 2000), (90_000 * 3600, 0)] {
        for i in 0..3 {
            let path = folder.0.join(format!("{i}.aac"));
            let mut data = std::fs::read(&path).unwrap();
            data.splice(..time_tag(0).len(), time_tag(ticks + delay + i));
            std::fs::write(path, data).unwrap();
        }
        write_master(&folder, &[media("AUDIO", "Bare", "s.m3u8", "")]);
        let mut hls = read(&folder);
        let sound = hls.tracks()[1].id;
        let all = packets(&mut hls);
        let first = |is_sound: bool| {
            let own = all.iter().filter(|packet| (packet.track == sound) == is_sound);
            own.map(|packet| packet.pts.as_millis()).min().unwrap()
        };
        assert_eq!((first(false), first(true)), (0, expected));
    }
}

#[test]
fn subtitles_in_playlists_of_their_own() {
    let folder = Folder::new("words");
    let (tracks, packets) = h264_aac();
    let inside = inner(&folder, "v");
    write(&inside, &tracks, &packets, options(1000, SegmentFormat::Ts, PlaylistKind::OnDemand));
    let clock = TsDemuxer::new(&inside.read("a-00000.ts")).unwrap().start_time();
    let ticks = (clock.as_secs_f64() * 90_000.0).round() as u64;
    let head = format!("WEBVTT\nX-TIMESTAMP-MAP=MPEGTS:{},LOCAL:00:00:10.000\n\n", ticks + 45_000);
    let style = "STYLE\n::cue { color: red }\n\n";
    let both = "00:11.500 --> 00:13.000 line:0\nboth\n\n";
    let first = format!("{head}{style}00:10.000 --> 00:11.000\none\n\n{both}");
    std::fs::write(folder.0.join("0.vtt"), first).unwrap();
    std::fs::write(folder.0.join("1.vtt"), format!("{head}{both}00:12.500 --> 00:13.000\ntwo\n")).unwrap();
    std::fs::write(folder.0.join("2.vtt"), &head).unwrap();
    std::fs::write(folder.0.join("3.vtt"), "nothing").unwrap();
    let playlist = "#EXTM3U\n#EXTINF:2,\n0.vtt\n#EXTINF:2,\n1.vtt\n#EXTINF:2,\n2.vtt\n";
    std::fs::write(folder.0.join("w.m3u8"), playlist).unwrap();
    std::fs::write(folder.0.join("x.m3u8"), "#EXTM3U\n#EXTINF:2,\n3.vtt\n").unwrap();
    let german = media("SUBTITLES", "Deutsch", "w.m3u8", ",LANGUAGE=\"de\",FORCED=YES");
    write_master(&folder, &[german, media("SUBTITLES", "Broken", "x.m3u8", "")]);

    let mut hls = read(&folder);
    assert_eq!(hls.subtitle_tracks().len(), 1);
    let listed = hls.subtitle_tracks()[0].clone();
    assert!(listed.cues.is_empty() && listed.header.ends_with(b"color: red }"), "{listed:?}");
    let info = (listed.info.language.as_deref(), listed.info.title.as_deref(), listed.info.is_forced);
    assert_eq!(info, (Some("ger"), Some("Deutsch"), true));
    let words = hls.read_subtitles(listed.id).unwrap();
    let cues: Vec<(u128, String)> = words
        .cues
        .iter()
        .map(|cue| (cue.start.as_millis(), String::from_utf8_lossy(&cue.data).into_owned()))
        .collect();
    let expected = [(500, "\n\none"), (2000, "\nline:0\nboth"), (3000, "\n\ntwo")];
    assert_eq!(cues, expected.map(|(time, text)| (time, text.to_owned())));
    assert!(hls.tracks().iter().all(|track| track.id.0 != listed.id));
    assert!(hls.read_subtitles(99).is_err());
    let [lost] = hls.skipped() else {
        panic!("{:?}", hls.skipped());
    };
    assert!(lost.format.contains("\"Broken\"") && lost.format.contains("no WebVTT"), "{}", lost.format);
    assert_same(&tracks, &packets, &mut hls);
}
