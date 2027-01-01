//! `liteenc` with `-ss`, `-t` and `-to`: which pictures and samples are left,
//! when they come, and where copies start.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lite_encoder::audio::{decoded_rate, PacketCounter};
use lite_encoder::codec::gif::GifReader;
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Packet, Track, TrackKind};
use lite_encoder::mux::{MkvMuxer, Mp4Muxer, Trim};

/// 16 pictures at 30 a second with B pictures, key pictures at 0 and 8.
const B_FRAMES: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
/// 25 pictures of H.265 at 25 a second, key pictures at 0, 12 and 24, and AAC.
/// Pictures 10 and 11 come behind key picture 12 and build on those before.
const H265: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
/// 25 pictures at 25 a second, key pictures at 0, 10 and 20, and FLAC from
/// 0.4 s on.
const LATE: &[u8] = include_bytes!("fixtures/x264-flac-late-64x48.mkv");
const WAV: &[u8] = include_bytes!("fixtures/wav-s24-ext-stereo.wav");

const MS: fn(u64) -> Duration = Duration::from_millis;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str, input: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-cut-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("in"), input).unwrap();
        Folder(path)
    }

    /// The exit code and the message of `liteenc`, run in the folder.
    fn run(&self, args: &str) -> (i32, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split_whitespace())
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        (run.status.code().expect("exit code"), message)
    }

    /// Run it, and return the last file named.
    fn make(&self, args: &str) -> Vec<u8> {
        let (code, message) = self.run(&format!("-y {args}"));
        assert_eq!(code, 0, "{args}: {message}");
        std::fs::read(self.0.join(args.split_whitespace().last().unwrap())).unwrap()
    }

    /// The pictures that a command line gives.
    fn pictures(&self, args: &str) -> Vec<Vec<u8>> {
        let file = self.make(&format!("{args} -an -c:v rawvideo out.y4m"));
        let head = file.iter().position(|&byte| byte == b'\n').unwrap() + 1;
        let fields = std::str::from_utf8(&file[..head]).unwrap().split_whitespace();
        let size: Vec<usize> =
            fields.filter(|f| f.starts_with(['W', 'H'])).map(|f| f[1..].parse().unwrap()).collect();
        let length = "FRAME\n".len() + size[0] * size[1] * 3 / 2;
        file[head..].chunks(length).map(<[u8]>::to_vec).collect()
    }

    /// The samples that a command line gives, 16 bits each, all channels.
    fn samples(&self, args: &str) -> Vec<u8> {
        let file = self.make(&format!("{args} -vn -c:a pcm_s16le out.wav"));
        let data = file.windows(4).position(|name| name == b"data").unwrap();
        file[data + 8..].to_vec()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The packets of one kind, and how much of the sound is heard, in samples.
struct Stream {
    track: Track,
    packets: Vec<Packet>,
    /// When it starts and how many samples it has, for sound.
    heard: (Duration, u64),
}

fn streams(mut demuxer: impl Demuxer) -> Vec<Stream> {
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        packets.push(packet);
    }
    let stream = |track: &Track| {
        let mut own: Vec<Packet> = packets.clone();
        own.retain(|packet| packet.track == track.id);
        let mut heard = (Duration::ZERO, 0);
        if let (TrackKind::Audio { .. }, [first, others @ ..]) = (&track.kind, &own[..]) {
            let mut counter = PacketCounter::new(track, first);
            others.iter().for_each(|packet| counter.add(track, packet));
            let clock = counter.clock();
            let audible = demuxer.audible(track.id);
            let from = clock.sample_at(audible.from).max(0) as u64;
            let to = audible.to.map_or(clock.count(), |to| clock.sample_at(to) as u64);
            heard = (clock.time(from), to.min(clock.count()) - from);
        }
        Stream { track: track.clone(), packets: own, heard }
    };
    demuxer.tracks().iter().map(stream).collect()
}

fn sorted_times(stream: &Stream) -> Vec<Duration> {
    let mut times: Vec<Duration> = stream.packets.iter().map(|packet| packet.pts).collect();
    times.sort();
    times
}

fn is_near(a: Duration, b: Duration) -> bool {
    a.abs_diff(b) <= MS(1)
}

#[test]
fn the_pictures_from_the_start_to_the_end_are_left() {
    // The times of the first and the last picture, and how many there are.
    let folder = Folder::new("pictures", B_FRAMES);
    let all = folder.pictures("-i in");
    assert_eq!(all.len(), 16);
    for (args, from, to) in [
        ("-ss 0.1 -i in", 3, 16),
        ("-ss 0.099 -i in", 3, 16),
        ("-ss 0.101 -i in", 4, 16),
        // Picture 7 is at 0.23333..., which nobody types to the end.
        ("-ss 0.233334 -i in", 7, 16),
        ("-ss 0.23334 -i in", 8, 16),
        // Between the key pictures, and right at the second.
        ("-ss 0.2 -t 0.2 -i in", 6, 12),
        ("-i in -ss 0.266667 -to 0.4", 8, 12),
        ("-t 0.2 -i in", 0, 6),
        ("-i in -t 0.201", 0, 7),
        ("-ss 0:00:00.2 -to 00:00.4 -i in", 6, 12),
        // `-to` behind `-i` counts from the first `-ss`, and starts add up.
        ("-ss 0.2 -i in -to 0.2", 6, 12),
        ("-ss 0.1 -t 0.3 -i in -ss 100ms -t 2", 6, 12),
        ("-ss 0.1 -i in -ss 0.1 -to 0.3", 6, 12),
        // `-t` counts, not `-to`.
        ("-ss 0.2 -t 0.2 -to 0.3 -i in", 6, 12),
    ] {
        let got = folder.pictures(args);
        assert_eq!(got.len(), to - from, "{args}");
        assert!(got == all[from..to], "{args}: other pictures");
    }
}

#[test]
fn key_pictures_with_leading_ones_give_the_same_pictures() {
    for (name, input) in [("h265", H265), ("h264", LATE)] {
        let folder = Folder::new(name, input);
        let all = folder.pictures("-i in");
        assert_eq!(all.len(), 25);
        for from in [1, 7, 10, 11, 12, 13, 19, 23] {
            let ss = from as f64 * 0.04 - 0.002;
            let got = folder.pictures(&format!("-ss {ss} -t 0.12 -i in"));
            assert!(got == all[from..(from + 3).min(25)], "{name} from picture {from}");
        }
    }
}

#[test]
fn sound_is_cut_to_the_sample() {
    let folder = Folder::new("sound", H265);
    let all = folder.samples("-i in");
    // 16-bit samples per second, in bytes.
    let info = streams(Mp4Demuxer::new(H265).unwrap());
    let sound = info.iter().find(|stream| stream.track.codec == Codec::Aac).unwrap();
    let TrackKind::Audio { channels, .. } = sound.track.kind else { unreachable!() };
    let width = 2 * usize::from(channels);
    let rate = f64::from(decoded_rate(&sound.track));
    let place = |time: f64| (time * rate).round() as usize * width;
    for (from, to) in [(0.0, 0.5), (0.1, 0.3), (0.33333, 0.66666), (0.51, 0.52)] {
        for args in [
            format!("-ss {from} -to {to} -i in"),
            format!("-i in -ss {from} -to {to}"),
        ] {
            let got = folder.samples(&args);
            let expected = &all[place(from)..place(to)];
            assert_eq!(got.len(), expected.len(), "{args}");
            assert!(got == expected, "{args}: other samples");
        }
    }
}

#[test]
fn picture_and_sound_stay_together() {
    let before = streams(MkvDemuxer::new(LATE).unwrap());
    let folder = Folder::new("together", LATE);
    for start in [110, 130, 250, 510] {
        for (name, sound) in [("out.mkv", "flac"), ("out.mp4", "aac")] {
            let args = format!("-ss {start}ms -t 0.35 -i in -c:v h264 -c:a {sound} {name}");
            let file = folder.make(&args);
            let after = match sound {
                "flac" => streams(MkvDemuxer::new(&file).unwrap()),
                _ => streams(Mp4Demuxer::new(&file).unwrap()),
            };
            let start = MS(start);
            let shown: Vec<Duration> = sorted_times(&before[0])
                .into_iter()
                .filter(|&time| time >= start && time < start + MS(350))
                .collect();
            let times = sorted_times(&after[0]);
            assert_eq!(times.len(), shown.len(), "{args}");
            // How much later than the first picture the sound starts.
            let expected_sound = before[1].heard.0.max(start);
            let distance = |sound: Duration, picture: Duration| {
                sound.as_secs_f64() - picture.as_secs_f64()
            };
            let wanted = distance(expected_sound, shown[0]);
            let got = distance(after[1].heard.0, times[0]);
            assert!((wanted - got).abs() <= 0.001, "{args}: {got} s and not {wanted} s");
            for (time, shown_at) in times.iter().zip(&shown) {
                assert!(is_near(*time - times[0], *shown_at - shown[0]), "{args}");
            }
            let length = start + MS(350) - expected_sound;
            let samples = (length.as_secs_f64() * f64::from(decoded_rate(&after[1].track))) as u64;
            assert!(after[1].heard.1.abs_diff(samples) <= 48, "{args}: {}", after[1].heard.1);
        }
    }
}

#[test]
fn a_copy_starts_with_the_key_picture_before_the_start() {
    let folder = Folder::new("copy", LATE);
    let before = streams(MkvDemuxer::new(LATE).unwrap());
    let (code, message) = folder.run("-ss 0.55 -to 0.7 -i in -c copy out.mkv");
    assert_eq!(code, 0, "{message}");
    assert!(message.contains("starting at 0.400 s in place of 0.550 s"), "{message}");
    let after = streams(MkvDemuxer::new(&std::fs::read(folder.0.join("out.mkv")).unwrap()).unwrap());

    let pictures = &after[0].packets;
    let first = before[0].packets.iter().position(|p| p.keyframe && p.pts == MS(400)).unwrap();
    assert!(pictures[0].keyframe && pictures[0].pts == Duration::ZERO);
    for (copy, original) in pictures.iter().zip(&before[0].packets[first..]) {
        assert_eq!(copy.data, original.data);
        assert_eq!(copy.pts, original.pts - MS(400));
    }
    // All pictures before the end, and at most those that they build on.
    let wanted = sorted_times(&before[0]).iter().filter(|t| (MS(400)..MS(700)).contains(t)).count();
    assert!((wanted..wanted + 4).contains(&pictures.len()), "{} pictures", pictures.len());
    // The sound is there from the first picture to the end that was asked for.
    let (start, samples) = after[1].heard;
    assert!(is_near(start, Duration::ZERO), "{start:?}");
    let length = f64::from(decoded_rate(&after[1].track)) * 0.3;
    assert!((samples as f64 - length).abs() <= 48.0, "{samples} samples");
}

#[test]
fn an_mp4_copy_hides_the_pictures_before_the_start() {
    let folder = Folder::new("hidden", H265);
    let all = folder.pictures("-i in");
    let before = streams(Mp4Demuxer::new(H265).unwrap());
    let whole = folder.samples("-i in -ss 0.63");
    let (code, message) = folder.run("-ss 0.63 -i in -c copy out.mp4");
    assert_eq!((code, message.contains("starting at")), (0, false), "{message}");
    let file = std::fs::read(folder.0.join("out.mp4")).unwrap();
    let copy = Mp4Demuxer::new(&file).unwrap();
    // From key picture 12 on. Picture 16, at 0.64 s, is the first to be seen.
    let shown = copy.audible(copy.tracks()[0].id).from;
    let after = streams(copy);
    assert!(after[0].packets[0].keyframe && after[0].packets.len() == 13);
    assert_eq!(shown - sorted_times(&after[0])[0], MS(160));
    assert!(folder.pictures("-i out.mp4") == all[16..], "other pictures");
    let first = sorted_times(&before[0])[16];
    let wanted = (first - before[0].packets[0].pts).as_secs_f64() - 0.63;
    assert!((shown.as_secs_f64() - after[1].heard.0.as_secs_f64() - wanted).abs() <= 0.001);
    assert_eq!(folder.samples("-i out.mp4").len(), whole.len());

    // Other files cannot hide them, and say so.
    let (code, message) = folder.run("-y -i out.mp4 -c copy out.mkv");
    assert!(code == 0 && message.contains("0.150 s of pictures at the start"), "{message}");
    assert!(folder.pictures("-i out.mkv") == all[12..], "other pictures");
}

#[test]
fn a_copy_leaves_out_pictures_shown_before_its_key_picture() {
    let folder = Folder::new("leading-copy", H265);
    let all = folder.pictures("-i in");
    let copy = folder.make("-ss 0.53 -i in -an -c copy out.mkv");
    let copied = streams(MkvDemuxer::new(&copy).unwrap());
    assert_eq!(sorted_times(&copied[0]), (0..13).map(|n| MS(40 * n)).collect::<Vec<_>>());
    assert!(copied[0].packets[0].keyframe && copied[0].packets[0].pts == Duration::ZERO);
    assert!(folder.pictures("-i out.mkv") == all[12..], "other pictures");
}

#[test]
fn copied_sound_starts_at_the_sample_where_the_file_can_say_so() {
    let folder = Folder::new("copied-sound", H265);
    let before = streams(Mp4Demuxer::new(H265).unwrap());
    let rate = f64::from(decoded_rate(&before[1].track));
    let all = folder.samples("-i in");
    for name in ["out.m4a", "out.mka"] {
        folder.make(&format!("-ss 0.31 -t 0.2 -i in -vn -c copy {name}"));
        let got = folder.samples(&format!("-i {name}"));
        let width = all.len() / before[1].heard.1 as usize;
        let place = (0.31 * rate).round() as usize * width;
        assert_eq!(got.len() / width, (0.2 * rate).round() as usize, "{name}");
        // All of it is right from the first sample on, but for the noise that an
        // AAC decoder makes up.
        let numbers = |bytes: &[u8]| -> Vec<i16> {
            bytes.as_chunks().0.iter().map(|&pair| i16::from_le_bytes(pair)).collect()
        };
        let (got, all) = (numbers(&got), numbers(&all[place..place + got.len()]));
        assert!(got.iter().any(|sample| sample.abs() > 1000), "{name} is silent");
        let is_same = got.iter().zip(&all).all(|(a, b)| a.abs_diff(*b) <= 1);
        assert!(is_same, "{name}: other samples");
    }
    let message = folder.run("-ss 0.31 -t 0.2 -i in -vn -c copy out.aac").1;
    assert!(message.contains("this kind of file cannot say so"), "{message}");
}

#[test]
fn copied_pcm_is_cut_between_two_samples() {
    let folder = Folder::new("pcm", WAV);
    let data = |file: &[u8]| {
        let at = file.windows(4).position(|name| name == b"data").unwrap();
        let length = u32::from_le_bytes(file[at + 4..at + 8].try_into().unwrap());
        file[at + 8..at + 8 + length as usize].to_vec()
    };
    let all = data(WAV);
    // Two channels of three bytes.
    let rate = f64::from(u32::from_le_bytes(WAV[24..28].try_into().unwrap()));
    let got = data(&folder.make("-ss 0.0213 -t 0.03 -i in -c copy out.wav"));
    let place = |time: f64| (time * rate).round() as usize * 6;
    assert!(got == all[place(0.0213)..place(0.0513)], "{} bytes", got.len());
}

#[test]
fn a_still_can_be_shown_for_some_time() {
    let folder = Folder::new("still", B_FRAMES);
    folder.make("-ss 0.2 -i in -frames:v 1 still.png");
    let file = folder.make("-loop 1 -framerate 10 -i still.png -t 1.5 -c:v h264 out.mp4");
    let made = streams(Mp4Demuxer::new(&file).unwrap());
    assert_eq!(sorted_times(&made[0]), (0..15).map(|n| MS(100 * n)).collect::<Vec<_>>());
    // Pictures taken once a step start with the first that is left.
    let (code, message) = folder.run("-ss 0.2 -i in -r 10 step%d.png");
    assert_eq!(code, 0, "{message}");
    let exists = |name: &str| folder.0.join(name).exists();
    assert!(exists("step4.png") && !exists("step5.png"));
    let file = |name: &str| std::fs::read(folder.0.join(name)).unwrap();
    assert!(file("step1.png") == file("still.png"));
}

#[test]
fn the_times_in_a_gif_start_with_the_part() {
    let folder = Folder::new("gif", H265);
    // Not at a fifth of a second of the input.
    let file = folder.make("-ss 0.44 -i in -an -t 0.4 -r 5 out.gif");
    let mut reader = GifReader::new(&file).unwrap();
    let mut starts = Vec::new();
    while let Some(frame) = reader.next_frame().unwrap() {
        starts.push((frame.start, frame.delay));
    }
    assert_eq!(starts, [(MS(0), MS(200)), (MS(200), MS(200))]);
}

#[test]
fn the_sound_ends_with_the_last_picture_wanted() {
    let folder = Folder::new("count", H265);
    let all = folder.pictures("-i in");
    assert!(folder.pictures("-i in -frames:v 7") == all[..7]);
    assert!(folder.pictures("-ss 0.2 -i in -t 0.6 -frames:v 7") == all[5..12]);
    assert!(folder.pictures("-ss 0.2 -i in -t 0.2 -frames:v 7") == all[5..10]);
    assert!(folder.pictures("-i in -frames:v 700") == all);
    let samples = 44_100 * 7 / 25;
    for (args, packets) in [
        ("-i in -c:v h264 -frames:v 7", 7),
        // Every picture is there twice.
        ("-i in -c:v h264 -vf fps=50 -frames:v 14", 14),
        ("-ss 0.2 -i in -c:v h264 -frames:v 7", 7),
    ] {
        let made = streams(Mp4Demuxer::new(&folder.make(&format!("{args} -c:a aac out.mp4"))).unwrap());
        assert_eq!(made[0].packets.len(), packets, "{args}");
        assert!(made[1].heard.1.abs_diff(samples) <= 1, "{args}: {}", made[1].heard.1);
    }
    // Copied pictures are those that come first in the file.
    let made = streams(Mp4Demuxer::new(&folder.make("-i in -c copy -frames:v 7 out.mp4")).unwrap());
    let source = streams(Mp4Demuxer::new(H265).unwrap());
    assert_eq!(made[0].packets.len(), 7);
    for (packet, own) in made[0].packets.iter().zip(&source[0].packets) {
        assert_eq!(packet.data, own.data);
    }
    // Those that build on a later one come behind it and are not counted twice.
    std::fs::write(folder.0.join("b"), B_FRAMES).unwrap();
    for count in 1..5 {
        let file = folder.make(&format!("-i b -c copy -frames:v {count} out.mp4"));
        assert_eq!(streams(Mp4Demuxer::new(&file).unwrap())[0].packets.len(), count);
    }
}

#[test]
fn the_last_picture_is_shown_until_the_end_if_others_follow() {
    let folder = Folder::new("held", H265);
    // 0.2 s between two pictures.
    folder.make("-i in -an -c:v h264 -vf fps=5 slow.mp4");
    assert_eq!(folder.pictures("-i slow.mp4 -t 0.2 -vf fps=50").len(), 10);
    assert_eq!(folder.pictures("-i slow.mp4 -t 0.3 -vf fps=50").len(), 15);
}

#[test]
fn the_shortest_stream_can_end_the_output() {
    // The sound ends 0.2 s later.
    let folder = Folder::new("shortest", LATE);
    let file = folder.make("-i in -shortest -c:v h264 -c:a flac out.mkv");
    let made = streams(MkvDemuxer::new(&file).unwrap());
    let times = sorted_times(&made[0]);
    assert_eq!(times.len(), 25);
    let (start, samples) = made[1].heard;
    let TrackKind::Audio { sample_rate, .. } = made[1].track.kind else { panic!("no sound") };
    let end = start + Duration::from_secs(samples) / sample_rate;
    assert!(is_near(end, times[24] + MS(40)), "{end:?}");

    // Sound that ends before the pictures, and before its last packet does.
    let source = streams(Mp4Demuxer::new(H265).unwrap());
    let tracks = source.iter().map(|stream| stream.track.clone()).collect();
    let mut file = Vec::new();
    let mut muxer = Mp4Muxer::new(&mut file, tracks).unwrap();
    source[0].packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    source[1].packets[..20].iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    muxer.set_trim(source[1].track.id, Trim { start: 1024, end: 5000 }).unwrap();
    muxer.finalize().unwrap();
    let input = streams(Mp4Demuxer::new(&file).unwrap());
    let (start, samples) = input[1].heard;
    let end = start + Duration::from_secs(samples) / decoded_rate(&input[1].track);
    let count = sorted_times(&input[0]).iter().filter(|&&time| time < end).count();
    std::fs::write(folder.0.join("trimmed"), file).unwrap();
    let made = folder.make("-i trimmed -shortest -c:v h264 -c:a flac out.mkv");
    assert_eq!(streams(MkvDemuxer::new(&made).unwrap())[0].packets.len(), count);

    // With one stream there is nothing to wait for.
    assert_eq!(folder.pictures("-i in -shortest").len(), 25);
}

#[test]
fn pictures_whose_times_do_not_grow_are_left_out() {
    let folder = Folder::new("late", B_FRAMES);
    let all = folder.pictures("-i in");
    let source = streams(Mp4Demuxer::new(B_FRAMES).unwrap()).remove(0);
    let times = sorted_times(&source);
    let write = |name, packets: &[Packet]| {
        let mut file = Vec::new();
        let mut muxer = MkvMuxer::new(&mut file, vec![source.track.clone()]).unwrap();
        packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
        muxer.finalize().unwrap();
        std::fs::write(folder.0.join(name), file).unwrap();
    };
    // One gets the time of the picture before, one an earlier time.
    let mut packets = source.packets.clone();
    for packet in &mut packets {
        if packet.pts == times[5] {
            packet.pts = times[4];
        } else if packet.pts == times[10] {
            packet.pts = times[7];
        }
    }
    write("bad", &packets);
    let kept = |n: &usize| ![5, 10].contains(n);
    let expected: Vec<_> = (0..16).filter(kept).map(|n| all[n].clone()).collect();
    assert!(folder.pictures("-i bad -fps_mode vfr") == expected, "other pictures");

    for output in ["out.mp4", "out.y4m", "out%02d.bmp", "out.gif"] {
        let codec = match output {
            "out.mp4" => "-c:v h264",
            "out.y4m" => "-c:v rawvideo",
            _ => "",
        };
        let (code, message) = folder.run(&format!("-y -i bad {codec} -fps_mode vfr {output}"));
        assert_eq!(code, 0, "{message}");
        let warning = "2 pictures were left out: their times are not after those before";
        assert_eq!(message.matches(warning).count(), 1, "{output}: {message}");
    }
    let made = std::fs::read(folder.0.join("out.mp4")).unwrap();
    let made = sorted_times(&streams(Mp4Demuxer::new(&made).unwrap())[0]);
    let expected: Vec<_> = (0..16).filter(kept).map(|n| times[n]).collect();
    assert_eq!(made.len(), 14);
    assert!(made.iter().zip(&expected).all(|(a, b)| is_near(*a, *b)), "{made:?}");
    assert!(folder.0.join("out14.bmp").exists() && !folder.0.join("out15.bmp").exists());

    let (_, message) = folder.run("-y -i in -an -c:v rawvideo out.y4m");
    assert!(!message.contains("left out"), "{message}");

    // The times of decoding in place of those of showing: nearly all pictures
    // get one, and only those at a change of the order are lost.
    packets.clone_from(&source.packets);
    packets.iter_mut().zip(&times).for_each(|(packet, time)| packet.pts = *time);
    write("order", &packets);
    let made = folder.make("-i order -c:v h264 order.mp4");
    let made = sorted_times(&streams(Mp4Demuxer::new(&made).unwrap())[0]);
    assert!((13..=16).contains(&made.len()), "{made:?}");
    assert!(made.windows(2).all(|pair| pair[0] < pair[1]), "{made:?}");
    let kept = folder.pictures("-i order -fps_mode vfr");
    let mut rest = all.iter();
    assert!(kept.iter().all(|picture| rest.any(|other| other == picture)), "another order");
}

#[test]
fn a_part_that_is_not_there_is_refused() {
    let folder = Folder::new("refused", B_FRAMES);
    for (args, reason) in [
        ("-i in -map 0:a -frames:v 3 out.wav", "`-frames:v` counts pictures"),
        ("-ss 30 -i in -c copy out.mkv", "the input ends"),
        ("-i in -ss 0.55 -c:v h264 out.mkv", "the input ends"),
        ("-ss 2 -to 1 -i in out.mkv", "leave nothing"),
        ("-t 1 -i in -ss 1 out.mkv", "leave nothing"),
        ("-i in -t 0 out.mkv", "leave nothing"),
        ("-ss 1:75 -i in out.mkv", "`1:75`"),
        ("-ss -3 -i in out.mkv", "`-3`"),
    ] {
        let (code, message) = folder.run(args);
        assert_eq!(code, 2, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
        assert!(!folder.0.join("out.mkv").exists(), "{args} left a file");
    }
}
