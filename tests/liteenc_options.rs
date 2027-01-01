//! Options of `liteenc` that people know from ffmpeg: where key pictures come,
//! what the pictures say of themselves, how much is written, into how many
//! files, and what is said on the way.

use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::Duration;

use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Rotation, TrackKind};

/// One second with 25 pictures.
const VIDEO: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("in.mp4"), VIDEO).unwrap();
        Folder(path)
    }

    fn run(&self, args: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split(' '))
            .output()
            .expect("run liteenc")
    }

    /// What it says on stdout and on stderr.
    fn make(&self, args: &str) -> (String, String) {
        let run = self.run(args);
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        assert_eq!(run.status.code(), Some(0), "{args}: {}", text(&run.stderr));
        (text(&run.stdout), text(&run.stderr))
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn video(&self, name: &str) -> Video {
        let mut demuxer = Mp4Demuxer::new(&self.read(name)).unwrap();
        let tracks = demuxer.tracks().to_vec();
        let track = tracks.iter().find(|track| track.codec.is_video()).unwrap().clone();
        let mut video = Video { codec: track.codec, kind: track.kind, keys: Vec::new(), count: 0 };
        while let Some(packet) = demuxer.read_packet().unwrap() {
            if packet.track == track.id {
                if packet.keyframe {
                    video.keys.push(video.count);
                }
                video.count += 1;
            }
        }
        video
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Video {
    codec: Codec,
    kind: TrackKind,
    /// Which packets are key pictures.
    keys: Vec<usize>,
    count: usize,
}

#[test]
fn key_pictures_come_where_they_are_wanted() {
    let folder = Folder::new("keys");
    let keys = |options: &str| {
        folder.make(&format!("-y -i in.mp4 -an -c:v h264 -preset veryfast {options} out.mp4"));
        folder.video("out.mp4").keys
    };
    assert_eq!(keys("-force_key_frames expr:gte(t,n_forced*0.4)"), [0, 10, 20]);
    assert_eq!(keys("-force_key_frames 0.2,0.71"), [0, 5, 18]);
    assert_eq!(keys("-g 10 -keyint_min 10"), [0, 10, 20]);
    assert_eq!(keys("-ss 0.4 -force_key_frames 0.2"), [0, 5]);
}

#[test]
fn an_option_for_pictures_is_enough_to_have_them_converted() {
    let folder = Folder::new("wants");
    let (_, message) = folder.make("-i in.mp4 -vf scale=176:-2 small.mp4");
    assert!(message.contains("the pictures become h264"), "{message}");
    let small = folder.video("small.mp4");
    assert!(matches!(small.kind, TrackKind::Video { width: 176, height: 144, .. }));
    folder.make("-i in.mp4 -crf 40 rough.mp4");
    assert!(folder.read("rough.mp4").len() < VIDEO.len());
    folder.make("-i in.mp4 -r 10 slow.mp4");
    assert_eq!((folder.video("slow.mp4").codec, folder.video("slow.mp4").count), (Codec::H264, 10));
    // Nobody can have both.
    let run = folder.run("-i in.mp4 -c:v copy -vf hflip no.mp4");
    assert_eq!(run.status.code(), Some(2));
}

#[test]
fn copied_pictures_can_say_another_shape() {
    let folder = Folder::new("shape");
    for (options, codec) in [("-c copy", Codec::H264), ("-c:v h264 -t 0.2", Codec::H264)] {
        folder.make(&format!("-y -i in.mp4 {options} -aspect 16:9 out.mp4"));
        let video = folder.video("out.mp4");
        let TrackKind::Video { width, height, display } = video.kind else { panic!() };
        assert_eq!(display.pixel_aspect.picture_shape(width, height), (16, 9), "{options}");
        assert_eq!(video.codec, codec);
    }
}

#[test]
fn converted_pictures_say_the_colours_that_were_given() {
    let folder = Folder::new("colours");
    let options = "-color_primaries bt709 -color_trc bt709 -colorspace bt709";
    folder.make(&format!("-i in.mp4 -c:v h264 -t 0.2 {options} out.mp4"));
    let TrackKind::Video { display, .. } = folder.video("out.mp4").kind else { panic!() };
    let colour = display.colour;
    assert_eq!((colour.primaries, colour.transfer, colour.matrix), (1, 1, 1));
}

#[test]
fn a_turned_input_can_stay_as_it_is_stored() {
    let folder = Folder::new("turned");
    std::fs::write(folder.0.join("phone.mp4"), {
        // The matrix of the track for a quarter turn.
        let mut file = VIDEO.to_vec();
        let at = file.windows(4).position(|bytes| bytes == b"tkhd").unwrap() + 4 + 40;
        for (n, value) in [0i32, 0x10000, 0, -0x10000, 0, 0].into_iter().enumerate() {
            file[at + 4 * n..][..4].copy_from_slice(&value.to_be_bytes());
        }
        file
    })
    .unwrap();
    for (option, size) in [("", (288, 352)), ("-noautorotate ", (352, 288))] {
        folder.make(&format!("-y {option}-i phone.mp4 -an -c:v h264 -t 0.2 out.mp4"));
        let TrackKind::Video { width, height, display } = folder.video("out.mp4").kind else {
            panic!()
        };
        assert_eq!(((width, height), display.rotation), (size, Rotation::None), "{option}");
    }
}

#[test]
fn the_end_can_be_what_counts() {
    let folder = Folder::new("ends");
    folder.make("-sseof -0.5 -i in.mp4 -an -c:v h264 last.mp4");
    let count = folder.video("last.mp4").count;
    assert!((12..=13).contains(&count), "{count}");
    folder.make("-i in.mp4 -c copy -fs 20k part.mp4");
    let part = folder.read("part.mp4").len();
    assert!((20_000..40_000).contains(&part) && part < VIDEO.len(), "{part}");
}

#[test]
fn every_segment_is_a_file_of_its_own() {
    let folder = Folder::new("parts");
    folder.make(
        "-i in.mp4 -c:v h264 -c:a copy -g 5 -sc_threshold 0 -f segment -segment_time 0.2 \
         -segment_list list.csv -reset_timestamps 1 part%02d.mp4",
    );
    let list = String::from_utf8(folder.read("list.csv")).unwrap();
    assert_eq!(list.lines().count(), 5, "{list}");
    for number in 0..5 {
        let part = folder.video(&format!("part{number:02}.mp4"));
        assert_eq!((part.keys, part.count), (vec![0], 5), "part {number}");
    }
    // Played one after the other they are the whole thing again.
    folder.make("-i concat:part00.mp4|part01.mp4|part02.mp4|part03.mp4|part04.mp4 -c copy whole.mp4");
    assert_eq!(folder.video("whole.mp4").count, 25);
}

#[test]
fn a_playlist_has_segments_of_the_names_it_was_told() {
    let folder = Folder::new("names");
    std::fs::create_dir(folder.0.join("s")).unwrap();
    folder.make(
        "-i in.mp4 -c copy -start_number 7 -hls_list_size 0 -hls_flags independent_segments \
         -hls_segment_filename s/%03d.ts list.m3u8",
    );
    let list = String::from_utf8(folder.read("list.m3u8")).unwrap();
    assert!(list.contains("#EXT-X-MEDIA-SEQUENCE:7\n"), "{list}");
    assert!(list.contains("\ns/007.ts\n"), "{list}");
    assert!(!folder.read("s/007.ts").is_empty());
    folder.make("-y -i in.mp4 -c copy -hls_base_url http://a/b/ -hls_segment_filename s/%d.ts l.m3u8");
    let list = String::from_utf8(folder.read("l.m3u8")).unwrap();
    assert!(list.contains("\nhttp://a/b/0.ts\n"), "{list}");
}

#[test]
fn checksums_stand_for_a_file() {
    let folder = Folder::new("sums");
    // A copy that nothing is lost in has the same pictures and samples.
    folder.make("-i in.mp4 -c copy copy.mkv");
    let of = |file: &str, format: &str| folder.make(&format!("-i {file} -an -f {format} -")).0;
    assert_eq!(of("in.mp4", "md5"), of("copy.mkv", "md5"));
    let frames = of("in.mp4", "framemd5");
    assert!(frames.contains("#tb 0: 1/25\n") && frames.contains("#codec_id 0: rawvideo\n"));
    let lines: Vec<&str> = frames.lines().filter(|line| !line.starts_with('#')).collect();
    assert_eq!(lines.len(), 25);
    assert!(lines[24].starts_with("0,         24,         24,        1,   152064, "), "{}", lines[24]);
    // One of each kind, and one for each stream.
    let hash = |args: &str| folder.make(&format!("-i in.mp4 -c copy {args} -")).0;
    assert!(hash("-f hash").starts_with("SHA256=") && hash("-f crc").starts_with("CRC=0x"));
    let of_each = hash("-f streamhash -hash sha160");
    let lines: Vec<&str> = of_each.lines().map(|line| line.split('=').next().unwrap()).collect();
    assert_eq!(lines, ["0,v,SHA160", "1,a,SHA160"]);
    assert!(hash("-f framehash -hash crc32").contains("#hash: CRC32\n"));
    assert_eq!(folder.run("-i in.mp4 -f hash -hash sha3 -").status.code(), Some(2));
}

#[test]
fn programs_can_ask_how_far_it_is() {
    let folder = Folder::new("asks");
    let (report, message) = folder.make("-i in.mp4 -c copy -progress pipe:1 -stats out.mkv");
    let last = |key: &str| {
        let line = report.lines().rev().find_map(|line| line.strip_prefix(key));
        line.unwrap_or_else(|| panic!("no {key} in {report}")).to_string()
    };
    assert_eq!((last("frame="), last("progress=")), ("25".into(), "end".into()));
    let micros: u64 = last("out_time_us=").parse().unwrap();
    assert!((900_000..1_100_000).contains(&micros), "{micros}");
    assert!(message.contains("frame=   25 ") && message.contains(" time=00:00:0"), "{message}");
    let (_, message) = folder.make("-y -i in.mp4 -c copy -nostats out.mkv");
    assert!(!message.contains("frame="), "{message}");
}

#[test]
fn an_input_is_read_as_fast_as_it_plays_if_asked_to() {
    let folder = Folder::new("paced");
    let start = std::time::Instant::now();
    folder.make("-re -t 0.6 -i in.mp4 -c copy out.mkv");
    assert!(start.elapsed() >= Duration::from_millis(450));
}

#[test]
fn pictures_can_be_all_that_have_such_a_name() {
    let folder = Folder::new("globbed");
    folder.make("-i in.mp4 -frames:v 5 -vf scale=32:32 shot%d.png");
    std::fs::rename(folder.0.join("shot3.png"), folder.0.join("shot-c.png")).unwrap();
    folder.make("-framerate 5 -pattern_type glob -i shot*.png -c:v h264 out.mp4");
    assert_eq!(folder.video("out.mp4").count, 5);
    let run = folder.run("-pattern_type glob -i none*.png -c:v h264 no.mp4");
    assert_eq!(run.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&run.stderr).contains("no file goes with"));
}

#[test]
fn speakers_can_be_asked_for_by_name() {
    let folder = Folder::new("speakers");
    folder.make("-i in.mp4 -vn -channel_layout mono -c:a pcm_s16le one.wav");
    folder.make("-i in.mp4 -vn -ac 1 -c:a pcm_s16le same.wav");
    let read = |name: &str| std::fs::read(folder.0.join(name)).unwrap();
    assert!(read("one.wav") == read("same.wav"));
    let run = folder.run("-i in.mp4 -vn -channel_layout hexagonal no.wav");
    assert_eq!(run.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&run.stderr).contains("hexagonal"));
}

#[test]
fn an_input_can_be_made_up() {
    let folder = Folder::new("made");
    folder.make("-f lavfi -i testsrc=d=2:s=64x48 -f lavfi -i sine -shortest -c:v h264 out.mp4");
    assert_eq!(folder.video("out.mp4").count, 50);
    // Silence for a film without sound.
    folder.make("-i in.mp4 -f lavfi -i anullsrc=r=48000 -map 0:v -map 1:a -c:v copy -shortest s.mp4");
    assert_eq!(folder.video("s.mp4").count, 25);
    folder.make("-f lavfi -i color=red -frames:v 7 -c:v h264 seven.mp4");
    assert_eq!(folder.video("seven.mp4").count, 7);
    folder.make("-f lavfi -t 0.5 -i anullsrc -f s16le half.raw");
    assert_eq!(std::fs::read(folder.0.join("half.raw")).unwrap().len(), 22_050 * 4);
    for args in ["-f lavfi -i color=red no.mp4", "-r 5 -f lavfi -i color=d=1 no.mp4"] {
        let run = folder.run(args);
        assert_eq!(run.status.code(), Some(2), "{args}");
        assert!(!folder.0.join("no.mp4").exists());
    }
}

#[test]
fn sound_alone_needs_no_picture_codec() {
    let folder = Folder::new("alone");
    folder.make("-i in.mp4 -vn -c:a pcm_s16le a.wav");
    let (_, message) = folder.make("-i a.wav -c:v h264 -c:a aac out.mp4");
    assert!(message.contains("no pictures"), "{message}");
    let (lines, _) = folder.make("-v quiet -i a.wav -f md5 -");
    assert!(lines.starts_with("MD5="), "{lines}");
    folder.make("-i a.wav -f null -");
}

#[test]
fn an_input_can_be_turned_and_read_by_its_key_pictures_alone() {
    let folder = Folder::new("changed");
    let turn = |video: Video| match video.kind {
        TrackKind::Video { width, height, display } => (width, height, display.rotation),
        kind => panic!("{kind:?}"),
    };
    // Against the clock, as in ffmpeg.
    folder.make("-y -display_rotation 90 -i in.mp4 -an -c copy turned.mp4");
    assert_eq!(turn(folder.video("turned.mp4")), (352, 288, Rotation::Clockwise270));
    folder.make("-y -display_rotation 0 -i turned.mp4 -c copy back.mp4");
    assert_eq!(turn(folder.video("back.mp4")), (352, 288, Rotation::None));
    folder.make("-y -display_hflip -display_vflip -i in.mp4 -an -c copy half.mp4");
    assert_eq!(turn(folder.video("half.mp4")), (352, 288, Rotation::Half));
    folder.make("-y -display_rotation 270 -i in.mp4 -an -c:v h264 -frames:v 2 drawn.mp4");
    assert_eq!(turn(folder.video("drawn.mp4")), (288, 352, Rotation::None));

    folder.make("-y -i in.mp4 -an -c:v h264 -preset veryfast -g 10 -keyint_min 10 keys.mp4");
    folder.make("-y -skip_frame nokey -i keys.mp4 -vsync passthrough k%d.png");
    assert!(folder.0.join("k3.png").exists() && !folder.0.join("k4.png").exists());
    // Copies are not decoded.
    folder.make("-y -skip_frame nokey -i keys.mp4 -c copy all.mp4");
    assert_eq!(folder.video("all.mp4").count, 25);

    for (args, reason) in [
        ("-display_rotation 45 -i in.mp4 o.mp4", "only quarter turns"),
        ("-display_hflip -i in.mp4 o.mp4", "hflip"),
        ("-i in.mp4 -display_rotation 90 o.mp4", "before the -i"),
        ("-skip_frame noref -i in.mp4 o.mp4", "nokey"),
    ] {
        let run = folder.run(args);
        let says = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.code() == Some(2) && says.contains(reason), "{args}: {says}");
    }
}

#[test]
fn an_mp4_says_what_kind_it_is() {
    let folder = Folder::new("brands");
    let brand = |args: &str, name: &str| {
        let args = format!("-y -i in.mp4 -c copy {args} {name}").replace("  ", " ");
        folder.make(&args);
        let file = folder.read(name);
        assert!(Mp4Demuxer::new(&file).is_ok(), "{name}");
        assert_eq!(&file[4..8], b"ftyp");
        let length = u32::from_be_bytes(file[..4].try_into().unwrap()) as usize;
        let major = file[8..12].to_vec();
        assert!(file[16..length].chunks(4).any(|other| other == major), "{name}");
        String::from_utf8(major).unwrap()
    };
    assert_eq!(brand("", "a.mp4"), "isom");
    assert_eq!(brand("-vn", "a.m4a"), "M4A ");
    assert_eq!(brand("-vn -movflags faststart", "a.m4b"), "M4B ");
    assert_eq!(brand("", "a.m4v"), "M4V ");
    assert_eq!(brand("-f ipod", "b.mp4"), "M4V ");
    assert_eq!(brand("", "a.3gp"), "3gp6");
    assert_eq!(brand("-brand mp42", "c.mp4"), "mp42");
    assert_eq!(brand("-brand ab -movflags frag_keyframe", "d.mp4"), "ab  ");
    assert_eq!(folder.run("-i in.mp4 -brand abcde o.mp4").status.code(), Some(2));
}

#[test]
fn a_picture_can_be_written_again_and_again() {
    let folder = Folder::new("update");
    folder.make("-y -i in.mp4 -frames:v 3 -update 1 last.png");
    folder.make("-y -i in.mp4 -frames:v 3 a%d.png");
    assert!(folder.read("last.png") == folder.read("a3.png"));
    assert!(folder.read("last.png") != folder.read("a1.png"));
    assert_eq!(folder.run("-y -i in.mp4 -frames:v 3 b.png").status.code(), Some(1));
}
