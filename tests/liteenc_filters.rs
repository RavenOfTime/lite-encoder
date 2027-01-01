//! `liteenc` with `-vf` and `-s`: what the pictures look like, when they come,
//! and what the output says about their shape. And with `-af`.
//!
//! The fixtures are described in `tests/fixtures/README.md`. The filters
//! themselves are checked next to their code.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lite_encoder::codec::gif::GifReader;
use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h264::avcc;
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Decoder, Frame, Packet, Track, TrackKind};

/// 25 pictures of 352x288 at 25 a second, and AAC.
const H265: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");

const MS: fn(u64) -> Duration = Duration::from_millis;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("liteenc-filters-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("in"), H265).unwrap();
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

    /// The first line of a .y4m file made with these options, and its
    /// pictures.
    fn raw(&self, args: &str) -> (String, Vec<Vec<u8>>) {
        let file = self.make(&format!("-i in -an -c:v rawvideo {args} out.y4m"));
        let end = file.iter().position(|&byte| byte == b'\n').unwrap();
        let head = String::from_utf8(file[..end].to_vec()).unwrap();
        let side = |name| {
            let field = head.split(' ').find_map(|field| field.strip_prefix(name)).unwrap();
            field.parse::<usize>().unwrap()
        };
        let (width, height) = (side("W"), side("H"));
        let luma = width * height;
        let size = luma + 2 * width.div_ceil(2) * height.div_ceil(2);
        let pictures = file[end + 1..].chunks(size + "FRAME\n".len());
        (head, pictures.map(|picture| picture["FRAME\n".len()..].to_vec()).collect())
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The tracks of an MP4 file with their packets.
fn streams(file: &[u8]) -> Vec<(Track, Vec<Packet>)> {
    let mut demuxer = Mp4Demuxer::new(file).unwrap();
    let mut streams: Vec<_> =
        demuxer.tracks().iter().map(|track| (track.clone(), Vec::new())).collect();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        streams.iter_mut().find(|(track, _)| track.id == packet.track).unwrap().1.push(packet);
    }
    streams
}

/// The times of pictures in the order they are shown.
fn times(packets: &[Packet]) -> Vec<Duration> {
    let mut times: Vec<Duration> = packets.iter().map(|packet| packet.pts).collect();
    times.sort();
    times
}

fn decoded((track, packets): &(Track, Vec<Packet>)) -> Vec<Frame> {
    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for packet in packets {
        let mut unit = avcc::annexb_parameter_sets(&track.extra_data).unwrap();
        unit.extend(avcc::access_unit_to_annexb(&packet.data, 4).unwrap());
        frames.extend(decoder.decode_access_unit(&unit, packet.pts).unwrap());
    }
    frames.extend(decoder.flush().unwrap());
    frames
}

#[test]
fn the_filters_work_in_their_order() {
    let folder = Folder::new("order");
    let (head, all) = folder.raw("");
    assert!(head.contains("W352 H288 F25:1"), "{head}");
    let (head, part) = folder.raw("-vf crop=100:50:20:10,vflip,transpose=cclock_flip");
    assert!(head.contains("W50 H100 F25:1"), "{head}");
    assert_eq!(part.len(), 25);
    for (whole, part) in all.iter().zip(&part) {
        for y in 0..100 {
            for x in 0..50 {
                // Before the turn that is at `y` across, and from the bottom.
                assert_eq!(part[y * 50 + x], whole[(10 + 49 - x) * 352 + 20 + y]);
            }
        }
    }
    // The last `-vf` counts, and `-s` comes behind it and keeps the shape.
    let (head, _) = folder.raw("-s 40x30 -vf hflip -filter:v scale=60:20,setsar=2");
    assert!(head.contains("W40 H30") && head.contains("A9:2"), "{head}");
}

#[test]
fn an_encoded_file_says_what_the_filters_made() {
    let folder = Folder::new("encoded");
    let file = folder.make("-i in -vf scale=160:100,fps=50 -c:v h264 -crf 10 -c:a aac out.mp4");
    let made = streams(&file);
    let (track, packets) = &made[0];
    let TrackKind::Video { width, height, display } = track.kind else { panic!("no pictures") };
    assert_eq!((track.codec, width, height), (Codec::H264, 160, 100));
    // 352x288 in 160x100: 352 * 100 to 288 * 160.
    let shape = |shape: lite_encoder::media::PixelAspect| (shape.width(), shape.height());
    assert_eq!(shape(display.pixel_aspect), (55, 72));
    let sets = avcc::annexb_parameter_sets(&track.extra_data).unwrap();
    assert_eq!(annexb::sps_pixel_aspect(&sets).map(shape), Some((55, 72)));
    assert_eq!(annexb::sps_frame_rate(&sets), Some(50));
    let times = times(packets);
    assert_eq!(times.len(), 50);
    for (n, time) in times.iter().enumerate() {
        let expected = times[0] + MS(20 * n as u64);
        assert!(time.abs_diff(expected) < MS(1), "{n}: {time:?}");
    }
    // Every picture is there twice, and they are those without an encoder.
    let (_, raw) = folder.raw("-vf scale=160:100");
    for (n, frame) in decoded(&made[0]).iter().enumerate() {
        let off: u64 = frame.planes[0]
            .iter()
            .zip(&raw[n / 2])
            .map(|(&a, &b)| u64::from(a.abs_diff(b)))
            .sum();
        assert!(off < 2 * 160 * 100, "picture {n}: {off}");
    }
}

/// The steps of a constant rate count from where the output starts, so that the
/// pictures stay with the sound.
#[test]
fn a_rate_starts_with_the_output() {
    let folder = Folder::new("rate");
    let (_, all) = folder.raw("");
    let at = |numbers: &[usize]| numbers.iter().map(|&n| all[n].clone()).collect::<Vec<_>>();
    // As ffmpeg does: 0.1 s apart, the last picture that is not later.
    let (head, made) = folder.raw("-vf fps=10");
    assert!(head.contains("F10:1"), "{head}");
    assert!(made == at(&[1, 3, 6, 8, 11, 13, 16, 18, 21, 23]));
    // 0.52 s is picture 13. The rate counts from there.
    let (_, made) = folder.raw("-ss 0.52 -vf fps=10");
    assert!(made == at(&[14, 16, 19, 21, 24]));
    // The sound starts a packet earlier than the pictures, and an encoder's
    // delay is put in front. Neither moves a picture.
    let plain = folder.make("-ss 0.2 -i in -c:v h264 -c:a aac out.mp4");
    let paced = folder.make("-ss 0.2 -i in -vf fps=25 -c:v h264 -c:a aac out.mp4");
    let (plain, paced) = (streams(&plain), streams(&paced));
    assert_eq!(plain[0].1.len(), 20);
    assert_eq!(times(&plain[0].1), times(&paced[0].1));
    assert_eq!(times(&plain[1].1), times(&paced[1].1));
}

#[test]
fn picture_files_are_filtered_too() {
    let folder = Folder::new("files");
    // A copy is not what anyone means there.
    folder.make("-i in -an -vf scale=88:-2,fps=5 out.gif");
    let file = std::fs::read(folder.0.join("out.gif")).unwrap();
    let mut reader = GifReader::new(&file).unwrap();
    assert_eq!((reader.width(), reader.height()), (88, 72));
    let mut starts = Vec::new();
    while let Some(frame) = reader.next_frame().unwrap() {
        starts.push(frame.start);
    }
    assert_eq!(starts, [0, 200, 400, 600, 800].map(MS));
    let (code, message) = folder.run("-i in -s 64x64 -vf fps=5 -frames:v 3 %d.png");
    assert_eq!(code, 0, "{message}");
    let exists = |name: &str| folder.0.join(name).exists();
    assert!(exists("3.png") && !exists("4.png"));
    // And picture files going in. One picture is there for a 25th of a second.
    folder.make("-i 1.png -vf pad=100:100:-1:-1:white,fps=50 -c:v h264 out.mp4");
    let made = streams(&std::fs::read(folder.0.join("out.mp4")).unwrap());
    let TrackKind::Video { width, height, .. } = made[0].0.kind else { panic!("no pictures") };
    assert_eq!((width, height, made[0].1.len()), (100, 100, 2));
    let frame = &decoded(&made[0])[0];
    assert!(frame.planes[0][0] > 225, "{}", frame.planes[0][0]);
    // The number counts what the filter gives, not the files.
    folder.make("-i 1.png -vf fps=100 -frames:v 3 -c:v h264 out.mp4");
    let made = streams(&std::fs::read(folder.0.join("out.mp4")).unwrap());
    assert_eq!(made[0].1.len(), 3);
}

/// A WAV file with samples of 16 bits.
fn wav(channels: u16, samples: &[i16]) -> Vec<u8> {
    let data: Vec<u8> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();
    let block = channels * 2;
    let mut file = b"RIFF".to_vec();
    file.extend((36 + data.len() as u32).to_le_bytes());
    file.extend(b"WAVEfmt \x10\0\0\0\x01\0");
    file.extend(channels.to_le_bytes());
    file.extend(48_000_u32.to_le_bytes());
    file.extend((48_000 * u32::from(block)).to_le_bytes());
    file.extend(block.to_le_bytes());
    file.extend(b"\x10\0data");
    file.extend((data.len() as u32).to_le_bytes());
    file.extend(data);
    file
}

#[test]
fn sound_is_filtered() {
    let folder = Folder::new("sound");
    let left: Vec<i16> = (0..4800).map(|n| (n % 200 - 100) * 100).collect();
    let stereo: Vec<i16> = left.iter().flat_map(|&sample| [sample, -sample / 4]).collect();
    std::fs::write(folder.0.join("in.wav"), wav(2, &stereo)).unwrap();
    let samples = |args: &str| -> (u16, Vec<i16>) {
        let file = folder.make(&format!("-i in.wav {args} out.wav"));
        let chunk = |name| file.windows(4).position(|n| n == name).unwrap() + 8;
        let (format, data) = (chunk(b"fmt "), chunk(b"data"));
        let sample = |pair: &[u8]| i16::from_le_bytes([pair[0], pair[1]]);
        (u16::from_le_bytes([file[format + 2], file[format + 3]]), file[data..].chunks(2).map(sample).collect())
    };
    assert!(samples("-af volume=1 -c:a pcm_s16le") == (2, stereo.clone()));
    let half: Vec<i16> = stereo.iter().map(|sample| sample / 2).collect();
    let (channels, made) = samples("-af volume=0.5");
    assert_eq!(channels, 2);
    assert!(made.iter().zip(&half).all(|(a, b)| a.abs_diff(*b) <= 1) && made.len() == half.len());
    let swapped: Vec<i16> = stereo.chunks(2).flat_map(|pair| [pair[1], pair[0]]).collect();
    let swapped_again = swapped.clone();
    assert!(samples("-af pan=stereo|c0=c1|c1=c0") == (2, swapped));
    // A channel that the input lacks is silent, and it says so.
    let left_only: Vec<i16> = left.iter().flat_map(|&sample| [sample, 0]).collect();
    assert!(samples("-af pan=stereo|c0=c0|c1=LFE") == (2, left_only));
    let (code, message) = folder.run("-i in.wav -y -af pan=stereo|c0=c0|c1=LFE out.wav");
    assert!(code == 0 && message.contains("no channel LFE in stereo"), "{message}");
    // To one channel with `pan`, and then to two with `-ac`.
    let both: Vec<i16> = left.iter().flat_map(|&sample| [sample, sample]).collect();
    let (channels, made) = samples("-af pan=mono|c0=c0 -ac 2");
    assert_eq!((channels, made.len()), (2, both.len()));
    assert!(made.chunks(2).all(|pair| pair[0] == pair[1]));
    assert_eq!(samples("-af aresample=24000").1.len(), stereo.len() / 2);
    // Those that are not simple go through a graph, in their order.
    let backwards: Vec<i16> = stereo.chunks(2).rev().flatten().copied().collect();
    assert!(samples("-af areverse").1 == backwards);
    assert!(samples("-af anull,pan=stereo|c0=c1|c1=c0,areverse,areverse").1 == swapped_again);
    // Of 0.1 s in all.
    let made = samples("-af atrim=0.025:0.05,asetpts=PTS-STARTPTS").1;
    assert!(made == stereo[2400..4800]);
    assert_eq!(samples("-af adelay=25:all=1").1.len(), stereo.len() + 2400);
    assert_eq!(samples("-af atempo=2,volume=0.5").1.len(), stereo.len() / 2);
    assert_eq!(samples("-af atempo=2 -t 0.02").1.len(), 1920);
    // `-ar` comes last.
    assert_eq!(samples("-af aresample=24000 -ar 48000").1.len(), stereo.len());
    for (args, reason) in [
        ("-i in.wav -af volume=2 -c:a copy no.wav", "`-af` changes the sound"),
        ("-i in.wav -af echo no.wav", "there is no sound filter `echo`"),
        ("-i in.wav -af atempo=0.1 no.wav", "not a number from 0.5 to 100"),
        ("-i in.wav -af volume=2,lowpass=wide no.wav", "`wide` is not known"),
        ("-i in.wav -af areverse -c:a copy no.wav", "`-af` changes the sound"),
        ("-i in.wav -af pan=mono|c1=c0 no.wav", "no channel c1 in mono"),
        ("-af volume=2 -i in.wav no.wav", "`-af` goes after -i"),
    ] {
        let (code, message) = folder.run(args);
        assert_eq!(code, 2, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
    }
}

#[test]
fn filters_that_nothing_goes_through_are_refused() {
    let folder = Folder::new("refused");
    for (args, reason) in [
        ("-i in -c:v copy -vf hflip out.mp4", "`copy` leaves"),
        ("-i in -c copy -s 20x20 out.mp4", "name a codec with -c:v"),
        ("-vf hflip -i in -c:v h264 out.mp4", "`-vf` goes after -i"),
        ("-s 20x20 -i in -c:v h264 out.mp4", "for the output it goes after -i"),
        ("-i in -c:v h264 -vf blur out.mp4", "`-vf`: there is no filter `blur`"),
        ("-i in -c:v h264 -s 20 out.mp4", "`-s`: `20` is not a size"),
        ("-i in -c:v h264 -vf crop=400:20 out.mp4", "400x20 is not a part of 352x288"),
    ] {
        let (code, message) = folder.run(args);
        assert_eq!(code, 2, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
        assert!(!folder.0.join("out.mp4").exists(), "{args}");
    }
    // What is left out needs no filters, but scripts give them all the same.
    for (args, reason) in [
        ("-i in -an -af volume=2 -c:v copy out.mp4", "`-af` changes nothing: `-an` leaves out"),
        ("-i in -vn -vf hflip out.mp4", "`-vf` changes nothing: `-vn` leaves out"),
        ("-i in -vf hflip out.wav", "`-vf` changes nothing: a wav file only holds sound"),
    ] {
        let (code, message) = folder.run(&format!("-y {args}"));
        assert_eq!(code, 0, "{args}: {message}");
        assert!(message.contains(reason), "{args}: {message}");
    }
}
