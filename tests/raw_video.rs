//! `liteenc -c:v rawvideo`: decoded H.264 and H.265 pictures in a `.y4m`
//! file, checked picture by picture against ffmpeg's decode.
//!
//! Fixtures are documented in `tests/fixtures/README.md`. Expected CRCs are
//! ffmpeg 8.1's CRC-32 over each cropped picture, Y rows then Cb then Cr.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use lite_encoder::codec::h265::frontend::{AnyFrame, Frontend};
use lite_encoder::codec::h265::{annexb, hvcc};
use lite_encoder::demux::{AnnexBDemuxer, Demuxer, MkvDemuxer};
use lite_encoder::media::{
    Carried, Codec, Display, Packet, PixelAspect, Rotation, Track, TrackId, TrackKind,
};
use lite_encoder::mux::MkvMuxer;

const H264_BFRAMES: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
const H264_30: &[u8] = include_bytes!("fixtures/x264-352x288-p4x4-cabac.h264");
const H264_BARE: &[u8] = include_bytes!("fixtures/openh264-256x128-cabac-2slice.h264");
const HEVC_MP4: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const HEVC_TS: &[u8] = include_bytes!("fixtures/x265-hevc-352x288.ts");
const HEVC_PB: &[u8] = include_bytes!("fixtures/x265-hevc-pb-176x144.hevc");
const HEVC_WEIGHTED: &[u8] = include_bytes!("fixtures/x265-hevc-weighted-176x144.hevc");
const HEVC_CRA: &[u8] = include_bytes!("fixtures/x265-hevc-cra-rasl-176x144.hevc");
const HEVC_CROP: &[u8] = include_bytes!("fixtures/x265-hevc-pb-crop-170x138.hevc");
const HEVC_2997: &[u8] = include_bytes!("fixtures/x265-hevc-2997-64x64.hevc");
const HEVC_MAIN10: &[u8] = include_bytes!("fixtures/x265-hevc-main10-sar16x11.mkv");

const H264_BFRAMES_CRCS: [u32; 16] = [
    0x58bd_775e, 0xa2fb_4033, 0x9c8f_4dda, 0x69da_99d7, 0x1927_252b, 0xcb35_466d, 0x0c6a_a330,
    0x9d76_3b55, 0x0060_715f, 0xbbb3_7587, 0xb6ba_6918, 0xdbaf_8ed9, 0x02d0_62c0, 0x866f_73ac,
    0xe033_d024, 0xaca3_7427,
];
/// The same 25 pictures in the MP4 and the TS file.
const HEVC_352_CRCS: [u32; 25] = [
    0xc5d7_88ed, 0x0c03_87bf, 0xe112_75b0, 0xacea_7215, 0x263c_623a, 0x3026_da37, 0x1359_009e,
    0x81a0_6143, 0x193a_34a8, 0x06e3_4002, 0x7b55_cc1f, 0x2c36_5592, 0xd4e6_041f, 0x0f1a_7a49,
    0xee20_a973, 0xdf44_236e, 0xd27c_5a43, 0x11b8_b3d9, 0x729b_09a3, 0xce2b_5924, 0x4f59_d8cd,
    0xf241_1b2d, 0x08e1_3fa6, 0x5f5c_fe00, 0x9889_6abd,
];
const HEVC_PB_CRCS: [u32; 12] = [
    0x389d_553f, 0x4a19_1a1c, 0x7332_d8b7, 0xcb8c_4713, 0x0b86_1844, 0xa2ac_ac05, 0x7fca_994b,
    0x39f2_805e, 0xe101_f964, 0xd1c8_9352, 0x3162_6f95, 0x0e23_3ae6,
];
const HEVC_WEIGHTED_CRCS: [u32; 12] = [
    0xc451_9db4, 0x19b7_a9d1, 0x2b27_250b, 0xc0bf_60d6, 0x57c7_e0cb, 0xe54a_2369, 0x6ea6_665d,
    0x0d58_ca18, 0x4b92_1253, 0xf390_14c7, 0x6e0c_62dd, 0x3cf1_be71,
];
const HEVC_CRA_CRCS: [u32; 4] = [0x98de_f0fa, 0x2e57_46aa, 0x26f7_e5de, 0x3c4e_a483];
const HEVC_CROP_CRCS: [u32; 10] = [
    0x0083_668f, 0x2650_7971, 0x5066_dcaf, 0x3782_df73, 0x7b32_b50b, 0x275a_a53f, 0xf7ac_49c4,
    0xbc61_dd64, 0x9b83_3ab9, 0x82d1_a635,
];

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: i32,
    stderr: String,
    output: Option<Vec<u8>>,
}

/// Runs `liteenc BEFORE -i in.EXTENSION AFTER OUTPUT` in a folder of its own.
fn liteenc(input: &[u8], extension: &str, before: &[&str], after: &[&str], output: &str) -> Run {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = TempDir(std::env::temp_dir().join(format!(
        "liteenc-raw-video-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("create temp dir");
    let input_path = dir.0.join(format!("in.{extension}"));
    let output_path = dir.0.join(output);
    std::fs::write(&input_path, input).expect("write input");
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .args(before)
        .arg("-i")
        .arg(&input_path)
        .args(after)
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    Run {
        code: run.status.code().expect("exit code"),
        stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
        output: std::fs::read(&output_path).ok(),
    }
}

/// The Y4M file made from `input` with `-an -c:v rawvideo`.
fn raw(input: &[u8], extension: &str) -> Y4m {
    let run = liteenc(input, extension, &[], &["-an", "-c:v", "rawvideo"], "out.y4m");
    assert_eq!(run.code, 0, "{}", run.stderr);
    Y4m::read(&run.output.expect("output file"))
}

/// A Y4M file taken apart.
struct Y4m {
    header: String,
    pictures: Vec<Vec<u8>>,
}

impl Y4m {
    fn read(file: &[u8]) -> Y4m {
        let end = file.iter().position(|&b| b == b'\n').expect("header line");
        let header = String::from_utf8(file[..end].to_vec()).expect("text header");
        let number = |name: char| -> usize {
            header
                .split(' ')
                .find_map(|field| field.strip_prefix(name))
                .and_then(|value| value.parse().ok())
                .expect("size in header")
        };
        let (width, height) = (number('W'), number('H'));
        let size = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
        let frames = &file[end + 1..];
        assert_eq!(frames.len() % (6 + size), 0, "whole pictures only");
        let pictures = frames
            .chunks(6 + size)
            .map(|chunk| {
                assert_eq!(&chunk[..6], b"FRAME\n");
                chunk[6..].to_vec()
            })
            .collect();
        Y4m { header, pictures }
    }

    fn crcs(&self) -> Vec<u32> {
        self.pictures.iter().map(|picture| crc(picture)).collect()
    }
}

fn crc(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |c, _| {
            if c & 1 == 1 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            }
        })
    })
}

fn assert_raw(input: &[u8], extension: &str, header: &str, crcs: &[u32]) {
    let y4m = raw(input, extension);
    assert_eq!(y4m.header, header);
    assert_eq!(y4m.crcs(), crcs, "{header}");
}

#[test]
fn h264_b_frames_match_ffmpeg_in_display_order() {
    assert_raw(
        H264_BFRAMES,
        "mp4",
        "YUV4MPEG2 W352 H288 F30:1 Ip A1:1 C420mpeg2",
        &H264_BFRAMES_CRCS,
    );
}

#[test]
fn h265_matches_ffmpeg_in_display_order_from_mp4_and_ts() {
    let header = "YUV4MPEG2 W352 H288 F25:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED";
    assert_raw(HEVC_MP4, "mp4", header, &HEVC_352_CRCS);
    assert_raw(HEVC_TS, "ts", header, &HEVC_352_CRCS);
}

#[test]
fn bare_h265_matches_ffmpeg_in_display_order() {
    let header = "YUV4MPEG2 W176 H144 F25:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED";
    assert_raw(HEVC_PB, "hevc", header, &HEVC_PB_CRCS);
    // Starts at a CRA. Its RASL picture has no reference to be decoded from.
    assert_raw(HEVC_CRA, "hevc", header, &HEVC_CRA_CRCS);
}

#[test]
fn a_cropped_picture_with_odd_chroma_planes_matches_ffmpeg() {
    // Chroma planes of 85x69.
    assert_raw(
        HEVC_CROP,
        "hevc",
        "YUV4MPEG2 W170 H138 F25:1 Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED",
        &HEVC_CROP_CRCS,
    );
}

/// Each sample is one of the two nearest to a quarter of the 10-bit one, and
/// which of them it is evens out over a picture.
#[test]
fn ten_bit_h265_is_written_with_8_bits() {
    let mut demux = MkvDemuxer::new(HEVC_MAIN10).expect("MKV fixture");
    let sets = hvcc::annexb_parameter_sets(&demux.tracks()[0].extra_data).expect("sets");
    let mut decoder = Frontend::new();
    let mut decoded = Vec::new();
    while let Some(packet) = demux.read_packet().expect("read packet") {
        let unit = hvcc::access_unit_to_annexb(&packet.data, 4).expect("sample");
        let unit = if packet.keyframe { [&sets[..], &unit].concat() } else { unit };
        decoded.extend(decoder.decode_any_depth(&unit, packet.pts).expect("a picture"));
    }
    decoded.extend(decoder.flush_any_depth().expect("the last pictures"));

    let written = raw(HEVC_MAIN10, "mkv");
    assert!(written.header.starts_with("YUV4MPEG2 W352 H288 F25:1 Ip A16:11 C420"), "{}", written.header);
    assert_eq!((written.pictures.len(), decoded.len()), (25, 25));
    for (picture, frame) in written.pictures.iter().zip(&decoded) {
        let AnyFrame::Deep(frame) = frame else { panic!("a picture of 8 bits") };
        let samples = frame.planes.concat();
        assert_eq!(picture.len(), samples.len());
        let mut sum = 0;
        for (&eight, &ten) in picture.iter().zip(&samples) {
            let error = i32::from(eight) * 4 - i32::from(ten);
            assert!((-3..=3).contains(&error), "{ten} became {eight}");
            sum += error;
        }
        let mean = f64::from(sum) / samples.len() as f64;
        assert!(mean.abs() < 0.05, "the picture is {mean} brighter");
    }
}

#[test]
fn an_unstated_shape_and_range_are_written_as_unknown() {
    assert_eq!(
        raw(H264_BARE, "h264").header,
        "YUV4MPEG2 W256 H128 F25:1 Ip A0:0 C420mpeg2"
    );
}

/// The packets of an H.265 Annex B stream, still Annex B, and its track.
fn annexb_packets(stream: &[u8]) -> (Track, Vec<Packet>) {
    let mut demuxer = AnnexBDemuxer::new(stream, 25).expect("Annex B stream");
    let track = demuxer.tracks()[0].clone();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().expect("read packet") {
        packets.push(packet);
    }
    (track, packets)
}

/// The same for a Matroska file: the track has a record, and the packets
/// lengths. `keep_sets` leaves parameter sets in the packets too.
fn record_packets(stream: &[u8], keep_sets: bool) -> (Track, Vec<Packet>) {
    let (mut track, mut packets) = annexb_packets(stream);
    track.extra_data = hvcc::parameter_set_record(&track.extra_data).expect("hvcC record");
    for packet in &mut packets {
        packet.data = hvcc::reframe_access_unit(&packet.data, !keep_sets).into();
    }
    (track, packets)
}

fn mkv(track: Track, packets: &[Packet]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut muxer = MkvMuxer::new(&mut out, vec![track]).expect("MKV muxer");
    for packet in packets {
        muxer.write_packet(packet).expect("write packet");
    }
    muxer.finalize().expect("finish MKV");
    out
}

fn later(packets: Vec<Packet>, by: Duration) -> impl Iterator<Item = Packet> {
    packets.into_iter().map(move |packet| Packet {
        pts: packet.pts + by,
        ..packet
    })
}

fn display_of(track: &mut Track) -> &mut Display {
    match &mut track.kind {
        TrackKind::Video { display, .. } => display,
        TrackKind::Audio { .. } => panic!("expected a video track"),
    }
}

#[test]
fn a_full_range_container_label_reaches_the_header() {
    let (mut track, packets) = record_packets(HEVC_PB, false);
    display_of(&mut track).colour.full_range = Some(true);
    let y4m = raw(&mkv(track, &packets), "mkv");
    assert_eq!(
        y4m.header,
        "YUV4MPEG2 W176 H144 F25:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL"
    );
    assert_eq!(y4m.crcs(), HEVC_PB_CRCS);
}

#[test]
fn a_turned_input_is_written_turned() {
    let (mut track, packets) = record_packets(HEVC_CROP, false);
    display_of(&mut track).rotation = Rotation::Clockwise90;
    display_of(&mut track).pixel_aspect = PixelAspect::new(4, 3).unwrap();
    let turned = raw(&mkv(track, &packets), "mkv");
    assert_eq!(
        turned.header,
        "YUV4MPEG2 W138 H170 F25:1 Ip A3:4 C420mpeg2 XCOLORRANGE=LIMITED"
    );

    // Row by row, a clockwise turn is each column read from the bottom up.
    let upright = raw(HEVC_CROP, "hevc");
    assert_eq!(turned.pictures.len(), upright.pictures.len());
    for (turned, upright) in turned.pictures.iter().zip(&upright.pictures) {
        let mut expected = Vec::new();
        let mut plane = &upright[..];
        for (width, height) in [(170, 138), (85, 69), (85, 69)] {
            for x in 0..width {
                for y in (0..height).rev() {
                    expected.push(plane[y * width + x]);
                }
            }
            plane = &plane[width * height..];
        }
        assert!(*turned == expected, "a picture is not turned");
    }
}

#[test]
fn the_frame_rate_is_the_inputs_own_unless_given() {
    let header_rate = |y4m: &Y4m| y4m.header.split(' ').nth(3).unwrap().to_string();
    // From the parameter sets of a stream without times.
    assert_eq!(header_rate(&raw(HEVC_2997, "hevc")), "F30000:1001");
    assert_eq!(header_rate(&raw(H264_30, "h264")), "F30:1");

    // From the times in the file, against the 25 the parameter sets state:
    // six copies of the clip, 72 pictures at 23.976 and 59.94.
    for (rate, units) in [(24_000, 1001), (60_000, 1001)] {
        let (track, packets) = record_packets(HEVC_PB, false);
        let mut all = Vec::new();
        for copy in 0..6 {
            all.extend(packets.iter().map(|packet| {
                let position = copy * 12 + packet.pts.as_millis() as u64 / 40;
                Packet {
                    pts: Duration::from_nanos(position * units * 1_000_000_000 / rate),
                    ..packet.clone()
                }
            }));
        }
        let y4m = raw(&mkv(track, &all), "mkv");
        assert_eq!(header_rate(&y4m), format!("F{rate}:{units}"));
        assert_eq!(y4m.pictures.len(), 72);
    }

    // Another rate for the output leaves pictures out.
    for (before, after, rate, count) in [
        (&["-r", "50"][..], &[][..], "F50:1", 10),
        (&[], &["-r", "10"], "F10:1", 3),
        (&["-r", "50"], &["-r", "10"], "F10:1", 2),
    ] {
        let after = [&["-an", "-c:v", "rawvideo"], after].concat();
        let run = liteenc(HEVC_2997, "hevc", before, &after, "out.y4m");
        assert_eq!(run.code, 0, "{}", run.stderr);
        let y4m = Y4m::read(&run.output.expect("output file"));
        assert_eq!(header_rate(&y4m), rate);
        assert_eq!(y4m.pictures.len(), count);
    }
}

/// There are no times in the output, so that the rate has to be even for the film to
/// last as long. ffmpeg does the same.
#[test]
fn an_uneven_input_gets_an_even_rate() {
    let (track, mut packets) = record_packets(HEVC_PB, false);
    for packet in &mut packets {
        // 40 ms apart for the first half, then 200 ms.
        let position = packet.pts.as_millis() as u64 / 40;
        packet.pts = Duration::from_millis(position * 40 + position.saturating_sub(6) * 160);
    }
    let file = mkv(track, &packets);
    let run = |how: &[&str]| {
        let run = liteenc(&file, "mkv", &[], &[&["-an", "-c:v", "rawvideo"], how].concat(), "out.y4m");
        assert_eq!(run.code, 0, "{}", run.stderr);
        Y4m::read(&run.output.expect("output file"))
    };
    assert_eq!(run(&["-fps_mode", "vfr"]).crcs(), HEVC_PB_CRCS);
    let filled = run(&[]);
    assert!(filled.header.contains(" F25:1"), "{}", filled.header);
    let crcs = filled.crcs();
    let times = |crc: &u32| crcs.iter().filter(|other| *other == crc).count();
    let counts: Vec<usize> = HEVC_PB_CRCS.iter().map(times).collect();
    // The last is shown for as long as the others are on average.
    assert_eq!(counts[..11], [1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5]);
    assert!((1..=5).contains(&counts[11]), "{counts:?}");
}

/// Two streams with different parameter sets under the same ids, joined into
/// one track the way an `hev1` file holds them: the record has the first
/// stream's sets, the second stream's are in its samples, and the third part
/// goes back to the record's.
#[test]
fn a_sample_with_parameter_sets_of_its_own_overrides_the_record_until_the_next_keyframe() {
    let (track, first) = record_packets(HEVC_PB, false);
    let (_, second) = record_packets(HEVC_WEIGHTED, true);
    let clip = Duration::from_millis(12 * 40);
    let mut packets = first.clone();
    packets.extend(later(second, clip));
    packets.extend(later(first, 2 * clip));
    let expected = [HEVC_PB_CRCS, HEVC_WEIGHTED_CRCS, HEVC_PB_CRCS].concat();
    assert_eq!(raw(&mkv(track, &packets), "mkv").crcs(), expected);
}

#[test]
fn every_h265_framing_a_matroska_file_can_hold_is_read() {
    // Two-byte lengths, as the record says.
    let (mut track, mut packets) = record_packets(HEVC_PB, false);
    assert_eq!(track.extra_data[21] & 3, 3);
    track.extra_data[21] = track.extra_data[21] & !3 | 1;
    for packet in &mut packets {
        let mut data = Vec::new();
        let mut rest = &packet.data[..];
        while let Some((length, after)) = rest.split_first_chunk::<4>() {
            let length = u32::from_be_bytes(*length) as usize;
            data.extend_from_slice(&u16::try_from(length).unwrap().to_be_bytes());
            data.extend_from_slice(&after[..length]);
            rest = &after[length..];
        }
        packet.data = data.into();
    }
    assert_eq!(raw(&mkv(track, &packets), "mkv").crcs(), HEVC_PB_CRCS, "two-byte lengths");

    // A record without parameter sets: they are all in the samples.
    let (mut track, packets) = record_packets(HEVC_PB, true);
    track.extra_data.truncate(23);
    track.extra_data[22] = 0;
    assert_eq!(raw(&mkv(track, &packets), "mkv").crcs(), HEVC_PB_CRCS, "empty record");

    // Start codes, with the parameter sets in the packets.
    let (track, packets) = annexb_packets(HEVC_PB);
    let sets = track.extra_data.clone();
    assert!(!hvcc::is_record(&sets));
    assert_eq!(raw(&mkv(track.clone(), &packets), "mkv").crcs(), HEVC_PB_CRCS, "start codes");

    // Start codes, with the parameter sets only in the track.
    let bare: Vec<Packet> = packets
        .iter()
        .map(|packet| {
            let mut data = Vec::new();
            for nal in annexb::nal_units(&packet.data) {
                if !matches!((nal[0] >> 1) & 0x3f, 32..=34) {
                    data.extend_from_slice(&[0, 0, 0, 1]);
                    data.extend_from_slice(nal);
                }
            }
            Packet {
                data: data.into(),
                ..packet.clone()
            }
        })
        .collect();
    assert!(bare[0].data.len() < packets[0].data.len());
    assert_eq!(raw(&mkv(track, &bare), "mkv").crcs(), HEVC_PB_CRCS, "sets in the track");
}

/// Expects exit code 3, `message`, and no output file.
fn assert_refused(input: &[u8], extension: &str, flags: &[&str], output: &str, message: &str) {
    let run = liteenc(input, extension, &[], flags, output);
    assert_eq!(run.code, 3, "{message}: {}", run.stderr);
    assert!(run.stderr.contains(message), "{message}: {}", run.stderr);
    assert!(run.output.is_none(), "{message}: an output file was left behind");
}

#[test]
fn what_y4m_cannot_hold_is_refused_before_the_output_exists() {
    let raw_flags = ["-an", "-c:v", "rawvideo"];
    for (maps, message) in [
        (&[][..], "taking stream 0:0; -map 0 takes all"),
        (&["-map", "0"], "format holds one video track"),
    ] {
        let flags = [maps, &raw_flags].concat();
        let run = liteenc(&two_track_mkv(), "mkv", &[], &flags, "out.y4m");
        assert!(run.stderr.contains(message), "{}", run.stderr);
    }
    assert_refused(
        HEVC_MP4,
        "mp4",
        &["-map", "0"],
        "out.y4m",
        "a file in y4m format only holds video, and `-map` chooses track 2",
    );
    assert_refused(
        HEVC_MP4,
        "mp4",
        &raw_flags,
        "out.mkv",
        "cannot write rawvideo into matroska; name the output .y4m or .yuv",
    );
    for codec in ["copy", "av1"] {
        assert_refused(
            HEVC_MP4,
            "mp4",
            &["-an", "-c:v", codec],
            "out.y4m",
            "a file in y4m format only holds raw video, which is -c:v rawvideo",
        );
    }
}

#[test]
fn what_cannot_be_read_is_refused_before_the_output_exists() {
    let raw_flags = ["-an", "-c:v", "rawvideo"];
    assert_refused(
        b"YUV4MPEG2 W2 H2 F25:1\nFRAME\n123456",
        "y4m",
        &["-c", "copy"],
        "out.mkv",
        "the input has raw pictures, which matroska doesn't hold; name a codec with -c:v",
    );
    assert_refused(
        &theora_mkv(),
        "mkv",
        &raw_flags,
        "out.y4m",
        "cannot decode theora: ",
    );
}

/// With several threads a picture comes some packets after its own, and has to
/// bring its time along. The Matroska file shows both.
#[test]
fn av1_and_vp9_decode_the_same_on_any_number_of_threads() {
    for (name, input) in [
        ("av1", &include_bytes!("fixtures/mp4-av1-opus.mp4")[..]),
        ("vp9", &include_bytes!("fixtures/mp4-vp9.mp4")[..]),
    ] {
        let convert = |threads: &str| {
            let after = ["-threads", threads, "-an", "-c:v", "h264", "-qp", "20"];
            let run = liteenc(input, "mp4", &[], &after, "out.mkv");
            assert_eq!(run.code, 0, "{name}: {}", run.stderr);
            run.output.expect("output file")
        };
        let one = convert("1");
        let mut packets = 0;
        let mut demuxer = MkvDemuxer::new(&one).expect("MKV output");
        while demuxer.read_packet().expect("read packet").is_some() {
            packets += 1;
        }
        assert!(packets > 8, "{name}: {packets} pictures");
        for threads in ["2", "7", "0"] {
            assert!(convert(threads) == one, "{name} on {threads} threads");
        }
    }
}

fn theora_mkv() -> Vec<u8> {
    let (mut track, packets) = annexb_packets(HEVC_PB);
    track.codec = Codec::Carried(Carried::Theora);
    track.extra_data = Vec::new();
    mkv(track, &packets)
}

fn two_track_mkv() -> Vec<u8> {
    let (track, _) = record_packets(HEVC_PB, false);
    let second = Track {
        id: TrackId(2),
        ..track.clone()
    };
    let mut out = Vec::new();
    MkvMuxer::new(&mut out, vec![track, second])
        .and_then(MkvMuxer::finalize)
        .expect("write MKV");
    out
}

#[test]
fn a_change_of_picture_size_stops_with_both_sizes() {
    let stream = [HEVC_PB, HEVC_CROP].concat();
    let run = liteenc(&stream, "hevc", &[], &["-c:v", "rawvideo"], "out.y4m");
    assert_eq!(run.code, 1, "{}", run.stderr);
    assert!(run.stderr.contains("from 176x144 to 170x138"), "{}", run.stderr);
}

#[test]
fn a_format_the_track_does_not_show_is_an_error_when_it_comes() {
    // A larger picture with 10 bits follows, whose size is what can't go on in the file.
    let mut main10 = MkvDemuxer::new(HEVC_MAIN10).expect("MKV fixture");
    let sets = hvcc::annexb_parameter_sets(&main10.tracks()[0].extra_data).expect("sets");
    let first = main10.read_packet().expect("read packet").expect("a packet");
    let mut stream = HEVC_PB.to_vec();
    stream.extend_from_slice(&sets);
    stream.extend_from_slice(&hvcc::access_unit_to_annexb(&first.data, 4).expect("sample"));
    let run = liteenc(&stream, "hevc", &[], &["-c:v", "rawvideo"], "out.y4m");
    assert_eq!(run.code, 1, "{}", run.stderr);
    assert!(run.stderr.contains("from 176x144 to 352x288"), "{}", run.stderr);
}

#[test]
fn dash_f_names_the_format() {
    let run = liteenc(
        HEVC_2997,
        "hevc",
        &[],
        &["-c:v", "rawvideo", "-f", "y4m"],
        "out.bin",
    );
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert_eq!(Y4m::read(&run.output.expect("output file")).pictures.len(), 10);

    let probe = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["probe", "-f", "y4m", "tests/fixtures/x265-hevc-2997-64x64.hevc"])
        .output()
        .expect("run liteenc probe");
    assert_eq!(probe.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&probe.stderr).contains("Y4M"));
}
