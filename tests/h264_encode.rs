//! Our own H.264 encoder, judged by decoders.
//!
//! Every clip is made here. The main question is always the same: does a
//! decoder show exactly the picture the encoder says it will? With
//! `--features reference-decoder` openh264 has to agree too.

use std::time::Duration;

use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::codec::h264_encode::{Effort, H264Encoder, H264Settings, Statistics};
use lite_encoder::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect};

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Normal, Effort::Slow];

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

/// Picture number `index` of a clip at 25 pictures a second, from a function
/// that gives the sample of a plane (0 to 2) at a column and row.
fn picture(
    (width, height): (u32, u32),
    index: usize,
    mut sample: impl FnMut(usize, i32, i32) -> u8,
) -> Frame {
    let mut plane = |plane: usize, width: u32, height: u32| -> Vec<u8> {
        let places = (0..height as i32).flat_map(|y| (0..width as i32).map(move |x| (x, y)));
        places.map(|(x, y)| sample(plane, x, y)).collect()
    };
    Frame {
        pts: Duration::from_millis(index as u64 * 40),
        width,
        height,
        planes: [
            plane(0, width, height),
            plane(1, width / 2, height / 2),
            plane(2, width / 2, height / 2),
        ],
        strides: [width as usize, width as usize / 2, width as usize / 2],
        concealed_macroblocks: 0,
    }
}

/// A clip that needs every tool: a gradient with diagonal stripes drifting by
/// fractions of a sample, boxes moving in different directions, a patch of
/// noise, and a new object that appears halfway.
fn busy_clip(size: (u32, u32), pictures: usize) -> Vec<Frame> {
    let mut random = Random(77);
    let noise: Vec<u8> = (0..4096).map(|_| (random.next() >> 9) as u8).collect();
    (0..pictures)
        .map(|index| {
            let t = index as i32;
            picture(size, index, |plane, x, y| {
                // Chroma samples lie two luma samples apart.
                let (x, y) = if plane == 0 { (x, y) } else { (2 * x, 2 * y) };
                let shift = 40 * plane as i32;
                let inside = |left: i32, top: i32, size: i32| {
                    (left..left + size).contains(&x) && (top..top + size).contains(&y)
                };
                if inside(6 + 3 * t, 5 + t, 13) {
                    return (200 - shift) as u8;
                }
                if inside(70 - 2 * t, 30 + 2 * t, 21) {
                    // Textured, so that it has a direction to follow.
                    let (u, v) = (x + 2 * t, y - 2 * t);
                    return (60 + shift + ((u * 7) ^ (v * 5)) % 64) as u8;
                }
                if index > pictures / 2 && inside(26, 40, 30) {
                    return (128 + ((x + y) % 11) * 9 - shift) as u8;
                }
                if inside(96, 8, 24) {
                    return noise[((x * 67 + y * 131 + t * 977) & 4095) as usize];
                }
                let drift = (4 * x + 4 * y + 3 * t) as f64 / 4.0;
                let stripes = (drift * 0.35).sin() * 25.0;
                (90.0 + stripes + f64::from(x + 2 * y) * 0.2 + f64::from(shift)) as u8
            })
        })
        .collect()
}

fn settings(qp: u8, effort: Effort) -> H264Settings {
    H264Settings { qp, keyframe_interval: 250, effort, colour: Colour::default(), pixel_aspect: None }
}

/// What came out of encoding a clip.
struct Encoded {
    packets: Vec<Packet>,
    shown: Vec<Frame>,
    statistics: Statistics,
}

impl Encoded {
    fn bytes(&self) -> usize {
        self.packets.iter().map(|packet| packet.data.len()).sum()
    }

    /// Mean PSNR of the luma against the source, in dB.
    fn quality(&self, clip: &[Frame]) -> f64 {
        let (mut error, mut samples) = (0u64, 0usize);
        for (shown, source) in self.shown.iter().zip(clip) {
            let pairs = shown.planes[0].iter().zip(&source.planes[0]);
            error += pairs.map(|(a, b)| u64::from(a.abs_diff(*b)).pow(2)).sum::<u64>();
            samples += source.planes[0].len();
        }
        10.0 * (255.0 * 255.0 * samples as f64 / error.max(1) as f64).log10()
    }
}

fn encode(clip: &[Frame], settings: H264Settings) -> Encoded {
    let mut encoder =
        H264Encoder::new(clip[0].width, clip[0].height, (25, 1), settings).expect("encoder");
    let (mut packets, mut shown) = (Vec::new(), Vec::new());
    for frame in clip {
        packets.push(encoder.encode(frame).expect("encode"));
        shown.push(encoder.reconstruction());
    }
    Encoded { packets, shown, statistics: encoder.statistics() }
}

/// Fails unless decoders show what the encoder said. The parameter sets come
/// from the stream itself.
fn check(encoded: &Encoded, what: &str) {
    let units: Vec<Vec<u8>> = encoded
        .packets
        .iter()
        .map(|packet| avcc::access_unit_to_annexb(&packet.data, 4).expect("NAL lengths"))
        .collect();
    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for (index, (unit, packet)) in units.iter().zip(&encoded.packets).enumerate() {
        let decoded = decoder
            .decode_access_unit(unit, packet.pts)
            .unwrap_or_else(|error| panic!("{what}: picture {index}: {error}"));
        // Nothing is ever shown later than it is decoded.
        assert_eq!(decoded.len(), 1, "{what}: pictures out of access unit {index}");
        frames.extend(decoded);
    }
    same(&frames, &encoded.shown, &format!("{what}, our decoder"));
    #[cfg(feature = "reference-decoder")]
    check_openh264(&units, encoded, what);
}

fn same(decoded: &[Frame], shown: &[Frame], what: &str) {
    assert_eq!(decoded.len(), shown.len(), "{what}: number of pictures");
    for (index, (decoded, shown)) in decoded.iter().zip(shown).enumerate() {
        assert_eq!((decoded.width, decoded.height), (shown.width, shown.height), "{what}");
        assert_eq!(decoded.concealed_macroblocks, 0, "{what}: picture {index} has holes");
        assert_eq!(decoded.pts, shown.pts, "{what}: time of picture {index}");
        for (plane, name) in ["Y", "U", "V"].into_iter().enumerate() {
            let (width, height) = match plane {
                0 => (shown.width as usize, shown.height as usize),
                _ => (shown.width as usize / 2, shown.height as usize / 2),
            };
            for y in 0..height {
                let ours = &shown.planes[plane][y * shown.strides[plane]..][..width];
                let theirs = &decoded.planes[plane][y * decoded.strides[plane]..][..width];
                assert!(ours == theirs, "{what}: picture {index}, row {y} of {name} differs");
            }
        }
    }
}

#[cfg(feature = "reference-decoder")]
fn check_openh264(units: &[Vec<u8>], encoded: &Encoded, what: &str) {
    use lite_encoder::codec::h264::reference::{packet, ReferenceDecoder};
    use lite_encoder::media::Decoder;

    let mut decoder = ReferenceDecoder::new().expect("openh264");
    let mut frames = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        frames.extend(decoder.decode(&packet(unit, index)).unwrap_or_else(|e| panic!("{what}: {e}")));
    }
    frames.extend(decoder.flush().expect("flush"));
    // It is only asked for samples, and gives no times.
    for (frame, shown) in frames.iter_mut().zip(&encoded.shown) {
        frame.pts = shown.pts;
    }
    same(&frames, &encoded.shown, &format!("{what}, openh264"));
}

#[test]
fn decoders_show_what_the_encoder_says() {
    let clip = busy_clip((144, 96), 6);
    for effort in EFFORTS {
        for qp in [0, 10, 26, 40, 51] {
            check(&encode(&clip, settings(qp, effort)), &format!("{effort:?} at QP {qp}"));
        }
    }
}

/// Also makes sure that the clip above is worth something as a test.
#[test]
fn the_busy_clip_uses_every_macroblock_type() {
    let clip = busy_clip((176, 144), 8);
    let mut used = Statistics::default();
    for qp in [4, 20, 32, 44] {
        let encoded = encode(&clip, settings(qp, Effort::Slow));
        check(&encoded, &format!("QP {qp}"));
        let s = encoded.statistics;
        assert_eq!((s.idr_pictures, s.p_pictures), (1, 7));
        used.skipped += s.skipped;
        used.inter_16x16 += s.inter_16x16;
        used.inter_16x8 += s.inter_16x8;
        used.inter_8x16 += s.inter_8x16;
        used.inter_8x8 += s.inter_8x8;
        used.intra_16x16 += s.intra_16x16;
        used.intra_4x4 += s.intra_4x4;
        used.pcm += s.pcm;
    }
    let inter = [used.inter_16x16, used.inter_16x8, used.inter_8x16, used.inter_8x8];
    let intra = [used.intra_16x16, used.intra_4x4];
    let types = [&[used.skipped][..], &inter, &intra].concat();
    assert!(types.iter().all(|&count| count > 20), "{used:?}");
}

#[test]
fn every_even_size_works() {
    for size in [(16, 16), (18, 34), (2, 2), (176, 144), (350, 286)] {
        let encoded = encode(&busy_clip(size, 3), settings(28, Effort::Normal));
        assert_eq!((encoded.shown[0].width, encoded.shown[0].height), size);
        check(&encoded, &format!("{}x{}", size.0, size.1));
    }
}

/// Long enough for `frame_num`, which has four bits, to start over twice.
#[test]
fn long_runs_of_p_pictures_decode() {
    let encoded = encode(&busy_clip((64, 48), 40), settings(30, Effort::Fast));
    assert_eq!(encoded.packets.iter().filter(|packet| packet.keyframe).count(), 1);
    check(&encoded, "40 pictures");
}

/// The quantizer decides how good the picture is, and how large. The limits
/// lie just beside what was measured when this was written, so that a choice
/// that is legal but poor does not go unnoticed.
#[test]
fn quality_and_size_follow_the_quantizer() {
    let clip = busy_clip((176, 144), 8);
    for (qp, least_db, most_bytes) in LIMITS {
        let encoded = encode(&clip, settings(qp, Effort::Normal));
        let (db, bytes) = (encoded.quality(&clip), encoded.bytes());
        assert!(db >= least_db && bytes <= most_bytes, "QP {qp}: {db:.2} dB, {bytes} bytes");
    }
}

/// Quantizer, least luma PSNR in dB, and most bytes.
const LIMITS: [(u8, f64, usize); 4] =
    [(10, 50.8, 47_900), (20, 44.2, 22_400), (30, 36.4, 11_200), (40, 27.1, 4_600)];

#[test]
fn more_effort_makes_smaller_files() {
    let clip = busy_clip((176, 144), 8);
    let [fast, normal, slow] = EFFORTS.map(|effort| {
        let encoded = encode(&clip, settings(26, effort));
        (encoded.bytes(), encoded.quality(&clip))
    });
    assert!(slow.0 < normal.0, "slow {slow:?}, normal {normal:?}");
    // The quick decisions are allowed to trade quality for size instead.
    assert!(fast.0 > normal.0 || fast.1 < normal.1, "fast {fast:?}, normal {normal:?}");
}

/// A textured square that moves over a flat background needs one vector per
/// macroblock, and nothing else once the first picture is there.
#[test]
fn a_moving_square_gets_the_right_vectors() {
    let clip: Vec<Frame> = (0..10)
        .map(|index| {
            let t = index as i32;
            picture((176, 144), index, |plane, x, y| {
                let scale = if plane == 0 { 1 } else { 2 };
                let (x, y) = (x * scale - 20 - 6 * t, y * scale - 40 - 2 * t);
                if (0..48).contains(&x) && (0..48).contains(&y) {
                    // Smooth, as a real texture is, so that a search is led
                    // to the right place.
                    let (u, v) = (f64::from(x) * 0.23, f64::from(y) * 0.31);
                    (128.0 + 50.0 * u.sin() + 40.0 * v.cos()) as u8
                } else {
                    100
                }
            })
        })
        .collect();
    for effort in EFFORTS {
        let encoded = encode(&clip, settings(24, effort));
        check(&encoded, "square");
        let first = encoded.packets[0].data.len();
        let most = encoded.packets[1..].iter().map(|packet| packet.data.len()).max().expect("nine");
        assert!(most < 40, "{effort:?}: {first} bytes, then up to {most}");
    }
}

#[test]
fn a_still_clip_is_nearly_all_skipped() {
    let still = busy_clip((176, 144), 1).remove(0);
    let clip: Vec<Frame> = (0..10)
        .map(|index| Frame { pts: Duration::from_millis(index * 40), ..still.clone() })
        .collect();
    for effort in EFFORTS {
        let encoded = encode(&clip, settings(26, effort));
        check(&encoded, "still");
        let s = encoded.statistics;
        // 99 macroblocks in each of nine P pictures.
        assert!(s.skipped > 9 * 99 * 9 / 10, "{effort:?}: {s:?}");
        let last = encoded.packets.last().expect("ten packets").data.len();
        assert!(last < 20, "{effort:?}: {last} bytes for a repeated picture");
    }
}

#[test]
fn a_scene_cut_starts_with_an_idr_picture() {
    let mut clip = busy_clip((176, 144), 4);
    for index in 4..8 {
        let t = index as i32;
        clip.push(picture((176, 144), index, |_, x, y| {
            (x / 9 * 40 + y / 7 * 24 + 2 * t) as u8
        }));
    }
    let encoded = encode(&clip, settings(28, Effort::Normal));
    let keys: Vec<bool> = encoded.packets.iter().map(|packet| packet.keyframe).collect();
    assert_eq!(keys, [true, false, false, false, true, false, false, false]);
    check(&encoded, "cut");
}

/// NAL unit types of a packet with 4-byte lengths.
fn nal_types(packet: &Packet) -> Vec<u8> {
    let mut types = Vec::new();
    let mut rest = &packet.data[..];
    while let Some((length, after)) = rest.split_first_chunk() {
        let (nal, after) = after.split_at(u32::from_be_bytes(*length) as usize);
        types.push(nal[0] & 31);
        rest = after;
    }
    types
}

#[test]
fn keyframes_come_at_the_interval_and_on_request() {
    let clip = busy_clip((64, 48), 7);
    let every_third = H264Settings { keyframe_interval: 3, ..settings(30, Effort::Fast) };
    let encoded = encode(&clip, every_third);
    check(&encoded, "interval 3");
    for (index, packet) in encoded.packets.iter().enumerate() {
        let key = index % 3 == 0;
        assert_eq!(packet.keyframe, key, "picture {index}");
        assert_eq!(packet.pts, clip[index].pts);
        assert_eq!(nal_types(packet), if key { vec![7, 8, 5] } else { vec![1] }, "picture {index}");
    }

    let all = H264Settings { keyframe_interval: 1, ..settings(30, Effort::Fast) };
    let encoded = encode(&clip, all);
    check(&encoded, "interval 1");
    assert!(encoded.packets.iter().all(|packet| packet.keyframe));

    // Through the trait, as the command line tool uses its encoders.
    let mut encoder: Box<dyn Encoder> =
        Box::new(H264Encoder::new(64, 48, (25, 1), settings(30, Effort::Fast)).expect("encoder"));
    assert_eq!(encoder.codec(), Codec::H264);
    let mut packets = encoder.encode(&clip[0]).expect("first");
    packets.extend(encoder.encode(&clip[1]).expect("second"));
    packets.extend(encoder.encode_keyframe(&clip[2]).expect("third"));
    packets.extend(encoder.encode(&clip[3]).expect("fourth"));
    packets.extend(encoder.flush().expect("flush"));
    let keys: Vec<bool> = packets.iter().map(|packet| packet.keyframe).collect();
    assert_eq!(keys, [true, false, true, false]);
}

#[test]
fn extra_data_holds_the_parameter_sets_of_the_stream() {
    let settings = H264Settings {
        colour: Colour { primaries: 1, transfer: 1, matrix: 1, full_range: Some(true) },
        pixel_aspect: PixelAspect::new(4, 3),
        ..settings(28, Effort::Normal)
    };
    let mut encoder = H264Encoder::new(350, 286, (30000, 1001), settings).expect("encoder");
    let extra = encoder.extra_data();
    assert!(avcc::is_avcc_record(&extra));
    assert_eq!(avcc::nal_length_size(&extra).expect("a length size"), 4);
    let sets = avcc::annexb_parameter_sets(&extra).expect("parameter sets");
    assert_eq!(extra[1..3], [66, 0xc0], "Constrained Baseline");
    assert_eq!(extra[1..4], sets[5..8], "profile and level are repeated in the record");
    assert_eq!(extra[3], 13, "level 1.3 for 22 by 18 macroblocks at 29.97");

    let frame = busy_clip((350, 286), 1).remove(0);
    let packet = encoder.encode(&frame).expect("encode");
    let unit = avcc::access_unit_to_annexb(&packet.data, 4).expect("NAL lengths");
    assert!(unit.starts_with(&sets), "the stream repeats them");

    // What the crate's own reader makes of them.
    assert_eq!(annexb::sps_dimensions(&sets), Some((350, 286)));
    assert_eq!(annexb::sps_colour(&sets), settings.colour);
    assert_eq!(annexb::sps_pixel_aspect(&sets), settings.pixel_aspect);
    assert_eq!(annexb::sps_frame_rate(&sets), Some(30));
}

#[test]
fn the_same_input_gives_the_same_bytes() {
    let clip = busy_clip((176, 144), 5);
    for effort in EFFORTS {
        let [a, b] = [(); 2].map(|()| encode(&clip, settings(25, effort)));
        assert!(a.packets.iter().zip(&b.packets).all(|(a, b)| a.data == b.data), "{effort:?}");
    }
}

/// Samples beyond the width, in the stride, must not matter.
#[test]
fn padding_in_the_input_is_ignored() {
    let clip = busy_clip((50, 38), 3);
    let padded: Vec<Frame> = clip
        .iter()
        .map(|frame| {
            let mut frame = frame.clone();
            for (plane, stride) in frame.planes.iter_mut().zip(&mut frame.strides) {
                *plane = plane.chunks(*stride).flat_map(|row| [row, &[200; 13]].concat()).collect();
                *stride += 13;
                // The last row needs no padding.
                plane.truncate(plane.len() - 13);
            }
            frame
        })
        .collect();
    let [a, b] = [clip, padded].map(|clip| encode(&clip, settings(25, Effort::Normal)));
    assert!(a.packets.iter().zip(&b.packets).all(|(a, b)| a.data == b.data));
}

/// Noise is the worst case for size: levels far beyond the short codes, and
/// macroblocks that are smaller as raw samples.
#[test]
fn noise_at_the_finest_quantizers_stays_legal() {
    let mut random = Random(5);
    let clip: Vec<Frame> = (0..3)
        .map(|index| {
            picture((80, 64), index, |_, x, _| {
                // Full noise on the left, only black and white on the right.
                let value = (random.next() >> 11) as u8;
                match (x < 32, value > 127) {
                    (true, _) => value,
                    (false, true) => 255,
                    (false, false) => 0,
                }
            })
        })
        .collect();
    let raw_size = 80 * 64 * 3 / 2;
    for effort in EFFORTS {
        for qp in [0, 1, 6, 12] {
            let encoded = encode(&clip, settings(qp, effort));
            check(&encoded, &format!("noise, {effort:?} at QP {qp}"));
            if qp == 0 {
                assert!(encoded.statistics.pcm > 0, "{effort:?}: {:?}", encoded.statistics);
            }
            for packet in &encoded.packets {
                // Raw samples with up to 3 bytes in front for each of the 20
                // macroblocks, and what a run of black costs to keep apart
                // from a start code.
                let escapes = packet.data.windows(3).filter(|bytes| *bytes == [0, 0, 3]).count();
                assert!(packet.data.len() - escapes < raw_size + 20 * 3 + 100);
            }
        }
    }
}

/// Blocks so far apart between two pictures that every search ends at some
/// limit, on pictures smaller than the search range.
#[test]
fn wild_motion_decodes() {
    let mut random = Random(9);
    for size in [(16, 16), (48, 32), (130, 66)] {
        let clip: Vec<Frame> = (0..6)
            .map(|index| {
                let (dx, dy) = ((random.next() % 400) as i32, (random.next() % 400) as i32);
                picture(size, index, |_, x, y| {
                    let (x, y) = (x + dx, y + dy);
                    ((x * x / 50) ^ (y * 3) ^ (x * y / 90)) as u8
                })
            })
            .collect();
        for effort in EFFORTS {
            check(&encode(&clip, settings(20, effort)), &format!("wild, {size:?}, {effort:?}"));
        }
    }
}

#[test]
fn wrong_settings_are_refused() {
    let new = |width, height, rate, settings| match H264Encoder::new(width, height, rate, settings) {
        Ok(_) => panic!("{width}x{height} at {rate:?} was accepted"),
        Err(error) => error.to_string(),
    };
    let good = settings(26, Effort::Normal);
    assert!(new(0, 16, (25, 1), good).contains("no samples"));
    assert!(new(16, 0, (25, 1), good).contains("no samples"));
    assert!(new(17, 16, (25, 1), good).contains("odd size"));
    assert!(new(16, 33, (25, 1), good).contains("odd size"));
    assert!(new(16, 16, (0, 1), good).contains("frame rate"));
    assert!(new(16, 16, (25, 0), good).contains("frame rate"));
    assert!(new(16, 16, (25, 1), settings(52, Effort::Normal)).contains("quantizer 52"));
    let never = H264Settings { keyframe_interval: 0, ..good };
    assert!(new(16, 16, (25, 1), never).contains("keyframe interval"));
    // More than the highest level allows.
    assert!(new(20_000, 20_000, (25, 1), good).contains("level"));
    assert!(new(u32::MAX - 1, 2, (25, 1), good).contains("level"));
}

#[test]
fn wrong_frames_are_refused_and_do_no_harm() {
    let clip = busy_clip((32, 32), 2);
    let mut encoder = H264Encoder::new(32, 32, (25, 1), settings(26, Effort::Normal)).expect("encoder");
    let good = &clip[0];
    let mut refused = |change: &dyn Fn(&mut Frame), message: &str| {
        let mut frame = good.clone();
        change(&mut frame);
        let error = encoder.encode(&frame).expect_err(message).to_string();
        assert!(error.contains(message), "{error}");
    };
    refused(&|frame| frame.width = 30, "30x32");
    refused(&|frame| frame.height = 34, "32x34");
    refused(&|frame| frame.strides[0] = 31, "Y stride 31");
    refused(&|frame| frame.strides[2] = 0, "V stride 0");
    refused(&|frame| frame.strides[1] = usize::MAX, "the U plane");
    refused(&|frame| frame.planes[0].truncate(1023), "the Y plane has 1023 bytes");
    refused(&|frame| frame.planes[2].clear(), "the V plane has 0 bytes");

    // The encoder goes on as if nothing had happened.
    let packets: Vec<Vec<u8>> =
        clip.iter().map(|frame| encoder.encode(frame).expect("encode").data.to_vec()).collect();
    let untouched = encode(&clip, settings(26, Effort::Normal));
    assert!(packets.iter().zip(&untouched.packets).all(|(a, b)| *a == b.data[..]));
}
