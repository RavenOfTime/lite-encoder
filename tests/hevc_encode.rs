//! Our own H.265 encoder, judged by our decoder.
//!
//! Every clip is made here. The main question is always the same: does the
//! decoder show exactly the picture the encoder says it will?

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lite_encoder::codec::h265::frontend::Frontend;
use lite_encoder::codec::h265::hvcc;
use lite_encoder::codec::h265_encode::{Effort, H265Encoder, H265Settings, Limit, RateControl, Statistics};
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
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

/// One quantizer for the whole clip.
fn settings(qp: u8, effort: Effort) -> H265Settings {
    H265Settings { rate: RateControl::Quantizer(qp), effort, ..H265Settings::default() }
}

fn quality(number: f32) -> H265Settings {
    H265Settings { rate: RateControl::Quality { number, limit: None }, ..H265Settings::default() }
}

fn bit_rate(average: u64, limit: Option<Limit>) -> H265Settings {
    H265Settings { rate: RateControl::Bitrate { average, limit }, ..H265Settings::default() }
}

/// What came out of encoding a clip.
struct Encoded {
    packets: Vec<Packet>,
    /// By the time they are shown at.
    shown: Vec<Frame>,
    statistics: Statistics,
    /// How many pictures later than it is decoded one may be shown.
    late: usize,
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

fn encode(clip: &[Frame], settings: H265Settings) -> Encoded {
    let mut encoder =
        H265Encoder::new(clip[0].width, clip[0].height, (25, 1), settings).expect("encoder");
    let (mut packets, mut shown) = (Vec::new(), Vec::new());
    for frame in clip {
        for packet in Encoder::encode(&mut encoder, frame).expect("encode") {
            packets.push(packet);
            shown.push(encoder.reconstruction());
        }
    }
    // One by one, where `flush` would give them all.
    while let Some(packet) = encoder.next_packet() {
        packets.push(packet);
        shown.push(encoder.reconstruction());
    }
    assert_eq!(packets.len(), clip.len());
    // As many as are coded before it and shown after it.
    let late = match settings.b_pictures {
        _ if settings.keyframe_interval < 3 => 0,
        None => 3,
        Some(b_pictures) => (b_pictures + 1).ilog2() as usize,
    };
    shown.sort_by_key(|frame| frame.pts);
    Encoded { packets, shown, statistics: encoder.statistics(), late }
}

/// Fails unless the decoder shows what the encoder said. The parameter sets
/// come from the stream itself.
fn check(encoded: &Encoded, what: &str) {
    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for (index, packet) in encoded.packets.iter().enumerate() {
        let unit = hvcc::access_unit_to_annexb(&packet.data, 4).expect("NAL lengths");
        let decoded = decoder
            .decode_access_unit(&unit, packet.pts)
            .unwrap_or_else(|error| panic!("{what}: picture {index}: {error}"));
        frames.extend(decoded);
        assert!(frames.len() + encoded.late > index, "{what}: too few pictures after access unit {index}");
    }
    frames.extend(decoder.flush().expect("flush"));
    same(&frames, &encoded.shown, what);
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

#[test]
fn the_decoder_shows_what_the_encoder_says() {
    let clip = busy_clip((144, 96), 5);
    for effort in EFFORTS {
        for (qp, b_pictures) in [0, 10, 26, 40, 51].into_iter().flat_map(|qp| [(qp, Some(0)), (qp, None)]) {
            let settings = H265Settings { b_pictures, ..settings(qp, effort) };
            check(&encode(&clip, settings), &format!("{effort:?} at QP {qp}, B pictures {b_pictures:?}"));
        }
    }
}

/// Also makes sure that the clip above is worth something as a test.
#[test]
fn the_busy_clip_uses_every_kind_of_block() {
    let clip = busy_clip((176, 144), 9);
    for effort in EFFORTS {
        for qp in [20, 32] {
            let encoded = encode(&clip, settings(qp, effort));
            check(&encoded, &format!("QP {qp}"));
            let s = encoded.statistics;
            assert_eq!((s.idr_pictures, s.p_pictures, s.b_pictures), (1, 1, 7));
            assert_eq!(s.skipped + s.inter + s.intra, 9 * 22 * 18, "{s:?}");
            assert!([s.skipped, s.inter, s.intra].iter().all(|&count| count > 200), "{s:?}");
        }
    }
}

#[test]
fn every_even_size_works() {
    for size in [(8, 8), (16, 16), (18, 34), (2, 2), (66, 130), (176, 144), (350, 286)] {
        for b_pictures in [Some(0), None] {
            let settings = H265Settings { b_pictures, ..settings(28, Effort::Normal) };
            let encoded = encode(&busy_clip(size, 3), settings);
            assert_eq!((encoded.shown[0].width, encoded.shown[0].height), size);
            check(&encoded, &format!("{}x{}, B pictures {b_pictures:?}", size.0, size.1));
        }
    }
}

/// Long enough for the picture order count, of which slices have six bits, to
/// start over twice.
#[test]
fn long_runs_of_pictures_decode() {
    for (b_pictures, pictures) in [(0, 130), (7, 137)] {
        let settings = H265Settings { b_pictures: Some(b_pictures), ..settings(34, Effort::Fast) };
        let encoded = encode(&busy_clip((32, 24), pictures), settings);
        assert_eq!(encoded.packets.iter().filter(|packet| packet.keyframe).count(), 1);
        check(&encoded, &format!("{pictures} pictures, {b_pictures} of them B in a row"));
    }
}

/// The quantizer decides how good the picture is, and how large. The limits
/// lie just beside what was measured when this was written, so that a choice
/// that is legal but poor does not go unnoticed.
#[test]
fn quality_and_size_follow_the_quantizer() {
    let clip = busy_clip((176, 144), 9);
    for (b_pictures, limits) in [(0, LIMITS), (7, B_LIMITS)] {
        for (qp, least_db, most_bytes) in limits {
            let settings = H265Settings { b_pictures: Some(b_pictures), ..settings(qp, Effort::Normal) };
            let encoded = encode(&clip, settings);
            let (db, bytes) = (encoded.quality(&clip), encoded.bytes());
            assert!(db >= least_db && bytes <= most_bytes, "QP {qp}: {db:.2} dB, {bytes} bytes");
        }
    }
}

/// Quantizer, least luma PSNR in dB, and most bytes.
const LIMITS: [(u8, f64, usize); 4] =
    [(10, 53.6, 22_300), (20, 49.4, 13_170), (30, 41.8, 7_950), (40, 33.4, 4_880)];

/// The same with seven B pictures between two others.
const B_LIMITS: [(u8, f64, usize); 4] =
    [(10, 53.9, 19_000), (20, 48.7, 11_750), (30, 40.2, 7_150), (40, 31.6, 4_280)];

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
/// block, and nothing else once the first picture is there.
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
        // Between two P pictures it goes further than a search follows.
        let encoded = encode(&clip, H265Settings { b_pictures: Some(0), ..settings(24, effort) });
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
        // 396 blocks in each of nine pictures.
        assert!(s.skipped > 9 * 396 * 9 / 10, "{effort:?}: {s:?}");
        let last = encoded.packets.last().expect("ten packets").data.len();
        assert!(last < 40, "{effort:?}: {last} bytes for a repeated picture");
    }
}

/// A moving pattern that gets darker, in luma and in colour, by such a part of
/// it with every picture.
fn fading_clip(pictures: usize, step: f64) -> Vec<Frame> {
    let fade = |index: usize| {
        let light = 1.0 - index as f64 * step;
        picture((128, 96), index, |plane, x, y| {
            let (u, v) = (f64::from(x + index as i32), f64::from(y));
            let wave = (u * 0.31).sin() * 45.0 + (v * 0.23 + u * 0.05).cos() * 45.0;
            match plane {
                0 => (16.0 + light * (110.0 + wave)) as u8,
                _ => (128.0 + light * wave * [0.8, -0.6][plane - 1]) as u8,
            }
        })
    };
    (0..pictures).map(fade).collect()
}

/// With weights for the pictures it comes from, a fade takes little more than
/// the same clip without one.
#[test]
fn a_fade_costs_little() {
    for (effort, b_pictures) in EFFORTS.into_iter().flat_map(|effort| [(effort, Some(0)), (effort, None)]) {
        let settings = H265Settings { b_pictures, ..settings(26, effort) };
        let [fading, steady] = [0.06, 0.0].map(|step| {
            let encoded = encode(&fading_clip(10, step), settings);
            check(&encoded, &format!("fade by {step}, {effort:?}, B pictures {b_pictures:?}"));
            encoded.bytes()
        });
        assert!(fading * 2 < steady * 3, "{effort:?}, {b_pictures:?}: {fading} bytes, {steady} without the fade");
    }
}

/// Things that go away and come back are predicted from a picture further
/// back. What flickers here does so with a period of two pictures and of
/// three.
#[test]
fn pictures_further_back_help_where_something_returns() {
    let mut random = Random(5);
    let noise: Vec<u8> = (0..4096).map(|_| (random.next() >> 9) as u8 / 2 + 60).collect();
    let flicker = |index: usize| {
        picture((96, 80), index, |plane, x, y| {
            let size = if plane == 0 { 1 } else { 2 };
            let (x, y) = (x * size, y * size);
            let now = if y < 32 { index % 2 } else { 2 + index % 3 };
            match x {
                32..80 => noise[(x as usize * 41 + y as usize * 97 + now * 1009) % 4096],
                _ => (60 + x + y / 2) as u8,
            }
        })
    };
    let clip: Vec<Frame> = (0..9).map(flicker).collect();
    for effort in EFFORTS {
        let sizes = [1, 2, 3, 4].map(|references| {
            let (references, b_pictures) = (Some(references), Some(0));
            let settings = H265Settings { references, b_pictures, ..settings(24, effort) };
            let encoded = encode(&clip, settings);
            check(&encoded, &format!("{settings:?}"));
            encoded.bytes()
        });
        let [one, two, three, four] = sizes;
        assert!(two * 10 < one * 9 && three * 100 < two * 83, "{effort:?}: {sizes:?}");
        assert!(four < three + three / 20, "{effort:?}: {sizes:?}");
    }
}

/// The numbers of the pictures, in the order their packets come.
fn order(encoded: &Encoded) -> Vec<u128> {
    encoded.packets.iter().map(|packet| packet.pts.as_millis() / 40).collect()
}

/// B pictures are coded after the picture that follows them, and the middle one
/// of a group before the others, which are predicted from it. Those that no
/// other needs say so by their type, `TRAIL_N`.
#[test]
fn b_pictures_come_after_the_picture_that_follows_them() {
    let clip = busy_clip((64, 48), 10);
    let of = |b_pictures| H265Settings { b_pictures: Some(b_pictures), ..settings(30, Effort::Fast) };
    let orders = [
        (0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1; 9]),
        (1, [0, 2, 1, 4, 3, 6, 5, 8, 7, 9], [1, 0, 1, 0, 1, 0, 1, 0, 1]),
        (2, [0, 3, 1, 2, 6, 4, 5, 9, 7, 8], [1, 1, 0, 1, 1, 0, 1, 1, 0]),
        (3, [0, 4, 2, 1, 3, 8, 6, 5, 7, 9], [1, 1, 0, 0, 1, 1, 0, 0, 1]),
        (7, [0, 8, 4, 2, 1, 3, 6, 5, 7, 9], [1, 1, 1, 0, 0, 1, 0, 0, 1]),
    ];
    for (b_pictures, expected, needed) in orders {
        let encoded = encode(&clip, of(b_pictures));
        check(&encoded, &format!("{b_pictures} B pictures"));
        assert_eq!(order(&encoded), expected, "{b_pictures} B pictures");
        let types: Vec<u8> = encoded.packets[1..].iter().flat_map(nal_types).collect();
        assert_eq!(types, needed, "{b_pictures} B pictures");
        let between = (1..10).filter(|&i| expected[..i].iter().any(|&other| other > expected[i])).count();
        assert_eq!(encoded.statistics.b_pictures, between as u64);
    }
    // One picture at a time: every packet is that of its picture.
    let mut encoder = H265Encoder::new(64, 48, (25, 1), of(7)).expect("encoder");
    for frame in &clip {
        assert_eq!(encoder.encode(frame).expect("encode").pts, frame.pts);
    }
    assert_eq!(encoder.statistics().b_pictures, 0);
}

/// Nothing is predicted across an IDR picture, so the group before it ends
/// early.
#[test]
fn a_group_of_b_pictures_ends_before_a_cut() {
    let mut clip = busy_clip((112, 80), 7);
    clip.extend((7..13).map(|index| {
        picture((112, 80), index, |_, x, y| (x / 9 * 40 + y / 7 * 24 + 2 * index as i32) as u8)
    }));
    for effort in EFFORTS {
        let settings = H265Settings { b_pictures: Some(3), ..quality(26.0) };
        let encoded = encode(&clip, H265Settings { effort, ..settings });
        check(&encoded, &format!("cut, {effort:?}"));
        assert_eq!(order(&encoded), [0, 4, 2, 1, 3, 6, 5, 7, 11, 9, 8, 10, 12]);
        let keys: Vec<usize> = (0..13).filter(|&i| encoded.packets[i].keyframe).collect();
        assert_eq!(keys, [0, 7]);
    }
}

/// A clip whose pictures lie between their neighbours, on a ground that stays:
/// noise that turns into other noise, noise that changes halfway from one
/// fourth picture to the next, and a wave that moves at a steady pace.
fn even_clip(pictures: usize) -> Vec<Frame> {
    let mut random = Random(31);
    let noise: Vec<u8> = (0..1 << 14).map(|_| (random.next() >> 9) as u8 / 2 + 50).collect();
    let at = |x: i32, y: i32, t: usize| f64::from(noise[((x * 131 + y * 71) as usize + t * 4099) & 0x3fff]);
    (0..pictures)
        .map(|index| {
            let (t, part) = (index / 4, (index % 4) as f64 / 4.0);
            picture((176, 144), index, |plane, x, y| {
                let scale = if plane == 0 { 1 } else { 2 };
                let (x, y) = (x * scale, y * scale);
                let moved = x + 100 + 2 * index as i32;
                let sample = match x / 40 + 5 * (y / 40) {
                    // From one noise to the next.
                    6 => at(x, y, t) * (1.0 - part) + at(x, y, t + 1) * part,
                    8 | 17 => 128.0 + 60.0 * (f64::from(moved) * 0.21).sin() + f64::from(y) / 4.0,
                    // The same half of the time, and then the other.
                    11 => at(x, y, (index + 2) / 4),
                    _ => at(x, y, 0) / 2.0 + f64::from(x + y) / 4.0,
                };
                sample as u8
            })
        })
        .collect()
}

/// Every way of predicting from two sides.
#[test]
fn b_pictures_save_bits_and_decode() {
    let clip = even_clip(17);
    for (effort, references) in EFFORTS.into_iter().zip([1, 3, 2]) {
        let of = |b_pictures| {
            let settings = H265Settings {
                references: Some(references),
                b_pictures: Some(b_pictures),
                ..settings(20, effort)
            };
            let encoded = encode(&clip, settings);
            check(&encoded, &format!("{settings:?}"));
            encoded
        };
        let (plain, encoded) = (of(0), of(7));
        // The first picture is the same.
        let later = |encoded: &Encoded| encoded.bytes() - encoded.packets[0].data.len();
        let (without, with) = (later(&plain), later(&encoded));
        assert!(with * 100 < without * 80, "{with} bytes, {without} without B pictures");
        let (good, before) = (encoded.quality(&clip), plain.quality(&clip));
        assert!(good > before - 1.0, "{good:.2} dB, {before:.2} without B pictures");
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

/// The NAL units of a packet with 4-byte lengths.
fn units(packet: &Packet) -> Vec<&[u8]> {
    let mut units = Vec::new();
    let mut rest = &packet.data[..];
    while let Some((length, after)) = rest.split_first_chunk() {
        let (unit, after) = after.split_at(u32::from_be_bytes(*length) as usize);
        units.push(unit);
        rest = after;
    }
    units
}

/// A NAL unit without the bytes that keep start codes out of it.
fn without_escapes(unit: &[u8]) -> Vec<u8> {
    let is_escape = |index: usize| index >= 2 && unit[index - 2..=index] == [0, 0, 3];
    (0..unit.len()).filter(|&index| !is_escape(index)).map(|index| unit[index]).collect()
}

fn nal_types(packet: &Packet) -> Vec<u8> {
    units(packet).iter().map(|unit| unit[0] >> 1 & 63).collect()
}

#[test]
fn keyframes_come_at_the_interval_and_on_request() {
    let clip = busy_clip((64, 48), 7);
    let every_third = H265Settings { keyframe_interval: 3, ..settings(30, Effort::Fast) };
    let encoded = encode(&clip, every_third);
    check(&encoded, "interval 3");
    for (index, packet) in encoded.packets.iter().enumerate() {
        let key = index % 3 == 0;
        assert_eq!(packet.keyframe, key, "picture {index}");
        // The one before the next IDR picture is a P picture, and the one
        // before that a B picture.
        assert_eq!(packet.pts, clip[[0, 2, 1, 3, 5, 4, 6][index]].pts);
        assert_eq!(nal_types(packet), if key { vec![32, 33, 34, 34, 19 + 1] } else { vec![[0, 1][index % 3 % 2]] }, "picture {index}");
    }

    let all = H265Settings { keyframe_interval: 1, ..settings(30, Effort::Fast) };
    let encoded = encode(&clip, all);
    check(&encoded, "interval 1");
    assert!(encoded.packets.iter().all(|packet| packet.keyframe));

    // Through the trait, as the command line tool uses its encoders.
    let mut encoder: Box<dyn Encoder> =
        Box::new(H265Encoder::new(64, 48, (25, 1), settings(30, Effort::Fast)).expect("encoder"));
    assert_eq!(encoder.codec(), Codec::H265);
    let mut packets = encoder.encode(&clip[0]).expect("first");
    packets.extend(encoder.encode(&clip[1]).expect("second"));
    packets.extend(encoder.encode_keyframe(&clip[2]).expect("third"));
    packets.extend(encoder.encode(&clip[3]).expect("fourth"));
    packets.extend(encoder.flush().expect("flush"));
    let keys: Vec<bool> = packets.iter().map(|packet| packet.keyframe).collect();
    assert_eq!(keys, [true, false, true, false]);
}

/// With open groups the pictures before a CRA picture lean on it and on what
/// came earlier. Who starts there does without them.
#[test]
fn open_groups_can_be_entered_at_their_key_picture() {
    let clip = busy_clip((96, 64), 30);
    let settings = H265Settings { open_groups: true, keyframe_interval: 7, ..settings(30, Effort::Fast) };
    let mut encoded = encode(&clip, settings);
    encoded.late += 1;
    check(&encoded, "open groups");
    let kinds: Vec<u8> = encoded.packets.iter().map(|packet| *nal_types(packet).last().unwrap()).collect();
    let keys: Vec<usize> = (0..kinds.len()).filter(|&index| encoded.packets[index].keyframe).collect();
    assert_eq!(keys.len(), 5, "{kinds:?}");
    assert!(keys[1..].iter().all(|&key| kinds[key] == 21), "{kinds:?}");
    let enter = keys[1];
    let start = encoded.packets[enter].pts;
    let leading = encoded.packets.iter().skip(enter + 1).filter(|packet| packet.pts < start).count();
    assert!(leading > 0);
    // Those are RASL pictures, and nothing else is.
    for (packet, kind) in encoded.packets.iter().zip(&kinds).skip(enter + 1).take(leading) {
        assert!(packet.pts < start && [8, 9].contains(kind), "{kinds:?}");
    }

    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for packet in &encoded.packets[enter..] {
        let unit = hvcc::access_unit_to_annexb(&packet.data, 4).expect("NAL lengths");
        frames.extend(decoder.decode_access_unit(&unit, packet.pts).expect("decode"));
    }
    frames.extend(decoder.flush().expect("flush"));
    let rest: Vec<Frame> = encoded.shown.iter().filter(|frame| frame.pts >= start).cloned().collect();
    same(&frames, &rest, "from the first CRA picture on");
}

/// A stream for a decoder with a buffer says when each picture leaves the
/// buffer and when it is shown, spec D.3.2 and D.3.3.
#[test]
fn pictures_have_their_times_where_a_buffer_is_watched() {
    let clip = busy_clip((64, 48), 25);
    let limit = Limit { max_rate: 400_000, buffer: 200_000 };
    let rate = RateControl::Bitrate { average: 200_000, limit: Some(limit) };
    let encoded = encode(&clip, H265Settings { keyframe_interval: 10, rate, ..settings(0, Effort::Fast) });
    check(&encoded, "with a buffer");
    let mut group = 0;
    let (mut late, mut least) = (None, u8::MAX);
    for (index, packet) in encoded.packets.iter().enumerate() {
        let messages: Vec<&[u8]> = units(packet).into_iter().filter(|unit| unit[0] >> 1 == 39).collect();
        assert_eq!(messages.len(), 1 + usize::from(packet.keyframe), "picture {index}");
        if packet.keyframe {
            // Behind three flags and a difference of 16 bits there is how long
            // the bits of this picture wait, in 32.
            let payload = without_escapes(messages[0])[4..12].try_into().unwrap();
            let wait = f64::from((u64::from_be_bytes(payload) >> (64 - 3 - 16 - 32)) as u32) / 90_000.0;
            assert!(wait > 0.0 && wait <= 0.5, "picture {index}: {wait} s");
        }
        let timing = without_escapes(messages.last().unwrap());
        assert_eq!(timing[2..4], [1, 3]);
        let after = usize::from(u16::from_be_bytes([timing[4], timing[5]])) + 1;
        if index > 0 {
            assert_eq!(after, index - group, "picture {index}");
        }
        if packet.keyframe {
            group = index;
        }
        // From when it is decoded to when it is shown, one picture after the other.
        let shown = (packet.pts.as_millis() / 40) as usize;
        let wait = index + usize::from(timing[6]) - shown;
        assert_eq!(*late.get_or_insert(wait), wait, "picture {index}");
        least = least.min(timing[6]);
    }
    assert_eq!(least, 0, "the last one in a pyramid does not have to wait");
    let free = encode(&clip, settings(30, Effort::Fast));
    assert!(free.packets.iter().all(|packet| !nal_types(packet).contains(&39)));
}

#[test]
fn extra_data_holds_the_parameter_sets_of_the_stream() {
    let settings = H265Settings {
        colour: Colour { primaries: 1, transfer: 1, matrix: 1, full_range: Some(true) },
        pixel_aspect: PixelAspect::new(4, 3),
        ..settings(28, Effort::Normal)
    };
    let frame = busy_clip((350, 286), 1).remove(0);
    for repeats_parameter_sets in [true, false] {
        let settings = H265Settings { repeats_parameter_sets, ..settings };
        let mut encoder = H265Encoder::new(350, 286, (30000, 1001), settings).expect("encoder");
        let extra = encoder.extra_data();
        assert!(hvcc::is_record(&extra) && hvcc::is_complete(&extra).expect("a record"));
        assert_eq!(hvcc::nal_length_size(&extra).expect("a length size"), 4);
        let sets = hvcc::annexb_parameter_sets(&extra).expect("parameter sets");
        // ISO/IEC 14496-15, 8.3.3.1.2: Main profile, and thirty times level 2.
        assert_eq!((extra[1], extra[12]), (1, 60), "level 2 for 352 by 288 samples at 29.97");

        let packet = encoder.encode(&frame).expect("encode");
        let unit = hvcc::access_unit_to_annexb(&packet.data, 4).expect("NAL lengths");
        assert_eq!(unit.starts_with(&sets), repeats_parameter_sets);
        assert_eq!(hvcc::sample_has_parameter_sets(&packet.data, 4), repeats_parameter_sets);

        // What the crate's own decoder makes of them.
        let mut frames = Vec::new();
        let mut decoder = Frontend::new();
        let whole = if repeats_parameter_sets { unit } else { [sets, unit].concat() };
        frames.extend(decoder.decode_access_unit(&whole, Duration::ZERO).expect("decode"));
        frames.extend(decoder.flush().expect("flush"));
        assert_eq!((frames.len(), frames[0].width, frames[0].height), (1, 350, 286));
    }
}

#[test]
fn the_same_input_gives_the_same_bytes() {
    let clip = busy_clip((176, 144), 5);
    for settings in EFFORTS.map(|effort| settings(25, effort)).into_iter().chain([
        quality(25.0),
        bit_rate(200_000, Some(Limit { max_rate: 250_000, buffer: 60_000 })),
    ]) {
        let [a, b] = [(); 2].map(|()| encode(&clip, settings));
        assert!(a.packets.iter().zip(&b.packets).all(|(a, b)| a.data == b.data), "{settings:?}");
    }
}

#[test]
fn any_number_of_threads_gives_the_same_stream() {
    let limited = bit_rate(150_000, Some(Limit { max_rate: 200_000, buffer: 40_000 }));
    let all = [
        settings(30, Effort::Fast),
        quality(24.0),
        H265Settings { references: Some(1), b_pictures: Some(1), ..quality(24.0) },
        H265Settings { b_pictures: Some(0), ..quality(24.0) },
        H265Settings { references: Some(3), b_pictures: Some(3), ..quality(32.0) },
        quality(38.0),
        H265Settings { effort: Effort::Slow, ..quality(35.0) },
        limited,
        settings(0, Effort::Fast),
        // Every picture stands alone, or hardly anything fits.
        H265Settings { keyframe_interval: 1, ..quality(30.0) },
        bit_rate(5_000, Some(Limit { max_rate: 5_000, buffer: 3_000 })),
    ];
    let scenes: Vec<Frame> = three_scenes().into_iter().skip(5).step_by(3).collect();
    let patches = patchwork(6);
    // One row, one column, and sizes that end inside a block.
    let shapes = [(96, 16), (16, 96), (34, 50)].map(|size| busy_clip(size, 3));
    let run = |clip: &[Frame], settings: H265Settings, threads: usize| {
        encode(clip, H265Settings { threads, ..settings })
    };
    for settings in all {
        for clip in [&patches, &scenes].into_iter().chain(&shapes) {
            let alone = run(clip, settings, 1);
            check(&alone, &format!("{settings:?}"));
            for threads in [2, 7, 0] {
                let together = run(clip, settings, threads);
                let what = format!("{threads} threads, {settings:?}");
                assert_eq!(alone.statistics, together.statistics, "{what}");
                let pairs = alone.packets.iter().zip(&together.packets);
                assert!(pairs.clone().all(|(a, b)| a.data == b.data), "{what}");
                same(&together.shown, &alone.shown, &what);
            }
        }
    }
}

/// Several pictures under way at once: packets come later, but in order, and
/// are the same as if each had been waited for.
#[test]
fn packets_come_later_with_several_threads() {
    let clip = busy_clip((320, 240), 12);
    let run = |settings: H265Settings| {
        let mut encoder = H265Encoder::new(320, 240, (25, 1), settings).expect("encoder");
        let (mut packets, mut behind) = (Vec::new(), 0);
        for (i, frame) in clip.iter().enumerate() {
            packets.extend(match i {
                7 => encoder.encode_keyframe(frame).expect("encode"),
                _ => Encoder::encode(&mut encoder, frame).expect("encode"),
            });
            behind = behind.max(i + 1 - packets.len());
        }
        assert_eq!(behind, encoder.delay(), "{settings:?}");
        if behind > 0 {
            // Its packet could not come before those.
            assert!(encoder.encode(&clip[0]).is_err());
        }
        packets.extend(encoder.flush().expect("flush"));
        assert!(encoder.flush().expect("flush").is_empty());
        packets
    };
    // With a bit rate, later pictures are planned before the bits of those
    // right before are known.
    for settings in [quality(14.0), quality(40.0), bit_rate(400_000, None)] {
        let [alone, together] = [1, 4].map(|threads| run(H265Settings { threads, ..settings }));
        assert!(alone.iter().zip(&together).all(|(a, b)| a.data == b.data), "{settings:?}");
    }
    let alone = run(H265Settings { threads: 1, ..quality(26.0) });
    let mut times: Vec<_> = alone.iter().map(|packet| packet.pts).collect();
    assert_eq!(times[7], clip[7].pts);
    times.sort();
    assert_eq!(times, clip.iter().map(|frame| frame.pts).collect::<Vec<_>>());
    assert!(alone[7].keyframe);
    let same = |packets: &[Packet]| {
        packets.len() == alone.len() && packets.iter().zip(&alone).all(|(a, b)| a.data == b.data && a.pts == b.pts)
    };
    for threads in [2, 5] {
        let settings = H265Settings { threads, ..quality(26.0) };
        assert!(H265Encoder::new(320, 240, (25, 1), settings).expect("encoder").delay() > 0);
        assert!(same(&run(settings)), "{threads} threads");
    }
    // With bits to watch, only B pictures make a delay.
    let limited = bit_rate(150_000, Some(Limit { max_rate: 200_000, buffer: 40_000 }));
    for b_pictures in [0, 3, 7] {
        let settings = H265Settings { threads: 4, b_pictures: Some(b_pictures), ..limited };
        let encoder = H265Encoder::new(320, 240, (25, 1), settings);
        assert_eq!(encoder.expect("encoder").delay(), b_pictures.into());
    }
}

/// Some pictures take more than the level allows, spec A.4.2, and have to be
/// coded again. Those under way by then were predicted from what they were
/// before.
#[test]
fn pictures_behind_one_that_is_coded_again_begin_again() {
    let mut random = Random(11);
    let noise: Vec<u8> = (0..200 * 144).map(|_| (random.next() >> 9) as u8).collect();
    let clip: Vec<Frame> = (0..12)
        .map(|index| {
            let moved = 2 * index as i32;
            // Noise that moves is predicted from the noise before.
            picture((176, 144), index, |_, x, y| match index % 5 > 1 {
                true => noise[(y * 200 + x + moved) as usize],
                false => ((x + moved) / 7 * 31 + y / 5 * 17) as u8,
            })
        })
        .collect();
    let settings = H265Settings { effort: Effort::Fast, ..quality(1.0) };
    let run = |threads| {
        // So many pictures a second leave little room for each.
        let mut encoder = H265Encoder::new(176, 144, (145, 1), H265Settings { threads, ..settings }).expect("encoder");
        let mut packets = Vec::new();
        for frame in &clip {
            packets.extend(Encoder::encode(&mut encoder, frame).expect("encode"));
        }
        packets.extend(encoder.flush().expect("flush"));
        (packets, encoder.statistics())
    };
    let (alone, statistics) = run(1);
    assert!(statistics.repeated > 1, "{statistics:?}");
    let mut decoder = Frontend::new();
    for packet in &alone {
        let unit = hvcc::access_unit_to_annexb(&packet.data, 4).expect("NAL lengths");
        decoder.decode_access_unit(&unit, packet.pts).expect("decode");
    }
    for threads in [2, 6] {
        let (together, others) = run(threads);
        assert_eq!(statistics, others, "{threads} threads");
        assert!(alone.iter().zip(&together).all(|(a, b)| a.data == b.data), "{threads} threads");
    }
}

/// Noise that ends up as raw samples, flat ground without coefficients, blocks
/// that stand still and blocks that move, all next to each other and each with
/// its own quantizer. A decoder has to follow every change, spec 7.4.5 and
/// 8.7.2.2.
fn patchwork(pictures: usize) -> Vec<Frame> {
    let mut random = Random(21);
    let noise: Vec<u8> = (0..1 << 14).map(|_| (random.next() >> 9) as u8).collect();
    (0..pictures)
        .map(|index| {
            let t = index as i32;
            picture((112, 80), index, |plane, x, y| {
                let scale = if plane == 0 { 1 } else { 2 };
                let (x, y) = (x * scale, y * scale);
                match (x / 16 + 3 * (y / 16)) % 7 {
                    0 => noise[((x * 131 + y * 7 + t * 4099) & 0x3fff) as usize],
                    1 | 4 => 70 + (y / 48) as u8,
                    2 => (100 + ((x + 2 * t) % 13) * 3 + (y % 5) * 9) as u8,
                    3 => (90.0 + 30.0 * (f64::from(x + t) * 0.2).sin()) as u8,
                    5 => (40 + (x % 16) * (y % 16) / 2) as u8,
                    _ => (30 + ((x * 3) ^ (y * 5 + t)) % 24) as u8,
                }
            })
        })
        .collect()
}

#[test]
fn the_decoder_follows_a_quantizer_that_changes() {
    let clip = patchwork(3);
    let mut skipped = 0;
    for number in [0.0, 4.5, 14.3, 23.0, 33.0, 51.0] {
        for effort in EFFORTS {
            let encoded = encode(&clip, H265Settings { effort, ..quality(number) });
            check(&encoded, &format!("{effort:?}, quality {number}"));
            skipped += encoded.statistics.skipped;
        }
    }
    assert!(skipped > 100, "{skipped}");
}

/// The number means a quality, so that a finer one is better and larger.
#[test]
fn quality_numbers_are_in_order() {
    let clip = busy_clip((176, 144), 6);
    let of = |number| {
        let encoded = encode(&clip, quality(number));
        (encoded.bytes(), encoded.quality(&clip))
    };
    let steps = [12.0, 18.0, 23.0, 23.5, 28.0, 36.0].map(of);
    for pair in steps.windows(2) {
        assert!(pair[0].0 > pair[1].0 && pair[0].1 > pair[1].1, "{steps:?}");
    }
}

/// Encodes with a limit, plays the buffer that the settings promise, and
/// returns how low it got, in parts of its size.
fn lowest_buffer(encoded: &Encoded, Limit { max_rate, buffer }: Limit) -> f64 {
    let size = buffer as f64;
    let (mut fill, mut low) = (0.9 * size, 1.0f64);
    for packet in &encoded.packets {
        fill -= packet.data.len() as f64 * 8.0;
        low = low.min(fill / size);
        // The clips have 25 pictures a second.
        fill = (fill + max_rate as f64 / 25.0).min(size);
    }
    low
}

/// Easy, hard and easy again, with a cut on either side.
fn three_scenes() -> Vec<Frame> {
    let size = (128, 80);
    let mut clip = busy_clip(size, 8);
    let mut random = Random(4);
    clip.extend((8..18).map(|index| {
        picture(size, index, |_, x, y| {
            let wave = 128.0 + 60.0 * (f64::from(x * y + 40 * index as i32) * 0.01).sin();
            wave as u8 ^ (random.next() >> 28) as u8
        })
    }));
    clip.extend((18..30).map(|index| picture(size, index, |_, x, y| (x / 9 * 20 + y / 7 * 9) as u8)));
    clip
}

#[test]
fn the_average_bit_rate_comes_out() {
    let clip: Vec<Frame> = (0..4)
        .flat_map(|_| busy_clip((112, 80), 25))
        .enumerate()
        .map(|(index, frame)| Frame { pts: Duration::from_millis(index as u64 * 40), ..frame })
        .collect();
    for average in [60_000, 150_000, 400_000] {
        let encoded = encode(&clip, H265Settings { effort: Effort::Fast, ..bit_rate(average, None) });
        check(&encoded, &format!("{average} bits per second"));
        let real = encoded.bytes() as f64 * 8.0 / 4.0;
        let off = real / average as f64 - 1.0;
        assert!(off.abs() < 0.1, "{real:.0} instead of {average}");
    }
}

#[test]
fn the_buffer_never_runs_empty() {
    let clip = three_scenes();
    for (max_rate, buffer) in [(160_000, 160_000), (160_000, 40_000), (25_000, 12_000), (16_000, 8_000)] {
        let limit = Limit { max_rate, buffer };
        for rate in [
            RateControl::Bitrate { average: max_rate, limit: Some(limit) },
            RateControl::Bitrate { average: max_rate / 2, limit: Some(limit) },
            RateControl::Quality { number: 20.0, limit: Some(limit) },
        ] {
            for b_pictures in [Some(0), None] {
                let settings = H265Settings { rate, b_pictures, effort: Effort::Fast, ..quality(0.0) };
                let encoded = encode(&clip, settings);
                let low = lowest_buffer(&encoded, limit);
                let s = encoded.statistics;
                assert!(low >= 0.0 && s.too_large == 0, "{rate:?}, {b_pictures:?}: down to {low:.3}, {s:?}");
                check(&encoded, &format!("{rate:?}, {b_pictures:?}"));
            }
        }
    }
}

/// Noise can take more than any buffer has. Then pictures stand still, and
/// when not even those fit, the statistics say so; the stream stays legal.
#[test]
fn noise_at_a_tiny_rate_stands_still() {
    let mut random = Random(8);
    let clip: Vec<Frame> =
        (0..10).map(|index| picture((176, 144), index, |_, _, _| (random.next() >> 9) as u8)).collect();
    let run = |max_rate, buffer| {
        let limit = Limit { max_rate, buffer };
        let encoded = encode(&clip, bit_rate(max_rate, Some(limit)));
        check(&encoded, &format!("noise in {limit:?}"));
        (lowest_buffer(&encoded, limit), encoded.statistics)
    };
    let (low, s) = run(40_000, 8_000);
    assert!(low >= 0.0 && s.blank > 0 && s.too_large == 0, "{low}, {s:?}");
    // Not even the parameter sets fit into 200 bits.
    let (low, s) = run(1_000, 200);
    assert!(low < 0.0 && s.too_large > 0, "{low}, {s:?}");
}

#[test]
fn a_buffer_too_small_for_anything_is_reported() {
    // Not even the parameter sets fit, so the buffer owes bits all the time.
    let clip = busy_clip((64, 48), 6);
    for buffer in [1, 100, 300] {
        let limit = Some(Limit { max_rate: 4_000, buffer });
        for rate in [
            RateControl::Quality { number: 0.5, limit },
            RateControl::Bitrate { average: 4_000, limit },
        ] {
            let encoded = encode(&clip, H265Settings { rate, keyframe_interval: 2, ..H265Settings::default() });
            check(&encoded, &format!("{rate:?}"));
            assert!(encoded.statistics.too_large > 0, "{rate:?}");
        }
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

/// Noise is the worst case for size: levels far beyond the short codes, and more
/// bits than there are in the samples.
#[test]
fn noise_at_the_finest_quantizers_decodes() {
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
    for (effort, qp) in EFFORTS.into_iter().flat_map(|effort| [0, 1, 6, 12].map(|qp| (effort, qp))) {
        check(&encode(&clip, settings(qp, effort)), &format!("noise, {effort:?} at QP {qp}"));
    }
}

/// Samples are written as they are where nothing else is shorter, so that no
/// block takes many more bits than it has.
#[test]
fn noise_never_takes_much_more_than_its_samples() {
    let mut random = Random(6);
    let clip: Vec<Frame> =
        (0..3).map(|index| picture((96, 64), index, |_, _, _| (random.next() >> 11) as u8)).collect();
    for (effort, qp) in EFFORTS.into_iter().flat_map(|effort| [0, 5].map(|qp| (effort, qp))) {
        let encoded = encode(&clip, settings(qp, effort));
        let bits = encoded.bytes() * 8 / (3 * 96 * 64);
        // There are 12 for each place.
        assert!(encoded.statistics.raw > 0 && bits < 14, "{effort:?} at QP {qp}: {bits} bits");
        check(&encoded, &format!("full noise, {effort:?} at QP {qp}"));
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
    let new = |width, height, rate, settings| match H265Encoder::new(width, height, rate, settings) {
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
    for references in [0, 5] {
        let settings = H265Settings { references: Some(references), ..good };
        assert!(new(16, 16, (25, 1), settings).contains("reference pictures"));
    }
    let settings = H265Settings { b_pictures: Some(8), ..good };
    assert!(new(16, 16, (25, 1), settings).contains("B pictures"));
    let never = H265Settings { keyframe_interval: 0, ..good };
    assert!(new(16, 16, (25, 1), never).contains("keyframe interval"));
    for number in [-0.1, 51.1, f32::NAN, f32::INFINITY] {
        assert!(new(16, 16, (25, 1), quality(number)).contains("quality"), "{number}");
    }
    assert!(new(16, 16, (25, 1), bit_rate(0, None)).contains("bit rate of 0"));
    for (max_rate, buffer) in [(0, 1000), (1000, 0)] {
        let limit = Some(Limit { max_rate, buffer });
        assert!(new(16, 16, (25, 1), bit_rate(500, limit)).contains("nothing fits"));
        let rate = RateControl::Quality { number: 23.0, limit };
        assert!(new(16, 16, (25, 1), H265Settings { rate, ..good }).contains("nothing fits"));
    }
    let slow = Some(Limit { max_rate: 1000, buffer: 1000 });
    assert!(new(16, 16, (25, 1), bit_rate(1001, slow)).contains("above the limit"));
    assert!(new(16, 16, (25, 1), bit_rate(1 << 40, None)).contains("level"));
    // More than the highest level allows.
    assert!(new(20_000, 20_000, (25, 1), good).contains("level"));
    assert!(new(u32::MAX - 1, 2, (25, 1), good).contains("level"));
}

#[test]
fn wrong_frames_are_refused_and_do_no_harm() {
    let clip = busy_clip((32, 32), 2);
    let mut encoder = H265Encoder::new(32, 32, (25, 1), settings(26, Effort::Normal)).expect("encoder");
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

/// A folder of its own for the files of a test.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("hevc-encode-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).expect("folder");
        Folder(path)
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).expect("file")
    }

    /// Runs `liteenc` in the folder. Returns what it said.
    fn run(&self, args: &str) -> Result<String, String> {
        let args = args.split_whitespace();
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc")).current_dir(&self.0).args(args).output().expect("run");
        let said = String::from_utf8_lossy(&run.stderr).into_owned();
        if run.status.success() { Ok(said) } else { Err(said) }
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A clip as a Y4M file.
fn y4m(clip: &[Frame]) -> Vec<u8> {
    let mut file = format!("YUV4MPEG2 W{} H{} F25:1 Ip A1:1 C420jpeg\n", clip[0].width, clip[0].height).into_bytes();
    for frame in clip {
        file.extend(b"FRAME\n");
        for (plane, stride) in frame.planes.iter().zip(&frame.strides) {
            let width = if *stride < frame.width as usize { frame.width / 2 } else { frame.width } as usize;
            file.extend(plane.chunks(*stride).flat_map(|row| &row[..width]));
        }
    }
    file
}

/// All behind the first line of a Y4M file.
fn pictures(file: &[u8]) -> Vec<u8> {
    let end = file.iter().position(|&byte| byte == b'\n').expect("a header");
    file[end + 1..].to_vec()
}

#[test]
fn liteenc_writes_it_into_every_container() {
    let folder = Folder::new("containers");
    let clip = busy_clip((128, 96), 12);
    std::fs::write(folder.0.join("in.y4m"), y4m(&clip)).unwrap();
    let mut first = None;
    for (name, codec) in [("a.mp4", "hevc"), ("b.mkv", "libx265"), ("c.ts", "h265"), ("d.hevc", "hevc"), ("e.mov", "hevc")] {
        folder.run(&format!("-i in.y4m -c:v {codec} -preset fast -crf 24 -g 5 {name}")).unwrap();
        folder.run(&format!("-i {name} back.y4m -y")).unwrap();
        let back = pictures(&folder.read("back.y4m"));
        // The same pictures from all of them, and those are the clip.
        assert_eq!(back.len(), 12 * (128 * 96 * 3 / 2 + 6), "{name}");
        let first = first.get_or_insert_with(|| back.clone());
        assert!(*first == back, "{name}");
    }
    let (mut error, back) = (0u64, first.unwrap());
    let source = pictures(&folder.read("in.y4m"));
    for (a, b) in back.iter().zip(&source) {
        error += u64::from(a.abs_diff(*b)).pow(2);
    }
    let db = 10.0 * (255.0 * 255.0 * source.len() as f64 / error as f64).log10();
    assert!(db > 38.0, "{db:.1} dB");
}

#[test]
fn liteenc_passes_its_options_on() {
    let folder = Folder::new("options");
    std::fs::write(folder.0.join("in.y4m"), y4m(&busy_clip((128, 96), 25))).unwrap();
    let size = |options: &str| {
        folder.run(&format!("-i in.y4m -c:v libx265 {options} out.mp4 -y")).unwrap();
        folder.read("out.mp4").len()
    };
    let (fine, coarse) = (size("-crf 20"), size("-crf 36"));
    assert!(fine > 2 * coarse, "{fine} and {coarse}");
    let slow = size("-crf 28 -preset slow");
    let fast = size("-crf 28 -preset veryfast");
    assert!(slow < fast, "{slow} and {fast}");
    // One second.
    let bits = 8 * size("-b:v 160k");
    assert!((130_000..200_000).contains(&bits), "{bits}");
    // What is in the buffer at first, and what arrives while it plays.
    let bits = 8 * size("-b:v 80k -maxrate 80k -bufsize 20k");
    assert!((60_000..18_000 + 80_000).contains(&bits), "{bits}");

    // Players of one make only take files that say `hvc1`, and those have the
    // parameter sets in their header alone.
    size("-crf 30 -tag:v hvc1");
    let file = folder.read("out.mp4");
    assert!(file.windows(4).any(|word| word == b"hvc1"));
    let mut demuxer = Mp4Demuxer::new(&file).expect("MP4");
    assert_eq!(demuxer.tracks()[0].codec, Codec::H265);
    let mut keys = 0;
    while let Some(packet) = demuxer.read_packet().expect("packet") {
        assert!(nal_types(&packet).iter().all(|kind| !(32..=34).contains(kind)));
        keys += usize::from(packet.keyframe);
    }
    assert_eq!(keys, 1);

    size("-crf 30 -g 5 -bf 0");
    let mut demuxer = Mp4Demuxer::new(&folder.read("out.mp4")).expect("MP4");
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().expect("packet") {
        packets.push(packet);
    }
    assert_eq!(packets.iter().filter(|packet| packet.keyframe).count(), 5);
    assert!(packets.is_sorted_by_key(|packet| packet.pts), "B pictures");

    let error = folder.run("-i in.y4m -c:v hevc -crf 60 out.mp4 -y").unwrap_err();
    assert!(error.contains("51"), "{error}");
}
