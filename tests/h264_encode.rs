//! Our own H.264 encoder, judged by decoders.
//!
//! Every clip is made here. The main question is always the same: does a
//! decoder show exactly the picture the encoder says it will? With
//! `--features reference-decoder` openh264 has to agree too, on streams without B
//! pictures.

use std::time::Duration;

use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::codec::h264_encode::{
    Effort, H264Encoder, H264Settings, Limit, Profile, RateControl, Statistics,
};
use lite_encoder::media::{Codec, Colour, Decoder, Encoder, Frame, Packet, PixelAspect};

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Normal, Effort::Slow];

/// What decides the syntax of the stream: the profile, and whether it has
/// CABAC.
const SYNTAXES: [(Profile, bool); 4] = [
    (Profile::Baseline, false),
    (Profile::Main, true),
    (Profile::High, false),
    (Profile::High, true),
];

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
fn settings(qp: u8, effort: Effort) -> H264Settings {
    H264Settings { rate: RateControl::Quantizer(qp), effort, ..H264Settings::default() }
}

fn quality(number: f32) -> H264Settings {
    H264Settings { rate: RateControl::Quality { number, limit: None }, ..H264Settings::default() }
}

fn bit_rate(average: u64, limit: Option<Limit>) -> H264Settings {
    H264Settings { rate: RateControl::Bitrate { average, limit }, ..H264Settings::default() }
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

fn encode(clip: &[Frame], settings: H264Settings) -> Encoded {
    let mut encoder =
        H264Encoder::new(clip[0].width, clip[0].height, (25, 1), settings).expect("encoder");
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
        _ if settings.profile == Profile::Baseline || settings.keyframe_interval < 3 => 0,
        None | Some(3) => 2,
        Some(b_pictures) => usize::from(b_pictures > 0),
    };
    shown.sort_by_key(|frame| frame.pts);
    Encoded { packets, shown, statistics: encoder.statistics(), late }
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
        frames.extend(decoded);
        assert!(frames.len() + encoded.late > index, "{what}: too few pictures after access unit {index}");
    }
    frames.extend(decoder.flush().expect("flush"));
    same(&frames, &encoded.shown, &format!("{what}, our decoder"));
    // It gives up on B pictures, x264's as well.
    #[cfg(feature = "reference-decoder")]
    if encoded.statistics.b_pictures == 0 {
        check_openh264(&units, encoded, what);
    }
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
    let clip = busy_clip((144, 96), 4);
    for (profile, cabac) in SYNTAXES {
        for effort in EFFORTS {
            for (qp, b_pictures) in [0, 10, 26, 40, 51].into_iter().flat_map(|qp| [(qp, Some(0)), (qp, None)]) {
                let settings = H264Settings { profile, cabac, b_pictures, ..settings(qp, effort) };
                let what = format!("{profile:?}, CABAC {cabac}, {effort:?} at QP {qp}, B pictures {b_pictures:?}");
                check(&encode(&clip, settings), &what);
            }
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
        assert_eq!((s.idr_pictures, s.p_pictures + s.b_pictures), (1, 7));
        used.skipped += s.skipped;
        used.direct += s.direct;
        used.inter_16x16 += s.inter_16x16;
        used.inter_16x8 += s.inter_16x8;
        used.inter_8x16 += s.inter_8x16;
        used.inter_8x8 += s.inter_8x8;
        used.intra_16x16 += s.intra_16x16;
        used.intra_4x4 += s.intra_4x4;
        used.intra_8x8 += s.intra_8x8;
        used.wide += s.wide;
        used.pcm += s.pcm;
    }
    let inter = [used.inter_16x16, used.inter_16x8, used.inter_8x16, used.inter_8x8];
    let intra = [used.intra_16x16, used.intra_4x4, used.intra_8x8];
    let types = [&[used.skipped, used.direct, used.wide - used.intra_8x8][..], &inter, &intra].concat();
    assert!(types.iter().all(|&count| count > 20), "{used:?}");
}

#[test]
fn every_even_size_works() {
    for size in [(16, 16), (18, 34), (2, 2), (176, 144), (350, 286)] {
        for b_pictures in [Some(0), None] {
            let settings = H264Settings { b_pictures, ..settings(28, Effort::Normal) };
            let encoded = encode(&busy_clip(size, 3), settings);
            assert_eq!((encoded.shown[0].width, encoded.shown[0].height), size);
            check(&encoded, &format!("{}x{}, B pictures {b_pictures:?}", size.0, size.1));
        }
    }
}

/// Long enough for `frame_num`, which has four bits, to start over twice.
#[test]
fn long_runs_of_p_pictures_decode() {
    let settings = H264Settings { b_pictures: Some(0), ..settings(30, Effort::Fast) };
    let encoded = encode(&busy_clip((64, 48), 40), settings);
    assert_eq!(encoded.packets.iter().filter(|packet| packet.keyframe).count(), 1);
    check(&encoded, "40 pictures");
}

/// The quantizer decides how good the picture is, and how large. The limits
/// lie just beside what was measured when this was written, so that a choice
/// that is legal but poor does not go unnoticed.
#[test]
fn quality_and_size_follow_the_quantizer() {
    let clip = busy_clip((176, 144), 8);
    for (b_pictures, limits) in [(0, LIMITS), (1, B_LIMITS)] {
        for (qp, least_db, most_bytes) in limits {
            let settings = H264Settings { b_pictures: Some(b_pictures), ..settings(qp, Effort::Normal) };
            let encoded = encode(&clip, settings);
            let (db, bytes) = (encoded.quality(&clip), encoded.bytes());
            assert!(db >= least_db && bytes <= most_bytes, "QP {qp}: {db:.2} dB, {bytes} bytes");
        }
    }
}

/// Quantizer, least luma PSNR in dB, and most bytes.
const LIMITS: [(u8, f64, usize); 4] =
    [(10, 51.3, 45_000), (20, 45.6, 19_900), (30, 38.7, 10_750), (40, 30.7, 5_750)];

/// The same with a B picture between any two others.
const B_LIMITS: [(u8, f64, usize); 4] =
    [(10, 51.1, 38_000), (20, 45.2, 18_300), (30, 38.0, 9_800), (40, 29.7, 5_300)];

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
        // Between two P pictures it goes further than a search follows.
        let encoded = encode(&clip, H264Settings { b_pictures: Some(0), ..settings(24, effort) });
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

/// A moving pattern that gets darker, in luma and in colour.
fn fading_clip(pictures: usize) -> Vec<Frame> {
    let fade = |index: usize| {
        let light = 1.0 - index as f64 * 0.06;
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

/// Main without CABAC and Baseline differ in weighted prediction only.
#[test]
fn a_fade_costs_little() {
    let clip = fading_clip(10);
    let size = |profile| {
        let settings =
            H264Settings { profile, cabac: false, b_pictures: Some(0), ..settings(26, Effort::Normal) };
        let encoded = encode(&clip, settings);
        check(&encoded, &format!("fade, {profile:?}"));
        (encoded.bytes(), encoded.quality(&clip))
    };
    let ((with, good), (without, plain)) = (size(Profile::Main), size(Profile::Baseline));
    assert!(with * 3 < without * 2, "{with} bytes, {without} without weights");
    assert!(good > plain - 0.1, "{good:.2} dB, {plain:.2} without weights");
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
    for (profile, cabac) in SYNTAXES {
        for effort in EFFORTS {
            let sizes = [1, 2, 3, 4].map(|references| {
                let (references, b_pictures) = (Some(references), Some(0));
                let settings = H264Settings { profile, cabac, references, b_pictures, ..settings(24, effort) };
                let encoded = encode(&clip, settings);
                check(&encoded, &format!("{settings:?}"));
                encoded.bytes()
            });
            let [one, two, three, four] = sizes;
            assert!(two * 10 < one * 9 && three * 100 < two * 83, "{profile:?}, {effort:?}: {sizes:?}");
            assert!(four < three + three / 20, "{profile:?}, {effort:?}: {sizes:?}");
        }
    }
}

/// The numbers of the pictures, in the order their packets come.
fn order(encoded: &Encoded) -> Vec<u128> {
    encoded.packets.iter().map(|packet| packet.pts.as_millis() / 40).collect()
}

/// B pictures are coded after the P picture that follows them, and the middle
/// one of three before the other two, which are predicted from it. How much
/// others depend on a picture is its `nal_ref_idc`.
#[test]
fn b_pictures_come_after_the_picture_that_follows_them() {
    let clip = busy_clip((64, 48), 10);
    let of = |b_pictures| H264Settings { b_pictures: Some(b_pictures), ..settings(30, Effort::Fast) };
    let orders = [
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [3, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
        ([0, 2, 1, 4, 3, 6, 5, 8, 7, 9], [3, 2, 0, 2, 0, 2, 0, 2, 0, 2]),
        ([0, 3, 1, 2, 6, 4, 5, 9, 7, 8], [3, 2, 0, 0, 2, 0, 0, 2, 0, 0]),
        ([0, 4, 2, 1, 3, 8, 6, 5, 7, 9], [3, 2, 1, 0, 0, 2, 1, 0, 0, 2]),
    ];
    for (b_pictures, (expected, needed)) in (0..).zip(orders) {
        let encoded = encode(&clip, of(b_pictures));
        check(&encoded, &format!("{b_pictures} B pictures"));
        assert_eq!(order(&encoded), expected);
        // The slice of an IDR picture comes after its parameter sets.
        let others: Vec<u8> = encoded.packets[1..].iter().map(|packet| packet.data[4] >> 5).collect();
        assert_eq!(others, needed[1..], "{b_pictures} B pictures");
        let between = needed.iter().filter(|&&needed| needed < 2).count();
        assert_eq!(encoded.statistics.b_pictures, between as u64);
    }
    // One picture at a time: every packet is that of its picture.
    let mut encoder = H264Encoder::new(64, 48, (25, 1), of(3)).expect("encoder");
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
        let settings = H264Settings { b_pictures: Some(3), ..quality(26.0) };
        let encoded = encode(&clip, H264Settings { effort, ..settings });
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

/// Every way of predicting from two sides, in every syntax.
#[test]
fn b_pictures_save_bits_and_decode() {
    let clip = even_clip(13);
    for (profile, cabac) in SYNTAXES.into_iter().filter(|&(profile, _)| profile != Profile::Baseline) {
        for (effort, references) in EFFORTS.into_iter().zip([1, 3, 2]) {
            let of = |b_pictures| {
                let settings = H264Settings {
                    profile,
                    cabac,
                    references: Some(references),
                    b_pictures: Some(b_pictures),
                    ..settings(20, effort)
                };
                let encoded = encode(&clip, settings);
                check(&encoded, &format!("{settings:?}"));
                encoded
            };
            let (plain, encoded) = (of(0), of(3));
            // The first picture is the same.
            let later = |encoded: &Encoded| encoded.bytes() - encoded.packets[0].data.len();
            let (without, with) = (later(&plain), later(&encoded));
            assert!(with * 100 < without * 96, "{with} bytes, {without} without B pictures");
            let (good, before) = (encoded.quality(&clip), plain.quality(&clip));
            assert!(good > before - 0.4, "{good:.2} dB, {before:.2} without B pictures");
            let s = encoded.statistics;
            let halves = [s.inter_16x8, s.inter_8x16, s.inter_8x8];
            assert!(effort == Effort::Fast || halves.iter().all(|&count| count > 10), "{s:?}");
            assert!(s.skipped > 10 && s.direct > 0 && s.inter_16x16 > 10, "{s:?}");
        }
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
        // The one before the next IDR picture is a P picture, and the one
        // before that a B picture.
        assert_eq!(packet.pts, clip[[0, 2, 1, 3, 5, 4, 6][index]].pts);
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
    let frame = busy_clip((350, 286), 1).remove(0);
    for (profile, numbers) in
        [(Profile::Baseline, [66, 0xc0]), (Profile::Main, [77, 0x40]), (Profile::High, [100, 0])]
    {
        let settings = H264Settings { profile, ..settings };
        let mut encoder = H264Encoder::new(350, 286, (30000, 1001), settings).expect("encoder");
        let extra = encoder.extra_data();
        assert!(avcc::is_avcc_record(&extra));
        assert_eq!(avcc::nal_length_size(&extra).expect("a length size"), 4);
        let sets = avcc::annexb_parameter_sets(&extra).expect("parameter sets");
        assert_eq!(extra[1..3], numbers, "{profile:?}");
        assert_eq!(extra[1..4], sets[5..8], "profile and level are repeated in the record");
        assert_eq!(extra[3], 13, "level 1.3 for 22 by 18 macroblocks at 29.97");
        // ISO/IEC 14496-15, 5.3.3.1.2: High adds the sample format.
        let format = extra.ends_with(&[0xfd, 0xf8, 0xf8, 0]);
        assert_eq!(format, profile == Profile::High, "{profile:?}");

        let packet = encoder.encode(&frame).expect("encode");
        let unit = avcc::access_unit_to_annexb(&packet.data, 4).expect("NAL lengths");
        assert!(unit.starts_with(&sets), "the stream repeats them");

        // What the crate's own reader makes of them.
        assert_eq!(annexb::sps_dimensions(&sets), Some((350, 286)));
        assert_eq!(annexb::sps_colour(&sets), settings.colour);
        assert_eq!(annexb::sps_pixel_aspect(&sets), settings.pixel_aspect);
        assert_eq!(annexb::sps_frame_rate(&sets), Some(30));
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
        H264Settings { references: Some(1), b_pictures: Some(1), ..quality(24.0) },
        H264Settings { b_pictures: Some(0), ..quality(24.0) },
        H264Settings { references: Some(3), b_pictures: Some(3), ..quality(32.0) },
        H264Settings { effort: Effort::Slow, ..quality(35.0) },
        H264Settings { cabac: false, ..quality(24.0) },
        H264Settings { profile: Profile::Baseline, ..limited },
        limited,
        // Pictures that are coded again, because macroblocks got too long.
        settings(0, Effort::Fast),
        // Every picture stands alone, or hardly anything fits.
        H264Settings { keyframe_interval: 1, ..quality(30.0) },
        bit_rate(5_000, Some(Limit { max_rate: 5_000, buffer: 3_000 })),
    ];
    let scenes: Vec<Frame> = three_scenes().into_iter().skip(5).step_by(3).collect();
    let patches = patchwork(6);
    // One row, one column, and sizes that end inside a macroblock.
    let shapes = [(96, 16), (16, 96), (34, 50)].map(|size| busy_clip(size, 3));
    let run = |clip: &[Frame], settings: H264Settings, threads: usize| {
        encode(clip, H264Settings { threads, ..settings })
    };
    for settings in all {
        for clip in [&patches, &scenes].into_iter().chain(&shapes) {
            let alone = run(clip, settings, 1);
            check(&alone, &format!("{settings:?}"));
            for threads in [2, 3, 8, 0] {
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
    let run = |settings: H264Settings| {
        let mut encoder = H264Encoder::new(320, 240, (25, 1), settings).expect("encoder");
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
        let [alone, together] = [1, 4].map(|threads| run(H264Settings { threads, ..settings }));
        assert!(alone.iter().zip(&together).all(|(a, b)| a.data == b.data), "{settings:?}");
    }
    let alone = run(H264Settings { threads: 1, ..quality(26.0) });
    let mut times: Vec<_> = alone.iter().map(|packet| packet.pts).collect();
    assert_eq!(times[7], clip[7].pts);
    times.sort();
    assert_eq!(times, clip.iter().map(|frame| frame.pts).collect::<Vec<_>>());
    assert!(alone[7].keyframe);
    let same = |packets: &[Packet]| {
        packets.len() == alone.len() && packets.iter().zip(&alone).all(|(a, b)| a.data == b.data && a.pts == b.pts)
    };
    for threads in [2, 5] {
        let settings = H264Settings { threads, ..quality(26.0) };
        assert!(H264Encoder::new(320, 240, (25, 1), settings).expect("encoder").delay() > 0);
        assert!(same(&run(settings)), "{threads} threads");
    }
    // With bits to watch, only B pictures make a delay.
    let limited = bit_rate(150_000, Some(Limit { max_rate: 200_000, buffer: 40_000 }));
    for b_pictures in [0, 3] {
        let settings = H264Settings { threads: 4, b_pictures: Some(b_pictures), ..limited };
        let encoder = H264Encoder::new(320, 240, (25, 1), settings);
        assert_eq!(encoder.expect("encoder").delay(), b_pictures.into());
    }
}

/// Some pictures take more than the level allows, spec A.3.1, and have to be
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
    let settings = H264Settings { effort: Effort::Fast, ..quality(1.0) };
    let alone = encode(&clip, H264Settings { threads: 1, ..settings });
    check(&alone, "one thread");
    assert!(alone.statistics.repeated > 1, "{:?}", alone.statistics);
    for threads in [2, 6] {
        let together = encode(&clip, H264Settings { threads, ..settings });
        assert_eq!(alone.statistics, together.statistics, "{threads} threads");
        assert!(alone.packets.iter().zip(&together.packets).all(|(a, b)| a.data == b.data));
        same(&together.shown, &alone.shown, &format!("{threads} threads"));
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
fn decoders_follow_a_quantizer_that_changes() {
    let clip = patchwork(3);
    let mut used = Statistics::default();
    for (profile, cabac) in SYNTAXES {
        for number in [0.0, 4.5, 14.3, 23.0, 33.0, 51.0] {
            for effort in [Effort::Fast, Effort::Normal] {
                let settings = H264Settings { profile, cabac, effort, ..quality(number) };
                let encoded = encode(&clip, settings);
                check(&encoded, &format!("{profile:?}, CABAC {cabac}, {effort:?}, quality {number}"));
                used.pcm += encoded.statistics.pcm;
                used.skipped += encoded.statistics.skipped;
            }
        }
    }
    assert!(used.pcm > 20 && used.skipped > 20, "{used:?}");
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
    for average in [60_000, 150_000, 500_000] {
        let encoded = encode(&clip, H264Settings { effort: Effort::Fast, ..bit_rate(average, None) });
        check(&encoded, &format!("{average} bits per second"));
        let real = encoded.bytes() as f64 * 8.0 / 4.0;
        let off = real / average as f64 - 1.0;
        assert!(off.abs() < 0.1, "{real:.0} instead of {average}");
    }
}

#[test]
fn the_buffer_never_runs_empty() {
    let clip = three_scenes();
    for (max_rate, buffer) in [(160_000, 160_000), (160_000, 40_000), (25_000, 12_000), (5_000, 3_000)] {
        let limit = Limit { max_rate, buffer };
        for rate in [
            RateControl::Bitrate { average: max_rate, limit: Some(limit) },
            RateControl::Bitrate { average: max_rate / 2, limit: Some(limit) },
            RateControl::Quality { number: 20.0, limit: Some(limit) },
        ] {
            for profile in [Profile::Baseline, Profile::High] {
                let settings = H264Settings { rate, profile, effort: Effort::Fast, ..quality(0.0) };
                let encoded = encode(&clip, settings);
                let low = lowest_buffer(&encoded, limit);
                let s = encoded.statistics;
                assert!(low >= 0.0 && s.too_large == 0, "{rate:?}, {profile:?}: down to {low:.3}, {s:?}");
                check(&encoded, &format!("{rate:?}, {profile:?}"));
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
    let (low, s) = run(20_000, 5_000);
    assert!(low >= 0.0 && s.blank > 0 && s.too_large == 0, "{low}, {s:?}");
    // Not even the parameter sets fit into 200 bits.
    let (low, s) = run(1_000, 200);
    assert!(low < 0.0 && s.too_large > 0, "{low}, {s:?}");
}

/// Samples beyond the width, in the stride, must not matter.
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
            let encoded = encode(&clip, H264Settings { rate, keyframe_interval: 2, ..H264Settings::default() });
            check(&encoded, &format!("{rate:?}"));
            assert!(encoded.statistics.too_large > 0, "{rate:?}");
        }
    }
}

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
        for (qp, (profile, cabac)) in [0, 1, 6, 12].into_iter().flat_map(|qp| SYNTAXES.map(|s| (qp, s))) {
            let encoded = encode(&clip, H264Settings { profile, cabac, ..settings(qp, effort) });
            check(&encoded, &format!("noise, {profile:?}, {effort:?} at QP {qp}"));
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

/// Baseline and Main do not allow raw samples of 0, spec A.2.1 and A.2.2; High
/// does. They become 1, and the reconstruction has to know.
#[test]
fn raw_samples_are_never_zero_where_that_is_forbidden() {
    let mut random = Random(12);
    let clip: Vec<Frame> = (0..2)
        .map(|index| picture((64, 48), index, |_, _, _| (random.next() >> 9 & 1) as u8 * 255))
        .collect();
    for (profile, cabac) in SYNTAXES {
        let settings = H264Settings { profile, cabac, ..settings(0, Effort::Normal) };
        let encoded = encode(&clip, settings);
        check(&encoded, &format!("black and white, {profile:?}"));
        assert_eq!(encoded.statistics.pcm, 24, "{profile:?}: {:?}", encoded.statistics);
        let least = if profile == Profile::High { 0 } else { 1 };
        let samples = encoded.shown.iter().flat_map(|frame| frame.planes.iter().flatten());
        assert_eq!(samples.min(), Some(&least), "{profile:?}");
    }
}

/// Levels that are all about as large take many decisions and few bits. A
/// decoder is only prepared for so many per byte, spec 7.4.2.10, and the
/// encoder has to fill up with `cabac_zero_word`s.
#[test]
fn a_picture_of_many_decisions_ends_in_zero_words() {
    let mut random = Random(3);
    // A 4x4 block whose coefficients are all about 14 steps of QP 16.
    let wave = |k: usize, x: usize| {
        let scale = if k == 0 { 0.5 } else { 0.5f64.sqrt() };
        scale * ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 8.0).cos()
    };
    let (width, height) = (96, 80);
    let mut samples = vec![0.0; width * height];
    for block in 0..width * height / 16 {
        let (left, top) = (block % (width / 4) * 4, block / (width / 4) * 4);
        for k in 0..16 {
            let level = if random.next() >> 9 & 1 == 0 { 14.0 } else { -14.0 } * 4.0;
            for i in 0..16 {
                samples[(top + i / 4) * width + left + i % 4] +=
                    level * wave(k % 4, i % 4) * wave(k / 4, i / 4);
            }
        }
    }
    let clip = [picture((width as u32, height as u32), 0, |plane, x, y| match plane {
        0 => (128.0 + samples[y as usize * width + x as usize]).clamp(0.0, 255.0) as u8,
        _ => 128,
    })];
    let encoded = encode(&clip, settings(16, Effort::Fast));
    check(&encoded, "many decisions");
    let data = &encoded.packets[0].data;
    assert!(data.ends_with(&[0, 0, 3, 0, 0, 3]), "{} bytes, {:?}", data.len(), encoded.statistics);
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
    for references in [0, 5] {
        let settings = H264Settings { references: Some(references), ..good };
        assert!(new(16, 16, (25, 1), settings).contains("reference pictures"));
    }
    let settings = H264Settings { b_pictures: Some(4), ..good };
    assert!(new(16, 16, (25, 1), settings).contains("B pictures"));
    let never = H264Settings { keyframe_interval: 0, ..good };
    assert!(new(16, 16, (25, 1), never).contains("keyframe interval"));
    for number in [-0.1, 51.1, f32::NAN, f32::INFINITY] {
        assert!(new(16, 16, (25, 1), quality(number)).contains("quality"), "{number}");
    }
    assert!(new(16, 16, (25, 1), bit_rate(0, None)).contains("bit rate of 0"));
    for (max_rate, buffer) in [(0, 1000), (1000, 0)] {
        let limit = Some(Limit { max_rate, buffer });
        assert!(new(16, 16, (25, 1), bit_rate(500, limit)).contains("nothing fits"));
        let rate = RateControl::Quality { number: 23.0, limit };
        assert!(new(16, 16, (25, 1), H264Settings { rate, ..good }).contains("nothing fits"));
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
