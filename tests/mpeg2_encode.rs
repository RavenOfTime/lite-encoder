//! Our own encoder for MPEG-2 and MPEG-1 video, judged by our decoder.
//!
//! Every clip is made here. The main question is always the same: does the
//! decoder show exactly the picture the encoder says it will?

use std::time::Duration;

use lite_encoder::codec::h264::scan::Scan;
use lite_encoder::codec::mpeg2::bits::Bits;
use lite_encoder::codec::mpeg2::decoder::Frontend;
use lite_encoder::codec::mpeg2::header::{start, PictureHeader, PictureKind, Sequence};
use lite_encoder::codec::mpeg2::output::Shown;
use lite_encoder::codec::mpeg2::units::{access_units, units};
use lite_encoder::codec::mpeg2_encode::{Limit, Mpeg2Encoder, Mpeg2Settings, Rate};
use lite_encoder::media::{Codec, Encoder, Frame, Packet, PixelAspect};

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// A number from 0 to `end`, without `end`.
    fn below(&mut self, end: u32) -> u32 {
        (self.next() >> 8) % end
    }
}

/// Picture number `index` of a clip at 25 pictures a second, from a function
/// that gives the sample of a plane (0 to 2) at a column and row.
fn picture(
    (width, height): (u32, u32),
    index: usize,
    sample: impl Fn(usize, i32, i32) -> u8,
) -> Frame {
    let plane = |plane: usize, width: u32, height: u32| -> Vec<u8> {
        let places = (0..height as i32).flat_map(|y| (0..width as i32).map(move |x| (x, y)));
        places.map(|(x, y)| sample(plane, x, y)).collect()
    };
    Frame {
        pts: Duration::from_millis(index as u64 * 40),
        width,
        height,
        planes: [
            plane(0, width, height),
            plane(1, width.div_ceil(2), height.div_ceil(2)),
            plane(2, width.div_ceil(2), height.div_ceil(2)),
        ],
        strides: [width as usize, width.div_ceil(2) as usize, width.div_ceil(2) as usize],
        concealed_macroblocks: 0,
    }
}

/// A clip with something for every tool: stripes that drift by fractions of a
/// sample, a box that leaves the picture on the left, noise that never repeats,
/// a still corner, and an object that appears halfway.
fn busy_clip(size: (u32, u32), pictures: usize, seed: u32) -> Vec<Frame> {
    let mut random = Random(seed | 1);
    let noise: Vec<u8> = (0..4096).map(|_| (random.next() >> 9) as u8).collect();
    let speed = random.below(9) as i32 - 4;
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
                if inside(30 - 6 * t, 5 + t, 27) {
                    let (u, v) = (x + 6 * t, y - t);
                    return (60 + shift + ((u * 7) ^ (v * 5)) % 64) as u8;
                }
                if index > pictures / 2 && inside(26, 40, 30) {
                    return (128 + ((x + y) % 11) * 9 - shift) as u8;
                }
                if inside(96, 8, 24) {
                    return noise[((x * 67 + y * 131 + t * 977) & 4095) as usize];
                }
                if inside(0, 64, 40) {
                    return (40 + x + y / 2 + shift) as u8;
                }
                let drift = (4 * x + 4 * y + speed * t) as f64 / 4.0;
                (90.0 + (drift * 0.35).sin() * 25.0 + f64::from(x + 2 * y) * 0.2 + f64::from(shift))
                    as u8
            })
        })
        .collect()
}

fn scale(scale: u8) -> Mpeg2Settings {
    Mpeg2Settings { rate: Rate::Scale(scale), ..Mpeg2Settings::default() }
}

fn encoder_for(clip: &[Frame], settings: Mpeg2Settings) -> Mpeg2Encoder {
    let settings = Mpeg2Settings { keeps_pictures: true, ..settings };
    Mpeg2Encoder::new(clip[0].width, clip[0].height, (25, 1), settings).unwrap()
}

/// The packets, and the pictures as the encoder has them, by their times.
fn encode(clip: &[Frame], settings: Mpeg2Settings) -> (Vec<Packet>, Vec<Frame>) {
    let mut encoder = encoder_for(clip, settings);
    let mut packets = Vec::new();
    for frame in clip {
        packets.extend(encoder.encode(frame).unwrap());
    }
    packets.extend(encoder.flush().unwrap());
    let mut pictures = encoder.take_pictures();
    pictures.sort_by_key(|picture| picture.pts);
    (packets, pictures)
}

fn decode(packets: &[Packet]) -> Vec<Frame> {
    decode_shown(packets).into_iter().map(|shown| shown.frame).collect()
}

fn decode_shown(packets: &[Packet]) -> Vec<Shown> {
    let mut decoder = Frontend::new().keep_chroma();
    let mut shown = Vec::new();
    for packet in packets {
        shown.extend(decoder.decode_shown(&packet.data, packet.pts).unwrap());
    }
    shown.extend(decoder.flush_shown().unwrap());
    shown
}

/// Pictures whose lines are by turns of two moments, made from twice as many. With
/// `is_lower_first`, the first of them has the second line, the fourth and so on.
fn interlaced(clip: &[Frame], is_lower_first: bool) -> Vec<Frame> {
    let pairs = clip.as_chunks::<2>().0.iter().enumerate();
    pairs
        .map(|(index, [first, second])| {
            let mut frame = first.clone();
            frame.pts = Duration::from_millis(index as u64 * 40);
            for (plane, second) in second.planes.iter().enumerate() {
                let stride = frame.strides[plane];
                let lines = frame.planes[plane].chunks_mut(stride).zip(second.chunks(stride));
                for (_, (to, from)) in lines.enumerate().filter(|(y, _)| (y % 2 == 0) == is_lower_first) {
                    to.copy_from_slice(from);
                }
            }
            frame
        })
        .collect()
}

/// The same pictures with as many lines of chroma as of luma. Every other one is a
/// little brighter.
fn with_all_chroma(clip: &[Frame]) -> Vec<Frame> {
    let mut clip = clip.to_vec();
    for frame in &mut clip {
        for plane in 1..3 {
            let lines = (0..frame.height as usize).flat_map(|y| {
                let line = &frame.planes[plane][y / 2 * frame.strides[plane]..][..frame.strides[plane]];
                line.iter().map(move |&sample| sample.saturating_add((y % 2 * 6) as u8))
            });
            frame.planes[plane] = lines.collect();
        }
    }
    clip
}

/// Encodes a clip, and checks that every picture comes back, at its time, as
/// the encoder has it.
fn encode_and_check(clip: &[Frame], settings: Mpeg2Settings) -> Vec<Packet> {
    let what = format!("{}x{} {settings:?}", clip[0].width, clip[0].height);
    let (packets, pictures) = encode(clip, settings);
    let shown = decode(&packets);
    assert_eq!((pictures.len(), shown.len()), (clip.len(), clip.len()), "{what}");
    for ((given, expected), shown) in clip.iter().zip(&pictures).zip(&shown) {
        assert_eq!((expected.pts, shown.pts), (given.pts, given.pts), "{what}");
        assert_eq!(shown.concealed_macroblocks, 0, "{what} at {:?}", given.pts);
        assert!(shown.planes == expected.planes, "{what} at {:?}", given.pts);
    }
    packets
}

fn bytes(packets: &[Packet]) -> usize {
    packets.iter().map(|packet| packet.data.len()).sum()
}

/// The mean squared difference of luma samples.
fn error(clip: &[Frame], shown: &[Frame]) -> f64 {
    let pairs = clip.iter().zip(shown).flat_map(|(a, b)| a.planes[0].iter().zip(&b.planes[0]));
    let (sum, count) = pairs.fold((0u64, 0u64), |(sum, count), (&a, &b)| {
        (sum + u64::from(a.abs_diff(b)).pow(2), count + 1)
    });
    sum as f64 / count as f64
}

fn header(packet: &Packet) -> PictureHeader {
    let picture = units(&packet.data).find(|unit| unit.code == start::PICTURE).unwrap();
    let mut header = PictureHeader::read(&packet.data[picture.start..picture.end]).unwrap();
    let extensions = units(&packet.data).filter(|unit| unit.code == start::EXTENSION);
    for unit in extensions {
        let mut bits = Bits::new(&packet.data[unit.start..unit.end]);
        // That of a picture, 6.3.10.
        if bits.read(4) == 8 {
            header.read_extension(&mut bits);
        }
    }
    header
}

fn kind(packet: &Packet) -> PictureKind {
    header(packet).kind
}

/// The numbers of the key pictures.
fn keys(packets: &[Packet]) -> Vec<u128> {
    let keys = packets.iter().filter(|packet| packet.keyframe);
    keys.map(|packet| packet.pts.as_millis() / 40).collect()
}

#[test]
fn the_decoder_shows_what_the_encoder_has() {
    let clip = busy_clip((144, 112), 10, 5);
    for is_mpeg1 in [false, true] {
        for b_pictures in [0, 1, 2, 4] {
            for number in [1, 5, 31] {
                encode_and_check(&clip, Mpeg2Settings { b_pictures, is_mpeg1, ..scale(number) });
            }
        }
    }
}

#[test]
fn any_settings_give_a_stream_that_decodes() {
    let mut random = Random(2026);
    for _ in 0..60 {
        let size = (1 + random.below(120), 1 + random.below(120));
        let is_mpeg1 = random.below(2) == 1;
        let mut clip = busy_clip(size, 2 + random.below(20) as usize, random.next());
        let mut scan = Scan::Progressive;
        if !is_mpeg1 && random.below(2) == 1 {
            let is_lower_first = random.below(2) == 1;
            scan = if is_lower_first { Scan::BottomFieldFirst } else { Scan::TopFieldFirst };
            clip = interlaced(&clip, is_lower_first);
        }
        let is_422 = !is_mpeg1 && random.below(3) == 0;
        if is_422 {
            clip = with_all_chroma(&clip);
        }
        let limit = Limit { max_rate: 400_000, buffer: 300_000 };
        let rate = match random.below(4) {
            0 => Rate::Average { bits: 20_000 + u64::from(random.below(300_000)), limit: None },
            1 => Rate::Average { bits: 200_000, limit: Some(limit) },
            _ => Rate::Scale(1 + random.below(31) as u8),
        };
        let has_limit = matches!(rate, Rate::Average { limit: Some(_), .. });
        let settings = Mpeg2Settings {
            is_mpeg1,
            scan,
            is_422,
            rate,
            has_even_scale: random.below(4) == 0,
            has_constant_rate: has_limit && random.below(2) == 1,
            keyframe_interval: 1 + random.below(20),
            b_pictures: random.below(5) as u8,
            has_closed_groups: random.below(2) == 1,
            threads: 1 + random.below(4) as usize,
            dc_precision: [None, Some(0), Some(1), Some(2)][random.below(4) as usize],
            ..Mpeg2Settings::default()
        };
        encode_and_check(&clip, settings);
    }
}

#[test]
fn threads_do_not_change_the_stream() {
    let clip = busy_clip((208, 208), 12, 9);
    for b_pictures in [0, 2] {
        for rate in [Rate::Scale(4), Rate::Average { bits: 500_000, limit: None }] {
            let with = |threads| {
                let settings =
                    Mpeg2Settings { rate, b_pictures, threads, ..Mpeg2Settings::default() };
                encode(&clip, settings).0.into_iter().map(|packet| packet.data).collect::<Vec<_>>()
            };
            let one = with(1);
            assert!(one == with(3) && one == with(0), "{b_pictures} {rate:?}");
        }
    }
}

#[test]
fn a_finer_scale_looks_better_and_takes_more() {
    let clip = busy_clip((144, 112), 10, 3);
    let results = [2, 4, 8, 16, 31].map(|number| {
        let (packets, pictures) = encode(&clip, scale(number));
        (bytes(&packets), error(&clip, &pictures))
    });
    for pair in results.windows(2) {
        assert!(pair[0].0 > pair[1].0 && pair[0].1 < pair[1].1, "{results:?}");
    }
    // About a twelfth of the square of a step, which is twice the scale.
    assert!(results[0].1 < 2.0, "{results:?}");
}

#[test]
fn key_pictures_come_in_time_and_when_asked_for() {
    let clip = busy_clip((96, 80), 20, 3);
    let settings = Mpeg2Settings { keyframe_interval: 6, b_pictures: 2, ..scale(5) };
    let packets = encode_and_check(&clip, settings.clone());
    let keys_at = keys(&packets);
    assert_eq!(keys_at[0], 0);
    assert!(keys_at.windows(2).all(|pair| pair[1] - pair[0] <= 6), "{keys_at:?}");
    for packet in &packets {
        assert_eq!(packet.keyframe, kind(packet) == PictureKind::Intra);
    }

    let mut encoder = encoder_for(&clip, Mpeg2Settings { keyframe_interval: 100, b_pictures: 2, ..scale(5) });
    let mut packets = Vec::new();
    for (index, frame) in clip.iter().enumerate() {
        let is_key = index == 8;
        let more = if is_key { encoder.encode_keyframe(frame) } else { encoder.encode(frame) };
        packets.extend(more.unwrap());
    }
    packets.extend(encoder.flush().unwrap());
    assert_eq!(keys(&packets), [0, 8]);
}

#[test]
fn a_new_scene_begins_with_a_key_picture() {
    let mut clip = busy_clip((144, 112), 9, 3);
    let size = (144, 112);
    clip.extend((9..18).map(|index| {
        picture(size, index, |plane, x, y| {
            (200 - 30 * plane as i32 - ((x * x + 3 * y * y) / 90 + 2 * index as i32) % 120) as u8
        })
    }));
    for b_pictures in [0, 2] {
        let packets = encode_and_check(&clip, Mpeg2Settings { b_pictures, ..scale(5) });
        assert_eq!(keys(&packets), [0, 9], "{b_pictures}");
    }
}

#[test]
fn b_pictures_come_after_what_they_need() {
    let clip = busy_clip((144, 112), 16, 3);
    let (packets, _) = encode(&clip, Mpeg2Settings { b_pictures: 2, ..scale(5) });
    let kinds: Vec<PictureKind> = packets.iter().map(kind).collect();
    assert!(kinds.contains(&PictureKind::Bidirectional), "{kinds:?}");
    // Every one of them is shown before the picture that was sent last.
    let mut latest = Duration::ZERO;
    for (packet, kind) in packets.iter().zip(&kinds) {
        assert_eq!(packet.pts < latest, *kind == PictureKind::Bidirectional);
        latest = latest.max(packet.pts);
    }
    // They pay for themselves.
    let (without, _) = encode(&clip, scale(5));
    assert!(without.iter().all(|packet| kind(packet) != PictureKind::Bidirectional));
    assert!(bytes(&packets) < bytes(&without), "{} {}", bytes(&packets), bytes(&without));
}

/// In an open group, B pictures are shown before the key picture that was sent
/// before them. In a closed one, everything after it can do without what was
/// before.
#[test]
fn a_closed_group_needs_nothing_before_it() {
    let clip = busy_clip((144, 112), 24, 3);
    let settings = Mpeg2Settings { keyframe_interval: 8, b_pictures: 2, ..scale(5) };
    let mut leading = [0; 2];
    for has_closed_groups in [false, true] {
        let (packets, pictures) = encode(&clip, Mpeg2Settings { has_closed_groups, ..settings.clone() });
        let mut key = Duration::ZERO;
        for (at, packet) in packets.iter().enumerate() {
            if packet.keyframe {
                key = packet.pts;
                let group = units(&packet.data).find(|unit| unit.code == start::GROUP).unwrap();
                // Behind 25 bits of time.
                let is_closed = packet.data[group.start + 3] & 0x40 != 0;
                let has_leading = packets[at + 1..].iter().take(4).any(|packet| packet.pts < key);
                assert_eq!(is_closed, !has_leading);
                // Whoever starts here sees the right pictures from this one on.
                let shown = decode(&packets[at..]);
                let from = shown.iter().position(|frame| frame.pts == key).unwrap();
                for (frame, picture) in shown[from..].iter().zip(&pictures[key.as_millis() as usize / 40..]) {
                    assert!(frame.pts == picture.pts && frame.planes == picture.planes);
                }
            }
            leading[usize::from(has_closed_groups)] += usize::from(packet.pts < key);
        }
    }
    assert!(leading[0] > 1 && leading[1] == 0, "{leading:?}");
}

/// The numbers of the pictures of a group say in which order they are shown.
#[test]
fn the_pictures_of_a_group_are_numbered() {
    let clip = busy_clip((96, 80), 30, 3);
    for has_closed_groups in [false, true] {
        let settings = Mpeg2Settings { keyframe_interval: 8, b_pictures: 3, has_closed_groups, ..scale(5) };
        let (packets, _) = encode(&clip, settings);
        for group in packets.chunk_by(|_, next| !next.keyframe) {
            let mut numbers: Vec<_> = group.iter().map(|packet| (packet.pts, header(packet).temporal_reference)).collect();
            numbers.sort();
            assert!(numbers.iter().enumerate().all(|(i, (_, number))| *number as usize == i), "{numbers:?}");
        }
    }
}

#[test]
fn a_still_picture_takes_next_to_nothing() {
    let still = busy_clip((144, 112), 1, 3).remove(0);
    let clip: Vec<Frame> = (0..10)
        .map(|index| Frame { pts: Duration::from_millis(index * 40), ..still.clone() })
        .collect();
    for b_pictures in [0, 2] {
        let packets = encode_and_check(&clip, Mpeg2Settings { b_pictures, ..scale(3) });
        // Two macroblocks in each of seven slices, and the headers.
        let last = &packets[packets.len() - 1];
        assert!(last.data.len() < 85, "{} bytes", last.data.len());
    }
}

#[test]
fn a_bit_rate_is_kept() {
    let clip = busy_clip((144, 112), 150, 3);
    for (bits, b_pictures) in [(150_000, 0), (300_000, 2), (600_000, 0)] {
        let rate = Rate::Average { bits, limit: None };
        let packets =
            encode_and_check(&clip, Mpeg2Settings { rate, b_pictures, ..Mpeg2Settings::default() });
        let made = bytes(&packets) as f64 * 8.0 / 6.0;
        assert!((made / bits as f64 - 1.0).abs() < 0.06, "{made} instead of {bits}");
    }
}

/// A calm clip, and one that is noise from time to time, much more than what came
/// before lets expect.
fn calm_and_wild(size: (u32, u32), pictures: usize) -> [Vec<Frame>; 2] {
    let calm = busy_clip(size, pictures, 3);
    let mut random = Random(5);
    let noise: Vec<u8> = (0..65536).map(|_| (random.next() >> 9) as u8).collect();
    let mut wild = calm.clone();
    for (index, frame) in wild.iter_mut().enumerate().filter(|(index, _)| index % 40 > 34) {
        *frame = picture(size, index, |plane, x, y| {
            64 + noise[(x * 67 + y * 1931 + (index * 977 + plane * 77) as i32) as usize & 65535] / 2
        });
    }
    [calm, wild]
}

#[test]
fn a_buffer_never_runs_empty() {
    let clips = calm_and_wild((144, 112), 100);
    // The second one is so small that a picture of noise has no room in it.
    for (max_rate, buffer, bits) in [(300_000, 150_000, 250_000), (100_000, 33_000, 90_000)] {
        let limit = Limit { max_rate, buffer };
        for (clip, b_pictures) in clips.iter().flat_map(|clip| [(clip, 0), (clip, 2)]) {
            let rate = Rate::Average { bits, limit: Some(limit) };
            let settings = Mpeg2Settings { rate, b_pictures, ..Mpeg2Settings::default() };
            let packets = encode_and_check(clip, settings.clone());
            // What the header says is what a player goes by.
            let fields = &packets[0].data[10..12];
            let size = f64::from(u16::from_be_bytes([fields[0], fields[1]]) >> 3 & 0x3ff) * 16_384.0;
            assert!(size <= buffer as f64);
            let mut fill = 0.9 * size;
            for packet in &packets {
                fill -= packet.data.len() as f64 * 8.0;
                assert!(fill >= 0.0, "{fill} at {:?} with {b_pictures}", packet.pts);
                fill = (fill + max_rate as f64 / 25.0).min(size);
            }
            let mut encoder = encoder_for(clip, settings);
            clip.iter().for_each(|frame| drop(encoder.encode(frame).unwrap()));
            encoder.flush().unwrap();
            assert_eq!(encoder.too_large(), 0);
        }
    }
}

/// A stream with a constant rate brings the same number of bits in every second, and
/// each picture says when its first ones have to be there.
#[test]
fn a_constant_rate_is_the_same_all_the_time() {
    let clips = calm_and_wild((144, 112), 100);
    // One rate that the clip needs, and one that is far more.
    for (max_rate, buffer) in [(250_000u64, 163_840u64), (2_000_000, 327_680), (150_000, 327_680)] {
        for (clip, is_mpeg1) in clips.iter().flat_map(|clip| [(clip, true), (clip, false)]) {
            let limit = Limit { max_rate, buffer };
            let settings = Mpeg2Settings {
                rate: Rate::Average { bits: max_rate, limit: Some(limit) },
                has_constant_rate: true,
                b_pictures: 2,
                is_mpeg1,
                ..Mpeg2Settings::default()
            };
            let packets = encode_and_check(clip, settings);
            let what = format!("{max_rate} {is_mpeg1}");
            // Bits that came since the first one, and when each picture is decoded.
            let (mut came, mut start) = (0, None);
            for (number, packet) in packets.iter().enumerate() {
                let picture = units(&packet.data).find(|unit| unit.code == start::PICTURE).unwrap();
                let first = came + 8 * picture.start as u64;
                let fields = &packet.data[picture.start..];
                let delay = u32::from_be_bytes([fields[0], fields[1], fields[2], fields[3]]) >> 3 & 0xffff;
                let delay = f64::from(delay) / 90_000.0;
                assert!(delay > 0.0 && delay < 0.7282, "{what}");
                // By the delay, the picture is decoded that long after its start code.
                let due = first as f64 / max_rate as f64 + delay;
                let begin = *start.get_or_insert(due) + number as f64 / 25.0;
                assert!((due - begin).abs() < 5e-5, "{what}: picture {number} at {due} and not {begin}");
                came += 8 * packet.data.len() as u64;
                // All of it is there by then, and there never is too much.
                assert!(came as f64 <= due * max_rate as f64, "{what}: picture {number} is late");
                let held = (due + 0.04) * max_rate as f64 - came as f64;
                assert!(held <= buffer as f64 + 100.0, "{what}: {held} bits after picture {number}");
            }
            let zeros = packets.iter().any(|packet| packet.data.windows(64).any(|part| part == [0; 64]));
            assert_eq!(zeros, max_rate == 2_000_000, "{what}");
        }
    }
}

/// At a bit rate, smooth parts of a picture get more bits than they would by the size of
/// the error alone, and busy ones fewer.
#[test]
fn errors_are_where_they_are_hard_to_see() {
    let mut random = Random(9);
    let noise: Vec<u8> = (0..65536).map(|_| (random.next() >> 9) as u8).collect();
    let clip: Vec<Frame> = (0..25)
        .map(|index| {
            picture((160, 128), index, |plane, x, y| {
                let noise = i32::from(noise[(x * 67 + y * 1931 + (index * 31 + plane) as i32) as usize & 65535]);
                // Faint waves to the left, and noise to the right.
                let waves = (f64::from(x + 2 * y + index as i32) * 0.4).sin() * 5.0;
                if plane == 0 && x >= 80 { (70 + noise / 2) as u8 } else { (120.0 + waves) as u8 }
            })
        })
        .collect();
    let left_and_right = |has_even_scale| {
        let rate = Rate::Average { bits: 1_200_000, limit: None };
        let settings = Mpeg2Settings { rate, has_even_scale, ..Mpeg2Settings::default() };
        let packets = encode_and_check(&clip, settings);
        let mut sums = [0u64; 2];
        for (given, shown) in clip.iter().zip(&decode(&packets)) {
            for (at, (a, b)) in given.planes[0].iter().zip(&shown.planes[0]).enumerate() {
                sums[usize::from(at % 160 >= 80)] += u64::from(a.abs_diff(*b)).pow(2);
            }
        }
        sums
    };
    let (even, uneven) = (left_and_right(true), left_and_right(false));
    assert!(uneven[0] * 4 < even[0] * 3 && uneven[1] > even[1], "{even:?} {uneven:?}");
}

/// Fields of different moments are coded apart where something moves, and that is what
/// the headers say. Otherwise they are the same as for whole pictures.
#[test]
fn interlaced_pictures_use_their_fields() {
    let both = busy_clip((144, 112), 24, 11);
    // Something that moves by three samples from each field to the next.
    let pan: Vec<Frame> = (0..16)
        .map(|index| {
            picture((144, 112), index, |plane, x, y| {
                let (x, y) = if plane == 0 { (x, y) } else { (2 * x, 2 * y) };
                let (x, y) = (f64::from(x + 3 * index as i32), f64::from(y));
                (120.0 + 50.0 * (x * 0.7 + y * 0.02).sin() + 30.0 * (x * 0.11 + y * 0.2).sin()) as u8
            })
        })
        .collect();
    for (is_lower_first, scan) in [(false, Scan::TopFieldFirst), (true, Scan::BottomFieldFirst)] {
        let clip = interlaced(&both, is_lower_first);
        for b_pictures in [0, 2] {
            let settings = |scan| Mpeg2Settings { scan, b_pictures, ..scale(3) };
            let packets = encode_and_check(&clip, settings(scan));
            let whole = encode_and_check(&clip, settings(Scan::Progressive));
            let pan = interlaced(&pan, is_lower_first);
            let sizes = [scan, Scan::Progressive].map(|scan| bytes(&encode_and_check(&pan, settings(scan))));
            assert!(sizes[0] * 20 < sizes[1] * 19, "{sizes:?}");
            for shown in decode_shown(&packets) {
                assert_eq!(shown.scan, scan);
            }
            assert!(decode_shown(&whole).iter().all(|shown| shown.scan == Scan::Progressive));
            let sequence = Sequence::find(&packets[0].data).unwrap();
            assert!(!sequence.is_progressive);
            for picture in packets.iter().map(header) {
                assert!(!picture.is_frame_only && !picture.is_progressive && picture.has_alternate_scan);
                assert_eq!(picture.top_field_first, !is_lower_first);
            }
            assert!(whole.iter().map(header).all(|picture| picture.is_frame_only && picture.is_progressive));
        }
    }
    // Where nothing moves there is nothing to gain, and only the order of the levels
    // to lose.
    let still = vec![both[0].clone(); 8];
    let sizes = [Scan::Progressive, Scan::TopFieldFirst].map(|scan| {
        bytes(&encode(&still, Mpeg2Settings { scan, ..scale(3) }).0)
    });
    assert!(sizes[1] * 5 < sizes[0] * 6, "{sizes:?}");
}

#[test]
fn chroma_can_have_all_lines() {
    let clip = with_all_chroma(&busy_clip((144, 112), 10, 7));
    for (scan, b_pictures) in [(Scan::Progressive, 0), (Scan::TopFieldFirst, 2)] {
        let settings = Mpeg2Settings { is_422: true, scan, b_pictures, ..scale(3) };
        let packets = encode_and_check(&clip, settings);
        assert_eq!(Sequence::find(&packets[0].data).unwrap().chroma_format, 2);
        // The profile for it, 8.1, which has the highest bit set.
        let extension = units(&packets[0].data).find(|unit| unit.code == start::EXTENSION).unwrap();
        assert_eq!(packets[0].data[extension.start] & 15, 8);
        for (given, shown) in clip.iter().zip(&decode(&packets)) {
            let off = given.planes[1].iter().zip(&shown.planes[1]).map(|(a, b)| u32::from(a.abs_diff(*b)));
            assert!(off.sum::<u32>() < 3 * given.planes[1].len() as u32);
        }
    }
}

/// Fast movement is no new scene, though it looks like one in small.
#[test]
fn fast_movement_gives_no_key_pictures() {
    let mut random = Random(4);
    let noise: Vec<u8> = (0..65536).map(|_| (random.next() >> 9) as u8).collect();
    let clip: Vec<Frame> = (0..10)
        .map(|index| {
            picture((320, 160), index, |plane, x, y| {
                // Patches of eight samples each way. They move by 28 samples.
                let x = (if plane == 0 { x } else { 2 * x } + 28 * index as i32) / 8;
                let y = if plane == 0 { y } else { 2 * y } / 8;
                64 + noise[(x * 67 + y * 1931 + plane as i32 * 977) as usize & 65535] / 2
            })
        })
        .collect();
    let packets = encode_and_check(&clip, Mpeg2Settings { b_pictures: 2, ..scale(4) });
    assert_eq!(keys(&packets), [0]);
}

/// The range of vectors grows with what moves.
#[test]
fn fast_movement_is_followed() {
    let mut random = Random(77);
    let noise: Vec<u8> = (0..1 << 16).map(|_| (random.next() >> 9) as u8).collect();
    // Faster by two samples with each picture, to 40 samples from one to the next.
    let at = |index: i32| (0..index).map(|i| (2 * i).min(40)).sum::<i32>();
    let clip: Vec<Frame> = (0..26)
        .map(|index| {
            picture((256, 96), index, |plane, x, y| {
                let step = if plane == 0 { 1 } else { 2 };
                let x = step * x + at(index as i32);
                noise[((x / 4) * 7 + (step * y / 4) * 4099) as usize & 0xffff]
            })
        })
        .collect();
    let packets = encode_and_check(&clip, Mpeg2Settings { keyframe_interval: 100, ..scale(6) });
    let [first, last] = [&packets[0], &packets[25]].map(|packet| packet.data.len());
    // A sixth of the picture is new each time.
    assert!(2 * last < first, "{last} of {first} bytes");
}

#[test]
fn the_headers_say_what_the_stream_is() {
    let clip = busy_clip((90, 58), 4, 3);
    // 4:3 for MPEG-2, which knows the shape of the picture, and the nearest of the
    // shapes of samples in MPEG-1.
    for (is_mpeg1, aspect) in [(false, (116, 135)), (true, (200, 219))] {
        let pixel_aspect = PixelAspect::new(aspect.0, aspect.1).unwrap();
        let settings = Mpeg2Settings { pixel_aspect, is_mpeg1, ..scale(5) };
        let encoder = encoder_for(&clip, settings.clone());
        assert_eq!(encoder.codec(), if is_mpeg1 { Codec::Mpeg1Video } else { Codec::Mpeg2Video });
        let told = encoder.extra_data();
        let packets = encode_and_check(&clip, settings);
        assert!(packets[0].data.starts_with(&told));
        let sequence = Sequence::find(&told).unwrap();
        assert_eq!((sequence.width, sequence.height), (90, 58));
        assert_eq!((sequence.frame_rate(), sequence.is_mpeg1), (Some((25, 1)), is_mpeg1));
        let told = sequence.pixel_aspect();
        let shape = |aspect: PixelAspect| f64::from(aspect.width()) / f64::from(aspect.height());
        assert!((shape(told) / shape(pixel_aspect) - 1.0).abs() < 0.01, "{told:?}");

        // One picture in every packet, as the stream is cut without a container.
        let whole: Vec<u8> = packets.iter().flat_map(|packet| packet.data.iter().copied()).collect();
        let units = access_units(&whole);
        assert_eq!(units.len(), packets.len());
        assert!(units.iter().zip(&packets).all(|(unit, packet)| *unit == &packet.data[..]));
    }
}

#[test]
fn what_cannot_be_encoded_is_refused() {
    let new = |width, height, rate, settings| Mpeg2Encoder::new(width, height, rate, settings);
    let mpeg1 = Mpeg2Settings { is_mpeg1: true, ..scale(4) };
    assert!(new(0, 48, (25, 1), scale(4)).is_err());
    assert!(new(4096, 48, (25, 1), scale(4)).is_err());
    assert!(new(4112, 48, (25, 1), scale(4)).is_ok());
    assert!(new(4112, 48, (25, 1), mpeg1.clone()).is_err());
    assert!(new(16384, 48, (25, 1), scale(4)).is_err());
    assert!(new(64, 48, (0, 1), scale(4)).is_err());
    assert!(new(64, 48, (25, 0), scale(4)).is_err());
    assert!(new(64, 48, (25, 1), scale(0)).is_err());
    assert!(new(64, 48, (25, 1), scale(32)).is_err());
    // Only MPEG-2 has factors for the eight rates.
    assert!(new(64, 48, (15, 1), scale(4)).is_ok());
    assert!(new(64, 48, (15, 1), mpeg1.clone()).is_err());
    // And only MPEG-2 has fields and more lines of chroma.
    let fields = Mpeg2Settings { scan: Scan::TopFieldFirst, ..mpeg1.clone() };
    assert!(new(64, 48, (25, 1), fields).is_err());
    assert!(new(64, 48, (25, 1), Mpeg2Settings { is_422: true, ..mpeg1 }).is_err());
    assert!(new(64, 48, (7, 5), scale(4)).is_err());
    let nothing = Rate::Average { bits: 0, limit: None };
    let settings = Mpeg2Settings { rate: nothing, ..Mpeg2Settings::default() };
    assert!(new(64, 48, (25, 1), settings).is_err());
    // A constant rate is that of a limit.
    let rate = Rate::Average { bits: 100_000, limit: None };
    let settings = Mpeg2Settings { rate, has_constant_rate: true, ..Mpeg2Settings::default() };
    assert!(new(64, 48, (25, 1), settings).is_err());
    let mut encoder = new(64, 48, (25, 1), Mpeg2Settings { is_422: true, ..scale(4) }).unwrap();
    // It needs twice as much chroma.
    assert!(encoder.encode(&busy_clip((64, 48), 1, 3)[0]).is_err());
    let mut encoder = new(64, 48, (25, 1), scale(4)).unwrap();
    let other = busy_clip((48, 64), 1, 3);
    assert!(encoder.encode(&other[0]).is_err());
}
