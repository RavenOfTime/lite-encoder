//! Our own MPEG-4 Part 2 encoder, judged by our decoder.
//!
//! Every clip is made here. The main question is always the same: does the
//! decoder show exactly the picture the encoder says it will?

use std::time::Duration;

use lite_encoder::codec::mpeg2::units::units;
use lite_encoder::codec::mpeg4::decoder::Frontend;
use lite_encoder::codec::mpeg4::encoder::{Limit, Mpeg4Encoder, Mpeg4Settings, Rate};
use lite_encoder::codec::mpeg4::header::{start, PictureKind};
use lite_encoder::codec::mpeg4::units::access_units;
use lite_encoder::media::{Encoder, Frame, Packet, PixelAspect};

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
            plane(1, width / 2, height / 2),
            plane(2, width / 2, height / 2),
        ],
        strides: [width as usize, width as usize / 2, width as usize / 2],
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

fn scale(scale: u8) -> Mpeg4Settings {
    Mpeg4Settings { rate: Rate::Scale(scale), ..Mpeg4Settings::default() }
}

fn encoder_for(clip: &[Frame], settings: Mpeg4Settings) -> Mpeg4Encoder {
    let settings = Mpeg4Settings { keeps_pictures: true, ..settings };
    Mpeg4Encoder::new(clip[0].width, clip[0].height, (25, 1), settings).unwrap()
}

/// The packets, and the pictures as the encoder has them, by their times.
fn encode(clip: &[Frame], settings: Mpeg4Settings) -> (Vec<Packet>, Vec<Frame>) {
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

/// What a container keeps beside the packets.
fn headers(clip: &[Frame], settings: &Mpeg4Settings) -> Vec<u8> {
    encoder_for(clip, settings.clone()).extra_data()
}

fn decode(headers: &[u8], packets: &[Packet]) -> Vec<Frame> {
    let mut decoder = Frontend::new();
    decoder.configure(headers);
    let mut frames = Vec::new();
    for packet in packets {
        frames.extend(decoder.decode_packet(&packet.data, packet.pts).unwrap());
    }
    frames.extend(decoder.flush_shown().unwrap().into_iter().map(|shown| shown.frame));
    frames
}

/// Encodes a clip, and checks that every picture comes back, at its time, as
/// the encoder has it.
fn encode_and_check(clip: &[Frame], settings: Mpeg4Settings) -> Vec<Packet> {
    let what = format!("{}x{} {settings:?}", clip[0].width, clip[0].height);
    let headers = headers(clip, &settings);
    let (packets, pictures) = encode(clip, settings);
    let shown = decode(&headers, &packets);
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

/// I, P or B, from the two bits after the start code of a picture.
fn kind(packet: &Packet) -> PictureKind {
    let picture = units(&packet.data).find(|unit| unit.code == start::PICTURE).unwrap();
    match packet.data[picture.start] >> 6 {
        0 => PictureKind::Intra,
        1 => PictureKind::Predicted,
        _ => PictureKind::Bidirectional,
    }
}

/// The numbers of the key pictures.
fn keys(packets: &[Packet]) -> Vec<u128> {
    let keys = packets.iter().filter(|packet| packet.keyframe);
    keys.map(|packet| packet.pts.as_millis() / 40).collect()
}

#[test]
fn the_decoder_shows_what_the_encoder_has() {
    let clip = busy_clip((144, 112), 10, 5);
    for b_pictures in [0, 1, 2, 4] {
        for number in [1, 5, 31] {
            for has_quarter_samples in [false, true] {
                let settings = Mpeg4Settings { b_pictures, has_quarter_samples, ..scale(number) };
                encode_and_check(&clip, settings);
            }
        }
    }
}

#[test]
fn any_settings_give_a_stream_that_decodes() {
    let mut random = Random(2026);
    for _ in 0..40 {
        let size = (2 + 2 * random.below(60), 2 + 2 * random.below(60));
        let clip = busy_clip(size, 1 + random.below(12) as usize, random.next());
        let limit = Limit { max_rate: 400_000, buffer: 300_000 };
        let rate = match random.below(4) {
            0 => Rate::Average { bits: 20_000 + u64::from(random.below(300_000)), limit: None },
            1 => Rate::Average { bits: 200_000, limit: Some(limit) },
            _ => Rate::Scale(1 + random.below(31) as u8),
        };
        let settings = Mpeg4Settings {
            rate,
            keyframe_interval: 1 + random.below(20),
            b_pictures: random.below(5) as u8,
            has_quarter_samples: random.below(2) == 1,
            threads: 1 + random.below(4) as usize,
            pixel_aspect: PixelAspect::SQUARE,
            is_like_xvid: random.below(2) == 1,
            ..Mpeg4Settings::default()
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
                    Mpeg4Settings { rate, b_pictures, threads, ..Mpeg4Settings::default() };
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
    let settings = Mpeg4Settings { keyframe_interval: 6, b_pictures: 2, ..scale(5) };
    let packets = encode_and_check(&clip, settings.clone());
    let keys_at = keys(&packets);
    assert_eq!(keys_at[0], 0);
    assert!(keys_at.windows(2).all(|pair| pair[1] - pair[0] <= 6), "{keys_at:?}");
    for packet in &packets {
        assert_eq!(packet.keyframe, kind(packet) == PictureKind::Intra);
    }

    let mut encoder = encoder_for(&clip, Mpeg4Settings { b_pictures: 2, ..scale(5) });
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
        let packets = encode_and_check(&clip, Mpeg4Settings { b_pictures, ..scale(5) });
        assert_eq!(keys(&packets), [0, 9], "{b_pictures}");
    }
}

#[test]
fn b_pictures_come_after_what_they_need() {
    let clip = busy_clip((144, 112), 16, 3);
    let (packets, _) = encode(&clip, Mpeg4Settings { b_pictures: 2, ..scale(5) });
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

#[test]
fn quarter_samples_pay_where_detail_moves_slowly() {
    let size = (144, 112);
    let clip: Vec<Frame> = (0..12)
        .map(|index| {
            picture(size, index, |plane, x, y| {
                // Three quarters of a sample to the right for each picture.
                let (x, y) = if plane == 0 { (x, y) } else { (2 * x, 2 * y) };
                let x = f64::from(x) - 0.75 * index as f64;
                (128.0 + 60.0 * (x * 1.9).sin() * (f64::from(y) * 0.7 + x * 0.3).cos()) as u8
            })
        })
        .collect();
    let settings = Mpeg4Settings { has_quarter_samples: true, ..scale(4) };
    let quarters = bytes(&encode_and_check(&clip, settings));
    let halves = bytes(&encode_and_check(&clip, scale(4)));
    assert!(4 * quarters < 3 * halves, "{quarters} and {halves}");
}

#[test]
fn a_still_picture_takes_next_to_nothing() {
    let still = busy_clip((144, 112), 1, 3).remove(0);
    let clip: Vec<Frame> = (0..10)
        .map(|index| Frame { pts: Duration::from_millis(index * 40), ..still.clone() })
        .collect();
    for b_pictures in [0, 2] {
        let packets = encode_and_check(&clip, Mpeg4Settings { b_pictures, ..scale(3) });
        // One bit for each of the 63 macroblocks and a header.
        let last = &packets[packets.len() - 1];
        assert!(last.data.len() < 24, "{} bytes", last.data.len());
    }
}

#[test]
fn a_bit_rate_is_kept() {
    let clip = busy_clip((144, 112), 150, 3);
    for (bits, b_pictures) in [(150_000, 0), (300_000, 2), (600_000, 0)] {
        let rate = Rate::Average { bits, limit: None };
        let packets =
            encode_and_check(&clip, Mpeg4Settings { rate, b_pictures, ..Mpeg4Settings::default() });
        let made = bytes(&packets) as f64 * 8.0 / 6.0;
        assert!((made / bits as f64 - 1.0).abs() < 0.06, "{made} instead of {bits}");
    }
}

#[test]
fn a_buffer_never_runs_empty() {
    let size = (144, 112);
    let calm = busy_clip(size, 100, 3);
    // Noise out of nowhere, much more than what came before it lets expect.
    let mut random = Random(5);
    let noise: Vec<u8> = (0..65536).map(|_| (random.next() >> 9) as u8).collect();
    let mut wild = calm.clone();
    for (index, frame) in wild.iter_mut().enumerate().filter(|(index, _)| index % 40 > 34) {
        *frame = picture(size, index, |plane, x, y| {
            64 + noise[(x * 67 + y * 1931 + (index * 977 + plane * 77) as i32) as usize & 65535] / 2
        });
    }
    let limit = Limit { max_rate: 300_000, buffer: 150_000 };
    for (clip, b_pictures) in [(&calm, 0), (&calm, 2), (&wild, 0), (&wild, 2)] {
        let rate = Rate::Average { bits: 250_000, limit: Some(limit) };
        let packets =
            encode_and_check(clip, Mpeg4Settings { rate, b_pictures, ..Mpeg4Settings::default() });
        let mut fill = limit.buffer as f64;
        for packet in &packets {
            fill -= packet.data.len() as f64 * 8.0;
            assert!(fill >= 0.0, "{fill} at {:?} with {b_pictures}", packet.pts);
            fill = (fill + limit.max_rate as f64 / 25.0).min(limit.buffer as f64);
        }
    }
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
    let packets = encode_and_check(&clip, scale(6));
    let [first, last] = [&packets[0], &packets[25]].map(|packet| packet.data.len());
    // A sixth of the picture is new each time.
    assert!(2 * last < first, "{last} of {first} bytes");
}

#[test]
fn the_headers_say_what_the_stream_is() {
    let clip = busy_clip((90, 58), 4, 3);
    let pixel_aspect = PixelAspect::new(64, 45).unwrap();
    let settings = Mpeg4Settings { pixel_aspect, is_like_xvid: true, ..scale(5) };
    let told = headers(&clip, &settings);
    let packets = encode_and_check(&clip, settings);
    let mut decoder = Frontend::new();
    decoder.configure(&told);
    let layer = decoder.layer().unwrap();
    assert_eq!((layer.width, layer.height), (90, 58));
    assert_eq!(layer.pixel_aspect, Some(pixel_aspect));
    let has_name = |headers: &[u8]| headers.windows(8).any(|bytes| bytes == b"XviD0062");
    assert!(has_name(&told) && !has_name(&headers(&clip, &scale(5))));

    // One picture in every packet, as the stream is cut without a container.
    let mut whole = told.clone();
    packets.iter().for_each(|packet| whole.extend_from_slice(&packet.data));
    let units = access_units(&whole);
    assert_eq!(units.len(), packets.len());
    assert!(units.iter().zip(&packets).all(|(unit, packet)| unit.ends_with(&packet.data)));
}

#[test]
fn what_cannot_be_encoded_is_refused() {
    let new = |width, height, rate, settings| Mpeg4Encoder::new(width, height, rate, settings);
    assert!(new(63, 48, (25, 1), scale(4)).is_err());
    assert!(new(0, 48, (25, 1), scale(4)).is_err());
    assert!(new(8194, 48, (25, 1), scale(4)).is_err());
    assert!(new(64, 48, (0, 1), scale(4)).is_err());
    assert!(new(64, 48, (25, 0), scale(4)).is_err());
    assert!(new(64, 48, (25, 1), scale(0)).is_err());
    assert!(new(64, 48, (25, 1), scale(32)).is_err());
    let nothing = Rate::Average { bits: 0, limit: None };
    let settings = Mpeg4Settings { rate: nothing, ..Mpeg4Settings::default() };
    assert!(new(64, 48, (25, 1), settings).is_err());
    let mut encoder = new(64, 48, (25, 1), scale(4)).unwrap();
    let other = busy_clip((48, 64), 1, 3);
    assert!(encoder.encode(&other[0]).is_err());
}
