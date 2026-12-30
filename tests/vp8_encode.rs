//! Our own VP8 encoder, judged by our decoder, which knows nothing of it but
//! the standard. Every clip is made here.

use std::time::Duration;

use lite_encoder::codec::vp8::Vp8Decoder;
use lite_encoder::codec::vp8_encode::{Effort, Limit, RateControl, Statistics, Vp8Encoder, Vp8Settings};
use lite_encoder::media::{Encoder, Frame, Packet};

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Normal, Effort::Slow];

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn below(&mut self, end: u32) -> u32 {
        (self.next() >> 8) % end
    }
}

/// Picture number `index` of a clip at 25 pictures a second, from a function
/// that gives the sample of a plane (0 to 2) at a column and row of it.
fn picture((width, height): (u32, u32), index: usize, mut sample: impl FnMut(usize, i32, i32) -> u8) -> Frame {
    let mut plane = |plane: usize, width: u32, height: u32| -> Vec<u8> {
        let places = (0..height as i32).flat_map(|y| (0..width as i32).map(move |x| (x, y)));
        places.map(|(x, y)| sample(plane, x, y)).collect()
    };
    let half = (width.div_ceil(2), height.div_ceil(2));
    Frame {
        pts: Duration::from_millis(index as u64 * 40),
        width,
        height,
        planes: [plane(0, width, height), plane(1, half.0, half.1), plane(2, half.0, half.1)],
        strides: [width as usize, half.0 as usize, half.0 as usize],
        concealed_macroblocks: 0,
    }
}

/// A clip that needs every tool: a gradient with diagonal stripes that drift by
/// fractions of a sample, things that move in different directions, noise, and a
/// new thing halfway. `scene` makes another one of it.
fn busy_picture(size: (u32, u32), index: usize, scene: i32) -> Frame {
    let t = index as i32;
    picture(size, index, |plane, x, y| {
        // Chroma samples lie two luma samples apart.
        let (x, y) = if plane == 0 { (x, y) } else { (2 * x, 2 * y) };
        let (x, y) = if scene % 2 == 0 { (x, y) } else { (y + 31, x) };
        let shift = 40 * plane as i32;
        let inside = |left: i32, top: i32, size: i32| (left..left + size).contains(&x) && (top..top + size).contains(&y);
        if inside(6 + 3 * t, 5 + t, 13) {
            return (200 - shift) as u8;
        }
        if inside(70 - 2 * t, 30 + 2 * t, 21) {
            let (u, v) = (x + 2 * t, y - 2 * t);
            return (60 + shift + ((u * 7) ^ (v * 5)) % 64) as u8;
        }
        if t > 5 && inside(26, 40, 30) {
            return (128 + ((x + y) % 11) * 9 - shift) as u8;
        }
        if inside(96, 8, 24) {
            return (((x * 6701 + y * 13_127 + t * 977) % 8191) >> 5) as u8;
        }
        let drift = f64::from(4 * x + 4 * y + 3 * t) / 4.0;
        let stripes = (drift * 0.35).sin() * 25.0;
        (90.0 + stripes + f64::from(x + 2 * y) * 0.2 + f64::from(shift + 50 * scene)) as u8
    })
}

fn busy_clip(size: (u32, u32), pictures: usize) -> Vec<Frame> {
    (0..pictures).map(|index| busy_picture(size, index, 0)).collect()
}

/// Something that moves slowly under the noise of a camera.
fn noisy_clip(size: (u32, u32), pictures: usize) -> Vec<Frame> {
    let mut random = Random(4711);
    let mut one = |index: usize| {
        picture(size, index, |plane, x, y| {
            let (x, y) = if plane == 0 { (x, y) } else { (2 * x + 300, 2 * y) };
            let (u, v) = (f64::from(4 * x + index as i32) / 4.0, f64::from(4 * y + 2 * index as i32) / 4.0);
            let waves = (u * 0.31 + v * 0.17).sin() * 30.0 + (u * 0.9).sin() * (v * 0.7).cos() * 24.0;
            (120.0 + waves + f64::from(random.below(9))) as u8
        })
    };
    (0..pictures).map(&mut one).collect()
}

/// One quantizer for the whole clip, and two threads.
fn settings(quantizer: u8, effort: Effort) -> Vp8Settings {
    Vp8Settings { rate: RateControl::Quantizer(quantizer), effort, threads: 2, ..Vp8Settings::default() }
}

/// What came out of the encoder: the packets, and what it says a decoder shows after
/// each that shows something.
struct Encoded {
    packets: Vec<Packet>,
    shown: Vec<Frame>,
    statistics: Statistics,
}

impl Encoded {
    fn bytes(&self) -> usize {
        self.packets.iter().map(|packet| packet.data.len()).sum()
    }

    /// The mean squared error of the luma.
    fn error(&self, clip: &[Frame]) -> f64 {
        let squares = |(a, b): (&u8, &u8)| f64::from(a.abs_diff(*b)).powi(2);
        let samples = |clip: &[Frame]| -> Vec<u8> { clip.iter().flat_map(|frame| frame.planes[0].clone()).collect() };
        let (a, b) = (samples(clip), samples(&self.shown));
        a.iter().zip(&b).map(squares).sum::<f64>() / a.len() as f64
    }

    /// The pictures on the screen that a decoder can start with.
    fn keys(&self) -> Vec<usize> {
        let shown: Vec<_> = self.packets.iter().filter(|packet| is_shown(packet)).collect();
        (0..shown.len()).filter(|&i| shown[i].keyframe).collect()
    }
}

/// Whether a packet has a picture for the screen (RFC 6386, 9.1).
fn is_shown(packet: &Packet) -> bool {
    packet.data[0] >> 4 & 1 == 1
}

fn encode(clip: &[Frame], settings: Vp8Settings) -> Encoded {
    let mut encoder = Vp8Encoder::new(clip[0].width, clip[0].height, (25, 1), settings).expect("good settings");
    let (mut packets, mut shown) = (Vec::new(), Vec::new());
    let mut take = |encoder: &Vp8Encoder, new: Vec<Packet>| {
        // At most one of them shows a picture, and it is the last one.
        let count = new.iter().filter(|packet| is_shown(packet)).count();
        assert!(count <= 1 && new.last().is_none_or(|packet| count == 0 || is_shown(packet)));
        shown.extend((count == 1).then(|| encoder.reconstruction()));
        packets.extend(new);
    };
    for frame in clip {
        let new = encoder.encode(frame).expect("a good frame");
        take(&encoder, new);
    }
    while let Some(packet) = encoder.next_packet() {
        take(&encoder, vec![packet]);
    }
    Encoded { packets, shown, statistics: encoder.statistics() }
}

/// A decoder has to show exactly the pictures that the encoder said, at the times
/// of the source. A packet that shows nothing has the time of the next one.
fn check(clip: &[Frame], settings: Vp8Settings) -> Encoded {
    let encoded = encode(clip, settings);
    let what = format!("{}x{} {settings:?}", clip[0].width, clip[0].height);
    assert_eq!(encoded.shown.len(), clip.len(), "{what}");
    let mut decoder = Vp8Decoder::new();
    let mut i = 0;
    for packet in &encoded.packets {
        assert_eq!(packet.pts, clip[i].pts, "{what}");
        let frame = decoder.decode(&packet.data).unwrap_or_else(|error| panic!("{what}: picture {i}: {error}"));
        assert_eq!(frame.is_some(), is_shown(packet), "{what}");
        let Some(frame) = frame else { continue };
        let shown = &encoded.shown[i];
        assert_eq!(shown.pts, clip[i].pts, "{what}");
        assert_eq!((frame.width, frame.height), (shown.width, shown.height), "{what}");
        for plane in 0..3 {
            let width = shown.strides[plane];
            let rows = frame.planes[plane].chunks(frame.strides[plane]).zip(shown.planes[plane].chunks(width));
            for (y, (got, want)) in rows.enumerate() {
                let off = got[..width].iter().zip(want).position(|(a, b)| a != b);
                assert_eq!(off, None, "{what}: picture {i}, plane {plane}, row {y}");
            }
        }
        i += 1;
    }
    assert_eq!(i, clip.len(), "{what}");
    encoded
}

#[test]
fn a_decoder_shows_what_the_encoder_says() {
    let clip = busy_clip((110, 70), 8);
    std::thread::scope(|scope| {
        for effort in EFFORTS {
            let clip = &clip;
            scope.spawn(move || {
                for quantizer in [0, 20, 40, 63] {
                    check(clip, settings(quantizer, effort));
                }
            });
        }
    });
}

#[test]
fn every_size_works() {
    let sizes = [(1, 1), (2, 7), (8, 8), (9, 64), (16, 16), (31, 33), (64, 8), (65, 66), (72, 129), (200, 3), (320, 70)];
    std::thread::scope(|scope| {
        for effort in EFFORTS {
            scope.spawn(move || {
                for size in sizes {
                    check(&busy_clip(size, 6), settings(30, effort));
                }
            });
        }
    });
}

/// The last picture of a group comes first in a packet that shows nothing.
#[test]
fn a_group_is_coded_from_its_end() {
    let clip = busy_clip((96, 64), 12);
    let encoded = check(&clip, Vp8Settings { group: Some(8), ..settings(40, Effort::Fast) });
    let hidden: Vec<usize> = (0..14).filter(|&i| !is_shown(&encoded.packets[i])).collect();
    // One before pictures 1 to 8, one before 9 to 11.
    assert_eq!((encoded.packets.len(), hidden), (14, vec![1, 10]));
    // The picture itself takes next to nothing then.
    let size = |i: usize| encoded.packets[i].data.len();
    assert!(size(9) * 4 < size(1), "{} {}", size(9), size(1));
    let Statistics { key_pictures, hidden_pictures, other_pictures, .. } = encoded.statistics;
    assert_eq!((key_pictures, hidden_pictures, other_pictures), (1, 2, 11));
    let plain = check(&clip, Vp8Settings { group: Some(1), ..settings(40, Effort::Fast) });
    assert!(plain.packets.len() == 12 && plain.packets.iter().all(is_shown));
}

#[test]
fn groups_of_every_length_decode() {
    std::thread::scope(|scope| {
        for start in 0..4 {
            scope.spawn(move || {
                for pictures in (start + 1..=18).step_by(4) {
                    let clip = busy_clip((66, 50), pictures);
                    check(&clip, settings(38, Effort::Fast));
                    check(&clip, Vp8Settings { group: Some(5), ..settings(38, Effort::Fast) });
                }
            });
        }
    });
}

/// A group that looks ahead has to be worth it.
#[test]
fn hidden_pictures_save_bits() {
    let clip = noisy_clip((160, 96), 17);
    let with = check(&clip, settings(36, Effort::Normal));
    let without = check(&clip, Vp8Settings { group: Some(1), ..settings(36, Effort::Normal) });
    // Both the size and the error count.
    let cost = |encoded: &Encoded| (encoded.bytes() as f64).ln() + 0.7 * encoded.error(&clip).ln();
    assert!(cost(&with) < cost(&without) - 0.05, "{} {}", cost(&with), cost(&without));
}

#[test]
fn key_pictures_come_at_the_interval_on_request_and_at_cuts() {
    let clip: Vec<Frame> = (0..20).map(|index| busy_picture((96, 80), index, i32::from(index >= 9))).collect();
    let encoded = check(&clip, settings(36, Effort::Fast));
    assert_eq!(encoded.keys(), [0, 9]);
    let encoded = check(&clip, Vp8Settings { keyframe_interval: 6, ..settings(36, Effort::Fast) });
    assert_eq!(encoded.keys(), [0, 6, 9, 15]);
    let encoded = check(&clip, Vp8Settings { scene_distance: 10, ..settings(36, Effort::Fast) });
    assert_eq!(encoded.keys(), [0]);

    let mut encoder = Vp8Encoder::new(96, 80, (25, 1), settings(36, Effort::Fast)).expect("good settings");
    let mut packets = Vec::new();
    for (i, frame) in clip[..9].iter().enumerate() {
        let new = if i == 5 { encoder.encode_keyframe(frame) } else { encoder.encode(frame) };
        packets.extend(new.expect("a good frame"));
    }
    packets.extend(encoder.flush().expect("the rest"));
    let shown: Vec<bool> = packets.iter().filter(|p| is_shown(p)).map(|packet| packet.keyframe).collect();
    assert_eq!(shown, [true, false, false, false, false, true, false, false, false]);
    // A decoder can begin there.
    let mut decoder = Vp8Decoder::new();
    let second = packets.iter().rposition(|packet| packet.keyframe).expect("two of them");
    let count = packets[second..].iter().filter_map(|p| decoder.decode(&p.data).expect("a stream of its own")).count();
    assert_eq!(count, 4);
}

#[test]
fn any_number_of_threads_gives_the_same_stream() {
    // As many rows as it takes to have several parts of coefficients.
    let clip = busy_clip((190, 270), 4);
    for effort in EFFORTS {
        let streams: Vec<Vec<Packet>> = std::thread::scope(|scope| {
            let clip = &clip;
            let encode = |threads| scope.spawn(move || encode(clip, Vp8Settings { threads, ..settings(33, effort) }).packets);
            let jobs: Vec<_> = [1, 2, 7, 15].map(encode).into_iter().collect();
            jobs.into_iter().map(|job| job.join().expect("no panic")).collect()
        });
        for stream in &streams[1..] {
            assert_eq!(stream.len(), streams[0].len());
            assert!(stream.iter().zip(&streams[0]).all(|(a, b)| a.data == b.data), "{effort:?}");
        }
    }
}

#[test]
fn more_effort_and_finer_quantizers_do_what_they_should() {
    let clip = busy_clip((128, 80), 9);
    let encoded: Vec<_> = [20, 32, 44, 56].iter().map(|&q| encode(&clip, settings(q, Effort::Fast))).collect();
    for pair in encoded.windows(2) {
        assert!(pair[0].bytes() > pair[1].bytes());
        assert!(pair[0].error(&clip) < pair[1].error(&clip));
    }
    // On the mean of two clips: on one of them it may well be luck.
    let clips = [busy_clip((320, 176), 9), noisy_clip((320, 176), 9)];
    let cost = |effort| -> f64 {
        let each = clips.iter().map(|clip| {
            let encoded = encode(clip, settings(36, effort));
            (encoded.bytes() as f64).ln() + 0.7 * encoded.error(clip).ln()
        });
        each.sum()
    };
    let costs = EFFORTS.map(cost);
    assert!(costs[1] < costs[0] && costs[2] < costs[1], "{costs:?}");
}

#[test]
fn quantizers_stay_within_their_bounds() {
    let clip = busy_clip((96, 64), 10);
    let encoded = |number: f32, quantizers| {
        let rate = RateControl::Quality { number, most: None, limit: None };
        let encoded = encode(&clip, Vp8Settings { rate, quantizers, ..settings(0, Effort::Fast) });
        encoded.packets.into_iter().map(|packet| packet.data).collect::<Vec<_>>()
    };
    assert_ne!(encoded(10.0, (0, 63)), encoded(50.0, (0, 63)));
    assert_eq!(encoded(10.0, (30, 30)), encoded(50.0, (30, 30)));
    for quantizers in [(31, 30), (0, 64)] {
        assert!(Vp8Encoder::new(16, 16, (25, 1), Vp8Settings { quantizers, ..Vp8Settings::default() }).is_err());
    }
}

#[test]
fn a_still_clip_costs_next_to_nothing() {
    let still = busy_picture((320, 180), 0, 0);
    let clip: Vec<Frame> =
        (0..10).map(|index| Frame { pts: Duration::from_millis(index * 40), ..still.clone() }).collect();
    let encoded = check(&clip, settings(30, Effort::Normal));
    let sizes: Vec<usize> = encoded.packets.iter().map(|packet| packet.data.len()).collect();
    assert!(sizes[1..].iter().sum::<usize>() < sizes[0] / 5, "{sizes:?}");
}

/// Bits per second over the whole clip.
fn rate_of(encoded: &Encoded) -> f64 {
    encoded.bytes() as f64 * 8.0 * 25.0 / encoded.shown.len() as f64
}

/// How empty the buffer of a player gets, as a part of its size: it is 90 % full
/// at first, and each packet is taken out at the time of its picture.
fn least_fill(encoded: &Encoded, limit: Limit) -> f64 {
    let size = limit.buffer as f64;
    let mut fill = 0.9 * size;
    let mut least = fill;
    for packet in &encoded.packets {
        fill -= packet.data.len() as f64 * 8.0;
        least = least.min(fill);
        // One that shows nothing is needed at the same time as the next one.
        if is_shown(packet) {
            fill = (fill + limit.max_rate as f64 / 25.0).min(size);
        }
    }
    least / size
}

/// Three seconds with a cut are short for that: what a scene takes too much is
/// saved over the next ones.
#[test]
fn an_average_rate_is_met() {
    let clip: Vec<Frame> = (0..75).map(|index| busy_picture((160, 96), index, i32::from(index >= 30))).collect();
    std::thread::scope(|scope| {
        for average in [60_000, 150_000, 500_000] {
            let clip = &clip;
            scope.spawn(move || {
                let rate = RateControl::Bitrate { average, limit: None };
                let encoded = check(clip, Vp8Settings { rate, ..settings(0, Effort::Fast) });
                let off = rate_of(&encoded) / average as f64;
                assert!((0.85..1.15).contains(&off), "{average}: {off}");
            });
        }
    });
}

/// With a limit no picture is ever late, whatever comes. A burst of noise is
/// more than fits; the least a picture can be is one like the one before.
#[test]
fn a_burst_does_not_ruin_the_average() {
    let mut random = Random(99);
    let clip: Vec<Frame> = (0..100)
        .map(|index| match index {
            50.. => picture((96, 64), index, |_, _, _| 100 + random.below(50) as u8),
            _ => busy_picture((96, 64), index, 0),
        })
        .collect();
    let rate = RateControl::Bitrate { average: 200_000, limit: None };
    let encoded = check(&clip, Vp8Settings { rate, ..settings(0, Effort::Fast) });
    let off = rate_of(&encoded) / 200_000.0;
    // Half of the clip is ten times as hard as the rest, and then it ends. Without a
    // stop to it that would be more than twice the rate.
    assert!((0.8..1.8).contains(&off), "{off}");
}

#[test]
fn the_buffer_never_runs_empty() {
    let mut random = Random(77);
    let clip: Vec<Frame> = (0..40)
        .map(|index| match index {
            16..22 => picture((128, 96), index, |_, _, _| random.below(256) as u8),
            _ => busy_picture((128, 96), index, i32::from(index >= 30)),
        })
        .collect();
    std::thread::scope(|scope| {
        let limits = [(400_000, 400_000), (200_000, 60_000), (60_000, 30_000)];
        // Six pictures and a bit, where a hidden one takes a large part of the room.
        let tight = [50_000, 100_000, 150_000, 200_000, 300_000, 400_000, 600_000, 800_000, 1_600_000]
            .map(|max_rate| (max_rate, max_rate * 62 / 250));
        for (max_rate, buffer) in limits.into_iter().chain(tight) {
            let clip = &clip;
            scope.spawn(move || {
                let limit = Limit { max_rate, buffer };
                let rates = [
                    RateControl::Quality { number: 20.0, most: None, limit: Some(limit) },
                    RateControl::Bitrate { average: max_rate * 3 / 4, limit: Some(limit) },
                ];
                for rate in rates {
                    let encoded = check(clip, Vp8Settings { rate, ..settings(0, Effort::Fast) });
                    let least = least_fill(&encoded, limit);
                    assert!(least >= 0.0, "{rate:?}: {least}");
                    assert_eq!(encoded.statistics.too_large, 0, "{rate:?}");
                }
            });
        }
    });
}

#[test]
fn a_quality_may_have_a_rate_it_never_goes_above() {
    let clip = busy_clip((160, 96), 60);
    let with = |number, most| {
        let rate = RateControl::Quality { number, most, limit: None };
        check(&clip, Vp8Settings { rate, ..settings(0, Effort::Fast) })
    };
    let free = with(30.0, None);
    let coarser = with(40.0, None);
    assert!(coarser.bytes() < free.bytes() && coarser.error(&clip) > free.error(&clip));
    // Far above what it takes the rate changes nothing, and below it holds.
    let own = rate_of(&free);
    let same = with(30.0, Some(own as u64 * 4));
    assert!(same.packets.iter().zip(&free.packets).all(|(a, b)| a.data == b.data));
    let half = with(30.0, Some(own as u64 / 2));
    assert!(rate_of(&half) < own * 0.55, "{} of {own}", rate_of(&half));
}

/// Noise and jumps from black to white need the largest coefficients there are,
/// and wild motion the longest vectors.
#[test]
fn extreme_samples_decode() {
    let mut random = Random(5);
    let mut noise = |index: usize, coarse: u32| {
        let mut held = 0;
        picture((70, 66), index, |_, x, _| {
            if (x as u32).is_multiple_of(coarse) {
                held = random.below(2) as u8 * 255;
            }
            held
        })
    };
    let clip: Vec<Frame> = (0..4).map(|index| noise(index, 1 + index as u32)).collect();
    for quantizer in [0, 1, 20, 63] {
        check(&clip, Vp8Settings { scene_distance: 100, ..settings(quantizer, Effort::Normal) });
    }
    let jumps: Vec<Frame> = (0..5)
        .map(|index| {
            let (left, up) = [(0, 0), (300, 90), (-280, 20), (5, -95)][index % 4];
            picture((330, 66), index, |plane, x, y| {
                let (x, y) = if plane == 0 { (x + left, y + up) } else { (2 * x + left, 2 * y + up) };
                (128 + ((x * x / 40 + y * 3) % 120) - ((x / 9 + y / 7) % 5) * 12) as u8
            })
        })
        .collect();
    for effort in EFFORTS {
        check(&jumps, Vp8Settings { scene_distance: 100, ..settings(25, effort) });
    }
}

#[test]
fn random_settings_make_good_streams() {
    std::thread::scope(|scope| {
        for seed in 1..=4u32 {
            scope.spawn(move || {
                let mut random = Random(seed * 7919);
                for _ in 0..6 {
                    let size = (1 + random.below(140), 1 + random.below(100));
                    let cut = random.below(12) as usize;
                    let pictures = 1 + random.below(11) as usize;
                    let clip: Vec<Frame> =
                        (0..pictures).map(|index| busy_picture(size, index, i32::from(index >= cut))).collect();
                    let limit = Limit { max_rate: 50_000, buffer: 10_000 + u64::from(random.below(90_000)) };
                    let limit = (random.below(2) == 0).then_some(limit);
                    let average = 20_000 + u64::from(random.below(if limit.is_some() { 30_000 } else { 400_000 }));
                    let number = random.below(6400) as f32 / 100.0;
                    let rate = match random.below(4) {
                        0 => RateControl::Quality { number: number.min(63.0), most: Some(average), limit },
                        1 => RateControl::Quality { number: number.min(63.0), most: None, limit },
                        2 => RateControl::Bitrate { average, limit },
                        _ => RateControl::Quantizer(number as u8),
                    };
                    let settings = Vp8Settings {
                        rate,
                        keyframe_interval: 1 + random.below(20),
                        scene_distance: random.below(10),
                        group: Some(1 + random.below(16) as u8),
                        partitions: Some(random.below(4) as u8),
                        threads: 1 + random.below(3) as usize,
                        ..settings(0, EFFORTS[random.below(3) as usize])
                    };
                    check(&clip, settings);
                }
            });
        }
    });
}

#[test]
fn bad_input_is_refused_and_does_no_harm() {
    let refused = |width, height, rate, settings| match Vp8Encoder::new(width, height, rate, settings) {
        Ok(_) => panic!("{width}x{height} {settings:?} was accepted"),
        Err(error) => error.to_string(),
    };
    let good = settings(30, Effort::Fast);
    assert!(refused(0, 16, (25, 1), good).contains("no samples"));
    assert!(refused(16, 17_000, (25, 1), good).contains("larger"));
    assert!(refused(16, 16, (0, 1), good).contains("frame rate"));
    assert!(refused(16, 16, (25, 1), settings(64, Effort::Fast)).contains("above 63"));
    let quality = RateControl::Quality { number: f32::NAN, most: None, limit: None };
    assert!(refused(16, 16, (25, 1), Vp8Settings { rate: quality, ..good }).contains("not between"));

    let mut encoder = Vp8Encoder::new(48, 48, (25, 1), good).expect("good settings");
    assert_eq!(encoder.reconstruction().planes[0], vec![0; 48 * 48]);
    let clip = busy_clip((48, 48), 3);
    let mut count = encoder.encode(&clip[0]).expect("a good frame").len();
    assert!(encoder.encode(&busy_picture((50, 48), 1, 0)).is_err());
    assert!(encoder.encode(&Frame { strides: [40, 24, 24], ..clip[1].clone() }).is_err());
    let mut short = clip[1].clone();
    short.planes[2].pop();
    assert!(encoder.encode(&short).is_err());
    count += encoder.encode(&clip[1]).expect("a good frame").len();
    count += encoder.flush().expect("the rest").len();
    assert_eq!(count, 2, "a key picture and one after it");
}
