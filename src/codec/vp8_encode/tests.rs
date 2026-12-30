//! What is written has to come back out of the decoder.

use super::bits::BoolWriter;
use super::blocks::{apart, forward, forward_y2, together};
use super::*;
use crate::codec::vp8::bits::BoolDecoder;
use crate::codec::vp8::transform::{inverse_dct, inverse_y2};
use crate::codec::vp8::Vp8Decoder;
use crate::filter::Picture;

/// Numbers that look like chance, the same every time.
struct Noise(u32);

impl Noise {
    fn next(&mut self, below: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((u64::from(self.0) * u64::from(below)) >> 32) as u32
    }
}

#[test]
fn decisions_come_back() {
    let mut noise = Noise(7);
    for round in 0..200 {
        // Some rounds have hardly anything but the unlikely choice, whose numbers
        // are those that carry.
        let decisions: Vec<(bool, u8)> = (0..round * 7)
            .map(|_| match round % 4 {
                0 => (noise.next(2) == 1, 1 + noise.next(255) as u8),
                1 => (noise.next(50) != 0, 255),
                2 => (noise.next(50) == 0, 1),
                _ => (noise.next(256) >= 128, 128),
            })
            .collect();
        let mut writer = BoolWriter::new();
        decisions.iter().for_each(|&(value, probability)| writer.put(value, probability));
        writer.literal(0x2a5, 10);
        writer.optional_signed(-9, 6);
        writer.optional_signed(0, 6);
        let bytes = writer.finish();
        let mut reader = BoolDecoder::new(&bytes);
        for (at, &(value, probability)) in decisions.iter().enumerate() {
            assert_eq!(reader.read(probability), value, "{at} of round {round}");
        }
        assert_eq!((reader.literal(5), reader.literal(5)), (0x15, 0x05));
        assert_eq!((reader.optional_signed(6), reader.optional_signed(6)), (Some(-9), None));
    }
}

/// Without a quantizer the inverse of the decoder gives back what went in, but for
/// what is rounded.
#[test]
fn transforms_are_the_inverse_of_the_decoder() {
    let mut noise = Noise(3);
    for round in 0..300 {
        let span = [511, 20, 3][round % 3];
        let lines = std::array::from_fn(|_| {
            std::array::from_fn(|_| (noise.next(span) as i16) - (span / 2) as i16)
        });
        let back = forward(&lines).map(|block| {
            // The decoder has the rows one after the other.
            let rows = std::array::from_fn(|y| std::array::from_fn(|x| block[4 * y + x]));
            let rows: [[i16; 4]; 4] = inverse_dct(&rows);
            std::array::from_fn(|i| rows[i / 4][i % 4])
        });
        for (now, before) in together(&back).as_flattened().iter().zip(lines.as_flattened()) {
            assert!(now.abs_diff(*before) <= 2, "{now} for {before}");
        }
        assert_eq!(together(&apart(&lines)), lines);
        let means = std::array::from_fn(|_| noise.next(8000) as i16 - 4000);
        for (now, before) in inverse_y2(&forward_y2(&means)).iter().zip(&means) {
            assert!(now.abs_diff(*before) <= 2, "{now} for {before}");
        }
    }
}

/// Planes with a bit of everything: ramps, edges, noise and flat parts.
fn planes(width: usize, height: usize) -> [Vec<u8>; 3] {
    let mut noise = Noise(11);
    let mut plane = |width: usize, height: usize, step: usize, seed: usize| -> Vec<u8> {
        let places = (0..height).flat_map(|y| (0..width).map(move |x| (x * step, y * step)));
        places
            .map(|(x, y)| match (x / 40 + y / 40 + seed) % 4 {
                0 => (40 + (x + 2 * y) % 160) as u8,
                1 => 90 + noise.next(60) as u8,
                2 => 200 - 120 * u8::from((x / 7 + y / 9) % 2 == 0),
                _ => 130,
            })
            .collect()
    };
    let (half_width, half_height) = (width.div_ceil(2), height.div_ceil(2));
    [plane(width, height, 1, 0), plane(half_width, half_height, 2, 1), plane(half_width, half_height, 2, 2)]
}

fn source<'a>(planes: &'a [Vec<u8>; 3], width: usize, height: usize) -> Source<'a> {
    let chroma = width.div_ceil(2);
    let planes = planes.each_ref().map(|plane| &plane[..]);
    Source { width, height, planes, strides: [width, chroma, chroma], hidden: None }
}

fn decode(frame: &[u8]) -> Vec<u8> {
    let frame = Vp8Decoder::new().decode(frame).unwrap().unwrap();
    Picture::from(frame).to_raw().unwrap()
}

/// The mean of the squared differences.
fn error(now: &[u8], before: &[u8]) -> f64 {
    assert_eq!(now.len(), before.len());
    let sum: u64 = now.iter().zip(before).map(|(a, b)| u64::from(a.abs_diff(*b)).pow(2)).sum();
    sum as f64 / now.len() as f64
}

#[test]
fn frames_come_back() {
    for (width, height) in [(1, 1), (16, 16), (17, 15), (163, 89), (320, 48)] {
        let planes = planes(width, height);
        let source = source(&planes, width, height);
        for (effort, quantizer, most) in [
            (Effort::Fast, 0, 1.0),
            (Effort::Normal, 0, 1.0),
            (Effort::Slow, 0, 1.0),
            (Effort::Fast, 30, 40.0),
            (Effort::Normal, 30, 40.0),
            (Effort::Slow, 30, 40.0),
            (Effort::Normal, 127, 600.0),
        ] {
            let options = KeyFrameOptions { quantizer, effort, threads: 1 };
            let frame = encode_key_frame(source, &options).unwrap();
            let error = error(&decode(&frame), &planes.concat());
            assert!(error < most, "{error} for {width}x{height} with {options:?}");
            for threads in [2, 3, 8] {
                let same = encode_key_frame(source, &KeyFrameOptions { threads, ..options }).unwrap();
                assert!(same == frame, "{width}x{height} with {threads} threads");
            }
        }
    }
}

/// Only pictures of very many macroblocks come across the limit that there is.
#[test]
fn modes_take_less_where_there_is_no_room() {
    let (width, height) = (512, 384);
    let mut noise = Noise(5);
    let planes = [width * height, width * height / 4, width * height / 4]
        .map(|length| (0..length).map(|_| 100 + noise.next(60) as u8).collect::<Vec<_>>());
    let source = source(&planes, width, height);
    let options = KeyFrameOptions { quantizer: 10, effort: Effort::Fast, threads: 4 };
    let first_of = |frame: &[u8]| {
        let [low, middle, high] = frame[..3].try_into().unwrap();
        (u32::from_le_bytes([low, middle, high, 0]) >> 5) as usize
    };
    let mut sizes = Vec::new();
    for most in [MOST_FIRST, 5_500, 3_500, 1_200] {
        let frame = encode_within(source, &options, most).unwrap();
        let error = error(&decode(&frame), &planes.concat());
        assert!(error < 14.0, "{error} within {most}");
        assert!(first_of(&frame) <= most);
        sizes.push(first_of(&frame));
    }
    assert!(sizes.is_sorted_by(|a, b| a > b), "{sizes:?}");
    assert!(encode_within(source, &options, 300).is_err());
}

#[test]
fn hidden_macroblocks_cost_nothing_and_harm_nobody() {
    let (width, height) = (163, 89);
    let planes = planes(width, height);
    let mut source = source(&planes, width, height);
    let (columns, rows) = (source.columns(), source.rows());
    let hidden: Vec<bool> = (0..columns * rows).map(|i| i % columns > 5 || i / columns == 2).collect();
    let options = KeyFrameOptions { quantizer: 10, effort: Effort::Normal, threads: 3 };
    let whole = encode_key_frame(source, &options).unwrap();
    source.hidden = Some(&hidden);
    let part = encode_key_frame(source, &options).unwrap();
    assert!(part.len() < whole.len() * 2 / 3, "{} of {}", part.len(), whole.len());
    let back = decode(&part);
    let visible = |plane: &[u8]| -> Vec<u8> {
        let places = plane[..width * height].iter().enumerate();
        // The loop filter changes three samples beside what nobody sees.
        let is_seen = |i: usize| {
            let (x, y) = (i % width, i / width);
            let near = |place: usize| [place.saturating_sub(3) / 16, (place + 3) / 16];
            near(y).iter().all(|&y| {
                near(x).iter().all(|&x| y >= rows || x >= columns || !hidden[y * columns + x])
            })
        };
        places.filter(|&(i, _)| is_seen(i)).map(|(_, &sample)| sample).collect()
    };
    let error = error(&visible(&back), &visible(&planes[0]));
    assert!(error < 12.0, "{error}");
}

#[test]
fn a_higher_quality_has_finer_steps() {
    let quantizers: Vec<u8> = (0..=100).map(|quality| quantizer_for(quality as f32)).collect();
    assert!(quantizers.is_sorted_by(|a, b| a >= b), "{quantizers:?}");
    assert_eq!([0, 75, 98, 100].map(|quality| quantizers[quality]), [100, 20, 0, 0]);
    assert_eq!([-5.0, 250.0].map(quantizer_for), [100, 0]);
}

#[test]
fn sides_have_a_limit() {
    let planes = [vec![0; 16_384], vec![0; 8192], vec![0; 8192]];
    let options = KeyFrameOptions { quantizer: 50, effort: Effort::Fast, threads: 1 };
    let error = encode_key_frame(source(&planes, 16_384, 1), &options).unwrap_err();
    assert!(error.to_string().contains("16383"), "{error}");
    let frame = encode_key_frame(source(&planes, 1, 16_383), &options).unwrap();
    assert!(decode(&frame).iter().all(|&sample| sample < 3));
}
