use std::time::Duration;

use lite_encoder::codec::deflate::crc32;
use lite_encoder::codec::gif::{
    Dither, GifFrame, GifOptions, GifReader, GifWriter, PaletteMaker,
};
use lite_encoder::filter::{Picture, PixelFormat};

use super::{damage, wavy};

const CLEAR: [u8; 4] = [0; 4];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

fn ms(time: u64) -> Duration {
    Duration::from_millis(time)
}

/// All pictures of a file.
fn read(file: &[u8]) -> Vec<GifFrame> {
    let mut reader = GifReader::new(file).unwrap();
    std::iter::from_fn(|| reader.next_frame().unwrap()).collect()
}

/// The start of a file with a palette of black, red, green and blue.
fn head(width: u8, height: u8) -> Vec<u8> {
    let colours = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    [&b"GIF89a"[..], &[width, 0, height, 0, 0x81, 0, 0], &colours].concat()
}

/// A graphic control extension, clause 23.
fn control(disposal: u8, delay: u8, transparent: Option<u8>) -> Vec<u8> {
    let flags = disposal << 2 | u8::from(transparent.is_some());
    vec![0x21, 0xF9, 4, flags, delay, 0, transparent.unwrap_or(0), 0]
}

/// A picture of samples below 4. A clear code after every second sample keeps
/// the codes at 3 bits, appendix F.
fn image([x, y, width, height]: [u8; 4], flags: u8, samples: &[u8]) -> Vec<u8> {
    let codes = samples.chunks(2).flat_map(|pair| [&[4], pair].concat()).chain([5]);
    let bits: Vec<u8> = codes.flat_map(|code| (0..3).map(move |i| code >> i & 1)).collect();
    let bytes: Vec<u8> =
        bits.chunks(8).map(|b| b.iter().enumerate().map(|(i, bit)| bit << i).sum()).collect();
    let mut out = vec![0x2C, x, 0, y, 0, width, 0, height, 0, flags, 2];
    for block in bytes.chunks(5) {
        out.push(block.len() as u8);
        out.extend(block);
    }
    out.push(0);
    out
}

#[test]
fn pictures_are_put_away_as_they_ask() {
    // Clause 23: 0 and 1 stay, 2 leaves the background, 3 brings back what
    // was there before.
    let file = [
        head(3, 1),
        control(1, 5, None),
        image([0, 0, 3, 1], 0, &[1, 1, 1]),
        control(3, 0, Some(0)),
        image([0, 0, 2, 1], 0, &[2, 0]),
        control(2, 1, None),
        image([1, 0, 1, 1], 0, &[3]),
        control(0, 7, None),
        image([2, 0, 1, 1], 0, &[2]),
        image([0, 0, 1, 1], 0, &[3]),
        vec![0x3B],
    ]
    .concat();
    let frames = read(&file);
    let expected = [
        ([RED, RED, RED], 0, 50),
        ([GREEN, RED, RED], 50, 100),
        ([RED, BLUE, RED], 150, 10),
        ([RED, CLEAR, GREEN], 160, 70),
        ([BLUE, CLEAR, GREEN], 230, 100),
    ];
    assert_eq!(frames.len(), expected.len());
    for (i, (frame, (pixels, start, delay))) in frames.iter().zip(expected).enumerate() {
        assert_eq!(frame.picture.planes[0], pixels.concat(), "picture {i}");
        assert_eq!((frame.start, frame.delay), (ms(start), ms(delay)), "picture {i}");
    }
}

#[test]
fn a_picture_restored_twice_is_the_one_before_both() {
    let file = [
        head(2, 1),
        image([0, 0, 2, 1], 0, &[1, 1]),
        control(3, 5, None),
        image([0, 0, 1, 1], 0, &[2]),
        control(3, 5, None),
        image([1, 0, 1, 1], 0, &[3]),
        control(1, 5, Some(0)),
        image([0, 0, 1, 1], 0, &[0]),
        vec![0x3B],
    ]
    .concat();
    let pixels: Vec<_> = read(&file).into_iter().map(|f| f.picture.planes.concat()).collect();
    let expected = [[RED, RED], [GREEN, RED], [RED, BLUE], [RED, RED]].map(|p| p.concat());
    assert_eq!(pixels, expected);
}

#[test]
fn rows_of_an_interlaced_picture_find_their_place() {
    // Appendix E: rows 0 and 8, 4, 2 and 6, then the odd ones.
    let rows = [1, 2, 3, 0, 1, 2, 3, 0, 1, 2];
    let stored = [0, 8, 4, 2, 6, 1, 3, 5, 7, 9].map(|row: usize| rows[row]);
    let file = [head(1, 10), image([0, 0, 1, 10], 0x40, &stored), vec![0x3B]].concat();
    let black = [0, 0, 0, 255];
    let expected = rows.map(|sample| [black, RED, GREEN, BLUE][sample as usize]).concat();
    assert_eq!(read(&file)[0].picture.planes[0], expected);
}

#[test]
fn a_picture_can_have_its_own_colours_and_leave_the_canvas() {
    // A local table with two colours, for a picture that is half outside.
    let own = image([1, 0, 2, 2], 0x80, &[0, 1, 1, 0]);
    let own = [&own[..10], &[9, 9, 9, 7, 8, 9], &own[10..]].concat();
    let file = [head(2, 2), own, vec![0x3B]].concat();
    let expected = [CLEAR, [9, 9, 9, 255], CLEAR, [7, 8, 9, 255]].concat();
    assert_eq!(read(&file)[0].picture.planes[0], expected);
}

#[test]
fn files_play_as_often_as_they_say() {
    let one = image([0, 0, 1, 1], 0, &[1]);
    let plays = |extension: &[u8]| {
        let file = [&head(1, 1), extension, &one, &[0x3B]].concat();
        let mut reader = GifReader::new(&file).unwrap();
        assert!(reader.next_frame().unwrap().is_some());
        reader.plays()
    };
    assert_eq!(plays(&[]), 1);
    assert_eq!(plays(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"), 0);
    assert_eq!(plays(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x01\x01\x00"), 258);
    assert_eq!(plays(b"\x21\xFE\x05hello\x00"), 1);
}

#[test]
fn files_of_others_are_read_like_ffmpeg_reads_them() {
    // The first has more than 4,096 codes in one picture. The sums are of
    // ffmpeg's pictures in RGBA.
    let files: [(&[u8], u32, &[u32]); 2] = [
        (include_bytes!("../fixtures/gif-interlaced-90x80.gif"), 1, &[0xEC82_31EB]),
        (
            include_bytes!("../fixtures/gif-animation-60x46.gif"),
            3,
            &[0x5EA3_C4F1, 0x5EA3_C4F1, 0x1194_D867, 0xEA1C_12CE, 0x668F_BC45, 0xFB6B_8F3B],
        ),
    ];
    for (file, plays, sums) in files {
        let frames = read(file);
        let found: Vec<u32> = frames.iter().map(|f| crc32(&f.picture.planes[0])).collect();
        assert_eq!(found, sums);
        assert_eq!(GifReader::new(file).unwrap().plays(), plays);
        if frames.len() > 1 {
            let times: Vec<Duration> = frames.iter().map(|frame| frame.start).collect();
            assert_eq!(times, [0, 100, 200, 300, 400, 500].map(ms));
        }
    }
}

fn picture(width: u32, height: u32, format: PixelFormat, samples: Vec<u8>) -> Picture {
    let strides = vec![samples.len() / height as usize];
    Picture { format, width, height, planes: vec![samples], strides }
}

/// Pictures of 37x23 in 12 colours, in which a square with a hole moves over
/// a still ground.
fn moving(count: u32) -> Vec<Picture> {
    let ground = wavy(37 * 23, 3);
    let pixel = |frame: u32, x: u32, y: u32| {
        let (left, top) = (frame * 4 % 25, frame * 3 % 14);
        let inside = |border| {
            (left + border..left + 10 - border).contains(&x)
                && (top + border..top + 10 - border).contains(&y)
        };
        if inside(3) {
            CLEAR
        } else if inside(0) {
            [250, 20 * (x % 2) as u8, 7, 255]
        } else {
            let value = ground[(y * 37 + x) as usize] % 10;
            [value * 20, 10, 200 - value, 255]
        }
    };
    let samples = |frame| {
        let places = (0..23).flat_map(|y| (0..37).map(move |x| (x, y)));
        places.flat_map(|(x, y)| pixel(frame, x, y)).collect()
    };
    (0..count).map(|frame| picture(37, 23, PixelFormat::Rgba, samples(frame))).collect()
}

#[test]
fn few_colours_come_back_as_they_were() {
    let pictures = moving(9);
    for dither in [Dither::None, Dither::Ordered, Dither::ErrorDiffusion] {
        for has_file_palette in [false, true] {
            let mut maker = PaletteMaker::new();
            for picture in &pictures {
                maker.add_picture(picture).unwrap();
            }
            let palette = has_file_palette.then(|| maker.finish());
            let options = GifOptions { dither, palette, plays: 2, ..GifOptions::default() };
            let mut writer = GifWriter::new(Vec::new(), 37, 23, options).unwrap();
            for (picture, i) in pictures.iter().zip(0..) {
                writer.write(picture, ms(40 * i)).unwrap();
            }
            let file = writer.finish(ms(1000)).unwrap();
            assert_eq!(GifReader::new(&file).unwrap().plays(), 2);
            let frames = read(&file);
            assert_eq!(frames.len(), 9);
            for ((frame, picture), i) in frames.iter().zip(&pictures).zip(0..) {
                assert!(frame.picture == *picture, "{dither:?} {has_file_palette} picture {i}");
                assert_eq!(frame.start, ms(40 * i));
            }
            assert_eq!(frames[8].delay, ms(680));
        }
    }
}

/// Several pictures are drawn and compressed at the same time.
#[test]
fn the_number_of_threads_changes_nothing() {
    // Smooth pictures that move, some with a hole, and one shown for longer.
    let pictures: Vec<Picture> = (0..40_u32)
        .map(|i| {
            let is_open = |x: u32, y: u32| i % 11 > 7 && x / 8 == i % 5 && y > 9;
            let pixel = |x: u32, y: u32| {
                let colour = [(3 * x + 5 * i) as u8, (4 * y) as u8, (x * y / 8) as u8];
                [colour[0], colour[1], colour[2], if is_open(x, y) { 0 } else { 255 }]
            };
            let samples = (0..40).flat_map(|y| (0..50).flat_map(move |x| pixel(x, y))).collect();
            picture(50, 40, PixelFormat::Rgba, samples)
        })
        .collect();
    let mut maker = PaletteMaker::new();
    for picture in &pictures {
        maker.add_picture(picture).unwrap();
    }
    for dither in [Dither::None, Dither::Ordered, Dither::ErrorDiffusion] {
        for palette in [None, Some(maker.finish())] {
            let made = |threads| {
                let palette = palette.clone();
                let options = GifOptions { dither, palette, tolerance: 2, threads, plays: 1 };
                let mut writer = GifWriter::new(Vec::new(), 50, 40, options).unwrap();
                for (picture, i) in pictures.iter().zip(0..) {
                    writer.write(picture, ms(if i < 30 { 40 * i } else { 5000 + 50 * i })).unwrap();
                }
                writer.finish(ms(9000)).unwrap()
            };
            let alone = made(1);
            for threads in [2, 5, 0] {
                assert!(made(threads) == alone, "{dither:?} with {threads} threads");
            }
        }
    }
}

#[test]
fn only_what_changes_is_written() {
    let mut samples: Vec<u8> = wavy(3 * 100 * 80, 5);
    let still = picture(100, 80, PixelFormat::Rgb24, samples.clone());
    for pixel in samples.chunks_mut(3).skip(100 * 40 + 30).take(8) {
        pixel.fill(200);
    }
    let moved = picture(100, 80, PixelFormat::Rgb24, samples.clone());
    let size = |second: Option<&Picture>, tolerance: u8| {
        let options = GifOptions { tolerance, ..GifOptions::default() };
        let mut writer = GifWriter::new(Vec::new(), 100, 80, options).unwrap();
        writer.write(&still, ms(0)).unwrap();
        if let Some(second) = second {
            writer.write(second, ms(100)).unwrap();
        }
        writer.finish(ms(200)).unwrap().len()
    };
    let one = size(None, 0);
    assert_eq!(size(Some(&still), 0), one);
    assert!(size(Some(&moved), 0) < one + 200);
    // Noise of one step over the whole picture goes with a tolerance of one.
    samples.iter_mut().step_by(2).for_each(|value| *value ^= 1);
    let noisy = picture(100, 80, PixelFormat::Rgb24, samples);
    assert!(size(Some(&noisy), 0) > one + 1000);
    assert!(size(Some(&noisy), 1) < one + 200);
}

#[test]
fn times_fit_the_file() {
    let pictures = moving(12);
    let times = |step: Duration, end: Duration| {
        let mut writer = GifWriter::new(Vec::new(), 37, 23, GifOptions::default()).unwrap();
        for (picture, i) in pictures.iter().zip(0..) {
            writer.write(picture, step * i).unwrap();
        }
        let file = writer.finish(end).unwrap();
        let frames = read(&file);
        assert!(frames.last().unwrap().picture == pictures[11]);
        let delays: Vec<u128> = frames.iter().map(|frame| frame.delay.as_millis() / 10).collect();
        delays
    };
    // 30 pictures a second do not drift, and of 100 every other one goes.
    let thirtieth = Duration::from_secs(1) / 30;
    assert_eq!(times(thirtieth, ms(400)), [3, 4, 3, 3, 4, 3, 3, 4, 3, 3, 4, 3]);
    assert_eq!(times(ms(10), ms(120)), [2; 6]);
    // Sixteen bits hold 655.35 seconds.
    let long = times(ms(100), Duration::from_secs(1000));
    assert_eq!(long[11..], [65_535, 100_000 - 110 - 65_535]);
    // A picture that goes away afterwards is there for all of its time.
    let mut writer = GifWriter::new(Vec::new(), 37, 23, GifOptions::default()).unwrap();
    writer.write(&pictures[0], ms(0)).unwrap();
    writer.write(&pictures[1], Duration::from_secs(700)).unwrap();
    let frames = read(&writer.finish(Duration::from_secs(701)).unwrap());
    let shown: Vec<_> = frames.into_iter().map(|frame| frame.picture).collect();
    assert!(shown == [&pictures[0], &pictures[0], &pictures[1]].map(Picture::clone));
}

#[test]
fn colours_in_between_are_mixed() {
    // A slope between two colours, more of them than the palette has.
    let slope = |x: u32| [40 + (x / 4) as u8, 160 - (x / 5) as u8, (x / 3) as u8];
    let samples: Vec<u8> = (0..64).flat_map(|_| (0..640).flat_map(slope)).collect();
    let slope = picture(640, 64, PixelFormat::Rgb24, samples.clone());
    let mut few = PaletteMaker::new();
    let three = vec![40, 160, 0, 120, 96, 106, 200, 33, 213];
    few.add_picture(&picture(3, 1, PixelFormat::Rgb24, three)).unwrap();
    let errors = [Dither::None, Dither::Ordered, Dither::ErrorDiffusion].map(|dither| {
        let options = GifOptions { dither, palette: Some(few.finish()), ..GifOptions::default() };
        let mut writer = GifWriter::new(Vec::new(), 640, 64, options).unwrap();
        writer.write(&slope, ms(0)).unwrap();
        let frames = read(&writer.finish(ms(100)).unwrap());
        // The error of the mean over blocks of 32x32.
        let sum = |samples: &[u8], size: usize, left: usize, channel: usize| -> i32 {
            let row = |y: usize| &samples[(y * 640 + left) * size..][..32 * size];
            let samples = (0..32).flat_map(|y| row(y)[channel..].iter().step_by(size));
            samples.map(|&sample| i32::from(sample)).sum()
        };
        let block = |at: usize| {
            let (left, channel) = (at / 3 * 32, at % 3);
            let found = sum(&frames[0].picture.planes[0], 4, left, channel);
            (found - sum(&samples, 3, left, channel)).abs() / 1024
        };
        (0..60).map(block).max().unwrap()
    });
    assert!(errors[0] > 25, "{errors:?}");
    assert!(errors[1] < 14, "{errors:?}");
    assert!(errors[2] < 6, "{errors:?}");
}

#[test]
fn what_gif_cannot_hold_is_refused() {
    let new = |width, height| GifWriter::new(Vec::new(), width, height, GifOptions::default());
    assert!(new(0, 5).is_err());
    assert!(new(65_536, 5).is_err());
    let yuv = |width| picture(width, 1, PixelFormat::Yuv444p, vec![0; width as usize]);
    let rgb = |width| picture(width, 1, PixelFormat::Rgb24, vec![0; 3 * width as usize]);
    let mut writer = new(2, 1).unwrap();
    assert!(writer.write(&yuv(2), ms(0)).is_err());
    assert!(writer.write(&rgb(3), ms(0)).is_err());
    writer.write(&rgb(2), ms(100)).unwrap();
    assert!(writer.write(&rgb(2), ms(50)).is_err());
    assert!(writer.finish(ms(200)).is_ok());
    assert!(new(2, 1).unwrap().finish(ms(1)).is_err());
}

#[test]
fn damaged_files_end_early() {
    let read_all = |data: &[u8]| {
        if let Ok(mut reader) = GifReader::new(data) {
            while let Ok(Some(_)) = reader.next_frame() {}
        }
    };
    damage(include_bytes!("../fixtures/gif-interlaced-90x80.gif"), read_all);
    let animation = include_bytes!("../fixtures/gif-animation-60x46.gif");
    damage(animation, read_all);
    // What came before a cut is still there.
    let mut reader = GifReader::new(&animation[..animation.len() - 100]).unwrap();
    assert!((0..4).all(|_| reader.next_frame().unwrap().is_some()));
    assert!(GifReader::new(b"GIF88a\x01\0\x01\0\0\0\0").is_err());
}
