//! Pictures of WebP files that lose something.

use std::io::Cursor;
use std::time::Duration;

use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::codec::webp::{
    self, can_take, encode_lossy, Effort, WebpOptions, WebpPicture, WebpReader, WebpWriter,
};
use lite_encoder::filter::{Matrix, Picture, PixelFormat, Range};

use super::wavy;

/// A picture of RGBA pixels with ramps, edges and a bit of noise. What `alpha` says
/// is how much the pixel at that place covers.
fn drawn(width: u32, height: u32, at: u32, alpha: impl Fn(u32, u32) -> u8) -> Picture {
    let noise = wavy((width * height) as usize, 9);
    let raw: Vec<u8> = noise
        .iter()
        .enumerate()
        .flat_map(|(i, &noise)| {
            let (x, y) = (i as u32 % width, i as u32 / width);
            let is_in_front = (at..at + 30).contains(&x) && (at / 2..at / 2 + 24).contains(&y);
            let [red, green, blue] = match is_in_front {
                true => [230, 60, 20 + (y % 16) as u8],
                false => [(x * 2 % 256) as u8 / 2 + 40, (y * 3 % 256) as u8 / 2 + 60, 90 + noise % 32],
            };
            [red, green, blue, alpha(x, y)]
        })
        .collect();
    Picture::from_raw(PixelFormat::Rgba, width, height, &raw).unwrap()
}

/// RGBA of any picture in RGB.
fn rgba(picture: &Picture) -> Vec<[u8; 4]> {
    let raw = picture.to_raw().unwrap();
    match picture.format {
        PixelFormat::Rgba => raw.as_chunks().0.to_vec(),
        PixelFormat::Rgb24 => raw.as_chunks().0.iter().map(|&[r, g, b]| [r, g, b, 255]).collect(),
        other => panic!("{other:?}"),
    }
}

/// The mean of the squared differences in brightness of what is seen. Colours have
/// half the size in these files, whatever the quality.
fn distance(now: &[[u8; 4]], before: &[[u8; 4]]) -> f64 {
    let light = |[red, green, blue, _]: &[u8; 4]| {
        0.299 * f64::from(*red) + 0.587 * f64::from(*green) + 0.114 * f64::from(*blue)
    };
    let seen = || now.iter().zip(before).filter(|(_, before)| before[3] > 0);
    let sum: f64 = seen().map(|(now, before)| (light(now) - light(before)).powi(2)).sum();
    sum / seen().count().max(1) as f64
}

/// The one picture of a file as a browser shows it.
fn shown(file: &[u8]) -> Vec<[u8; 4]> {
    rgba(&WebpReader::new(file).unwrap().next_frame().unwrap().unwrap().picture)
}

#[test]
fn quality_costs_bytes() {
    for (width, height) in [(1, 1), (2, 3), (16, 16), (131, 77)] {
        let picture = drawn(width, height, 10, |_, _| 255);
        for effort in [Effort::Fast, Effort::Normal, Effort::Slow] {
            let mut last = (0, f64::MAX);
            for quality in [0.0, 40.0, 75.0, 100.0] {
                let file = encode_lossy(&picture, YuvKind::JPEG, quality, effort).unwrap();
                let error = distance(&shown(&file), &rgba(&picture));
                assert!(file.len() >= last.0, "{} at {quality}", file.len());
                assert!(width < 100 || error < last.1, "{error} at {quality}");
                last = (file.len(), error);
            }
            assert!(last.1 < 20.0, "{} for {width}x{height}", last.1);
        }
    }
}

#[test]
fn alpha_loses_nothing() {
    let (width, height) = (131, 77);
    type Alpha = fn(u32, u32) -> u8;
    let kinds: [(&str, Alpha, usize); 4] = [
        ("a ramp", |x, _| (x * 2).min(255) as u8, 200),
        ("holes", |x, y| if (x / 20 + y / 20) % 2 == 0 { 255 } else { 0 }, 200),
        ("one pixel", |x, y| if (x, y) == (60, 40) { 0 } else { 255 }, 100),
        ("nothing", |_, _| 0, 60),
    ];
    for (what, alpha, most) in kinds {
        let picture = drawn(width, height, 10, alpha);
        let file = encode_lossy(&picture, YuvKind::JPEG, 80.0, Effort::Normal).unwrap();
        // RIFF, WEBP, then the head with its size and the flag for alpha.
        assert_eq!((&file[12..16], file[20], file[24], file[27]), (&b"VP8X"[..], 0x10, 130, 76));
        assert_eq!(&file[30..34], b"ALPH");
        let size = u32::from_le_bytes(file[34..38].try_into().unwrap()) as usize;
        assert!(size < most, "{size} bytes for the alpha of {what}");
        let WebpPicture::Lossy { picture: samples, alpha: Some(back) } = webp::decode(&file).unwrap().picture
        else {
            panic!("{what} has no alpha")
        };
        assert_eq!((samples.width, samples.height), (width, height));
        let expected: Vec<u8> = rgba(&picture).iter().map(|pixel| pixel[3]).collect();
        assert!(back.to_raw().unwrap() == expected, "{what}");
        let error = distance(&shown(&file), &rgba(&picture));
        assert!(error < 40.0, "{error} for {what}");
    }
    // What nobody sees costs nothing.
    let size = |alpha: Alpha| {
        let picture = drawn(320, 200, 10, alpha);
        encode_lossy(&picture, YuvKind::JPEG, 80.0, Effort::Normal).unwrap().len()
    };
    let (whole, half, none) = (size(|_, _| 255), size(|x, _| if x < 160 { 255 } else { 0 }), size(|_, _| 0));
    assert!(half < whole * 4 / 5 && none < 300, "{whole} {half} {none}");
}

#[test]
fn samples_of_video_stay_what_they_are() {
    let (width, height) = (35u32, 21u32);
    let samples = |limited: bool| -> Vec<u8> {
        let luma = (0..width * height).map(|i| i % width * 6 + i / width);
        let chroma = (0..2 * width.div_ceil(2) * height.div_ceil(2)).map(|i| 60 + i / 5);
        let into = |sample: u32| match limited {
            true => sample.clamp(16, 235) as u8,
            false => sample.min(255) as u8,
        };
        luma.chain(chroma).map(into).collect()
    };
    let bt601 = |range| YuvKind { range, ..YuvKind::JPEG };
    let limited = Picture::from_raw(PixelFormat::Yuv420p, width, height, &samples(true)).unwrap();
    let file = encode_lossy(&limited, bt601(Range::Limited), 100.0, Effort::Slow).unwrap();
    let WebpPicture::Lossy { picture, alpha: None } = webp::decode(&file).unwrap().picture else {
        panic!("it has alpha")
    };
    let largest = |now: &[u8], before: &[u8]| now.iter().zip(before).map(|(a, b)| a.abs_diff(*b)).max();
    let back = picture.to_raw().unwrap();
    assert!(largest(&back, &samples(true)) <= Some(8), "{:?}", largest(&back, &samples(true)));
    // The full range becomes the limited one.
    let full = Picture::from_raw(PixelFormat::Yuv420p, width, height, &samples(false)).unwrap();
    let file = encode_lossy(&full, bt601(Range::Full), 100.0, Effort::Slow).unwrap();
    let WebpPicture::Lossy { picture, .. } = webp::decode(&file).unwrap().picture else { panic!() };
    let luma = (width * height) as usize;
    let expected: Vec<u8> = samples(false)
        .iter()
        .enumerate()
        .map(|(i, &x)| match i < luma {
            true => (f64::from(x) * 219.0 / 255.0 + 16.0).round() as u8,
            false => ((f64::from(x) - 128.0) * 224.0 / 255.0 + 128.0).round() as u8,
        })
        .collect();
    let back = picture.to_raw().unwrap();
    assert!(largest(&back, &expected) <= Some(8), "{:?}", largest(&back, &expected));
    // Grey stays grey.
    let gray: Vec<u8> = (0..=255).collect();
    let gray = Picture::from_raw(PixelFormat::Gray, 64, 4, &gray).unwrap();
    let file = encode_lossy(&gray, YuvKind::JPEG, 100.0, Effort::Normal).unwrap();
    for (i, [red, green, blue, _]) in shown(&file).into_iter().enumerate() {
        assert!([red, green, blue].iter().all(|&x| usize::from(x).abs_diff(i) < 6), "{red} {green} {blue} at {i}");
    }
}

#[test]
fn what_the_format_does_not_have_is_refused() {
    let bt709 = YuvKind { matrix: Matrix::Bt709, range: Range::Limited, ..YuvKind::JPEG };
    assert!(!can_take(PixelFormat::Yuv420p, bt709) && can_take(PixelFormat::Rgba, bt709));
    let picture = Picture::new(PixelFormat::Yuv420p, 16, 16).unwrap();
    assert!(encode_lossy(&picture, bt709, 75.0, Effort::Fast).is_err());
    // Lossless files can have one more.
    let wide = Picture::new(PixelFormat::Rgb24, 16_384, 1).unwrap();
    assert!(encode_lossy(&wide, YuvKind::JPEG, 75.0, Effort::Fast).is_err());
    assert!(webp::encode_lossless(&wide, Effort::Fast).is_ok());
}

fn animation(pictures: &[Picture], options: WebpOptions) -> Vec<u8> {
    let (width, height) = (pictures[0].width, pictures[0].height);
    let mut writer = WebpWriter::new(Cursor::new(Vec::new()), width, height, options).unwrap();
    for (picture, start) in pictures.iter().zip(0..) {
        writer.write(picture, YuvKind::JPEG, Duration::from_millis(40 * start)).unwrap();
    }
    writer.finish(Duration::from_millis(40 * pictures.len() as u64)).unwrap().into_inner()
}

#[test]
fn animations_draw_only_what_changes() {
    type Alpha = fn(u32, u32) -> u8;
    let kinds: [(&str, Alpha); 3] = [
        ("opaque", |_, _| 255),
        ("a hole that stays", |x, y| if x > 100 && y < 20 { 0 } else { 255 }),
        ("half transparent", |x, _| if x < 90 { 255 } else { 120 }),
    ];
    for (what, alpha) in kinds {
        let pictures: Vec<_> = (0..7).map(|n| drawn(163, 121, 9 * n, alpha)).collect();
        let options = WebpOptions { quality: Some(85.0), effort: Effort::Fast, plays: 0, threads: 1 };
        let file = animation(&pictures, options.clone());
        let mut reader = WebpReader::new(&file[..]).unwrap();
        for (n, picture) in pictures.iter().enumerate() {
            let frame = reader.next_frame().unwrap().unwrap();
            assert_eq!(frame.start.as_millis(), 40 * n as u128);
            let (now, before) = (rgba(&frame.picture), rgba(picture));
            let same = now.iter().zip(&before).all(|(now, before)| now[3] == before[3]);
            assert!(same, "the alpha of {what} in {n}");
            let error = distance(&now, &before);
            assert!(error < 40.0, "{error} for {what} in {n}");
        }
        assert!(reader.next_frame().unwrap().is_none());
        let first = animation(&pictures[..1], options.clone()).len();
        assert!(file.len() < 4 * first, "{} and {first} for {what}", file.len());
        for threads in [2, 5, 0] {
            assert!(animation(&pictures, WebpOptions { threads, ..options.clone() }) == file, "{what}");
        }
    }
    // One that stays is written once, and is a still picture then.
    let picture = drawn(50, 40, 5, |_, _| 255);
    let options = WebpOptions { quality: Some(75.0), effort: Effort::Fast, ..Default::default() };
    let file = animation(&[picture.clone(), picture.clone()], options);
    assert!(file == encode_lossy(&picture, YuvKind::JPEG, 75.0, Effort::Fast).unwrap());
}
