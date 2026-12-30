use std::io::Cursor;
use std::time::Duration;

use lite_encoder::codec::deflate::crc32;
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::codec::webp::{
    self, encode_lossless, Effort, WebpFrame, WebpOptions, WebpPicture, WebpReader, WebpWriter,
};
use lite_encoder::demux::images::{ImageFormat, StillImage};
use lite_encoder::filter::{Picture, PixelFormat};
use lite_encoder::media::Rotation;

use super::{damage, wavy};

const PHOTO: &[u8] = include_bytes!("../fixtures/webp-photo-61x43.webp");
const ALPHA: &[u8] = include_bytes!("../fixtures/webp-alpha-61x43.webp");
const DRAWN: &[u8] = include_bytes!("../fixtures/webp-drawn-61x43.webp");
const LOSSY: &[u8] = include_bytes!("../fixtures/webp-lossy-alpha-61x43.webp");
const MOVING: &[u8] = include_bytes!("../fixtures/webp-animation-61x43.webp");

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Normal, Effort::Slow];

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const CLEAR: [u8; 4] = [0; 4];

fn ms(time: u64) -> Duration {
    Duration::from_millis(time)
}

/// A picture of RGBA pixels.
fn rgba(width: u32, pixels: &[[u8; 4]]) -> Picture {
    let height = pixels.len() as u32 / width;
    Picture::from_raw(PixelFormat::Rgba, width, height, pixels.as_flattened()).unwrap()
}

/// The pixels of a picture in RGBA. Those that nobody sees have no colour.
fn pixels(picture: &Picture) -> Vec<[u8; 4]> {
    let raw = picture.to_raw().unwrap();
    let pixels: Vec<[u8; 4]> = match picture.format {
        PixelFormat::Rgba => raw.as_chunks().0.to_vec(),
        PixelFormat::Rgb24 => {
            raw.as_chunks().0.iter().map(|&[red, green, blue]| [red, green, blue, 255]).collect()
        }
        other => panic!("{other:?}"),
    };
    pixels.into_iter().map(|pixel| if pixel[3] == 0 { CLEAR } else { pixel }).collect()
}

fn sum(picture: &Picture) -> u32 {
    crc32(pixels(picture).as_flattened())
}

fn still(file: &[u8]) -> Picture {
    StillImage::decode(file).unwrap().to_rgb().unwrap()
}

fn read(file: &[u8]) -> Vec<WebpFrame> {
    let mut reader = WebpReader::new(file).unwrap();
    std::iter::from_fn(|| reader.next_frame().unwrap()).collect()
}

fn write(pictures: &[(Picture, u64)], end: u64, options: WebpOptions) -> Vec<u8> {
    let first = &pictures[0].0;
    let out = Cursor::new(Vec::new());
    let mut writer = WebpWriter::new(out, first.width, first.height, options).unwrap();
    for (picture, start) in pictures {
        writer.write(picture, YuvKind::JPEG, ms(*start)).unwrap();
    }
    writer.finish(ms(end)).unwrap().into_inner()
}

#[test]
fn files_of_libwebp_are_the_same_as_there() {
    for (file, expected) in [(PHOTO, 0x384f_3857), (ALPHA, 0x93de_fb64), (DRAWN, 0x9db3_c28f)] {
        assert_eq!(ImageFormat::from_bytes(file), Some(ImageFormat::Webp));
        assert!(!webp::is_animated(file));
        let picture = still(file);
        assert_eq!((picture.width, picture.height, sum(&picture)), (61, 43, expected));
    }
    // As it is stored, which is what ffmpeg gives.
    let WebpPicture::Lossy { picture, alpha } = webp::decode(LOSSY).unwrap().picture else {
        panic!("it is lossy");
    };
    let planes = [picture.to_raw().unwrap(), alpha.unwrap().to_raw().unwrap()].concat();
    assert_eq!(crc32(&planes), 0x41d5_4191);
}

/// Pillow gives the same but for single steps, since it rounds in another way
/// where samples of video become RGB.
#[test]
fn animations_are_drawn_piece_by_piece() {
    assert!(webp::is_animated(MOVING));
    let reader = WebpReader::new(MOVING).unwrap();
    assert_eq!((reader.width(), reader.height(), reader.plays()), (61, 43, 3));
    let frames = read(MOVING);
    let times: Vec<_> = frames.iter().map(|frame| frame.start.as_millis()).collect();
    // The 5 ms of the fourth picture are 100 in every browser.
    assert_eq!(times, [0, 70, 200, 240, 340, 540]);
    assert_eq!(frames[5].delay, ms(90));
    let sums: Vec<u32> = frames.iter().map(|frame| sum(&frame.picture)).collect();
    assert_eq!(sums, SUMS, "{sums:08x?}");
    // The still picture of an animation is its first.
    assert_eq!(webp::decode(MOVING).unwrap().rotation, Rotation::None);
}

const SUMS: [u32; 6] =
    [0x7b4c_04a0, 0x9cdb_77de, 0xb0c3_03be, 0x386e_34b8, 0x422e_cd94, 0xa470_8eae];

/// Pictures that need all that the format has.
fn many_kinds() -> Vec<(&'static str, Picture)> {
    let noise = |length: usize| wavy(4 * length, 5).as_chunks::<4>().0.to_vec();
    let opaque = |pixels: Vec<[u8; 4]>| -> Vec<[u8; 4]> {
        pixels.into_iter().map(|[red, green, blue, _]| [red, green, blue, 255]).collect()
    };
    let of_colours = |count: u32| -> Vec<[u8; 4]> {
        let spread = wavy(97 * 31, 9);
        let colour = |n: u32| [(n * 37) as u8, (n * 91) as u8, n as u8, 255];
        spread.iter().map(|&n| colour(u32::from(n) * count / 256)).collect()
    };
    let grid = |width: u32, height: u32, pixel: &dyn Fn(u32, u32) -> [u8; 4]| -> Vec<[u8; 4]> {
        (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).map(|(x, y)| pixel(x, y)).collect()
    };
    let mut all = vec![
        ("one pixel", rgba(1, &[RED])),
        ("one clear pixel", rgba(1, &[CLEAR])),
        ("one colour", rgba(200, &vec![BLUE; 200 * 90])),
        ("a row", rgba(300, &opaque(noise(300)))),
        ("a column", rgba(1, &noise(300))),
        ("noise with alpha", rgba(41, &noise(41 * 23))),
        ("noise with holes", {
            let pixels = noise(83 * 57).into_iter().enumerate();
            let is_clear = |i: usize| i % 83 < 9 || i / 83 < 3 || i.is_multiple_of(7) || i / 83 % 11 > 8;
            rgba(83, &pixels.map(|(i, p)| if is_clear(i) { CLEAR } else { p }).collect::<Vec<_>>())
        }),
        ("noise", rgba(64, &opaque(noise(64 * 64)))),
        ("a ramp", rgba(256, &grid(256, 40, &|x, y| [x as u8, (x + y) as u8, 3 * y as u8, 255]))),
        ("tiles", rgba(240, &grid(240, 130, &|x, y| {
            let n = ((x % 24) * 7 + (y % 13) * 31) as u8;
            [n, n.wrapping_mul(3), n ^ 0x55, 255]
        }))),
        ("half drawn, half noise", {
            let mut pixels = opaque(noise(160 * 120));
            let drawn = pixels.iter_mut().enumerate().filter(|(i, _)| i % 160 < 80);
            drawn.for_each(|(i, pixel)| *pixel = if i / 160 % 9 < 2 { RED } else { BLUE });
            rgba(160, &pixels)
        }),
    ];
    for count in [2, 3, 4, 15, 16, 17, 255] {
        all.push(("few colours", rgba(97, &of_colours(count))));
    }
    all
}

#[test]
fn whatever_is_written_comes_back() {
    std::thread::scope(|scope| {
        for effort in EFFORTS {
            scope.spawn(move || {
                for (what, picture) in many_kinds() {
                    let file = encode_lossless(&picture, effort).unwrap();
                    let back = webp::decode(&file).unwrap().picture;
                    let WebpPicture::Lossless(back) = back else { panic!("{what} is lossy") };
                    assert_eq!((back.width, back.height), (picture.width, picture.height));
                    assert!(pixels(&back) == pixels(&picture), "{what} with {effort:?}");
                }
            });
        }
    });
}

#[test]
fn files_get_smaller_with_more_work() {
    let photo = still(PHOTO);
    let sizes = EFFORTS.map(|effort| encode_lossless(&photo, effort).unwrap().len());
    assert!(sizes[2] <= sizes[1] && sizes[1] <= sizes[0], "{sizes:?}");
    // That of libwebp with its highest effort.
    assert!(sizes[1] < PHOTO.len() * 102 / 100, "{sizes:?} and {}", PHOTO.len());
    // Repeated tiles and plain areas take next to nothing.
    let size_of = |name: &str| {
        let kinds = many_kinds();
        let (_, picture) = kinds.iter().find(|(what, _)| *what == name).unwrap();
        encode_lossless(picture, Effort::Normal).unwrap().len()
    };
    assert!(size_of("one colour") < 50 && size_of("tiles") < 1200, "{}", size_of("tiles"));
}

#[test]
fn other_formats_are_taken_or_refused() {
    let gray = Picture::from_raw(PixelFormat::Gray, 3, 1, &[0, 100, 255]).unwrap();
    let back = still(&encode_lossless(&gray, Effort::Fast).unwrap());
    assert_eq!(pixels(&back), [[0, 0, 0, 255], [100, 100, 100, 255], [255; 4]]);
    let bgra = Picture::from_raw(PixelFormat::Bgra, 1, 1, &[1, 2, 3, 4]).unwrap();
    assert_eq!(pixels(&still(&encode_lossless(&bgra, Effort::Fast).unwrap())), [[3, 2, 1, 4]]);
    let yuv = Picture::new(PixelFormat::Yuv420p, 16, 16).unwrap();
    assert!(encode_lossless(&yuv, Effort::Fast).is_err());
    // More than the format can say.
    let wide = WebpWriter::new(Cursor::new(Vec::new()), 16_385, 1, WebpOptions::default());
    assert!(wide.err().unwrap().to_string().contains("16384"));
    assert!(WebpWriter::new(Cursor::new(Vec::new()), 0, 5, WebpOptions::default()).is_err());
}

/// Pictures of 50x37 in which something moves.
fn moving(count: u32, has_alpha: bool) -> Vec<Picture> {
    let ground = wavy(4 * 50 * 37, 3);
    let picture = |n: u32| {
        let mut pixels: Vec<[u8; 4]> = ground.as_chunks().0.to_vec();
        for (i, pixel) in pixels.iter_mut().enumerate() {
            let (x, y) = (i as u32 % 50, i as u32 / 50);
            if !has_alpha {
                pixel[3] = 255;
            }
            if (3 * n + 1..3 * n + 12).contains(&x) && (2 * n + 1..2 * n + 9).contains(&y) {
                *pixel = if has_alpha && n % 3 == 1 { [9, 200, 30, 100] } else { RED };
            }
        }
        rgba(50, &pixels)
    };
    (0..count).map(picture).collect()
}

#[test]
fn animations_come_back() {
    for has_alpha in [false, true] {
        let times = [0, 40, 80, 500, 501, 1000, 1200, 1300, 1377];
        let pictures: Vec<_> = moving(9, has_alpha).into_iter().zip(times).collect();
        let options = WebpOptions { quality: None, effort: Effort::Fast, plays: 7, threads: 1 };
        let file = write(&pictures, 1500, options.clone());
        assert!(webp::is_animated(&file));
        assert_eq!(WebpReader::new(&file[..]).unwrap().plays(), 7);
        assert_eq!(u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize, file.len() - 8);
        let frames = read(&file);
        assert_eq!(frames.len(), 9);
        for (frame, (picture, _)) in frames.iter().zip(&pictures) {
            assert!(pixels(&frame.picture) == pixels(picture), "at {:?}", frame.start);
        }
        // Only what changed is there again.
        assert!(file.len() < 2 * encode_lossless(&pictures[0].0, Effort::Fast).unwrap().len());
        for threads in [2, 5, 0] {
            assert!(write(&pictures, 1500, WebpOptions { threads, ..options.clone() }) == file);
        }
    }
}

#[test]
fn a_picture_that_stays_is_written_once() {
    let [first, second] = &moving(2, false)[..] else { unreachable!() };
    let options = || WebpOptions { effort: Effort::Fast, ..Default::default() };
    let at = |pictures: &[(&Picture, u64)], end| {
        let pictures: Vec<_> = pictures.iter().map(|&(p, start)| (p.clone(), start)).collect();
        write(&pictures, end, options())
    };
    let frames = read(&at(&[(first, 0), (first, 100), (second, 200), (second, 250)], 300));
    let times: Vec<_> = frames.iter().map(|f| (f.start, f.delay)).collect();
    assert_eq!(times, [(ms(0), ms(200)), (ms(200), ms(100))]);
    // Of two at the same time the last one counts.
    let frames = read(&at(&[(first, 0), (second, 50), (first, 50), (second, 90)], 120));
    let shown: Vec<_> = frames.iter().map(|f| pixels(&f.picture) == pixels(first)).collect();
    assert_eq!(shown, [true, true, false]);
    // One picture is a still one.
    let file = at(&[(first, 0), (first, 40)], 80);
    assert!(!webp::is_animated(&file) && file == encode_lossless(first, Effort::Fast).unwrap());
    let empty = WebpWriter::new(Cursor::new(Vec::new()), 4, 4, options()).unwrap();
    assert!(empty.finish(ms(100)).is_err());
    let mut writer = WebpWriter::new(Cursor::new(Vec::new()), 4, 4, options()).unwrap();
    assert!(writer.write(first, YuvKind::JPEG, ms(0)).is_err(), "it has another size");
}

fn chunk(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = [&name[..], &(body.len() as u32).to_le_bytes(), body].concat();
    out.resize(out.len().next_multiple_of(2), 0);
    out
}

fn file(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body = chunks.concat();
    [&b"RIFF"[..], &(body.len() as u32 + 4).to_le_bytes(), b"WEBP", &body].concat()
}

/// A picture of an animation. `place` is where it goes, in twos.
fn part(place: [u8; 2], flags: u8, width: u32, pixels: &[[u8; 4]]) -> Vec<u8> {
    let height = pixels.len() as u32 / width;
    let picture = encode_lossless(&rgba(width, pixels), Effort::Fast).unwrap();
    let number = |n: u32| n.to_le_bytes()[..3].to_vec();
    let numbers = [place[0].into(), place[1].into(), width - 1, height - 1, 50].map(number);
    chunk(b"ANMF", &[&numbers.concat(), &[flags][..], &picture[12..]].concat())
}

#[test]
fn pictures_are_cleared_and_blended_as_they_ask() {
    const HALF: [u8; 4] = [0, 0, 255, 128];
    let head = |width: u8| chunk(b"VP8X", &[0x12, 0, 0, 0, width - 1, 0, 0, 0, 0, 0]);
    let anim = chunk(b"ANIM", &[1, 2, 3, 4, 0, 0]);
    let parts = [
        head(4),
        anim.clone(),
        part([0, 0], 2, 4, &[RED; 4]),
        // Half of it over red, and all of it is cleared afterwards.
        part([1, 0], 1, 2, &[HALF, CLEAR]),
        part([0, 0], 0, 1, &[BLUE]),
        // Without blending what is clear replaces what was there.
        part([0, 0], 2, 2, &[CLEAR, HALF]),
    ];
    let frames: Vec<_> = read(&file(&parts)).iter().map(|frame| pixels(&frame.picture)).collect();
    let mixed = [127, 0, 128, 255];
    assert_eq!(frames[0], [RED; 4]);
    assert_eq!(frames[1], [RED, RED, mixed, RED]);
    assert_eq!(frames[2], [BLUE, RED, CLEAR, CLEAR]);
    assert_eq!(frames[3], [CLEAR, HALF, CLEAR, CLEAR]);
    // What does not fit ends the animation, or is an error in front.
    let wide = part([1, 0], 2, 3, &[RED; 3]);
    let good = part([0, 0], 2, 4, &[RED; 4]);
    assert_eq!(read(&file(&[head(4), anim.clone(), good, wide.clone()])).len(), 1);
    assert!(WebpReader::new(file(&[head(4), anim, wide])).unwrap().next_frame().is_err());
}

#[test]
fn what_the_file_says_about_a_picture_is_seen() {
    let picture = encode_lossless(&rgba(2, &[RED, BLUE]), Effort::Fast).unwrap();
    // A TIFF header, and one field: the orientation, 6.
    let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    let head = chunk(b"VP8X", &[0x28, 0, 0, 0, 1, 0, 0, 0, 0, 0]);
    let parts = [head, chunk(b"ICCP", b"colours"), picture[12..].to_vec(), chunk(b"EXIF", exif)];
    let image = webp::decode(&file(&parts)).unwrap();
    assert_eq!(image.rotation, Rotation::Clockwise90);
    assert_eq!(image.icc_profile.as_deref(), Some(&b"colours"[..]));
    let StillImage { rotation, .. } = StillImage::decode(&file(&parts)).unwrap();
    assert_eq!(rotation, Rotation::Clockwise90);
}

#[test]
fn damage_is_an_error_and_nothing_worse() {
    std::thread::scope(|scope| {
        for file in [PHOTO, ALPHA, DRAWN, LOSSY, MOVING] {
            scope.spawn(move || {
                damage(file, |data| {
                    if let Ok(mut reader) = WebpReader::new(data) {
                        while let Ok(Some(_)) = reader.next_frame() {}
                    }
                });
            });
        }
    });
    // The largest picture there can be, of which nothing is there.
    let start = std::time::Instant::now();
    let head = [0x2f, 0xff, 0xff, 0xff, 0x0f, 0, 0, 0];
    assert!(webp::decode(&file(&[chunk(b"VP8L", &head)])).is_err());
    assert!(start.elapsed() < Duration::from_secs(5));
}
