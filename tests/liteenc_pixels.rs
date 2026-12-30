//! `liteenc` from picture files to picture files: nothing of their colours and
//! of what is transparent gets lost on the way. And WebP, still and moving.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::codec::deflate::Effort;
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::codec::webp::{self, WebpReader};
use lite_encoder::demux::images::{ImageFormat, StillImage};
use lite_encoder::filter::{Picture, PixelFormat};
use lite_encoder::mux::images::{encode_image, ImageOptions};

const VIDEO: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const JPEG: &[u8] = include_bytes!("fixtures/jpeg-restarts-45x35.jpg");
const LOSSY: &[u8] = include_bytes!("fixtures/webp-lossy-alpha-61x43.webp");
const GIF: &[u8] = include_bytes!("fixtures/gif-animation-60x46.gif");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn write(&self, name: &str, data: &[u8]) {
        std::fs::write(self.0.join(name), data).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// The exit code and what `liteenc` says, run in the folder.
    fn run(&self, args: &str) -> (i32, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split(' '))
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        (run.status.code().expect("exit code"), message)
    }

    fn make(&self, args: &str) -> String {
        let (code, message) = self.run(args);
        assert_eq!(code, 0, "{args}: {message}");
        message
    }

    fn pixels(&self, name: &str) -> (u32, Vec<[u8; 4]>) {
        pixels(&self.read(name))
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The width of a picture file, and its pixels in RGBA. Those that nobody sees
/// have no colour.
fn pixels(file: &[u8]) -> (u32, Vec<[u8; 4]>) {
    let picture = StillImage::decode(file).unwrap().to_rgb().unwrap();
    let raw = picture.to_raw().unwrap();
    let mut pixels: Vec<[u8; 4]> = match picture.format {
        PixelFormat::Rgba => raw.as_chunks().0.to_vec(),
        _ => raw.as_chunks().0.iter().map(|&[red, green, blue]| [red, green, blue, 255]).collect(),
    };
    pixels.iter_mut().filter(|pixel| pixel[3] == 0).for_each(|pixel| *pixel = [0; 4]);
    (picture.width, pixels)
}

fn encode(picture: &Picture, format: ImageFormat) -> Vec<u8> {
    let options = ImageOptions { effort: Effort::Fast, ..Default::default() };
    encode_image(picture, YuvKind::JPEG, format, &options).unwrap()
}

/// Stripes of two pixels, red and blue, of which every third row is half
/// transparent if there is alpha. In 4:2:0 with chroma on the left, and in half
/// the size, they would run into each other.
fn stripes(format: PixelFormat) -> Picture {
    let (width, height) = (48, 24);
    let mut raw = Vec::new();
    for (y, x) in (0..height).flat_map(|y| (0..width).map(move |x| (y, x))) {
        let mut pixel = if x / 2 % 2 == 0 { [250, 10, 0, 255] } else { [0, 20, 240, 255] };
        if y / 2 % 3 == 0 {
            pixel[3] = 100;
        }
        raw.extend_from_slice(if format == PixelFormat::Rgba { &pixel } else { &pixel[..3] });
    }
    Picture::from_raw(format, width, height, &raw).unwrap()
}

#[test]
fn files_keep_every_pixel() {
    let folder = Folder::new("pixels");
    folder.write("alpha.png", &encode(&stripes(PixelFormat::Rgba), ImageFormat::Png));
    folder.write("rgb.bmp", &encode(&stripes(PixelFormat::Rgb24), ImageFormat::Bmp));
    folder.write("photo.jpg", JPEG);
    folder.write("lossy.webp", LOSSY);
    folder.write("moving.gif", GIF);
    for input in ["alpha.png", "rgb.bmp", "photo.jpg", "lossy.webp", "moving.gif"] {
        let (width, expected) = folder.pixels(input);
        for output in ["out.png", "out.bmp", "out.webp"] {
            folder.make(&format!("-y -i {input} -frames:v 1 -lossless 1 {output}"));
            assert!(folder.pixels(output) == (width, expected.clone()), "{input} to {output}");
        }
    }
    // Raw pictures as well.
    folder.write("in.rgb", &stripes(PixelFormat::Rgb24).to_raw().unwrap());
    folder.make("-y -f rawvideo -pix_fmt rgb24 -s 48x24 -i in.rgb out.png");
    assert!(folder.pixels("out.png") == folder.pixels("rgb.bmp"));
}

#[test]
fn filters_keep_colours_and_transparency() {
    let folder = Folder::new("pixels-filtered");
    folder.write("alpha.png", &encode(&stripes(PixelFormat::Rgba), ImageFormat::Png));
    folder.write("rgb.bmp", &encode(&stripes(PixelFormat::Rgb24), ImageFormat::Bmp));
    for input in ["alpha.png", "rgb.bmp"] {
        let (width, whole) = folder.pixels(input);
        // Every second pixel of every second row.
        let width = width as usize;
        let rows = whole.chunks(width).step_by(2);
        let half: Vec<_> = rows.flat_map(|row| row.iter().step_by(2).copied()).collect();
        for output in ["out.png", "out.webp"] {
            for how in ["-vf scale=24:-1:flags=neighbor", "-vf scale=iw/2:ih/2:flags=neighbor,null"] {
                folder.make(&format!("-y -i {input} {how} -lossless 1 {output}"));
                assert!(folder.pixels(output) == (24, half.clone()), "{input} {how} {output}");
            }
        }
        folder.make(&format!("-y -i {input} -vf hflip out.png"));
        let turned: Vec<_> =
            whole.chunks(width).flat_map(|row| row.iter().rev().copied()).collect();
        assert!(folder.pixels("out.png") == (48, turned), "{input}");
    }
}

#[test]
fn numbered_files_get_the_size_of_the_first() {
    let folder = Folder::new("pixels-sizes");
    let plain = |width, height, colour: [u8; 4]| {
        let raw = [colour].repeat((width * height) as usize).into_flattened();
        encode(&Picture::from_raw(PixelFormat::Rgba, width, height, &raw).unwrap(), ImageFormat::Png)
    };
    folder.write("a1.png", &plain(20, 10, [200, 100, 50, 255]));
    folder.write("a2.png", &plain(31, 40, [10, 220, 30, 90]));
    folder.make("-i a%d.png -lossless 1 b%d.webp");
    assert!(folder.pixels("b1.webp") == (20, vec![[200, 100, 50, 255]; 200]));
    assert!(folder.pixels("b2.webp") == (20, vec![[10, 220, 30, 90]; 200]));
}

#[test]
fn a_video_becomes_a_moving_webp_file_and_a_video_again() {
    let folder = Folder::new("pixels-webp");
    folder.write("in.mp4", VIDEO);
    folder.make("-i in.mp4 -an -r 5 -vf scale=88:-2 -frames:v 4 a%d.png");
    let message =
        folder.make("-i in.mp4 -an -r 5 -vf scale=88:-2 -frames:v 4 -loop 0 -lossless 1 out.webp");
    assert!(message.contains("webp, to 'out.webp': 4 frames"), "{message}");
    let file = folder.read("out.webp");
    let mut reader = WebpReader::new(&file[..]).unwrap();
    assert_eq!(reader.plays(), 0);
    for number in 1..=4 {
        let frame = reader.next_frame().unwrap().unwrap();
        assert_eq!(frame.start.as_millis(), 200 * (number - 1));
        assert_eq!(frame.delay.as_millis(), 200);
        let raw = frame.picture.to_raw().unwrap();
        assert!(raw.as_chunks().0 == folder.pixels(&format!("a{number}.png")).1, "{number}");
    }
    assert!(reader.next_frame().unwrap().is_none());
    // And back.
    folder.make("-i out.webp b%d.png");
    for number in 1..=4 {
        let [a, b] = ["a", "b"].map(|name| folder.pixels(&format!("{name}{number}.png")));
        assert!(a == b, "{number}");
    }
    let message = folder.make("-i out.webp -c:v h264 -r 10 out.mp4");
    assert!(message.contains("8 packets"), "{message}");
}

#[test]
fn webp_files_have_one_picture_or_many() {
    let folder = Folder::new("pixels-one");
    folder.write("in.mp4", VIDEO);
    folder.make("-i in.mp4 -frames:v 1 -lossless 1 one.webp");
    folder.make("-i in.mp4 -frames:v 1 one.png");
    assert!(!webp::is_animated(&folder.read("one.webp")));
    assert!(folder.pixels("one.webp") == folder.pixels("one.png"));
    // Smaller than PNG, and smaller still with more work.
    let size = |name: &str| folder.read(name).len();
    folder.make("-i one.png -c:v libwebp -lossless 1 -compression_level 0 fast.webp");
    folder.make("-i one.png -lossless 1 -compression_level 6 slow.webp");
    assert!(size("slow.webp") <= size("one.webp") && size("one.webp") < size("fast.webp"));
    assert!(size("one.webp") < size("one.png"), "{} {}", size("one.webp"), size("one.png"));
    // It plays once unless `-loop` says otherwise.
    folder.make("-i in.mp4 -an -s 32x26 -frames:v 3 many.webp");
    assert_eq!(WebpReader::new(folder.read("many.webp")).unwrap().plays(), 1);
    // A name with a number is for files of one picture each.
    folder.make("-i in.mp4 -an -s 32x26 -frames:v 3 w%d.webp");
    assert!((1..=3).all(|n| !webp::is_animated(&folder.read(&format!("w{n}.webp")))));
    folder.make("-loop 1 -i w2.webp -t 0.4 -c:v h264 still.mp4");
    let (code, message) = folder.run("-i in.mp4 -loop 2 out.jpg");
    assert!(code != 0 && message.contains(".gif and .webp"), "{message}");
    let (code, message) = folder.run("-i in.mp4 -q:v 80 out.jpg");
    assert!(code != 0 && message.contains("1 (best) to 31"), "{message}");
}

/// The mean of the squared differences in brightness where something is seen, and
/// whether the alpha is the same. Colours have half the size in lossy files.
fn distance(now: &[[u8; 4]], before: &[[u8; 4]]) -> (f64, bool) {
    assert_eq!(now.len(), before.len());
    let light = |[red, green, blue, _]: &[u8; 4]| {
        0.299 * f64::from(*red) + 0.587 * f64::from(*green) + 0.114 * f64::from(*blue)
    };
    let seen = || now.iter().zip(before).filter(|(_, before)| before[3] > 0);
    let sum: f64 = seen().map(|(now, before)| (light(now) - light(before)).powi(2)).sum();
    let is_same = now.iter().zip(before).all(|(now, before)| now[3] == before[3]);
    (sum / seen().count().max(1) as f64, is_same)
}

#[test]
fn webp_files_lose_a_little_unless_they_may_not() {
    let folder = Folder::new("pixels-lossy");
    folder.write("in.mp4", VIDEO);
    folder.make("-i in.mp4 -frames:v 1 one.png");
    folder.make("-i in.mp4 -frames:v 1 exact.webp -lossless 1");
    folder.make("-i in.mp4 -frames:v 1 usual.webp");
    let (_, expected) = folder.pixels("one.png");
    let sizes = ["-q:v 20", "-q:v 75", "-c:v libwebp -quality 95", "-q:v 100"].map(|how| {
        folder.make(&format!("-y -i in.mp4 -frames:v 1 {how} out.webp"));
        let (error, _) = distance(&folder.pixels("out.webp").1, &expected);
        assert!(error < 60.0, "{error} with {how}");
        if how == "-q:v 75" {
            assert!(folder.read("out.webp") == folder.read("usual.webp"));
        }
        folder.read("out.webp").len()
    });
    assert!(sizes.is_sorted_by(|a, b| a < b), "{sizes:?}");
    assert!(sizes[2] < folder.read("exact.webp").len(), "{sizes:?}");
    // From RGB, and through filters. Alpha stays as it is.
    folder.write("alpha.png", &encode(&stripes(PixelFormat::Rgba), ImageFormat::Png));
    let (width, stripes) = folder.pixels("alpha.png");
    for how in ["-frames:v 1", "-vf null", "-vf format=rgba"] {
        folder.make(&format!("-y -i alpha.png {how} -q:v 90 out.webp"));
        let (across, pixels) = folder.pixels("out.webp");
        let (error, is_same) = distance(&pixels, &stripes);
        // Chroma has half the size, and these stripes are two pixels wide: red and
        // blue run into each other.
        assert!(across == width && is_same && error < 900.0, "{error} {is_same} {how}");
    }
    // A moving one.
    folder.make("-i in.mp4 -an -r 5 -vf scale=88:-2 -frames:v 4 a%d.png");
    folder.make("-i in.mp4 -an -r 5 -vf scale=88:-2 -frames:v 4 -q:v 90 moving.webp");
    folder.make("-i moving.webp b%d.png");
    for number in 1..=4 {
        let [a, b] = ["a", "b"].map(|name| folder.pixels(&format!("{name}{number}.png")).1);
        let (error, _) = distance(&b, &a);
        assert!(error < 10.0, "{error} in {number}");
    }
}

#[test]
fn raw_pictures_are_those_of_the_file() {
    let folder = Folder::new("pixels-raw");
    folder.write("alpha.png", &encode(&stripes(PixelFormat::Rgba), ImageFormat::Png));
    folder.write("alpha.bmp", &encode(&stripes(PixelFormat::Rgba), ImageFormat::Bmp));
    folder.write("photo.jpg", JPEG);
    for input in ["alpha.png", "alpha.bmp", "photo.jpg"] {
        let picture = StillImage::decode(&folder.read(input)).unwrap().to_rgb().unwrap();
        let raw = picture.to_raw().unwrap();
        let channels = raw.len() / (picture.width * picture.height) as usize;
        let pixels: Vec<[u8; 4]> = raw
            .chunks(channels)
            .map(|p| [p[0], p[1], p[2], if channels == 4 { p[3] } else { 255 }])
            .collect();
        let turned: Vec<[u8; 4]> = pixels
            .chunks(picture.width as usize)
            .flat_map(|row| row.iter().rev().copied())
            .collect();
        for (how, expected) in [("-frames:v 1", &pixels), ("-vf hflip", &turned)] {
            let formats: [(&str, &[usize]); 4] = [
                ("rgba", &[0, 1, 2, 3]),
                ("bgra", &[2, 1, 0, 3]),
                ("rgb24", &[0, 1, 2]),
                ("bgr24", &[2, 1, 0]),
            ];
            for (format, order) in formats {
                folder.make(&format!("-y -i {input} {how} -f rawvideo -pix_fmt {format} out.raw"));
                let expected: Vec<u8> = expected.iter().flat_map(|p| order.iter().map(|&i| p[i])).collect();
                assert!(folder.read("out.raw") == expected, "{input} {how} as {format}");
            }
        }
    }
    // The planes of `gbrp`, and what goes in as raw pictures again.
    folder.make("-y -i alpha.png -f rawvideo -pix_fmt gbrp planes.raw");
    folder.make("-y -f rawvideo -pix_fmt gbrp -s 48x24 -i planes.raw -f rawvideo -pix_fmt rgb24 back.raw");
    folder.make("-y -i alpha.png -f rawvideo -pix_fmt rgb24 out.raw");
    assert!(folder.read("back.raw") == folder.read("out.raw"));
}
