//! `liteenc` with video that has more than 8 bits, or chroma that is not 4:2:0:
//! from every container, to 8-bit 4:2:0 and with the right name.

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lite_encoder::codec::ffv1::{AnyPicture, Form, Planar};
use lite_encoder::codec::h264::{annexb, decoder::Frontend};
use lite_encoder::codec::h265;
use lite_encoder::codec::jpeg::YuvKind;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-wide-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    /// What `liteenc` prints, run in the folder. `@` stands for the folder with
    /// the fixtures.
    fn run(&self, args: &str) -> String {
        let args = args.replace('@', concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/"));
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(args.split(' '))
            .output()
            .expect("run liteenc");
        assert!(run.status.success(), "{args}: {}", String::from_utf8_lossy(&run.stderr));
        String::from_utf8(run.stdout).unwrap()
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// The raw samples that a file becomes with these options.
    fn raw(&self, input: &str, options: &str) -> Vec<u8> {
        self.run(&format!("-y -i {input} {options} -f rawvideo raw.yuv"));
        self.read("raw.yuv")
    }

    /// What the probe calls the codec of the first stream: all up to its size.
    fn codec(&self, input: &str) -> String {
        let text = self.run(&format!("probe {input}"));
        let line = text.split("Video: ").nth(1).unwrap_or_else(|| panic!("{input}: {text}"));
        let is_size = |part: &&str| part.split_once('x').is_some_and(|(width, _)| width.parse::<u32>().is_ok());
        line.split(", ").take_while(|part| !is_size(part)).collect::<Vec<_>>().join(", ")
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_probe_names_profile_and_format() {
    let folder = Folder::new("probe");
    for (name, codec) in [
        ("h264-high10", "h264 (High 10, yuv420p10le)"),
        ("h264-high422-10-lists", "h264 (High 4:2:2, yuv422p10le)"),
        ("h264-high422-cavlc", "h264 (High 4:2:2, yuv422p)"),
        ("h264-high444-10-pairs-cavlc", "h264 (High 4:4:4 Predictive, yuv444p10le)"),
        ("h264-rgb", "h264 (High 4:4:4 Predictive, gbrp)"),
        ("h264-grey10", "h264 (High 10, gray10le)"),
        ("tapo-1080p-cabac-8x8", "h264"),
    ] {
        assert_eq!(folder.codec(&format!("@{name}.h264")), codec, "{name}");
    }
    for (name, format) in [
        ("420-12", "yuv420p12le"),
        ("422-10", "yuv422p10le"),
        ("444", "yuv444p"),
        ("grey12", "gray12le"),
        ("rgb", "gbrp"),
    ] {
        assert_eq!(folder.codec(&format!("@x265-rext-{name}.hevc")), format!("hevc (Rext, {format})"));
    }
}

#[test]
fn every_container_brings_the_same_pictures() {
    let folder = Folder::new("containers");
    for name in [
        "h264-high422-10-lists.h264",
        "h264-high444-lists.h264",
        "h264-high10-pairs-cavlc.h264",
        "x265-rext-422-10.hevc",
        "x265-rext-444.hevc",
        "x265-rext-420-12.hevc",
    ] {
        let input = format!("@{name}");
        let expected = (folder.codec(&input), folder.raw(&input, "-pix_fmt yuv420p"));
        for container in ["mp4", "mov", "mkv", "ts", "avi"] {
            folder.run(&format!("-y -i {input} -c copy copy.{container}"));
            let copy = format!("copy.{container}");
            let found = (folder.codec(&copy), folder.raw(&copy, "-pix_fmt yuv420p"));
            assert!(found == expected, "{name} from {container}: {} instead of {}", found.0, expected.0);
        }
    }
}

/// The pictures of an H.265 fixture as they were coded.
fn coded_265(stream: &[u8]) -> Vec<Planar> {
    let mut decoder = h265::frontend::Frontend::new();
    let mut pictures = Vec::new();
    for unit in h265::annexb::access_units(stream) {
        pictures.extend(decoder.decode_any(&unit, Duration::ZERO).unwrap());
    }
    pictures.extend(decoder.flush_any().unwrap());
    pictures.into_iter().map(whole).collect()
}

/// The pictures of a fixture as they were coded.
fn coded(stream: &[u8]) -> Vec<Planar> {
    let mut decoder = Frontend::new();
    decoder.set_form(Form::Whole, YuvKind::JPEG);
    let mut pictures = Vec::new();
    for unit in annexb::access_units(stream) {
        pictures.extend(decoder.decode_any(unit, Duration::ZERO).unwrap());
    }
    loop {
        match decoder.flush_any().unwrap() {
            last if last.is_empty() => break,
            last => pictures.extend(last),
        }
    }
    pictures.into_iter().map(whole).collect()
}

fn whole(picture: AnyPicture) -> Planar {
    match picture {
        AnyPicture::Whole(picture) => picture,
        _ => panic!("every picture was asked for as it is"),
    }
}

#[test]
fn rgb_keeps_its_colours() {
    rgb_keeps_them("h264-rgb.h264", &coded(include_bytes!("fixtures/h264-rgb.h264")));
    rgb_keeps_them("x265-rext-rgb.hevc", &coded_265(include_bytes!("fixtures/x265-rext-rgb.hevc")));
}

fn rgb_keeps_them(name: &str, pictures: &[Planar]) {
    let folder = Folder::new(name);
    let input = format!("@{name}");
    let pixels = 66 * 50;

    // BT.709 in the limited range, which every player shows as it should.
    let video = folder.raw(&input, "-pix_fmt yuv420p");
    assert_eq!(video.len(), pictures.len() * pixels * 3 / 2);
    for (video, picture) in video.chunks(pixels * 3 / 2).zip(pictures) {
        for (i, &luma) in video[..pixels].iter().enumerate() {
            let [green, blue, red] = [0, 1, 2].map(|plane| f64::from(picture.planes[plane][i]));
            let expected = 16.0 + 219.0 / 255.0 * (0.2126 * red + 0.7152 * green + 0.0722 * blue);
            assert!((f64::from(luma) - expected).abs() < 1.0, "{luma} is not {expected}");
        }
    }

    // 4:2:0 loses the edges between colours, but not how much there is of each.
    let mean = |samples: &mut dyn Iterator<Item = u16>| {
        samples.map(f64::from).sum::<f64>() / (pictures.len() * pixels) as f64
    };
    let back = folder.raw(&input, "-pix_fmt rgb24");
    for (colour, plane) in [2, 0, 1].into_iter().enumerate() {
        let found = mean(&mut back.iter().skip(colour).step_by(3).map(|&sample| sample.into()));
        let expected = mean(&mut pictures.iter().flat_map(|picture| picture.planes[plane].iter().copied()));
        assert!((found - expected).abs() < 2.0, "{found} instead of {expected}");
    }
}

#[test]
fn grey_stays_grey() {
    let h264 = coded(include_bytes!("fixtures/h264-grey10.h264"));
    let h265 = coded_265(include_bytes!("fixtures/x265-rext-grey12.hevc"));
    grey_stays_so("h264-grey10.h264", &h264);
    grey_stays_so("x265-rext-grey12.hevc", &h265);
}

fn grey_stays_so(name: &str, pictures: &[Planar]) {
    let folder = Folder::new(name);
    let found = folder.raw(&format!("@{name}"), "-pix_fmt yuv420p");
    let Planar { width, height, bits, .. } = pictures[0];
    let (width, height, step) = (width as usize, height as usize, 1 << (bits - 8));
    let size = width * height * 3 / 2;
    assert_eq!(found.len(), pictures.len() * size);
    for (found, picture) in found.chunks(size).zip(pictures) {
        let (luma, chroma) = found.split_at(width * height);
        let close = |(&eight, &deep): (&u8, &u16)| (step * i32::from(eight) - i32::from(deep)).abs() < step;
        assert!(luma.iter().zip(&picture.planes[0]).all(close), "{name}");
        assert!(chroma.iter().all(|&sample| sample == 128));
    }
}
