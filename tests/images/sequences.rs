use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use lite_encoder::demux::images::{
    ImageFormat, ImageReader, ImageReaderOptions, StillImage, FRAME_COLOUR,
};
use lite_encoder::media::{Colour, Frame, PixelAspect, Rotation};
use lite_encoder::mux::images::{ImageOptions, ImageWriter};

/// A folder that goes away again.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("images-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn name(&self, file: &str) -> String {
        self.0.join(file).to_str().unwrap().into()
    }

    /// What is in it.
    fn files(&self) -> Vec<String> {
        let names = fs::read_dir(&self.0).unwrap().map(|entry| entry.unwrap().file_name());
        let mut names: Vec<String> = names.map(|name| name.into_string().unwrap()).collect();
        names.sort();
        names
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A plain picture in BT.709 with the limited range.
fn plain([y, cb, cr]: [u8; 3]) -> Frame {
    Frame {
        pts: Duration::ZERO,
        width: 18,
        height: 12,
        planes: [vec![y; 18 * 12], vec![cb; 9 * 6], vec![cr; 9 * 6]],
        strides: [18, 9, 9],
        concealed_macroblocks: 0,
    }
}

/// Black, white, red and blue.
const COLOURS: [[u8; 3]; 4] = [[16, 128, 128], [235, 128, 128], [63, 102, 240], [32, 240, 118]];

fn is_near(frame: &Frame, colour: [u8; 3]) -> bool {
    let near = |(plane, wanted): (&Vec<u8>, u8)| plane.iter().all(|v| v.abs_diff(wanted) <= 2);
    frame.planes.iter().zip(colour).all(near)
}

#[test]
fn a_video_goes_through_files_and_back() {
    for ending in ["png", "jpg", "gif", "bmp"] {
        let folder = Folder::new(ending);
        let name = folder.name(&format!("shot%03d.{ending}"));
        let options =
            ImageOptions { pixel_aspect: PixelAspect::new(4, 3), ..ImageOptions::default() };
        let mut writer = ImageWriter::new(&name, 1, options).unwrap();
        for colour in COLOURS {
            writer.write_frame(plain(colour), FRAME_COLOUR).unwrap();
        }
        assert_eq!(
            folder.files(),
            ["1", "2", "3", "4"].map(|number| format!("shot00{number}.{ending}"))
        );
        let options = ImageReaderOptions { frame_rate: (2, 1), ..Default::default() };
        let mut reader = ImageReader::open(&name, &options).unwrap();
        for (i, colour) in (0..).zip(COLOURS) {
            let file = reader.next_file().unwrap().unwrap();
            assert_eq!(file.start, Duration::from_millis(500 * i));
            assert_eq!(ImageFormat::from_bytes(&file.data), ImageFormat::from_path(&file.path));
            let image = StillImage::decode(&file.data).unwrap();
            assert_eq!((image.size(), image.rotation), ((18, 12), Rotation::None));
            // The last two have no place for it that we write.
            let has_aspect = matches!(ending, "png" | "jpg");
            assert_eq!(image.pixel_aspect, PixelAspect::new(4, 3).filter(|_| has_aspect));
            let frame = image.to_frame(file.start).unwrap();
            assert_eq!(frame.pts, file.start);
            assert!(is_near(&frame, colour), "{ending} {i}: {:?}", frame.planes.map(|p| p[0]));
        }
        assert_eq!(reader.next_file().unwrap(), None);
        assert_eq!(reader.next_file().unwrap(), None);
    }
}

/// Red of a video that does not say what it is: small ones are BT.601.
#[test]
fn unstated_colours_go_by_the_size() {
    let folder = Folder::new("colours");
    for name in ["a.png", "a.jpg"] {
        let mut writer = ImageWriter::new(&folder.name(name), 0, ImageOptions::default()).unwrap();
        writer.write_frame(plain([81, 90, 240]), Colour::default()).unwrap();
        let image = StillImage::decode(&fs::read(folder.name(name)).unwrap()).unwrap();
        let pixels = image.to_rgb().unwrap().planes.remove(0);
        assert!(pixels.chunks(3).all(|p| p[0] >= 252 && p[1] <= 3 && p[2] <= 3), "{pixels:?}");
    }
}

#[test]
fn numbers_start_and_end_as_in_ffmpeg() {
    let folder = Folder::new("numbers");
    for number in [3, 4, 5, 7] {
        fs::write(folder.name(&format!("a{number:03}.png")), [number]).unwrap();
    }
    let read = |name: &str, start_number, is_looped| -> Vec<u8> {
        let options =
            ImageReaderOptions { start_number, is_looped, ..ImageReaderOptions::default() };
        let Ok(mut reader) = ImageReader::open(&folder.name(name), &options) else {
            return Vec::new();
        };
        let files = std::iter::from_fn(|| reader.next_file().unwrap());
        files.take(7).map(|file| file.data[0]).collect()
    };
    assert_eq!(read("a%03d.png", 0, false), [3, 4, 5]);
    assert_eq!(read("a%03d.png", 4, false), [4, 5]);
    assert_eq!(read("a%03d.png", 6, false), [7]);
    assert_eq!(read("a%03d.png", 8, false), []);
    assert_eq!(read("a%d.png", 0, false), []);
    assert_eq!(read("a%03d.png", 0, true), [3, 4, 5, 3, 4, 5, 3]);
    assert_eq!(read("a003.png", 0, false), [3]);
    assert_eq!(read("a003.png", 0, true), [3; 7]);
    let missing = ImageReader::open(&folder.name("b.png"), &Default::default()).unwrap().next_file();
    assert!(missing.is_err());
}

#[test]
fn a_single_file_holds_one_picture() {
    let folder = Folder::new("single");
    let mut writer =
        ImageWriter::new(&folder.name("one.jpg"), 1, ImageOptions::default()).unwrap();
    writer.write_frame(plain(COLOURS[1]), FRAME_COLOUR).unwrap();
    let error = writer.write_frame(plain(COLOURS[1]), FRAME_COLOUR).unwrap_err().to_string();
    assert!(error.contains("one%04d.jpg"), "{error}");
    assert_eq!(folder.files(), ["one.jpg"]);
    assert!(ImageWriter::new("one.xyz", 1, ImageOptions::default()).is_err());
    assert!(StillImage::decode(b"no picture").is_err());
}
