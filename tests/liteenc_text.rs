//! `liteenc -vf drawtext`, with a font of boxes.

mod text_tools;

use std::path::PathBuf;
use std::process::Command;

use text_tools::{font, Kind};

const WIDTH: usize = 160;
const HEIGHT: usize = 96;
const SIZE: usize = WIDTH * HEIGHT * 3 / 2;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let folder = Folder(std::env::temp_dir().join(format!("liteenc-text-{name}-{}", std::process::id())));
        std::fs::create_dir_all(&folder.0).unwrap();
        std::fs::write(folder.0.join("f.ttf"), font(Kind::New, "Test", "Regular")).unwrap();
        folder
    }

    fn try_drawing(&self, options: &str, pictures: usize) -> Result<Vec<Vec<u8>>, String> {
        let source = format!("color=c=black:s={WIDTH}x{HEIGHT}:r=25:d={}", pictures as f64 / 25.0);
        let filter = format!("drawtext=fontfile=f.ttf:fontcolor=white:fontsize=20:{options}");
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .env("TZ", "ABC-3")
            .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i", &source, "-vf", &filter])
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
            .output()
            .expect("run liteenc");
        if !run.status.success() {
            return Err(String::from_utf8_lossy(&run.stderr).into_owned());
        }
        assert_eq!(run.stdout.len(), pictures * SIZE, "{options}");
        Ok(run.stdout.chunks(SIZE).map(<[u8]>::to_vec).collect())
    }

    fn draw(&self, options: &str) -> Vec<u8> {
        self.try_drawing(options, 1).unwrap_or_else(|e| panic!("{options}: {e}")).remove(0)
    }

    /// Whether both draw the same, and something.
    fn is_same(&self, one: &str, other: &str) {
        let (one_picture, other_picture) = (self.draw(one), self.draw(other));
        assert!(reach(&one_picture).is_some(), "{one}");
        assert!(one_picture == other_picture, "{one} is not {other}");
    }

    /// What it is wrong with some options.
    fn wrong(&self, options: &str) -> String {
        self.try_drawing(options, 1).err().unwrap_or_else(|| panic!("{options} is not wrong"))
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The left, top, right and bottom edge of all that is not black.
fn reach(picture: &[u8]) -> Option<[usize; 4]> {
    let is_drawn = |x: usize, y: usize| picture[y * WIDTH + x] > 16;
    let columns: Vec<usize> = (0..WIDTH).filter(|x| (0..HEIGHT).any(|y| is_drawn(*x, y))).collect();
    let rows: Vec<usize> = (0..HEIGHT).filter(|y| (0..WIDTH).any(|x| is_drawn(x, *y))).collect();
    Some([*columns.first()?, *rows.first()?, columns.last()? + 1, rows.last()? + 1])
}

/// At 20 `H` is a box of 10x14, 2 from the left in 14, and `g` is one of 8x14 in 12
/// that hangs 4 below the line.
#[test]
fn letters_are_where_they_belong() {
    let folder = Folder::new("places");
    std::fs::write(folder.0.join("lines"), "H\nHHg").unwrap();
    for (options, wanted) in [
        ("text=H", [2, 0, 12, 14]),
        ("text=H:x=20:y=10", [22, 10, 32, 24]),
        ("text=H:x=20:y=30:y_align=baseline", [22, 16, 32, 30]),
        ("text=H:x=20:y=30:y_align=font", [22, 32, 32, 46]),
        ("text=H:x=(w-tw)/2:y=h-th", [75, 82, 85, 96]),
        ("text=Hg:x=w-text_w:y=lh+ascent+2*descent", [138, 28, 158, 46]),
        ("text=g:x=max_glyph_w:y=max_glyph_h+font_a+font_d", [10, 34, 18, 48]),
        // Each of them knows the other one.
        ("text=H:x=y+1:y=7", [10, 7, 20, 21]),
        ("text=H:x=7:y=x+1", [9, 8, 19, 22]),
        ("text=H:fontsize=h/2-8", [4, 0, 24, 28]),
        ("textfile=lines", [2, 0, 36, 40]),
        ("textfile=lines:line_spacing=10", [2, 0, 36, 50]),
        ("textfile=lines:line_spacing=-22", [2, 0, 36, 18]),
        // In a box of its own size, which cuts letters off.
        ("text=H:text_align=R+B:boxw=100:boxh=80:x=20:y=10", [108, 76, 118, 90]),
        ("text=H:text_align=C+M:boxw=100:boxh=81:x=20:y=10", [65, 43, 75, 57]),
        ("text=H:boxw=8:boxh=5:x=20:y=10", [22, 10, 28, 15]),
        ("text=H:box=1:x=20:y=10", [20, 10, 34, 24]),
        ("text=H:box=1:x=20:y=10:boxborderw=5", [15, 5, 39, 29]),
        ("text=H:box=1:x=20:y=10:boxborderw=1|2", [18, 9, 36, 25]),
        ("text=H:box=1:x=20:y=10:boxborderw=1|2|3|4", [16, 9, 36, 27]),
        ("text=H:box=1:x=20:y=10:boxw=100", [20, 10, 120, 24]),
        ("text=H:x=20:y=10:borderw=3:bordercolor=gray", [19, 7, 35, 27]),
        ("text=H:x=20:y=10:shadowx=30:shadowy=-5:shadowcolor=gray", [22, 5, 62, 24]),
        ("text=H:x=20:y=10:shadowx=30:shadowy=-5:shadowcolor=gray:borderw=2:bordercolor=gray", [20, 3, 64, 26]),
        ("text=H:x=-50:y=-50:fix_bounds=1", [2, 0, 12, 14]),
        ("text=H:x=500:y=500:fix_bounds=1:borderw=2:bordercolor=gray", [144, 78, 158, 96]),
    ] {
        assert_eq!(reach(&folder.draw(options)), Some(wanted), "{options}");
    }
    for options in ["text=", "text=H:x=200", "text=H:x=0/0", "text=H:fontsize=0", "text=H:alpha=0", "text=H:enable=0"] {
        assert_eq!(reach(&folder.draw(options)), None, "{options}");
    }
}

#[test]
fn text_is_made_for_each_picture() {
    let folder = Folder::new("made");
    // What can be written with `H`, `g`, `f`, `i` and `O` only: numbers are not in
    // the font, so that all of them are the same box. Their count and the spaces
    // tell them apart.
    folder.is_same("text='%{n}H'", "text=1H");
    folder.is_same("text='%{n}H':start_number=100", "text=100H");
    folder.is_same("text='%{e\\:1/3}H'", "text=0.333333H");
    folder.is_same("text='%{eif\\:7\\:d\\:4}H'", "text=0007H");
    folder.is_same("text='%{eif\\:-7\\:x}H'", "text=fffffff9H");
    folder.is_same("text='%{eif\\:200\\:X\\:3}H'", "text=0C8H");
    folder.is_same("text='%{pts}H'", "text=0.000000H");
    // It begins with a space, where a minus would be.
    std::fs::write(folder.0.join("time"), " 00.00.00.000H").unwrap();
    folder.is_same("text='%{pts\\:hms}H'", "textfile=time");
    folder.is_same("text='%{pts\\:hms\\:-1}H'", "text='-00.00.01.000H'");
    folder.is_same("text='%{pts\\:gmtime\\:0\\:%b %d}H'", "text='Jan 01H'");
    folder.is_same("text='%{pts\\:localtime\\:0\\:%H i %z}H'", "text='03 i +0300H'");
    folder.is_same("text='%{gmtime\\:%Y}H'", "text=2026H");
    folder.is_same("text='%{localtime}H'", "text='2026-12-30 03.55.00H'");
    folder.is_same("text=H:timecode='01\\:02\\:03\\:04':rate=25", "text=H01.02.03.04");
    folder.is_same("text='\\\\%H \\\\{i\\\\} \\\\\\\\'", "expansion=none:text='%H {i} \\\\'");
    folder.is_same("text=H:fontcolor_expr='%{eif\\:255\\:x}8000'", "text=H:fontcolor=ff8000");
    folder.is_same("text=H:fontcolor=white@0.8", "text=H:alpha=0.8");
    // From one picture to the next.
    let pictures = folder.try_drawing("text=H:x=n*10+t*25:y=5", 4).unwrap();
    let left: Vec<_> = pictures.iter().map(|picture| reach(picture).unwrap()[0]).collect();
    assert_eq!(left, [2, 13, 24, 35]);
    // The width of a number that gets longer.
    let pictures = folder.try_drawing("text='%{n}':start_number=8", 3).unwrap();
    let wide: Vec<_> = pictures.iter().map(|picture| reach(picture).unwrap()[2]).collect();
    assert_eq!(wide, [8, 8, 18]);
}

#[test]
fn film_editors_time_skips_numbers() {
    let folder = Folder::new("timecode");
    // With colons in a font that has none, all of these are the same picture; so a
    // letter for each number is asked for through its length instead.
    let text = |start: &str, after: usize| {
        let options = format!("timecode='{start}':rate=30000/1001:start_number=7");
        folder.try_drawing(&options, after + 1).unwrap().remove(after)
    };
    // One number after 00:00:59;29 comes 00:01:00;02, and nothing is left out in
    // each tenth minute: both are found again from another start.
    assert!(text("00\\:01\\:00\\;02", 0) == text("00\\:00\\:59\\;29", 1));
    for wrong in ["timecode='00\\:00\\:00\\:00'", "timecode='x':rate=25", "timecode='00\\:00\\:61\\:00':rate=25"] {
        assert!(folder.wrong(wrong).contains("timecode"), "{wrong}");
    }
    assert!(folder.wrong("timecode='00\\:00\\:00\\;00':rate=25").contains("leave numbers out"));
}

#[test]
fn a_file_is_read_again() {
    let folder = Folder::new("again");
    std::fs::write(folder.0.join("words"), "H").unwrap();
    let pictures = folder.try_drawing("textfile=words:reload=1", 3).unwrap();
    assert!(pictures.iter().all(|picture| reach(picture) == Some([2, 0, 12, 14])));
}

#[test]
fn what_cannot_be_written_is_named() {
    let folder = Folder::new("wrong");
    for (options, wanted) in [
        ("x=1", "say what to write"),
        ("text=H:textfile=f", "give this or `text`"),
        ("textfile=missing", "missing"),
        ("text='5%'", "write `\\\\%`"),
        ("text='%{n'", "is missing"),
        ("text='%{nope}'", "`nope` is not known"),
        ("text='%{metadata\\:x}'", "is not done here"),
        ("text='%{pts\\:foo}'", "`foo` is not known"),
        ("text='%{eif\\:1}'", "the format has to be"),
        ("text=H:x=nope", "x:"),
        ("text=H:fontcolor=nope", "is not a colour"),
        ("text=H:text_align=X", "`X` is not known"),
        ("text=H:boxborderw=a", "is not a width"),
        ("text=H:text_source=side_data_detection_bboxes", "is not done here"),
        ("text=H:fontfile=missing.ttf", "missing.ttf"),
    ] {
        let message = folder.wrong(options);
        assert!(message.contains(wanted), "{options}: {message}");
    }
}

/// They say something about the pictures, not about an encoder.
#[test]
fn checksums_are_those_of_the_changed_pictures() {
    let folder = Folder::new("sums");
    let sums = |filter: &str| {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .args(["-f", "lavfi", "-i", "testsrc=s=64x48:r=5:d=1", "-vf", filter, "-f", "framemd5", "-"])
            .current_dir(&folder.0)
            .output()
            .expect("run liteenc");
        assert!(run.status.success(), "{filter}");
        String::from_utf8(run.stdout).unwrap()
    };
    let plain = sums("null");
    // The size of a picture in 4:2:0 is in each line.
    assert_eq!(plain.lines().filter(|line| line.contains("4608")).count(), 5, "{plain}");
    assert_eq!(sums("hflip,hflip"), plain);
    assert_ne!(sums("hflip"), plain);
}
