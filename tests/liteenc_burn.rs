//! `liteenc` with subtitles that become part of the picture: `subtitles`, `ass`,
//! and those that are pictures themselves through `overlay`.
//!
//! `burn.txt` says what ffmpeg makes of the lines in `burn_tools/cases.txt`, and
//! is written by `burn_tools/expect.py`. The font `boxes.ttf` is that of
//! `text_tools`, so that no installed one matters.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::filter::{Burner, Matrix, Picture, PixelFormat, Range, Script, Titles};
use lite_encoder::subtitle::{Format, SubtitleTrack};

const FONT: &[u8] = include_bytes!("fixtures/boxes.ttf");
const EXPECTED: &str = include_str!("fixtures/burn.txt");
const PGS: &[u8] = include_bytes!("fixtures/burn-pgs.mkv");
const DVD: &[u8] = include_bytes!("fixtures/burn-dvd.mkv");

const WIDTH: usize = 160;
const HEIGHT: usize = 90;
const SIZE: usize = WIDTH * HEIGHT * 3 / 2;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("liteenc-burn-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("boxes.ttf"), FONT).unwrap();
        Folder(path)
    }

    fn write(&self, name: &str, text: impl AsRef<[u8]>) {
        std::fs::write(self.0.join(name), text).unwrap();
    }

    fn run(&self, args: &[&str]) -> Result<Vec<u8>, String> {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(["-y", "-loglevel", "error"])
            .args(args)
            .output()
            .expect("run liteenc");
        match run.status.success() {
            true => Ok(run.stdout),
            false => Err(String::from_utf8_lossy(&run.stderr).into_owned()),
        }
    }

    /// Grey pictures behind these filters.
    fn film(&self, filters: &str, options: &[&str]) -> Result<Vec<Vec<u8>>, String> {
        let source = format!("color=c=0x606060:s={WIDTH}x{HEIGHT}:r=25:d=0.4");
        let mut args = options.to_vec();
        args.extend(["-f", "lavfi", "-i", &source, "-vf", filters, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]);
        self.run(&args).map(|film| film.chunks(SIZE).map(<[u8]>::to_vec).collect())
    }

    fn picture(&self, filters: &str) -> Vec<u8> {
        self.film(filters, &["-t", "0.04"]).unwrap_or_else(|e| panic!("{filters}: {e}")).remove(0)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const FIELDS: [(&str, &str); 21] = [
    ("FontName", "Boxes"),
    ("FontSize", "20"),
    ("PrimaryColour", "&H00FFFFFF"),
    ("SecondaryColour", "&H000000FF"),
    ("OutlineColour", "&H00000000"),
    ("BackColour", "&H00000000"),
    ("Bold", "0"),
    ("Italic", "0"),
    ("Underline", "0"),
    ("StrikeOut", "0"),
    ("ScaleX", "100"),
    ("ScaleY", "100"),
    ("Spacing", "0"),
    ("Angle", "0"),
    ("BorderStyle", "1"),
    ("Outline", "1"),
    ("Shadow", "1"),
    ("Alignment", "2"),
    ("MarginL", "8"),
    ("MarginR", "8"),
    ("MarginV", "8"),
];

/// The same as in `expect.py`.
fn script(style: &str, text: &str) -> String {
    let given: Vec<(&str, &str)> = style.split(';').filter_map(|field| field.split_once('=')).collect();
    let value = |(name, usual): (&str, &'static str)| {
        given.iter().find(|(own, _)| *own == name).map_or(usual, |(_, value)| *value).to_string()
    };
    let names: Vec<&str> = FIELDS.iter().map(|(name, _)| *name).collect();
    let values: Vec<String> = FIELDS.into_iter().map(value).collect();
    let mut script = format!(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: {WIDTH}\nPlayResY: {HEIGHT}\n\n[V4+ Styles]\n\
         Format: Name, {}\nStyle: Default,{}\n\n[Events]\nFormat: Layer, Start, End, Style, Text\n",
        names.join(", "),
        values.join(",")
    );
    for event in text.split(" ~ ") {
        let parts: Vec<&str> = event.splitn(4, ',').collect();
        let (layer, start, end, words) = match parts[..] {
            [layer, start, end, words] if layer.parse::<u8>().is_ok() => {
                (layer, start.parse::<f64>().unwrap(), end.parse::<f64>().unwrap(), words)
            }
            _ => ("0", 0.0, 4.0, event),
        };
        script += &format!("Dialogue: {layer},0:00:{start:05.2},0:00:{end:05.2},Default,{words}\n");
    }
    script
}

/// The means of so many fields.
fn means(plane: &[u8], (width, height): (usize, usize), (across, down): (usize, usize)) -> Vec<u8> {
    let mean = |x: usize, y: usize| {
        let columns = x * width / across..(x + 1) * width / across;
        let rows = y * height / down..(y + 1) * height / down;
        let count = columns.len() * rows.len();
        let sum = rows.map(|row| plane[row * width..][columns.clone()].iter().map(|v| usize::from(*v)).sum::<usize>());
        ((2 * sum.sum::<usize>() + count) / (2 * count)) as u8
    };
    (0..down).flat_map(|y| (0..across).map(move |x| mean(x, y))).collect()
}

fn all_means(picture: &[u8]) -> Vec<u8> {
    let (luma, chroma) = picture.split_at(WIDTH * HEIGHT);
    let mut found = means(luma, (WIDTH, HEIGHT), (16, 9));
    for plane in chroma.chunks(chroma.len() / 2) {
        found.extend(means(plane, (WIDTH / 2, HEIGHT / 2), (4, 3)));
    }
    found
}

/// The file and the filter for one line of `cases.txt`.
fn case(line: &str, name: &str) -> (String, String, String) {
    let fields: Vec<&str> = line.splitn(3, " | ").collect();
    let [seconds, style, text] = fields[..] else { panic!("{line}") };
    let (kind, style, mut options) = match style.get(..3) {
        Some(kind @ ("srt" | "vtt")) => (kind, "-", style[3..].to_string()),
        _ if style.starts_with(':') => ("ass", "-", style.to_string()),
        _ => ("ass", style, String::new()),
    };
    let body = match kind {
        "srt" => format!("1\n00:00:00,000 --> 00:00:04,000\n{}\n", text.replace("\\n", "\n")),
        "vtt" => format!("WEBVTT\n\n00:00.000 --> 00:04.000\n{}\n", text.replace("\\n", "\n")),
        _ => script(style, text),
    };
    match (kind, options.contains("force_style")) {
        ("ass", _) => {}
        (_, true) => options = options.replace("force_style='", "force_style='FontName=Boxes,"),
        (_, false) => options += ":force_style='FontName=Boxes'",
    }
    // The two filters set letters in slightly different ways.
    let filter = if options.contains("shaping") { "ass" } else { "subtitles" };
    let file = format!("{name}.{kind}");
    let chain = format!("setpts=PTS+{seconds}/TB,{filter}={file}:fontsdir=.{options}");
    (file, body, chain)
}

fn compare(folder: &Folder, line: &str, name: &str) -> Option<String> {
    let (wanted, line) = line.split_once(" | ").unwrap();
    let (file, body, chain) = case(line, name);
    folder.write(&file, body);
    let digits = wanted.as_bytes().chunks(2).map(|two| std::str::from_utf8(two).unwrap());
    let wanted: Vec<u8> = digits.map(|two| u8::from_str_radix(two, 16).unwrap()).collect();
    let steps: Vec<u8> =
        all_means(&folder.picture(&chain)).iter().zip(&wanted).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = steps.iter().map(|&step| f64::from(step)).sum::<f64>() / steps.len() as f64;
    let most = *steps.iter().max().unwrap();
    // One pixel to the side is about 20 for a field at an edge.
    (mean > 0.4 || most > 7).then(|| format!("{line}: {mean:.2} off, at most {most}"))
}

#[test]
fn words_are_drawn_as_ffmpeg_draws_them() {
    let folder = Folder::new("cases");
    let lines: Vec<&str> = EXPECTED.lines().collect();
    assert!(lines.len() > 60);
    let wrong: Vec<String> = std::thread::scope(|scope| {
        let folder = &folder;
        let parts: Vec<_> = (lines.chunks(lines.len().div_ceil(4)).enumerate())
            .map(|(part, lines)| {
                let work = move || {
                    let name = format!("in{part}");
                    lines.iter().filter_map(|line| compare(folder, line, &name)).collect::<Vec<_>>()
                };
                scope.spawn(work)
            })
            .collect();
        parts.into_iter().flat_map(|part| part.join().unwrap()).collect()
    });
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

const SRT: &str = "1\n00:00:00,000 --> 00:00:00,200\nHO\n\n2\n00:00:00,200 --> 00:00:01,000\n<i>\u{c4}g</i>\n";
const LOOK: &str = "fontsdir=.:force_style='FontName=Boxes,FontSize=60'";

#[test]
fn tracks_of_films_are_drawn_like_the_file_they_were() {
    let folder = Folder::new("tracks");
    folder.write("in.srt", SRT);
    let film = ["-f", "lavfi", "-i", "color=s=32x32:d=0.4", "-i", "in.srt", "-i", "in.srt"];
    for (name, codec) in [("a.mp4", "mov_text"), ("a.mkv", "srt"), ("b.mkv", "ass"), ("c.mkv", "webvtt")] {
        let mut args = film.to_vec();
        args.extend(["-map", "0", "-map", "1", "-map", "2", "-c:v", "h264", "-c:s", codec, name]);
        folder.run(&args).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    let wanted = folder.film(&format!("subtitles=in.srt:{LOOK}"), &[]).unwrap();
    assert_eq!(wanted.len(), 10);
    // The second one comes at 0.2 seconds, and is something else.
    assert!(wanted[0] == wanted[4] && wanted[5] == wanted[9] && wanted[4] != wanted[5]);
    for name in ["a.mp4", "a.mkv", "a.mkv:si=1", "b.mkv", "c.mkv"] {
        let made = folder.film(&format!("subtitles={name}:{LOOK}"), &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(made == wanted, "{name}");
    }
    // Letters of another encoding, and what is no UTF-8 without a word about it.
    let latin: Vec<u8> = SRT.chars().map(|letter| letter as u8).collect();
    folder.write("latin.srt", latin);
    for options in ["charenc=latin1:", "charenc=ISO-8859-1:", "charenc=CP1252:", ""] {
        let made = folder.film(&format!("subtitles=latin.srt:{options}{LOOK}"), &[]).unwrap();
        assert!(made == wanted, "{options}");
    }
    // The same bytes with any number of threads, and only while it is switched on.
    for threads in ["1", "2", "7", "15"] {
        let made = folder.film(&format!("subtitles=in.srt:{LOOK}"), &["-threads", threads]).unwrap();
        assert!(made == wanted, "{threads} threads");
    }
    let made = folder.film(&format!("subtitles=in.srt:{LOOK}:enable='gte(t,0.1)'"), &[]).unwrap();
    let plain = folder.picture("null");
    assert!(made[..2].iter().all(|picture| *picture == plain) && made[3..] == wanted[3..]);
    // Starting in the middle counts from there, unless the times stay.
    let made = folder.film(&format!("setpts=PTS+0.2/TB,subtitles=in.srt:{LOOK}"), &[]).unwrap();
    assert!(made[0] == wanted[5]);
}

#[test]
fn what_cannot_be_drawn_is_refused() {
    let folder = Folder::new("refusals");
    folder.write("in.srt", SRT);
    folder.write("in.ass", script("-", "H"));
    folder.write("pgs.mkv", PGS);
    folder.run(&["-f", "lavfi", "-i", "color=s=32x32:d=0.1", "-c:v", "h264", "none.mp4"]).unwrap();
    for (filter, reason) in [
        ("subtitles", "say which file"),
        ("subtitles=missing.srt", "missing.srt"),
        ("subtitles=none.mp4", "no subtitles in it"),
        ("subtitles=pgs.mkv", "`overlay` puts them on others"),
        ("subtitles=in.srt:si=1", "none with the number 1"),
        ("subtitles=in.srt:charenc=klingon", "`klingon` is not known"),
        ("subtitles=in.srt:force_style='Fontsiz=3'", "`Fontsiz` is not a field"),
        ("subtitles=in.srt:original_size=big", "is not a size"),
        ("ass=in.srt", "no script in the format ass"),
        ("subtitles=in.srt:nothing=1", "nothing"),
    ] {
        let message = folder.film(filter, &[]).err().unwrap_or_else(|| panic!("{filter} was taken"));
        assert!(message.contains(reason), "{filter}: {message}");
    }
}

/// Both files have the same shapes. Those of the DVD do not say when they are
/// over, and stay until the next one comes.
#[test]
fn subtitles_that_are_pictures_go_over_a_film() {
    let folder = Folder::new("pictures");
    for (name, file) in [("pgs.mkv", PGS), ("dvd.mkv", DVD)] {
        folder.write(name, file);
        let film = |graph: &str| {
            let source = "color=c=0x606060:s=64x48:r=10:d=1";
            let args = ["-f", "lavfi", "-i", source, "-i", name, "-filter_complex", graph];
            let args = [&args[..], &["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]].concat();
            let made = folder.run(&args).unwrap_or_else(|e| panic!("{name}: {graph}: {e}"));
            made.chunks(64 * 48 * 3 / 2).map(<[u8]>::to_vec).collect::<Vec<_>>()
        };
        let made = film("[0:v][1:s]overlay");
        let is_dvd = name == "dvd.mkv";
        assert_eq!(made.len(), if is_dvd { 11 } else { 10 }, "{name}");
        // From 0.2 to 0.5 a box of 16x8 is at 8,30, and from 0.6 to 0.8 two are.
        let light = |picture: &[u8], x: usize, y: usize| picture[y * 64 + x] > 200;
        for (n, picture) in made.iter().enumerate().take(10) {
            let second = (6..if is_dvd { 10 } else { 8 }).contains(&n);
            let first = second || (2..if is_dvd { 6 } else { 5 }).contains(&n);
            assert_eq!(light(picture, 8, 30) && light(picture, 23, 37), first, "{name}: {n}");
            assert_eq!(light(picture, 40, 6), second, "{name}: {n}");
            assert!(![(7, 30), (24, 30), (8, 29), (8, 38)].iter().any(|(x, y)| light(picture, *x, *y)), "{name}: {n}");
        }
        // They are pictures like all others.
        let moved = film("[1:s]scale=128:96[s];[0:v][s]overlay=x=-8:y=-30");
        assert!(light(&moved[3], 10, 32) && light(&moved[3], 37, 43), "{name}");
        assert!(!light(&moved[3], 43, 43) && !light(&moved[3], 37, 49) && !light(&moved[3], 5, 32), "{name}");
    }
}

/// The subtitles of a file.
fn track(file: &[u8]) -> SubtitleTrack {
    let mut demuxer = MkvDemuxer::new(file).unwrap();
    let id = demuxer.subtitle_tracks()[0].id;
    demuxer.read_subtitles(id).unwrap()
}

fn chance(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 8) as usize
}

#[test]
fn damaged_pictures_do_no_harm() {
    let long = std::time::Duration::MAX;
    let mut drawn = 0;
    for file in [PGS, DVD] {
        let whole = track(file);
        let mut state = 0x1234_5678_9abc_def1;
        for _ in 0..400 {
            let mut track = whole.clone();
            for _ in 0..1 + chance(&mut state) % 4 {
                let count = track.cues.len();
                let cue = &mut track.cues[chance(&mut state) % count];
                let mut data = cue.data.to_vec();
                let at = chance(&mut state) % data.len().max(1);
                match chance(&mut state) % 8 {
                    0 => data.truncate(at),
                    1 if at < data.len() => data[at] = 255,
                    _ if at < data.len() => data[at] = chance(&mut state) as u8,
                    _ => {}
                }
                cue.data = data.into();
            }
            let Ok(titles) = Titles::new(track, long) else { continue };
            drawn += titles.times.iter().filter(|title| titles.draw(title).is_ok()).count();
        }
    }
    assert!(drawn > 1000, "{drawn}");
}

#[test]
fn damaged_scripts_do_no_harm() {
    let folder = Folder::new("damage");
    let mut state = 0x9e37_79b9_7f4a_7c15;
    let bits = [
        "\\", "{", "}", "(", ")", ",", "-", "99999999999", "0.0001", "\\t(", "\\p1}", "m 0 0 ", "l 9 ", "b ", "s 1 1 ",
        "\\fs", "\\fscx", "\\frz", "\\bord", "\\blur", "\\pos(", "\\move(", "\\clip(", "\\org(", "\\k", "\\N", "\\r",
        "\\fad(", "\\be", "\\fsp", "\\fax", "nan", "1e300", "&H", "\u{c4}",
    ];
    let cases: Vec<&str> = EXPECTED.lines().filter_map(|line| line.split_once(" | ")).map(|(_, case)| case).collect();
    let mut drawn = 0;
    for n in 0..500 {
        let (_, body, _) = case(cases[n % cases.len()], "in");
        let format = if body.starts_with('[') { Format::Ass } else { Format::Srt };
        let mut letters: Vec<char> = body.chars().collect();
        // Mostly in the words, but also in the head.
        let from = if chance(&mut state).is_multiple_of(4) { 0 } else { letters.len().saturating_sub(60) };
        for _ in 0..1 + chance(&mut state) % 5 {
            let at = from + chance(&mut state) % (letters.len() - from);
            match chance(&mut state) % 4 {
                0 => drop(letters.remove(at)),
                _ => {
                    let bit = bits[chance(&mut state) % bits.len()];
                    letters.splice(at..at, bit.chars());
                }
            }
        }
        let text: String = letters.into_iter().collect();
        let Ok(track) = SubtitleTrack::read(format, text.as_bytes()) else { continue };
        let Ok(script) = Script::new(&track) else { continue };
        let Ok(mut burner) = Burner::new(script, (96, 54), None, Some(folder.0.clone())) else { continue };
        let mut picture = Picture::new(PixelFormat::Yuv420p, 96, 54).unwrap();
        for time in [0, 700, 1500] {
            burner.run(&mut picture, None, time, (Matrix::Bt601, Range::Limited)).unwrap();
            drawn += 1;
        }
    }
    assert!(drawn > 1000, "{drawn}");
}

#[test]
fn letters_out_of_all_proportion_are_drawn_in_time() {
    let folder = Folder::new("giant");
    // A script that says that its picture has one sample makes everything giant.
    for ((wide, high), tags) in [
        ((1, 288), ""),
        ((384, 1), ""),
        ((1, 1), ""),
        ((1, 1), "\\blur200\\bord900"),
        ((384, 288), "\\fs9000"),
        ((384, 288), "\\xbord0\\ybord90"),
        ((384, 288), "\\fscx90000\\be100"),
    ] {
        let text = script("Outline=2", &format!("{{\\an5{tags}}}ABAB"));
        let text = text.replace(&format!("PlayResX: {WIDTH}"), &format!("PlayResX: {wide}"));
        let text = text.replace(&format!("PlayResY: {HEIGHT}"), &format!("PlayResY: {high}"));
        let script = Script::new(&SubtitleTrack::read(Format::Ass, text.as_bytes()).unwrap()).unwrap();
        let mut burner = Burner::new(script, (96, 54), None, Some(folder.0.clone())).unwrap();
        let mut picture = Picture::new(PixelFormat::Yuv420p, 96, 54).unwrap();
        let start = std::time::Instant::now();
        burner.run(&mut picture, None, 100, (Matrix::Bt601, Range::Limited)).unwrap();
        let taken = start.elapsed();
        assert!(taken.as_secs() < 20, "{wide}x{high} {tags}: {taken:?}");
    }
}
