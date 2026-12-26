//! `liteenc -filter_complex`: pictures on top of others or next to them, inputs
//! behind each other, and mixed sound. What goes in is of one grey or of one
//! loudness each, so that the output shows where it came from.

use std::path::PathBuf;
use std::process::Command;

const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const RATE: usize = 8_000;

struct Folder(PathBuf);

impl Folder {
    /// With `a.y4m`, 20 pictures at 10 a second of the greys 50 to 69, and
    /// `b.y4m`, 10 of the greys 150 to 159. `a.wav` is 2 s of the sample 1000,
    /// and `b.wav` 1 s of 3000.
    fn new(name: &str) -> Self {
        let name = format!("liteenc-complex-{name}-{}", std::process::id());
        let folder = Folder(std::env::temp_dir().join(name));
        std::fs::create_dir_all(&folder.0).unwrap();
        folder.film("a.y4m", 20, 50);
        folder.film("b.y4m", 10, 150);
        for (name, seconds, sample) in [("a", 2, 1000i16), ("b", 1, 3000)] {
            let samples: Vec<u8> =
                std::iter::repeat_n(sample.to_le_bytes(), seconds * RATE).flatten().collect();
            std::fs::write(folder.0.join("raw"), samples).unwrap();
            let wav = format!("{name}.wav");
            folder.make(&["-f", "s16le", "-ar", "8000", "-ac", "1", "-i", "raw", &wav]);
        }
        folder
    }

    fn film(&self, name: &str, count: u8, grey: u8) {
        let mut file = format!("YUV4MPEG2 W{WIDTH} H{HEIGHT} F10:1 Ip A1:1 C420jpeg\n").into_bytes();
        for n in 0..count {
            file.extend(b"FRAME\n");
            file.extend(vec![grey + n; WIDTH * HEIGHT]);
            file.extend(vec![128; WIDTH * HEIGHT / 2]);
        }
        std::fs::write(self.0.join(name), file).unwrap();
    }

    fn run(&self, args: &[&str]) -> (i32, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(["-y", "-nostats"])
            .args(args)
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        (run.status.code().expect("exit code"), message)
    }

    fn make(&self, args: &[&str]) {
        let (code, message) = self.run(args);
        assert_eq!(code, 0, "{args:?}: {message}");
    }

    /// The luma of all pictures that `graph` makes of both films, which have
    /// this size.
    fn pictures(&self, graph: &str, (width, height): (usize, usize)) -> Vec<Vec<u8>> {
        self.make(&["-i", "a.y4m", "-i", "b.y4m", "-filter_complex", graph, "out.yuv"]);
        let data = std::fs::read(self.0.join("out.yuv")).unwrap();
        let size = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
        assert_eq!(data.len() % size, 0, "{graph}");
        data.chunks(size).map(|picture| picture[..width * height].to_vec()).collect()
    }

    /// The samples that `graph` makes of both sounds.
    fn samples(&self, graph: &str) -> Vec<i16> {
        self.make(&["-i", "a.wav", "-i", "b.wav", "-filter_complex", graph, "-f", "s16le", "out.raw"]);
        let data = std::fs::read(self.0.join("out.raw")).unwrap();
        data.as_chunks::<2>().0.iter().map(|sample| i16::from_le_bytes(*sample)).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The sample at a place of a picture that is 64 wide.
fn at(picture: &[u8], x: usize, y: usize) -> u8 {
    picture[y * WIDTH + x]
}

#[test]
fn one_film_lies_on_top_of_the_other() {
    let folder = Folder::new("overlay");
    let size = (WIDTH, HEIGHT);
    // The smaller one is at 10, 20, which is 32x24.
    let small = "[1:v]scale=32:24[s];[0:v][s]overlay=10:20";
    let pictures = folder.pictures(small, size);
    assert_eq!(pictures.len(), 20);
    for (n, picture) in pictures.iter().enumerate() {
        let below = 50 + n as u8;
        // Its last picture stays when it is over.
        let top = 150 + n.min(9) as u8;
        let places = [(9, 20), (10, 19), (10, 20), (41, 43), (42, 43), (41, 44)];
        let found = places.map(|(x, y)| at(picture, x, y));
        assert_eq!(found, [below, below, top, top, below, below], "picture {n}");
    }
    let lone = folder.pictures(&format!("{small}:eof_action=pass"), size);
    assert_eq!((lone.len(), at(&lone[9], 20, 30), at(&lone[10], 20, 30)), (20, 159, 60));
    assert_eq!(folder.pictures(&format!("{small}:shortest=1"), size).len(), 10);
    // The longer one goes on on top of the last picture below.
    let other = folder.pictures("[0:v]scale=32:24[s];[1:v][s]overlay=W-w:H-h", size);
    assert_eq!((other.len(), at(&other[15], 0, 0), at(&other[15], 63, 47)), (20, 159, 65));
    // It moves, and only for a while.
    let moving = folder.pictures(
        "[1:v]scale=32:24[s];[0:v][s]overlay=x='10*t*2':y=-8:enable='gte(t,0.5)'",
        size,
    );
    assert_eq!(at(&moving[4], 9, 0), 54);
    assert_eq!([9, 10, 41, 42].map(|x| at(&moving[5], x, 0)), [55, 155, 155, 55]);
    assert_eq!([13, 14].map(|x| at(&moving[7], x, 15)), [57, 157]);
    assert_eq!(at(&moving[7], 20, 16), 57);
}

#[test]
fn what_a_logo_does_not_cover_stays_visible() {
    let folder = Folder::new("logo");
    // Half as strong as white.
    let graph = "color=white:s=64x48:r=10:d=2,format=yuva420p,colorchannelmixer=aa=0.5[l];\
                 [0:v][l]overlay=32:0";
    let pictures = folder.pictures(graph, (WIDTH, HEIGHT));
    assert_eq!((pictures.len(), at(&pictures[0], 31, 5)), (20, 50));
    let mixed = at(&pictures[0], 32, 5);
    assert!((141..=144).contains(&mixed), "{mixed}");
}

#[test]
fn films_stand_next_to_each_other() {
    let folder = Folder::new("stack");
    let row = folder.pictures("hstack", (2 * WIDTH, HEIGHT));
    assert_eq!((row.len(), row[3][63], row[3][64], row[15][64]), (20, 53, 153, 159));
    let column = folder.pictures("[1:v][0:v]vstack=shortest=1", (WIDTH, 2 * HEIGHT));
    assert_eq!((column.len(), at(&column[9], 0, 47), at(&column[9], 0, 48)), (10, 159, 59));
    let grid = "[0:v]split=3[a][b][c];[a][b][1:v][c]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0";
    let grid = folder.pictures(grid, (2 * WIDTH, 2 * HEIGHT));
    let places = [0, 64, 48 * 128, 48 * 128 + 64].map(|place| grid[1][place]);
    assert_eq!((grid.len(), places), (20, [51, 51, 151, 51]));
}

#[test]
fn films_follow_each_other() {
    let folder = Folder::new("concat");
    let pictures = folder.pictures("[1:v][0:v]concat", (WIDTH, HEIGHT));
    let greys: Vec<u8> = pictures.iter().map(|picture| picture[0]).collect();
    assert_eq!(greys, (150..160).chain(50..70).collect::<Vec<u8>>());
}

#[test]
fn a_part_is_filled_up_with_silence() {
    let folder = Folder::new("silence");
    let args = [
        "-i", "a.y4m", "-i", "b.wav", "-i", "b.y4m", "-i", "a.wav", "-filter_complex",
        "[0:v][1:a][2:v][3:a]concat=n=2:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]", "-c:v", "h264",
        "-c:a", "pcm_s16le", "out.mkv",
    ];
    folder.make(&args);
    folder.make(&["-i", "out.mkv", "-vn", "-f", "s16le", "out.raw"]);
    let data = std::fs::read(folder.0.join("out.raw")).unwrap();
    let samples: Vec<i16> =
        data.as_chunks::<2>().0.iter().map(|sample| i16::from_le_bytes(*sample)).collect();
    // 1 s of the first sound, 1 s of nothing until its film is over, and 2 s of
    // the second one.
    let places = [0, RATE - 1, RATE, 2 * RATE - 1, 2 * RATE, 4 * RATE - 1].map(|n| samples[n]);
    assert_eq!((samples.len(), places), (4 * RATE, [3000, 3000, 0, 0, 1000, 1000]));
}

#[test]
fn sounds_are_mixed() {
    let folder = Folder::new("mix");
    let mixed = folder.samples("[0:a][1:a]amix=inputs=2:normalize=0");
    assert_eq!((mixed.len(), mixed[0], mixed[RATE - 1], mixed[RATE]), (2 * RATE, 4000, 4000, 1000));
    // Each gets half, and the longer one all of it, but not at once.
    let even = folder.samples("[0:a][1:a]amix=inputs=2:dropout_transition=0.5");
    assert_eq!((even.len(), even[0], even[RATE - 1]), (2 * RATE, 2000, 2000));
    let later = [RATE + 1, RATE + RATE / 4, RATE + RATE / 2 + 1].map(|n| even[n]);
    assert!((500..502).contains(&later[0]) && (660..670).contains(&later[1]), "{later:?}");
    assert_eq!(later[2], 1000);
    assert_eq!(folder.samples("[0:a][1:a]amix=duration=shortest").len(), RATE);
    let first = folder.samples("[1:a][0:a]amix=duration=first:weights=1 3");
    assert_eq!((first.len(), first[5]), (RATE, 1500));
    // Two channels, for as long as there are both.
    let both = folder.samples("[0:a][1:a]amerge");
    assert_eq!((both.len(), &both[..4]), (2 * RATE, &[1000, 3000, 1000, 3000][..]));
}

#[test]
fn streams_that_no_filter_takes_go_along() {
    let folder = Folder::new("along");
    folder.make(&["-i", "a.y4m", "-i", "a.wav", "-c:v", "h264", "-c:a", "flac", "film.mkv"]);
    let codecs = |args: &[&str]| {
        folder.make(&[&["-i", "film.mkv"], args, &["out.mkv"]].concat());
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .args(["probe".as_ref(), folder.0.join("out.mkv").as_os_str()])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&run.stdout).into_owned();
        let mut places: Vec<_> =
            ["h264", "flac"].iter().filter_map(|name| Some((text.find(name)?, *name))).collect();
        places.sort_unstable();
        places.into_iter().map(|(_, name)| name).collect::<Vec<_>>()
    };
    assert_eq!(codecs(&["-filter_complex", "[0:v]hflip"]), ["h264", "flac"]);
    assert_eq!(codecs(&["-filter_complex", "[0:v]hflip[v]", "-map", "[v]"]), ["h264"]);
    let graph = ["-filter_complex", "[0:v]hflip[v]", "-map", "0:a", "-map", "[v]", "-c:a", "copy"];
    assert_eq!(codecs(&graph), ["flac", "h264"]);
}

#[test]
fn what_does_not_go_together_is_refused() {
    let folder = Folder::new("refused");
    for (graph, more, reason) in [
        ("[0:v]hflip[v]", &[][..], "`[v]` goes nowhere"),
        ("[0:v]hflip[v]", &["-map", "[w]"], "`-map [w]`"),
        ("[0:v]hflip[v]", &["-map", "[v]", "-map", "[v]"], "twice"),
        ("[0:v]hflip", &["-c:v", "copy"], "`copy` is not for pictures"),
        ("[0:v]volume=2", &[], "for sound"),
        ("[5:v]hflip", &[], "no stream `[5:v]`"),
        ("[0:v]scale=32:32[a];[a][1:v]hstack", &[], "same height"),
        ("[0:v]scale=32:32[a];[a][1:v]concat", &[], "same size"),
        ("color=red[c];[c][0:v]overlay", &[], "has no end"),
        ("[0:v]hflip", &["-vf", "reverse"], "write its filters into that"),
        ("[0:v]nonsense", &[], "no filter `nonsense`"),
    ] {
        let args = [&["-i", "a.y4m", "-i", "b.y4m", "-filter_complex", graph], more, &["no.mp4"]];
        let (code, message) = folder.run(&args.concat());
        assert_eq!(code, 2, "{graph}: {message}");
        assert!(message.contains(reason), "{graph}: {message}");
        assert!(!folder.0.join("no.mp4").exists());
    }
}
