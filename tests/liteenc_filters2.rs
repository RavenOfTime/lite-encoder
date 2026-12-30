//! `liteenc` with the filters that grade, blend, find and measure: what ffmpeg
//! makes of the same film, sample by sample and message by message.
//!
//! `filters2.txt` has a coarse grid of ffmpeg's samples for every filter; it is
//! written by `tests/filters2_tools/expect.py`. The film `filters2.mp4` has six
//! pictures of a test card, five black ones and six of a slow zoom.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::codec::gif::GifReader;

const FILM: &[u8] = include_bytes!("fixtures/filters2.mp4");
const EXPECTED: &str = include_str!("fixtures/filters2.txt");

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("liteenc-filters2-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("in.mp4"), FILM).unwrap();
        Folder(path)
    }

    /// Whether `liteenc` was content, and what it said.
    fn run(&self, args: &[&str]) -> (bool, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .arg("-y")
            .args(args)
            .output()
            .expect("run liteenc");
        (run.status.success(), String::from_utf8_lossy(&run.stderr).into_owned())
    }

    fn make(&self, args: &[&str]) -> Vec<u8> {
        let (is_good, message) = self.run(args);
        assert!(is_good, "{args:?}: {message}");
        std::fs::read(self.0.join(args.last().unwrap())).unwrap()
    }

    /// What this graph makes of the film, or of a sound that it makes itself.
    fn film(&self, graph: &str, name: &str) -> Film {
        let start = if graph.starts_with("aevalsrc") { "" } else { "[0:v]" };
        let graph = format!("{start}{graph}[v]");
        Film::new(&self.make(&["-i", "in.mp4", "-filter_complex", &graph, "-map", "[v]", name]))
    }

    /// The lines that one filter wrote about the film.
    fn says(&self, filter: &str) -> Vec<String> {
        let (is_good, message) = self.run(&["-i", "in.mp4", "-vf", filter, "out.y4m"]);
        assert!(is_good, "{filter}: {message}");
        message.lines().filter(|line| line.starts_with("[Parsed_")).map(String::from).collect()
    }

    fn refuses(&self, filter: &str) -> String {
        let (is_good, message) = self.run(&["-i", "in.mp4", "-vf", filter, "out.y4m"]);
        assert!(!is_good, "{filter} was taken");
        message
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The pictures of a .y4m file.
struct Film {
    width: usize,
    height: usize,
    pictures: Vec<Vec<u8>>,
}

impl Film {
    fn new(file: &[u8]) -> Self {
        let end = file.iter().position(|&byte| byte == b'\n').unwrap();
        let head = String::from_utf8(file[..end].to_vec()).unwrap();
        let side = |name| {
            let field = head.split(' ').find_map(|field| field.strip_prefix(name)).unwrap();
            field.parse::<usize>().unwrap()
        };
        let (width, height) = (side("W"), side("H"));
        let size = width * height + 2 * width.div_ceil(2) * height.div_ceil(2);
        let pictures = file[end + 1..].chunks("FRAME\n".len() + size);
        let pictures = pictures.map(|picture| picture["FRAME\n".len()..].to_vec()).collect();
        Film { width, height, pictures }
    }

    /// The samples that `expect.py` takes of a picture.
    fn grid(&self, number: usize) -> Vec<u8> {
        let (luma, chroma) = self.pictures[number].split_at(self.width * self.height);
        let (wide, high) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mut samples = grid(luma, (self.width, self.height), (8, 5));
        for plane in chroma.chunks(wide * high) {
            samples.extend(grid(plane, (wide, high), (4, 3)));
        }
        samples
    }
}

/// Samples from the middles of so many fields.
fn grid(plane: &[u8], (width, height): (usize, usize), (across, down): (usize, usize)) -> Vec<u8> {
    let at = |x: usize, y: usize| {
        let row = (2 * y + 1) * height / (2 * down);
        plane[row * width + (2 * x + 1) * width / (2 * across)]
    };
    (0..down).flat_map(|y| (0..across).map(move |x| at(x, y))).collect()
}

fn samples(text: &str) -> Vec<u8> {
    let digits = text.as_bytes().chunks(2).map(|two| std::str::from_utf8(two).unwrap());
    digits.map(|two| u8::from_str_radix(two, 16).unwrap()).collect()
}

/// What is wrong with the pictures of one line of `filters2.txt`.
fn compare(folder: &Folder, line: &str, name: &str) -> Option<String> {
    let fields: Vec<&str> = line.split(" | ").collect();
    let [kind, graph, size, count, pictures] = fields[..] else { panic!("{line}") };
    let film = folder.film(graph, name);
    let made = (format!("{}x{}", film.width, film.height), film.pictures.len().to_string());
    if made != (size.to_string(), count.to_string()) {
        return Some(format!("{graph}: {} pictures of {}, not {count} of {size}", made.1, made.0));
    }
    for picture in pictures.split(' ') {
        let (number, wanted) = picture.split_once(':').unwrap();
        let (made, wanted) = (film.grid(number.parse().unwrap()), samples(wanted));
        let steps: Vec<u8> = made.iter().zip(&wanted).map(|(a, b)| a.abs_diff(*b)).collect();
        let mean = steps.iter().map(|&step| f64::from(step)).sum::<f64>() / steps.len() as f64;
        let most = steps.iter().max().unwrap();
        // Next to edges a converter to RGB has some freedom, for chroma has only
        // every other pixel.
        let limits = if kind == "rgb" { (1.2, 12) } else { (0.6, 6) };
        if mean > limits.0 || *most > limits.1 {
            return Some(format!("{graph}: picture {number} is {mean:.2} off, at most {most}"));
        }
    }
    None
}

#[test]
fn pictures_are_those_of_ffmpeg() {
    let folder = Folder::new("pictures");
    let lines: Vec<&str> = EXPECTED.lines().collect();
    let share = lines.len().div_ceil(4);
    let wrong: Vec<String> = std::thread::scope(|scope| {
        let folder = &folder;
        let parts: Vec<_> = (lines.chunks(share).enumerate())
            .map(|(part, lines)| {
                scope.spawn(move || {
                    let name = format!("out{part}.y4m");
                    let wrong = lines.iter().filter_map(|line| compare(folder, line, &name));
                    wrong.collect::<Vec<_>>()
                })
            })
            .collect();
        parts.into_iter().flat_map(|part| part.join().unwrap()).collect()
    });
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// ------------------------------------------------------------------ finding --

#[test]
fn what_is_found_is_said_as_ffmpeg_says_it() {
    let folder = Folder::new("finding");
    let start = "[Parsed_freezedetect_0] lavfi.freezedetect.freeze_";
    for (filter, lines) in [
        (
            "blackdetect=d=0.1",
            vec!["[Parsed_blackdetect_0] black_start:0.5 black_end:0.916667 black_duration:0.416667".into()],
        ),
        (
            "freezedetect=n=0.001:d=0.2",
            vec![
                format!("{start}start: 0.5"),
                format!("{start}duration: 0.416667"),
                format!("{start}end: 0.916667"),
            ],
        ),
        (
            "scdet=t=5",
            vec![
                "[Parsed_scdet_0] lavfi.scd.score: 24.037, lavfi.scd.time: 0.5".into(),
                "[Parsed_scdet_0] lavfi.scd.score: 35.680, lavfi.scd.time: 0.916667".into(),
            ],
        ),
        (
            "scdet=t=35.6",
            vec!["[Parsed_scdet_0] lavfi.scd.score: 35.680, lavfi.scd.time: 0.916667".into()],
        ),
        ("scdet=t=35.7", vec![]),
    ] {
        assert_eq!(folder.says(filter), lines, "{filter}");
    }
    let black = folder.says("blackframe");
    assert_eq!(black.len(), 5, "{black:?}");
    assert!(black[0].starts_with("[Parsed_blackframe_0] frame:6 pblack:100 pts:"), "{}", black[0]);
    assert!(black[4].contains(" t:0.833333 "), "{}", black[4]);
}

#[test]
fn the_picture_without_bars_is_found() {
    let folder = Folder::new("bars");
    let lines = folder.says("crop=80:40:8:8,pad=96:64:4:14:black,cropdetect=round=2:reset=0");
    assert_eq!(lines.len(), 15, "{lines:?}");
    assert!(lines[2].ends_with("crop=80:40:4:14"), "{}", lines[2]);
}

#[test]
fn measured_values_can_be_printed() {
    let folder = Folder::new("values");
    let text = folder.make(&[
        "-i", "in.mp4", "-vf", "signalstats,metadata=print:file=values.txt", "out.y4m",
    ]);
    assert!(!text.is_empty());
    let text = std::fs::read_to_string(folder.0.join("values.txt")).unwrap();
    let first: Vec<&str> = text.split("frame:1 ").next().unwrap().lines().collect();
    assert!(first[0].starts_with("frame:0 ") && first[0].ends_with("pts_time:0"), "{}", first[0]);
    for line in [
        "YMIN=20", "YLOW=32", "YAVG=84.7861", "YHIGH=170", "YMAX=210", "UAVG=124.454",
        "VAVG=137.679", "SATLOW=25", "SATAVG=68.3457", "SATMAX=122", "HUEMED=162",
        "HUEAVG=184.243", "YDIF=0", "YBITDEPTH=8",
    ] {
        let line = format!("lavfi.signalstats.{line}");
        assert!(first.contains(&line.as_str()), "{line} is not in {first:?}");
    }
}

/// Whether two texts are the same but for the last digit of their numbers.
fn is_alike(a: &str, b: &str) -> bool {
    let parts = |text: &str| -> Vec<String> {
        text.split([' ', ':', '(', ')']).map(String::from).collect()
    };
    let (a, b) = (parts(a), parts(b));
    a.len() == b.len()
        && a.iter().zip(&b).all(|(a, b)| match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(a), Ok(b)) => (a - b).abs() < 1.5e-5 || a == b,
            _ => a == b,
        })
}

/// What a graph says that starts with the film, and the file `found.txt`.
fn judged(folder: &Folder, graph: &str) -> (Vec<String>, String) {
    let graph = format!("[0:v]{graph}");
    let (is_good, message) = folder.run(&["-i", "in.mp4", "-lavfi", &graph, "-f", "null", "-"]);
    assert!(is_good, "{graph}: {message}");
    let lines = message.lines().filter(|line| line.starts_with("[Parsed_")).map(String::from);
    let file = std::fs::read_to_string(folder.0.join("found.txt")).unwrap_or_default();
    (lines.collect(), file)
}

#[test]
fn two_films_are_compared_as_in_ffmpeg() {
    let folder = Folder::new("likeness");
    for (graph, summary, count, first) in [
        (
            "split[a][b];[b]avgblur=2[c];[a][c]psnr=stats_file=found.txt",
            "[Parsed_psnr_2] PSNR y:23.919220 u:24.558152 v:23.195663 average:23.887144 \
             min:20.416126 max:74.158950",
            17,
            "n:1 mse_avg:590.84 mse_y:547.48 mse_u:499.57 mse_v:855.54 psnr_avg:20.42 psnr_y:20.75 \
             psnr_u:21.14 psnr_v:18.81 ",
        ),
        (
            "split[a][b];[b]avgblur=2[c];[a][c]psnr=f=found.txt:stats_version=2:output_max=1",
            "[Parsed_psnr_2] PSNR y:23.919220 u:24.558152 v:23.195663 average:23.887144 \
             min:20.416126 max:74.158950",
            18,
            "psnr_log_version:2 fields:n,mse_avg,mse_y,mse_u,mse_v,psnr_avg,psnr_y,psnr_u,psnr_v,\
             max_avg,max_y,max_u,max_v",
        ),
        (
            "split[a][b];[b]avgblur=2[c];[a][c]ssim=stats_file=found.txt",
            "[Parsed_ssim_2] SSIM Y:0.810877 (7.232556) U:0.819867 (7.444064) V:0.793611 \
             (6.853144) All:0.809498 (7.200998)",
            17,
            "n:1 Y:0.653888 U:0.642270 V:0.549122 All:0.634491 (4.371013)",
        ),
        (
            "split[a][b];[a][b]ssim=stats_file=found.txt",
            "[Parsed_ssim_1] SSIM Y:1.000000 (inf) U:1.000000 (inf) V:1.000000 (inf) All:1.000000 (inf)",
            17,
            "n:1 Y:1.000000 U:1.000000 V:1.000000 All:1.000000 (inf)",
        ),
    ] {
        let (lines, file) = judged(&folder, graph);
        assert!(lines.len() == 1 && is_alike(&lines[0], summary), "{lines:?}, not {summary}");
        let found: Vec<&str> = file.lines().collect();
        assert_eq!(found.len(), count, "{graph}");
        assert!(is_alike(found[0], first), "{}, not {first}", found[0]);
    }
    // A name that comes later does not take the stream from an input without one.
    let film = ["-i", "in.mp4", "-i", "in.mp4", "-lavfi", "ssim;[0:v][1:v]psnr", "-f", "null", "-"];
    let (is_good, message) = folder.run(&film);
    assert!(is_good && message.contains("PSNR y:inf u:inf v:inf average:inf"), "{message}");
}

#[test]
fn woven_fields_are_found() {
    let folder = Folder::new("fields");
    let film = |rows: &str, options: &str| {
        let later = "[b]trim=start_frame=1,setpts=PTS-STARTPTS[c]";
        let woven = format!("[a][c]blend=all_expr='if(mod(Y,2),{rows})':shortest=1");
        judged(&folder, &format!("split[a][b];{later};{woven},idet{options}")).0
    };
    let start = "[Parsed_idet_4]";
    let repeats = format!("{start} Repeated Fields: Neither:    12 Top:     2 Bottom:     2");
    let upper = [
        repeats.clone(),
        format!("{start} Single frame detection: TFF:    14 BFF:     0 Progressive:     0 Undetermined:     2"),
        format!("{start} Multi frame detection: TFF:    16 BFF:     0 Progressive:     0 Undetermined:     0"),
    ];
    assert_eq!(film("B,A", ""), upper);
    let printed = "=half_life=2,metadata=print:key=lavfi.idet.multiple.bff:file=found.txt";
    let lower = film("A,B", printed);
    assert_eq!(lower[0], repeats);
    assert!(lower[1].contains(" TFF:     0 BFF:    14 "), "{}", lower[1]);
    let file = std::fs::read_to_string(folder.0.join("found.txt")).unwrap();
    assert_eq!(file.lines().last(), Some("lavfi.idet.multiple.bff=3.40"));
}

// ------------------------------------------------------------------- sounds --

/// The samples of a .wav file with one channel of 16 bits.
fn sound(folder: &Folder, graph: &str) -> Vec<i16> {
    let file = folder.make(&["-i", "in.mp4", "-lavfi", graph, "-c:a", "pcm_s16le", "out.wav"]);
    let start = file.windows(4).position(|four| four == b"data").unwrap() + 8;
    file[start..].chunks(2).map(|two| i16::from_le_bytes([two[0], two[1]])).collect()
}

/// Filters can make a film from nothing, without any `-i`.
#[test]
fn a_graph_needs_no_input() {
    let folder = Folder::new("nothing");
    let film = Film::new(&folder.make(&["-lavfi", "color=red:s=32x16:d=0.4", "out.y4m"]));
    assert_eq!((film.width, film.height, film.pictures.len()), (32, 16, 10));
    assert_eq!((film.pictures[9][0], film.pictures[9][32 * 16]), (81, 90));
    let both = "testsrc=s=64x48[v];sine[a]";
    let made = folder.make(&["-filter_complex", both, "-map", "[v]", "-map", "[a]", "-t", "0.5", "out.mkv"]);
    assert!(made.len() > 1000);
    let (_, probe) = folder.run(&["-i", "out.mkv", "-f", "null", "-"]);
    assert!(!probe.contains("panicked"), "{probe}");
    for (args, word) in [
        (&["-lavfi", "null", "out.mp4"][..], "no stream"),
        (&["-lavfi", "sine=d=1[a]", "-map", "0:v", "out.mp4"], "there is none"),
        (&["-lavfi", "sine=d=1", "-map_metadata", "1", "out.wav"], "there is no input"),
        (&["-lavfi", "sine=d=1", "-map_chapters", "2", "out.wav"], "there is no input"),
        (&["out.mp4"], "no input given"),
    ] {
        let (is_good, message) = folder.run(args);
        assert!(!is_good && message.contains(word), "{args:?}: {message}");
    }
}

/// Six channels with a level of their own each, from 0.1 to 0.6.
const SIX: &str = "aevalsrc=0.1|0.2|0.3|0.4|0.5|0.6:c=5.1:s=8000:d=0.1";

#[test]
fn channels_go_where_they_should() {
    let folder = Folder::new("channels");
    for (graph, channels, expected) in [
        ("channelsplit=5.1:channels=LFE", 1, &[0.4][..]),
        ("channelsplit=5.1:BL+FC[a][b];[b][a]join", 2, &[0.3, 0.5]),
        ("asplit[a][b];[b]channelmap=FC[c];[a][c]join=channel_layout=3.0", 3, &[0.1, 0.2, 0.3]),
        ("asplit[a][b];[a][b]join=map=0.BL-FR|1.3-FL", 2, &[0.4, 0.5]),
        ("channelmap=map=FC-FR|FL-FL", 2, &[0.1, 0.3]),
        ("channelmap=5|0|1|LFE:channel_layout=quad", 4, &[0.6, 0.1, 0.2, 0.4]),
        ("channelmap=channel_layout=stereo", 2, &[0.1, 0.2]),
    ] {
        let made = sound(&folder, &format!("{SIX},{graph}"));
        assert_eq!(made.len(), 800 * channels, "{graph}");
        for (made, wanted) in made[400 * channels..].iter().zip(expected) {
            assert!((f64::from(*made) - wanted * 32768.0).abs() < 2.0, "{graph}: {made}, not {wanted}");
        }
    }
    for (graph, word) in [
        ("channelsplit=channels=SL", "SL"),
        ("channelsplit=nothing", "nothing"),
        ("join=inputs=1:channel_layout=7.1", "SL"),
        ("asplit[a][b];[a][b]join=map=2.0-FL", "2.0-FL"),
        ("channelmap=7", "channel 7"),
        ("channelmap=FL-FL|FR-FL:channel_layout=stereo", "twice"),
    ] {
        let graph = format!("{SIX},{graph}");
        let (is_good, message) = folder.run(&["-lavfi", &graph, "out.wav"]);
        assert!(!is_good && message.contains(word), "{graph}: {message}");
    }
}

#[test]
fn one_sound_fades_into_the_next() {
    let folder = Folder::new("fade");
    let both = "aevalsrc=0.5:s=8000:d=1[a];aevalsrc=0.25:s=8000:d=1[b];[a][b]acrossfade=";
    let near = |made: i16, wanted: f64| (f64::from(made) - wanted * 32768.0).abs() < 12.0;
    let made = sound(&folder, &format!("{both}d=0.5"));
    assert_eq!(made.len(), 12_000);
    assert!(near(made[3_000], 0.5) && near(made[6_000], 0.375) && near(made[9_000], 0.25));
    assert!(near(made[5_000], 0.4375), "{}", made[5_000]);
    let made = sound(&folder, &format!("{both}ns=2000:c1=nofade:c2=nofade"));
    assert_eq!(made.len(), 14_000);
    assert!(near(made[7_000], 0.75), "{}", made[7_000]);
    let made = sound(&folder, &format!("{both}d=0.5:o=0"));
    assert_eq!(made.len(), 16_000);
    assert!(near(made[6_000], 0.25) && near(made[10_000], 0.125), "{}", made[10_000]);
}

#[test]
fn a_spectrum_has_room_for_its_legend() {
    let folder = Folder::new("legend");
    let sound = "aevalsrc=0.5*sin(2*PI*1000*t):s=8000:d=1";
    let film = folder.film(&format!("{sound},showspectrumpic=s=96x64"), "legend.y4m");
    assert_eq!((film.width, film.height, film.pictures.len()), (96 + 2 * 122, 64 + 2 * 64, 1));
    // The tone is a quarter of the way up.
    let row = |y: usize| f64::from(film.pictures[0][(64 + y) * film.width + 122 + 48]);
    assert!(row(47) > 100.0 && row(20) < 40.0, "{} {}", row(47), row(20));
}

// ----------------------------------------------------------------- palettes --

/// How near the pictures of a GIF are to those of the film, in decibels.
fn nearness(folder: &Folder, gif: &str) -> (usize, f64) {
    let film = folder.make(&["-i", "in.mp4", "-vf", "scale=96:64", "film.y4m"]);
    // Pictures that are the same are one in the file.
    let own = folder.make(&["-i", gif, "-vf", "fps=12", "own.y4m"]);
    let (film, own) = (Film::new(&film), Film::new(&own));
    let mut sum = 0.0;
    let mut count = 0;
    for (own, film) in own.pictures.iter().zip(&film.pictures) {
        let steps = own.iter().zip(film).map(|(a, b)| f64::from(a.abs_diff(*b)).powi(2));
        sum += steps.sum::<f64>();
        count += own.len();
    }
    (own.pictures.len(), 10.0 * (255.0 * 255.0 * count as f64 / sum).log10())
}

#[test]
fn a_gif_takes_the_palette_that_was_made_for_it() {
    let folder = Folder::new("gif");
    let graph = |make: &str, take: &str| {
        format!("[0:v]split[a][b];[a]palettegen{make}[p];[b][p]paletteuse{take}")
    };
    let mut sizes = Vec::new();
    for (make, take, least) in [
        ("", "", 26.5),
        ("=stats_mode=diff", "=dither=bayer:bayer_scale=3:diff_mode=rectangle", 25.5),
        ("=max_colors=16:reserve_transparent=0", "=dither=none", 24.0),
        ("=stats_mode=single", "=new=1:dither=floyd_steinberg", 25.5),
    ] {
        let file = folder.make(&["-i", "in.mp4", "-filter_complex", &graph(make, take), "out.gif"]);
        let (count, near) = nearness(&folder, "out.gif");
        assert!(near > least, "{make} {take}: {near:.1} dB");
        assert!(count >= 16, "{make} {take}: {count} pictures");
        sizes.push(file.len());
    }
    assert!(sizes[2] < sizes[0] / 2, "16 colours take {} bytes, 256 take {}", sizes[2], sizes[0]);
}

#[test]
fn a_palette_is_a_picture_of_16x16() {
    let folder = Folder::new("palette");
    folder.make(&["-i", "in.mp4", "-vf", "palettegen=max_colors=32", "-frames:v", "1", "p.png"]);
    let graph = "[0:v][1:v]paletteuse=dither=none";
    folder.make(&["-i", "in.mp4", "-i", "p.png", "-lavfi", graph, "out.gif"]);
    let (count, near) = nearness(&folder, "out.gif");
    assert!(count >= 16 && near > 23.0, "{count} pictures, {near:.1} dB");
    let file = std::fs::read(folder.0.join("out.gif")).unwrap();
    let mut colours = std::collections::HashSet::new();
    let mut reader = GifReader::new(&file).unwrap();
    while let Some(frame) = reader.next_frame().unwrap() {
        colours.extend(frame.picture.planes[0].chunks(4).map(|own| own.to_vec()));
    }
    assert!(colours.len() <= 32, "{} colours", colours.len());
}

// ------------------------------------------------------------------- errors --

/// Pictures that have nothing to do with each other are changed at the same time.
#[test]
fn the_number_of_threads_changes_nothing() {
    let folder = Folder::new("threads");
    for filter in [
        "scale=300:200,eq=gamma=1.3:brightness=0.1*sin(t*20):eval=frame,hflip",
        "curves=preset=vintage,rotate=t,crop=60:40,negate",
        // These go on from what they did before.
        "hue=h=random(1)*360,scale=200:-2",
        "noise=alls=30:allf=t,hqdn3d,gblur=2,fade=in:2:5",
        "hue=h='st(0,ld(0)+20)',vignette",
        // Off, on and off again, and pictures that are shown more than once.
        "gblur=3:enable='between(n,4,9)',fps=60,unsharp",
        "scale=100:-2,reverse,transpose,tile=2x2,scale=300:-2",
    ] {
        let made = |threads| {
            let name = format!("{threads}.y4m");
            folder.make(&["-threads", threads, "-i", "in.mp4", "-an", "-vf", filter, &name])
        };
        let alone = made("1");
        for threads in ["2", "7", "0"] {
            assert!(made(threads) == alone, "{filter} with {threads} threads");
        }
    }
}

#[test]
fn what_is_not_done_is_named() {
    let folder = Folder::new("errors");
    for (filter, word) in [
        ("palettegen=use_alpha=1", "use_alpha"),
        ("palettegen=max_colors=300", "max_colors"),
        ("colorbalance=pl=1", "pl"),
        ("cropdetect=mode=mvedges", "mode"),
        ("curves=preset=unknown", "preset"),
        ("curves=all=0.5/0.5 0.2/0.4", "all"),
        ("lut3d=nothing.cube", "nothing.cube"),
        ("blackdetect=dd=1", "dd"),
        ("vignette=angle=nothing", "angle"),
        ("idet=analyze_interlaced_flag=1", "analyze_interlaced_flag"),
        ("minterpolate=mi_mode=other", "mi_mode"),
        ("zoompan=z=nothing", "zoom"),
        ("delogo=x=90:y=0:w=20:h=10", "box"),
        ("geq=cb=128", "luma"),
        ("geq=lum=p(X)", "lum"),
        ("geq=lum=X:r=Y", "either"),
        ("drawgrid=c=nothing", "nothing"),
        ("mpdecimate=frac=2", "frac"),
        ("split[a][b];[a][b]xfade=transition=custom", "transition"),
        ("split[a][b];[a][b]psnr=output_max=1", "output_max"),
        ("split[a][b];[a][b]psnr=ts_sync_mode=nearest", "ts_sync_mode"),
        ("split[a][b];[b]scale=48:32[c];[a][c]blend=all_mode=average", "blend"),
    ] {
        let message = folder.refuses(filter);
        assert!(message.contains(word), "{filter}: {message}");
    }
}
