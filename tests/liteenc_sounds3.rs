//! `liteenc` with filters for sound: what ffmpeg makes of the same sound.
//!
//! `sounds3.txt` has some of ffmpeg's samples for every filter in
//! `tests/sounds3_tools/filters.txt`, and `sounds3-said.txt` what it says with
//! those in `said.txt`; `expect.py` next to that writes both.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const EXPECTED: &str = include_str!("fixtures/sounds3.txt");
const SAID: &str = include_str!("fixtures/sounds3-said.txt");

/// Three quarters of a second in stereo at 16 kHz: a loud and a quiet part, with
/// triangles, noise and a gap.
fn heard() -> Vec<u8> {
    let mut state = 1_u32;
    let mut samples = Vec::new();
    for n in 0..12_000_i32 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = (state >> 20) as i32 - 2048;
        let slow = (n * 7 % 400 - 200).abs() * 80 - 8000;
        let fast = (n * 61 % 400 - 200).abs() * 40 - 4000;
        let loud = if n % 6000 < 3500 { 4 } else { 1 };
        let gap = i32::from(!(5000..5600).contains(&n));
        let left = ((slow + fast + noise) * loud).div_euclid(4) * gap;
        let right = ((slow - fast + noise.div_euclid(2)) * loud).div_euclid(5) * gap;
        samples.extend((left as i16).to_le_bytes());
        samples.extend((right as i16).to_le_bytes());
    }
    samples
}

/// What the program makes of that sound, as floats, and what it says.
fn run(filter: &str) -> Result<(Vec<f32>, String), String> {
    let flag = if filter.contains([';', '[']) { "-filter_complex" } else { "-af" };
    let mut child = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .args(["-f", "s16le", "-ar", "16000", "-ac", "2", "-i", "-", flag, filter])
        .args(["-f", "f32le", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run liteenc");
    let mut input = child.stdin.take().unwrap();
    // It may stop reading early.
    let writer = std::thread::spawn(move || drop(input.write_all(&heard())));
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    let said = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        return Err(said);
    }
    let samples = output.stdout.as_chunks::<4>().0.iter();
    Ok((samples.map(|bytes| f32::from_le_bytes(*bytes)).collect(), said))
}

/// Does something with every item, several at a time.
fn side_by_side<T: Sync>(items: &[T], work: impl Fn(&T) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                    work(item);
                }
            });
        }
    });
}

#[test]
fn filters_give_what_ffmpeg_gives() {
    let lines: Vec<&str> = EXPECTED.lines().collect();
    assert!(lines.len() >= 8);
    let wrong = Mutex::new(Vec::new());
    side_by_side(&lines, |line| {
        let mut parts = line.split('\t');
        let filter = parts.next().unwrap();
        let count: usize = parts.next().unwrap().parse().unwrap();
        let wanted = parts.next().unwrap().split(' ').map(|text| text.parse::<f32>().unwrap());
        let problem = match run(filter) {
            Err(message) => message,
            Ok((made, _)) if made.len() != count => format!("{} samples, not {count}", made.len()),
            Ok((made, _)) => {
                let step = (count / 24).max(1) | 1;
                let made = made.iter().skip(step / 2).step_by(step);
                let far = made.zip(wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                if far < 6e-4 { return } else { format!("{far} away from ffmpeg's samples") }
            }
        };
        wrong.lock().unwrap().push(format!("{filter}: {problem}"));
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The numbers of a line, and what is around them.
fn numbers(line: &str) -> (Vec<f64>, String) {
    let mut found = Vec::new();
    let mut around = String::new();
    let mut rest = line;
    while let Some(letter) = rest.chars().next() {
        let is_part = |c: char| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e');
        let size = rest.find(|c| !is_part(c)).unwrap_or(rest.len());
        match rest[..size].parse::<f64>() {
            Ok(number) => {
                found.push(number);
                around.push('#');
                rest = &rest[size..];
            }
            Err(_) => {
                around.push(letter);
                rest = &rest[letter.len_utf8()..];
            }
        }
    }
    // Spaces make columns, whose numbers can be one digit longer.
    (found, around.split_whitespace().collect::<Vec<_>>().join(" "))
}

#[test]
fn filters_say_what_ffmpeg_says() {
    let blocks: Vec<&str> = SAID.strip_prefix("> ").unwrap().split("\n> ").collect();
    assert!(blocks.len() >= 12);
    let wrong = Mutex::new(Vec::new());
    side_by_side(&blocks, |block| {
        let (filter, wanted) = block.split_once('\n').unwrap();
        let said = run(filter).map_or_else(|message| message, |(_, said)| said);
        let own: Vec<&str> = said.lines().filter_map(|line| line.strip_prefix("[Parsed_")).collect();
        let wanted: Vec<&str> = wanted.lines().filter_map(|line| line.strip_prefix('[')).collect();
        let mut problems = Vec::new();
        if own.len() != wanted.len() || wanted.is_empty() {
            problems.push(format!("{} lines, not {}: {said:.300}", own.len(), wanted.len()));
        }
        for (own, wanted) in own.iter().zip(&wanted) {
            let ((ours, around), (theirs, wanted_around)) = (numbers(own), numbers(wanted));
            // Flatness is about logarithms, in which the rounding of empty bands counts.
            let share = if own.contains("flatness") { 3e-3 } else { 1e-3 };
            let is_near = |(a, b): (&f64, &f64)| (a - b).abs() <= (share * b.abs()).max(2e-6);
            // The levels between samples are rounded to a tenth.
            let is_rounded = own.contains("dBFS");
            let is_same = |(a, b): (&f64, &f64)| is_near((a, b)) || (is_rounded && (a - b).abs() < 0.11);
            if around != wanted_around || !ours.iter().zip(&theirs).all(is_same) {
                problems.push(format!("{own}, not {wanted}"));
            }
        }
        if !problems.is_empty() {
            problems.truncate(4);
            wrong.lock().unwrap().push(format!("{filter}: {}", problems.join("\n    ")));
        }
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn repairs_say_how_much_they_found() {
    for (filter, text) in [
        ("adeclick", "[Parsed_adeclick_0] Detected clicks in "),
        ("anull,adeclip", "[Parsed_adeclip_1] Detected clips in 0 of 24000 samples (0%)."),
    ] {
        let (samples, said) = run(filter).unwrap();
        assert_eq!(samples.len(), 24_000);
        assert_eq!(said.matches(text).count(), 1, "{filter}: {said}");
    }
}

#[test]
fn wrong_options_are_named() {
    for (filter, reason) in [
        ("afftdn=nr=0", "`0` is not a number from 0.01 to 97"),
        ("afftdn=nt=loud", "`loud` is not known"),
        ("afftdn=nt=c:bn='1 2 x'", "is not a list of up to 15 decibels"),
        ("afftdn=bm=2", "band_multiplier"),
        ("anlmdn=p=1", "1 s is not from 0.001 to 0.1 s"),
        ("adeclick=m=x", "`x` is not known"),
        ("adeclip=hsize=10", "is not a number from 100 to 9999"),
        ("agate=range=2", "2 is not from 0 to 1"),
        ("agate=enable='x'", "`x` is not known"),
        ("deesser=i=2", "is not a number from 0 to 1"),
        ("adeclick=burn=2", "no option `burn`"),
        ("astats=measure_overall=Loudness", "`Loudness` is not known"),
        ("aspectralstats=win_size=1000", "only powers of two"),
        ("lowpass=t=x", "`x` is not known"),
        ("lowpass=b=512", "blocksize"),
        ("bass=c=FL|XX", "`XX` is not a channel"),
        ("superequalizer=1b=21", "is not a number from 0 to 20"),
        ("firequalizer=gain='g'", "`g` is not known"),
        ("firequalizer=gain='log(-1)'", "not a number for every frequency"),
        ("firequalizer=gain_entry='entry(5,0);entry(2,0)'", "a higher frequency than the last"),
        ("firequalizer=min_phase=1", "min_phase"),
        ("firequalizer=dumpfile=x", "dumpfile"),
        ("anequalizer=c0 f=200", "is not a band like"),
        ("anequalizer=c0 f=200 w=9 g=1:curves=1", "curves"),
        ("aiir=f=tf", "`d`"),
        ("aiir=f=ll", "`ll` is not known"),
        ("aiir=z=0.5+1i", "without its mirror image"),
        ("asubcut=order=2", "is not a number from 3 to 20"),
        ("[0:a]acrossover=split=1000 500[a][b];[a][b]amix", "higher than the one before"),
        ("[0:a]acrossover=split=9000[a][b];[a][b]amix", "more than half of the sample rate"),
        ("[0:a]asplit[a][b];[a][b]afir=ir=1", "there are only 1"),
        ("[0:a]asplit[a][b];[a][b]afir=maxir=0.5", "longer than 0.5 s"),
        ("chorus=0.5:0.9:50|60:0.4:0.25|0.4:2", "as many"),
        ("flanger=speed=20", "is not a number from 0.1 to 10"),
        ("aphaser=type=x", "`x` is not known"),
        ("vibrato=d=2", "is not a number from 0 to 1"),
        ("apulsator=mode=round", "`round` is not known"),
        ("haas=left_phase=x", "left_phase"),
        ("stereotools=mode=lr", "`lr` is not known"),
        ("compand=attacks=1|2:decays=1", "as many as decays"),
        ("compand=points=-20/-20|-30/-10", "points"),
        ("mcompand=0.1 6 -47/-40 100", "that come in pairs"),
        ("mcompand=0\\,0 6 -47/-40 9000", "below half of the sample rate"),
        ("speechnorm=peak=2", "is not a number from 0 to 1"),
        ("acrusher=bits=65", "is not a number from 1 to 64"),
        ("aeval=val(0", "aeval"),
        ("aeval=1|2:c=mono", "aeval"),
        ("aselect=nothing", "`nothing` is not known"),
        ("rubberband=formant=preserved", "formant"),
        ("dialoguenhance=voice=1", "is not a number from 2 to 32"),
        ("[0:a]asplit=3[a][b][c];[a][b][c]headphone=FL|XX", "`XX`"),
    ] {
        let error = run(filter).expect_err(filter);
        assert!(error.contains(reason), "{filter}: {error}");
    }
}
