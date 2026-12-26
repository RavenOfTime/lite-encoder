//! `liteenc -af` with filters that follow how loud sound is, or say it.

use std::path::PathBuf;
use std::process::Command;

const RATE: usize = 48_000;

struct Folder(PathBuf);

impl Folder {
    /// With `in.wav`: 5 s of mono in which a tone of a tenth of full scale stops
    /// from 1 to 2 s and from 3 s to 4.5 s.
    fn new(name: &str) -> Self {
        let name = format!("liteenc-loudness-{name}-{}", std::process::id());
        let folder = Folder(std::env::temp_dir().join(name));
        std::fs::create_dir_all(&folder.0).unwrap();
        let sample = |n: usize| {
            let time = n as f32 / RATE as f32;
            let is_silent = (1.0..2.0).contains(&time) || (3.0..4.5).contains(&time);
            if is_silent { 0.0 } else { 0.1 * (time * 1000.0 * std::f32::consts::TAU).sin() }
        };
        let samples: Vec<u8> = (0..5 * RATE).flat_map(|n| sample(n).to_le_bytes()).collect();
        std::fs::write(folder.0.join("raw"), samples).unwrap();
        folder.run(&["-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "raw", "-c:a", "pcm_f32le", "in.wav"]);
        folder
    }

    fn run(&self, args: &[&str]) -> String {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(["-y", "-nostats"])
            .args(args)
            .output()
            .expect("run liteenc");
        let message = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(run.status.success(), "{args:?}: {message}");
        message
    }

    /// What a filter says.
    fn said(&self, filter: &str) -> String {
        self.run(&["-i", "in.wav", "-af", filter, "-f", "null", "-"])
    }

    /// What it makes of the sound.
    fn made(&self, filter: &str, more: &[&str]) -> Vec<f32> {
        let args = [&["-i", "in.wav", "-af", filter][..], more, &["-c:a", "pcm_f32le", "-f", "f32le", "out"]];
        self.run(&args.concat());
        let bytes = std::fs::read(self.0.join("out")).unwrap();
        bytes.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The number behind a name.
fn number(text: &str, name: &str) -> f64 {
    let rest = text.split_once(name).unwrap_or_else(|| panic!("no {name} in {text}")).1;
    let is_part = |c: char| c.is_ascii_digit() || "-.".contains(c);
    let number: String = rest.chars().skip_while(|c| !is_part(*c)).take_while(|c| is_part(*c)).collect();
    number.parse().unwrap_or_else(|_| panic!("{name} in {text}"))
}

#[test]
fn loudness_is_said_as_scripts_expect_it() {
    let folder = Folder::new("said");
    let volume = folder.said("volumedetect");
    assert_eq!(number(&volume, "n_samples:"), 240_000.0);
    assert_eq!(number(&volume, "max_volume:"), -20.0);
    // Half of it is silent.
    assert_eq!(number(&volume, "mean_volume:"), -26.0);
    assert_eq!(volume.matches("n_samples").count(), 1, "{volume}");

    let silence = folder.said("silencedetect=n=-50dB:d=0.8");
    let lines: Vec<&str> = silence.lines().filter_map(|line| line.split_once("] ")).map(|l| l.1).collect();
    assert_eq!(lines.len(), 4, "{silence}");
    // A tone crosses zero when it starts and stops.
    assert!((number(lines[0], "silence_start:") - 1.0).abs() < 1e-3);
    assert!((number(lines[1], "silence_duration:") - 1.0).abs() < 1e-3);
    assert!((number(lines[3], "silence_end:") - 4.5).abs() < 1e-3);

    // A tone of 1 kHz is as loud as its level says, less 3 dB for the sine, and
    // where the pauses start and end it is less loud.
    let meter = folder.said("ebur128=peak=true:framelog=quiet");
    assert!((number(&meter, "    I:") + 24.1).abs() < 0.2, "{meter}");
    assert_eq!(meter.matches("Summary").count(), 1);
    assert_eq!(folder.said("ebur128").matches(" t: ").count(), 50);

    let json = folder.said("loudnorm=I=-16:TP=-1.5:print_format=json");
    assert_eq!(json.matches("normalization_type").count(), 1, "{json}");
    assert!((number(&json, "\"output_i\"") + 16.0).abs() < 1.0, "{json}");
    // What the first run says makes the second one do it exactly.
    let part = |name| number(&json, name).to_string();
    let filter = format!(
        "loudnorm=I=-20:TP=-1.5:LRA=20:measured_I={}:measured_TP={}:measured_LRA={}:\
         measured_thresh={}:print_format=summary",
        part("\"input_i\""), part("\"input_tp\""), part("\"input_lra\""), part("\"input_thresh\"")
    );
    let second = folder.said(&filter);
    assert!(second.contains("Normalization Type:   Linear"), "{second}");
    assert_eq!(number(&second, "Output Integrated:"), -20.0, "{second}");
    let quiet = folder.run(&["-v", "error", "-i", "in.wav", "-af", "volumedetect", "-f", "null", "-"]);
    assert_eq!(quiet, "");
}

#[test]
fn sound_keeps_its_length_or_gets_the_one_it_should() {
    let folder = Folder::new("length");
    for (filter, more, count) in [
        ("loudnorm", &[][..], 240_000),
        ("dynaudnorm=f=100:g=5", &[], 240_000),
        ("acompressor=threshold=-30dB:ratio=4", &[], 240_000),
        ("alimiter=limit=0.0625:level=0", &[], 240_000),
        ("volumedetect", &[], 240_000),
        ("apad=pad_dur=0.5", &[], 264_000),
        ("apad=whole_len=250000", &[], 250_000),
        ("apad", &["-t", "7"], 336_000),
        ("aecho=0.8:0.9:500:0.4", &[], 264_000),
        ("aformat=sample_rates=24000|12000:channel_layouts=stereo", &[], 240_000),
    ] {
        assert_eq!(folder.made(filter, more).len(), count, "{filter}");
    }
    // The pauses are 0.3 s long now, and a wave that stays below the level for a
    // sample or two at their ends makes no difference.
    let cut = folder.made("silenceremove=stop_periods=-1:stop_duration=0.3:stop_threshold=-50dB", &[]);
    let seconds = cut.len() as f64 / RATE as f64;
    assert!((3.0..3.2).contains(&seconds), "{seconds}");

    let limited = folder.made("alimiter=limit=0.0625:level=0", &[]);
    assert!(limited.iter().all(|sample| sample.abs() <= 0.0625));
    let echo = folder.made("aecho=1:1:1500:0.5", &[]);
    let most = |from: usize| echo[from..from + 4800].iter().fold(0.0_f32, |most, s| most.max(s.abs()));
    assert!(most(64_800) < 1e-6 && (most(76_800) - 0.05).abs() < 1e-3);
}
