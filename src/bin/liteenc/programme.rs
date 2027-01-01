//! Options of MPEG programme streams.

use std::path::Path;
use std::time::Duration;

use lite_encoder::media::{Codec, Track};
use lite_encoder::mux::ps::{PsKind, PsOptions, Shortfall};

use crate::say::caution;

/// What the command line says about a `.mpg` or `.vob` output, or one for a disc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProgrammeArgs {
    /// `-f mpeg`, `vob`, `dvd`, `svcd` or `vcd`.
    pub kind: Option<PsKind>,
    /// `-f mpeg1video`.
    is_bare_mpeg1: bool,
    /// `-muxrate`, in bits per second.
    pub mux_rate: Option<u32>,
    /// `-preload`.
    pub preload: Option<Duration>,
    /// `-packetsize`.
    pub pack_size: Option<u32>,
}

impl ProgrammeArgs {
    /// Take the name behind `-f`.
    pub fn set_format(&mut self, name: &str) {
        self.kind = PsKind::from_name(&name.to_ascii_lowercase());
        self.is_bare_mpeg1 = name.eq_ignore_ascii_case("mpeg1video");
    }

    /// Whether pictures for `output` become MPEG-1 when nothing else is said, and
    /// not MPEG-2.
    pub fn is_mpeg1(&self, output: &Path) -> bool {
        let ending = output.extension().and_then(|ending| ending.to_str()).unwrap_or_default();
        match self.kind {
            Some(kind) => matches!(kind, PsKind::Mpeg1 | PsKind::Vcd),
            None if self.is_bare_mpeg1 => true,
            None => ["mpg", "mpeg", "m1v"].iter().any(|name| ending.eq_ignore_ascii_case(name)),
        }
    }

    /// How `output` is written.
    pub fn options(&self, output: &Path, tracks: &[Track]) -> PsOptions {
        let ending = output.extension().and_then(|ending| ending.to_str()).unwrap_or_default();
        // The older kind has no place for anything newer than itself.
        let is_old = |track: &Track| {
            matches!(track.codec, Codec::Mpeg1Video | Codec::Mp2 | Codec::Mp3)
        };
        let kind = self.kind.unwrap_or_else(|| match PsKind::from_name(&ending.to_ascii_lowercase()) {
            Some(kind) if kind != PsKind::Mpeg1 => kind,
            _ if tracks.iter().all(is_old) => PsKind::Mpeg1,
            _ => PsKind::Vob,
        });
        let usual = PsOptions::new(kind);
        PsOptions {
            mux_rate: self.mux_rate,
            preload: self.preload,
            pack_size: self.pack_size.map_or(usual.pack_size, |size| size as usize),
            ..usual
        }
    }
}

/// Say so if a file is not what players count on.
pub fn warn(shortfall: Shortfall) {
    let Shortfall { late, oversized } = shortfall;
    if late > 0 {
        caution!(
            "{late} pictures and frames of sound come later than they are due: the pictures need \
             more than `-muxrate` leaves for them; see -maxrate and -bufsize"
        );
    }
    if oversized > 0 {
        caution!(
            "{oversized} pictures are larger than the buffer of a player that reads the file at \
             its own rate; -maxrate and -bufsize keep them smaller"
        );
    }
}

/// `line` with what `-target` stands for in its place. `None` if there is none.
pub fn without_targets(line: &[String]) -> Result<Option<Vec<String>>, String> {
    if !line.iter().any(|word| word == "-target") {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(line.len() + 32);
    let mut words = line.iter();
    while let Some(word) = words.next() {
        if word != "-target" {
            out.push(word.clone());
            continue;
        }
        let name = words.next().ok_or("`-target` needs a value")?;
        out.extend(target(name)?.split(' ').map(str::to_owned));
    }
    Ok(Some(out))
}

/// The options for a kind of disc, which are those of ffmpeg. What follows them on
/// the command line changes them.
fn target(name: &str) -> Result<String, String> {
    let (norm, disc) = name.split_once('-').unwrap_or(("", name));
    let is_pal = norm == "pal";
    let rate = match norm {
        "pal" => "25",
        "ntsc" => "30000/1001",
        "film" => "24000/1001",
        "" => {
            return Err(format!(
                "`-target {name}` leaves open for which televisions: pal-{disc}, ntsc-{disc}, or \
                 film-{disc} for 24 pictures a second"
            ));
        }
        _ => return Err(format!("there is no `-target {name}`")),
    };
    let group = if is_pal { 15 } else { 18 };
    let rest = match disc {
        "vcd" => format!(
            "-f vcd -c:v mpeg1video -c:a mp2 -s 352x{} -b:v 1150000 -maxrate 1150000 -minrate \
             1150000 -bufsize 327680 -b:a 224000 -ar 44100 -ac 2 -packetsize 2324 -muxrate \
             1411200 -preload 440000",
            if is_pal { 288 } else { 240 }
        ),
        "svcd" => format!(
            "-f svcd -c:v mpeg2video -c:a mp2 -s 480x{} -b:v 2040000 -maxrate 2516000 -bufsize \
             1835008 -b:a 224000 -ar 44100 -packetsize 2324 -muxrate 2822400",
            if is_pal { 576 } else { 480 }
        ),
        "dvd" => format!(
            "-f dvd -c:v mpeg2video -c:a ac3 -s 720x{} -b:v 6000000 -maxrate 9000000 -bufsize \
             1835008 -b:a 448000 -ar 48000 -packetsize 2048 -muxrate 10080000",
            if is_pal { 576 } else { 480 }
        ),
        "dv" | "dv50" => {
            return Err(format!("`-target {name}` is for DV, which this build has no encoder for"));
        }
        _ => return Err(format!("there is no `-target {name}`")),
    };
    Ok(format!("{rest} -r {rate} -g {group}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn a_target_stands_for_the_options_of_a_disc() {
        for (norm, rate, group, heights) in [
            ("pal", "25", "15", ["288", "576", "576"]),
            ("ntsc", "30000/1001", "18", ["240", "480", "480"]),
            ("film", "24000/1001", "18", ["240", "480", "480"]),
        ] {
            for ((disc, width), height) in [("vcd", 352), ("svcd", 480), ("dvd", 720)].iter().zip(heights) {
                let line = words(&format!("-i a.mp4 -target {norm}-{disc} -b:v 3M out.mpg"));
                let line = without_targets(&line).unwrap().unwrap();
                let value = |name: &str| {
                    let at = line.iter().position(|word| word == name).unwrap();
                    line[at + 1].clone()
                };
                assert_eq!(value("-f"), *disc);
                assert_eq!(value("-s"), format!("{width}x{height}"));
                assert_eq!((value("-r"), value("-g")), (rate.into(), group.into()));
                // What is named after it stands behind it, and counts.
                assert_eq!(line[..2], words("-i a.mp4"));
                assert_eq!(line[line.len() - 3..], words("-b:v 3M out.mpg"));
            }
        }
        assert_eq!(without_targets(&words("-i a.mp4 out.mpg")), Ok(None));
    }

    #[test]
    fn a_target_that_is_not_there_is_named() {
        let refuse = |line: &str| without_targets(&words(line)).unwrap_err();
        assert!(refuse("-i a.mp4 -target dvd out.mpg").contains("pal-dvd, ntsc-dvd"));
        assert!(refuse("-i a.mp4 -target pal-dv out.dv").contains("DV"));
        assert!(refuse("-i a.mp4 -target pal-tape out.mpg").contains("pal-tape"));
        assert!(refuse("-i a.mp4 -target").contains("needs a value"));
    }

    #[test]
    fn the_kind_of_file_goes_with_its_name_and_its_tracks() {
        let track = |codec| Track {
            id: lite_encoder::media::TrackId(0),
            codec,
            kind: lite_encoder::media::TrackKind::Audio { sample_rate: 48_000, channels: 2 },
            extra_data: Vec::new(),
        };
        let kind = |args: &ProgrammeArgs, name: &str, codec| args.options(Path::new(name), &[track(codec)]).kind;
        let usual = ProgrammeArgs::default();
        assert_eq!(kind(&usual, "a.mpg", Codec::Mp2), PsKind::Mpeg1);
        assert_eq!(kind(&usual, "a.MPG", Codec::Ac3), PsKind::Vob);
        assert_eq!(kind(&usual, "a.vob", Codec::Mp2), PsKind::Vob);
        let mut named = usual;
        named.set_format("dvd");
        assert_eq!(kind(&named, "a.mpg", Codec::Mp2), PsKind::Dvd);
        assert!(!named.is_mpeg1(Path::new("a.mpg")) && usual.is_mpeg1(Path::new("a.mpg")));
        assert!(!usual.is_mpeg1(Path::new("a.vob")));
    }
}
