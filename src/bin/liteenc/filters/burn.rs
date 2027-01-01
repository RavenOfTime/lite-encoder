//! `subtitles` and `ass`: words that become part of the picture.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;

use lite_encoder::demux::Source;
use lite_encoder::filter::{Burner, Script};
use lite_encoder::probe::Container;
use lite_encoder::subtitle::{Format, SubtitleTrack};

use super::more::{alone, Entry, More, Want};
use super::stage::{Layer, Link};
use super::{named_size, Options};
use crate::args::InputArgs;
use crate::run::{input_container, open_demuxer, read_input};

const SIZE: super::Names = &["original_size"];

pub const FILTERS: &[Entry] = &[
    Entry {
        name: "subtitles",
        options: &[
            &["filename", "f"],
            SIZE,
            &["fontsdir"],
            &["alpha"],
            &["charenc"],
            &["stream_index", "si"],
            &["force_style"],
            &["wrap_unicode"],
        ],
        has_enable: true,
        new: |options| burn(options, false),
    },
    Entry {
        name: "ass",
        options: &[&["filename", "f"], SIZE, &["fontsdir"], &["alpha"], &["shaping"]],
        has_enable: true,
        new: |options| burn(options, true),
    },
];

/// The file, the number of the track and the name of the letters' encoding.
type Key = (PathBuf, Option<usize>, Option<String>);

/// The subtitles that an option names. A command line is read more than once,
/// and those in a long film take a while.
fn track(key: &Key, is_ass: bool) -> Result<Arc<SubtitleTrack>, String> {
    thread_local! {
        static KNOWN: RefCell<Vec<(Key, Arc<SubtitleTrack>)>> = const { RefCell::new(Vec::new()) };
    }
    let known = KNOWN.with_borrow(|known| known.iter().find(|(own, _)| own == key).map(|(_, track)| track.clone()));
    if let Some(track) = known {
        return Ok(track);
    }
    let (path, number, letters) = key;
    let track = Arc::new(read(path, *number, letters.as_deref(), is_ass)?);
    KNOWN.with_borrow_mut(|known| known.push((key.clone(), track.clone())));
    Ok(track)
}

fn read(path: &Path, number: Option<usize>, letters: Option<&str>, is_ass: bool) -> Result<SubtitleTrack, String> {
    let name = path.display();
    let args = InputArgs { path: path.to_path_buf(), ..InputArgs::default() };
    let mut source = read_input(&args).map_err(|e| e.message)?;
    if let Some(letters) = letters {
        let file = source.read_all().map_err(|e| format!("{name}: {e}"))?;
        source = Source::from(Bytes::from(decoded(&file, letters)?));
    }
    // A script needs no other sign than the filter's name.
    let container = match is_ass {
        true => {
            let start = source.read_up_to(0, 4096).map_err(|e| format!("{name}: {e}"))?;
            Format::sniff(&start).filter(|format| *format == Format::Ass).map(|_| Container::Ass)
        }
        false => None,
    };
    let container = input_container(&source, path, container).map_err(|e| e.message)?;
    if is_ass && container != Container::Ass {
        return Err(format!("{name} is no script in the format ass; `subtitles` reads others as well"));
    }
    let mut demuxer = open_demuxer(container, &args, &source, (25, 1)).map_err(|e| format!("{name}: {}", e.message))?;
    let tracks = demuxer.subtitle_tracks();
    if tracks.is_empty() {
        return Err(format!("{name} has no subtitles in it"));
    }
    let track = match number {
        Some(number) => tracks.get(number).ok_or_else(|| {
            format!("{name} has {} tracks of subtitles, and none with the number {number}", tracks.len())
        })?,
        None => tracks.iter().find(|track| track.format.is_text()).unwrap_or(&tracks[0]),
    };
    if !track.format.is_text() {
        let kind = track.format.name();
        return Err(format!("the subtitles in {name} are pictures ({kind}); `overlay` puts them on others"));
    }
    let id = track.id;
    demuxer.read_subtitles(id).map_err(|e| format!("{name}: {e}"))
}

/// The bytes of a text in UTF-8.
fn decoded(file: &[u8], letters: &str) -> Result<Vec<u8>, String> {
    let name: String = letters.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_ascii_lowercase();
    match &name[..] {
        "utf8" => match std::str::from_utf8(file) {
            Ok(_) => Ok(file.to_vec()),
            Err(error) => Err(format!("charenc: this is no text in UTF-8, going by the byte at {}", error.valid_up_to())),
        },
        "latin1" | "iso88591" | "l1" => Ok(file.iter().map(|byte| char::from(*byte)).collect::<String>().into_bytes()),
        // What is no UTF-8 is read as that.
        "cp1252" | "windows1252" | "cp1250" if name.ends_with("1252") => Ok(file.to_vec()),
        _ => Err(format!("charenc: `{letters}` is not known; there are UTF-8, Latin-1 and CP1252")),
    }
}

fn burn(options: &Options, is_ass: bool) -> Result<More, String> {
    let name = if is_ass { "ass" } else { "subtitles" };
    let path = options.get("filename").ok_or_else(|| options.wrong("filename", "say which file has them"))?;
    let number = options.number("stream_index", -1.0, -1.0, 1e6)?;
    let letters = options.get("charenc").filter(|letters| !letters.is_empty());
    let key = (PathBuf::from(path), usize::try_from(number as i64).ok(), letters.map(str::to_string));
    let track = track(&key, is_ass).map_err(|e| format!("`{name}`: {e}"))?;
    let mut script = Script::new(&track).map_err(|e| format!("`{name}`: {path}: {e}"))?;
    if let Some(style) = options.get("force_style") {
        script.force(style).map_err(|field| {
            options.wrong("force_style", &format!("`{field}` is not a field of a style, such as FontSize=30"))
        })?;
    }
    let whole = match options.get("original_size") {
        Some(size) => Some(named_size(size).ok_or_else(|| {
            options.wrong("original_size", &format!("`{size}` is not a size like 1280x720"))
        })?),
        None => None,
    };
    // Only `ass` asks for the exact way by itself.
    let ways = [("auto", is_ass), ("simple", false), ("complex", true), ("-1", is_ass), ("0", false), ("1", true)];
    script.is_rounded = options.choice("shaping", is_ass, &ways)?;
    options.choice("wrap_unicode", 0, &[("auto", 0), ("true", 0), ("1", 0), ("-1", 0)])?;
    let folder = options.get("fontsdir").map(PathBuf::from);
    let has_alpha = options.flag("alpha", false)?;
    Ok(More::new(Want::Yuv, move |link: Link, _| {
        let kind = link.kind;
        let mut burner = Burner::new(script.clone(), link.shape.size, whole, folder.clone()).map_err(|e| e.to_string())?;
        let work = move |layer: &mut Layer, moment: super::Moment| {
            let time = (moment.time * 1000.0 + 1e-6).floor() as i64;
            let alpha = layer.alpha.as_mut().filter(|_| has_alpha);
            burner.run(&mut layer.picture, alpha, time, (kind.matrix, kind.range))
        };
        Ok((alone(false, work), link))
    }))
}
