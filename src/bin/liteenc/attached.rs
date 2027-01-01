//! Files that go along in a Matroska file, such as the fonts of its subtitles:
//! `-attach` and `-map 0:t` put them in, and `-dump_attachment` takes them out.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use lite_encoder::media::Attachment;

use crate::args::{InputArgs, TranscodeArgs};
use crate::inputs::Inputs;
use crate::maps;
use crate::run::{cannot_read, cannot_write, is_same_file, Failure};
use crate::say::note;

/// `-dump_attachment:t:0 FILE`, of an input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dump {
    /// Which of them, or `None` for all.
    number: Option<usize>,
    /// Empty for the name that it has in the input.
    path: PathBuf,
}

/// Whether [`Dump::new`] is for this option.
pub fn is_dump(arg: &str) -> bool {
    arg.split(':').next() == Some("-dump_attachment")
}

impl Dump {
    pub fn new(arg: &str, path: &str) -> Result<Self, String> {
        let mut fields = arg.split(':').skip(1);
        let kind = fields.next().unwrap_or("t");
        let number = fields.next().map(str::parse).transpose();
        match (kind, number, fields.next()) {
            ("t", Ok(number), None) => Ok(Dump { number, path: path.into() }),
            _ => Err(format!("`{arg}` is not like -dump_attachment:t or -dump_attachment:t:0")),
        }
    }
}

/// Write what the `-dump_attachment` of each input ask for.
pub fn dump(inputs: &Inputs, args: &TranscodeArgs) -> Result<(), Failure> {
    for (number, input) in args.inputs.iter().enumerate() {
        let files = inputs.about(number).map_or(&[][..], |about| &about.attachments);
        for dump in &input.dumps {
            let chosen: Vec<&Attachment> = match dump.number {
                Some(number) => files.get(number).into_iter().collect(),
                None => files.iter().collect(),
            };
            if chosen.is_empty() {
                let which = dump.number.map_or(String::new(), |number| format!(" with the number {number}"));
                let name = input.path.display();
                return Err(Failure::usage(format!("'{name}' has no attached file{which}")));
            }
            for file in chosen {
                write(file, dump, input, args)?;
            }
        }
    }
    Ok(())
}

fn write(file: &Attachment, dump: &Dump, input: &InputArgs, args: &TranscodeArgs) -> Result<(), Failure> {
    let path = if dump.path.as_os_str().is_empty() {
        own_name(&file.name).ok_or_else(|| {
            Failure::usage(format!("an attached file has no name to go by: {:?}", file.name))
        })?
    } else {
        dump.path.clone()
    };
    if is_same_file(&input.path, &path) {
        return Err(Failure::usage("input and output are the same file"));
    }
    if !args.overwrite && path.is_file() {
        return Err(Failure::output_exists(&path));
    }
    let written = File::create(&path).and_then(|mut out| out.write_all(&file.data));
    written.map_err(|error| cannot_write(&path, &error))?;
    note!("Attached file, to '{}': {} bytes", path.display(), file.data.len());
    Ok(())
}

/// The last part of a name out of a file: whoever made that must not choose the
/// folder. Windows has two signs between folders, and one behind a drive.
fn own_name(name: &str) -> Option<PathBuf> {
    let last = name.rsplit(['/', '\\', ':']).next().unwrap_or(name).trim();
    let is_name = !last.is_empty() && last != "." && last != ".." && !last.contains(char::is_control);
    is_name.then(|| last.into())
}

/// What `-map` takes over from the inputs, and behind it what `-attach` names.
pub fn collect(inputs: &Inputs, args: &TranscodeArgs, own: &[PathBuf]) -> Result<Vec<Attachment>, Failure> {
    let mut files = Vec::new();
    for number in 0..args.inputs.len() {
        let there = inputs.about(number).map_or(&[][..], |about| &about.attachments);
        let chosen = maps::attached(&args.maps, number, there.len())?;
        files.extend(chosen.into_iter().map(|place| there[place].clone()));
    }
    for path in own {
        let data = std::fs::read(path).map_err(|error| cannot_read(path, &error))?;
        let name = path.file_name().map(|name| name.to_string_lossy().into_owned());
        files.push(Attachment {
            name: name.unwrap_or_default(),
            mime: media_type(path).to_string(),
            description: String::new(),
            data: data.into(),
        });
    }
    Ok(files)
}

/// `-metadata:s:t:0`, as far as an attached file has a place for it.
pub fn change(file: &mut Attachment, name: &str, value: &str) {
    match name.to_ascii_lowercase().as_str() {
        "mimetype" => file.mime = value.to_string(),
        "filename" => file.name = value.to_string(),
        "title" => file.description = value.to_string(),
        _ => {}
    }
}

/// By its name, as nobody else says it. Players look for these types to find the
/// fonts.
fn media_type(path: &Path) -> &'static str {
    let ending = path.extension().map(|ending| ending.to_string_lossy().to_ascii_lowercase());
    match ending.as_deref().unwrap_or_default() {
        "ttf" | "ttc" => "application/x-truetype-font",
        "otf" => "application/vnd.ms-opentype",
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "txt" | "nfo" => "text/plain",
        "pdf" => "application/pdf",
        "srt" => "application/x-subrip",
        _ => "application/octet-stream",
    }
}

/// Why a file in this format can't be written, if somebody asked for one in it.
pub fn no_place(container: impl std::fmt::Display) -> Failure {
    Failure::unsupported(format!("`-attach`: {container} files have no place for other files; .mkv ones do"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_from_a_file_never_leaves_the_folder() {
        let name = |name| own_name(name).map(|path| path.to_string_lossy().into_owned());
        assert_eq!(name("font.ttf").as_deref(), Some("font.ttf"));
        assert_eq!(name("../../etc/x.conf").as_deref(), Some("x.conf"));
        assert_eq!(name(r"C:\Windows\a.dll").as_deref(), Some("a.dll"));
        assert_eq!(name("C:a.ttf").as_deref(), Some("a.ttf"));
        for bad in ["", "..", "a/..", "/", "a\nb", "\0", "a/ "] {
            assert_eq!(name(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_dump_goes_by_number_or_takes_all() {
        let dump = |arg| Dump::new(arg, "x").map(|dump| dump.number);
        assert_eq!(dump("-dump_attachment:t"), Ok(None));
        assert_eq!(dump("-dump_attachment:t:2"), Ok(Some(2)));
        assert!(dump("-dump_attachment:v:0").is_err() && dump("-dump_attachment:t:x").is_err());
    }
}
