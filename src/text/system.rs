//! Fonts by name, among those that are installed.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::font::{names, Table};
use super::Font;
use crate::{Error, Result};

/// What stands for a kind of letters, and what has letters of the same widths as
/// a font that not everybody has.
const OTHERS: &[(&str, &[&str])] = &[
    (
        "sans",
        &[
            "DejaVu Sans", "Noto Sans", "Liberation Sans", "Arial", "Helvetica Neue", "Helvetica",
            "Segoe UI", "Ubuntu", "Roboto", "Open Sans", "Cantarell", "Nimbus Sans",
        ],
    ),
    (
        "serif",
        &[
            "DejaVu Serif", "Noto Serif", "Liberation Serif", "Times New Roman", "Times",
            "Nimbus Roman",
        ],
    ),
    (
        "monospace",
        &[
            "DejaVu Sans Mono", "Noto Sans Mono", "Liberation Mono", "Menlo", "Consolas",
            "Courier New", "Nimbus Mono PS",
        ],
    ),
    ("arial", &["Liberation Sans", "Arimo", "Nimbus Sans", "Helvetica"]),
    ("helvetica", &["Nimbus Sans", "Liberation Sans", "Arimo", "Arial"]),
    ("times new roman", &["Liberation Serif", "Tinos", "Nimbus Roman", "Times"]),
    ("times", &["Nimbus Roman", "Liberation Serif", "Tinos", "Times New Roman"]),
    ("courier new", &["Liberation Mono", "Cousine", "Nimbus Mono PS", "Courier"]),
    ("courier", &["Nimbus Mono PS", "Liberation Mono", "Cousine", "Courier New"]),
    ("calibri", &["Carlito"]),
    ("cambria", &["Caladea"]),
    ("georgia", &["Gelasio"]),
    ("verdana", &["DejaVu Sans"]),
];

/// A font as it is asked for: `Arial`, `Arial:bold`, `Sans:style=Bold Italic`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Wish {
    family: String,
    is_bold: bool,
    is_slanted: bool,
}

impl Wish {
    fn new(text: &str) -> Self {
        let mut parts = text.split(':');
        let family = parts.next().unwrap_or("").split(',').next().unwrap_or("").trim();
        let style = parts.collect::<Vec<_>>().join(" ").to_lowercase();
        Wish {
            family: if family.is_empty() { "Sans".into() } else { family.into() },
            is_bold: ["bold", "black", "heavy"].iter().any(|word| style.contains(word)),
            is_slanted: ["italic", "oblique"].iter().any(|word| style.contains(word)),
        }
    }
}

/// What a font file says about itself.
struct Face {
    path: PathBuf,
    number: usize,
    families: Vec<String>,
    whole: Vec<String>,
    is_bold: bool,
    is_slanted: bool,
    /// How far it is from the usual weight and width.
    oddness: u32,
}

/// The installed font that fits a name best, such as `Arial`, `Sans`, `Serif:bold`
/// or `DejaVu Sans:style=Bold Oblique`, and what its family is called. If there is
/// none of that family, it is one that stands for it, or the usual one.
pub fn installed(name: &str) -> Result<(Font, String)> {
    installed_in(&folders(), name)
}

/// The first installed font that has a shape for a character.
pub fn installed_for(character: char) -> Option<Font> {
    let mut files = Vec::new();
    folders().iter().for_each(|folder| list(folder, 0, &mut files));
    let mut faces: Vec<Face> = files.iter().flat_map(|path| faces(path)).collect();
    // Light letters and those of a fixed width only if there are no others.
    let is_odd = |face: &Face| face.families.iter().any(|name| name.contains("Mono"));
    faces.sort_by_cached_key(|face| (is_odd(face), face.is_bold, face.is_slanted, face.oddness, face.path.clone()));
    let read = |face: &Face| Font::nth(std::fs::read(&face.path).ok()?, face.number).ok();
    faces.iter().filter_map(read).find(|font| font.glyph(character).0 != 0)
}

/// The same as [`installed`] with the fonts of one more folder.
pub fn installed_or_in(folder: Option<&Path>, name: &str) -> Result<(Font, String)> {
    let more = folder.map(Path::to_path_buf);
    installed_in(&more.into_iter().chain(folders()).collect::<Vec<_>>(), name)
}

/// The same for the fonts in these folders and all that are in them.
pub fn installed_in(folders: &[PathBuf], name: &str) -> Result<(Font, String)> {
    let wish = Wish::new(name);
    let mut files = Vec::new();
    folders.iter().for_each(|folder| list(folder, 0, &mut files));
    files.sort();
    let faces: Vec<Face> = files.iter().flat_map(|path| faces(path)).collect();
    let key = wish.family.to_lowercase();
    let same = |a: &str, b: &str| a.eq_ignore_ascii_case(b);
    let of_family = |family: &str| {
        let found = faces.iter().filter(|face| face.families.iter().any(|name| same(name, family)));
        found.min_by_key(|face| {
            let wrong = u32::from(face.is_bold != wish.is_bold) + u32::from(face.is_slanted != wish.is_slanted);
            (wrong, face.oddness)
        })
    };
    let others = |key: &str| {
        let key = match key {
            "sans-serif" | "sans serif" | "system-ui" => "sans",
            "mono" => "monospace",
            key => key,
        };
        let list = OTHERS.iter().find(|(name, _)| *name == key).map_or(&[][..], |(_, list)| *list);
        list.iter().find_map(|family| of_family(family))
    };
    let whole = || faces.iter().find(|face| face.whole.iter().any(|name| same(name, &wish.family)));
    let any = || faces.iter().min_by_key(|face| face.oddness);
    let found = of_family(&wish.family).or_else(whole).or_else(|| others(&key)).or_else(|| others("sans")).or_else(any);
    let Some(face) = found else {
        return Err(Error::Spec("there are no fonts on this computer; name a font file".into()));
    };
    let family = face.families.first().cloned().unwrap_or_default();
    Ok((Font::nth(std::fs::read(&face.path)?, face.number)?, family))
}

/// Where fonts are installed.
fn folders() -> Vec<PathBuf> {
    let mut folders: Vec<PathBuf> = [
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        "/run/host/fonts",
        "/system/fonts",
        "/System/Library/Fonts",
        "/Library/Fonts",
    ]
    .map(PathBuf::from)
    .to_vec();
    let mut add = |variable: &str, inside: &[&str]| {
        if let Some(home) = std::env::var_os(variable).filter(|home| !home.is_empty()) {
            folders.extend(inside.iter().map(|folder| Path::new(&home).join(folder)));
        }
    };
    add("HOME", &[".fonts", ".local/share/fonts", "Library/Fonts"]);
    add("XDG_DATA_HOME", &["fonts"]);
    add("WINDIR", &["Fonts"]);
    add("LOCALAPPDATA", &["Microsoft/Windows/Fonts"]);
    folders
}

fn list(folder: &Path, depth: u32, files: &mut Vec<PathBuf>) {
    // A folder can be a link to one that it is in.
    if depth > 6 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        let kind = path.extension().and_then(|kind| kind.to_str()).map(str::to_lowercase);
        if path.is_dir() {
            list(&path, depth + 1, files);
        } else if matches!(kind.as_deref(), Some("ttf" | "otf" | "ttc" | "otc")) {
            files.push(path);
        }
    }
}

/// The fonts of a file. Only what tells their names is read.
fn faces(path: &Path) -> Vec<Face> {
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let mut read = |at: u64, size: usize| -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        file.seek(SeekFrom::Start(at)).ok()?;
        file.by_ref().take(size as u64).read_to_end(&mut bytes).ok()?;
        (!bytes.is_empty()).then_some(bytes)
    };
    let Some(head) = read(0, 4 * 1024) else {
        return Vec::new();
    };
    let starts: Vec<u32> = match head.starts_with(b"ttcf") {
        true => {
            let count = Table(&head).u32(8).unwrap_or(0).min(500);
            (0..count as usize).filter_map(|n| Table(&head).u32(12 + 4 * n)).collect()
        }
        false => vec![0],
    };
    let mut face = |number: usize, start: u32| {
        let list = read(start.into(), 12 + 16 * 64)?;
        let list = Table(&list);
        let mut table = |wanted: &[u8; 4], most: usize| {
            let at = (0..usize::from(list.u16(4)?)).map(|n| 12 + 16 * n);
            let at = at.into_iter().find(|at| list.0.get(*at..at + 4) == Some(wanted))?;
            read(list.u32(at + 8)?.into(), (list.u32(at + 12)? as usize).min(most))
        };
        let (families, whole) = names(Table(&table(b"name", 1 << 20)?));
        let style = table(b"OS/2", 96).unwrap_or_default();
        let style = Table(&style);
        let (weight, width) = (style.u16(4).unwrap_or(400), style.u16(6).unwrap_or(5));
        let bits = style.u16(62).unwrap_or(0);
        let is_bold = weight >= 600;
        let usual = if is_bold { 700 } else { 400 };
        Some(Face {
            path: path.to_path_buf(),
            number,
            families,
            whole,
            is_bold,
            is_slanted: bits & 0x201 != 0,
            oddness: u32::from(weight.abs_diff(usual)) + 1000 * u32::from(width.abs_diff(5)),
        })
    };
    starts.iter().enumerate().filter_map(|(number, start)| face(number, *start)).collect()
}
