//! The fonts that subtitles ask for.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::text::{installed_for, installed_or_in, Font};
use crate::Result;

/// A font, and what has to be done to its shapes as it has none of that kind.
pub(super) struct Face {
    pub font: Font,
    /// Whether it has to be made bold, and whether it has to lean.
    pub lacks: [bool; 2],
}

/// Fonts that have been read.
pub(super) struct Fonts {
    /// Where to look first.
    folder: Option<PathBuf>,
    /// Those that came with the subtitles.
    own: Vec<(Vec<String>, Vec<u8>)>,
    known: HashMap<(String, [bool; 2]), Option<Arc<Face>>>,
    /// Those for characters that a font lacks.
    others: HashMap<char, Option<Arc<Face>>>,
}

impl Fonts {
    /// There has to be one font at least, which is found now and not in the
    /// middle of a film.
    pub fn new(folder: Option<PathBuf>, files: &[Vec<u8>], first: &str) -> Result<Self> {
        let own = files.iter().filter_map(|file| Some((Font::new(file.clone()).ok()?.names(), file.clone())));
        let mut fonts = Fonts { folder, own: own.collect(), known: HashMap::new(), others: HashMap::new() };
        let kind = [false; 2];
        let face = fonts.read(first, kind)?;
        fonts.known.insert((first.into(), kind), Some(Arc::new(face)));
        Ok(fonts)
    }

    fn read(&self, name: &str, kind: [bool; 2]) -> Result<Face> {
        // An `@` is for letters that are turned to be written downwards.
        let name = name.trim_start_matches('@');
        let is_it = |names: &Vec<String>| names.iter().any(|own| own.eq_ignore_ascii_case(name));
        let mut own: Vec<Font> =
            self.own.iter().filter(|(names, _)| is_it(names)).filter_map(|(_, file)| Font::new(file.clone()).ok()).collect();
        let differs = |font: &Font| font.style().iter().zip(kind).filter(|(a, b)| **a != *b).count();
        own.sort_by_key(differs);
        let font = match own.into_iter().next() {
            Some(font) => font,
            None => {
                let kind = [(kind[0], "bold"), (kind[1], "italic")];
                let words: Vec<&str> = kind.iter().filter(|(is, _)| *is).map(|(_, word)| *word).collect();
                installed_or_in(self.folder.as_deref(), &format!("{name}:{}", words.join(" ")))?.0
            }
        };
        let has = font.style();
        Ok(Face { font, lacks: [kind[0] && !has[0], kind[1] && !has[1]] })
    }

    /// The font of a name, bold and leaning or not.
    pub fn get(&mut self, name: &str, kind: [bool; 2]) -> Option<Arc<Face>> {
        let key = (name.to_string(), kind);
        if let Some(known) = self.known.get(&key) {
            return known.clone();
        }
        let face = self.read(name, kind).ok().map(Arc::new);
        self.known.insert(key, face.clone());
        face
    }

    /// Another font for a character that the right one does not have.
    pub fn other(&mut self, letter: char) -> Option<Arc<Face>> {
        let find = || Some(Arc::new(Face { font: installed_for(letter)?, lacks: [false; 2] }));
        self.others.entry(letter).or_insert_with(find).clone()
    }
}
