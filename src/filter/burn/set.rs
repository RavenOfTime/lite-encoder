//! Where the letters of an event go: words, lines, and the block of all lines.

use std::sync::{Arc, Mutex};

use super::fonts::{Face, Fonts};
use super::render::LEAN;
use super::script::{Content, Look, Set, Shape, Sung, Wrap};
use crate::text::{GlyphId, Outline, Place};

/// What the numbers of a script are multiplied by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Scale {
    /// Places.
    pub place: [f64; 2],
    /// Letters, which keep their shape.
    pub letter: [f64; 2],
    /// Edges and shadows, across and down.
    pub edge: [f64; 2],
    /// Whether each letter goes on by a whole number of 256ths of the size.
    pub is_rounded: bool,
}

/// A shape of a font.
pub(super) struct Letter {
    pub face: Arc<Face>,
    pub glyph: GlyphId,
    /// Counted from the start of the chunk.
    pub x: f64,
    /// Samples for each unit of the font, across and down.
    pub units: [f64; 2],
}

/// Something that no line ends within: a word, a space or a drawing.
pub(super) struct Chunk {
    /// Its number among those of the event.
    pub look: usize,
    pub sung: Option<Sung>,
    pub letters: Vec<Letter>,
    pub shape: Option<Shape>,
    pub width: f64,
    /// How far it goes up and down from what the letters stand on.
    pub reach: [f64; 2],
    /// Samples for each unit of the shape, across and down.
    pub units: [f64; 2],
    /// Where it starts, counted from the left of the block.
    pub x: f64,
    is_space: bool,
    /// Whether a line can start with it.
    is_loose: bool,
}

pub(super) struct Line {
    pub chunks: Vec<Chunk>,
    pub width: f64,
    pub reach: [f64; 2],
    /// Where the letters stand, counted from the top of the block.
    pub y: f64,
    /// Whether the text asks for an end here.
    is_hard: bool,
}

pub(super) struct Block {
    pub lines: Vec<Line>,
    pub size: [f64; 2],
}

/// Whether a line can end next to a character without a space, as in Chinese and
/// Japanese.
fn is_ideograph(letter: char) -> bool {
    matches!(u32::from(letter), 0x2e80..=0x9fff | 0xac00..=0xd7a3 | 0xf900..=0xfaff | 0xff00..=0xffef | 0x20000..=0x3ffff)
}

/// Whether no line should start with it.
fn stays_behind(letter: char) -> bool {
    "、。，．！？：；）」』】〕》〉・ー々ぁぃぅぇぉっゃゅょァィゥェォッャュョ”’%".contains(letter)
}

/// What changes the text around it and is not seen itself.
fn is_silent(letter: char) -> bool {
    letter.is_control()
        || matches!(u32::from(letter), 0xad | 0x200b..=0x200f | 0x202a..=0x202e | 0x2060..=0x206f | 0xfe00..=0xfe0f | 0xfeff)
}

impl Block {
    /// The text of an event in lines that are not longer than `room`.
    pub fn new(set: &Set, fonts: &Mutex<Fonts>, scale: &Scale, has_kerning: bool, room: f64) -> Self {
        let mut lines = vec![Line::new()];
        // The last one is for a line without anything in it.
        let mut empty = [0.0; 2];
        for part in &set.parts {
            let look = &set.looks[part.look];
            let setter = Setter { look, number: part.look, sung: part.sung, scale, fonts, has_kerning };
            match &part.content {
                Content::LineEnd => {
                    empty = setter.reach();
                    if let Some(line) = lines.last_mut() {
                        line.end(true, empty);
                    }
                    lines.push(Line::new());
                }
                Content::Words(words) => {
                    if let Some(line) = lines.last_mut() {
                        setter.words(words, &mut line.chunks);
                    }
                    empty = setter.reach();
                }
                Content::Shape(shape) => {
                    if let Some(line) = lines.last_mut() {
                        line.chunks.extend(setter.shape(shape));
                    }
                }
            }
        }
        if let Some(line) = lines.last_mut() {
            line.end(true, empty);
        }
        for line in &mut lines {
            line.make_room(&set.looks);
        }
        if set.wrap != Wrap::Never && lines.iter().any(|line| line.width > room) {
            lines = lines.into_iter().flat_map(|line| line.wrapped(room, set.wrap)).collect();
        }
        let mut size = [0.0_f64; 2];
        for line in &mut lines {
            line.y = size[1] + line.reach[0];
            size[1] += line.reach[0] + line.reach[1];
            size[0] = size[0].max(line.width);
        }
        let column = f64::from((set.place - 1) % 3) / 2.0;
        for line in &mut lines {
            let mut x = (size[0] - line.width) * column;
            for chunk in &mut line.chunks {
                chunk.x = x;
                x += chunk.width;
            }
        }
        Block { lines, size }
    }
}

impl Line {
    fn new() -> Self {
        Line { chunks: Vec::new(), width: 0.0, reach: [0.0; 2], y: 0.0, is_hard: false }
    }

    /// Nothing more comes. Spaces at both ends don't count, and a line with
    /// nothing else is half as high as `empty`.
    fn end(&mut self, is_hard: bool, empty: [f64; 2]) {
        self.is_hard = is_hard;
        let start = self.chunks.iter().take_while(|chunk| chunk.is_space).count();
        self.chunks.drain(..start);
        while self.chunks.last().is_some_and(|chunk| chunk.is_space) {
            self.chunks.pop();
        }
        self.width = self.chunks.iter().map(|chunk| chunk.width).sum();
        self.reach = match self.chunks.is_empty() {
            true => empty.map(|reach| reach / 2.0),
            false => [0, 1].map(|n| self.chunks.iter().map(|chunk| chunk.reach[n]).fold(0.0, f64::max)),
        };
    }

    /// Upright letters start where the last slanted one before them really ends.
    fn make_room(&mut self, looks: &[Look]) {
        let slants = |chunk: &Chunk| looks[chunk.look].is_slanted;
        for n in 1..self.chunks.len() {
            if slants(&self.chunks[n]) || !slants(&self.chunks[n - 1]) {
                continue;
            }
            let run = self.chunks[..n].iter().rev().take_while(|chunk| slants(chunk));
            let last = run.filter(|chunk| !chunk.is_space).find_map(|chunk| chunk.letters.last());
            let more = last.map_or(0.0, |letter| {
                let units = letter.units;
                let lean = if letter.face.lacks[1] { LEAN * units[0] } else { 0.0 };
                let place = Place([units[0] as f32, 0.0, lean as f32, units[1] as f32, 0.0, 0.0]);
                let mut outline = Outline::default();
                outline.extend(&letter.face.font.outline(letter.glyph), &place);
                let advance = f64::from(letter.face.font.advance(letter.glyph)) * units[0];
                outline.reach().map_or(0.0, |[_, _, right, _]| f64::from(right) - advance)
            });
            self.chunks[n - 1].width += more.max(0.0);
            self.width += more.max(0.0);
        }
    }

    /// The same words in lines that are not longer than `room`, if they can be.
    fn wrapped(self, room: f64, wrap: Wrap) -> Vec<Line> {
        if self.width <= room {
            return vec![self];
        }
        let Line { chunks, is_hard, .. } = self;
        let widths: Vec<f64> = chunks.iter().map(|chunk| chunk.width).collect();
        let spaces: Vec<bool> = chunks.iter().map(|chunk| chunk.is_space).collect();
        // How long a line is with these chunks.
        let length = |from: usize, to: usize| {
            let first = (from..to).find(|&n| !spaces[n]).unwrap_or(to);
            let last = (first..to).rfind(|&n| !spaces[n]).map_or(first, |n| n + 1);
            widths[first..last].iter().sum::<f64>()
        };
        // Where a line can start.
        let starts: Vec<usize> = (1..chunks.len()).filter(|&n| chunks[n].is_loose && !spaces[n]).collect();
        let mut breaks = vec![0];
        for (n, &start) in starts.iter().enumerate() {
            let next = starts.get(n + 1).copied().unwrap_or(chunks.len());
            if length(breaks[breaks.len() - 1], next) > room && breaks[breaks.len() - 1] < start {
                breaks.push(start);
            }
        }
        breaks.push(chunks.len());
        // Words go to the next line as long as both become more equal.
        let mut goes_on = wrap != Wrap::Late;
        let mut rounds = 0;
        while goes_on && rounds < 64 {
            (goes_on, rounds) = (false, rounds + 1);
            for n in 1..breaks.len() - 1 {
                let (from, at, to) = (breaks[n - 1], breaks[n], breaks[n + 1]);
                let Some(&before) = starts.iter().rfind(|start| **start < at && **start > from) else {
                    continue;
                };
                let (upper, lower) = (length(from, at), length(at, to));
                let (shorter, longer) = (length(from, before), length(before, to));
                let is_better = (shorter - longer).abs() < (upper - lower).abs() && longer <= room;
                if is_better {
                    breaks[n] = before;
                    goes_on = true;
                }
            }
        }
        let count = breaks.len() - 1;
        let mut lines: Vec<Line> = (0..count).map(|_| Line::new()).collect();
        for (n, chunk) in chunks.into_iter().enumerate() {
            let line = breaks.iter().rposition(|start| *start <= n).unwrap_or(0).min(count - 1);
            lines[line].chunks.push(chunk);
        }
        for (n, line) in lines.iter_mut().enumerate() {
            line.end(is_hard && n + 1 == count, [0.0; 2]);
        }
        lines
    }
}

/// Turns text of one look into chunks.
struct Setter<'a> {
    look: &'a Look,
    number: usize,
    sung: Option<Sung>,
    scale: &'a Scale,
    fonts: &'a Mutex<Fonts>,
    has_kerning: bool,
}

impl Setter<'_> {
    fn face(&self) -> Option<Arc<Face>> {
        let mut fonts = self.fonts.lock().ok()?;
        fonts.get(&self.look.font, [self.look.is_bold, self.look.is_slanted])
    }

    fn other(&self, letter: char) -> Option<Arc<Face>> {
        self.fonts.lock().ok()?.other(letter)
    }

    /// Samples for a unit of a font: its lines are as high as the size says.
    fn units(&self, face: &Face) -> [f64; 2] {
        let [above, below] = face.font.cell().map(f64::from);
        let size = self.look.size / (above + below).max(1.0);
        [0, 1].map(|n| size * self.look.scale[n] * self.scale.letter[n])
    }

    /// How far a line with nothing but this look goes up and down.
    fn reach(&self) -> [f64; 2] {
        let Some(face) = self.face() else {
            return [0.0; 2];
        };
        let units = self.units(&face)[1];
        face.font.cell().map(|reach| f64::from(reach) * units)
    }

    fn chunk(&self) -> Chunk {
        Chunk {
            look: self.number,
            sung: self.sung,
            letters: Vec::new(),
            shape: None,
            width: 0.0,
            reach: self.reach(),
            units: [1.0; 2],
            x: 0.0,
            is_space: false,
            is_loose: false,
        }
    }

    fn shape(&self, shape: &Shape) -> Option<Chunk> {
        let [left, top, right, bottom] = shape.bounds()?;
        // Unlike letters, a drawing becomes as wide as the picture.
        let units = [0, 1].map(|n| self.look.scale[n] * self.scale.place[n]);
        let width = (right - left) * units[0];
        let sinks = self.look.sinks * units[1];
        let reach = [(bottom - top) * units[1] - sinks, sinks];
        Some(Chunk { shape: Some(shape.clone()), width, reach, units, ..self.chunk() })
    }

    fn words(&self, words: &str, chunks: &mut Vec<Chunk>) {
        let Some(face) = self.face() else {
            return;
        };
        let mut word = String::new();
        // Whether a line can end in front of what is in `word`.
        let mut is_loose = chunks.last().is_some_and(|chunk| chunk.is_space);
        let mut last = ' ';
        for letter in words.chars().filter(|letter| *letter == '\t' || !is_silent(*letter)) {
            let is_space = matches!(letter, ' ' | '\t');
            let is_edge = is_ideograph(letter) || is_ideograph(last);
            let can_break = is_edge && !stays_behind(letter) && !"（「『【〔《〈".contains(last);
            if is_space || can_break {
                chunks.extend(self.word(&face, &word, is_loose));
                word.clear();
                is_loose = true;
            }
            if is_space {
                chunks.extend(self.word(&face, " ", true).map(|chunk| Chunk { is_space: true, ..chunk }));
            } else {
                word.push(letter);
            }
            last = letter;
        }
        chunks.extend(self.word(&face, &word, is_loose));
    }

    fn word(&self, face: &Arc<Face>, word: &str, is_loose: bool) -> Option<Chunk> {
        let mut chunk = Chunk { is_loose, ..self.chunk() };
        let spacing = self.look.spacing * self.look.scale[0] * self.scale.place[0];
        let mut rest = word.chars().peekable();
        while let Some(&first) = rest.peek() {
            // As many letters as are from the same font.
            let has = |face: &Face, letter| face.font.glyph(letter).0 != 0;
            let is_own = has(face, first);
            let face = if is_own { Arc::clone(face) } else { self.other(first).unwrap_or_else(|| Arc::clone(face)) };
            let mut glyphs = Vec::new();
            while let Some(letter) = rest.next_if(|&letter| letter == first || has(&face, letter) && is_own) {
                glyphs.push(face.font.glyph(letter));
            }
            if spacing == 0.0 {
                face.font.join(&mut glyphs);
            }
            let units = self.units(&face);
            // How far this many units of the font go.
            let across = |number: f32| {
                let number = f64::from(number);
                let [above, below] = face.font.cell().map(f64::from);
                let step = (above + below).max(1.0) / 256.0;
                let number = if self.scale.is_rounded { (number / step).round() * step } else { number };
                number * units[0]
            };
            for (n, &glyph) in glyphs.iter().enumerate() {
                if n > 0 && self.has_kerning {
                    chunk.width += across(face.font.kerning(glyphs[n - 1], glyph));
                }
                chunk.letters.push(Letter { face: Arc::clone(&face), glyph, x: chunk.width, units });
                chunk.width += across(face.font.advance(glyph)) + spacing;
            }
        }
        (!chunk.letters.is_empty()).then_some(chunk)
    }
}
