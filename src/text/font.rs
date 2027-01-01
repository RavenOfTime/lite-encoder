//! Font files as OpenType has them: TrueType and CFF outlines, also in
//! collections.

use std::ops::Range;

use super::cff::Cff;
use super::outline::{Outline, Place, Point, Step};
use crate::{Error, Result};

/// The number of a shape in a font. 0 is the one for what the font lacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct GlyphId(pub u16);

/// Bytes of a table. What is behind the end reads as nothing.
#[derive(Clone, Copy)]
pub(super) struct Table<'a>(pub &'a [u8]);

impl<'a> Table<'a> {
    pub fn u8(self, at: usize) -> Option<u8> {
        self.0.get(at).copied()
    }

    pub fn u16(self, at: usize) -> Option<u16> {
        let bytes = self.0.get(at..at.checked_add(2)?)?;
        Some(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    pub fn i16(self, at: usize) -> Option<i16> {
        self.u16(at).map(|value| value as i16)
    }

    pub fn u32(self, at: usize) -> Option<u32> {
        let bytes = self.0.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// What starts at an offset.
    pub fn from(self, at: usize) -> Option<Table<'a>> {
        self.0.get(at..).map(Table)
    }

    /// What starts at the offset that is written at a place.
    fn linked(self, at: usize) -> Option<Table<'a>> {
        match self.u16(at)? {
            0 => None,
            offset => self.from(offset.into()),
        }
    }

    /// The place of a number among sorted entries of `size` bytes from `at` on.
    fn find(self, at: usize, count: usize, size: usize, wanted: u16) -> Option<usize> {
        let (mut low, mut high) = (0, count);
        while low < high {
            let middle = (low + high) / 2;
            match self.u16(at + middle * size)?.cmp(&wanted) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(middle),
            }
        }
        None
    }
}

/// How its characters are found.
#[derive(Debug, Clone, Copy)]
enum Map {
    /// Segments of up to 16 bits; the flag is for symbols, which have places of
    /// their own.
    Segments(usize, bool),
    /// Groups of any characters.
    Groups(usize),
    None,
}

/// A font file that has been read.
pub struct Font {
    data: Vec<u8>,
    tables: Vec<([u8; 4], Range<usize>)>,
    map: Map,
    glyphs: u16,
    wide_offsets: bool,
    /// How many glyphs have a width of their own.
    widths: u16,
    cff: Option<Cff>,
    /// Where the tables are that say what goes closer together.
    pairs: Vec<usize>,
    /// Where those are that have one shape for several letters.
    joins: Vec<usize>,
    /// How many units a letter is high, which is what a size stands for.
    pub units: f32,
    /// How far lines go up and down from where the letters stand, and what is
    /// between two lines. The second is negative.
    pub ascender: f32,
    pub descender: f32,
    pub gap: f32,
}

/// No collection has more fonts than that.
const MAX_FONTS: usize = 1000;

fn broken(what: &str) -> Error {
    Error::Decode(format!("the font has {what}"))
}

impl Font {
    /// The font in a file, or the first one of a collection.
    pub fn new(data: Vec<u8>) -> Result<Self> {
        Self::nth(data, 0)
    }

    /// One of the fonts of a collection, counted from 0.
    pub fn nth(data: Vec<u8>, number: usize) -> Result<Self> {
        let all = Table(&data);
        let start = match data.get(..4) {
            Some(b"ttcf") => {
                let is_there = all.u32(8).is_some_and(|count| number < count as usize);
                let start = all.u32(12 + 4 * number.min(MAX_FONTS)).filter(|_| is_there);
                start.ok_or_else(|| broken(&format!("no part {number}")))? as usize
            }
            Some([0, 1, 0, 0] | b"true" | b"OTTO") => 0,
            _ => return Err(Error::Decode("this is not an OpenType or TrueType font".into())),
        };
        let count = all.u16(start + 4).unwrap_or(0);
        let mut tables = Vec::new();
        for n in 0..usize::from(count) {
            let at = start + 12 + 16 * n;
            let (Some(name), Some(from), Some(size)) = (data.get(at..at + 4), all.u32(at + 8), all.u32(at + 12))
            else {
                return Err(broken("a list of tables that is cut off"));
            };
            let from = from as usize;
            let end = from.saturating_add(size as usize).min(data.len());
            if from < end {
                tables.push(([name[0], name[1], name[2], name[3]], from..end));
            }
        }
        let font = Font {
            tables,
            map: Map::None,
            glyphs: 0,
            wide_offsets: false,
            widths: 0,
            cff: None,
            pairs: Vec::new(),
            joins: Vec::new(),
            units: 0.0,
            ascender: 0.0,
            descender: 0.0,
            gap: 0.0,
            data,
        };
        let head = font.need(b"head")?;
        let units = head.u16(18).filter(|units| *units > 0).ok_or_else(|| broken("no size"))?;
        let wide_offsets = head.i16(50) == Some(1);
        let glyphs = font.need(b"maxp")?.u16(4).unwrap_or(0);
        let hhea = font.need(b"hhea")?;
        let line = [4, 6, 8].map(|at| f32::from(hhea.i16(at).unwrap_or(0)));
        let widths = hhea.u16(34).unwrap_or(0);
        let map = font.table(b"cmap").and_then(best_map).unwrap_or(Map::None);
        let cff = match font.table(b"CFF ") {
            Some(table) => Some(Cff::new(table.0).ok_or_else(|| broken("outlines that are damaged"))?),
            None if font.table(b"glyf").is_some() => None,
            None => return Err(Error::Decode("a font without TrueType or CFF outlines".into())),
        };
        let find = |table: &[u8; 4], name, wanted, far| {
            font.table(table).and_then(|table| tables_for(table, name, wanted, far)).unwrap_or_default()
        };
        let (pairs, joins) = (find(b"GPOS", b"kern", 2, 9), find(b"GSUB", b"liga", 4, 7));
        Ok(Font {
            units: units.into(),
            wide_offsets,
            glyphs,
            widths,
            map,
            cff,
            pairs,
            joins,
            ascender: line[0],
            descender: line[1],
            gap: line[2],
            ..font
        })
    }

    /// How far its lines go up and down in programs for Windows, both positive.
    /// Subtitles are as large as the sum of the two says.
    pub fn cell(&self) -> [f32; 2] {
        let style = self.table(b"OS/2");
        let own = [74, 76].map(|at| f32::from(style.and_then(|style| style.u16(at)).unwrap_or(0)));
        if own[0] + own[1] > 0.0 { own } else { [self.ascender, -self.descender] }
    }

    /// Whether its letters are bold, and whether they lean to one side.
    pub fn style(&self) -> [bool; 2] {
        let Some(style) = self.table(b"OS/2") else {
            return [false; 2];
        };
        let bits = style.u16(62).unwrap_or(0);
        [style.u16(4).is_some_and(|weight| weight >= 600) || bits & 0x20 != 0, bits & 0x201 != 0]
    }

    /// Lines below letters and through them: where the middle of each is above
    /// what the letters stand on, and how thick it is, in units.
    pub fn strokes(&self) -> [(f32, f32); 2] {
        let read = |name, places: [usize; 2]| {
            let [place, wide] = places.map(|at| self.table(name).and_then(|table| table.i16(at)));
            place.map(f32::from).zip(wide.map(f32::from)).filter(|(_, wide)| *wide > 0.0)
        };
        let below = read(b"post", [8, 10]).unwrap_or((-0.1 * self.units, 0.05 * self.units));
        // This one is where its upper edge is.
        let through = read(b"OS/2", [28, 26]).map(|(top, wide)| (top - wide / 2.0, wide));
        [below, through.unwrap_or((0.25 * self.units, below.1))]
    }

    /// What its family is called, and the font itself.
    pub fn names(&self) -> Vec<String> {
        let (mut families, whole) = self.table(b"name").map(names).unwrap_or_default();
        families.extend(whole);
        families
    }

    fn table(&self, name: &[u8; 4]) -> Option<Table<'_>> {
        let (_, range) = self.tables.iter().find(|(known, _)| known == name)?;
        self.data.get(range.clone()).map(Table)
    }

    fn need(&self, name: &[u8; 4]) -> Result<Table<'_>> {
        self.table(name).ok_or_else(|| broken(&format!("no table {}", String::from_utf8_lossy(name))))
    }

    /// Its shape for a character.
    pub fn glyph(&self, character: char) -> GlyphId {
        let found = self.table(b"cmap").and_then(|table| match self.map {
            Map::Segments(at, is_symbol) => {
                let table = table.from(at)?;
                let code = u16::try_from(u32::from(character)).ok()?;
                let found = segment(table, code);
                let own = || (is_symbol && code < 256).then(|| segment(table, 0xf000 | code)).flatten();
                found.or_else(own)
            }
            Map::Groups(at) => group(table.from(at)?, character.into()),
            Map::None => None,
        });
        GlyphId(found.filter(|glyph| *glyph < self.glyphs).unwrap_or(0))
    }

    /// How far it is to the next character, in units.
    pub fn advance(&self, glyph: GlyphId) -> f32 {
        let last = self.widths.saturating_sub(1);
        let at = 4 * usize::from(glyph.0.min(last));
        self.table(b"hmtx").and_then(|table| table.u16(at)).unwrap_or(0).into()
    }

    /// What is added to that if this one comes next, in units.
    pub fn kerning(&self, glyph: GlyphId, next: GlyphId) -> f32 {
        let positions = self.table(b"GPOS").filter(|_| !self.pairs.is_empty());
        if let Some(table) = positions {
            let of = |at: &usize| pair(table.from(*at)?, glyph.0, next.0);
            return self.pairs.iter().find_map(of).unwrap_or(0).into();
        }
        let old = |table: Table| {
            let mut at = 4;
            for _ in 0..table.u16(2)? {
                let (size, kind) = (table.u16(at + 2)?, table.u16(at + 4)?);
                // Sorted pairs for horizontal text.
                if kind & 0xff07 == 1 {
                    let count = usize::from(table.u16(at + 6)?);
                    let wanted = u32::from(glyph.0) << 16 | u32::from(next.0);
                    let key = |n: usize| table.u32(at + 14 + 6 * n);
                    let (mut low, mut high) = (0, count);
                    while low < high {
                        let middle = (low + high) / 2;
                        if key(middle)? < wanted { low = middle + 1 } else { high = middle }
                    }
                    if low < count && key(low)? == wanted {
                        return table.i16(at + 18 + 6 * low);
                    }
                }
                at += usize::from(size);
            }
            None
        };
        self.table(b"kern").and_then(old).unwrap_or(0).into()
    }

    /// Puts one shape in the place of several where the font has one, such as for
    /// `ffi`.
    pub fn join(&self, glyphs: &mut Vec<GlyphId>) {
        let Some(table) = self.table(b"GSUB").filter(|_| !self.joins.is_empty()) else {
            return;
        };
        let mut at = 0;
        while at < glyphs.len() {
            let of = |place: &usize| joined(table.from(*place)?, &glyphs[at..]);
            if let Some((one, count)) = self.joins.iter().find_map(of).filter(|(_, count)| *count > 0) {
                glyphs.splice(at..at + count, [one]);
            }
            at += 1;
        }
    }

    /// Its shape in units, with y going up. What is damaged is empty.
    pub fn outline(&self, glyph: GlyphId) -> Outline {
        let mut outline = Outline::default();
        match &self.cff {
            Some(cff) => {
                let table = self.table(b"CFF ").map_or(&[][..], |table| table.0);
                cff.outline(table, glyph.0, &mut outline)
            }
            None => self.add(glyph, &Place::SAME, 0, &mut outline),
        };
        outline
    }

    /// The bytes of a TrueType glyph.
    fn glyph_data(&self, glyph: GlyphId) -> Option<Table<'_>> {
        let offsets = self.table(b"loca")?;
        let offset = |n: usize| match self.wide_offsets {
            true => offsets.u32(4 * n).map(|offset| offset as usize),
            false => offsets.u16(2 * n).map(|offset| 2 * usize::from(offset)),
        };
        let (from, end) = (offset(glyph.0.into())?, offset(usize::from(glyph.0) + 1)?);
        let glyphs = self.table(b"glyf")?.0;
        glyphs.get(from..end.min(glyphs.len())).filter(|data| !data.is_empty()).map(Table)
    }

    fn add(&self, glyph: GlyphId, place: &Place, depth: u32, outline: &mut Outline) -> Option<()> {
        // Nobody writes shapes that are made of others of others and so on, and
        // one could be made of itself.
        const MOST: usize = 100_000;
        if depth > 6 || outline.steps.len() > MOST {
            return None;
        }
        let data = self.glyph_data(glyph)?;
        match data.i16(0)? {
            contours @ 0.. => {
                let mut own = Outline::default();
                simple(data, contours as usize, &mut own)?;
                outline.extend(&own, place);
            }
            _ => {
                let mut at = 10;
                loop {
                    let (flags, part) = (data.u16(at)?, GlyphId(data.u16(at + 2)?));
                    at += 4;
                    let (x, y) = if flags & 1 != 0 {
                        at += 4;
                        (data.i16(at - 4)?, data.i16(at - 2)?)
                    } else {
                        at += 2;
                        ((data.u8(at - 2)? as i8).into(), (data.u8(at - 1)? as i8).into())
                    };
                    // Points that are to lie on each other are not looked for.
                    let (x, y) = if flags & 2 != 0 { (x.into(), y.into()) } else { (0.0, 0.0) };
                    let mut number = || {
                        at += 2;
                        data.i16(at - 2).map(|value| f32::from(value) / 16_384.0)
                    };
                    let [a, b, c, d] = if flags & 0x08 != 0 {
                        let scale = number()?;
                        [scale, 0.0, 0.0, scale]
                    } else if flags & 0x40 != 0 {
                        [number()?, 0.0, 0.0, number()?]
                    } else if flags & 0x80 != 0 {
                        [number()?, number()?, number()?, number()?]
                    } else {
                        [1.0, 0.0, 0.0, 1.0]
                    };
                    let own = Place([a, b, c, d, x, y]);
                    self.add(part, &own.then(place), depth + 1, outline);
                    if flags & 0x20 == 0 {
                        break;
                    }
                }
            }
        }
        Some(())
    }
}

/// What a `name` table calls the font: its family, and all of its name, in all
/// languages it knows.
pub(super) fn names(table: Table) -> (Vec<String>, Vec<String>) {
    let (count, text) = (table.u16(2).unwrap_or(0), usize::from(table.u16(4).unwrap_or(0)));
    let (mut families, mut whole) = (Vec::new(), Vec::new());
    let entry = |n: u16| {
        let at = 6 + 12 * usize::from(n);
        let (platform, id) = (table.u16(at)?, table.u16(at + 6)?);
        let (size, from) = (usize::from(table.u16(at + 8)?), usize::from(table.u16(at + 10)?));
        let bytes = table.0.get(text + from..text + from + size)?;
        let name = match platform {
            1 => bytes.iter().map(|byte| char::from(*byte)).collect(),
            _ => {
                let units = bytes.as_chunks().0.iter().map(|pair| u16::from_be_bytes(*pair));
                char::decode_utf16(units).map(|c| c.unwrap_or('?')).collect::<String>()
            }
        };
        Some((id, name))
    };
    for (id, name) in (0..count).filter_map(entry) {
        match id {
            // The second is the family without its weight.
            1 | 16 => families.push(name),
            4 | 6 => whole.push(name),
            _ => {}
        }
    }
    (families, whole)
}

/// The best list of characters in a `cmap`.
fn best_map(table: Table) -> Option<Map> {
    let mut best = (0, Map::None);
    for n in 0..usize::from(table.u16(2)?) {
        let at = 4 + 8 * n;
        let (platform, encoding) = (table.u16(at)?, table.u16(at + 2)?);
        let from = table.u32(at + 4)? as usize;
        let is_unicode = platform == 0 || platform == 3 && (encoding == 1 || encoding == 10);
        let found = match table.u16(from) {
            Some(12) if is_unicode => (4, Map::Groups(from)),
            Some(4) if is_unicode => (3, Map::Segments(from, false)),
            Some(4) if platform == 3 && encoding == 0 => (2, Map::Segments(from, true)),
            Some(4) => (1, Map::Segments(from, false)),
            _ => continue,
        };
        if found.0 > best.0 {
            best = found;
        }
    }
    Some(best.1)
}

/// Format 4.
fn segment(table: Table, code: u16) -> Option<u16> {
    let count = usize::from(table.u16(6)?) / 2;
    let (ends, starts) = (14, 16 + 2 * count);
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = (low + high) / 2;
        if table.u16(ends + 2 * middle)? < code { low = middle + 1 } else { high = middle }
    }
    let start = table.u16(starts + 2 * low)?;
    if low == count || start > code {
        return None;
    }
    let delta = table.u16(starts + 2 * (count + low))?;
    let at = starts + 2 * (2 * count + low);
    let glyph = match table.u16(at)? {
        0 => code,
        offset => match table.u16(at + usize::from(offset) + 2 * usize::from(code - start))? {
            0 => return None,
            glyph => glyph,
        },
    };
    Some(glyph.wrapping_add(delta)).filter(|glyph| *glyph != 0)
}

/// Format 12.
fn group(table: Table, code: u32) -> Option<u16> {
    let (mut low, mut high) = (0, table.u32(12)? as usize);
    high = high.min(table.0.len() / 12);
    while low < high {
        let middle = (low + high) / 2;
        let at = 16 + 12 * middle;
        let (start, end) = (table.u32(at)?, table.u32(at + 4)?);
        if code < start {
            high = middle;
        } else if code > end {
            low = middle + 1;
        } else {
            return u16::try_from(table.u32(at + 8)?.checked_add(code - start)?).ok();
        }
    }
    None
}

/// Where the tables of one kind are that a feature uses, such as those with pairs
/// for `kern`. `far` is the kind that only says where another one is.
fn tables_for(table: Table, name: &[u8; 4], wanted: u16, far: u16) -> Option<Vec<usize>> {
    let (features, lookups) = (usize::from(table.u16(6)?), usize::from(table.u16(8)?));
    let mut numbers: Vec<u16> = Vec::new();
    for n in 0..usize::from(table.u16(features)?) {
        let at = features + 2 + 6 * n;
        if table.0.get(at..at + 4)? != name {
            continue;
        }
        let feature = features + usize::from(table.u16(at + 4)?);
        for n in 0..usize::from(table.u16(feature + 2)?) {
            numbers.push(table.u16(feature + 4 + 2 * n)?);
        }
    }
    numbers.sort_unstable();
    numbers.dedup();
    let mut found = Vec::new();
    for lookup in numbers {
        let at = lookups + usize::from(table.u16(lookups + 2 + 2 * usize::from(lookup))?);
        let kind = table.u16(at)?;
        for n in 0..usize::from(table.u16(at + 4)?) {
            let mut place = at + usize::from(table.u16(at + 6 + 2 * n)?);
            let mut kind = kind;
            if kind == far {
                // It is further away than 16 bits can say.
                kind = table.u16(place + 2)?;
                place += table.u32(place + 4)? as usize;
            }
            if kind == wanted {
                found.push(place);
            }
        }
    }
    Some(found)
}

/// The one glyph that stands for the first few of these, and how many they are.
fn joined(table: Table, glyphs: &[GlyphId]) -> Option<(GlyphId, usize)> {
    let set = table.linked(6 + 2 * covered(table.linked(2)?, glyphs.first()?.0)?)?;
    (0..usize::from(set.u16(0)?)).find_map(|n| {
        let one = set.linked(2 + 2 * n)?;
        let count = usize::from(one.u16(2)?);
        let rest = glyphs.get(1..count)?;
        let fits = rest.iter().enumerate().all(|(n, glyph)| one.u16(4 + 2 * n) == Some(glyph.0));
        fits.then_some((GlyphId(one.u16(0)?), count))
    })
}

/// What one table with pairs has for this one.
fn pair(table: Table, glyph: u16, next: u16) -> Option<i16> {
    let covered = covered(table.linked(2)?, glyph)?;
    let (first, second) = (table.u16(4)?, table.u16(6)?);
    let size = |format: u16| 2 * format.count_ones() as usize;
    // The width comes behind what moves the glyph.
    let width = |at: usize| match first & 4 {
        0 => Some(0),
        _ => table.i16(at + size(first & 3)),
    };
    match table.u16(0)? {
        1 => {
            let set = usize::from(table.u16(10 + 2 * covered)?);
            let count = usize::from(table.u16(set)?);
            let each = 2 + size(first) + size(second);
            let place = table.from(set)?.find(2, count, each, next)?;
            width(set + 2 + place * each + 2)
        }
        2 => {
            let (rows, columns) = (table.linked(8)?, table.linked(10)?);
            let count = usize::from(table.u16(14)?);
            let (row, column) = (class(rows, glyph), class(columns, next));
            if row >= usize::from(table.u16(12)?) || column >= count {
                return None;
            }
            width(16 + (row * count + column) * (size(first) + size(second)))
        }
        _ => None,
    }
}

/// Its place in a list of glyphs.
fn covered(table: Table, glyph: u16) -> Option<usize> {
    let count = usize::from(table.u16(2)?);
    match table.u16(0)? {
        1 => table.find(4, count, 2, glyph),
        2 => (0..count).find_map(|n| {
            let at = 4 + 6 * n;
            let (start, end) = (table.u16(at)?, table.u16(at + 2)?);
            let place = usize::from(glyph.checked_sub(start)?);
            (glyph <= end).then_some(usize::from(table.u16(at + 4)?) + place)
        }),
        _ => None,
    }
}

/// Which group a glyph is in. All that are not in the list are in the first.
fn class(table: Table, glyph: u16) -> usize {
    let found = match table.u16(0) {
        Some(1) => table.u16(2).and_then(|start| {
            let place = glyph.checked_sub(start)?;
            (place < table.u16(4)?).then(|| table.u16(6 + 2 * usize::from(place))).flatten()
        }),
        Some(2) => (0..usize::from(table.u16(2).unwrap_or(0))).find_map(|n| {
            let at = 4 + 6 * n;
            let is_in = table.u16(at)? <= glyph && glyph <= table.u16(at + 2)?;
            is_in.then(|| table.u16(at + 4)).flatten()
        }),
        _ => None,
    };
    found.unwrap_or(0).into()
}

/// A glyph with contours of its own.
fn simple(data: Table, contours: usize, outline: &mut Outline) -> Option<()> {
    let mut at = 10 + 2 * contours;
    let mut ends = Vec::with_capacity(contours);
    for n in 0..contours {
        ends.push(usize::from(data.u16(10 + 2 * n)?));
    }
    let count = ends.last().map_or(0, |last| last + 1);
    // What the font says about small sizes is not used.
    at += 2 + usize::from(data.u16(at)?);
    let mut flags = Vec::with_capacity(count);
    while flags.len() < count {
        let flag = data.u8(at)?;
        at += 1;
        let mut times = 1;
        if flag & 8 != 0 {
            times += usize::from(data.u8(at)?);
            at += 1;
        }
        flags.extend(std::iter::repeat_n(flag, times));
    }
    let mut read = |short: u8, same: u8| {
        let mut now = 0_i16;
        let mut values = Vec::with_capacity(count);
        for flag in &flags[..count] {
            if flag & short != 0 {
                let step = i16::from(data.u8(at)?);
                at += 1;
                now = now.wrapping_add(if flag & same != 0 { step } else { -step });
            } else if flag & same == 0 {
                now = now.wrapping_add(data.i16(at)?);
                at += 2;
            }
            values.push(f32::from(now));
        }
        Some(values)
    };
    let (x, y) = (read(2, 16)?, read(4, 32)?);
    let mut first = 0;
    for end in ends {
        let points: Vec<(Point, bool)> =
            (first..=end).filter(|n| *n < count).map(|n| ((x[n], y[n]), flags[n] & 1 != 0)).collect();
        first = end + 1;
        contour(&points, outline);
    }
    Some(())
}

/// One contour of points that are on it or that it bends towards. Between two of
/// the latter there is one on it that is not written.
fn contour(points: &[(Point, bool)], outline: &mut Outline) {
    let middle = |a: Point, b: Point| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    let (Some(&(first, is_on)), Some(&(last, last_on))) = (points.first(), points.last()) else {
        return;
    };
    let start = match (is_on, last_on) {
        (true, _) => first,
        (false, true) => last,
        (false, false) => middle(last, first),
    };
    outline.steps.push(Step::Move(start));
    let mut over: Option<Point> = None;
    let rest = if is_on { &points[1..] } else { points };
    for &(point, is_on) in rest {
        match (over, is_on) {
            (None, true) => outline.steps.push(Step::Line(point)),
            (None, false) => over = Some(point),
            (Some(bend), true) => {
                outline.steps.push(Step::Bend(bend, point));
                over = None;
            }
            (Some(bend), false) => {
                outline.steps.push(Step::Bend(bend, middle(bend, point)));
                over = Some(point);
            }
        }
    }
    match over {
        Some(bend) => outline.steps.push(Step::Bend(bend, start)),
        None => outline.steps.push(Step::Line(start)),
    }
}
