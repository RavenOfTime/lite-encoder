//! A font of boxes, made here, so that no real one is needed. A letter is 1000
//! units high.

#![allow(dead_code)]

/// A contour of points, where `false` is for one that a curve only bends towards.
type Contour = Vec<(i16, i16, bool)>;

pub struct Glyph {
    pub letter: Option<char>,
    pub width: u16,
    pub shape: Shape,
}

pub enum Shape {
    Lines(Vec<Contour>),
    /// Others, moved, and scaled by 16384ths.
    Parts(Vec<(u16, i16, i16, Option<i16>)>),
}

pub fn rectangle(left: i16, bottom: i16, right: i16, top: i16) -> Contour {
    vec![(left, bottom, true), (left, top, true), (right, top, true), (right, bottom, true)]
}

/// Glyphs 1 to 8: a space; `H`, a box of 500x700 at 100; `O`, the same with a hole;
/// `g`, a box that hangs 200 below the line; `f` and `i`; both in one; and `Ä`, which
/// is `H` and half a `g` on top.
pub fn glyphs() -> Vec<Glyph> {
    let lines = |letter, width, contours| Glyph { letter, width, shape: Shape::Lines(contours) };
    let mut hole = rectangle(200, 100, 500, 600);
    hole.reverse();
    vec![
        lines(None, 500, vec![rectangle(0, 0, 400, 400)]),
        lines(Some(' '), 300, vec![]),
        lines(Some('H'), 700, vec![rectangle(100, 0, 600, 700)]),
        lines(Some('O'), 700, vec![rectangle(100, 0, 600, 700), hole]),
        lines(Some('g'), 600, vec![rectangle(100, -200, 500, 500)]),
        lines(Some('f'), 400, vec![rectangle(0, 0, 200, 700)]),
        lines(Some('i'), 300, vec![rectangle(0, 0, 100, 700)]),
        lines(None, 500, vec![rectangle(0, 0, 400, 100)]),
        Glyph { letter: Some('Ä'), width: 700, shape: Shape::Parts(vec![(2, 0, 0, None), (4, 100, 900, Some(8192))]) },
    ]
}

fn u16s(numbers: impl IntoIterator<Item = i32>) -> Vec<u8> {
    numbers.into_iter().flat_map(|number| (number as u16).to_be_bytes()).collect()
}

/// A simple glyph with all numbers in full.
fn contours(contours: &[Contour]) -> Vec<u8> {
    let points: Vec<_> = contours.iter().flatten().copied().collect();
    if points.is_empty() {
        return Vec::new();
    }
    let mut data = u16s([contours.len() as i32, 0, 0, 0, 0]);
    let mut end = -1;
    for contour in contours {
        end += contour.len() as i32;
        data.extend(u16s([end]));
    }
    data.extend(u16s([0]));
    data.extend(points.iter().map(|point| u8::from(point.2)));
    let mut steps = |of: fn(&(i16, i16, bool)) -> i16| {
        let mut before = 0;
        for point in &points {
            data.extend((of(point) - before).to_be_bytes());
            before = of(point);
        }
    };
    steps(|point| point.0);
    steps(|point| point.1);
    data.resize(data.len().next_multiple_of(2), 0);
    data
}

fn cmap(glyphs: &[Glyph], is_wide: bool) -> Vec<u8> {
    let mut letters: Vec<(u32, i32)> =
        glyphs.iter().enumerate().filter_map(|(n, glyph)| Some((glyph.letter?.into(), n as i32))).collect();
    letters.sort_unstable();
    if is_wide {
        let mut data = u16s([0, 1, 3, 10, 0, 12, 12, 0]);
        let count = letters.len() as u32;
        for number in [16 + 12 * count, 0, count] {
            data.extend(number.to_be_bytes());
        }
        for (letter, glyph) in letters {
            [letter, letter, glyph as u32].iter().for_each(|number| data.extend(number.to_be_bytes()));
        }
        return data;
    }
    // One segment for each letter: the first half of them by a sum, the others
    // through the list behind the segments.
    let count = letters.len() as i32 + 1;
    let half = letters.len() / 2;
    let mut data = u16s([0, 1, 3, 1, 0, 12, 4, 16 + 8 * count + 2 * letters.len() as i32, 0, 2 * count, 0, 0, 0]);
    let codes = |last: i32| letters.iter().map(|(letter, _)| *letter as i32).chain([last]).collect::<Vec<_>>();
    data.extend(u16s(codes(0xffff)));
    data.extend(u16s([0]));
    data.extend(u16s(codes(0xffff)));
    let sum = |(n, (letter, glyph)): (usize, &(u32, i32))| if n < half { glyph - *letter as i32 } else { 0 };
    data.extend(u16s(letters.iter().enumerate().map(sum).chain([1])));
    let offset = |n: usize| if n < half { 0 } else { 2 * (letters.len() + 1) as i32 };
    data.extend(u16s((0..letters.len()).map(offset).chain([0])));
    data.extend(u16s(letters.iter().map(|(_, glyph)| *glyph)));
    data
}

/// `H` and `g` are 100 closer together, and `g` and `H` 50.
fn kern() -> Vec<u8> {
    u16s([0, 1, 0, 14 + 12, 1, 2, 0, 0, 0, 2, 4, -100, 4, 2, -50])
}

/// The start of a `GPOS` or `GSUB`: one feature that uses all lookups, which are
/// given with their kinds.
fn table_with_feature(name: &[u8; 4], lookups: &[(i32, Vec<u8>)]) -> Vec<u8> {
    let count = lookups.len() as i32;
    let features = 10;
    let list = features + 2 + 6 + 4 + 2 * count;
    let mut data = u16s([1, 0, 0, features, list]);
    data.extend(u16s([1]));
    data.extend(name);
    data.extend(u16s([8, 0, count]));
    data.extend(u16s(0..count));
    data.extend(u16s([count]));
    let mut at = 2 + 2 * count;
    for (_, table) in lookups {
        data.extend(u16s([at]));
        at += 8 + table.len() as i32;
    }
    for (kind, table) in lookups {
        data.extend(u16s([*kind, 0, 1, 8]));
        data.extend(table);
    }
    data
}

/// What the font has beside its shapes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A `kern` table and a `cmap` of format 4.
    Old,
    /// `GPOS`, `GSUB` and a `cmap` of format 12.
    New,
}

/// The font with a name, as a file.
pub fn font(kind: Kind, family: &str, style: &str) -> Vec<u8> {
    let glyphs = glyphs();
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for glyph in &glyphs {
        loca.extend((glyf.len() as u32).to_be_bytes());
        match &glyph.shape {
            Shape::Lines(lines) => glyf.extend(contours(lines)),
            Shape::Parts(parts) => {
                glyf.extend(u16s([-1, 0, 0, 0, 0]));
                for (n, (part, x, y, scale)) in parts.iter().enumerate() {
                    let more = if n + 1 < parts.len() { 0x20 } else { 0 };
                    let flags = 0x0003 | more | if scale.is_some() { 0x08 } else { 0 };
                    glyf.extend(u16s([flags, (*part).into(), (*x).into(), (*y).into()]));
                    glyf.extend(scale.iter().flat_map(|scale| scale.to_be_bytes()));
                }
            }
        }
    }
    loca.extend((glyf.len() as u32).to_be_bytes());
    let count = glyphs.len() as i32;
    let mut head = vec![0; 54];
    head[18..20].copy_from_slice(&1000_u16.to_be_bytes());
    head[51] = 1;
    let mut hhea = vec![0; 36];
    hhea[4..10].copy_from_slice(&u16s([800, -200, 100]));
    hhea[34..36].copy_from_slice(&u16s([count]));
    let hmtx = u16s(glyphs.iter().flat_map(|glyph| [glyph.width.into(), 0]));
    let mut style_table = vec![0; 96];
    let is_bold = style.contains("Bold");
    style_table[4..8].copy_from_slice(&u16s([if is_bold { 700 } else { 400 }, 5]));
    style_table[62..64].copy_from_slice(&u16s([i32::from(style.contains("Italic"))]));
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"OS/2", style_table),
        (b"cmap", cmap(&glyphs, kind == Kind::New)),
        (b"glyf", glyf),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", u16s([1, 0, count])),
        (b"name", names(&[(1, family), (2, style), (4, &format!("{family} {style}"))])),
    ];
    match kind {
        Kind::Old => tables.push((b"kern", kern())),
        Kind::New => {
            // Pairs of a list: `H` and `g`.
            let list = u16s([1, 12, 4, 0, 1, 18, 1, 1, 2, 1, 4, -100]);
            // Groups: `g` is covered and in group 1, as is `H` when it comes next.
            let groups = u16s([
                2, 24, 4, 0, 34, 42, 2, 2, 0, 0, 0, -50, 2, 1, 4, 4, 0, 1, 4, 1, 1, 2, 1, 2, 2, 1,
            ]);
            let mut far = u16s([1, 2, 0, 8]);
            far.extend(groups);
            tables.push((b"GPOS", table_with_feature(b"kern", &[(2, list), (9, far)])));
            // `f` and `i` become glyph 7.
            let join = u16s([1, 8, 1, 14, 1, 1, 5, 1, 4, 7, 2, 6]);
            tables.push((b"GSUB", table_with_feature(b"liga", &[(4, join)])));
        }
    }
    file(&[0, 1, 0, 0], &tables)
}

pub fn names(names: &[(i32, &str)]) -> Vec<u8> {
    let mut data = u16s([0, names.len() as i32, 6 + 12 * names.len() as i32]);
    let mut text = Vec::new();
    for (id, name) in names {
        let name: Vec<u8> = name.encode_utf16().flat_map(u16::to_be_bytes).collect();
        data.extend(u16s([3, 1, 0x409, *id, name.len() as i32, text.len() as i32]));
        text.extend(name);
    }
    data.extend(text);
    data
}

pub fn file(kind: &[u8; 4], tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut data = kind.to_vec();
    data.extend(u16s([tables.len() as i32, 0, 0, 0]));
    let mut at = 12 + 16 * tables.len();
    for (name, table) in tables {
        data.extend(*name);
        [0, at as u32, table.len() as u32].iter().for_each(|number| data.extend(number.to_be_bytes()));
        at += table.len();
    }
    tables.iter().for_each(|(_, table)| data.extend(table));
    data
}

/// Two fonts in one file.
pub fn collection(first: &[u8], second: &[u8]) -> Vec<u8> {
    let start = 20;
    let mut data = b"ttcf\0\x01\0\0".to_vec();
    data.extend(2_u32.to_be_bytes());
    data.extend((start as u32).to_be_bytes());
    data.extend(((start + first.len()) as u32).to_be_bytes());
    for font in [first, second] {
        let base = data.len() as u32;
        let mut font = font.to_vec();
        let count = usize::from(u16::from_be_bytes([font[4], font[5]]));
        for n in 0..count {
            let at = 12 + 16 * n + 8;
            let from = u32::from_be_bytes(font[at..at + 4].try_into().unwrap()) + base;
            font[at..at + 4].copy_from_slice(&from.to_be_bytes());
        }
        data.extend(font);
    }
    data
}

/// A list of the Compact Font Format.
fn index(entries: &[Vec<u8>]) -> Vec<u8> {
    let mut data = u16s([entries.len() as i32]);
    if entries.is_empty() {
        return data;
    }
    data.push(2);
    let mut at = 1;
    data.extend(u16s([at]));
    for entry in entries {
        at += entry.len() as i32;
        data.extend(u16s([at]));
    }
    entries.iter().for_each(|entry| data.extend(entry));
    data
}

/// A font with these programs as its outlines and these subroutines, its own ones
/// and those for all.
pub fn compact(programs: &[Vec<u8>], own: &[Vec<u8>], global: &[Vec<u8>]) -> Vec<u8> {
    let number = |value: usize| [&[29][..], &(value as u32).to_be_bytes()].concat();
    // The private part only says that the subroutines are right behind it.
    let private = [number(6), vec![19]].concat();
    let start = |top: &[u8]| [vec![1, 0, 4, 2], index(&[b"x".to_vec()]), index(&[top.to_vec()]), index(&[]), index(global)].concat();
    let top = |glyphs: usize, private_at: usize| {
        [number(glyphs), vec![17], number(private.len()), number(private_at), vec![18]].concat()
    };
    let glyphs_at = start(&top(0, 0)).len();
    let list = index(programs);
    let mut cff = start(&top(glyphs_at, glyphs_at + list.len()));
    cff.extend(list);
    cff.extend(&private);
    cff.extend(index(own));
    let count = programs.len() as i32;
    let mut head = vec![0; 54];
    head[18..20].copy_from_slice(&1000_u16.to_be_bytes());
    let mut hhea = vec![0; 36];
    hhea[4..10].copy_from_slice(&u16s([800, -200, 100]));
    hhea[34..36].copy_from_slice(&u16s([1]));
    let tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"CFF ", cff),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", u16s([600, 0])),
        (b"maxp", u16s([0, 0x5000, count])),
    ];
    file(b"OTTO", &tables)
}
