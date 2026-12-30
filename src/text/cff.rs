//! Outlines as the Compact Font Format has them: small programs that draw.

use std::ops::Range;

use super::font::Table;
use super::outline::{Outline, Step};

/// Where the entries of a list are.
type Index = Vec<Range<usize>>;

pub(super) struct Cff {
    glyphs: Index,
    global: Index,
    /// For each part of the font, the subroutines of its own.
    local: Vec<Index>,
    /// Which part each glyph is in.
    parts: Vec<u8>,
}

/// A list, and what is behind it.
fn index(data: &[u8], at: usize) -> Option<(Index, usize)> {
    let table = Table(data);
    let count = usize::from(table.u16(at)?);
    if count == 0 {
        return Some((Vec::new(), at + 2));
    }
    let size = usize::from(table.u8(at + 2)?);
    if !(1..=4).contains(&size) {
        return None;
    }
    let start = at + 3 + (count + 1) * size - 1;
    let offset = |n: usize| {
        let bytes = data.get(at + 3 + n * size..at + 3 + (n + 1) * size)?;
        let offset = bytes.iter().fold(0_usize, |sum, byte| sum << 8 | usize::from(*byte));
        start.checked_add(offset).filter(|end| *end <= data.len())
    };
    let mut entries = Vec::with_capacity(count);
    for n in 0..count {
        let (from, end) = (offset(n)?, offset(n + 1)?);
        entries.push(from..end.max(from));
    }
    let end = offset(count)?;
    Some((entries, end))
}

/// The operators of a dictionary with their numbers. Those of two bytes have
/// 0x0c00 added.
fn dictionary(data: &[u8]) -> Vec<(u16, Vec<f64>)> {
    let mut entries = Vec::new();
    let mut numbers = Vec::new();
    let mut bytes = data.iter().copied();
    while let Some(byte) = bytes.next() {
        let mut next = || i32::from(bytes.next().unwrap_or(0));
        match byte {
            12 => entries.push((0x0c00 | next() as u16, std::mem::take(&mut numbers))),
            0..=21 => entries.push((byte.into(), std::mem::take(&mut numbers))),
            28 => numbers.push(f64::from((next() << 8 | next()) as i16)),
            29 => numbers.push(f64::from(next() << 24 | next() << 16 | next() << 8 | next())),
            30 => {
                let mut text = String::new();
                'number: for byte in bytes.by_ref() {
                    for part in [byte >> 4, byte & 15] {
                        match part {
                            0..=9 => text.push(char::from(b'0' + part)),
                            10 => text.push('.'),
                            11 => text.push('E'),
                            12 => text.push_str("E-"),
                            14 => text.push('-'),
                            _ => break 'number,
                        }
                    }
                }
                numbers.push(text.parse().unwrap_or(0.0));
            }
            32..=246 => numbers.push(f64::from(byte) - 139.0),
            247..=250 => numbers.push(f64::from((i32::from(byte) - 247) * 256 + next() + 108)),
            251..=254 => numbers.push(f64::from(-(i32::from(byte) - 251) * 256 - next() - 108)),
            _ => {}
        }
    }
    entries
}

impl Cff {
    pub fn new(data: &[u8]) -> Option<Self> {
        let (_, tops) = index(data, usize::from(Table(data).u8(2)?))?;
        let (tops, strings) = index(data, tops)?;
        let (_, global) = index(data, strings)?;
        let (global, _) = index(data, global)?;
        let top = dictionary(data.get(tops.first()?.clone())?);
        let number = |entries: &[(u16, Vec<f64>)], operator: u16, place: usize| {
            let (_, numbers) = entries.iter().find(|(known, _)| *known == operator)?;
            numbers.get(place).map(|number| *number as usize)
        };
        let (glyphs, _) = index(data, number(&top, 17, 0)?)?;
        // The subroutines are where the private part of a dictionary says.
        let own = |entries: &[(u16, Vec<f64>)]| -> Option<Index> {
            let (size, at) = (number(entries, 18, 0)?, number(entries, 18, 1)?);
            let private = dictionary(data.get(at..at.checked_add(size)?)?);
            Some(index(data, at.checked_add(number(&private, 19, 0)?)?)?.0)
        };
        let (mut local, mut parts) = (vec![own(&top).unwrap_or_default()], Vec::new());
        if let Some(at) = number(&top, 0x0c24, 0) {
            let (fonts, _) = index(data, at)?;
            let font = |range: &Range<usize>| Some(dictionary(data.get(range.clone())?));
            local = fonts.iter().map(|range| font(range).and_then(|f| own(&f)).unwrap_or_default()).collect();
            parts = selection(Table(data).from(number(&top, 0x0c25, 0)?)?, glyphs.len())?;
        }
        Some(Cff { glyphs, global, local, parts })
    }

    pub fn outline(&self, data: &[u8], glyph: u16, outline: &mut Outline) -> Option<()> {
        let program = data.get(self.glyphs.get(usize::from(glyph))?.clone())?;
        let part = self.parts.get(usize::from(glyph)).copied().unwrap_or(0);
        let local = self.local.get(usize::from(part)).map_or(&[][..], Vec::as_slice);
        let mut pen = Pen {
            data,
            subroutines: [local, &self.global],
            stack: Vec::new(),
            x: 0.0,
            y: 0.0,
            hints: 0,
            has_width: false,
            is_open: false,
            left: 100_000,
            outline,
        };
        pen.run(program, 0);
        pen.close();
        Some(())
    }
}

/// Which font of several each glyph belongs to.
fn selection(table: Table, glyphs: usize) -> Option<Vec<u8>> {
    if table.u8(0)? == 0 {
        return table.0.get(1..1 + glyphs).map(<[u8]>::to_vec);
    }
    let mut parts = vec![0; glyphs];
    for n in 0..usize::from(table.u16(1)?) {
        let at = 3 + 3 * n;
        let (from, end) = (usize::from(table.u16(at)?), usize::from(table.u16(at + 3)?));
        parts.get_mut(from..end.min(glyphs))?.fill(table.u8(at + 2)?);
    }
    Some(parts)
}

struct Pen<'a> {
    data: &'a [u8],
    /// Of this part of the font, and of all of it.
    subroutines: [&'a [Range<usize>]; 2],
    stack: Vec<f32>,
    x: f32,
    y: f32,
    hints: usize,
    has_width: bool,
    is_open: bool,
    /// How many more operators there may be.
    left: u32,
    outline: &'a mut Outline,
}

impl Pen<'_> {
    fn close(&mut self) {
        // The next contour closes the one before, and so does the end.
        self.is_open = false;
    }

    fn go(&mut self, x: f32, y: f32) {
        self.close();
        self.x += x;
        self.y += y;
        self.outline.steps.push(Step::Move((self.x, self.y)));
        self.is_open = true;
    }

    fn line(&mut self, x: f32, y: f32) {
        self.x += x;
        self.y += y;
        self.outline.steps.push(Step::Line((self.x, self.y)));
    }

    fn curve(&mut self, [ax, ay, bx, by, x, y]: [f32; 6]) {
        let a = (self.x + ax, self.y + ay);
        let b = (a.0 + bx, a.1 + by);
        (self.x, self.y) = (b.0 + x, b.1 + y);
        self.outline.steps.push(Step::Curve(a, b, (self.x, self.y)));
    }

    /// The first operator may have the width before its own numbers.
    fn drop_width(&mut self, is_there: bool) {
        if !self.has_width && is_there && !self.stack.is_empty() {
            self.stack.remove(0);
        }
        self.has_width = true;
    }

    fn hint(&mut self) {
        self.drop_width(self.stack.len() % 2 == 1);
        self.hints += self.stack.len() / 2;
        self.stack.clear();
    }

    /// Runs one program. `None` once the glyph is over or makes no sense.
    fn run(&mut self, program: &[u8], depth: u32) -> Option<()> {
        let table = Table(program);
        let mut at = 0;
        while let Some(byte) = table.u8(at) {
            at += 1;
            let small = |at: usize| table.u8(at).map(f32::from);
            match byte {
                28 => {
                    self.stack.push(table.i16(at)?.into());
                    at += 2;
                }
                32..=246 => self.stack.push(f32::from(byte) - 139.0),
                247..=250 => {
                    self.stack.push((f32::from(byte) - 247.0) * 256.0 + small(at)? + 108.0);
                    at += 1;
                }
                251..=254 => {
                    self.stack.push((251.0 - f32::from(byte)) * 256.0 - small(at)? - 108.0);
                    at += 1;
                }
                255 => {
                    self.stack.push(table.u32(at)? as i32 as f32 / 65_536.0);
                    at += 4;
                }
                10 | 29 => {
                    let list = self.subroutines[usize::from(byte == 29)];
                    // The numbers are around zero, to be short.
                    let bias = if list.len() < 1240 { 107 } else if list.len() < 33_900 { 1131 } else { 32_768 };
                    let number = self.stack.pop()? as i32 + bias;
                    let range = list.get(usize::try_from(number).ok()?)?.clone();
                    if depth >= 10 {
                        return None;
                    }
                    let data = self.data;
                    self.run(data.get(range)?, depth + 1)?;
                }
                11 => return Some(()),
                14 => {
                    self.drop_width(self.stack.len() == 1 || self.stack.len() == 5);
                    return None;
                }
                19 | 20 => {
                    self.hint();
                    at += self.hints.div_ceil(8);
                }
                _ => {
                    self.left = self.left.checked_sub(1)?;
                    let second = if byte == 12 { table.u8(at)? } else { 0 };
                    at += usize::from(byte == 12);
                    self.draw(byte, second)?;
                    self.stack.clear();
                }
            }
            if self.stack.len() > 513 {
                return None;
            }
        }
        Some(())
    }

    fn draw(&mut self, operator: u8, second: u8) -> Option<()> {
        match operator {
            1 | 3 | 18 | 23 => {
                self.hint();
                return Some(());
            }
            21 => self.drop_width(self.stack.len() > 2),
            4 | 22 => self.drop_width(self.stack.len() > 1),
            _ => {}
        }
        let stack = std::mem::take(&mut self.stack);
        let is_drawing = !matches!(operator, 4 | 21 | 22);
        if is_drawing && !self.is_open {
            // Nothing can be drawn before it starts somewhere.
            self.go(0.0, 0.0);
        }
        match operator {
            4 => self.go(0.0, *stack.first()?),
            22 => self.go(*stack.first()?, 0.0),
            21 => self.go(*stack.first()?, *stack.get(1)?),
            5 => pairs(&stack).for_each(|d| self.line(d[0], d[1])),
            6 | 7 => {
                for (n, step) in stack.iter().enumerate() {
                    match (n % 2 == 0) == (operator == 6) {
                        true => self.line(*step, 0.0),
                        false => self.line(0.0, *step),
                    }
                }
            }
            8 => curves(&stack).for_each(|d| self.curve(d)),
            24 => {
                let (bends, line) = stack.split_at(stack.len().checked_sub(2)?);
                curves(bends).for_each(|d| self.curve(d));
                self.line(line[0], line[1]);
            }
            25 => {
                let (lines, bend) = stack.split_at(stack.len().checked_sub(6)?);
                pairs(lines).for_each(|d| self.line(d[0], d[1]));
                curves(bend).for_each(|d| self.curve(d));
            }
            26 | 27 => {
                let (mut side, rest) = if stack.len() % 4 == 1 { (stack[0], &stack[1..]) } else { (0.0, &stack[..]) };
                for d in rest.as_chunks::<4>().0 {
                    let side = std::mem::take(&mut side);
                    self.curve(match operator {
                        26 => [side, d[0], d[1], d[2], 0.0, d[3]],
                        _ => [d[0], side, d[1], d[2], d[3], 0.0],
                    });
                }
            }
            30 | 31 => {
                let count = stack.len() / 4;
                let last = if stack.len() % 4 == 1 { stack[stack.len() - 1] } else { 0.0 };
                for (n, d) in stack.as_chunks::<4>().0.iter().enumerate() {
                    let last = if n + 1 == count { last } else { 0.0 };
                    self.curve(match (n % 2 == 0) == (operator == 31) {
                        true => [d[0], 0.0, d[1], d[2], last, d[3]],
                        false => [0.0, d[0], d[1], d[2], d[3], last],
                    });
                }
            }
            12 => {
                let d = |n: usize| stack.get(n).copied().unwrap_or(0.0);
                match second {
                    34 => {
                        self.curve([d(0), 0.0, d(1), d(2), d(3), 0.0]);
                        self.curve([d(4), 0.0, d(5), -d(2), d(6), 0.0]);
                    }
                    35 => curves(&stack[..stack.len().min(12)]).for_each(|d| self.curve(d)),
                    36 => {
                        self.curve([d(0), d(1), d(2), d(3), d(4), 0.0]);
                        self.curve([d(5), 0.0, d(6), d(7), d(8), -(d(1) + d(3) + d(7))]);
                    }
                    37 => {
                        let across: f32 = [0, 2, 4, 6, 8].iter().map(|n| d(*n)).sum();
                        let up: f32 = [1, 3, 5, 7, 9].iter().map(|n| d(*n)).sum();
                        let end = if across.abs() > up.abs() { (d(10), -up) } else { (-across, d(10)) };
                        self.curve([d(0), d(1), d(2), d(3), d(4), d(5)]);
                        self.curve([d(6), d(7), d(8), d(9), end.0, end.1]);
                    }
                    // Sums that no font of today has.
                    _ => return None,
                }
            }
            _ => return None,
        }
        Some(())
    }
}

fn curves(numbers: &[f32]) -> impl Iterator<Item = [f32; 6]> + '_ {
    numbers.as_chunks().0.iter().copied()
}

fn pairs(numbers: &[f32]) -> impl Iterator<Item = &[f32; 2]> {
    numbers.as_chunks().0.iter()
}
