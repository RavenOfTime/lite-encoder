//! Subtitles that are pictures: those of DVDs (`S_VOBSUB`) and of Blu-ray discs
//! (`S_HDMV/PGS`), as Matroska files have them.
//!
//! The first are described in "DVD-Video subpicture unit" notes that go around
//! since the first players for computers, the others in the patent application
//! US 2009/0185789. Both have a few colours for each picture, and rows in which
//! equal samples are counted.

use std::collections::HashMap;
use std::time::Duration;

use super::super::{to_rgb, Matrix, Picture, PixelFormat, Range, MAX_SIDE};
use crate::subtitle::{Format, SubtitleTrack};
use crate::{Error, Result};

/// Something to put on top of a film from some time on: a picture in RGB, and
/// how much each of its samples covers. Without one nothing is seen.
#[derive(Debug, Clone)]
pub struct Title {
    pub start: Duration,
    /// Its number in the track.
    cue: Option<usize>,
}

/// A track of such pictures.
#[derive(Debug, Clone)]
pub struct Titles {
    track: SubtitleTrack,
    size: (u32, u32),
    /// For DVDs the 16 colours of the film.
    colours: [[u8; 3]; 16],
    /// Whenever something else is seen, in the order of time.
    pub times: Vec<Title>,
}

/// A part of a picture: the corner, the size, and the number of a colour for
/// each sample.
struct Patch {
    corner: (usize, usize),
    size: (usize, usize),
    samples: Vec<u8>,
}

/// No picture has more parts, and no file of a film more objects for them.
const MOST_OBJECTS: usize = 4096;

fn damaged(what: &str) -> Error {
    Error::Decode(format!("a picture of subtitles has {what}"))
}

fn u16_at(data: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_be_bytes([*data.get(at)?, *data.get(at + 1)?])))
}

impl Titles {
    /// Whether the cues of a track in this format are pictures that can be read.
    pub fn can_read(format: &Format) -> bool {
        matches!(format, Format::Other(id) if id == "S_VOBSUB" || id == "S_HDMV/PGS")
    }

    /// Reads a track, and nothing of it that comes later than `until`.
    pub fn new(track: SubtitleTrack, until: Duration) -> Result<Self> {
        let is_dvd = match &track.format {
            Format::Other(id) if id == "S_VOBSUB" => true,
            Format::Other(id) if id == "S_HDMV/PGS" => false,
            format => return Err(Error::Spec(format!("{} subtitles are no pictures that can be read", format.name()))),
        };
        // Until somebody says so, this is the size of a DVD's film.
        let mut titles = Titles { size: (720, 576), colours: usual_colours(), times: Vec::new(), track };
        let nothing = Title { start: Duration::ZERO, cue: None };
        let ends = titles.track.ends();
        let mut times = vec![nothing.clone()];
        if is_dvd {
            titles.read_index();
            for (n, (cue, end)) in titles.track.cues.iter().zip(ends).enumerate() {
                let Some(shown) = unit(&cue.data).ok().map(|unit| unit.times) else { continue };
                let start = cue.start.saturating_add(shown[0]);
                // What is over later than the next one starts is over then.
                times.retain(|title: &Title| title.cue.is_some() || title.start <= start);
                times.push(Title { start, cue: Some(n) });
                // The picture knows best when it is over.
                let own = if shown[1] > shown[0] { cue.start.saturating_add(shown[1]) } else { end };
                times.push(Title { start: own, cue: None });
            }
        } else {
            let mut is_first = true;
            for (n, cue) in titles.track.cues.iter().enumerate() {
                for (kind, body) in segments(&cue.data) {
                    if kind != 0x16 {
                        continue;
                    }
                    let (Some(width), Some(height)) = (u16_at(body, 0), u16_at(body, 2)) else { continue };
                    if is_first && is_picture(width, height) {
                        (titles.size, is_first) = ((width as u32, height as u32), false);
                    }
                    let is_empty = body.get(10).is_none_or(|count| *count == 0);
                    times.push(Title { start: cue.start, cue: (!is_empty).then_some(n) });
                }
            }
        }
        times.sort_by_key(|title| title.start);
        times.retain(|title| title.start < until);
        // Where one ends as the next one starts, only that one counts.
        let mut kept: Vec<Title> = Vec::with_capacity(times.len());
        for title in times {
            match kept.last_mut() {
                Some(last) if last.start == title.start => {
                    if title.cue.is_some() || !is_dvd {
                        *last = title;
                    }
                }
                _ => kept.push(title),
            }
        }
        titles.times = kept;
        Ok(titles)
    }

    /// The size of all of its pictures.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// `size: 720x576` and `palette: 000000, 0000ff, ...`, as in the `.idx` file
    /// that such a track once was.
    fn read_index(&mut self) {
        let header = String::from_utf8_lossy(&self.track.header).into_owned();
        for line in header.lines() {
            let Some((name, value)) = line.split_once(':') else { continue };
            match name.trim() {
                "size" => {
                    let sides = value.trim().split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                    if let Some((width, height)) = sides.filter(|(w, h)| is_picture(*w, *h)) {
                        self.size = (width as u32, height as u32);
                    }
                }
                "palette" => {
                    let colours = value.split(',').filter_map(|colour| u32::from_str_radix(colour.trim(), 16).ok());
                    for (own, colour) in self.colours.iter_mut().zip(colours) {
                        *own = [(colour >> 16) as u8, (colour >> 8) as u8, colour as u8];
                    }
                }
                _ => {}
            }
        }
    }

    /// What is seen, in RGB, and how much it covers. A picture that is damaged is
    /// empty.
    pub fn draw(&self, title: &Title) -> Result<(Picture, Picture)> {
        let mut picture = Picture::new(PixelFormat::Gbrp, self.size.0, self.size.1)?;
        let mut alpha = Picture::new(PixelFormat::Gray, self.size.0, self.size.1)?;
        let Some(cue) = title.cue else {
            return Ok((picture, alpha));
        };
        let is_dvd = matches!(&self.track.format, Format::Other(id) if id == "S_VOBSUB");
        let drawn = if is_dvd { self.draw_unit(cue) } else { self.draw_segments(cue) };
        for (patch, colours) in drawn.unwrap_or_default() {
            let (width, height) = (self.size.0 as usize, self.size.1 as usize);
            for (n, row) in patch.samples.chunks_exact(patch.size.0.max(1)).enumerate() {
                let y = patch.corner.1 + n;
                if y >= height {
                    break;
                }
                for (x, index) in (patch.corner.0..width).zip(row) {
                    let [r, g, b, a] = colours[usize::from(*index)];
                    if a == 0 {
                        continue;
                    }
                    for (plane, value) in picture.planes.iter_mut().zip([g, b, r]) {
                        plane[y * width + x] = value;
                    }
                    alpha.planes[0][y * width + x] = a;
                }
            }
        }
        Ok((picture, alpha))
    }

    fn draw_unit(&self, cue: usize) -> Result<Vec<(Patch, Vec<[u8; 4]>)>> {
        let data = &self.track.cues[cue].data;
        let unit = unit(data)?;
        let samples = unit.samples(data)?;
        let mut colours = vec![[0; 4]; 256];
        for (n, colour) in colours.iter_mut().enumerate().take(4) {
            let [r, g, b] = self.colours[usize::from(unit.colours[n])];
            *colour = [r, g, b, unit.opacity[n] * 17];
        }
        let [left, _, top, _] = unit.sides;
        Ok(vec![(Patch { corner: (left, top), size: unit.size(), samples }, colours)])
    }

    /// The picture of a disc. Colours and parts can have come with an earlier one.
    fn draw_segments(&self, cue: usize) -> Result<Vec<(Patch, Vec<[u8; 4]>)>> {
        // Everything that counts comes with the start of an epoch.
        let is_start = |n: &usize| {
            let mut all = segments(&self.track.cues[*n].data);
            all.any(|(kind, body)| kind == 0x16 && body.get(7).is_some_and(|state| state & 0xc0 != 0))
        };
        let first = (0..=cue).rev().find(is_start).unwrap_or(0);
        let mut palettes: HashMap<u8, Vec<[u8; 4]>> = HashMap::new();
        let mut objects: HashMap<usize, Vec<u8>> = HashMap::new();
        let mut shown: &[u8] = &[];
        for earlier in &self.track.cues[first..=cue] {
            for (kind, body) in segments(&earlier.data) {
                match kind {
                    0x14 if body.len() >= 2 => {
                        let palette = palettes.entry(body[0]).or_insert_with(|| vec![[0; 4]; 256]);
                        for entry in body[2..].as_chunks::<5>().0 {
                            palette[usize::from(entry[0])] = [entry[1], entry[2], entry[3], entry[4]];
                        }
                    }
                    0x15 if body.len() >= 4 => {
                        let Some(number) = u16_at(body, 0) else { continue };
                        let is_first = body[3] & 0x80 != 0;
                        // The first part has the length of all in front.
                        let part = body.get(if is_first { 7 } else { 4 }..).unwrap_or_default();
                        if objects.len() < MOST_OBJECTS {
                            let object = objects.entry(number).or_default();
                            if is_first {
                                object.clear();
                            }
                            object.extend_from_slice(part);
                        }
                    }
                    0x16 => shown = body,
                    _ => {}
                }
            }
        }
        let head = shown.get(..11).ok_or_else(|| damaged("no list of its parts"))?;
        let mut colours = palettes.remove(&head[9]).unwrap_or_else(|| vec![[0; 4]; 256]);
        let matrix = if self.size.1 > 576 { Matrix::Bt709 } else { Matrix::Bt601 };
        in_rgb(&mut colours, matrix)?;
        let mut patches = Vec::new();
        let mut at = 11;
        for _ in 0..head[10] {
            let Some(entry) = shown.get(at..at + 8) else { break };
            let is_cut = entry[3] & 0x80 != 0;
            let number = |n: usize| u16_at(shown, at + n).unwrap_or(0);
            let object = objects.get(&number(0)).ok_or_else(|| damaged("a part that is missing"))?;
            let mut patch = unpacked(object)?;
            patch.corner = (number(4), number(6));
            if is_cut {
                let [left, top, width, height] = [8, 10, 12, 14].map(number);
                patch.cut(left, top, width, height);
            }
            patches.push((patch, colours.clone()));
            at += if is_cut { 16 } else { 8 };
        }
        Ok(patches)
    }
}

impl Patch {
    /// Leaves only a part of it, which stays where the corner is.
    fn cut(&mut self, left: usize, top: usize, width: usize, height: usize) {
        let (left, top) = (left.min(self.size.0), top.min(self.size.1));
        let (width, height) = (width.min(self.size.0 - left), height.min(self.size.1 - top));
        let rows = self.samples.chunks_exact(self.size.0.max(1)).skip(top).take(height);
        self.samples = rows.flat_map(|row| &row[left..left + width]).copied().collect();
        self.size = (width, height);
    }
}

fn is_picture(width: usize, height: usize) -> bool {
    let most = MAX_SIDE as usize;
    (1..=most).contains(&width) && (1..=most).contains(&height)
}

/// Greys, for a DVD without a list of colours.
fn usual_colours() -> [[u8; 3]; 16] {
    std::array::from_fn(|n| [n as u8 * 17; 3])
}

/// Turns Y, Cr, Cb and opacity into red, green, blue and opacity.
fn in_rgb(colours: &mut [[u8; 4]], matrix: Matrix) -> Result<()> {
    let mut row = Picture::new(PixelFormat::Yuv444p, colours.len() as u32, 1)?;
    for (n, [y, cr, cb, _]) in colours.iter().enumerate() {
        for (plane, value) in row.planes.iter_mut().zip([y, cb, cr]) {
            plane[n] = *value;
        }
    }
    let rgb = to_rgb(&row, matrix, Range::Limited)?;
    for (n, colour) in colours.iter_mut().enumerate() {
        *colour = [rgb.planes[2][n], rgb.planes[0][n], rgb.planes[1][n], colour[3]];
    }
    Ok(())
}

// ------------------------------------------------------------------ DVDs --

/// What the commands of a DVD's picture say.
#[derive(Debug, Clone, Default)]
struct Unit {
    /// After how long it is shown, and until when.
    times: [Duration; 2],
    /// For each of the four values of a sample one of the 16 colours, and how
    /// much it covers, from 0 to 15.
    colours: [u8; 4],
    opacity: [u8; 4],
    /// The first and the last column, and the first and the last row.
    sides: [usize; 4],
    /// Where the samples of even and of odd rows start.
    fields: [usize; 2],
}

fn unit(data: &[u8]) -> Result<Unit> {
    let mut unit = Unit::default();
    let mut at = u16_at(data, 2).ok_or_else(|| damaged("no commands"))?;
    let mut has_place = false;
    // Each block names the next one, and the last one itself.
    for _ in 0..64 {
        let (Some(delay), Some(next)) = (u16_at(data, at), u16_at(data, at + 2)) else { break };
        // Counted in 1024 ticks of a clock that has 90,000 in a second.
        let time = Duration::from_micros(delay as u64 * 1024 * 1000 / 90);
        let mut place = at + 4;
        while let Some(&command) = data.get(place) {
            let body = data.get(place + 1..).unwrap_or_default();
            let four = |at: usize| {
                let pair = [body.get(at).copied().unwrap_or(0), body.get(at + 1).copied().unwrap_or(0)];
                [pair[1] & 15, pair[1] >> 4, pair[0] & 15, pair[0] >> 4]
            };
            place += 1 + match command {
                0 | 1 => {
                    unit.times[0] = time;
                    0
                }
                2 => {
                    unit.times[1] = time;
                    0
                }
                3 => {
                    unit.colours = four(0);
                    2
                }
                4 => {
                    unit.opacity = four(0);
                    2
                }
                5 => {
                    let bytes = body.get(..6).ok_or_else(|| damaged("no place"))?;
                    let pair = |n: usize| {
                        let [a, b, c] = [0, 1, 2].map(|i| usize::from(bytes[n + i]));
                        [a << 4 | b >> 4, (b & 15) << 8 | c]
                    };
                    let ([left, right], [top, bottom]) = (pair(0), pair(3));
                    (unit.sides, has_place) = ([left, right, top, bottom], true);
                    6
                }
                6 => {
                    unit.fields = [0, 2].map(|n| u16_at(body, n).unwrap_or(0));
                    4
                }
                // Other colours for a part of it, which nobody uses.
                7 => u16_at(body, 0).unwrap_or(0).max(2),
                _ => break,
            };
        }
        if next <= at {
            break;
        }
        at = next;
    }
    let [left, right, top, bottom] = unit.sides;
    if !has_place || right < left || bottom < top {
        return Err(damaged("no place"));
    }
    Ok(unit)
}

impl Unit {
    fn size(&self) -> (usize, usize) {
        let [left, right, top, bottom] = self.sides;
        (right - left + 1, bottom - top + 1)
    }

    fn samples(&self, data: &[u8]) -> Result<Vec<u8>> {
        let (width, height) = self.size();
        let mut samples = vec![0; width * height];
        // Counted in halves of a byte.
        let mut places = self.fields.map(|field| 2 * field);
        for (y, row) in samples.chunks_exact_mut(width).enumerate() {
            let place = &mut places[y % 2];
            let mut four = || {
                let byte = data.get(*place / 2).copied()?;
                let bits = if place.is_multiple_of(2) { byte >> 4 } else { byte & 15 };
                *place += 1;
                Some(usize::from(bits))
            };
            let mut x = 0;
            while x < width {
                // As many halves as it takes for a number that is not too small.
                let mut code = 0;
                for least in [4, 16, 64, 0] {
                    let Some(bits) = four() else { return Ok(samples) };
                    code = code << 4 | bits;
                    if code >= least {
                        break;
                    }
                }
                let count = if code < 4 { width } else { code >> 2 };
                let end = (x + count).min(width);
                row[x..end].fill((code & 3) as u8);
                x = end;
            }
            *place = place.next_multiple_of(2);
        }
        Ok(samples)
    }
}

// --------------------------------------------------------- Blu-ray discs --

/// The parts of a cue: what each is, and what is in it.
fn segments(data: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    let mut rest = data;
    std::iter::from_fn(move || {
        let size = u16_at(rest, 1)?;
        let body = rest.get(3..3 + size)?;
        let kind = rest[0];
        rest = &rest[3 + size..];
        Some((kind, body))
    })
}

/// A part of a picture, from its size and its counted samples.
fn unpacked(data: &[u8]) -> Result<Patch> {
    let sides = u16_at(data, 0).zip(u16_at(data, 2));
    let (width, height) = sides.filter(|(w, h)| is_picture(*w, *h)).ok_or_else(|| damaged("a part without a size"))?;
    let mut samples = vec![0; width * height];
    let mut bytes = data[4..].iter().copied().map(usize::from);
    let (mut x, mut y) = (0, 0);
    while let Some(first) = bytes.next() {
        let (count, colour) = if first != 0 {
            (1, first)
        } else {
            let Some(second) = bytes.next() else { break };
            if second == 0 {
                (x, y) = (0, y + 1);
                continue;
            }
            let mut count = second & 63;
            if second & 64 != 0 {
                count = count << 8 | bytes.next().unwrap_or(0);
            }
            (count, if second & 128 != 0 { bytes.next().unwrap_or(0) } else { 0 })
        };
        if y >= height {
            break;
        }
        let end = (x + count).min(width);
        samples[y * width + x..y * width + end].fill(colour as u8);
        x = end;
    }
    Ok(Patch { corner: (0, 0), size: (width, height), samples })
}
