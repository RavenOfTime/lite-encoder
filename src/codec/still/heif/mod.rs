//! Photos of phones (`.heic`) and AVIF files: still pictures that are coded as a film
//! would be, with H.265, AV1 or H.264, in the boxes of MP4. ISO/IEC 23008-12.
//!
//! Large photos are a grid of tiles. A picture may also lie on others, be cropped,
//! turned or mirrored, and have a second one that says how much each pixel covers.
//! What comes out is the main picture as it should be shown. What the colours are
//! apart from the matrix is not looked at, as with every other file here.

mod boxes;
mod coded;
mod light;

use crate::codec::ffv1::Planar;
use crate::codec::frame_threads::thread_count;
use crate::filter::{Picture, PixelFormat, MAX_SIDE};
use crate::media::Colour;
use crate::Result;

use super::{check_size, finished};
use boxes::{damaged, Bytes, File, Property};

/// Pictures that are made of others that are made of others go no deeper.
const DEEPEST: usize = 6;
/// All pixels of all parts together. The largest picture has a quarter of that.
const MOST_PIXELS: u64 = 4 * MAX_SIDE as u64 * MAX_SIDE as u64;
/// What every part counts for at least, so that there can't be too many of them.
const LEAST_PIXELS: u64 = 1 << 12;
/// The largest picture to put others on: it takes only a few bytes to ask for one.
const MOST_CANVAS: u64 = 1 << 26;

/// Whether a file starts like one whose main picture is a still.
pub(super) fn is_heif(data: &[u8]) -> bool {
    boxes::is_heif(data)
}

pub(super) fn decode(data: &[u8]) -> Result<Picture> {
    let file = File::read(data)?;
    let mut maker = Maker { file, pixels_left: MOST_PIXELS };
    maker.shown(maker.file.primary, 0)
}

struct Maker<'a> {
    file: File<'a>,
    pixels_left: u64,
}

impl Maker<'_> {
    /// An item as it should be shown.
    fn shown(&mut self, id: u32, depth: usize) -> Result<Picture> {
        let mut picture = self.bare(id, depth)?;
        if let Some(alpha) = self.file.alpha_of(id) {
            let alpha = self.bare(alpha, depth)?;
            picture = with_alpha(&picture, &alpha, self.file.is_multiplied(id));
        }
        let changes: Vec<Property> = self.file.properties(id).collect();
        for change in changes {
            picture = changed(picture, change)?;
        }
        Ok(picture)
    }

    /// An item before it is cropped, turned and mirrored.
    fn bare(&mut self, id: u32, depth: usize) -> Result<Picture> {
        if depth > DEEPEST {
            return Err(damaged("pictures inside of pictures without an end"));
        }
        self.take_pixels(LEAST_PIXELS)?;
        let kind = self.file.item(id)?.kind;
        let parts = self.file.parts(id).to_vec();
        match &kind {
            b"grid" => self.grid(id, &parts, depth),
            b"iovl" => self.overlay(id, &parts, depth),
            b"iden" => {
                let &only = parts.first().ok_or_else(|| damaged("a picture without its original"))?;
                self.shown(only, depth + 1)
            }
            _ => {
                let (planar, colour) = self.coded(&[id])?.remove(0);
                Ok(light::picture(&planar, self.colour(id, colour)))
            }
        }
    }

    fn coded(&mut self, ids: &[u32]) -> Result<coded::Pictures> {
        for &id in ids {
            // What an item says about its size can be wrong, but then it is damaged.
            let size = self.file.property(id, b"ispe").and_then(|mut size| {
                size.u32().ok()?;
                Some(u64::from(size.u32().ok()?) * u64::from(size.u32().ok()?))
            });
            self.take_pixels(size.unwrap_or(0))?;
        }
        coded::decode(&self.file, ids, thread_count(0))
    }

    fn take_pixels(&mut self, count: u64) -> Result<()> {
        let left = self.pixels_left.checked_sub(count);
        self.pixels_left = left.ok_or_else(|| damaged("the parts are larger than any picture"))?;
        Ok(())
    }

    /// What the samples of an item mean: what the file says comes before what the
    /// codec says.
    fn colour(&self, id: u32, own: Colour) -> Colour {
        let all = self.file.properties(id).filter(|property| &property.kind == b"colr");
        let mut told = all.filter_map(|mut property| {
            let is_numbers = property.data.take(4).ok()? == b"nclx";
            let mut number = || property.data.u16().ok().map(|number| Colour::code(number.into()));
            let (primaries, transfer, matrix) = (number()?, number()?, number()?);
            let full_range = Some(property.data.u8().ok()? & 0x80 != 0);
            is_numbers.then_some(Colour { primaries, transfer, matrix, full_range })
        });
        let Some(told) = told.next() else { return own };
        if told.matrix == Colour::UNSPECIFIED { Colour { matrix: own.matrix, ..told } } else { told }
    }

    /// Tiles of the same size next to and below each other: 6.6.2.3.
    fn grid(&mut self, id: u32, parts: &[u32], depth: usize) -> Result<Picture> {
        let data = self.file.data(id)?;
        let mut data = Bytes(&data);
        data.u8()?;
        let bytes = if data.u8()? & 1 == 0 { 2 } else { 4 };
        let (rows, columns) = (usize::from(data.u8()?) + 1, usize::from(data.u8()?) + 1);
        let (width, height) = check_size("HEIF", data.number(bytes)?, data.number(bytes)?)?;
        let parts = parts.get(..rows * columns).ok_or_else(|| damaged("a grid without some of its tiles"))?;
        let is_plain = |&id: &u32| {
            let is_coded = self.file.item(id).is_ok_and(|item| coded::Kind::of(item.kind).is_some());
            is_coded && !self.file.properties(id).any(|property| is_change(property.kind))
        };
        // Together, so that the chroma of one goes on into the next.
        if parts.iter().all(is_plain) {
            let tiles = self.coded(parts)?;
            let colour = self.colour(id, self.colour(parts[0], tiles[0].1));
            let whole = joined(&tiles, columns, (width, height))?;
            return Ok(light::picture(&whole, colour));
        }
        let first = self.shown(parts[0], depth + 1)?;
        let (wide, high) = (first.width as usize, first.height as usize);
        if wide * columns < width || high * rows < height {
            return Err(damaged("the tiles don't fill the grid"));
        }
        let mut canvas = Canvas::new(width, height, [0, 0, 0, 255]);
        canvas.put(&first, 0, 0);
        for (n, &part) in parts.iter().enumerate().skip(1) {
            let tile = self.shown(part, depth + 1)?;
            canvas.put(&tile, (n % columns * wide) as i64, (n / columns * high) as i64);
        }
        Ok(canvas.finish())
    }

    /// Pictures on top of each other: 6.6.2.2.
    fn overlay(&mut self, id: u32, parts: &[u32], depth: usize) -> Result<Picture> {
        let data = self.file.data(id)?;
        let mut data = Bytes(&data);
        data.u8()?;
        let bytes = if data.u8()? & 1 == 0 { 2 } else { 4 };
        let mut fill = [0; 4];
        for sample in &mut fill {
            *sample = (data.u16()? >> 8) as u8;
        }
        let (width, height) = check_size("HEIF", data.number(bytes)?, data.number(bytes)?)?;
        let area = width as u64 * height as u64;
        self.take_pixels(area)?;
        if area > MOST_CANVAS {
            return Err(damaged("pictures on one that is too large"));
        }
        let mut canvas = Canvas::new(width, height, fill);
        for &part in parts {
            let mut place = || -> Result<i64> {
                let number = data.number(bytes)?;
                Ok(if bytes == 2 { i64::from(number as u16 as i16) } else { i64::from(number as u32 as i32) })
            };
            let (x, y) = (place()?, place()?);
            canvas.put(&self.shown(part, depth + 1)?, x, y);
        }
        Ok(canvas.finish())
    }
}

/// The tiles of a grid as one picture.
fn joined(tiles: &coded::Pictures, columns: usize, (width, height): (usize, usize)) -> Result<Planar> {
    let first = &tiles[0].0;
    let (wide, high) = (first.width as usize, first.height as usize);
    let (across, down) = first.layout.shifts(1);
    let is_like = |tile: &Planar| {
        (tile.width, tile.height, tile.layout, tile.bits) == (first.width, first.height, first.layout, first.bits)
    };
    if !tiles.iter().all(|(tile, _)| is_like(tile)) {
        return Err(damaged("the tiles of a grid are not alike"));
    }
    let rows = tiles.len() / columns;
    let is_even = |size: usize, shift: u32, count: usize| count == 1 || size.is_multiple_of(1 << shift);
    if wide * columns < width || high * rows < height || !is_even(wide, across, columns) || !is_even(high, down, rows) {
        return Err(damaged("the tiles don't fill the grid"));
    }
    let mut planes = Vec::new();
    for plane in 0..first.layout.planes() {
        let (all_wide, all_high) = first.layout.plane_size(plane, (width, height));
        let (tile_wide, tile_high) = first.layout.plane_size(plane, (wide, high));
        let mut samples = Vec::with_capacity(all_wide * all_high);
        for y in 0..all_high {
            let row = &tiles[y / tile_high * columns..][..columns];
            let mut left = all_wide;
            for (tile, _) in row {
                let count = left.min(tile_wide);
                samples.extend_from_slice(&tile.planes[plane][y % tile_high * tile_wide..][..count]);
                left -= count;
            }
        }
        planes.push(samples);
    }
    let (width, height) = (width as u32, height as u32);
    let Planar { pts, layout, bits, .. } = *first;
    Ok(Planar { pts, width, height, layout, bits, planes, concealed_macroblocks: 0 })
}

/// Pictures are put on this one after the other.
struct Canvas {
    width: usize,
    /// RGBA.
    pixels: Vec<[u8; 4]>,
}

impl Canvas {
    fn new(width: usize, height: usize, fill: [u8; 4]) -> Canvas {
        Canvas { width, pixels: vec![fill; width * height] }
    }

    /// Puts `picture` where `x` and `y` say, which may be partly outside.
    fn put(&mut self, picture: &Picture, x: i64, y: i64) {
        let step = channels(picture);
        let height = self.pixels.len() / self.width;
        let first = usize::try_from(-x).unwrap_or(0);
        for row in 0..picture.height as usize {
            let Some(line) = usize::try_from(y + row as i64).ok().filter(|&line| line < height) else {
                continue;
            };
            let from = usize::try_from(x).unwrap_or(0).min(self.width);
            let out = &mut self.pixels[line * self.width..][from..self.width];
            let pixels = picture.row(0, row).chunks_exact(step).skip(first);
            for (below, own) in out.iter_mut().zip(pixels) {
                *below = match *own {
                    [red, green, blue] => [red, green, blue, 255],
                    [red, green, blue, alpha] => over([red, green, blue], alpha, *below),
                    _ => [own[0], own[0], own[0], 255],
                };
            }
        }
    }

    fn finish(self) -> Picture {
        let height = self.pixels.len() / self.width;
        if self.pixels.iter().all(|pixel| pixel[3] == 255) {
            let samples = self.pixels.iter().flat_map(|&[red, green, blue, _]| [red, green, blue]);
            return finished(self.width, height, 3, samples.collect());
        }
        finished(self.width, height, 4, self.pixels.into_flattened())
    }
}

/// A pixel that covers `alpha` of 255 parts of another one.
fn over(own: [u8; 3], alpha: u8, below: [u8; 4]) -> [u8; 4] {
    let (alpha, other) = (u32::from(alpha), u32::from(below[3]));
    // How much of the one below shows, in 255 * 255 parts.
    let rest = other * (255 - alpha);
    let sum = alpha * 255 + rest;
    if sum == 0 {
        return [0; 4];
    }
    let mix = |own: u8, below: u8| {
        ((u32::from(own) * alpha * 255 + u32::from(below) * rest + sum / 2) / sum) as u8
    };
    let [red, green, blue] = [0, 1, 2].map(|n| mix(own[n], below[n]));
    [red, green, blue, ((sum + 127) / 255) as u8]
}

fn channels(picture: &Picture) -> usize {
    match picture.format {
        PixelFormat::Gray => 1,
        PixelFormat::Rgb24 => 3,
        _ => 4,
    }
}

/// `picture` in RGBA with how much it covers from the grey of `alpha`, which may have
/// another size.
fn with_alpha(picture: &Picture, alpha: &Picture, is_multiplied: bool) -> Picture {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let (step, alpha_step) = (channels(picture), channels(alpha));
    let mut samples = Vec::with_capacity(4 * width * height);
    for y in 0..height {
        let row = alpha.row(0, y * alpha.height as usize / height);
        for (x, pixel) in picture.row(0, y).chunks_exact(step).take(width).enumerate() {
            let alpha = row[x * alpha.width as usize / width * alpha_step];
            let [red, green, blue] = if step == 1 { [pixel[0]; 3] } else { [pixel[0], pixel[1], pixel[2]] };
            let whole = |sample: u8| match alpha {
                0 => 0,
                _ => ((u32::from(sample) * 255 + u32::from(alpha) / 2) / u32::from(alpha)).min(255) as u8,
            };
            let own = [red, green, blue];
            let [red, green, blue] = if is_multiplied { own.map(whole) } else { own };
            samples.extend([red, green, blue, alpha]);
        }
    }
    finished(width, height, 4, samples)
}

fn is_change(kind: [u8; 4]) -> bool {
    matches!(&kind, b"clap" | b"irot" | b"imir")
}

/// `picture` after one property, if it is one that changes how it lies.
fn changed(picture: Picture, change: Property) -> Result<Picture> {
    let mut data = change.data;
    let (width, height) = (picture.width as usize, picture.height as usize);
    match &change.kind {
        b"irot" => {
            let turns = data.u8()? & 3;
            // Against the clock.
            Ok(match turns {
                0 => picture,
                1 => arranged(&picture, height, width, |x, y| (width - 1 - y, x)),
                2 => arranged(&picture, width, height, |x, y| (width - 1 - x, height - 1 - y)),
                _ => arranged(&picture, height, width, |x, y| (y, height - 1 - x)),
            })
        }
        b"imir" => Ok(match data.u8()? & 1 {
            0 => arranged(&picture, width, height, |x, y| (x, height - 1 - y)),
            _ => arranged(&picture, width, height, |x, y| (width - 1 - x, y)),
        }),
        b"clap" => {
            let (x, wide, y, high) = clean_aperture(data, width as i64, height as i64)?;
            if (x, wide, y, high) == (0, width, 0, height) {
                return Ok(picture);
            }
            Ok(arranged(&picture, wide, high, |out_x, out_y| (x + out_x, y + out_y)))
        }
        _ => Ok(picture),
    }
}

/// The columns and rows that are to be seen: ISO/IEC 14496-12, 12.1.4. The size and how
/// far its middle is from that of the picture, all as fractions.
fn clean_aperture(mut data: Bytes, width: i64, height: i64) -> Result<(usize, usize, usize, usize)> {
    let mut fraction = || -> Result<(i64, i64)> {
        let (upper, lower) = (data.u32()? as i32, data.u32()? as i32);
        if lower <= 0 {
            return Err(damaged("a crop with a fraction of nothing"));
        }
        Ok((upper.into(), lower.into()))
    };
    let (wide, high, right, below) = (fraction()?, fraction()?, fraction()?, fraction()?);
    let part = |size: i64, (upper, lower): (i64, i64), (far, of): (i64, i64)| -> Result<(usize, usize)> {
        let own = upper / lower;
        // The middle of the picture, a step to the side, and back by half of the size.
        let start = far as f64 / of as f64 + (size - own) as f64 / 2.0;
        let start = start.round() as i64;
        let first = start.clamp(0, size);
        let end = start.saturating_add(own).clamp(0, size);
        if own <= 0 || end <= first {
            return Err(damaged("a crop that leaves nothing"));
        }
        Ok((first as usize, (end - first) as usize))
    };
    let ((x, wide), (y, high)) = (part(width, wide, right)?, part(height, high, below)?);
    Ok((x, wide, y, high))
}

/// A picture whose pixels come from where `from` says.
fn arranged(
    picture: &Picture,
    width: usize,
    height: usize,
    from: impl Fn(usize, usize) -> (usize, usize),
) -> Picture {
    let step = channels(picture);
    let (samples, stride) = (&picture.planes[0], picture.strides[0]);
    let mut out = Vec::with_capacity(width * height * step);
    for y in 0..height {
        for x in 0..width {
            let (x, y) = from(x, y);
            out.extend_from_slice(&samples[y * stride + x * step..][..step]);
        }
    }
    finished(width, height, step, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::jpeg::{self, JpegOptions, JpegPicture, Quality, Sampling, YuvKind};
    use crate::codec::deflate::Effort;

    fn boxed(kind: &[u8; 4], inside: &[&[u8]]) -> Vec<u8> {
        let inside = inside.concat();
        [&(inside.len() as u32 + 8).to_be_bytes()[..], kind, &inside].concat()
    }

    /// An item for a file: its number, its kind, its data, the places of its properties
    /// from 1 on, and what it is made of.
    struct Entry<'a>(u16, &'a [u8; 4], Vec<u8>, &'a [u8], &'a [u16]);

    /// A file with all data in the box of the items.
    fn file(primary: u16, entries: &[Entry], properties: &[Vec<u8>], ties: &[Vec<u8>]) -> Vec<u8> {
        let count = (entries.len() as u16).to_be_bytes();
        let (mut kinds, mut places, mut owners, mut data) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut parts = Vec::new();
        for Entry(id, kind, own, properties, made_of) in entries {
            let id = id.to_be_bytes();
            kinds.extend(boxed(b"infe", &[&[2, 0, 0, 0], &id, &[0, 0], *kind, &[0]]));
            let extent = [data.len() as u32, own.len() as u32].map(u32::to_be_bytes).concat();
            places.extend([&id[..], &[0, 1, 0, 0, 0, 1], &extent].concat());
            owners.extend([&id[..], &[properties.len() as u8], properties].concat());
            data.extend(own);
            if !made_of.is_empty() {
                parts.extend(tie(b"dimg", u16::from_be_bytes(id), made_of));
            }
        }
        let meta = boxed(b"meta", &[
            &[0; 4],
            &boxed(b"pitm", &[&[0; 4], &primary.to_be_bytes()]),
            &boxed(b"iinf", &[&[0; 4], &count, &kinds]),
            &boxed(b"iloc", &[&[1, 0, 0, 0, 0x44, 0], &count, &places]),
            &boxed(b"iprp", &[
                &boxed(b"ipco", &[&properties.concat()]),
                &boxed(b"ipma", &[&[0; 6], &count, &owners]),
            ]),
            &boxed(b"iref", &[&[0; 4], &parts, &ties.concat()]),
            &boxed(b"idat", &[&data]),
        ]);
        [boxed(b"ftyp", &[b"mif1\0\0\0\0mif1"]), meta].concat()
    }

    fn tie(kind: &[u8; 4], from: u16, to: &[u16]) -> Vec<u8> {
        let to: Vec<u8> = [&[to.len() as u16], to].concat().iter().flat_map(|n| n.to_be_bytes()).collect();
        boxed(kind, &[&from.to_be_bytes(), &to])
    }

    /// A JPEG of one colour, which comes out as it is but for rounding.
    fn plain(width: u32, height: u32, colour: [u8; 3]) -> Vec<u8> {
        let samples = colour.repeat((width * height) as usize);
        let picture = finished(width as usize, height as usize, 3, samples);
        let picture = JpegPicture::from_picture(&picture, YuvKind::JPEG, Sampling::S444).unwrap();
        let options = JpegOptions { quality: Quality::Percent(98), effort: Effort::Fast, restart_interval: 0 };
        jpeg::encode(&picture, &Default::default(), &options).unwrap()
    }

    /// What a pixel is, to the nearest of a few colours: `r`, `g`, `b`, `w`, `k`, and in
    /// capitals if it covers half of what is below it. `.` is one that can't be seen.
    fn letter(picture: &Picture, x: usize, y: usize) -> char {
        let step = channels(picture);
        let pixel = &picture.row(0, y)[x * step..][..step];
        let of = |n: usize| pixel[if step == 1 { 0 } else { n }] > 127;
        let letter = match (of(0), of(1), of(2)) {
            (true, false, false) => 'r',
            (false, true, false) => 'g',
            (false, false, true) => 'b',
            (true, true, true) => 'w',
            (false, false, false) => 'k',
            _ => '?',
        };
        match pixel.get(3) {
            Some(0) => '.',
            Some(..250) => letter.to_ascii_uppercase(),
            _ => letter,
        }
    }

    /// The middle of every square of 16 pixels.
    fn drawn(picture: &Picture) -> Vec<String> {
        let row = |y: u32| (0..picture.width / 16).map(|x| letter(picture, x as usize * 16 + 8, y as usize * 16 + 8)).collect();
        (0..picture.height / 16).map(row).collect()
    }

    const RED: [u8; 3] = [255, 0, 0];
    const GREEN: [u8; 3] = [0, 255, 0];
    const BLUE: [u8; 3] = [0, 0, 255];
    const WHITE: [u8; 3] = [255; 3];

    fn four_tiles(extra: Entry, properties: &[Vec<u8>], ties: &[Vec<u8>]) -> Vec<u8> {
        let tile = |id, colour| Entry(id, b"jpeg", plain(16, 16, colour), &[], &[]);
        let mut entries = vec![tile(1, RED), tile(2, GREEN), tile(3, BLUE), tile(4, WHITE)];
        let primary = extra.0;
        entries.push(extra);
        file(primary, &entries, properties, ties)
    }

    /// Two rows of two tiles, of which so many pixels are to be seen.
    fn grid(width: u16, height: u16) -> Vec<u8> {
        [&[0, 0, 1, 1][..], &width.to_be_bytes(), &height.to_be_bytes()].concat()
    }

    #[test]
    fn tiles_turned_mirrored_and_cropped() {
        let turn = |turns| boxed(b"irot", &[&[turns]]);
        let mirror = |axis| boxed(b"imir", &[&[axis]]);
        let crop = |numbers: [i32; 8]| boxed(b"clap", &[&numbers.map(i32::to_be_bytes).concat()]);
        for (change, expected) in [
            (vec![], &["rg", "bw"][..]),
            (vec![turn(1)], &["gw", "rb"]),
            (vec![turn(2)], &["wb", "gr"]),
            (vec![turn(3)], &["br", "wg"]),
            (vec![mirror(0)], &["bw", "rg"]),
            (vec![mirror(1)], &["gr", "wb"]),
            // In the order that they have in the file.
            (vec![turn(1), mirror(1)], &["wg", "br"]),
            (vec![mirror(1), turn(1)], &["rb", "gw"]),
            // The right half, whose middle is 8 to the right of that of the picture.
            (vec![crop([16, 1, 32, 1, 8, 1, 0, 1])], &["g", "w"]),
            (vec![crop([64, 2, 16, 1, 0, 1, -8, 1])], &["rg"]),
        ] {
            let places: Vec<u8> = (1..=change.len() as u8).collect();
            let grid = Entry(9, b"grid", grid(32, 32), &places, &[1, 2, 3, 4]);
            let picture = decode(&four_tiles(grid, &change, &[])).unwrap();
            assert_eq!(drawn(&picture), expected, "{places:?}");
        }
        let picture = decode(&four_tiles(Entry(9, b"grid", grid(17, 31), &[], &[1, 2, 3, 4]), &[], &[])).unwrap();
        assert_eq!((picture.width, picture.height), (17, 31));
        assert_eq!((letter(&picture, 16, 0), letter(&picture, 0, 30)), ('g', 'b'));
        for nothing in [crop([0, 1, 1, 1, 0, 1, 0, 1]), crop([8, 1, 8, 1, 900, 1, 0, 1]), crop([8, 0, 8, 1, 0, 1, 0, 1])] {
            assert!(decode(&four_tiles(Entry(9, b"grid", grid(32, 32), &[1], &[1, 2, 3, 4]), &[nothing], &[])).is_err());
        }
    }

    #[test]
    fn pictures_on_top_of_each_other() {
        let overlay = |fill: [u16; 4], places: [i16; 4]| {
            let size = [48_u16, 32].map(u16::to_be_bytes).concat();
            let places = places.map(i16::to_be_bytes).concat();
            [&[0, 0][..], &fill.map(u16::to_be_bytes).concat(), &size, &places].concat()
        };
        for (fill, places, expected) in [
            ([0, 0, 0, 65535], [0, 0, 16, 16], ["rkk", "kgk"]),
            ([65535; 4], [32, 0, 32, 0], ["wwg", "www"]),
            ([0; 4], [-16, 0, 0, 16], ["...", "g.."]),
        ] {
            let data = overlay(fill, places);
            let picture = decode(&four_tiles(Entry(9, b"iovl", data, &[], &[1, 2]), &[], &[])).unwrap();
            assert_eq!(drawn(&picture), expected);
        }
    }

    #[test]
    fn a_picture_that_says_what_it_covers() {
        let name = boxed(b"auxC", &[&[0; 4], b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0"]);
        let mask = |grey| Entry(9, b"jpeg", plain(16, 16, [grey; 3]), &[1], &[]);
        let ties = [tie(b"auxl", 9, &[1])];
        for (grey, expected) in [(0, "."), (128, "R"), (255, "r")] {
            let mut entries = vec![mask(grey), Entry(1, b"jpeg", plain(16, 16, RED), &[], &[])];
            entries.push(Entry(2, b"iden", Vec::new(), &[], &[1]));
            for primary in [1, 2] {
                let picture = decode(&file(primary, &entries, std::slice::from_ref(&name), &ties)).unwrap();
                assert_eq!(drawn(&picture), [expected]);
            }
        }
    }

    #[test]
    fn what_goes_round_in_circles_or_is_not_there() {
        let made = |id, of: &'static [u16]| Entry(id, b"iden", Vec::new(), &[], of);
        for entries in [
            vec![made(1, &[1])],
            vec![made(1, &[2]), made(2, &[1])],
            vec![made(1, &[5])],
            vec![made(1, &[])],
            // Without a limit this would take for ever.
            vec![Entry(1, b"grid", vec![0, 0, 15, 15, 0, 8, 0, 8], &[], &[1; 256])],
            vec![Entry(1, b"grid", grid(8, 8), &[], &[1, 1, 1, 1])],
            vec![Entry(1, b"grid", grid(0, 8), &[], &[2, 2, 2, 2]), Entry(2, b"jpeg", plain(8, 8, RED), &[], &[])],
            vec![Entry(1, b"grid", grid(40, 8), &[], &[2, 2, 2, 2]), Entry(2, b"jpeg", plain(8, 8, RED), &[], &[])],
            vec![Entry(1, b"grid", grid(8, 8), &[], &[2, 2, 2]), Entry(2, b"jpeg", plain(8, 8, RED), &[], &[])],
            vec![Entry(1, b"hvc1", vec![0; 20], &[], &[])],
            vec![Entry(1, b"vvc1", vec![0; 20], &[], &[])],
            vec![Entry(1, b"jpeg", vec![0; 20], &[], &[])],
        ] {
            assert!(decode(&file(1, &entries, &[], &[])).is_err());
        }
        let whole = four_tiles(Entry(9, b"grid", grid(32, 32), &[], &[1, 2, 3, 4]), &[], &[]);
        for length in 0..whole.len() {
            assert!(decode(&whole[..length]).is_err());
        }
    }
}
