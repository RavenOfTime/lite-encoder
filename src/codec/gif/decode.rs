//! Reading GIF files.

use std::time::Duration;

use super::lzw::expand;
use super::{GifFrame, MOST_PIXELS};
use crate::filter::{Picture, PixelFormat, MAX_SIDE};
use crate::media::PixelAspect;
use crate::{Error, Result};

/// The delay, in hundredths of a second, of a picture that has none. Without
/// one it would never be seen. ffmpeg takes the same.
const USUAL_DELAY: u16 = 10;

/// Reads the pictures of a GIF file one after another, each as it is seen:
/// drawn over what the ones before it left. Where nothing was drawn it is
/// transparent.
#[derive(Debug, Clone)]
pub struct GifReader<'a> {
    data: &'a [u8],
    at: usize,
    width: usize,
    height: usize,
    global_colours: Option<&'a [[u8; 3]]>,
    pixel_aspect: Option<PixelAspect>,
    plays: u32,
    /// The canvas, four bytes for each pixel.
    canvas: Vec<[u8; 4]>,
    /// What to do to the canvas before the next picture.
    disposal: Disposal,
    start: Duration,
    is_over: bool,
}

/// Clause 23.
#[derive(Debug, Clone)]
enum Disposal {
    Keep,
    /// Clear this rectangle.
    Clear(Area),
    /// Put back what was there.
    Restore(Area, Vec<[u8; 4]>),
}

/// A part of the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Area {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

/// The graphic control extension in front of a picture (clause 23).
#[derive(Debug, Clone, Copy, Default)]
struct Control {
    disposal: u8,
    /// Hundredths of a second.
    delay: u16,
    transparent: Option<u8>,
}

/// A table of colours at the start of `data`, for the packed fields of a
/// descriptor (clauses 19 and 21).
fn colours(data: &[u8], fields: u8) -> Option<(Option<&[[u8; 3]]>, usize)> {
    if fields & 0x80 == 0 {
        return Some((None, 0));
    }
    let size = 3 << ((fields & 7) + 1);
    Some((Some(data.get(..size)?.as_chunks().0), size))
}

impl<'a> GifReader<'a> {
    /// Read the start of a file, up to its first picture.
    pub fn new(data: &'a [u8]) -> Result<GifReader<'a>> {
        let error = |text: &str| Error::Decode(format!("GIF: {text}"));
        let rest = data.strip_prefix(b"GIF87a").or_else(|| data.strip_prefix(b"GIF89a"));
        let rest = rest.ok_or_else(|| error("not a GIF file"))?;
        let (screen, rest) = rest.split_first_chunk::<7>().ok_or_else(|| error("cut off"))?;
        let &[w0, w1, h0, h1, fields, _, aspect] = screen;
        let (global_colours, size) =
            colours(rest, fields).ok_or_else(|| error("the colours are cut off"))?;
        let mut reader = GifReader {
            data,
            at: data.len() - rest.len() + size,
            width: u16::from_le_bytes([w0, w1]).into(),
            height: u16::from_le_bytes([h0, h1]).into(),
            global_colours,
            // Clause 18: (aspect + 15) / 64, or not given.
            pixel_aspect: match aspect {
                0 => None,
                _ => PixelAspect::new(u64::from(aspect) + 15, 64),
            },
            plays: 1,
            canvas: Vec::new(),
            disposal: Disposal::Keep,
            start: Duration::ZERO,
            is_over: false,
        };
        reader.look_ahead();
        let sides = 1..=MAX_SIDE as usize;
        if !sides.contains(&reader.width) || !sides.contains(&reader.height) {
            return Err(error("a picture without a size, or larger than is possible"));
        }
        if reader.width * reader.height > MOST_PIXELS {
            return Err(error("the picture is too large"));
        }
        Ok(reader)
    }

    pub fn width(&self) -> u32 {
        self.width as u32
    }

    pub fn height(&self) -> u32 {
        self.height as u32
    }

    /// How often to show the whole, or 0 for without end.
    pub fn plays(&self) -> u32 {
        self.plays
    }

    pub fn pixel_aspect(&self) -> Option<PixelAspect> {
        self.pixel_aspect
    }

    /// Find what stands in front of the first picture: how often to play, and
    /// the size where the header has none.
    fn look_ahead(&mut self) {
        let mut at = self.at;
        loop {
            match self.data.get(at) {
                Some(0x21) => {
                    let body = &self.data[at + 1..];
                    // The application extension that Netscape made up: a
                    // block of three bytes, 1 and the repeats.
                    if let Some([3, 1, low, high]) = body
                        .strip_prefix(b"\xFF\x0BNETSCAPE2.0")
                        .or_else(|| body.strip_prefix(b"\xFF\x0BANIMEXTS1.0"))
                        .and_then(|rest| rest.first_chunk())
                    {
                        let repeats = u16::from_le_bytes([*low, *high]);
                        self.plays = if repeats == 0 { 0 } else { u32::from(repeats) + 1 };
                    }
                    at = self.after_blocks(at + 2);
                }
                Some(0x2C) => {
                    let place = self.data[at + 1..].first_chunk::<8>();
                    if let (Some(place), true) = (place, self.width == 0 || self.height == 0) {
                        let number = |i: usize| {
                            usize::from(u16::from_le_bytes([place[i], place[i + 1]]))
                        };
                        (self.width, self.height) = (number(0) + number(4), number(2) + number(6));
                    }
                    return;
                }
                Some(0) => at += 1,
                _ => return,
            }
        }
    }

    /// The place behind the data blocks that start here (clause 15).
    fn after_blocks(&self, mut at: usize) -> usize {
        while let Some(&size) = self.data.get(at) {
            at += 1 + usize::from(size);
            if size == 0 {
                break;
            }
        }
        at.min(self.data.len())
    }

    /// The bytes in the data blocks that start here.
    fn blocks(&self, mut at: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        while let Some(&size) = self.data.get(at) {
            let end = (at + 1 + usize::from(size)).min(self.data.len());
            bytes.extend_from_slice(&self.data[at + 1..end]);
            at = end;
            if size == 0 {
                break;
            }
        }
        bytes
    }

    /// The next picture, or nothing after the last. A file that breaks off
    /// ends there; an error is one in the first picture.
    pub fn next_frame(&mut self) -> Result<Option<GifFrame>> {
        let mut control = Control::default();
        while !self.is_over {
            let kind = self.data.get(self.at).copied();
            self.at += 1;
            match kind {
                Some(0x21) => {
                    let body = self.data.get(self.at..).unwrap_or_default();
                    if let Some(&[0xF9, 4, fields, low, high, index]) = body.first_chunk() {
                        control = Control {
                            disposal: fields >> 2 & 7,
                            delay: u16::from_le_bytes([low, high]),
                            transparent: (fields & 1 == 1).then_some(index),
                        };
                    }
                    self.at = self.after_blocks(self.at + 1);
                }
                Some(0x2C) => match self.picture(control) {
                    Some(frame) => return Ok(Some(frame)),
                    None => self.is_over = true,
                },
                // Some files have a zero too many between two blocks.
                Some(0) => {}
                // The trailer, the end of the data, or something else.
                _ => self.is_over = true,
            }
        }
        if self.canvas.is_empty() {
            return Err(Error::Decode("GIF: no whole picture".into()));
        }
        Ok(None)
    }

    /// Draw the picture whose descriptor is next (clause 20).
    fn picture(&mut self, control: Control) -> Option<GifFrame> {
        let data = self.data;
        let (descriptor, rest) = data.get(self.at..)?.split_first_chunk::<9>()?;
        let number = |i: usize| usize::from(u16::from_le_bytes([descriptor[i], descriptor[i + 1]]));
        let own = Area { left: number(0), top: number(2), width: number(4), height: number(6) };
        let fields = descriptor[8];
        let (local, size) = colours(rest, fields)?;
        let table = local.or(self.global_colours)?;
        let codes = self.at + 9 + size;
        let &first_size = data.get(codes)?;
        if !(1..=8).contains(&first_size) || own.width * own.height > MOST_PIXELS {
            return None;
        }
        self.at = self.after_blocks(codes + 1);
        let samples =
            expand(&self.blocks(codes + 1), first_size.into(), own.width * own.height);

        if self.canvas.is_empty() {
            self.canvas = vec![[0; 4]; self.width * self.height];
        }
        self.dispose();
        // The part of the picture that is on the canvas.
        let area = Area {
            left: own.left.min(self.width),
            top: own.top.min(self.height),
            width: own.width.min(self.width.saturating_sub(own.left)),
            height: own.height.min(self.height.saturating_sub(own.top)),
        };
        self.disposal = match control.disposal {
            2 => Disposal::Clear(area),
            3 => {
                let rows = area.rows(self.width).flat_map(|row| &self.canvas[row]);
                Disposal::Restore(area, rows.copied().collect())
            }
            _ => Disposal::Keep,
        };
        // An index past the end of the table has no colour, and draws nothing.
        let palette: [Option<[u8; 4]>; 256] = std::array::from_fn(|i| {
            let is_drawn = control.transparent.map(usize::from) != Some(i);
            table.get(i).filter(|_| is_drawn).map(|&[r, g, b]| [r, g, b, 255])
        });
        let rows = samples.chunks(own.width.max(1)).zip(row_order(own.height, fields & 0x40 != 0));
        for (row, y) in rows.filter(|&(_, y)| y < area.height) {
            let start = (area.top + y) * self.width + area.left;
            let canvas = &mut self.canvas[start..start + area.width];
            for (pixel, &sample) in canvas.iter_mut().zip(row) {
                if let Some(colour) = palette[usize::from(sample)] {
                    *pixel = colour;
                }
            }
        }

        let delay = if control.delay == 0 { USUAL_DELAY } else { control.delay };
        let delay = Duration::from_millis(10 * u64::from(delay));
        let start = self.start;
        self.start += delay;
        let picture = Picture {
            format: PixelFormat::Rgba,
            width: self.width as u32,
            height: self.height as u32,
            planes: vec![self.canvas.as_flattened().to_vec()],
            strides: vec![4 * self.width],
        };
        Some(GifFrame { picture, start, delay })
    }

    /// Do what the picture before asked for.
    fn dispose(&mut self) {
        match std::mem::replace(&mut self.disposal, Disposal::Keep) {
            Disposal::Keep => {}
            // The background is transparent, whatever colour the file names:
            // no program shows that one.
            Disposal::Clear(area) => {
                area.rows(self.width).for_each(|row| self.canvas[row].fill([0; 4]));
            }
            Disposal::Restore(area, before) => {
                let rows = before.chunks(area.width.max(1));
                for (row, before) in area.rows(self.width).zip(rows) {
                    self.canvas[row].copy_from_slice(before);
                }
            }
        }
    }
}

impl Area {
    /// Where its rows are on a canvas of this width.
    fn rows(self, canvas: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        (self.top..self.top + self.height).map(move |y| {
            let start = y * canvas + self.left;
            start..start + self.width
        })
    }
}

/// The order in which the rows of a picture are stored (Appendix E).
fn row_order(height: usize, is_interlaced: bool) -> impl Iterator<Item = usize> {
    let passes: &[(usize, usize)] =
        if is_interlaced { &[(0, 8), (4, 8), (2, 4), (1, 2)] } else { &[(0, 1)] };
    passes.iter().flat_map(move |&(first, step)| (first..height).step_by(step))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interlaced_rows_have_the_order_of_the_appendix() {
        let order: Vec<usize> = row_order(20, true).collect();
        assert_eq!(order[..11], [0, 8, 16, 4, 12, 2, 6, 10, 14, 18, 1]);
        assert_eq!(order.len(), 20);
        assert_eq!(row_order(3, true).collect::<Vec<_>>(), [0, 2, 1]);
        assert_eq!(row_order(3, false).collect::<Vec<_>>(), [0, 1, 2]);
    }
}
