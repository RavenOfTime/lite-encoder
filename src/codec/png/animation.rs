//! The pictures of an animated PNG (clauses 4.9 and 11.3.6). Each frame
//! changes a part of the canvas, and what is given out is the whole canvas
//! after that.

use std::time::Duration;

use super::chunks::Chunk;
use super::decode::{broken, joined, PngReader};
use super::{Layout, PngPicture};
use crate::Result;

/// One picture of an animated PNG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimationFrame {
    /// The whole canvas, always with alpha: what no frame has drawn on is
    /// transparent.
    pub picture: PngPicture,
    /// When to show it, counted from the first one.
    pub start: Duration,
    /// How long to show it. 0 is as short as possible.
    pub delay: Duration,
}

/// A part of the canvas, in pixels.
#[derive(Debug, Clone, Copy)]
struct Region {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

/// What happens to a frame's part of the canvas after its time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Disposal {
    Keep,
    Clear,
    Restore,
}

/// An `fcTL` chunk (clause 11.3.6.2).
struct Control {
    region: Region,
    delay: Duration,
    disposal: Disposal,
    /// Blend the frame over what is there, rather than replace that.
    is_over: bool,
}

pub(super) struct Canvas {
    /// RGBA.
    samples: Vec<u8>,
    width: usize,
    /// Bytes of a pixel.
    pixel: usize,
    /// What to do before the next frame. `saved` has the old contents of the
    /// region for [`Disposal::Restore`].
    pending: Option<(Region, Disposal)>,
    saved: Vec<u8>,
    /// Frames shown, and their time.
    shown: u32,
    time: Duration,
    /// The next sequence number (clause 4.9.2).
    sequence: u32,
}

impl<'a> PngReader<'a> {
    /// The next picture of the animation, or `None` after the last one and for
    /// a file without an animation.
    pub fn next_frame(&mut self) -> Result<Option<AnimationFrame>> {
        let Some((frames, _)) = self.animation else { return Ok(None) };
        let (width, height) = self.format.size();
        let pixel = Layout::Rgba.channels() * usize::from(self.format.depth() / 8);
        let mut canvas = self.canvas.take().unwrap_or_else(|| Canvas {
            samples: vec![0; width as usize * height as usize * pixel],
            width: width as usize,
            pixel,
            pending: None,
            saved: Vec::new(),
            shown: 0,
            time: Duration::ZERO,
            sequence: 0,
        });
        if canvas.shown == frames {
            self.canvas = Some(canvas);
            return Ok(None);
        }

        let (control, parts) = self.next_parts(&mut canvas.sequence)?;
        let region = control.region;
        let frame = self.format.decode(region.width as u32, region.height as u32, &joined(&parts))?;
        canvas.dispose();
        canvas.draw(&frame, &control);
        let picture = PngPicture {
            width,
            height,
            layout: Layout::Rgba,
            depth: self.format.depth(),
            samples: canvas.samples.clone(),
        };
        let (start, delay) = (canvas.time, control.delay);
        canvas.time += delay;
        canvas.shown += 1;
        self.canvas = Some(canvas);
        Ok(Some(AnimationFrame { picture, start, delay }))
    }

    /// The next `fcTL` chunk and the data after it.
    fn next_parts(&mut self, sequence: &mut u32) -> Result<(Control, Vec<&'a [u8]>)> {
        let mut in_turn = |data: &[u8]| {
            let is_next = data.starts_with(&sequence.to_be_bytes());
            *sequence += 1;
            if is_next { Ok(()) } else { Err(broken("the parts of the animation are out of order")) }
        };
        // A still picture without an `fcTL` chunk is not a part of it.
        let control = loop {
            let chunk = match self.next.take() {
                Some(chunk) => Some(chunk),
                None => self.chunks.next()?,
            };
            match chunk {
                Some(Chunk { kind: [b'f', b'c', b'T', b'L'], data }) => {
                    in_turn(data)?;
                    break Control::parse(data, self.format.size())?;
                }
                Some(chunk) if &chunk.kind != b"IEND" => {}
                _ => return Err(broken("the animation has too few pictures")),
            }
        };
        let mut parts = Vec::new();
        while let Some(chunk) = self.chunks.next()? {
            match &chunk.kind {
                b"IDAT" => parts.push(chunk.data),
                b"fdAT" => {
                    in_turn(chunk.data)?;
                    parts.push(&chunk.data[4..]);
                }
                b"fcTL" | b"IEND" => {
                    self.next = Some(chunk);
                    break;
                }
                _ => {}
            }
        }
        Ok((control, parts))
    }
}

impl Control {
    fn parse(data: &[u8], (width, height): (u32, u32)) -> Result<Control> {
        let (numbers, rest) = data.as_chunks::<4>();
        let (&[_, w, h, x, y, [n0, n1, d0, d1]], &[disposal, blend]) = (numbers, rest) else {
            return Err(broken("the fcTL chunk has a wrong size"));
        };
        let [w, h, x, y] = [w, h, x, y].map(u32::from_be_bytes);
        let is_inside = |start: u32, size: u32, whole: u32| {
            size > 0 && start.checked_add(size).is_some_and(|end| end <= whole)
        };
        if !is_inside(x, w, width) || !is_inside(y, h, height) {
            return Err(broken("a frame lies outside of the picture"));
        }
        let disposal = match disposal {
            0 => Disposal::Keep,
            1 => Disposal::Clear,
            2 => Disposal::Restore,
            _ => return Err(broken("an unknown way to dispose of a frame")),
        };
        if blend > 1 {
            return Err(broken("an unknown way to blend a frame"));
        }
        let (numerator, denominator) = (u16::from_be_bytes([n0, n1]), u16::from_be_bytes([d0, d1]));
        let denominator = if denominator == 0 { 100 } else { denominator };
        let nanoseconds = u64::from(numerator) * 1_000_000_000 / u64::from(denominator);
        Ok(Control {
            region: Region {
                x: x as usize,
                y: y as usize,
                width: w as usize,
                height: h as usize,
            },
            delay: Duration::from_nanos(nanoseconds),
            disposal,
            is_over: blend == 1,
        })
    }
}

impl Canvas {
    /// The bytes of each row of a region.
    fn rows(&mut self, region: Region) -> impl Iterator<Item = &mut [u8]> {
        let (row, pixel) = (self.width * self.pixel, self.pixel);
        let columns = region.x * pixel..(region.x + region.width) * pixel;
        let rows = self.samples.chunks_exact_mut(row).skip(region.y).take(region.height);
        rows.map(move |row| &mut row[columns.clone()])
    }

    /// Do what the last frame asked to be done after its time.
    fn dispose(&mut self) {
        match self.pending.take() {
            None | Some((_, Disposal::Keep)) => {}
            Some((region, Disposal::Clear)) => self.rows(region).for_each(|row| row.fill(0)),
            Some((region, Disposal::Restore)) => {
                let saved = std::mem::take(&mut self.saved);
                let rows = saved.chunks_exact(region.width * self.pixel);
                for (row, saved) in self.rows(region).zip(rows) {
                    row.copy_from_slice(saved);
                }
                self.saved = saved;
            }
        }
    }

    fn draw(&mut self, frame: &PngPicture, control: &Control) {
        let region = control.region;
        if control.disposal == Disposal::Restore {
            let mut saved = std::mem::take(&mut self.saved);
            saved.clear();
            self.rows(region).for_each(|row| saved.extend_from_slice(row));
            self.saved = saved;
        }
        self.pending = Some((region, control.disposal));
        let is_over = control.is_over && matches!(frame.layout, Layout::Rgba | Layout::GrayAlpha);
        let source = frame.samples.chunks_exact(frame.row_size());
        let is_wide = frame.depth == 16;
        for (row, source) in self.rows(region).zip(source) {
            if is_wide {
                let source = source.as_chunks::<2>().0;
                draw_row::<2>(row.as_chunks_mut().0, source, frame.layout, is_over);
            } else {
                let source = source.as_chunks::<1>().0;
                draw_row::<1>(row.as_chunks_mut().0, source, frame.layout, is_over);
            }
        }
    }
}

/// Draw a row on RGBA pixels. A sample has `BYTES` bytes, the low one first.
fn draw_row<const BYTES: usize>(
    row: &mut [[u8; BYTES]],
    source: &[[u8; BYTES]],
    layout: Layout,
    is_over: bool,
) {
    let opaque = [255; BYTES];
    let pixels = source.chunks_exact(layout.channels()).map(|pixel| match *pixel {
        [gray] => [gray, gray, gray, opaque],
        [gray, alpha] => [gray, gray, gray, alpha],
        [r, g, b] => [r, g, b, opaque],
        [r, g, b, alpha] => [r, g, b, alpha],
        _ => unreachable!("a pixel has one to four channels"),
    });
    for (place, pixel) in row.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
        *place = if is_over { over(pixel, *place) } else { pixel };
    }
}

/// Clause 13.16 for a background that may be transparent too: each pixel
/// counts as much as is seen of it.
fn over<const BYTES: usize>(top: [[u8; BYTES]; 4], below: [[u8; BYTES]; 4]) -> [[u8; BYTES]; 4] {
    let most = (1u64 << (8 * BYTES)) - 1;
    let value = |sample: [u8; BYTES]| {
        sample.iter().rev().fold(0u64, |value, &byte| value << 8 | u64::from(byte))
    };
    let (alpha, alpha_below) = (value(top[3]), value(below[3]));
    if alpha == most || alpha_below == 0 {
        return top;
    }
    if alpha == 0 {
        return below;
    }
    // Both shares, and the new alpha, times `most`.
    let (share, share_below) = (alpha * most, alpha_below * (most - alpha));
    let whole = share + share_below;
    let bytes = |value: u64| std::array::from_fn(|i| (value >> (8 * i)) as u8);
    std::array::from_fn(|i| {
        if i == 3 {
            return bytes((whole + most / 2) / most);
        }
        bytes((value(top[i]) * share + value(below[i]) * share_below + whole / 2) / whole)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn over_weighs_both_pixels() {
        let top = [[200], [100], [0], [128]];
        assert_eq!(over(top, [[7], [7], [7], [0]]), top);
        assert_eq!(over([[1], [2], [3], [0]], top), top);
        assert_eq!(over([[1], [2], [3], [255]], top), [[1], [2], [3], [255]]);
        // 128/255 of the first and the rest of the second.
        assert_eq!(over(top, [[100], [100], [255], [255]]), [[150], [100], [127], [255]]);
        // Half over half shows three quarters, two of three from the top.
        assert_eq!(over(top, [[50], [100], [90], [128]]), [[150], [100], [30], [192]]);
        let wide = |value: u16| value.to_le_bytes();
        let half = [wide(40_000), wide(0), wide(65_535), wide(32_768)];
        let below = [wide(20_000), wide(0), wide(0), wide(65_535)];
        assert_eq!(over(half, below), [wide(30_000), wide(0), wide(32_768), wide(65_535)]);
    }
}
