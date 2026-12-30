//! Lossy pictures: a key frame of VP8 (section 2.5), and their alpha next to it
//! without any loss (section 2.7.1.2).

use super::animate::changed;
use super::encode::encode_body;
use super::{add_chunk, to_pixels, Effort};
use crate::codec::jpeg::YuvKind;
use crate::codec::vp8_encode::{encode_key_frame, quantizer_for, KeyFrameOptions, Source};
use crate::filter::{Matrix, Picture, PixelFormat, Range};
use crate::{Error, Result};

/// A picture in 4:2:0 and the limited range of BT.601, which is all that a lossy
/// file can have.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Planes {
    pub width: usize,
    pub height: usize,
    planes: [Vec<u8>; 3],
    /// How much each pixel covers, unless all of them cover all.
    alpha: Option<Vec<u8>>,
    /// The macroblocks of which nothing is ever seen, if there are any.
    hidden: Option<Vec<bool>>,
}

/// Whether [`Planes::new`] can take such a picture. Others have to be in RGB.
pub fn can_take(format: PixelFormat, kind: YuvKind) -> bool {
    match format {
        PixelFormat::Rgb24 | PixelFormat::Rgba | PixelFormat::Bgra => true,
        PixelFormat::Yuv420p => kind.matrix == Matrix::Bt601,
        PixelFormat::Gray => kind.range == Range::Full,
        _ => false,
    }
}

/// Weights of red, green and blue in the samples, times 2^16 (BT.601, with 219 steps
/// for luma and 224 for chroma).
const LUMA: [i32; 3] = [16_829, 33_039, 6_416];
const BLUE: [i32; 3] = [-9_714, -19_070, 28_784];
const RED: [i32; 3] = [28_784, -24_103, -4_681];

impl Planes {
    pub fn new(picture: &Picture, kind: YuvKind) -> Result<Self> {
        if !can_take(picture.format, kind) {
            return Err(Error::Spec(format!("lossy WebP cannot hold {}", picture.format.name())));
        }
        let (width, height) = (picture.width as usize, picture.height as usize);
        if picture.format != PixelFormat::Yuv420p {
            return Ok(Self::of_pixels(&to_pixels(picture)?, width));
        }
        let raw = picture.to_raw()?;
        let (luma, chroma) = raw.split_at(width * height);
        let (blue, red) = chroma.split_at(chroma.len() / 2);
        let mut planes = [luma, blue, red].map(<[u8]>::to_vec);
        if kind.range == Range::Full {
            let [luma, blue, red] = &mut planes;
            let limited = |samples: &mut [u8], span: u32, zero: u8, middle: u32| {
                let table: [u8; 256] = std::array::from_fn(|x| {
                    let x = (x as u32 * span + 127 + middle * (255 - span)) / 255;
                    x as u8 + zero
                });
                samples.iter_mut().for_each(|sample| *sample = table[usize::from(*sample)]);
            };
            limited(luma, 219, 16, 0);
            limited(blue, 224, 0, 128);
            limited(red, 224, 0, 128);
        }
        Ok(Planes { width, height, planes, alpha: None, hidden: None })
    }

    /// `pixels` are as in [`super::lossless`]. What is wholly transparent there has
    /// no colour, and doesn't count for the chroma of its neighbours.
    fn of_pixels(pixels: &[u32], width: usize) -> Self {
        let height = pixels.len() / width;
        let parts = |pixel: u32| [16, 8, 0].map(|shift| (pixel >> shift & 255) as i32);
        let sum = |weights: [i32; 3], [red, green, blue]: [i32; 3]| {
            weights[0] * red + weights[1] * green + weights[2] * blue
        };
        let luma = pixels.iter().map(|&pixel| ((sum(LUMA, parts(pixel)) + (16 << 16) + (1 << 15)) >> 16) as u8);
        let mut planes = [luma.collect(), Vec::new(), Vec::new()];
        let is_opaque = pixels.iter().fold(u32::MAX, |all, &pixel| all & pixel) >> 24 == 255;
        for rows in pixels.chunks(2 * width) {
            let (above, below) = rows.split_at(width);
            let below = if below.is_empty() { above } else { below };
            for (above, below) in above.chunks(2).zip(below.chunks(2)) {
                let four = [above[0], above[above.len() - 1], below[0], below[below.len() - 1]];
                // The mean, times 4.
                let mean = if is_opaque { plain_mean(four) } else { visible_mean(four) };
                for (plane, weights) in planes[1..].iter_mut().zip([BLUE, RED]) {
                    plane.push(((sum(weights, mean) + (128 << 18) + (1 << 17)) >> 18) as u8);
                }
            }
        }
        let mut planes = Planes { width, height, planes, alpha: None, hidden: None };
        if !is_opaque {
            planes.alpha = Some(pixels.iter().map(|pixel| (pixel >> 24) as u8).collect());
            planes.fill_clear();
        }
        planes
    }

    /// Gives what is wholly transparent the colours that take the fewest bits: the
    /// mean of what is seen of the macroblock.
    fn fill_clear(&mut self) {
        let Some(alpha) = &self.alpha else { return };
        let (columns, rows) = (self.width.div_ceil(16), self.height.div_ceil(16));
        let mut hidden = vec![false; columns * rows];
        for (place, hidden) in hidden.iter_mut().enumerate() {
            let (left, top) = (place % columns * 16, place / columns * 16);
            let across = left..(left + 16).min(self.width);
            let down = top..(top + 16).min(self.height);
            let is_clear = |x: usize, y: usize| alpha[y * self.width + x] == 0;
            let clear = down.clone().map(|y| across.clone().filter(|&x| is_clear(x, y)).count()).sum::<usize>();
            *hidden = clear == across.len() * down.len();
            if clear == 0 || *hidden {
                continue;
            }
            fill(&mut self.planes[0], self.width, across.clone(), down.clone(), is_clear);
            let chroma_width = self.width.div_ceil(2);
            let is_clear = |x: usize, y: usize| {
                let (right, below) = ((2 * x + 1).min(self.width - 1), (2 * y + 1).min(self.height - 1));
                [(2 * x, 2 * y), (right, 2 * y), (2 * x, below), (right, below)].iter().all(|&(x, y)| is_clear(x, y))
            };
            let (across, down) = (left / 2..across.end.div_ceil(2), top / 2..down.end.div_ceil(2));
            for plane in &mut self.planes[1..] {
                fill(plane, chroma_width, across.clone(), down.clone(), is_clear);
            }
        }
        self.hidden = hidden.contains(&true).then_some(hidden);
    }

    /// Which macroblocks are not the same as in `before`, row by row.
    fn changes(&self, before: &Planes) -> Vec<bool> {
        let (columns, rows) = (self.width.div_ceil(16), self.height.div_ceil(16));
        let mut changes = vec![false; columns * rows];
        let mut look = |now: &[u8], before: &[u8], width: usize, side: usize| {
            for (y, (now, before)) in now.chunks_exact(width).zip(before.chunks_exact(width)).enumerate() {
                if now != before {
                    let places = &mut changes[y / side * columns..];
                    for ((now, before), place) in now.chunks(side).zip(before.chunks(side)).zip(places) {
                        *place |= now != before;
                    }
                }
            }
        };
        self.with_each_pair(before, |now, before, step| {
            look(now, before, self.width.div_ceil(step), 16 / step);
        });
        changes
    }

    /// Calls `look` with each plane of both pictures, and how many pixels one of its
    /// samples stands for on each side.
    fn with_each_pair(&self, before: &Planes, mut look: impl FnMut(&[u8], &[u8], usize)) {
        for (plane, step) in [1, 2, 2].into_iter().enumerate() {
            look(&self.planes[plane], &before.planes[plane], step);
        }
        let whole = || vec![255; self.width * self.height];
        match (&self.alpha, &before.alpha) {
            (Some(now), Some(before)) => look(now, before, 1),
            (Some(now), None) => look(now, &whole(), 1),
            (None, Some(before)) => look(&whole(), before, 1),
            (None, None) => {}
        }
    }

    /// The rectangle in which something is not the same as in `before`: left, top,
    /// width and height. The file can only have even ones for the first two.
    fn changed_area(&self, before: &Planes) -> Option<[usize; 4]> {
        let (mut left, mut top, mut right, mut bottom) = (self.width, self.height, 0, 0);
        self.with_each_pair(before, |now, before, step| {
            if let Some([x, y, width, height]) = changed(now, before, self.width.div_ceil(step)) {
                (left, top) = (left.min(x * step), top.min(y * step));
                right = right.max((x + width) * step);
                bottom = bottom.max((y + height) * step);
            }
        });
        let (right, bottom) = (right.min(self.width), bottom.min(self.height));
        let (left, top) = (left & !1, top & !1);
        (right > 0).then(|| [left, top, right - left, bottom - top])
    }

    /// The part of it that has changed: left, top, width and height, and the picture
    /// there. If it goes over what was there before, so that only what has changed is
    /// drawn, that is the last thing returned.
    pub fn changed_part(&self, before: &Planes) -> Option<([usize; 4], Planes, bool)> {
        let area = self.changed_area(before)?;
        let mut part = self.cut(area);
        let changes = part.changes(&before.cut(area));
        let (across, down) = (part.width.div_ceil(16), part.height.div_ceil(16));
        // What is new has to cover what is there. If it lets something shine through,
        // all of the part is drawn again.
        let shines = |place: usize| {
            part.alpha.as_ref().is_some_and(|alpha| {
                let rows = alpha.chunks_exact(part.width).skip(place / across * 16).take(16);
                rows.flat_map(|row| row.chunks(16).nth(place % across).unwrap_or(&[])).any(|&alpha| alpha != 255)
            })
        };
        if !changes.contains(&false) || (0..changes.len()).any(|place| changes[place] && shines(place)) {
            return Some((area, part, false));
        }
        let mut alpha = vec![255; part.width * part.height];
        for (y, row) in alpha.chunks_exact_mut(part.width).enumerate() {
            let places = row.chunks_mut(16).zip(&changes[y / 16 * across..]);
            places.filter(|(_, &is_new)| !is_new).for_each(|(row, _)| row.fill(0));
        }
        // Decoders take the chroma next to it into account, so what is beside something
        // new keeps its colours.
        let is_far = |i: usize| {
            let (x, y) = (i % across, i / across);
            let near = || x.saturating_sub(1)..(x + 2).min(across);
            (y.saturating_sub(1)..(y + 2).min(down)).all(|y| near().all(|x| !changes[y * across + x]))
        };
        let hidden: Vec<bool> = (0..across * down).map(is_far).collect();
        part.alpha = Some(alpha);
        part.hidden = hidden.contains(&true).then_some(hidden);
        Some((area, part, true))
    }

    /// A part whose left and top are even.
    fn cut(&self, [left, top, width, height]: [usize; 4]) -> Planes {
        let cut = |plane: &[u8], step: usize| {
            let rows = plane.chunks_exact(self.width.div_ceil(step));
            let rows = rows.skip(top / step).take(height.div_ceil(step));
            rows.flat_map(|row| &row[left / step..][..width.div_ceil(step)]).copied().collect::<Vec<u8>>()
        };
        let [luma, blue, red] = &self.planes;
        let alpha = self.alpha.as_ref().map(|alpha| cut(alpha, 1)).filter(|alpha| alpha.iter().any(|&a| a != 255));
        let planes = [cut(luma, 1), cut(blue, 2), cut(red, 2)];
        let mut part = Planes { width, height, planes, alpha, hidden: None };
        // Its macroblocks are others.
        part.fill_clear();
        part
    }

    pub fn has_alpha(&self) -> bool {
        self.alpha.is_some()
    }

    /// The chunks of the picture: its alpha, if it has any, and its samples.
    pub fn encode(&self, quality: f32, effort: Effort, threads: usize) -> Result<Vec<u8>> {
        let mut chunks = Vec::new();
        if let Some(alpha) = &self.alpha {
            // As the green of a lossless picture.
            let pixels: Vec<u32> = alpha.iter().map(|&alpha| 0xff00_0000 | u32::from(alpha) << 8).collect();
            let mut body = vec![1];
            body.extend_from_slice(&encode_body(&pixels, self.width, effort));
            if body.len() > alpha.len() {
                body = [&[0], &alpha[..]].concat();
            }
            add_chunk(&mut chunks, b"ALPH", &body);
        }
        let chroma_width = self.width.div_ceil(2);
        let source = Source {
            width: self.width,
            height: self.height,
            planes: self.planes.each_ref().map(|plane| &plane[..]),
            strides: [self.width, chroma_width, chroma_width],
            hidden: self.hidden.as_deref(),
        };
        let options = KeyFrameOptions { quantizer: quantizer_for(quality), effort, threads };
        add_chunk(&mut chunks, b"VP8 ", &encode_key_frame(source, &options)?);
        Ok(chunks)
    }
}

/// The sum of four pixels by red, green and blue.
#[inline(always)]
fn plain_mean(four: [u32; 4]) -> [i32; 3] {
    // Two parts at a time, with room between them.
    let sum = |shift: u32| four.iter().map(|pixel| pixel >> shift & 0x00ff_00ff).sum::<u32>();
    let (outer, inner) = (sum(0), sum(8));
    [(outer >> 16) as i32, (inner & 0xffff) as i32, (outer & 0xffff) as i32]
}

/// The same, where each counts by how much it covers.
fn visible_mean(four: [u32; 4]) -> [i32; 3] {
    let all: u32 = four.iter().map(|pixel| pixel >> 24).sum();
    if all == 0 {
        return [0; 3];
    }
    [16, 8, 0].map(|shift| {
        let sum: u32 = four.iter().map(|pixel| (pixel >> shift & 255) * (pixel >> 24)).sum();
        ((4 * sum + all / 2) / all) as i32
    })
}

/// Sets the samples of an area for which `is_clear` holds to the mean of the others.
fn fill(
    plane: &mut [u8],
    width: usize,
    across: std::ops::Range<usize>,
    down: std::ops::Range<usize>,
    is_clear: impl Fn(usize, usize) -> bool,
) {
    let (mut sum, mut count) = (0, 0);
    for y in down.clone() {
        for x in across.clone().filter(|&x| !is_clear(x, y)) {
            sum += u32::from(plane[y * width + x]);
            count += 1;
        }
    }
    let mean = (sum + count / 2).checked_div(count).unwrap_or(128) as u8;
    for y in down {
        for x in across.clone().filter(|&x| is_clear(x, y)) {
            plane[y * width + x] = mean;
        }
    }
}
