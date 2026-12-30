//! Filters that take each pixel from another place: `perspective`,
//! `lenscorrection` and `scroll`.

use super::format::{Picture, PixelFormat};
use crate::avx2::{self, Kernel};
use crate::Result;

/// Steps from one sample to the next.
const STEPS: i32 = 256;

/// How samples between others are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Between {
    Nearest,
    Linear,
    Cubic,
}

/// Where the samples of one row come from.
struct Taker<'a> {
    samples: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

impl Taker<'_> {
    /// The sample at a place in 1/256, with the edge going on outside.
    #[inline(always)]
    fn linear(&self, x: i32, y: i32) -> u8 {
        let (right, down) = (x & (STEPS - 1), y & (STEPS - 1));
        let (x, y) = (x >> 8, y >> 8);
        let (last, low) = (self.width as i32 - 1, self.height as i32 - 1);
        let mean = |a: u8, b: u8, c: u8, d: u8| {
            let mix = |a: u8, b: u8| i32::from(a) * (STEPS - right) + i32::from(b) * right;
            ((mix(a, b) * (STEPS - down) + mix(c, d) * down + (1 << 15)) >> 16) as u8
        };
        // Most have all four around them. A place before the start is a large
        // number without its sign.
        if (x as u32) < last as u32 && (y as u32) < low as u32 {
            let at = y as usize * self.stride + x as usize;
            let (above, below) = (&self.samples[at..][..2], &self.samples[at + self.stride..][..2]);
            return mean(above[0], above[1], below[0], below[1]);
        }
        let row = |y: i32| y.clamp(0, low) as usize * self.stride;
        let (x0, x1) = (x.clamp(0, last) as usize, (x + 1).clamp(0, last) as usize);
        let of = |at: usize| self.samples[at];
        let (above, below) = (row(y), row(y + 1));
        mean(of(above + x0), of(above + x1), of(below + x0), of(below + x1))
    }

    fn cubic(&self, x: i32, y: i32, taps: &[[i32; 4]]) -> u8 {
        let across = taps[(x & (STEPS - 1)) as usize];
        let down = taps[(y & (STEPS - 1)) as usize];
        let (x, y) = (x >> 8, y >> 8);
        let (last, low) = (self.width as i32 - 1, self.height as i32 - 1);
        let mut sum = 0;
        for (row, down) in (y - 1..).zip(down) {
            let row = row.clamp(0, low) as usize * self.stride;
            let mut four = 0;
            for (x, across) in (x - 1..).zip(across) {
                four += i32::from(self.samples[row + x.clamp(0, last) as usize]) * across;
            }
            sum += four * down;
        }
        ((sum + (1 << 21)) >> 22).clamp(0, 255) as u8
    }
}

/// The four samples around each step count so much, in 1/2048.
fn cubic_taps() -> Vec<[i32; 4]> {
    const BEND: f64 = -0.6;
    let taps = |step: i32| {
        let part = f64::from(step) / f64::from(STEPS);
        let near = |d: f64| (BEND + 2.0) * d.powi(3) - (BEND + 3.0) * d * d + 1.0;
        let far = |d: f64| BEND * (d.powi(3) - 5.0 * d * d + 8.0 * d - 4.0);
        let own = [far(1.0 + part), near(part), near(1.0 - part), far(2.0 - part)];
        let mut taps = own.map(|own| (own * 2048.0).round() as i32);
        // Together they have to be one.
        taps[1] += 2048 - taps.iter().sum::<i32>();
        taps
    };
    (0..STEPS).map(taps).collect()
}

/// Work on the planes of a picture that are half as large, or on whole ones.
fn planes_of(picture: &Picture) -> impl Iterator<Item = (usize, i32)> {
    let is_halved = picture.format == PixelFormat::Yuv420p;
    (0..picture.planes.len()).map(move |plane| (plane, if is_halved && plane > 0 { 2 } else { 1 }))
}

// -------------------------------------------------------------- perspective --

/// Four corners that become the corners of the picture, or the other way.
#[derive(Debug, Clone, PartialEq)]
pub struct Perspective {
    /// For x and y, what counts for x, for y and always.
    rows: [[f64; 3]; 3],
    between: Between,
    taps: Vec<[i32; 4]>,
}

/// The numbers for which `rows` times them is the last of each row.
fn solved(mut rows: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for at in 0..8 {
        let best = (at..8).max_by(|a, b| rows[*a][at].abs().total_cmp(&rows[*b][at].abs()))?;
        rows.swap(at, best);
        let own = rows[at];
        if own[at].abs() < 1e-12 {
            return None;
        }
        for (number, row) in rows.iter_mut().enumerate() {
            if number != at {
                let part = row[at] / own[at];
                row.iter_mut().zip(own).for_each(|(a, b)| *a -= part * b);
            }
        }
    }
    Some(std::array::from_fn(|at| rows[at][8] / rows[at][at]))
}

impl Perspective {
    /// `corners` are the top left, top right, bottom left and bottom right one.
    /// With `is_source` they are what is shown, and else where that goes. There
    /// is none if they are no area.
    pub fn new(size: (u32, u32), corners: [(f64, f64); 4], is_source: bool, between: Between) -> Option<Self> {
        let (width, height) = (f64::from(size.0), f64::from(size.1));
        let whole = [(0.0, 0.0), (width, 0.0), (0.0, height), (width, height)];
        let (from, to) = if is_source { (whole, corners) } else { (corners, whole) };
        let mut rows = [[0.0; 9]; 8];
        for (at, ((x, y), (u, v))) in from.into_iter().zip(to).enumerate() {
            rows[2 * at] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
            rows[2 * at + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
        }
        let own = solved(rows)?;
        let rows = [[own[0], own[1], own[2]], [own[3], own[4], own[5]], [own[6], own[7], 1.0]];
        Some(Perspective { rows, between, taps: cubic_taps() })
    }

    pub fn run(&self, picture: &Picture) -> Result<Picture> {
        picture.check()?;
        let mut made = Picture::new(picture.format, picture.width, picture.height)?;
        for (plane, part) in planes_of(picture) {
            let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
            let stride = picture.strides[plane];
            let taker = Taker { samples: &picture.planes[plane], stride, width, height };
            let scale = f64::from(STEPS) / f64::from(part);
            let mut places = vec![(0i32, 0i32); width];
            let stride = made.strides[plane];
            for (y, out) in made.planes[plane].chunks_mut(stride).take(height).enumerate() {
                let (down, step) = ((y as i32 * part) as f64, f64::from(part));
                avx2::run(Places { places: &mut places, rows: &self.rows, down, step, scale });
                for (out, (x, y)) in out.iter_mut().zip(&places) {
                    *out = match self.between {
                        Between::Cubic => taker.cubic(*x, *y, &self.taps),
                        _ => taker.linear(*x, *y),
                    };
                }
            }
        }
        Ok(made)
    }
}

struct Places<'a> {
    places: &'a mut [(i32, i32)],
    rows: &'a [[f64; 3]; 3],
    down: f64,
    step: f64,
    scale: f64,
}

impl Kernel for Places<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Places { places, rows, down, step, scale } = self;
        // Far enough out to be the edge, and near enough for a whole number.
        const END: f64 = 1e8;
        for (at, place) in places.iter_mut().enumerate() {
            let x = at as i32 as f64 * step;
            let of = |row: &[f64; 3]| row[0] * x + row[1] * down + row[2];
            let far = scale / of(&rows[2]);
            let whole = |value: f64| (value.clamp(-END, END) + 0.5 + END) as i32 - END as i32;
            *place = (whole(of(&rows[0]) * far), whole(of(&rows[1]) * far));
        }
    }
}

// ----------------------------------------------------------- lenscorrection --

/// Makes lines straight that a lens has bent, by moving pixels to the middle or
/// away from it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LensCorrection {
    /// The middle of the lens, from 0 to 1.
    pub middle: (f64, f64),
    /// How much counts for the square of the distance, and for its square.
    pub bends: (f64, f64),
    pub between: Between,
    /// What goes where there is no picture, for each plane.
    pub fill: [u8; 3],
}

impl LensCorrection {
    pub fn run(&self, picture: &Picture) -> Result<Picture> {
        picture.check()?;
        let mut made = Picture::new(picture.format, picture.width, picture.height)?;
        for plane in 0..picture.planes.len() {
            let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
            let stride = picture.strides[plane];
            let taker = Taker { samples: &picture.planes[plane], stride, width, height };
            let middle = (
                (self.middle.0 * width as f64) as i32 as f64,
                (self.middle.1 * height as f64) as i32 as f64,
            );
            let share = 4.0 / (width * width + height * height) as f64;
            let stride = made.strides[plane];
            let mut places = vec![(0i32, 0i32); width];
            for (y, out) in made.planes[plane].chunks_mut(stride).take(height).enumerate() {
                let (down, size) = (y as f64 - middle.1, (width as f64, height as f64));
                avx2::run(Bent { places: &mut places, middle, down, share, bends: self.bends, size });
                for (out, (x, y)) in out.iter_mut().zip(&places) {
                    *out = if *x < 0 {
                        self.fill[plane]
                    } else if self.between == Between::Nearest {
                        taker.samples[(y >> 8) as usize * taker.stride + (x >> 8) as usize]
                    } else {
                        taker.linear(*x, *y)
                    };
                }
            }
        }
        Ok(made)
    }
}

/// Where the samples of a row come from in 1/256, or -1 for outside.
struct Bent<'a> {
    places: &'a mut [(i32, i32)],
    middle: (f64, f64),
    down: f64,
    share: f64,
    bends: (f64, f64),
    size: (f64, f64),
}

impl Kernel for Bent<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Bent { places, middle, down, share, bends, size } = self;
        for (x, place) in places.iter_mut().enumerate() {
            let right = x as i32 as f64 - middle.0;
            let far = (right * right + down * down) * share;
            let bend = 1.0 + far * (bends.0 + far * bends.1);
            // The nearest one is that half a pixel further, and so is the place
            // between two in ffmpeg.
            let (x, y) = (middle.0 + bend * right + 0.5, middle.1 + bend * down + 0.5);
            let is_inside = (x >= 0.0) & (x < size.0) & (y >= 0.0) & (y < size.1);
            let steps = |own: f64| if is_inside { own * f64::from(STEPS) } else { -1.0 };
            *place = (steps(x) as i32, steps(y) as i32);
        }
    }
}

// ------------------------------------------------------------------- scroll --

/// The picture from another place on, with what is left out at the other end.
/// `right` and `down` are luma samples and may be negative; the part behind the
/// point is left off. Chroma that would lie between two samples goes one further.
pub fn scroll(picture: &Picture, right: f32, down: f32) -> Result<Picture> {
    picture.check()?;
    let mut made = Picture::new(picture.format, picture.width, picture.height)?;
    for plane in 0..picture.planes.len() {
        let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
        let place = |at: f32, whole: u32, size: usize| {
            let whole = whole as usize;
            let luma = (at as isize).rem_euclid(whole as isize) as usize;
            luma.div_ceil(whole.div_ceil(size)) % size
        };
        let right = place(right, picture.width, width);
        let down = place(down, picture.height, height);
        let stride = made.strides[plane];
        for (y, out) in made.planes[plane].chunks_mut(stride).take(height).enumerate() {
            let row = &picture.row(plane, (y + down) % height)[..width];
            let (start, end) = row.split_at(right);
            out[..width - right].copy_from_slice(end);
            out[width - right..width].copy_from_slice(start);
        }
    }
    Ok(made)
}
