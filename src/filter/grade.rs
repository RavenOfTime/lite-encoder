//! What grading does to the colours of pictures: every pixel by itself, in
//! planar RGB.
//!
//! The arithmetic is that of ffmpeg's filters of the same names, found out from
//! what they make of all colours. Values go from 0 to 1 unless it says
//! otherwise.

use super::blur::{limited, rounded};
use super::format::{Picture, PixelFormat};
use super::rgb::channels_mut;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// What each of the 256 values of a plane becomes.
pub type Table = [u8; 256];

/// Replace the samples of planes of bytes by those of their tables.
pub fn look_up(plane: &mut [u8], table: &Table) {
    // The compiler finds nothing to do for longer registers here.
    plane.iter_mut().for_each(|sample| *sample = table[usize::from(*sample)]);
}

/// Look up red, green and blue in tables of their own.
pub fn look_up_rgb(picture: &mut Picture, tables: &[Table; 3]) -> Result<()> {
    let planes = channels_mut(picture)?;
    planes.into_iter().zip(tables).for_each(|(plane, table)| look_up(plane, table));
    Ok(())
}

/// A value from 0 to 1 as a sample, with what is behind the point left out.
fn cut(value: f64) -> u8 {
    (value * 255.0).clamp(0.0, 255.0) as u8
}

fn round(value: f64) -> u8 {
    (value * 255.0).clamp(0.0, 255.0).round() as u8
}

// ------------------------------------------------------------------- curves --

/// How a curve goes from one point to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveKind {
    /// A cubic spline whose ends are straight.
    Natural,
    /// Cubic pieces that never go beyond the points they connect, after
    /// F. Fritsch and J. Butland ("A Method for Constructing Local Monotone
    /// Piecewise Cubic Interpolants", SIAM Journal on Scientific and
    /// Statistical Computing, 1984).
    Monotone,
}

/// The table for a curve through points, whose sides go from 0 to 1.
pub fn curve(points: &[(f64, f64)], kind: CurveKind) -> Result<Table> {
    let is_inside = |&(x, y): &(f64, f64)| (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y);
    if !points.iter().all(is_inside) || !points.windows(2).all(|pair| pair[0].0 < pair[1].0) {
        return Err(Error::Spec("the points of a curve go from left to right, 0 to 1".into()));
    }
    match points {
        [] => return Ok(std::array::from_fn(|value| value as u8)),
        [(_, y)] => return Ok([cut(*y); 256]),
        _ => {}
    }
    let steps: Vec<(f64, f64)> =
        points.windows(2).map(|p| (p[1].0 - p[0].0, p[1].1 - p[0].1)).collect();
    // The slope of the curve at every point.
    let slopes = match kind {
        CurveKind::Natural => natural_slopes(&steps),
        CurveKind::Monotone => monotone_slopes(&steps),
    };
    // A piece starts at a whole step, so that a point is met exactly.
    let start = |at: usize| (points[at].0 * 255.0) as usize;
    let last = points.len() - 1;
    Ok(std::array::from_fn(|value| {
        if value <= start(0) {
            return cut(points[0].1);
        }
        if value >= start(last) {
            return cut(points[last].1);
        }
        let piece = (0..last).rev().find(|at| start(*at) <= value).unwrap_or(0);
        let (y, (width, rise)) = (points[piece].1, steps[piece]);
        let t = (value - start(piece)) as f64 / 255.0 / width;
        let (a, b) = (slopes[piece] * width, slopes[piece + 1] * width);
        // The cubic with these ends and slopes.
        cut(y + t * (a + t * ((3.0 * rise - 2.0 * a - b) + t * (a + b - 2.0 * rise))))
    }))
}

/// The slopes with which the pieces have the same bend where they meet, and
/// none at the ends.
fn natural_slopes(steps: &[(f64, f64)]) -> Vec<f64> {
    let count = steps.len() + 1;
    // A row for each point: what stands before, on and behind the diagonal, and
    // on the other side. Solved from the top down and back.
    let mut rows = Vec::with_capacity(count);
    for at in 0..count {
        let before = at.checked_sub(1).map(|at| steps[at]);
        let after = steps.get(at);
        let (one, other) = (before.map_or(0.0, |s| 1.0 / s.0), after.map_or(0.0, |s| 1.0 / s.0));
        let bend = |step: Option<(f64, f64)>| step.map_or(0.0, |(w, r)| 3.0 * r / (w * w));
        rows.push((one, 2.0 * (one + other), other, bend(before) + bend(after.copied())));
    }
    for at in 1..count {
        let part = rows[at].0 / rows[at - 1].1;
        rows[at].1 -= part * rows[at - 1].2;
        rows[at].3 -= part * rows[at - 1].3;
    }
    let mut slopes = vec![0.0; count];
    for at in (0..count).rev() {
        let after = slopes.get(at + 1).copied().unwrap_or(0.0);
        slopes[at] = (rows[at].3 - rows[at].2 * after) / rows[at].1;
    }
    slopes
}

fn monotone_slopes(steps: &[(f64, f64)]) -> Vec<f64> {
    let slope = |step: &(f64, f64)| step.1 / step.0;
    let count = steps.len() + 1;
    if count == 2 {
        return vec![slope(&steps[0]); 2];
    }
    // Three points give the slope at an end, as long as it goes the same way.
    let end = |near: &(f64, f64), far: &(f64, f64)| {
        let (one, other) = (slope(near), slope(far));
        let own = ((2.0 * near.0 + far.0) * one - near.0 * other) / (near.0 + far.0);
        if own * one <= 0.0 {
            0.0
        } else if one * other <= 0.0 && own.abs() > 3.0 * one.abs() {
            3.0 * one
        } else {
            own
        }
    };
    let mut slopes = vec![end(&steps[0], &steps[1])];
    for pair in steps.windows(2) {
        let (one, other) = (slope(&pair[0]), slope(&pair[1]));
        slopes.push(if one * other <= 0.0 {
            0.0
        } else {
            let (a, b) = (2.0 * pair[1].0 + pair[0].0, pair[1].0 + 2.0 * pair[0].0);
            (a + b) / (a / one + b / other)
        });
    }
    slopes.push(end(&steps[count - 2], &steps[count - 3]));
    slopes
}

// ------------------------------------------------------------------- shades --

/// Something that makes a new colour of one, with values from 0 to 255.
pub trait Shade: Copy {
    /// Has to be `#[inline(always)]`.
    fn shade(self, colour: [f32; 3]) -> [f32; 3];
}

struct Row<'a, S> {
    shade: S,
    colours: [&'a mut [u8]; 3],
}

impl<S: Shade> Kernel for Row<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Row { shade, colours: [red, green, blue] } = self;
        for ((red, green), blue) in red.iter_mut().zip(green).zip(blue) {
            let [r, g, b] = shade.shade([f32::from(*red), f32::from(*green), f32::from(*blue)]);
            *red = rounded(limited(r));
            *green = rounded(limited(g));
            *blue = rounded(limited(b));
        }
    }
}

/// Change every pixel of a gbrp picture. What `shade` gives is rounded.
pub fn shade(picture: &mut Picture, shade: impl Shade) -> Result<()> {
    let width = picture.width as usize;
    let [red, green, blue] = channels_mut(picture)?;
    let rows = red.chunks_mut(width).zip(green.chunks_mut(width)).zip(blue.chunks_mut(width));
    for ((red, green), blue) in rows {
        avx2::run(Row { shade, colours: [red, green, blue] });
    }
    Ok(())
}

#[inline(always)]
fn largest([a, b, c]: [f32; 3]) -> f32 {
    let more = if a > b { a } else { b };
    if more > c { more } else { c }
}

#[inline(always)]
fn smallest([a, b, c]: [f32; 3]) -> f32 {
    let less = if a < b { a } else { b };
    if less < c { less } else { c }
}

#[inline(always)]
fn unit(value: f32) -> f32 {
    let value = if value > 0.0 { value } else { 0.0 };
    if value < 1.0 { value } else { 1.0 }
}

/// Another tint for shadows, midtones and highlights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColourBalance {
    /// What is added to red, green and blue, from -1 to 1.
    pub shadows: [f32; 3],
    pub midtones: [f32; 3],
    pub highlights: [f32; 3],
}

impl Shade for ColourBalance {
    #[inline(always)]
    fn shade(self, colour: [f32; 3]) -> [f32; 3] {
        /// How fast one passes into the next, where, and how strong all are.
        const STEEP: f32 = 4.0;
        const PLACE: f32 = 0.333;
        const STRENGTH: f32 = 0.7 * 255.0;

        let light = (largest(colour) + smallest(colour)) * (1.0 / 255.0);
        let shadow = unit((PLACE - light) * STEEP + 0.5) * STRENGTH;
        let middle = unit((light - PLACE) * STEEP + 0.5)
            * unit((1.0 - light - PLACE) * STEEP + 0.5)
            * STRENGTH;
        let high = unit((light + PLACE - 1.0) * STEEP + 0.5) * STRENGTH;
        let ColourBalance { shadows, midtones, highlights } = self;
        [0, 1, 2].map(|i| {
            colour[i] + shadow * shadows[i] + middle * midtones[i] + high * highlights[i]
        })
    }
}

/// Colours of a temperature as a factor for each channel, with part of the
/// lightness kept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Warmth {
    factors: [f32; 3],
    keeps: f32,
}

impl Warmth {
    /// `mix` is how much of the change is seen.
    ///
    /// The colour of a black body goes by T. Helland's curves ("How to Convert
    /// Temperature (K) to RGB", 2012).
    pub fn new(kelvin: f64, mix: f64, keeps: f64) -> Self {
        let warm = kelvin / 100.0;
        let red = if warm <= 66.0 {
            1.0
        } else {
            1.292_936_186_062_745 * (warm - 60.0).powf(-0.133_204_759_2)
        };
        let green = if warm <= 66.0 {
            0.390_081_578_769_019_6 * warm.ln() - 0.631_841_443_788_627_5
        } else {
            1.129_890_860_895_294 * (warm - 60.0).powf(-0.075_514_849_2)
        };
        let blue = if warm >= 66.0 {
            1.0
        } else if warm <= 19.0 {
            0.0
        } else {
            0.543_206_789_110_196_1 * (warm - 10.0).ln() - 1.196_254_089_14
        };
        let factors = [red, green, blue]
            .map(|own: f64| (1.0 + (own.clamp(0.0, 1.0) - 1.0) * mix.clamp(0.0, 1.0)) as f32);
        Warmth { factors, keeps: keeps as f32 }
    }

    /// The tables that do the same as long as no lightness is kept.
    pub fn tables(&self) -> Option<[Table; 3]> {
        let table = |factor: f32| {
            std::array::from_fn(|value| cut(value as f64 / 255.0 * f64::from(factor)))
        };
        (self.keeps == 0.0).then(|| self.factors.map(table))
    }
}

impl Shade for Warmth {
    #[inline(always)]
    fn shade(self, colour: [f32; 3]) -> [f32; 3] {
        let changed = [0, 1, 2].map(|i| colour[i] * self.factors[i]);
        let before = largest(colour) + smallest(colour);
        let after = largest(changed) + smallest(changed);
        let after = if after > 0.001 { after } else { 0.001 };
        let factor = 1.0 + (before / after - 1.0) * self.keeps;
        changed.map(|own| own * factor - 0.5)
    }
}

/// More colour for those that have little, or less.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vibrance {
    /// How much for red, green and blue.
    pub strengths: [f32; 3],
    /// What each adds to the lightness.
    pub weights: [f32; 3],
    /// Whether strong colours change less, and not more.
    pub alternate: bool,
}

impl Shade for Vibrance {
    #[inline(always)]
    fn shade(self, colour: [f32; 3]) -> [f32; 3] {
        let strong = (largest(colour) - smallest(colour)) * (1.0 / 255.0);
        let strong = if self.alternate { -strong } else { strong };
        let [r, g, b] = colour;
        let luma = r * self.weights[0] + g * self.weights[1] + b * self.weights[2];
        // Written out: the compiler makes slow code of a closure here.
        let [red, green, blue] = self.strengths;
        [
            luma + (r - luma) * (1.0 + red * (1.0 + 1f32.copysign(red) * strong)) - 0.5,
            luma + (g - luma) * (1.0 + green * (1.0 + 1f32.copysign(green) * strong)) - 0.5,
            luma + (b - luma) * (1.0 + blue * (1.0 + 1f32.copysign(blue) * strong)) - 0.5,
        ]
    }
}

/// The tables for [`shade`]-like work on each channel alone: from `low` to
/// `high` before to `out` after. All go from 0 to 255.
pub fn levels(low: f64, high: f64, out: (f64, f64)) -> Table {
    let slope = if high == low { 0.0 } else { (out.1 - out.0) / (high - low) };
    std::array::from_fn(|value| cut(((value as f64 - low) * slope + out.0) / 255.0))
}

/// The table for so many stops more light, with `black` for what is to be
/// black.
pub fn exposure(stops: f64, black: f64) -> Table {
    let range = (-stops).exp2() - black;
    let range = if range.abs() < 1e-6 { 1e-6 } else { range };
    std::array::from_fn(|value| round((value as f64 / 255.0 - black) / range))
}

// --------------------------------------------------------------- one colour --

/// A colour to look for, and how near another one has to be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyColour {
    /// Red, green and blue, or U and V.
    pub colour: [f32; 3],
    /// From 0 to 1, where 1 is as far as black from white.
    pub similarity: f32,
    /// How far the way is from all of it to nothing.
    pub blend: f32,
}

impl KeyColour {
    /// How far away a colour at a distance is, from 0 to 255.
    #[inline(always)]
    fn far(&self, distance: f32) -> f32 {
        if self.blend > 0.0001 {
            unit((distance - self.similarity) / self.blend) * 255.0
        } else if distance > self.similarity {
            255.0
        } else {
            0.0
        }
    }

    /// The opacity of a gbrp picture in which this colour is transparent.
    pub fn alpha(&self, picture: &Picture) -> Result<Picture> {
        picture.check()?;
        if picture.format != PixelFormat::Gbrp {
            return Err(Error::Spec(format!("this takes gbrp, not {}", picture.format.name())));
        }
        let mut alpha = Picture::new(PixelFormat::Gray, picture.width, picture.height)?;
        let width = picture.width as usize;
        for (y, out) in alpha.planes[0].chunks_mut(width).enumerate() {
            let colours = [2, 0, 1].map(|plane| picture.row(plane, y));
            avx2::run(KeyRow { key: *self, colours, out });
        }
        Ok(alpha)
    }

    /// Take the colour out of all pixels but those that are like this one.
    pub fn hold(&self, picture: &mut Picture) -> Result<()> {
        let far = self.alpha(picture)?;
        let width = picture.width as usize;
        let [red, green, blue] = channels_mut(picture)?;
        let rows = red.chunks_mut(width).zip(green.chunks_mut(width)).zip(blue.chunks_mut(width));
        for (((red, green), blue), far) in rows.zip(far.planes[0].chunks(width)) {
            avx2::run(Greyer { colours: [red, green, blue], far });
        }
        Ok(())
    }

    /// The opacity of a yuv420p picture in which this U and V are transparent.
    /// The colours around a pixel count as much as its own.
    pub fn chroma_alpha(&self, picture: &Picture) -> Result<Picture> {
        picture.check()?;
        if picture.format != PixelFormat::Yuv420p {
            return Err(Error::Spec(format!("this takes yuv420p, not {}", picture.format.name())));
        }
        let (width, height) = picture.format.plane_size(1, picture.width, picture.height);
        let mut distances = vec![0.0f32; width * height];
        for (y, out) in distances.chunks_mut(width).enumerate() {
            let chroma = [picture.row(1, y), picture.row(2, y)];
            avx2::run(ChromaRow { key: *self, chroma, out });
        }
        let mut alpha = Picture::new(PixelFormat::Gray, picture.width, picture.height)?;
        let mut sums = vec![0.0f32; width];
        // Of the three rows of luma around one, two lie in the same row of
        // chroma, and the third in the next one above or below. So it is across.
        let beside = |at: usize, size: usize| match at % 2 {
            0 => (at / 2).max(1) - 1,
            _ => (at / 2 + 1).min(size - 1),
        };
        for (y, out) in alpha.planes[0].chunks_mut(picture.width as usize).enumerate() {
            let row = |y: usize| &distances[y * width..][..width];
            let both = row(y / 2).iter().zip(row(beside(y, height)));
            sums.iter_mut().zip(both).for_each(|(sum, (own, next))| *sum = 2.0 * own + next);
            for (x, out) in out.iter_mut().enumerate() {
                let all = 2.0 * sums[x / 2] + sums[beside(x, width)];
                *out = self.far(all / 9.0) as u8;
            }
        }
        Ok(alpha)
    }
}

struct KeyRow<'a> {
    key: KeyColour,
    colours: [&'a [u8]; 3],
    out: &'a mut [u8],
}

impl Kernel for KeyRow<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let KeyRow { key, colours: [red, green, blue], out } = self;
        let scale = 1.0 / (255.0 * 255.0 * 3.0);
        let [key_red, key_green, key_blue] = key.colour;
        for (((out, red), green), blue) in out.iter_mut().zip(red).zip(green).zip(blue) {
            let r = f32::from(*red) - key_red;
            let g = f32::from(*green) - key_green;
            let b = f32::from(*blue) - key_blue;
            // What is behind the point does not count.
            let far = key.far(((r * r + g * g + b * b) * scale).sqrt());
            *out = rounded(limited(far - 0.499));
        }
    }
}

/// Makes colours as grey as they are far from the one that stays.
struct Greyer<'a> {
    colours: [&'a mut [u8]; 3],
    far: &'a [u8],
}

impl Kernel for Greyer<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Greyer { colours: [red, green, blue], far } = self;
        for (((red, green), blue), far) in red.iter_mut().zip(green).zip(blue).zip(far) {
            let far = u32::from(*far);
            let (r, g, b) = (u32::from(*red), u32::from(*green), u32::from(*blue));
            // A third, exact for all sums of three samples.
            let grey = ((r + g + b) * 21_846) >> 16;
            let mixed = |own: u32| {
                let mixed = (own * (255 - far) + grey * far + 127) >> 8;
                (if far == 0 { own } else { mixed }) as u8
            };
            (*red, *green, *blue) = (mixed(r), mixed(g), mixed(b));
        }
    }
}

struct ChromaRow<'a> {
    key: KeyColour,
    chroma: [&'a [u8]; 2],
    out: &'a mut [f32],
}

impl Kernel for ChromaRow<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let ChromaRow { key, chroma: [u, v], out } = self;
        let scale = 1.0 / (255.0 * 255.0 * 2.0);
        for ((out, u), v) in out.iter_mut().zip(u).zip(v) {
            let (u, v) = (f32::from(*u) - key.colour[0], f32::from(*v) - key.colour[1]);
            *out = ((u * u + v * v) * scale).sqrt();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(colour: [u8; 3]) -> Picture {
        let mut picture = Picture::new(PixelFormat::Gbrp, 1, 1).unwrap();
        for (plane, channel) in [(0, 1), (1, 2), (2, 0)] {
            picture.planes[plane][0] = colour[channel];
        }
        picture
    }

    fn colour_of(picture: &Picture) -> [u8; 3] {
        [2, 0, 1].map(|plane: usize| picture.planes[plane][0])
    }

    /// The values are those that ffmpeg gives.
    #[test]
    fn colours_change_as_in_ffmpeg() {
        let shaded = |colour, by: &dyn Fn(&mut Picture)| {
            let mut picture = pixel(colour);
            by(&mut picture);
            colour_of(&picture)
        };
        let vibrance = Vibrance {
            strengths: [0.8; 3],
            weights: [0.212_656, 0.715_158, 0.072_186],
            alternate: false,
        };
        let by = |picture: &mut Picture| shade(picture, vibrance).unwrap();
        assert_eq!(shaded([100, 200, 50], &by), [13, 240, 0]);
        assert_eq!(shaded([120, 110, 100], &by), [127, 108, 90]);
        let by = |picture: &mut Picture| {
            shade(picture, Vibrance { alternate: true, ..vibrance }).unwrap();
        };
        assert_eq!(shaded([200, 100, 50], &by), [227, 94, 27]);
        let balance = ColourBalance {
            shadows: [0.3, 0.0, 0.0],
            midtones: [0.0; 3],
            highlights: [0.0, 0.0, 0.3],
        };
        let by = |picture: &mut Picture| shade(picture, balance).unwrap();
        assert_eq!(shaded([25; 3], &by), [79, 25, 25]);
        assert_eq!(shaded([50; 3], &by), [64, 50, 50]);
        assert_eq!(shaded([100; 3], &by), [100, 100, 152]);
        let warm = Warmth::new(3000.0, 1.0, 1.0);
        assert!(warm.tables().is_none());
        assert_eq!(shaded([100; 3], &|p| shade(p, warm).unwrap()), [139, 97, 60]);
        let tables = Warmth::new(3000.0, 1.0, 0.0).tables().unwrap();
        assert_eq!(tables.map(|table| table[250]), [250, 173, 107]);
        assert_eq!(levels(26.0, 255.0, (0.0, 255.0))[50], 26);
        assert_eq!((exposure(-1.0, 0.1)[50], exposure(1.0, 0.0)[75]), (13, 150));
        let key = KeyColour { colour: [255.0, 0.0, 0.0], similarity: 0.01, blend: 0.0 };
        assert_eq!(shaded([100, 100, 107], &|p| key.hold(p).unwrap()), [102; 3]);
        assert_eq!(shaded([255, 2, 1], &|p| key.hold(p).unwrap()), [255, 2, 1]);
        let key = KeyColour { colour: [255.0, 0.0, 0.0], similarity: 0.1, blend: 0.5 };
        let opacity = |colour| key.alpha(&pixel(colour)).unwrap().planes[0][0];
        assert_eq!([[208, 32, 16], [192, 64, 64], [160, 80, 80]].map(opacity), [17, 76, 119]);
    }

    #[test]
    fn curves_go_through_their_points() {
        let points = [(0.0, 0.11), (0.42, 0.51), (1.0, 0.95)];
        for kind in [CurveKind::Natural, CurveKind::Monotone] {
            let table = curve(&points, kind).unwrap();
            for (x, y) in points {
                let own = table[(x * 255.0_f64).round() as usize];
                assert!((f64::from(own) - 255.0 * y).abs() <= 1.0, "{kind:?} {x}");
            }
            assert!(table.is_sorted());
        }
        // A straight line stays one.
        let line = curve(&[(0.0, 1.0), (0.3, 0.7), (1.0, 0.0)], CurveKind::Natural).unwrap();
        assert!((0..=255).zip(line).all(|(value, own)| (255u8 - value).abs_diff(own) <= 1));
        // Between two points of one height nothing sticks out.
        let steps = [(0.0, 0.2), (0.5, 0.8), (0.7, 0.8), (1.0, 0.1)];
        let table = curve(&steps, CurveKind::Monotone).unwrap();
        assert!(table[128..=178].iter().all(|&own| own == 204));
        assert!(curve(&[(0.5, 0.5), (0.5, 0.6)], CurveKind::Natural).is_err());
    }

    #[test]
    fn chroma_around_a_pixel_counts() {
        let mut picture = Picture::new(PixelFormat::Yuv420p, 10, 10).unwrap();
        picture.planes[1].fill(60);
        picture.planes[2].fill(60);
        picture.planes[1][2 * 5 + 2] = 255;
        let key = KeyColour { colour: [60.0, 60.0, 0.0], similarity: 0.01, blend: 0.0 };
        let alpha = key.chroma_alpha(&picture).unwrap();
        // 2 by 2 pixels, and those around them.
        assert_eq!(alpha.planes[0].iter().filter(|&&own| own == 255).count(), 16);
        assert_eq!((alpha.planes[0][22], alpha.planes[0][33]), (0, 255));
    }
}
