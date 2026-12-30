//! Three-dimensional tables of colours: for a grid of them what each becomes,
//! and everything between is interpolated.
//!
//! The files are those of Adobe's "Cube LUT Specification" 1.0.

use super::blur::rounded;
use super::format::Picture;
use super::rgb::channels_mut;
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// The most entries that a side may have. The specification allows as many.
const MOST: usize = 256;

/// How the colours between those of the grid are found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    Nearest,
    /// From the 8 corners of a cube.
    Trilinear,
    /// From the 4 corners of the tetrahedron in the cube that the colour is in
    /// (J. Kasson, W. Plouffe and S. Nin, "A Tetrahedral Interpolation
    /// Technique for Color Space Conversion", SPIE 1909, 1993).
    #[default]
    Tetrahedral,
}

/// What a `.cube` file says.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourCube {
    side: usize,
    /// From 0 to 255. Red changes fastest, then green. The last number makes
    /// it easier to read four at once.
    entries: Vec<[f32; 4]>,
    /// The colours that the first and the last entry of each side stand for.
    domain: [[f32; 3]; 2],
}

impl ColourCube {
    /// Read the text of a `.cube` file.
    pub fn parse(text: &str) -> Result<Self> {
        let wrong = |line: usize, reason: &str| {
            Error::Decode(format!("the table of colours, line {}: {reason}", line + 1))
        };
        let mut side = None;
        let mut domain = [[0.0; 3], [1.0; 3]];
        let mut entries = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            let mut words = line.split_whitespace();
            let Some(first) = words.next() else { continue };
            let numbers = |words: &mut dyn Iterator<Item = &str>| -> Option<[f32; 3]> {
                let mut next = || words.next()?.parse().ok().filter(|own: &f32| own.is_finite());
                Some([next()?, next()?, next()?])
            };
            match first {
                "TITLE" => {}
                "LUT_3D_SIZE" => {
                    let own = words.next().and_then(|word| word.parse().ok());
                    let own: usize = own.filter(|own| (2..=MOST).contains(own)).ok_or_else(|| {
                        wrong(number, &format!("the side has to be from 2 to {MOST}"))
                    })?;
                    side = Some(own);
                }
                "LUT_1D_SIZE" => {
                    return Err(wrong(number, "this one has a curve for each channel, not a cube"));
                }
                "DOMAIN_MIN" | "DOMAIN_MAX" => {
                    let own = numbers(&mut words);
                    domain[usize::from(first == "DOMAIN_MAX")] =
                        own.ok_or_else(|| wrong(number, "this needs three numbers"))?;
                }
                // Names that other programs have put in.
                word if word.starts_with(|c: char| c.is_ascii_alphabetic()) => {}
                word => {
                    let own = numbers(&mut std::iter::once(word).chain(words));
                    let own = own.ok_or_else(|| wrong(number, "a colour has three numbers"))?;
                    let [r, g, b] = own.map(|own| own * 255.0);
                    entries.push([r, g, b, 0.0]);
                    if entries.len() > side.map_or(0, |side| side * side * side) {
                        return Err(wrong(number, "there are more colours than LUT_3D_SIZE says"));
                    }
                }
            }
        }
        let side = side.ok_or_else(|| Error::Decode("the table has no LUT_3D_SIZE".into()))?;
        if entries.len() != side * side * side {
            let (count, all) = (entries.len(), side * side * side);
            return Err(Error::Decode(format!("the table has {count} colours in place of {all}")));
        }
        if domain[0].iter().zip(&domain[1]).any(|(least, most)| least >= most) {
            return Err(Error::Decode("the table is for no colour at all".into()));
        }
        Ok(ColourCube { side, entries, domain })
    }

    /// Change the colours of a gbrp picture.
    pub fn run(&self, picture: &mut Picture, interpolation: Interpolation) -> Result<()> {
        let width = picture.width as usize;
        let scale = [0, 1, 2].map(|channel| {
            let [least, most] = [self.domain[0][channel], self.domain[1][channel]];
            let last = (self.side - 1) as f32;
            (last / (most - least) / 255.0, -least * last / (most - least))
        });
        // For every value of a channel the entry before it, how far it is to
        // the next one, and how far behind it the value is.
        let axis = |channel: usize, stride: usize| -> [Place; 256] {
            let last = self.side - 1;
            std::array::from_fn(|value| {
                let (by, more) = scale[channel];
                let at = (value as f32 * by + more).clamp(0.0, last as f32);
                let before = (at as usize).min(last);
                Place {
                    entry: before * stride,
                    step: if before < last { stride } else { 0 },
                    part: at - before as f32,
                }
            })
        };
        let axes = [axis(0, 1), axis(1, self.side), axis(2, self.side * self.side)];
        let [red, green, blue] = channels_mut(picture)?;
        let rows = red.chunks_mut(width).zip(green.chunks_mut(width)).zip(blue.chunks_mut(width));
        for ((red, green), blue) in rows {
            let colours = [red, green, blue];
            let entries = &self.entries;
            match interpolation {
                Interpolation::Nearest => {
                    avx2::run(CubeRow::<0> { entries, axes: &axes, colours });
                }
                Interpolation::Trilinear => {
                    avx2::run(CubeRow::<1> { entries, axes: &axes, colours });
                }
                Interpolation::Tetrahedral => {
                    avx2::run(CubeRow::<2> { entries, axes: &axes, colours });
                }
            }
        }
        Ok(())
    }
}

/// Where a value of one channel is in the table.
#[derive(Clone, Copy)]
struct Place {
    entry: usize,
    step: usize,
    part: f32,
}

struct CubeRow<'a, const KIND: u8> {
    entries: &'a [[f32; 4]],
    axes: &'a [[Place; 256]; 3],
    colours: [&'a mut [u8]; 3],
}

/// `a`, and so much of `b` on top.
#[inline(always)]
fn plus(a: [f32; 4], b: [f32; 4], part: f32) -> [f32; 4] {
    [a[0] + b[0] * part, a[1] + b[1] * part, a[2] + b[2] * part, 0.0]
}

impl<const KIND: u8> Kernel for CubeRow<'_, KIND> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let CubeRow { entries, axes, colours: [red, green, blue] } = self;
        for ((red, green), blue) in red.iter_mut().zip(green).zip(blue) {
            let r = axes[0][usize::from(*red)];
            let g = axes[1][usize::from(*green)];
            let b = axes[2][usize::from(*blue)];
            let first = r.entry + g.entry + b.entry;
            let colour = match KIND {
                0 => {
                    let near = |place: Place| if place.part >= 0.5 { place.step } else { 0 };
                    entries[first + near(r) + near(g) + near(b)]
                }
                1 => {
                    let mut sum = [0.0; 4];
                    for corner in 0..8 {
                        let mut at = first;
                        let mut part = 1.0;
                        for (bit, place) in [r, g, b].into_iter().enumerate() {
                            if corner >> bit & 1 == 1 {
                                at += place.step;
                                part *= place.part;
                            } else {
                                part *= 1.0 - place.part;
                            }
                        }
                        sum = plus(sum, entries[at], part);
                    }
                    sum
                }
                _ => {
                    // From the first corner to the last along the side of the
                    // largest part, then of the next.
                    let (mut one, mut two, mut three) = (r, g, b);
                    if one.part < two.part {
                        std::mem::swap(&mut one, &mut two);
                    }
                    if two.part < three.part {
                        std::mem::swap(&mut two, &mut three);
                    }
                    if one.part < two.part {
                        std::mem::swap(&mut one, &mut two);
                    }
                    let second = first + one.step;
                    let third = second + two.step;
                    let sum = plus([0.0; 4], entries[first], 1.0 - one.part);
                    let sum = plus(sum, entries[second], one.part - two.part);
                    let sum = plus(sum, entries[third], two.part - three.part);
                    plus(sum, entries[third + three.step], three.part)
                }
            };
            let [r, g, b] = [colour[0], colour[1], colour[2]]
                .map(|own| rounded((own - 0.499).clamp(0.0, 255.0)));
            (*red, *green, *blue) = (r, g, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::PixelFormat;
    use super::*;

    fn cube(side: usize, of: impl Fn([f32; 3]) -> [f32; 3]) -> String {
        let mut text = format!("TITLE \"a\"\n# made\nLUT_3D_SIZE {side}\n");
        let last = (side - 1) as f32;
        for entry in 0..side * side * side {
            let place = [entry % side, entry / side % side, entry / side / side];
            let [r, g, b] = of(place.map(|own| own as f32 / last));
            text += &format!("{r} {g} {b}\n");
        }
        text
    }

    #[test]
    fn a_straight_table_is_met_between_its_entries() {
        let table = cube(5, |[r, g, b]| [b, 1.0 - r, 0.5 * g + 0.25 * r]);
        let table = ColourCube::parse(&table).unwrap();
        for kind in [Interpolation::Trilinear, Interpolation::Tetrahedral] {
            let mut picture = Picture::new(PixelFormat::Gbrp, 16, 16).unwrap();
            for (plane, factor) in [(0, 7), (1, 3), (2, 1)] {
                for (at, sample) in picture.planes[plane].iter_mut().enumerate() {
                    *sample = (at * factor) as u8;
                }
            }
            let before = picture.clone();
            table.run(&mut picture, kind).unwrap();
            for at in 0..256 {
                let [g, b, r] = [0, 1, 2].map(|plane| f64::from(before.planes[plane][at]));
                let wanted = [255.0 - r, 0.5 * g + 0.25 * r, b];
                for (plane, wanted) in wanted.into_iter().enumerate() {
                    let own = f64::from(picture.planes[plane][at]);
                    assert!((own - wanted).abs() < 1.01, "{kind:?} {own} {wanted}");
                }
            }
        }
    }

    #[test]
    fn a_file_that_is_wrong_is_no_table() {
        assert!(ColourCube::parse("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        assert!(ColourCube::parse("LUT_3D_SIZE 1\n0 0 0\n").is_err());
        assert!(ColourCube::parse("LUT_3D_SIZE 99999999999\n").is_err());
        assert!(ColourCube::parse("0 0 0\n").is_err());
        assert!(ColourCube::parse("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").is_err());
        let nan = cube(2, |[r, g, b]| [r, g, b]).replace("1 1 1", "1 nan 1");
        assert!(ColourCube::parse(&nan).is_err());
        let small = cube(2, |own| own) + "DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 0 1\n";
        assert!(ColourCube::parse(&small).is_err());
    }
}
