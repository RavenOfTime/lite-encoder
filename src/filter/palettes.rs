//! Drawing pictures with the colours of a palette alone.

use super::format::{Picture, PixelFormat};
use crate::codec::gif::{Matcher, Palette};
use crate::{Error, Result};

/// The ordered dither of B. Bayer, whose numbers go from 0 to 63.
use crate::codec::gif::BAYER;

/// How colours that are not in the palette are shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteDither {
    None,
    /// A pattern that stays where it is. Every step makes it half as strong.
    Bayer(u32),
    /// What a pixel is off goes on to those after it.
    Heckbert,
    FloydSteinberg,
    Sierra2,
    Sierra2Lite,
    Sierra3,
    Burkes,
    Atkinson,
}

/// Which pixels get a part of the error: how far to the right and below, and
/// how much of the whole. The whole is the last number.
type Spread = (&'static [(isize, usize, i32)], i32);

impl PaletteDither {
    fn spread(self) -> Option<Spread> {
        Some(match self {
            PaletteDither::None | PaletteDither::Bayer(_) => return None,
            PaletteDither::Heckbert => (&[(1, 0, 3), (0, 1, 3), (1, 1, 2)], 8),
            PaletteDither::FloydSteinberg => (&[(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)], 16),
            PaletteDither::Sierra2 => (
                &[(1, 0, 4), (2, 0, 3), (-2, 1, 1), (-1, 1, 2), (0, 1, 3), (1, 1, 2), (2, 1, 1)],
                16,
            ),
            PaletteDither::Sierra2Lite => (&[(1, 0, 2), (-1, 1, 1), (0, 1, 1)], 4),
            PaletteDither::Sierra3 => (
                &[
                    (1, 0, 5),
                    (2, 0, 3),
                    (-2, 1, 2),
                    (-1, 1, 4),
                    (0, 1, 5),
                    (1, 1, 4),
                    (2, 1, 2),
                    (-1, 2, 2),
                    (0, 2, 3),
                    (1, 2, 2),
                ],
                32,
            ),
            PaletteDither::Burkes => (
                &[(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2)],
                32,
            ),
            PaletteDither::Atkinson => {
                (&[(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)], 8)
            }
        })
    }
}

/// How far a [`Spread`] goes to either side, and how many rows it takes.
const REACH: usize = 2;
const ROWS: usize = 3;

/// Turns pictures in RGB into those with the colours of a palette.
pub struct PaletteUser {
    matcher: Matcher,
    dither: PaletteDither,
    /// Whether what is the same as in the picture before stays as it was drawn.
    keeps_same: bool,
    /// The last picture, and what became of it.
    before: Option<[Picture; 2]>,
}

/// A part of a picture: its columns and its rows.
type Part = (std::ops::Range<usize>, std::ops::Range<usize>);

impl PaletteUser {
    /// With `keeps_same` only the rectangle is drawn that has changed.
    pub fn new(palette: &Palette, dither: PaletteDither, keeps_same: bool) -> Result<Self> {
        if palette.colours().is_empty() {
            return Err(Error::Spec("the palette has no colour".into()));
        }
        Ok(PaletteUser { matcher: Matcher::new(palette), dither, keeps_same, before: None })
    }

    /// Give every pixel of a gbrp picture a colour of the palette.
    pub fn run(&mut self, picture: &Picture) -> Result<Picture> {
        picture.check()?;
        if picture.format != PixelFormat::Gbrp {
            return Err(Error::Spec(format!("this takes gbrp, not {}", picture.format.name())));
        }
        let size = (picture.width as usize, picture.height as usize);
        let is_alike = |[before, _]: &[Picture; 2]| {
            (before.width, before.height) == (picture.width, picture.height)
        };
        let before = self.before.take().filter(is_alike);
        let (mut out, part) = match before {
            Some([before, out]) => {
                let part = changed(&before, picture);
                (out, part)
            }
            None => {
                let out = Picture::new(PixelFormat::Gbrp, picture.width, picture.height)?;
                (out, Some((0..size.0, 0..size.1)))
            }
        };
        if let Some(part) = part {
            match self.dither.spread() {
                Some(spread) => self.diffuse(picture, &mut out, part, spread),
                None => self.draw(picture, &mut out, part),
            }
        }
        if self.keeps_same {
            self.before = Some([picture.clone(), out.clone()]);
        }
        Ok(out)
    }

    /// The nearest colour for each pixel, which may have a pattern on top.
    fn draw(&mut self, picture: &Picture, out: &mut Picture, (columns, rows): Part) {
        let pattern: [[i32; 8]; 8] = match self.dither {
            PaletteDither::Bayer(scale) => {
                let half = 32 >> scale.min(5);
                BAYER.map(|row| row.map(|value| i32::from(value >> scale.min(6)) - half))
            }
            _ => [[0; 8]; 8],
        };
        let width = picture.width as usize;
        for y in rows {
            let rgb = [2, 0, 1].map(|plane| &picture.row(plane, y)[columns.clone()]);
            let place = y * width + columns.start..y * width + columns.end;
            let [green, blue, red] = &mut out.planes[..] else { return };
            let to = red[place.clone()].iter_mut().zip(&mut green[place.clone()]);
            let to = to.zip(&mut blue[place]);
            let from = rgb[0].iter().zip(rgb[1]).zip(rgb[2]);
            let pattern = &pattern[y % 8];
            for (x, (((red, green), blue), ((r, g), b))) in columns.clone().zip(to.zip(from)) {
                let more = pattern[x % 8];
                let wanted = [*r, *g, *b].map(|own| (i32::from(own) + more).clamp(0, 255) as u8);
                let index = self.matcher.nearest(wanted);
                [*red, *green, *blue] = self.matcher.colour(index);
            }
        }
    }

    fn diffuse(&mut self, picture: &Picture, out: &mut Picture, part: Part, spread: Spread) {
        match self.dither {
            // These two are the ones that are used, and are faster when the
            // compiler knows what they do.
            PaletteDither::Sierra2Lite => {
                self.diffuse_with(picture, out, part, |errors, x, error| {
                    let [own, below, _] = errors;
                    for i in 0..3 {
                        own[x + REACH + 1][i] += 2 * error[i];
                        below[x + REACH - 1][i] += error[i];
                        below[x + REACH][i] += error[i];
                    }
                    2
                })
            }
            PaletteDither::FloydSteinberg => {
                self.diffuse_with(picture, out, part, |errors, x, error| {
                    let [own, below, _] = errors;
                    for i in 0..3 {
                        own[x + REACH + 1][i] += 7 * error[i];
                        below[x + REACH - 1][i] += 3 * error[i];
                        below[x + REACH][i] += 5 * error[i];
                        below[x + REACH + 1][i] += error[i];
                    }
                    4
                })
            }
            _ => {
                let (places, whole) = spread;
                let shift = whole.trailing_zeros();
                self.diffuse_with(picture, out, part, |errors, x, error| {
                    for &(right, below, part) in places {
                        let place = (x + REACH).wrapping_add_signed(right);
                        for (sum, error) in errors[below][place].iter_mut().zip(error) {
                            *sum += part * error;
                        }
                    }
                    shift
                })
            }
        }
    }

    /// `hand_on` puts parts of an error where they go, and returns the power of
    /// two that they are parts of. That is always the same.
    #[inline(always)]
    fn diffuse_with(
        &mut self,
        picture: &Picture,
        out: &mut Picture,
        (columns, rows): Part,
        hand_on: impl Fn(&mut [Vec<[i32; 3]>; ROWS], usize, [i32; 3]) -> u32,
    ) {
        let width = picture.width as usize;
        let mut errors: [Vec<[i32; 3]>; ROWS] =
            std::array::from_fn(|_| vec![[0; 3]; columns.len() + 2 * REACH]);
        let shift = hand_on(&mut errors, 0, [0; 3]);
        let half = 1 << shift >> 1;
        for y in rows {
            let rgb = [2, 0, 1].map(|plane| &picture.row(plane, y)[columns.clone()]);
            let place = y * width + columns.start..y * width + columns.end;
            let [green, blue, red] = &mut out.planes[..] else { return };
            let to = red[place.clone()].iter_mut().zip(&mut green[place.clone()]);
            let to = to.zip(&mut blue[place]);
            let from = rgb[0].iter().zip(rgb[1]).zip(rgb[2]);
            for (x, (((red, green), blue), ((r, g), b))) in to.zip(from).enumerate() {
                let more = errors[0][x + REACH];
                let own = [*r, *g, *b].map(i32::from);
                let wanted: [i32; 3] =
                    std::array::from_fn(|i| (own[i] + ((more[i] + half) >> shift)).clamp(0, 255));
                let index = self.matcher.nearest(wanted.map(|value| value as u8));
                let found = self.matcher.colour(index);
                [*red, *green, *blue] = found;
                hand_on(&mut errors, x, std::array::from_fn(|i| wanted[i] - i32::from(found[i])));
            }
            errors[0].fill([0; 3]);
            errors.rotate_left(1);
        }
    }
}

/// The smallest rectangle with all that differs in two pictures of one size.
fn changed(before: &Picture, now: &Picture) -> Option<Part> {
    let (mut columns, mut rows) = (now.width as usize..0, now.height as usize..0);
    for y in 0..now.height as usize {
        for plane in 0..3 {
            let (one, other) = (before.row(plane, y), now.row(plane, y));
            if one == other {
                continue;
            }
            let differ = |(a, b): (&u8, &u8)| a != b;
            let first = one.iter().zip(other).position(differ).unwrap_or(0);
            let last = one.iter().zip(other).rposition(differ).unwrap_or(0);
            columns = columns.start.min(first)..columns.end.max(last + 1);
            rows = rows.start.min(y)..y + 1;
        }
    }
    (!rows.is_empty()).then_some((columns, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slope from black to white, with a tint.
    fn slope() -> Picture {
        let mut picture = Picture::new(PixelFormat::Gbrp, 64, 32).unwrap();
        for plane in 0..3 {
            for (at, sample) in picture.planes[plane].iter_mut().enumerate() {
                *sample = (at % 64 * 4 / (1 + plane / 2)) as u8;
            }
        }
        picture
    }

    fn mean(picture: &Picture) -> f64 {
        let sum: u64 = picture.planes.iter().flatten().map(|&sample| u64::from(sample)).sum();
        sum as f64 / (3 * picture.planes[0].len()) as f64
    }

    #[test]
    fn dither_keeps_the_mean_and_the_nearest_colour_does_not() {
        // All corners, so that every colour is between some of these.
        let corner = |at: u8| [at & 1, at >> 1 & 1, at >> 2].map(|is| is * 255);
        let colours: Vec<[u8; 3]> = (0..8).map(corner).collect();
        let palette = Palette::new(colours.clone()).unwrap();
        let picture = slope();
        for dither in [
            PaletteDither::Heckbert,
            PaletteDither::FloydSteinberg,
            PaletteDither::Sierra2,
            PaletteDither::Sierra2Lite,
            PaletteDither::Sierra3,
            PaletteDither::Burkes,
        ] {
            let mut user = PaletteUser::new(&palette, dither, false).unwrap();
            let out = user.run(&picture).unwrap();
            assert!((mean(&out) - mean(&picture)).abs() < 3.0, "{dither:?} {}", mean(&out));
            let [green, blue, red] = &out.planes[..] else { panic!() };
            let mut pixels = red.iter().zip(green).zip(blue);
            assert!(pixels.all(|((r, g), b)| colours.contains(&[*r, *g, *b])));
        }
    }

    /// The two that have loops of their own hand on the shares of their names.
    #[test]
    fn the_next_pixel_gets_its_share() {
        let palette = Palette::new(vec![[0; 3], [255; 3]]).unwrap();
        // The first grey becomes black, and 7 or 8 parts of 16 of it go on.
        for (dither, grey, second) in [
            (PaletteDither::FloydSteinberg, 90, 255),
            (PaletteDither::FloydSteinberg, 87, 0),
            (PaletteDither::Sierra2Lite, 87, 255),
            (PaletteDither::Sierra2Lite, 83, 0),
        ] {
            let mut picture = Picture::new(PixelFormat::Gbrp, 2, 1).unwrap();
            picture.planes.iter_mut().for_each(|plane| plane.fill(grey));
            let mut user = PaletteUser::new(&palette, dither, false).unwrap();
            let out = user.run(&picture).unwrap();
            assert_eq!(out.planes[0], [0, second], "{dither:?} {grey}");
        }
    }

    #[test]
    fn every_spread_hands_on_the_whole() {
        for dither in [
            PaletteDither::Heckbert,
            PaletteDither::FloydSteinberg,
            PaletteDither::Sierra2,
            PaletteDither::Sierra2Lite,
            PaletteDither::Sierra3,
            PaletteDither::Burkes,
        ] {
            let (parts, whole) = dither.spread().unwrap();
            assert_eq!(parts.iter().map(|(_, _, part)| part).sum::<i32>(), whole, "{dither:?}");
        }
        // This one leaves out a quarter, so that light parts stay light.
        let (parts, whole) = PaletteDither::Atkinson.spread().unwrap();
        assert_eq!(4 * parts.iter().map(|(_, _, part)| part).sum::<i32>(), 3 * whole);
    }

    #[test]
    fn what_stays_is_not_drawn_again() {
        let palette = Palette::new(vec![[0; 3], [255; 3], [90, 90, 90]]).unwrap();
        let mut user = PaletteUser::new(&palette, PaletteDither::FloydSteinberg, true).unwrap();
        let mut picture = slope();
        let before = user.run(&picture).unwrap();
        picture.planes[0][5 * 64 + 7] ^= 0x80;
        let after = user.run(&picture).unwrap();
        let mut places = before.planes[0].iter().zip(&after.planes[0]).enumerate();
        assert!(places.all(|(at, (a, b))| a == b || at == 5 * 64 + 7));
        // Without that the error of a pixel goes over all behind it.
        assert_eq!(changed(&picture, &picture), None);
    }
}
