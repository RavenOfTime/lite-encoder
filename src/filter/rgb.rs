//! From 4:2:0 to planar RGB and back, at the same size.
//!
//! [`Scaler`](super::Scaler) does this too and every other conversion, but far
//! too slowly for filters that need it for every picture. What comes out is the
//! same but for rounding: chroma lies on every second luma sample across and
//! between two of them down, and is doubled and halved with the bicubic kernel
//! that ffmpeg takes (b = 0, c = 0.6).

use super::blur::{limited, rounded};
use super::format::{Picture, PixelFormat};
use super::{Matrix, Range};
use crate::avx2::{self, Kernel};
use crate::{Error, Result};

/// The kernel 1.75, 1.25, 0.75 and 0.25 samples from its middle.
const FAR: [f32; 4] = [-0.028_125, -0.084_375, 0.240_625, 0.871_875];
/// And 1.5 and 0.5 samples from it.
const HALF: [f32; 2] = [-0.075, 0.575];

/// How many samples a row of chroma goes on beyond both of its ends, before it
/// is doubled and before it is halved.
const PAD: usize = 2;
const WIDE: usize = 4;

/// The rows of whole chroma that one row of halved chroma is made of.
const TAPS: usize = 8;

type Table = [[f32; 3]; 3];

/// How samples of YUV stand for light.
#[derive(Clone, Copy)]
struct Levels {
    black: f32,
    /// How many steps of luma and of chroma go from end to end.
    spans: [f32; 2],
}

impl Levels {
    fn of(range: Range) -> Self {
        match range {
            Range::Limited => Levels { black: 16.0, spans: [219.0, 224.0] },
            Range::Full => Levels { black: 0.0, spans: [255.0, 255.0] },
        }
    }
}

fn check(picture: &Picture, format: PixelFormat) -> Result<()> {
    picture.check()?;
    if picture.format != format {
        let (wanted, given) = (format.name(), picture.format.name());
        return Err(Error::Spec(format!("this takes {wanted}, not {given}")));
    }
    Ok(())
}

/// The row at `at`, or the last one in that direction.
fn inside(at: isize, rows: usize) -> usize {
    at.clamp(0, rows as isize - 1) as usize
}

/// What multiplies samples of YUV, from which their zero is taken, to get RGB.
fn table_to_rgb(matrix: Matrix, levels: Levels) -> Table {
    let table = matrix.yuv_to_rgb().map(|row| row.map(|number| number as f32));
    let [luma, chroma] = levels.spans.map(|span| 255.0 / span);
    table.map(|[y, u, v]| [y * luma, u * chroma, v * chroma])
}

fn table_to_yuv(matrix: Matrix, levels: Levels) -> Table {
    let [y, u, v] = matrix.rgb_to_yuv().map(|row| row.map(|number| number as f32));
    let [luma, chroma] = levels.spans.map(|span| span / 255.0);
    [y.map(|n| n * luma), u.map(|n| n * chroma), v.map(|n| n * chroma)]
}

/// The planes of a planar RGB picture as red, green and blue.
pub(super) fn channels_mut(picture: &mut Picture) -> Result<[&mut Vec<u8>; 3]> {
    check(picture, PixelFormat::Gbrp)?;
    match &mut picture.planes[..] {
        [green, blue, red] => Ok([red, green, blue]),
        _ => Err(Error::Spec("gbrp has three planes".into())),
    }
}

/// A yuv420p or yuv444p picture in planar RGB.
pub fn to_rgb(picture: &Picture, matrix: Matrix, range: Range) -> Result<Picture> {
    let is_whole = picture.format == PixelFormat::Yuv444p;
    check(picture, if is_whole { PixelFormat::Yuv444p } else { PixelFormat::Yuv420p })?;
    let (width, height) = (picture.width as usize, picture.height as usize);
    let mut out = Picture::new(PixelFormat::Gbrp, picture.width, picture.height)?;
    let (half, rows) = (width.div_ceil(2), height.div_ceil(2));
    let levels = Levels::of(range);
    let table = table_to_rgb(matrix, levels);
    let mut narrow = [(); 2].map(|()| vec![0.0; half + 2 * PAD]);
    let mut wide = [(); 2].map(|()| vec![0.0; 2 * half]);
    let [red, green, blue] = channels_mut(&mut out)?;
    let rgb = red.chunks_mut(width).zip(green.chunks_mut(width)).zip(blue.chunks_mut(width));
    for (y, ((red, green), blue)) in rgb.enumerate() {
        let own = (y / 2) as isize;
        // The first of two rows lies nearer to the chroma above.
        let (first, weights) = match y % 2 {
            0 => (own - 2, [FAR[0], FAR[2], FAR[3], FAR[1]]),
            _ => (own - 1, [FAR[1], FAR[3], FAR[2], FAR[0]]),
        };
        for (plane, (narrow, wide)) in (1..).zip(narrow.iter_mut().zip(&mut wide)) {
            if is_whole {
                let row = wide.iter_mut().zip(picture.row(plane, y));
                row.for_each(|(out, own)| *out = f32::from(*own) - 128.0);
                continue;
            }
            let rows = [0, 1, 2, 3].map(|n| picture.row(plane, inside(first + n, rows)));
            avx2::run(Double { rows, weights, narrow, wide });
        }
        let chroma = [&wide[0][..width], &wide[1][..width]];
        let luma = picture.row(0, y);
        avx2::run(RowToRgb { luma, chroma, table: &table, black: levels.black, out: [red, green, blue] });
    }
    Ok(out)
}

/// Makes a row of chroma as wide as luma, less 128.
struct Double<'a> {
    rows: [&'a [u8]; 4],
    weights: [f32; 4],
    narrow: &'a mut [f32],
    wide: &'a mut [f32],
}

impl Kernel for Double<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Double { rows: [a, b, c, d], weights, narrow, wide } = self;
        let half = a.len();
        let rows = a.iter().zip(b).zip(c.iter().zip(d));
        for (out, ((a, b), (c, d))) in narrow[PAD..PAD + half].iter_mut().zip(rows) {
            *out = weights[0] * f32::from(*a)
                + weights[1] * f32::from(*b)
                + weights[2] * f32::from(*c)
                + weights[3] * f32::from(*d)
                - 128.0;
        }
        extend(narrow, PAD);
        let (own, next) = (&narrow[PAD..][..half], &narrow[PAD + 1..][..half]);
        let (before, after) = (&narrow[PAD - 1..][..half], &narrow[PAD + 2..][..half]);
        let (pairs, _) = wide.as_chunks_mut::<2>();
        let near = own.iter().zip(next).zip(before.iter().zip(after));
        for (pair, ((own, next), (before, after))) in pairs.iter_mut().zip(near) {
            *pair = [*own, HALF[1] * (own + next) + HALF[0] * (before + after)];
        }
    }
}

/// Repeat the ends of a row in the `pad` places beyond them.
#[inline(always)]
fn extend(row: &mut [f32], pad: usize) {
    let last = row.len() - pad;
    let ends = [row[pad], row[last - 1]];
    row[..pad].fill(ends[0]);
    row[last..].fill(ends[1]);
}

struct RowToRgb<'a> {
    luma: &'a [u8],
    chroma: [&'a [f32]; 2],
    table: &'a Table,
    black: f32,
    out: [&'a mut [u8]; 3],
}

impl Kernel for RowToRgb<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let RowToRgb { luma, chroma: [u, v], table, black, out: [red, green, blue] } = self;
        let [[scale, _, red_v], [_, green_u, green_v], [_, blue_u, _]] = *table;
        let out = red.iter_mut().zip(green).zip(blue);
        for (((red, green), blue), ((y, u), v)) in out.zip(luma.iter().zip(u).zip(v)) {
            let y = (f32::from(*y) - black) * scale;
            *red = rounded(limited(y + red_v * v));
            *green = rounded(limited(y + green_u * u + green_v * v));
            *blue = rounded(limited(y + blue_u * u));
        }
    }
}

/// A picture in planar RGB as yuv420p.
pub fn to_yuv(picture: &Picture, matrix: Matrix, range: Range) -> Result<Picture> {
    check(picture, PixelFormat::Gbrp)?;
    let (width, height) = (picture.width as usize, picture.height as usize);
    let mut out = Picture::new(PixelFormat::Yuv420p, picture.width, picture.height)?;
    let (half, rows) = (width.div_ceil(2), height.div_ceil(2));
    let levels = Levels::of(range);
    let table = table_to_yuv(matrix, levels);
    let mut wide = [(); 2].map(|()| vec![0.0; width + 2 * WIDE]);
    // The last rows of halved chroma, each in the place of its number.
    let mut kept = [(); 2].map(|()| vec![0.0; TAPS * half]);
    let [luma, u, v] = &mut out.planes[..] else {
        return Err(Error::Spec("yuv420p has three planes".into()));
    };
    let mut chroma = u.chunks_mut(half).zip(v.chunks_mut(half)).enumerate().peekable();
    for (y, luma) in luma.chunks_mut(width).enumerate() {
        let rgb = [2, 0, 1].map(|plane| picture.row(plane, y));
        let [wide_u, wide_v] = &mut wide;
        let [kept_u, kept_v] = &mut kept;
        let own = y % TAPS * half..(y % TAPS + 1) * half;
        avx2::run(RowToYuv {
            rgb,
            table: &table,
            black: levels.black,
            luma,
            wide: [wide_u, wide_v],
            half: [&mut kept_u[own.clone()], &mut kept_v[own]],
        });
        // A row of chroma needs four rows of the picture on either side.
        let is_last = y + 1 == height;
        let ready = if is_last { rows } else { (y + 2).saturating_sub(TAPS / 2) / 2 };
        while let Some((at, (u, v))) = chroma.next_if(|(at, _)| *at < ready) {
            for (kept, out) in kept.iter().zip([u, v]) {
                let first = 2 * at as isize - 3;
                let rows = [0, 1, 2, 3, 4, 5, 6, 7].map(|n| {
                    let row = inside(first + n, height) % TAPS;
                    &kept[row * half..][..half]
                });
                avx2::run(Halve { rows, out });
            }
        }
    }
    Ok(out)
}

struct RowToYuv<'a> {
    /// Red, green and blue.
    rgb: [&'a [u8]; 3],
    table: &'a Table,
    black: f32,
    luma: &'a mut [u8],
    wide: [&'a mut [f32]; 2],
    /// Chroma for every second sample.
    half: [&'a mut [f32]; 2],
}

impl Kernel for RowToYuv<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let RowToYuv { rgb: [red, green, blue], table, black, luma, wide: [u, v], half } = self;
        let width = luma.len();
        let [to_y, to_u, to_v] = table;
        let rgb = red.iter().zip(green).zip(blue);
        for (luma, ((red, green), blue)) in luma.iter_mut().zip(rgb) {
            let (red, green, blue) = (f32::from(*red), f32::from(*green), f32::from(*blue));
            *luma = rounded(limited(to_y[0] * red + to_y[1] * green + to_y[2] * blue + black));
        }
        for (wide, by) in [(&mut *u, to_u), (&mut *v, to_v)] {
            let rgb = red.iter().zip(green).zip(blue);
            for (out, ((red, green), blue)) in wide[WIDE..WIDE + width].iter_mut().zip(rgb) {
                let (red, green, blue) = (f32::from(*red), f32::from(*green), f32::from(*blue));
                *out = by[0] * red + by[1] * green + by[2] * blue;
            }
            extend(wide, WIDE);
        }
        for (wide, out) in [&*u, &*v].into_iter().zip(half) {
            // Every second sample from three before the first on.
            let (pairs, _) = wide[WIDE - 3..].as_chunks::<2>();
            let count = out.len();
            let odd = |n: usize| &pairs[n..n + count];
            let near = odd(0).iter().zip(odd(1)).zip(odd(2).iter().zip(odd(3)));
            for (out, ((a, b), (c, d))) in out.iter_mut().zip(near) {
                *out = 0.5 * (b[1] + HALF[1] * (b[0] + c[0]) + HALF[0] * (a[0] + d[0]));
            }
        }
    }
}

/// Makes one row of chroma of eight.
struct Halve<'a> {
    rows: [&'a [f32]; TAPS],
    out: &'a mut [u8],
}

impl Kernel for Halve<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Halve { rows, out } = self;
        let count = out.len();
        let rows = rows.map(|row| &row[..count]);
        for (x, out) in out.iter_mut().enumerate() {
            let pair = |n: usize| rows[n][x] + rows[TAPS - 1 - n][x];
            let sum = FAR[0] * pair(0) + FAR[1] * pair(1) + FAR[2] * pair(2) + FAR[3] * pair(3);
            *out = rounded(limited(0.5 * sum + 128.0));
        }
    }
}

/// A planar RGB picture as rgba, which is opaque without `alpha`.
pub fn pack(picture: &Picture, alpha: Option<&Picture>) -> Result<Picture> {
    check(picture, PixelFormat::Gbrp)?;
    if let Some(alpha) = alpha {
        check(alpha, PixelFormat::Gray)?;
        if (alpha.width, alpha.height) != (picture.width, picture.height) {
            return Err(Error::Spec("the opacity has another size than the picture".into()));
        }
    }
    let mut out = Picture::new(PixelFormat::Rgba, picture.width, picture.height)?;
    let opaque = vec![255; picture.width as usize];
    let stride = out.strides[0];
    for (y, out) in out.planes[0].chunks_mut(stride).enumerate() {
        let alpha = alpha.map_or(&opaque[..], |alpha| alpha.row(0, y));
        let (pixels, _) = out.as_chunks_mut::<4>();
        let rgb = picture.row(2, y).iter().zip(picture.row(0, y)).zip(picture.row(1, y));
        for (pixel, (((red, green), blue), alpha)) in pixels.iter_mut().zip(rgb.zip(alpha)) {
            *pixel = [*red, *green, *blue, *alpha];
        }
    }
    Ok(out)
}

/// A picture in any kind of RGB, or in grey of the full range, as planar RGB
/// and what its opacity is, if there is any.
pub fn unpack(picture: &Picture) -> Result<(Picture, Option<Picture>)> {
    picture.check()?;
    let format = picture.format;
    let channels = format.channel_count();
    if !matches!(format.family(), super::format::Family::Rgb | super::format::Family::Gray) {
        return Err(Error::Spec(format!("{} is not RGB", format.name())));
    }
    let mut out = Picture::new(PixelFormat::Gbrp, picture.width, picture.height)?;
    let width = picture.width as usize;
    let copy = |channel: usize, to: &mut [u8]| {
        let place = format.place(channel);
        for (y, to) in to.chunks_mut(width).enumerate() {
            let from = picture.row(place.plane, y)[place.offset..].iter().step_by(place.step);
            to.iter_mut().zip(from).for_each(|(to, from)| *to = *from);
        }
    };
    for (channel, to) in channels_mut(&mut out)?.into_iter().enumerate() {
        copy(if channels == 1 { 0 } else { channel }, to);
    }
    if channels < 4 {
        return Ok((out, None));
    }
    let mut alpha = Picture::new(PixelFormat::Gray, picture.width, picture.height)?;
    copy(3, &mut alpha.planes[0]);
    Ok((out, Some(alpha)))
}

#[cfg(test)]
mod tests {
    use super::super::{Kernel as Taps, ScaleJob, Scaler};
    use super::*;

    /// Shapes with soft and hard edges, and noise.
    fn scene(width: u32, height: u32) -> Picture {
        let mut picture = Picture::new(PixelFormat::Yuv420p, width, height).unwrap();
        let mut state = 7_u32;
        for plane in 0..3 {
            let (row, _) = picture.format.plane_size(plane, width, height);
            for (n, sample) in picture.planes[plane].iter_mut().enumerate() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let (x, y) = (n % row, n / row);
                let wave = (x as f32 * 0.21 + plane as f32).sin() * (y as f32 * 0.17).cos();
                let edge = if (x / 9 + y / 7) % 3 == 0 { 25.0 } else { 0.0 };
                *sample = (120.0 + 50.0 * wave + edge + (state >> 28) as f32) as u8;
            }
        }
        picture
    }

    /// The scaler, which is checked against another program, is right.
    #[test]
    fn it_does_what_the_scaler_does() {
        for (width, height) in [(1, 1), (2, 2), (3, 5), (64, 48), (97, 31), (16, 9)] {
            for (matrix, range) in
                [(Matrix::Bt601, Range::Limited), (Matrix::Bt709, Range::Limited), (Matrix::Bt709, Range::Full)]
            {
                let job = |out_format, in_range, out_range| ScaleJob {
                    out_width: width,
                    out_height: height,
                    out_format,
                    kernel: Taps::Bicubic { b: 0.0, c: 0.6 },
                    matrix,
                    in_range,
                    out_range,
                };
                let there = job(PixelFormat::Gbrp, range, Range::Full);
                let there = Scaler::new(width, height, PixelFormat::Yuv420p, &there).unwrap();
                let back = job(PixelFormat::Yuv420p, Range::Full, range);
                let back = Scaler::new(width, height, PixelFormat::Gbrp, &back).unwrap();
                let from = scene(width, height);
                let near = |ours: &Picture, theirs: &Picture| {
                    for plane in 0..3 {
                        let (across, down) = ours.format.plane_size(plane, width, height);
                        let pairs = ours.planes[plane].iter().zip(&theirs.planes[plane]);
                        for (at, (a, b)) in pairs.enumerate() {
                            // Within three samples of an edge the two round
                            // in other places.
                            let (x, y) = (at % across, at / across);
                            let is_inside = (3..across.max(3) - 3).contains(&x)
                                && (3..down.max(3) - 3).contains(&y);
                            let most = if is_inside { 0 } else { 3 };
                            assert!(a.abs_diff(*b) <= most, "{a} {b} at {x},{y}: {width}x{height} {matrix:?}");
                        }
                    }
                };
                let rgb = to_rgb(&from, matrix, range).unwrap();
                near(&rgb, &there.run(&from).unwrap());
                near(&to_yuv(&rgb, matrix, range).unwrap(), &back.run(&rgb).unwrap());
            }
        }
    }

    #[test]
    fn rgb_is_packed_and_unpacked() {
        let rgb = to_rgb(&scene(21, 7), Matrix::Bt601, Range::Limited).unwrap();
        let mut alpha = Picture::new(PixelFormat::Gray, 21, 7).unwrap();
        alpha.planes[0].iter_mut().zip(0..).for_each(|(alpha, n)| *alpha = n);
        let packed = pack(&rgb, Some(&alpha)).unwrap();
        assert_eq!(packed.planes[0][4 * 30..][..4], [rgb.planes[2][30], rgb.planes[0][30], rgb.planes[1][30], 30]);
        assert_eq!(unpack(&packed).unwrap(), (rgb.clone(), Some(alpha)));
        assert_eq!(pack(&rgb, None).unwrap().planes[0][3], 255);
        assert_eq!(unpack(&rgb).unwrap(), (rgb, None));
        assert!(unpack(&scene(4, 4)).is_err() && to_yuv(&scene(4, 4), Matrix::Bt601, Range::Full).is_err());
    }
}
