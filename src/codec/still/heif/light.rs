//! From the samples of a codec to RGB with 8 bits: what the matrix and the range say
//! that they mean, by ITU-T H.273.

use crate::codec::ffv1::{Colours, Planar};
use crate::filter::Picture;
use crate::media::Colour;

use super::super::finished;

/// Rows red, green and blue from columns Y, U and V, where Y runs from 0 to 1, and
/// the others from -0.5 to 0.5.
fn matrix(number: u8) -> [[f32; 3]; 3] {
    // How much of Y is red and how much blue.
    let (red, blue) = match number {
        // Y, Cg and Co, which are sums and differences.
        8 => return [[1.0, -1.0, 1.0], [1.0, 1.0, 0.0], [1.0, -1.0, -1.0]],
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        // What photos have if they say nothing.
        _ => (0.299, 0.114),
    };
    let green = 1.0 - red - blue;
    let (to_blue, to_red) = (2.0 * (1.0 - blue), 2.0 * (1.0 - red));
    [[1.0, 0.0, to_red], [1.0, -to_blue * blue / green, -to_red * red / green], [1.0, to_blue, 0.0]]
}

/// How samples stand for light: which one is black, and how many steps there are up
/// to white.
#[derive(Clone, Copy)]
struct Levels {
    black: f32,
    span: f32,
}

impl Levels {
    fn of(bits: u32, is_full: bool, is_chroma: bool) -> Levels {
        let unit = (1_u32 << (bits - 8)) as f32;
        let all = ((1_u32 << bits) - 1) as f32;
        match (is_full, is_chroma) {
            (true, false) => Levels { black: 0.0, span: all },
            (true, true) => Levels { black: 128.0 * unit, span: all },
            (false, false) => Levels { black: 16.0 * unit, span: 219.0 * unit },
            (false, true) => Levels { black: 128.0 * unit, span: 224.0 * unit },
        }
    }

    #[inline(always)]
    fn light(self, sample: f32) -> f32 {
        (sample - self.black) / self.span
    }
}

#[inline(always)]
fn byte(light: f32) -> u8 {
    // Going to a whole number cuts off, and holds what is too small or too large.
    (light * 255.0 + 0.5) as u8
}

/// The picture in RGB, or in grey of the full range if it has no colours.
pub(super) fn picture(planar: &Planar, colour: Colour) -> Picture {
    let (width, height) = (planar.width as usize, planar.height as usize);
    let is_full = colour.full_range.unwrap_or(false);
    let rows = planar.planes[0].chunks_exact(width.max(1));
    let luma = Levels::of(planar.bits, is_full, false);
    let (across, down) = match planar.layout.colours {
        Colours::Grey => {
            let samples = rows.flatten().map(|&sample| byte(luma.light(sample.into())));
            return finished(width, height, 1, samples.collect());
        }
        // Green, blue and red, whether the codec calls them so or not.
        Colours::Rgb => return of_rgb(planar, Levels::of(planar.bits, true, false)),
        Colours::Yuv { across: 0, down: 0 } if colour.matrix == 0 => return of_rgb(planar, luma),
        Colours::Yuv { across, down } => (across, down),
    };
    let levels = Levels::of(planar.bits, is_full, true);
    let table = matrix(colour.matrix);
    let half = width.div_ceil(1 << across);
    let lines = height.div_ceil(1 << down);
    let mut chroma = [vec![0.0; width], vec![0.0; width]];
    let mut samples = vec![0; 3 * width * height];
    for (y, (row, out)) in rows.zip(samples.chunks_exact_mut(3 * width.max(1))).enumerate() {
        for (plane, wide) in planar.planes[1..3].iter().zip(&mut chroma) {
            let line = |at: usize| &plane[at.min(lines - 1) * half..][..half];
            let own = y >> down;
            // Of two rows of luma the first lies nearer to the chroma above.
            let other = match (down, y % 2) {
                (0, _) => own,
                (_, 0) => own.saturating_sub(1),
                _ => own + 1,
            };
            widened([line(own), line(other)], across, levels, wide);
        }
        let [u, v] = &chroma;
        let (pixels, _) = out.as_chunks_mut::<3>();
        for ((pixel, &y), (&u, &v)) in pixels.iter_mut().zip(row).zip(u.iter().zip(v)) {
            let y = luma.light(y.into());
            for (sample, [_, of_u, of_v]) in pixel.iter_mut().zip(&table) {
                *sample = byte(y + of_u * u + of_v * v);
            }
        }
    }
    finished(width, height, 3, samples)
}

/// Makes a row of chroma from the nearest one, which counts three times, and the one
/// next to it. Its samples lie on every second one of luma.
fn widened([own, other]: [&[u16]; 2], across: u32, levels: Levels, wide: &mut [f32]) {
    let between = |x: usize| {
        let x = x.min(own.len() - 1);
        levels.light((3.0 * f32::from(own[x]) + f32::from(other[x])) / 4.0)
    };
    if across == 0 {
        wide.iter_mut().enumerate().for_each(|(x, out)| *out = between(x));
        return;
    }
    let mut left = between(0);
    for (x, pair) in wide.chunks_mut(2).enumerate() {
        let right = between(x + 1);
        pair[0] = left;
        if let Some(middle) = pair.get_mut(1) {
            *middle = (left + right) / 2.0;
        }
        left = right;
    }
}

fn of_rgb(planar: &Planar, levels: Levels) -> Picture {
    let [green, blue, red] = [0, 1, 2].map(|plane| planar.planes[plane].iter());
    let pixels = red.zip(green).zip(blue);
    let samples = pixels.flat_map(|((&r, &g), &b)| [r, g, b].map(|sample| byte(levels.light(sample.into()))));
    finished(planar.width as usize, planar.height as usize, 3, samples.collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::ffv1::Layout;

    fn one(bits: u32, colours: Colours, samples: [u16; 3], matrix: u8, is_full: bool) -> Vec<u8> {
        let planar = Planar {
            pts: Default::default(),
            width: 3,
            height: 3,
            layout: Layout { colours, alpha: false },
            bits,
            planes: samples.iter().map(|&sample| vec![sample; 9]).collect(),
            concealed_macroblocks: 0,
        };
        let colour = Colour { matrix, full_range: Some(is_full), ..Colour::default() };
        let picture = picture(&planar, colour);
        let pixel = picture.planes[0].len() / 9;
        assert!(picture.planes[0].chunks(pixel).all(|other| *other == picture.planes[0][..pixel]));
        picture.planes[0][..pixel].to_vec()
    }

    #[test]
    fn colours_that_are_known() {
        let yuv = |across, down| Colours::Yuv { across, down };
        // Black, white and red as cameras and as films have them.
        assert_eq!(one(8, yuv(1, 1), [16, 128, 128], 1, false), [0, 0, 0]);
        assert_eq!(one(10, yuv(1, 0), [940, 512, 512], 9, false), [255, 255, 255]);
        assert_eq!(one(8, yuv(1, 1), [76, 85, 255], 6, true), [254, 0, 0]);
        assert_eq!(one(12, yuv(0, 0), [1001, 1637, 3840], 1, false), [255, 0, 0]);
        // Green, blue and red.
        assert_eq!(one(8, yuv(0, 0), [10, 20, 30], 0, true), [30, 10, 20]);
        assert_eq!(one(10, Colours::Rgb, [1023, 0, 512], 2, false), [128, 255, 0]);
        // Green has the most of Cg.
        assert_eq!(one(8, yuv(0, 0), [128, 255, 128], 8, true)[1], 255);
        assert_eq!(one(8, Colours::Grey, [126, 0, 0], 1, false), [128]);
    }
}
