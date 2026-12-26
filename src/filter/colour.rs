//! Colour conversion: how sample values map to light levels in each range,
//! and the matrices between YUV and RGB.
//!
//! Every conversion here is linear, so each one comes down to one [`Mix`] per
//! output channel: a weighted sum of the input channels plus a constant, from
//! input sample values straight to output sample values.

use super::format::{Family, PixelFormat};

/// The matrix between YUV and RGB, whichever side is YUV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
    /// BT.2020 with non-constant luminance.
    Bt2020Ncl,
}

/// Which sample values stand for black and white. RGB is always full range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Range {
    /// In 8 bits, Y from 16 to 235, and U and V from 16 to 240 around 128.
    Limited,
    /// Every value the sample can hold.
    Full,
}

impl Matrix {
    /// How much of Y comes from red, and how much from blue. The rest is
    /// green.
    fn red_and_blue(self) -> (f64, f64) {
        match self {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020Ncl => (0.2627, 0.0593),
        }
    }

    /// Rows R, G, B from columns Y, U, V. Y, R, G and B run from 0 to 1, and
    /// U and V from -0.5 to 0.5.
    pub(super) fn yuv_to_rgb(self) -> [[f64; 3]; 3] {
        let (red, blue) = self.red_and_blue();
        let green = 1.0 - red - blue;
        // U is (B - Y) scaled so that it ends at 0.5, and V is the same for R.
        let (u_to_blue, v_to_red) = (2.0 * (1.0 - blue), 2.0 * (1.0 - red));
        [
            [1.0, 0.0, v_to_red],
            [1.0, -u_to_blue * blue / green, -v_to_red * red / green],
            [1.0, u_to_blue, 0.0],
        ]
    }

    /// Rows Y, U, V from columns R, G, B.
    pub(super) fn rgb_to_yuv(self) -> [[f64; 3]; 3] {
        let (red, blue) = self.red_and_blue();
        let green = 1.0 - red - blue;
        let (u_to_blue, v_to_red) = (2.0 * (1.0 - blue), 2.0 * (1.0 - red));
        [
            [red, green, blue],
            [-red / u_to_blue, -green / u_to_blue, 0.5],
            [0.5, -green / v_to_red, -blue / v_to_red],
        ]
    }
}

/// How a channel's sample values map to levels: `value = zero + span * level`.
#[derive(Debug, Clone, Copy)]
struct Levels {
    /// The sample value of level 0.
    zero: f64,
    /// Sample values from level 0 to level 1.
    span: f64,
}

fn levels(format: PixelFormat, range: Range, channel: usize) -> Levels {
    let top = f64::from((1u32 << format.bits()) - 1);
    // The limited range is given in 8 bits, and more bits only multiply it.
    let unit = f64::from(1u32 << (format.bits() - 8));
    let is_chroma = format.family() == Family::Yuv && channel > 0;
    let is_full = format.range(range) == Range::Full;
    match (is_full, is_chroma) {
        (true, false) => Levels {
            zero: 0.0,
            span: top,
        },
        (true, true) => Levels {
            zero: 128.0 * unit,
            span: top,
        },
        (false, false) => Levels {
            zero: 16.0 * unit,
            span: 219.0 * unit,
        },
        (false, true) => Levels {
            zero: 128.0 * unit,
            span: 224.0 * unit,
        },
    }
}

impl PixelFormat {
    /// The range of samples in this format when `range` is asked for.
    pub(crate) fn range(self, range: Range) -> Range {
        match self.family() {
            Family::Rgb => Range::Full,
            Family::Yuv | Family::Gray => range,
        }
    }
}

/// One output channel as a sum over input channels, in sample values.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mix {
    /// An input channel and what to multiply its samples by.
    pub terms: Vec<(usize, f32)>,
    pub add: f32,
}

/// Whether the conversion mixes channels: YUV to RGB, or RGB to Y or YUV. A
/// grey input only has its Y repeated in R, G and B.
pub(crate) fn has_matrix(input: PixelFormat, output: PixelFormat) -> bool {
    matches!(
        (input.family(), output.family()),
        (Family::Yuv, Family::Rgb) | (Family::Rgb, Family::Yuv | Family::Gray)
    )
}

/// What each channel of `output` is made of.
pub(crate) fn mixes(
    (input, in_range): (PixelFormat, Range),
    (output, out_range): (PixelFormat, Range),
    matrix: Matrix,
) -> Vec<Mix> {
    let table = match (input.family(), output.family()) {
        (Family::Rgb, Family::Rgb) => None,
        (Family::Rgb, _) => Some(matrix.rgb_to_yuv()),
        (_, Family::Rgb) => Some(matrix.yuv_to_rgb()),
        _ => None,
    };
    let is_alpha = |channel| channel == 3;
    (0..output.channel_count())
        .map(|channel| {
            let to = levels(output, out_range, channel);
            if is_alpha(channel) && input.channel_count() < 4 {
                // Without an alpha channel the input is opaque.
                return Mix {
                    terms: Vec::new(),
                    add: (to.zero + to.span) as f32,
                };
            }
            let mut add = to.zero;
            let mut terms = Vec::new();
            // The input's alpha only ever feeds the output's alpha, and a
            // grey input lacks U and V, which stand for level 0.
            for source in 0..input.channel_count() {
                let share = match table {
                    Some(table) if !is_alpha(channel) && !is_alpha(source) => {
                        table[channel][source]
                    }
                    _ => f64::from(u8::from(channel == source)),
                };
                if share == 0.0 {
                    continue;
                }
                let from = levels(input, in_range, source);
                let scale = share * (to.span / from.span);
                add -= scale * from.zero;
                terms.push((source, scale as f32));
            }
            Mix {
                terms,
                add: add as f32,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_matrices_undo_each_other() {
        for matrix in [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020Ncl] {
            let (there, back) = (matrix.rgb_to_yuv(), matrix.yuv_to_rgb());
            for (row, [y, u, v]) in back.into_iter().enumerate() {
                let product = |column: usize| {
                    y * there[0][column] + u * there[1][column] + v * there[2][column]
                };
                for column in 0..3 {
                    let want = f64::from(u8::from(row == column));
                    let got = product(column);
                    assert!((got - want).abs() < 1e-12, "{matrix:?} {row} {column}: {got}");
                }
            }
        }
    }

    #[test]
    fn a_conversion_that_changes_nothing_is_exact() {
        let limited = |format| (format, Range::Limited);
        let mixes = mixes(
            limited(PixelFormat::Yuv420p),
            limited(PixelFormat::Nv12),
            Matrix::Bt709,
        );
        for (channel, mix) in mixes.iter().enumerate() {
            assert_eq!(mix.terms, [(channel, 1.0)]);
            assert_eq!(mix.add, 0.0);
        }
    }

    /// Ten bits multiply the limited range by 4, and stretch the full range
    /// from 255 to 1023 with chroma still around the middle.
    #[test]
    fn ten_bit_levels() {
        let from_8 = |range| {
            mixes(
                (PixelFormat::Yuv420p, range),
                (PixelFormat::Yuv420p10, range),
                Matrix::Bt709,
            )
        };
        for mix in from_8(Range::Limited) {
            assert_eq!((mix.terms[0].1, mix.add), (4.0, 0.0));
        }
        let full = from_8(Range::Full);
        let step = 1023.0f32 / 255.0;
        assert!((full[0].terms[0].1 - step).abs() < 1e-6 && full[0].add == 0.0);
        assert!((full[1].terms[0].1 * 128.0 + full[1].add - 512.0).abs() < 1e-3);
    }
}
