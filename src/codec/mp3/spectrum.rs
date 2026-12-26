//! From quantised lines to the spectrum of each channel: requantising
//! (ISO/IEC 11172-3 section 2.4.3.4.7), mid/side and intensity stereo
//! (section 2.4.3.4.9; ISO/IEC 13818-3 section 2.4.3.2 for MPEG-2) and the
//! reordering of short blocks (section 2.4.3.4.8).

use std::sync::OnceLock;

use super::bands::{Layout, LINES};
use super::scale_factors::ScaleFactors;
use super::side_info::Granule;

/// The spectrum of one granule of one channel.
pub(crate) type Spectrum = [f32; LINES];

/// Table B.6, `pretab`, for long bands 11 to 20; it is 0 below them (taken
/// from `minimp3.h`, public domain, CC0).
pub(super) const PRETAB_HIGH: [i32; 10] = [1, 1, 1, 1, 2, 2, 3, 3, 3, 2];

/// The largest magnitude a code can hold: 15 plus 13 bits of `linbits`.
pub(super) const MAX_VALUE: usize = 15 + (1 << 13) - 1;

/// The range of gain exponents in quarter powers of two: `global_gain` 0,
/// three-bit `subblock_gain`, and a 5-bit scale factor plus `pretab` counted
/// in whole powers, up to `global_gain` 255 with nothing taken off.
const MIN_GAIN: i32 = -210 - 8 * 7 - 4 * (31 + 3);
const MAX_GAIN: i32 = 255 - 210;

struct Powers {
    /// `n^(4/3)`.
    four_thirds: Vec<f32>,
    /// `2^(q/4)` from `MIN_GAIN` on.
    gains: Vec<f32>,
}

fn powers() -> &'static Powers {
    static POWERS: OnceLock<Powers> = OnceLock::new();
    POWERS.get_or_init(|| Powers {
        four_thirds: (0..=MAX_VALUE).map(|n| (n as f64).powf(4.0 / 3.0) as f32).collect(),
        gains: (MIN_GAIN..=MAX_GAIN).map(|q| (f64::from(q) / 4.0).exp2() as f32).collect(),
    })
}

/// Undo the quantiser: `sign * |line|^(4/3)` times the gain of its band.
/// Only the first `count` lines are not 0.
pub(crate) fn requantise(
    lines: &[i32; LINES],
    count: usize,
    granule: &Granule,
    factors: &ScaleFactors,
    layout: &Layout,
    out: &mut Spectrum,
) {
    let powers = powers();
    // Scale factors count in halves of a power of two, or in whole ones.
    let step = if granule.scalefac_scale { 4 } else { 2 };
    out[count..].fill(0.0);
    for (i, band) in layout.bands.iter().enumerate() {
        if band.start >= count {
            break;
        }
        let mut factor = i32::from(factors.values[i]);
        let mut gain = granule.global_gain - 210;
        match band.window {
            Some(window) => gain -= 8 * granule.subblock_gain[usize::from(window)],
            None => {
                if factors.preflag && (11..21).contains(&i) {
                    factor += PRETAB_HIGH[i - 11];
                }
            }
        }
        gain -= step * factor;
        let gain = powers.gains[(gain.clamp(MIN_GAIN, MAX_GAIN) - MIN_GAIN) as usize];
        let range = band.start..(band.start + band.width).min(count);
        for (out, &line) in out[range.clone()].iter_mut().zip(&lines[range]) {
            let power = powers.four_thirds[(line.unsigned_abs() as usize).min(MAX_VALUE)];
            *out = if line < 0 { -power } else { power } * gain;
        }
    }
}

/// The stereo tools a frame's `mode_extension` switches on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StereoTools {
    pub(crate) mid_side: bool,
    pub(crate) intensity: Option<IntensityScale>,
}

/// Which table intensity positions stand for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntensityScale {
    /// `tan(position * pi / 12)` between the channels.
    Mpeg1,
    /// Steps of `2^(-1/4)`, `intensity_scale` 0.
    Quarter,
    /// Steps of `2^(-1/2)`, `intensity_scale` 1.
    Half,
}

impl IntensityScale {
    /// The position that gives both channels the same share. The MPEG-2
    /// conformance streams need it for a top band without a position; for
    /// MPEG-1 it is the same idea, which no conformance stream covers.
    fn middle(self) -> u8 {
        match self {
            IntensityScale::Mpeg1 => 3,
            _ => 0,
        }
    }

    /// The share of the coded signal the left and the right channel get.
    pub(crate) fn shares(self, position: u8) -> (f32, f32) {
        let step = match self {
            IntensityScale::Mpeg1 => {
                // ratio / (1 + ratio) and 1 / (1 + ratio), written so that
                // position 6, where the tangent is infinite, comes out too.
                let (sin, cos) = (f64::from(position) * std::f64::consts::PI / 12.0).sin_cos();
                return ((sin / (sin + cos)) as f32, (cos / (sin + cos)) as f32);
            }
            IntensityScale::Quarter => 0.25,
            IntensityScale::Half => 0.5,
        };
        // Odd positions turn the left channel down, even ones the right.
        let share = (-step * f64::from(position.div_ceil(2))).exp2() as f32;
        if position % 2 == 1 {
            (share, 1.0)
        } else {
            (1.0, share)
        }
    }
}

/// Undo mid/side and intensity stereo. `layout` and `factors` are the right
/// channel's: where its spectrum ends, its scale factors hold intensity
/// positions.
pub(crate) fn stereo(
    left: &mut Spectrum,
    right: &mut Spectrum,
    tools: StereoTools,
    layout: &Layout,
    factors: &ScaleFactors,
) {
    let mid_side = |left: &mut [f32], right: &mut [f32]| {
        if tools.mid_side {
            for (l, r) in left.iter_mut().zip(right) {
                let (mid, side) = (*l, *r);
                *l = (mid + side) * std::f32::consts::FRAC_1_SQRT_2;
                *r = (mid - side) * std::f32::consts::FRAC_1_SQRT_2;
            }
        }
    };
    let Some(scale) = tools.intensity else {
        mid_side(left, right);
        return;
    };

    // The last band of each window that is not all zero. Intensity starts
    // above it: per window in short bands, and in the long bands of a mixed
    // granule only when no short band has anything.
    let mut last = [None; 3];
    for (i, band) in layout.bands.iter().enumerate() {
        if right[band.start..band.start + band.width].iter().any(|&x| x != 0.0) {
            match band.window {
                Some(window) => last[usize::from(window)] = Some(i),
                None => last = [Some(i); 3],
            }
        }
    }
    let last_of_all = last.into_iter().flatten().max();
    let above = |i: usize| match layout.bands[i].window {
        Some(window) => last[usize::from(window)].is_none_or(|last| i > last),
        None => last_of_all.is_none_or(|last| i > last),
    };

    for (i, band) in layout.bands.iter().enumerate() {
        let range = band.start..band.start + band.width;
        let (left, right) = (&mut left[range.clone()], &mut right[range]);
        // The top band has no field of its own and follows the band below
        // it, in the same window. When that one still has lines, there is
        // no position to follow and the sound goes in the middle.
        let coded = match band.window {
            Some(_) if i + 3 >= layout.bands.len() => i - 3,
            None if i + 1 == layout.bands.len() => i - 1,
            _ => i,
        };
        let position = match (above(coded), above(i)) {
            (true, _) => factors.positions[coded],
            (false, true) => Some(scale.middle()),
            (false, false) => None,
        };
        let Some(position) = position else {
            mid_side(left, right);
            continue;
        };
        let (to_left, to_right) = scale.shares(position);
        for (l, r) in left.iter_mut().zip(right) {
            let coded = *l;
            *l = coded * to_left;
            *r = coded * to_right;
        }
    }
}

/// Short bands are coded window by window. Interleave the windows, so that
/// each subband holds its own lines of all three.
pub(crate) fn reorder(spectrum: &mut Spectrum, layout: &Layout) {
    let coded = *spectrum;
    for band in &layout.bands[layout.long_bands..] {
        let window = usize::from(band.window.unwrap_or(0));
        let first = band.start - window * band.width;
        for (k, &value) in coded[band.start..band.start + band.width].iter().enumerate() {
            spectrum[first + 3 * k + window] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::bands::layouts;
    use super::super::side_info::BlockType;
    use super::super::FrameHeader;
    use super::*;

    fn layout(block: BlockType, mixed: bool) -> (Granule, &'static Layout) {
        // MPEG-1, 44.1 kHz.
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x40]).unwrap();
        let granule = Granule { block, mixed, global_gain: 210, ..Granule::default() };
        (granule, layouts(&header).of(&granule))
    }

    fn close(got: f32, want: f64) {
        assert!((f64::from(got) - want).abs() <= want.abs() * 1e-6, "{got} against {want}");
    }

    #[test]
    fn requantises_long_bands() {
        let (mut g, layout) = layout(BlockType::Long, false);
        let mut factors = ScaleFactors::none();
        factors.values[0] = 3;
        factors.values[11] = 1;
        let mut lines = [0; LINES];
        // Band 0, band 1, band 11 (lines 62 to 73) and the largest value.
        (lines[0], lines[4], lines[62], lines[73]) = (-2, 1, 1, 8206);
        let mut out = [9.0; LINES];
        requantise(&lines, 74, &g, &factors, layout, &mut out);
        close(out[0], -(2f64.powf(4.0 / 3.0)) * 2f64.powf(-1.5));
        close(out[4], 1.0);
        close(out[62], 2f64.powf(-0.5));
        close(out[73], 8206f64.powf(4.0 / 3.0) * 2f64.powf(-0.5));
        assert!(out[74..].iter().all(|&x| x == 0.0));

        // `preflag` adds 1 in band 11; `scalefac_scale` doubles the step.
        factors.preflag = true;
        requantise(&lines, 74, &g, &factors, layout, &mut out);
        close(out[62], 0.5);
        close(out[4], 1.0);
        g.scalefac_scale = true;
        g.global_gain = 214;
        requantise(&lines, 74, &g, &factors, layout, &mut out);
        close(out[62], 0.5);
        close(out[4], 2.0);
        close(out[0], -(2f64.powf(4.0 / 3.0)) * 0.25);
    }

    #[test]
    fn subblock_gain_is_two_bits_of_level_per_step() {
        let (mut g, layout) = layout(BlockType::Short, false);
        g.subblock_gain = [0, 1, 3];
        let mut factors = ScaleFactors::none();
        factors.values[4] = 1;
        // Short granules never use `pretab`.
        factors.preflag = true;
        let mut out = [0.0; LINES];
        requantise(&[1; LINES], LINES, &g, &factors, layout, &mut out);
        // Bands are 4 lines wide here: windows 0, 1 and 2 of band 0, then
        // window 1 of band 1 with its scale factor.
        close(out[0], 1.0);
        close(out[4], 0.25);
        close(out[8], 1.0 / 64.0);
        close(out[16], 0.25 * 2f64.powf(-0.5));
        close(out[LINES - 1], 1.0 / 64.0);
    }

    #[test]
    fn every_gain_a_frame_can_ask_for_is_in_the_table() {
        let powers = powers();
        close(powers.gains[0], (f64::from(MIN_GAIN) / 4.0).exp2());
        close(powers.gains[powers.gains.len() - 1], 2f64.powf(11.25));
        assert!(powers.gains.iter().all(|g| g.is_normal()));
    }

    #[test]
    fn mid_side_keeps_the_energy() {
        let (_, layout) = layout(BlockType::Long, false);
        let (mut left, mut right) = ([0.0; LINES], [0.0; LINES]);
        (left[3], right[3], left[575]) = (3.0, 1.0, 1.0);
        let tools = StereoTools { mid_side: true, intensity: None };
        stereo(&mut left, &mut right, tools, layout, &ScaleFactors::none());
        close(left[3], 4.0 / 2f64.sqrt());
        close(right[3], 2.0 / 2f64.sqrt());
        close(left[575], 1.0 / 2f64.sqrt());
        close(right[575], 1.0 / 2f64.sqrt());
    }

    #[test]
    fn mpeg1_intensity_ratios() {
        // left / right is tan(position * 15 degrees), and they add up to 1.
        let want = [
            (0.0, 1.0),
            (0.211_324_87, 0.788_675_13),
            (0.366_025_4, 0.633_974_6),
            (0.5, 0.5),
            (0.633_974_6, 0.366_025_4),
            (0.788_675_13, 0.211_324_87),
            (1.0, 0.0),
        ];
        for (position, (left, right)) in want.into_iter().enumerate() {
            let got = IntensityScale::Mpeg1.shares(position as u8);
            assert!((f64::from(got.0) - left).abs() < 1e-6, "position {position}");
            assert!((f64::from(got.1) - right).abs() < 1e-6, "position {position}");
        }
    }

    #[test]
    fn lsf_intensity_ratios() {
        let quarter = 0.840_896_415_253_714_6_f64;
        for (scale, base) in
            [(IntensityScale::Quarter, quarter), (IntensityScale::Half, quarter * quarter)]
        {
            for position in 0..31u8 {
                let (left, right) = scale.shares(position);
                let (want_left, want_right) = match position {
                    0 => (1.0, 1.0),
                    p if p % 2 == 1 => (base.powi((i32::from(p) + 1) / 2), 1.0),
                    p => (1.0, base.powi(i32::from(p) / 2)),
                };
                assert!((f64::from(left) - want_left).abs() < 1e-6, "{scale:?} {position}");
                assert!((f64::from(right) - want_right).abs() < 1e-6, "{scale:?} {position}");
            }
        }
    }

    /// Left 1.0 everywhere, right 0 but for the lines given, mid/side on:
    /// which lines come out with intensity position 6, where right is 0?
    /// (Mid/side would give both channels the same level.)
    fn intensity_lines(block: BlockType, mixed: bool, right_lines: &[usize]) -> Vec<bool> {
        let (_, layout) = layout(block, mixed);
        let mut factors = ScaleFactors::none();
        factors.positions = [Some(6); 39];
        let (mut left, mut right) = ([1.0; LINES], [0.0; LINES]);
        for &line in right_lines {
            right[line] = 0.5;
        }
        let tools =
            StereoTools { mid_side: true, intensity: Some(IntensityScale::Mpeg1) };
        stereo(&mut left, &mut right, tools, layout, &factors);
        left.iter().zip(&right).map(|(&l, &r)| (l - 1.0).abs() < 1e-6 && r.abs() < 1e-6).collect()
    }

    #[test]
    fn intensity_starts_above_the_last_band_with_lines() {
        // Line 25 is inside long band 6 (24 to 29), so intensity starts at 30.
        let got = intensity_lines(BlockType::Long, false, &[2, 25]);
        for (line, &intensity) in got.iter().enumerate() {
            assert_eq!(intensity, line >= 30, "line {line}");
        }
        assert!(intensity_lines(BlockType::Long, false, &[]).iter().all(|&i| i));
    }

    #[test]
    fn the_top_band_without_a_position_goes_in_the_middle() {
        // Lines in the band below the top one, in window 1 of the short
        // granule only. Long band 20 is lines 342 to 417; short band 11
        // starts at 318 and its window 1 at 348.
        for (block, line, top) in [(BlockType::Long, 417, 418), (BlockType::Short, 348, 464)] {
            let (_, layout) = layout(block, false);
            for (scale, share) in [(IntensityScale::Mpeg1, 0.5), (IntensityScale::Half, 1.0)] {
                let mut factors = ScaleFactors::none();
                factors.positions = [Some(5); 39];
                let (mut left, mut right) = ([1.0; LINES], [0.0; LINES]);
                right[line] = 0.5;
                let tools = StereoTools { mid_side: false, intensity: Some(scale) };
                stereo(&mut left, &mut right, tools, layout, &factors);
                close(left[top], share);
                close(right[top], share);
                // The band with lines is left alone.
                assert_eq!((left[line], right[line]), (1.0, 0.5));
            }
        }
    }

    #[test]
    fn intensity_starts_per_window_in_short_bands() {
        // Short band 2 is lines 24 to 35: window 1 (28 to 31) has a line,
        // and window 2 has one in band 0 (8 to 11).
        let got = intensity_lines(BlockType::Short, false, &[28, 8]);
        let (_, layout) = layout(BlockType::Short, false);
        for (i, band) in layout.bands.iter().enumerate() {
            let want = match band.window {
                Some(0) => true,
                Some(1) => i / 3 > 2,
                _ => i / 3 > 0,
            };
            assert_eq!(got[band.start], want, "band {i}");
        }
        // In a mixed granule a line in one window keeps the long bands out,
        // but not the short bands of the other windows.
        let got = intensity_lines(BlockType::Short, true, &[36]);
        assert!(got[..36].iter().all(|&i| !i));
        assert!(!got[36] && got[40] && got[44] && got[48]);
        assert!(intensity_lines(BlockType::Short, true, &[]).iter().all(|&i| i));
    }

    #[test]
    fn bands_without_a_position_use_mid_side() {
        let (_, layout) = layout(BlockType::Long, false);
        let mut factors = ScaleFactors::none();
        factors.positions = [Some(3); 39];
        factors.positions[5] = None;
        for (mid_side, share) in [(true, 1.0 / 2f64.sqrt()), (false, 1.0)] {
            let (mut left, mut right) = ([1.0; LINES], [0.0; LINES]);
            let tools = StereoTools { mid_side, intensity: Some(IntensityScale::Mpeg1) };
            stereo(&mut left, &mut right, tools, layout, &factors);
            close(left[19], 0.5);
            close(right[19], 0.5);
            close(left[20], share);
            close(right[20], if mid_side { share } else { 0.0 });
            // Band 21 follows band 20.
            close(left[500], 0.5);
        }
    }

    #[test]
    fn reorders_short_bands_only() {
        let coded: Spectrum = std::array::from_fn(|i| i as f32);
        let (_, short) = layout(BlockType::Short, false);
        let mut out = coded;
        reorder(&mut out, short);
        // Band 0 is 4 lines wide.
        assert_eq!(out[..12], [0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]);
        // Band 12 starts at 3 * 136 and is 56 wide.
        assert_eq!(out[408..412], [408.0, 464.0, 520.0, 409.0]);
        let (_, mixed) = layout(BlockType::Short, true);
        let mut out = coded;
        reorder(&mut out, mixed);
        assert_eq!(out[..36], coded[..36]);
        assert_eq!(out[36..40], [36.0, 40.0, 44.0, 37.0]);
        let (_, long) = layout(BlockType::Long, false);
        let mut out = coded;
        reorder(&mut out, long);
        assert_eq!(out, coded);
    }
}
