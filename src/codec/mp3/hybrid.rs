//! The hybrid filter bank of Layer III: alias reduction (ISO/IEC 11172-3
//! section 2.4.3.4.10.1), the inverse modified discrete cosine transform
//! (IMDCT) with its four windows, overlap-add and frequency inversion
//! (sections 2.4.3.4.10.2 to 2.4.3.4.10.5).
//!
//! The 36-point IMDCT is an 18-point type IV cosine transform with its
//! output unfolded, and that comes down to two 9-point type III transforms;
//! the 12-point one uses 3-point transforms the same way.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::bands::{Layout, LINES, SUBBAND};
use super::side_info::{BlockType, Granule};
use super::spectrum::Spectrum;

const SUBBANDS: usize = LINES / SUBBAND;

/// Table B.9: the coefficients `c` of the alias reduction butterflies.
pub(super) const ALIAS: [f64; 8] = [-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];

struct Tables {
    /// `1 / sqrt(1 + c^2)` and `c / sqrt(1 + c^2)`.
    alias: [(f32, f32); 8],
    /// The window of each block type, over 36 samples. The short one is the
    /// 12-sample window in the first 12 places.
    windows: [[f32; 36]; 4],
    /// `1 / (2 cos(pi (2n + 1) / 72))`.
    secants_18: [f32; 18],
    /// `1 / (2 cos(pi (2n + 1) / 36))`.
    secants_9: [f32; 9],
    /// `1 / (2 cos(pi (2n + 1) / 24))`.
    secants_6: [f32; 6],
    /// `1 / (2 cos(pi (2n + 1) / 12))`.
    secants_3: [f32; 3],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let secant = |n: usize, half: usize| {
            (0.5 / (PI * (2 * n + 1) as f64 / (4 * half) as f64).cos()) as f32
        };
        Tables {
            alias: ALIAS.map(|c| {
                let length = (1.0 + c * c).sqrt();
                ((1.0 / length) as f32, (c / length) as f32)
            }),
            windows: [BlockType::Long, BlockType::Start, BlockType::Short, BlockType::Stop]
                .map(|block| std::array::from_fn(|i| window(block, i) as f32)),
            secants_18: std::array::from_fn(|n| secant(n, 18)),
            secants_9: std::array::from_fn(|n| secant(n, 9)),
            secants_6: std::array::from_fn(|n| secant(n, 6)),
            secants_3: std::array::from_fn(|n| secant(n, 3)),
        }
    })
}

/// Sample `i` of a block type's window (section 2.4.3.4.10.3).
pub(super) fn window(block: BlockType, i: usize) -> f64 {
    let long = (PI / 36.0 * (i as f64 + 0.5)).sin();
    let short = |i: usize| (PI / 12.0 * (i as f64 + 0.5)).sin();
    match (block, i) {
        (BlockType::Long, _) | (BlockType::Start, 0..18) | (BlockType::Stop, 18..) => long,
        (BlockType::Start, 18..24) | (BlockType::Stop, 12..18) => 1.0,
        (BlockType::Start, 24..30) => short(i - 18),
        (BlockType::Stop, 6..12) => short(i - 6),
        (BlockType::Short, 0..12) => short(i),
        _ => 0.0,
    }
}

/// The butterflies between neighbouring subbands, over the subbands that
/// use a long transform.
pub(crate) fn reduce_aliases(spectrum: &mut Spectrum, layout: &Layout) {
    let coefficients = &tables().alias;
    for boundary in (SUBBAND..layout.short_start()).step_by(SUBBAND) {
        for (i, &(cs, ca)) in coefficients.iter().enumerate() {
            let (below, above) = (spectrum[boundary - 1 - i], spectrum[boundary + i]);
            spectrum[boundary - 1 - i] = below * cs - above * ca;
            spectrum[boundary + i] = above * cs + below * ca;
        }
    }
}

/// The second half of each subband's last transform, waiting for the next
/// granule.
#[derive(Debug, Clone)]
pub(crate) struct Overlap([f32; LINES]);

impl Overlap {
    pub(crate) fn new() -> Overlap {
        Overlap([0.0; LINES])
    }

    pub(crate) fn reset(&mut self) {
        self.0.fill(0.0);
    }

    /// Transform a granule to subband samples: `out[time][subband]`.
    pub(crate) fn transform(
        &mut self,
        spectrum: &Spectrum,
        granule: &Granule,
        layout: &Layout,
        out: &mut [[f32; SUBBANDS]; SUBBAND],
    ) {
        let tables = tables();
        let long_subbands = layout.short_start() / SUBBAND;
        let (inputs, _) = spectrum.as_chunks::<SUBBAND>();
        let (overlaps, _) = self.0.as_chunks_mut::<SUBBAND>();
        for (subband, (input, overlap)) in inputs.iter().zip(overlaps).enumerate() {
            let mut samples = [0f32; 36];
            // Subbands above the last line only play out their overlap.
            if input.iter().any(|&x| x != 0.0) {
                if granule.block == BlockType::Short && subband >= long_subbands {
                    short_transform(input, tables, &mut samples);
                } else {
                    let block = match granule.block {
                        // `mixed_block_flag`: the lowest subbands keep the
                        // normal window, whatever the block type.
                        _ if granule.mixed && subband < 2 => BlockType::Long,
                        BlockType::Short => BlockType::Long,
                        block => block,
                    };
                    imdct_36(input, tables, &mut samples);
                    for (sample, w) in samples.iter_mut().zip(&tables.windows[block as usize]) {
                        *sample *= w;
                    }
                }
            }
            for time in 0..SUBBAND {
                let sample = samples[time] + overlap[time];
                // Frequency inversion: the odd samples of the odd subbands.
                out[time][subband] = if subband & time & 1 == 1 { -sample } else { sample };
                overlap[time] = samples[SUBBAND + time];
            }
        }
    }
}

/// Three 12-point transforms, windowed and laid over each other in the
/// middle of the 36 samples.
fn short_transform(input: &[f32; SUBBAND], tables: &Tables, out: &mut [f32; 36]) {
    let shape = &tables.windows[BlockType::Short as usize];
    for window in 0..3 {
        let lines = std::array::from_fn(|k| input[3 * k + window]);
        let mut samples = [0f32; 12];
        imdct_12(&lines, tables, &mut samples);
        for (i, (sample, w)) in samples.iter().zip(shape).enumerate() {
            out[6 + 6 * window + i] += sample * w;
        }
    }
}

/// `out[i] = sum_k lines[k] cos(pi / 72 (2i + 19)(2k + 1))`.
fn imdct_36(lines: &[f32; 18], tables: &Tables, out: &mut [f32; 36]) {
    let y = dct4_18(lines, tables);
    for i in 0..9 {
        out[i] = y[9 + i];
        out[27 + i] = -y[i];
    }
    for i in 0..18 {
        out[9 + i] = -y[17 - i];
    }
}

/// `out[i] = sum_k lines[k] cos(pi / 24 (2i + 7)(2k + 1))`.
fn imdct_12(lines: &[f32; 6], tables: &Tables, out: &mut [f32; 12]) {
    let y = dct4_6(lines, tables);
    for i in 0..3 {
        out[i] = y[3 + i];
        out[9 + i] = -y[i];
    }
    for i in 0..6 {
        out[3 + i] = -y[5 - i];
    }
}

/// `y[n] = sum_k x[k] cos(pi / 72 (2n + 1)(2k + 1))`.
///
/// Times `2 cos(pi / 72 (2n + 1))`, every term splits into two of a type III
/// transform of the sums of neighbouring inputs. The even inputs of that
/// are a 9-point type III transform, and the odd ones a 9-point type IV,
/// which goes the same way once more.
fn dct4_18(x: &[f32; 18], tables: &Tables) -> [f32; 18] {
    let mut even = [0f32; 9];
    let mut odd = [0f32; 9];
    even[0] = x[0];
    odd[0] = x[1] + x[0];
    for j in 1..9 {
        even[j] = x[2 * j] + x[2 * j - 1];
        odd[j] = x[2 * j + 1] + x[2 * j];
    }
    for j in (1..9).rev() {
        odd[j] += odd[j - 1];
    }
    let even = dct3_9(&even);
    let odd = dct3_9(&odd);
    let mut y = [0f32; 18];
    for n in 0..9 {
        let odd = odd[n] * tables.secants_9[n];
        y[n] = (even[n] + odd) * tables.secants_18[n];
        y[17 - n] = (even[n] - odd) * tables.secants_18[17 - n];
    }
    y
}

/// `y[n] = sum_k x[k] cos(pi / 24 (2n + 1)(2k + 1))`, as [`dct4_18`].
fn dct4_6(x: &[f32; 6], tables: &Tables) -> [f32; 6] {
    let even = dct3_3(&[x[0], x[1] + x[2], x[3] + x[4]]);
    let (a, b, c) = (x[0] + x[1], x[2] + x[3], x[4] + x[5]);
    let odd = dct3_3(&[a, a + b, b + c]);
    let mut y = [0f32; 6];
    for n in 0..3 {
        let odd = odd[n] * tables.secants_3[n];
        y[n] = (even[n] + odd) * tables.secants_6[n];
        y[5 - n] = (even[n] - odd) * tables.secants_6[5 - n];
    }
    y
}

/// `y[n] = sum_j z[j] cos(pi / 6 (2n + 1) j)`.
fn dct3_3(z: &[f32; 3]) -> [f32; 3] {
    let side = z[1] * 0.866_025_4;
    let middle = z[0] + 0.5 * z[2];
    [middle + side, z[0] - z[2], middle - side]
}

/// `y[n] = sum_j z[j] cos(pi / 18 (2n + 1) j)`.
///
/// Even inputs give the same for `n` and `8 - n`, odd ones the opposite.
fn dct3_9(z: &[f32; 9]) -> [f32; 9] {
    // Cosines of 10, 20, 30, 40, 50, 70 and 80 degrees.
    const C10: f32 = 0.984_807_8;
    const C20: f32 = 0.939_692_6;
    const C30: f32 = 0.866_025_4;
    const C40: f32 = 0.766_044_44;
    const C50: f32 = 0.642_787_6;
    const C70: f32 = 0.342_020_14;
    const C80: f32 = 0.173_648_18;

    let middle = z[0] + 0.5 * z[6];
    let thirds = z[0] - z[6];
    let folded = z[2] - z[4] - z[8];
    let even = [
        middle + z[2] * C20 + z[4] * C40 + z[8] * C80,
        thirds + 0.5 * folded,
        middle - z[2] * C80 - z[4] * C20 + z[8] * C40,
        middle - z[2] * C40 + z[4] * C80 - z[8] * C20,
        thirds - folded,
    ];
    let third = z[3] * C30;
    let odd = [
        z[1] * C10 + third + z[5] * C50 + z[7] * C70,
        (z[1] - z[5] - z[7]) * C30,
        z[1] * C50 - third - z[5] * C70 + z[7] * C10,
        z[1] * C70 - third + z[5] * C10 - z[7] * C50,
    ];
    let mut y = [0f32; 9];
    for n in 0..4 {
        y[n] = even[n] + odd[n];
        y[8 - n] = even[n] - odd[n];
    }
    y[4] = even[4];
    y
}

#[cfg(test)]
mod tests {
    use super::super::bands::layouts;
    use super::super::FrameHeader;
    use super::*;

    const BLOCKS: [BlockType; 4] =
        [BlockType::Long, BlockType::Start, BlockType::Short, BlockType::Stop];

    fn granule(block: BlockType, mixed: bool) -> (Granule, &'static Layout) {
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x40]).unwrap();
        let granule = Granule { block, mixed, ..Granule::default() };
        (granule, layouts(&header).of(&granule))
    }

    /// The windowed IMDCT of line `k` alone, straight from the formulas of
    /// section 2.4.3.4.10.2 and the windows of 2.4.3.4.10.3.
    fn direct(block: BlockType, k: usize) -> [f64; 36] {
        let mut out = [0.0; 36];
        if block == BlockType::Short {
            let (line, window) = (k / 3, k % 3);
            for i in 0..12 {
                let angle = PI / 24.0 * ((2 * i + 7) * (2 * line + 1)) as f64;
                let shape = (PI / 12.0 * (i as f64 + 0.5)).sin();
                out[6 + 6 * window + i] = angle.cos() * shape;
            }
            return out;
        }
        for (i, sample) in out.iter_mut().enumerate() {
            let x = i as f64 + 0.5;
            let sine = (PI / 36.0 * x).sin();
            let shape = match block {
                BlockType::Start if i >= 30 => 0.0,
                BlockType::Start if i >= 24 => (PI / 12.0 * (x - 18.0)).sin(),
                BlockType::Start if i >= 18 => 1.0,
                BlockType::Stop if i < 6 => 0.0,
                BlockType::Stop if i < 12 => (PI / 12.0 * (x - 6.0)).sin(),
                BlockType::Stop if i < 18 => 1.0,
                _ => sine,
            };
            *sample = (PI / 72.0 * ((2 * i + 19) * (2 * k + 1)) as f64).cos() * shape;
        }
        out
    }

    /// Transform a granule, then an empty one: the 36 samples of `subband`.
    fn samples(spectrum: &Spectrum, g: &Granule, layout: &Layout, subband: usize) -> Vec<f32> {
        let mut overlap = Overlap::new();
        let mut out = [[0f32; SUBBANDS]; SUBBAND];
        let mut all = Vec::new();
        for input in [spectrum, &[0.0; LINES]] {
            overlap.transform(input, g, layout, &mut out);
            all.extend(out.iter().map(|slot| slot[subband]));
        }
        all
    }

    #[test]
    fn an_impulse_in_each_line_matches_the_direct_formula() {
        for block in BLOCKS {
            let (g, layout) = granule(block, false);
            for k in 0..SUBBAND {
                let want = direct(block, k);
                for subband in [4, 5] {
                    let mut spectrum = [0.0; LINES];
                    spectrum[subband * SUBBAND + k] = 1.0;
                    let got = samples(&spectrum, &g, layout, subband);
                    for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
                        // Odd samples of odd subbands change sign.
                        let want = if subband == 5 && i % 2 == 1 { -want } else { want };
                        assert!(
                            (f64::from(got) - want).abs() < 2e-6,
                            "{block:?} line {k} subband {subband} sample {i}: {got} against {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_blocks_keep_the_long_window_in_two_subbands_only() {
        for (block, mixed) in [(BlockType::Short, true), (BlockType::Start, true)] {
            let (g, layout) = granule(block, mixed);
            for subband in [0, 2, 30] {
                let mut spectrum = [0.0; LINES];
                spectrum[subband * SUBBAND + 7] = 1.0;
                let want = direct(if subband < 2 { BlockType::Long } else { block }, 7);
                let got = samples(&spectrum, &g, layout, subband);
                for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (f64::from(got) - want).abs() < 2e-6,
                        "{block:?} subband {subband} sample {i}: {got} against {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn granules_overlap_by_half() {
        let (g, layout) = granule(BlockType::Long, false);
        let mut spectrum = [0.0; LINES];
        spectrum[40] = 1.0;
        let mut overlap = Overlap::new();
        let mut out = [[0f32; SUBBANDS]; SUBBAND];
        overlap.transform(&spectrum, &g, layout, &mut out);
        overlap.transform(&spectrum, &g, layout, &mut out);
        let want = direct(BlockType::Long, 4);
        for time in 0..SUBBAND {
            let want = want[time] + want[time + 18];
            assert!((f64::from(out[time][2]) - want).abs() < 2e-6);
        }
        overlap.reset();
        overlap.transform(&[0.0; LINES], &g, layout, &mut out);
        assert!(out.iter().flatten().all(|&x| x == 0.0));
    }

    /// Which subband boundaries the butterflies cross.
    fn boundaries(block: BlockType, mixed: bool) -> Vec<usize> {
        let (_, layout) = granule(block, mixed);
        (1..SUBBANDS)
            .filter(|&boundary| {
                let mut spectrum = [0.0; LINES];
                spectrum[boundary * SUBBAND] = 1.0;
                reduce_aliases(&mut spectrum, layout);
                spectrum[boundary * SUBBAND - 1] != 0.0
            })
            .collect()
    }

    #[test]
    fn alias_reduction_butterflies() {
        let (_, layout) = granule(BlockType::Long, false);
        for (i, c) in ALIAS.into_iter().enumerate() {
            let mut spectrum = [0.0; LINES];
            (spectrum[17 - i], spectrum[18 + i]) = (1.0, 0.5);
            reduce_aliases(&mut spectrum, layout);
            let cs = 1.0 / (1.0 + c * c).sqrt();
            let ca = c * cs;
            assert!((f64::from(spectrum[17 - i]) - (cs - 0.5 * ca)).abs() < 1e-6);
            assert!((f64::from(spectrum[18 + i]) - (0.5 * cs + ca)).abs() < 1e-6);
        }
        // Only eight lines each side of a boundary take part.
        let mut spectrum = [0.0; LINES];
        (spectrum[8], spectrum[27]) = (1.0, 1.0);
        let before = spectrum;
        reduce_aliases(&mut spectrum, layout);
        assert_eq!(spectrum, before);
    }

    #[test]
    fn alias_reduction_skips_short_blocks() {
        for block in [BlockType::Long, BlockType::Start, BlockType::Stop] {
            assert_eq!(boundaries(block, false), (1..SUBBANDS).collect::<Vec<_>>());
        }
        assert!(boundaries(BlockType::Short, false).is_empty());
        // In a mixed granule only the two long subbands meet.
        assert_eq!(boundaries(BlockType::Short, true), [1]);
    }
}
