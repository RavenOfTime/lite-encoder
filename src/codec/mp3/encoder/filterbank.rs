//! The forward filter bank, the mirror image of the decoder's `synthesis` and
//! `hybrid`: 32 subbands (ISO/IEC 11172-3 annex C, section C.1.3), the
//! modified discrete cosine transform (MDCT) of each with one of four windows,
//! and the butterflies that undo most of the subbands' overlap.
//!
//! All transforms come down to small type III and type IV cosine transforms,
//! split in halves and thirds, eight subbands or moments at a time.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::lanes::{Lanes, LANES};
use crate::avx2::{self, Kernel};
use crate::codec::mp3::bands::{Layout, LINES, SUBBAND};
use crate::codec::mp3::hybrid::{window as block_window, ALIAS};
use crate::codec::mp3::side_info::BlockType;
use crate::codec::mp3::synthesis::window as subband_window;

const SUBBANDS: usize = LINES / SUBBAND;
/// Samples the window of a subband sample covers.
const REACH: usize = 512;
/// Samples needed from before a granule.
pub(super) const HISTORY: usize = REACH - SUBBANDS;

struct Tables {
    /// The window, newest sample last, in eight parts of 64.
    window: [[f32; 64]; REACH / 64],
    /// `1 / (2 cos(pi (2n + 1) / 2N))` for N = 32, 16, 8, 4 and 2 points, one
    /// after the other.
    halves: [f32; 31],
    /// The window of each block type over 36 samples, with the scale of the
    /// transform in it. The short one is in the first 12 places.
    blocks: [[f32; 36]; 4],
    /// `1 / (2 cos(pi (2n + 1) / 4N))` for type IV transforms of 18, 9, 6 and
    /// 3 points.
    quarters_18: [f32; 18],
    quarters_9: [f32; 9],
    quarters_6: [f32; 6],
    quarters_3: [f32; 3],
    /// `1 / sqrt(1 + c^2)` and `c / sqrt(1 + c^2)` of the butterflies.
    alias: [(f32, f32); 8],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut halves = [0f32; 31];
        let mut next = 0;
        for size in [32usize, 16, 8, 4, 2] {
            for n in 0..size / 2 {
                halves[next] = (0.5 / (PI * (2 * n + 1) as f64 / (2 * size) as f64).cos()) as f32;
                next += 1;
            }
        }
        let quarter = |n: usize, size: usize| (0.5 / (PI * (2 * n + 1) as f64 / (4 * size) as f64).cos()) as f32;
        Tables {
            // The encoder's window is the decoder's over 32.
            window: std::array::from_fn(|part| {
                std::array::from_fn(|i| (subband_window(REACH - 1 - (64 * part + i)) / 32.0) as f32)
            }),
            halves,
            blocks: [BlockType::Long, BlockType::Start, BlockType::Short, BlockType::Stop].map(|block| {
                let scale = if block == BlockType::Short { 3.0 } else { 9.0 };
                std::array::from_fn(|i| (block_window(block, i) / scale) as f32)
            }),
            quarters_18: std::array::from_fn(|n| quarter(n, 18)),
            quarters_9: std::array::from_fn(|n| quarter(n, 9)),
            quarters_6: std::array::from_fn(|n| quarter(n, 6)),
            quarters_3: std::array::from_fn(|n| quarter(n, 3)),
            alias: ALIAS.map(|c| {
                let length = (1.0 + c * c).sqrt();
                ((1.0 / length) as f32, (c / length) as f32)
            }),
        }
    })
}

/// A granule's subband samples: `[moment][subband]`.
type Subbands = [[f32; SUBBANDS]; SUBBAND];

/// The filter bank of one channel.
pub(super) struct FilterBank {
    /// Subband samples of the granule before.
    before: Subbands,
}

impl FilterBank {
    pub(super) fn new() -> FilterBank {
        FilterBank { before: [[0.0; SUBBANDS]; SUBBAND] }
    }

    /// The spectrum of the next granule. `samples` starts [`HISTORY`] samples
    /// before it and has all of it. The lines come in the order they are coded
    /// in, which `layout` describes.
    pub(super) fn analyse(&mut self, samples: &[f32], block: BlockType, layout: &Layout, out: &mut [f32; LINES]) {
        avx2::run(Forward { bank: self, samples: &samples[..HISTORY + LINES], block, layout, out });
    }
}

struct Forward<'a> {
    bank: &'a mut FilterBank,
    samples: &'a [f32],
    block: BlockType,
    layout: &'a Layout,
    out: &'a mut [f32; LINES],
}

impl Kernel for Forward<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let tables = tables();
        let mut now = [[0f32; SUBBANDS]; SUBBAND];
        split(self.samples, tables, &mut now);
        let before = std::mem::replace(&mut self.bank.before, now);
        let mut lines = [0f32; LINES];
        for first in (0..SUBBANDS).step_by(LANES) {
            let mut z = [Lanes::ZERO; 2 * SUBBAND];
            for (z, row) in z.iter_mut().zip(before.iter().chain(&now)) {
                if let Some(row) = row[first..].first_chunk::<LANES>() {
                    *z = Lanes(*row);
                }
            }
            let x = if self.block == BlockType::Short { short_lines(&z, tables) } else { long_lines(&z, self.block, tables) };
            for (k, x) in x.iter().enumerate() {
                for (subband, &x) in x.0.iter().enumerate() {
                    lines[(first + subband) * SUBBAND + k] = x;
                }
            }
        }
        if self.block == BlockType::Short {
            // Window by window within each band.
            for band in &self.layout.bands {
                let window = usize::from(band.window.unwrap_or(0));
                let first = band.start - window * band.width;
                for (k, out) in self.out[band.start..band.start + band.width].iter_mut().enumerate() {
                    *out = lines[first + 3 * k + window];
                }
            }
        } else {
            for boundary in (SUBBAND..LINES).step_by(SUBBAND) {
                for (i, &(cs, ca)) in tables.alias.iter().enumerate() {
                    let (below, above) = (lines[boundary - 1 - i], lines[boundary + i]);
                    lines[boundary - 1 - i] = below * cs + above * ca;
                    lines[boundary + i] = above * cs - below * ca;
                }
            }
            *self.out = lines;
        }
    }
}

/// Split a granule of samples into subbands.
#[inline(always)]
fn split(samples: &[f32], tables: &Tables, out: &mut Subbands) {
    // Folded inputs of the cosine transform, `[input][moment]`.
    let mut folded = [[0f32; 3 * LANES]; SUBBANDS];
    for moment in 0..SUBBAND {
        let covered = &samples[SUBBANDS * moment..SUBBANDS * moment + REACH];
        // Newest sample last, as in the window.
        let mut y = [0f32; 64];
        for (part, window) in covered.as_chunks::<64>().0.iter().zip(&tables.window) {
            for i in 0..64 {
                y[i] += part[i] * window[i];
            }
        }
        // `S[k] = sum_i cos((2k + 1)(i - 16) pi / 64) Y[i]` with Y[i] = y[63 - i]:
        // what lies the same distance from 16 or, with the other sign, from 48
        // has the same cosine.
        folded[0][moment] = y[47];
        for m in 1..17 {
            folded[m][moment] = y[47 - m] + y[47 + m];
        }
        for m in 17..32 {
            folded[m][moment] = y[47 - m] - y[m - 17];
        }
    }
    for first in (0..SUBBAND).step_by(LANES) {
        let input = std::array::from_fn(|m| {
            let mut lanes = [0.0; LANES];
            lanes.copy_from_slice(&folded[m][first..first + LANES]);
            Lanes(lanes)
        });
        let bands = dct3_32(&input, &tables.halves);
        for (subband, lanes) in bands.iter().enumerate() {
            for (moment, &x) in (first..SUBBAND).zip(&lanes.0) {
                // The decoder turns the odd samples of the odd subbands over.
                out[moment][subband] = if subband & moment & 1 == 1 { -x } else { x };
            }
        }
    }
}

/// One halving of `y[n] = sum_m x[m] cos(pi m (2n + 1) / 2N)`: the even inputs
/// are such a transform of half the size, and the odd ones, times twice the
/// cosine, become one of the sums of neighbours.
macro_rules! dct3_split {
    ($name:ident, $size:literal, $half:literal, $next:ident) => {
        #[inline(always)]
        fn $name(x: &[Lanes; $size], secants: &[f32]) -> [Lanes; $size] {
            let (own, rest) = secants.split_at($half);
            let even: [Lanes; $half] = std::array::from_fn(|m| x[2 * m]);
            let odd: [Lanes; $half] = std::array::from_fn(|m| if m == 0 { x[1] } else { x[2 * m + 1] + x[2 * m - 1] });
            let even = $next(&even, rest);
            let odd = $next(&odd, rest);
            let mut out = [Lanes::ZERO; $size];
            for n in 0..$half {
                let odd = odd[n] * own[n];
                out[n] = even[n] + odd;
                out[$size - 1 - n] = even[n] - odd;
            }
            out
        }
    };
}

dct3_split!(dct3_32, 32, 16, dct3_16);
dct3_split!(dct3_16, 16, 8, dct3_8);
dct3_split!(dct3_8, 8, 4, dct3_4);
dct3_split!(dct3_4, 4, 2, dct3_2);

#[inline(always)]
fn dct3_2(x: &[Lanes; 2], secants: &[f32]) -> [Lanes; 2] {
    let odd = x[1] * secants[0];
    [x[0] + odd, x[0] - odd]
}

/// One window of 36 samples in, 18 lines out:
/// `X[k] = 1/9 sum_n w[n] z[n] cos(pi / 72 (2n + 19)(2k + 1))`.
#[inline(always)]
fn long_lines(z: &[Lanes; 36], block: BlockType, tables: &Tables) -> [Lanes; SUBBAND] {
    let window = &tables.blocks[block as usize];
    let z: [Lanes; 36] = std::array::from_fn(|n| z[n] * window[n]);
    let folded = std::array::from_fn(|m| if m < 9 { -(z[27 + m] + z[26 - m]) } else { z[m - 9] - z[26 - m] });
    dct4_18(&folded, tables)
}

/// Three windows of 12 samples in, 6 lines of each out, taking turns.
#[inline(always)]
fn short_lines(z: &[Lanes; 36], tables: &Tables) -> [Lanes; SUBBAND] {
    let shape = &tables.blocks[BlockType::Short as usize];
    let mut out = [Lanes::ZERO; SUBBAND];
    for window in 0..3 {
        let z: [Lanes; 12] = std::array::from_fn(|n| z[6 + 6 * window + n] * shape[n]);
        let folded = std::array::from_fn(|m| if m < 3 { -(z[9 + m] + z[8 - m]) } else { z[m - 3] - z[8 - m] });
        for (k, x) in dct4_6(&folded, tables).into_iter().enumerate() {
            out[3 * k + window] = x;
        }
    }
    out
}

/// `y[n] = sum_k x[k] cos(pi / 72 (2n + 1)(2k + 1))`, as the decoder's.
#[inline(always)]
fn dct4_18(x: &[Lanes; 18], tables: &Tables) -> [Lanes; 18] {
    let mut even = [Lanes::ZERO; 9];
    let mut odd = [Lanes::ZERO; 9];
    even[0] = x[0];
    odd[0] = x[1] + x[0];
    for j in 1..9 {
        even[j] = x[2 * j] + x[2 * j - 1];
        odd[j] = x[2 * j + 1] + x[2 * j];
    }
    for j in (1..9).rev() {
        odd[j] = odd[j] + odd[j - 1];
    }
    let even = dct3_9(&even);
    let odd = dct3_9(&odd);
    let mut y = [Lanes::ZERO; 18];
    for n in 0..9 {
        let odd = odd[n] * tables.quarters_9[n];
        y[n] = (even[n] + odd) * tables.quarters_18[n];
        y[17 - n] = (even[n] - odd) * tables.quarters_18[17 - n];
    }
    y
}

/// `y[n] = sum_k x[k] cos(pi / 24 (2n + 1)(2k + 1))`.
#[inline(always)]
fn dct4_6(x: &[Lanes; 6], tables: &Tables) -> [Lanes; 6] {
    let even = dct3_3(&[x[0], x[1] + x[2], x[3] + x[4]]);
    let (a, b, c) = (x[0] + x[1], x[2] + x[3], x[4] + x[5]);
    let odd = dct3_3(&[a, a + b, b + c]);
    let mut y = [Lanes::ZERO; 6];
    for n in 0..3 {
        let odd = odd[n] * tables.quarters_3[n];
        y[n] = (even[n] + odd) * tables.quarters_6[n];
        y[5 - n] = (even[n] - odd) * tables.quarters_6[5 - n];
    }
    y
}

/// `y[n] = sum_j z[j] cos(pi / 6 (2n + 1) j)`.
#[inline(always)]
fn dct3_3(z: &[Lanes; 3]) -> [Lanes; 3] {
    let side = z[1] * 0.866_025_4;
    let middle = z[0] + z[2] * 0.5;
    [middle + side, z[0] - z[2], middle - side]
}

/// `y[n] = sum_j z[j] cos(pi / 18 (2n + 1) j)`. Even inputs give the same for
/// `n` and `8 - n`, odd ones the opposite.
#[inline(always)]
fn dct3_9(z: &[Lanes; 9]) -> [Lanes; 9] {
    // Cosines of 10, 20, 30, 40, 50, 70 and 80 degrees.
    const C10: f32 = 0.984_807_8;
    const C20: f32 = 0.939_692_6;
    const C30: f32 = 0.866_025_4;
    const C40: f32 = 0.766_044_44;
    const C50: f32 = 0.642_787_6;
    const C70: f32 = 0.342_020_14;
    const C80: f32 = 0.173_648_18;

    let middle = z[0] + z[6] * 0.5;
    let thirds = z[0] - z[6];
    let folded = z[2] - z[4] - z[8];
    let even = [
        middle + z[2] * C20 + z[4] * C40 + z[8] * C80,
        thirds + folded * 0.5,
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
    let mut y = [Lanes::ZERO; 9];
    for n in 0..4 {
        y[n] = even[n] + odd[n];
        y[8 - n] = even[n] - odd[n];
    }
    y[4] = even[4];
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mp3::bands::layouts;
    use crate::codec::mp3::hybrid::{reduce_aliases, Overlap};
    use crate::codec::mp3::side_info::Granule;
    use crate::codec::mp3::spectrum::reorder;
    use crate::codec::mp3::synthesis::Synthesis;
    use crate::codec::mp3::FrameHeader;

    /// Samples the two filter banks are late by together: 481 for the
    /// subbands, and a granule for the overlap of the transforms.
    const LATE: usize = 481 + LINES;

    fn noise(count: usize) -> Vec<f32> {
        let mut state = 7u32;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state as i32 as f32 / 2f32.powi(31)
            })
            .collect()
    }

    /// Every pair of block types that may follow each other: what the decoder
    /// makes of our lines is the sound that went in.
    #[test]
    fn the_decoder_undoes_the_analysis() {
        use BlockType::*;
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x40]).unwrap();
        let blocks = [Long, Long, Start, Short, Short, Stop, Long, Start, Short, Stop, Start, Short, Stop, Long, Long];
        let sound = noise(blocks.len() * LINES);
        let mut input = vec![0.0; HISTORY];
        input.extend(&sound);
        let (mut bank, mut overlap, mut synthesis) = (FilterBank::new(), Overlap::new(), Synthesis::new());
        let mut heard = Vec::new();
        for (g, block) in blocks.into_iter().enumerate() {
            let granule = Granule { block, ..Granule::default() };
            let layout = layouts(&header).of(&granule);
            let mut lines = [0.0; LINES];
            bank.analyse(&input[g * LINES..], block, layout, &mut lines);
            reorder(&mut lines, layout);
            reduce_aliases(&mut lines, layout);
            let mut subbands = [[0.0; SUBBANDS]; SUBBAND];
            overlap.transform(&lines, &granule, layout, &mut subbands);
            for moment in &subbands {
                let mut out = [0.0; 32];
                synthesis.process(moment, &mut out);
                heard.extend(out);
            }
        }
        // The subbands alone lose about 90 dB.
        for (n, (got, want)) in heard[LATE..].iter().zip(&sound).enumerate() {
            assert!((got - want).abs() < 2e-4, "sample {n}: {got} for {want}");
        }
    }

    #[test]
    fn both_versions_give_the_same() {
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x40]).unwrap();
        let samples = noise(HISTORY + LINES);
        for block in [BlockType::Long, BlockType::Short] {
            let layout = layouts(&header).of(&Granule { block, ..Granule::default() });
            let (mut plain, mut wide) = ([0.0; LINES], [0.0; LINES]);
            Forward { bank: &mut FilterBank::new(), samples: &samples, block, layout, out: &mut plain }.run();
            avx2::run(Forward { bank: &mut FilterBank::new(), samples: &samples, block, layout, out: &mut wide });
            assert_eq!(plain, wide);
        }
    }
}
