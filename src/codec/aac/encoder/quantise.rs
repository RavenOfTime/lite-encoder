//! Quantising a band of the spectrum and what its values cost in each
//! codebook (ISO/IEC 14496-3, subpart 4, sections 4.6.1 and 4.6.3).

use std::sync::OnceLock;

use crate::codec::aac::decoder::huffman_tables::SPECTRUM;

/// The largest magnitude the escape codebook can send.
pub(crate) const LARGEST: i32 = 8191;
/// Codebooks a band's costs are kept for: 0, the eleven spectrum codebooks
/// and the noise and intensity codebooks 13 to 15; 12 is reserved.
pub(crate) const BOOKS: usize = 16;
/// The cost of a codebook that cannot hold a band's values.
pub(crate) const IMPOSSIBLE: u16 = 16_000;

/// Values per codeword, whether the signs are sent apart from it, and the
/// largest magnitude it holds, for codebooks 1 to 11.
const SHAPES: [(usize, bool, i32); 11] = [
    (4, false, 1),
    (4, false, 1),
    (4, true, 2),
    (4, true, 2),
    (2, false, 4),
    (2, false, 4),
    (2, true, 7),
    (2, true, 7),
    (2, true, 12),
    (2, true, 12),
    (2, true, 16),
];

struct Tables {
    /// `n^(4/3)` for every magnitude.
    powers: Vec<f32>,
    /// `2^(-3/16 (sf - 100))`: from `|x|^(3/4)` to quantiser steps.
    to_steps: [f32; 256],
    /// `2^((sf - 100) / 4)`: the size of a quantiser step.
    gain: [f32; 256],
    /// Bits of four magnitudes up to 2, signs included, in codebooks 1 to 4,
    /// indexed in base 3.
    quads: Vec<[u16; 4]>,
    /// Bits of two magnitudes up to 16, signs included but no escapes, in
    /// codebooks 5 to 11, indexed in base 17.
    pairs: Vec<[u16; 8]>,
    /// Bits of four values from -1 to 1 in codebooks 1 and 2, and of two
    /// from -4 to 4 in codebooks 5 and 6: these four send the signs in the
    /// codeword, and a few codewords differ in length from their mirror
    /// image's.
    signed_quads: Vec<[u16; 2]>,
    signed_pairs: Vec<[u16; 2]>,
}

/// The index of a codeword of `codebook` (1 to 11), and how many sign bits
/// follow it.
fn symbol(codebook: usize, values: &[i32]) -> (usize, u32) {
    let (_, unsigned, largest) = SHAPES[codebook - 1];
    let mut index = 0;
    let mut signs = 0;
    for &value in values {
        if unsigned {
            index = index * (largest + 1) + value.abs().min(largest);
            signs += u32::from(value != 0);
        } else {
            index = index * (2 * largest + 1) + value + largest;
        }
    }
    (index as usize, signs)
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let bits = |codebook: usize, values: &[i32]| -> u16 {
            let (dimension, _, largest) = SHAPES[codebook - 1];
            if values.iter().any(|v| v.abs() > largest) {
                return 4096;
            }
            values
                .chunks(dimension)
                .map(|v| {
                    let (index, signs) = symbol(codebook, v);
                    u16::from(SPECTRUM[codebook - 1][index].0) + signs as u16
                })
                .sum()
        };
        let quads = (0..81)
            .map(|i| {
                let values = [i / 27, i / 9 % 3, i / 3 % 3, i % 3];
                [bits(1, &values), bits(2, &values), bits(3, &values), bits(4, &values)]
            })
            .collect();
        let pairs = (0..17 * 17)
            .map(|i| {
                let values = [i / 17, i % 17];
                let mut row = [4096; 8];
                for (slot, codebook) in row.iter_mut().zip(5..=11) {
                    *slot = bits(codebook, &values);
                }
                row
            })
            .collect();
        let signed_quads = (0..81)
            .map(|i| {
                let values = [i / 27 - 1, i / 9 % 3 - 1, i / 3 % 3 - 1, i % 3 - 1];
                [bits(1, &values), bits(2, &values)]
            })
            .collect();
        let signed_pairs = (0..81)
            .map(|i| {
                let values = [i / 9 - 4, i % 9 - 4];
                [bits(5, &values), bits(6, &values)]
            })
            .collect();
        Tables {
            powers: (0..=LARGEST).map(|n| f64::from(n).powf(4.0 / 3.0) as f32).collect(),
            to_steps: std::array::from_fn(|sf| 2f64.powf(-0.1875 * (sf as f64 - 100.0)) as f32),
            gain: std::array::from_fn(|sf| 2f64.powf(0.25 * (sf as f64 - 100.0)) as f32),
            quads,
            pairs,
            signed_quads,
            signed_pairs,
        }
    })
}

/// The smallest scale factor at which a value with this `|x|^(3/4)` still
/// fits the escape codebook.
pub(crate) fn smallest_scale(root: f32) -> i32 {
    let table = &tables().to_steps;
    table.partition_point(|&g| root * g >= LARGEST as f32) as i32
}

/// Quantise the magnitudes of a band, given as `|x|^(3/4)`, with `rounding`
/// added before cutting off the fraction. Returns the largest result.
#[inline]
pub(crate) fn quantise(roots: &[f32], scale_factor: i32, rounding: f32, out: &mut [i32]) -> i32 {
    // Adding 2^23 leaves the value rounded to the nearest whole number in
    // the low bits of the float.
    const SHIFT: f32 = 8_388_608.0;
    let gain = tables().to_steps[scale_factor as usize];
    let bias = rounding - 0.5;
    let mut all = 0;
    for (q, &root) in out.iter_mut().zip(roots) {
        let value = (root * gain + bias).max(0.0);
        *q = ((value + SHIFT).to_bits() & 0x3fff) as i32;
        all |= *q;
    }
    all
}

/// The squared error of a band's magnitudes after quantising.
#[inline]
pub(crate) fn distortion(magnitudes: &[f32], q: &[i32], scale_factor: i32) -> f32 {
    let t = tables();
    let gain = t.gain[scale_factor as usize];
    let powers: &[f32; 8192] = t.powers[..].try_into().unwrap_or(&[0.0; 8192]);
    let mut sums = [0.0f32; 4];
    for (x, q) in magnitudes.as_chunks::<4>().0.iter().zip(q.as_chunks::<4>().0) {
        for i in 0..4 {
            let error = x[i] - gain * powers[(q[i] & 8191) as usize];
            sums[i] += error * error;
        }
    }
    sums[0] + sums[1] + sums[2] + sums[3]
}

/// Bits an escape sequence takes after the codeword.
#[inline]
fn escape_bits(q: i32) -> u32 {
    if q >= 16 {
        // N ones, a zero and N + 4 bits, where 2^(N + 4) is the highest bit.
        2 * q.ilog2() - 3
    } else {
        0
    }
}

/// The bits of a band's magnitudes, signs included, in the best codebook.
/// `all` is all of them combined by a bitwise or.
#[inline]
pub(crate) fn fewest_bits(q: &[i32], all: i32) -> u32 {
    let t = tables();
    if all >= 16 {
        let mut bits = 0;
        for v in q.as_chunks::<2>().0 {
            let index = (v[0].min(16) * 17 + v[1].min(16)) as usize;
            bits += u32::from(t.pairs[index][6]) + escape_bits(v[0]) + escape_bits(v[1]);
        }
        return bits;
    }
    let mut index = [0i32; 256];
    let mut best = u16::MAX;
    if all > 1 {
        let table: &[[u16; 8]; 289] = t.pairs[..].try_into().unwrap_or(&[[0; 8]; 289]);
        let mut sums = [0u16; 8];
        for part in q.chunks(512) {
            let index = &mut index[..part.len() / 2];
            for (i, v) in index.iter_mut().zip(part.as_chunks::<2>().0) {
                *i = v[0] * 17 + v[1];
            }
            for i in index {
                let row = &table[(*i as usize).min(288)];
                for (sum, bits) in sums.iter_mut().zip(row) {
                    *sum = sum.saturating_add(*bits);
                }
            }
        }
        best = sums[..7].iter().copied().fold(best, u16::min);
    }
    if all < 4 && (all < 2 || q.iter().all(|&v| v <= 2)) {
        let table: &[[u16; 4]; 81] = t.quads[..].try_into().unwrap_or(&[[0; 4]; 81]);
        let mut sums = [0u16; 4];
        for part in q.chunks(1024) {
            let index = &mut index[..part.len() / 4];
            for (i, v) in index.iter_mut().zip(part.as_chunks::<4>().0) {
                *i = v[0] * 27 + v[1] * 9 + v[2] * 3 + v[3];
            }
            for i in index {
                let row = &table[(*i as usize).min(80)];
                for (sum, bits) in sums.iter_mut().zip(row) {
                    *sum = sum.saturating_add(*bits);
                }
            }
        }
        best = sums.iter().copied().fold(best, u16::min);
    }
    u32::from(best)
}

/// The exact bits of a band's signed values in every codebook, or
/// [`IMPOSSIBLE`]. A band of zeros costs nothing in codebook 0; in any other
/// it also takes a scale factor difference of zero, one bit.
pub(crate) fn bits_by_codebook(q: &[i32]) -> [u16; BOOKS] {
    let t = tables();
    let mut bits = [IMPOSSIBLE; BOOKS];
    let all = q.iter().fold(0, |all, v| all | v.abs());
    let largest = if all < 2 { all } else { q.iter().fold(0, |most, v| most.max(v.abs())) };
    if largest == 0 {
        bits[0] = 0;
        let (quads, pairs) = (q.len() as u16 / 4, q.len() as u16 / 2);
        for (sum, one) in bits[1..5].iter_mut().zip(t.quads[0]) {
            *sum = 1 + quads * one;
        }
        for (sum, one) in bits[5..12].iter_mut().zip(t.pairs[0]) {
            *sum = 1 + pairs * one;
        }
        return bits;
    }
    if largest <= 2 {
        let mut sums = [0u16; 4];
        for v in q.as_chunks::<4>().0 {
            let v = v.map(|v| v.abs());
            let row = &t.quads[(((v[0] * 3 + v[1]) * 3 + v[2]) * 3 + v[3]) as usize];
            for (sum, bits) in sums.iter_mut().zip(row) {
                *sum = sum.saturating_add(*bits);
            }
        }
        bits[1..5].copy_from_slice(&sums);
        if largest == 1 {
            let mut sums = [0u16; 2];
            for v in q.as_chunks::<4>().0 {
                let row = &t.signed_quads[(((v[0] * 3 + v[1]) * 3 + v[2]) * 3 + v[3] + 40) as usize];
                sums = [sums[0] + row[0], sums[1] + row[1]];
            }
            bits[1..3].copy_from_slice(&sums);
        }
    }
    let mut sums = [0u16; 8];
    let mut escapes = 0;
    for v in q.as_chunks::<2>().0 {
        let v = v.map(|v| v.abs());
        let row = &t.pairs[(v[0].min(16) * 17 + v[1].min(16)) as usize];
        for (sum, bits) in sums.iter_mut().zip(row) {
            *sum = sum.saturating_add(*bits);
        }
        if largest >= 16 {
            escapes += escape_bits(v[0]) + escape_bits(v[1]);
        }
    }
    sums[6] += escapes as u16;
    if largest <= 4 {
        let mut signed = [0u16; 2];
        for v in q.as_chunks::<2>().0 {
            let row = &t.signed_pairs[(v[0] * 9 + v[1] + 40) as usize];
            signed = [signed[0] + row[0], signed[1] + row[1]];
        }
        sums[..2].copy_from_slice(&signed);
    }
    for (bits, sum) in bits[5..12].iter_mut().zip(sums) {
        *bits = sum.min(IMPOSSIBLE);
    }
    for bits in &mut bits[1..5] {
        *bits = (*bits).min(IMPOSSIBLE);
    }
    bits
}

/// Write a band's values in `codebook`, 1 to 11.
pub(crate) fn write_values(w: &mut crate::codec::sound_coding::bits::BitWriter, codebook: usize, q: &[i32]) {
    let (dimension, unsigned, _) = SHAPES[codebook - 1];
    for v in q.chunks_exact(dimension) {
        let (index, _) = symbol(codebook, v);
        let (length, code) = SPECTRUM[codebook - 1][index];
        w.put(u32::from(code), u32::from(length));
        if unsigned {
            for &value in v.iter().filter(|&&value| value != 0) {
                w.put(u32::from(value < 0), 1);
            }
        }
        if codebook == 11 {
            for magnitude in v.iter().map(|v| v.unsigned_abs()).filter(|&m| m >= 16) {
                let width = magnitude.ilog2();
                let ones = width - 4;
                w.put((1 << (ones + 1)) - 2, ones + 1);
                w.put(magnitude - (1 << width), width);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::aac::decoder::bits::BitReader;
    use crate::codec::aac::decoder::huffman::spectral_values;
    use crate::codec::aac::decoder::spectrum::inverse_quantise;
    use crate::codec::sound_coding::bits::BitWriter;

    /// 64 values up to `largest`, the largest among them, with zeros mixed in.
    fn values(largest: i32) -> Vec<i32> {
        let mut state = largest as u32 + 1;
        let mut out: Vec<i32> = (0..64)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as i32 % (2 * largest + 1) - largest
            })
            .collect();
        out[5] = largest;
        out[6] = -largest;
        out[12..24].fill(0);
        out
    }

    /// What every codebook writes is as long as it was counted, and the
    /// decoder reads the same values back.
    #[test]
    fn every_codebook_counts_and_writes_what_the_decoder_reads() {
        for largest in [1, 2, 3, 4, 5, 7, 8, 12, 13, 15, 16, 17, 31, 32, 100, 1023, 4095, 4096, 8191] {
            let q = values(largest);
            let costs = bits_by_codebook(&q);
            assert_eq!(costs[0], IMPOSSIBLE);
            let mut least = u32::MAX;
            for codebook in 1..=11 {
                if largest > [1, 1, 2, 2, 4, 4, 7, 7, 12, 12, LARGEST][codebook - 1] {
                    assert!(costs[codebook] >= 4096, "codebook {codebook} cannot hold {largest}");
                    continue;
                }
                let mut w = BitWriter::new();
                write_values(&mut w, codebook, &q);
                assert_eq!(usize::from(costs[codebook]), w.bit_length(), "codebook {codebook}, up to {largest}");
                least = least.min(costs[codebook].into());
                let bytes = w.finish();
                let mut r = BitReader::new(&bytes);
                let dimension = if codebook <= 4 { 4 } else { 2 };
                for (i, want) in q.chunks(dimension).enumerate() {
                    let mut got = [0; 4];
                    spectral_values(codebook as u8, &mut r, &mut got).unwrap();
                    assert_eq!(&got[..dimension], want, "codebook {codebook}, up to {largest}, group {i}");
                }
            }
            // The quick count for the search ignores the few codewords that
            // differ from their mirror image's.
            let magnitudes: Vec<i32> = q.iter().map(|v| v.abs()).collect();
            let quick = fewest_bits(&magnitudes, magnitudes.iter().fold(0, |all, v| all | v));
            assert!(quick.abs_diff(least) <= 6, "up to {largest}: {quick} for {least}");
        }
    }

    #[test]
    fn zeros_are_free_only_in_codebook_0() {
        let costs = bits_by_codebook(&[0; 16]);
        assert_eq!(costs[0], 0);
        assert!(costs[1..=11].iter().all(|&c| c > 1 && c < 100));
        assert!(costs[12..].iter().all(|&c| c == IMPOSSIBLE));
    }

    /// The largest value there can be is quantised to no more than 8191 at
    /// the smallest scale factor allowed for it, and comes back within a
    /// quantiser step.
    #[test]
    fn quantises_up_to_8191() {
        for peak in [1.0f32, 700.0, 9e4, 3.3e4 * 512.0] {
            let magnitudes = [peak, peak * 0.5, peak * 1e-3, 0.0];
            let roots = magnitudes.map(|x| x.powf(0.75));
            let least = smallest_scale(roots[0]);
            for scale in least..(least + 40).min(256) {
                let mut q = [0; 4];
                quantise(&roots, scale, 0.4, &mut q);
                assert!(q[0] <= LARGEST);
                assert!(scale > least || q[0] > 6000 || least == 0, "{peak}: {} at the smallest scale", q[0]);
                let gain = 2f32.powf(0.25 * (scale - 100) as f32);
                let mut error = 0.0;
                for (&x, &q) in magnitudes.iter().zip(&q) {
                    let (below, above) = (inverse_quantise((q - 1).max(0)) * gain, inverse_quantise((q + 1).min(LARGEST)) * gain);
                    let back = inverse_quantise(q) * gain;
                    assert!(x * 1.0001 >= below && (x <= above * 1.0001 || q == LARGEST), "{x} became {back}");
                    error += (x - back) * (x - back);
                }
                let counted = distortion(&magnitudes, &q, scale);
                assert!((counted - error).abs() <= 1e-3 * error + 1e-6 * peak * peak * 1e-6, "{counted} {error}");
            }
        }
    }
}
