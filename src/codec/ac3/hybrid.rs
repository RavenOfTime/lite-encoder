//! The adaptive hybrid transform, clause E.2.4: a second transform over the
//! six blocks of a frame, for sound that hardly changes in that time, with
//! quantizers of its own.

use super::bits::BitReader;
use super::vectors::{
    VECTORS_1, VECTORS_2, VECTORS_3, VECTORS_4, VECTORS_5, VECTORS_6, VECTORS_7,
};

/// The mantissas of one bin in the six blocks.
type Six = [f32; 6];

/// How much louder noise has to be here than in other channels, in place of
/// mantissas that are not there: the second transform adds up the power of six
/// mantissas. This stands for noise from -0.5 to 0.5 in each, which clause
/// 6.3.4 allows.
pub(super) const NOISE_LEVEL: f32 = 1.732_050_8;

const FRACTION: f32 = 1.0 / 32768.0;

/// Mantissa bits by quantizer (table E.2.2), from quantizer 8 on.
const BITS: [u8; 12] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// Constants for large mantissas, `a` and `b` of table E.2.6, from quantizer 8
/// on: for a gain of 1 `a`, for 2 and 4 `a` and `b` of positive and of negative
/// values.
const LARGE: [[i16; 7]; 12] = {
    const fn row(row: [u16; 7]) -> [i16; 7] {
        let mut signed = [0; 7];
        let mut i = 0;
        while i < 7 {
            signed[i] = row[i] as i16;
            i += 1;
        }
        signed
    }
    [
        row([0x1249, 0xd555, 0x4000, 0xeaab, 0xedb7, 0x2000, 0xfb6e]),
        row([0x0889, 0xc925, 0x4000, 0xd249, 0xe666, 0x2000, 0xeccd]),
        row([0x0421, 0xc444, 0x4000, 0xc889, 0xe319, 0x2000, 0xe632]),
        row([0x0208, 0xc211, 0x4000, 0xc421, 0xe186, 0x2000, 0xe30c]),
        row([0x0102, 0xc104, 0x4000, 0xc208, 0xe0c2, 0x2000, 0xe183]),
        row([0x0081, 0xc081, 0x4000, 0xc102, 0xe060, 0x2000, 0xe0c1]),
        row([0x0040, 0xc040, 0x4000, 0xc081, 0xe030, 0x2000, 0xe060]),
        row([0x0020, 0xc020, 0x4000, 0xc040, 0xe018, 0x2000, 0xe030]),
        row([0x0010, 0xc010, 0x4000, 0xc020, 0xe00c, 0x2000, 0xe018]),
        row([0x0008, 0, 0, 0, 0, 0, 0]),
        row([0x0002, 0, 0, 0, 0, 0, 0]),
        row([0; 7]),
    ]
};

/// How many times as loud the encoder has made the small mantissas of a bin.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Gain {
    One,
    Two,
    Four,
}

/// Reads the mantissas of one channel for all six blocks, one row for each
/// quantizer. A row without a quantizer is zero.
///
/// `false` if there is a code word that no encoder writes.
pub(super) fn read(r: &mut BitReader, quantizers: &[u8], out: &mut [Six]) -> bool {
    let mode = r.read(2);
    // The quantizers that have a gain.
    let with_gain = match mode {
        0 => 8..8,
        1 => 8..12,
        _ => 8..17,
    };
    let mut gains = [Gain::One; 256];
    let mut valid = true;
    {
        let count = quantizers.iter().filter(|q| with_gain.contains(*q)).count();
        let gains = &mut gains[..count];
        if mode == 3 {
            for group in gains.chunks_mut(3) {
                let code = r.read(5);
                valid &= code < 27;
                for (gain, code) in group.iter_mut().zip([code / 9, code / 3 % 3, code % 3]) {
                    *gain = [Gain::One, Gain::Two, Gain::Four][code as usize % 3];
                }
            }
        } else {
            let large = if mode == 1 { Gain::Two } else { Gain::Four };
            for gain in gains {
                *gain = if r.flag() { large } else { Gain::One };
            }
        }
    }
    let mut gains = gains.iter();
    for (&quantizer, out) in quantizers.iter().zip(out) {
        let spectrum = match quantizer {
            0 => {
                *out = [0.0; 6];
                continue;
            }
            1 => vector(&VECTORS_1, r, 2),
            2 => vector(&VECTORS_2, r, 3),
            3 => vector(&VECTORS_3, r, 4),
            4 => vector(&VECTORS_4, r, 5),
            5 => vector(&VECTORS_5, r, 7),
            6 => vector(&VECTORS_6, r, 8),
            7 => vector(&VECTORS_7, r, 9),
            _ => {
                let gain = if with_gain.contains(&quantizer) {
                    gains.next().copied().unwrap_or(Gain::One)
                } else {
                    Gain::One
                };
                std::array::from_fn(|_| scalar(r, usize::from(quantizer - 8).min(11), gain))
            }
        };
        *out = inverse(&spectrum);
    }
    valid
}

fn vector(table: &[[i16; 6]], r: &mut BitReader, bits: u32) -> Six {
    table[r.read(bits) as usize].map(|v| f32::from(v) * FRACTION)
}

/// One mantissa, clause E.2.4.4.2. `row` counts from quantizer 8.
fn scalar(r: &mut BitReader, row: usize, gain: Gain) -> f32 {
    let bits = u32::from(BITS[row]);
    let [one, two, two_up, two_down, four, four_up, four_down] =
        LARGE[row].map(|v| f32::from(v) * FRACTION);
    let fraction = |value: i32, bits: u32| value as f32 / (1u32 << (bits - 1)) as f32;
    // A small mantissa is short. The lowest value of its code is a mark: the
    // mantissa is large, and follows.
    let (small_bits, large_bits, small_gain, slope, up, down) = match gain {
        Gain::One => {
            let value = fraction(r.read_signed(bits), bits);
            return value + value * one;
        }
        Gain::Two => (bits - 1, bits - 1, 0.5, two, two_up, two_down),
        Gain::Four => (bits - 2, bits, 0.25, four, four_up, four_down),
    };
    let small = r.read_signed(small_bits);
    if small != -(1 << (small_bits - 1)) {
        return fraction(small, small_bits) * small_gain;
    }
    let value = fraction(r.read_signed(large_bits), large_bits);
    value + value * slope + if value >= 0.0 { up } else { down }
}

/// The inverse of the second transform, clause E.2.4.5.
fn inverse(x: &Six) -> Six {
    // sqrt(2) cos(j pi / 12).
    const C1: f32 = 1.366_025_4;
    const C2: f32 = 1.224_744_9;
    const C3: f32 = 1.0;
    const C4: f32 = 0.707_106_77;
    const C5: f32 = 0.366_025_4;
    const ROOT: f32 = std::f32::consts::SQRT_2;
    // The even rows are the same for the blocks m and 5 - m, the odd ones
    // opposite.
    let even = [
        x[0] + C2 * x[2] + C4 * x[4],
        x[0] - ROOT * x[4],
        x[0] - C2 * x[2] + C4 * x[4],
    ];
    let odd = [
        C1 * x[1] + C3 * x[3] + C5 * x[5],
        C3 * x[1] - C3 * x[3] - C3 * x[5],
        C5 * x[1] - C3 * x[3] + C1 * x[5],
    ];
    std::array::from_fn(|m| {
        if m < 3 { even[m] + odd[m] } else { even[5 - m] - odd[5 - m] }
    })
}

#[cfg(test)]
mod tests {
    use super::super::mantissas::Noise;
    use super::*;

    #[test]
    fn the_second_transform_matches_its_definition() {
        let x: Six = [0.3, -0.2, 0.7, 0.11, -0.5, 0.05];
        let got = inverse(&x);
        for (m, got) in got.into_iter().enumerate() {
            let want: f64 = (0..6)
                .map(|j| {
                    let angle =
                        (j * (2 * m + 1)) as f64 * std::f64::consts::PI / 12.0;
                    let weight = if j == 0 { 1.0 } else { 2f64.sqrt() };
                    weight * f64::from(x[j]) * angle.cos()
                })
                .sum();
            assert!((f64::from(got) - want).abs() < 1e-6, "{m}: {got} {want}");
        }
    }

    #[test]
    fn noise_is_as_loud_as_that_of_six_mantissas() {
        const COUNT: usize = 6000;
        let power = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>() / COUNT as f32;
        let mut noise = Noise::new(5);
        let mut one = [0.0; COUNT];
        noise.fill(&[0; COUNT], &[0; COUNT], NOISE_LEVEL, &mut one);
        let six: Vec<f32> = (0..COUNT / 6)
            .flat_map(|_| inverse(&std::array::from_fn(|_| 0.5 * noise.next())))
            .collect();
        let ratio = power(&one) / power(&six);
        assert!((ratio - 1.0).abs() < 0.1, "{ratio}");
    }

    /// The values that a code for quantizer 8, of 3 bits, can give.
    fn values(gain: Gain, codes: &[(u32, u32)]) -> Vec<f32> {
        codes
            .iter()
            .map(|&(code, bits)| {
                let bytes = (code << (32 - bits)).to_be_bytes();
                let mut r = BitReader::new(&bytes);
                let value = scalar(&mut r, 0, gain);
                assert_eq!(r.position(), bits as usize);
                value
            })
            .collect()
    }

    #[test]
    fn small_and_large_mantissas_follow_table_e_2_5() {
        let near = |got: Vec<f32>, want: &[f32]| {
            assert_eq!(got.len(), want.len());
            for (got, want) in got.iter().zip(want) {
                assert!((got - want).abs() < 1e-4, "{got} {want}");
            }
        };
        // Seven steps of 2/7.
        let codes = [(5, 3), (0, 3), (1, 3), (3, 3)];
        near(values(Gain::One, &codes), &[-6.0 / 7.0, 0.0, 2.0 / 7.0, 6.0 / 7.0]);
        // Gain 2: two bits in quarters, or the mark and two more bits, in
        // steps of a third from a half.
        let codes = [(1, 2), (3, 2), (0b1000, 4), (0b1001, 4), (0b1011, 4), (0b1010, 4)];
        let want = [0.25, -0.25, 0.5, 5.0 / 6.0, -0.5, -5.0 / 6.0];
        near(values(Gain::Two, &codes), &want);
        // Gain 4: one bit, zero or the mark; then three bits, in steps of 3/14
        // from a quarter.
        let codes = [(0, 1), (0b1000, 4), (0b1001, 4), (0b1111, 4), (0b1100, 4)];
        let want = [0.0, 0.25, 0.25 + 3.0 / 14.0, -0.25, -0.25 - 9.0 / 14.0];
        near(values(Gain::Four, &codes), &want);
    }

    #[test]
    fn gains_come_before_the_mantissas() {
        // Mode 3, one word for the gains 2, 1 and 4 of the three bins that
        // have one, a vector, then the mantissas.
        let mut bits = String::from("11");
        bits += &format!("{:05b}", 9 + 2);
        bits += "11"; // the vector of the first bin
        bits += &"01".repeat(6); // gain 2, small
        bits += &"001".repeat(6); // gain 1
        bits += &"0".repeat(6); // gain 4, small
        bits += &format!("{:012b}", 1).repeat(6); // quantizer 17 has no gain
        let length = bits.len();
        while bits.len() % 8 != 0 {
            bits.push('1');
        }
        let bytes: Vec<u8> = (0..bits.len() / 8)
            .map(|i| u8::from_str_radix(&bits[8 * i..8 * i + 8], 2).unwrap())
            .collect();
        let mut r = BitReader::new(&bytes);
        let mut out = [[9.0; 6]; 6];
        assert!(read(&mut r, &[1, 8, 0, 8, 8, 17], &mut out));
        assert_eq!(r.position(), length);
        assert_eq!(out[0], inverse(&VECTORS_1[3].map(|v| f32::from(v) / 32768.0)));
        assert_eq!(out[1], inverse(&[0.25; 6]));
        assert_eq!(out[2], [0.0; 6]);
        assert!((out[3][2] - inverse(&[2.0 / 7.0; 6])[2]).abs() < 1e-4);
        assert_eq!(out[4], [0.0; 6]);
        assert!(out[5][0].abs() < 0.01 && out[5][0] != 0.0);
    }
}
