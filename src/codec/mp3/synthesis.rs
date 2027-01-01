//! The polyphase synthesis filter bank every layer ends in: ISO/IEC 11172-3
//! section 2.4.3.2.2 (figure A.2). 32 subband samples go in, 32 sound
//! samples come out, each the sum of 16 windowed values from the last 16
//! matrixing steps.
//!
//! The matrixing, 64 values of a cosine transform of the 32 inputs, is a
//! 32-point type II cosine transform whose output repeats with signs. That
//! is split in halves until two points are left.

use std::sync::OnceLock;

/// The first half and the middle of the window `D` of table B.3, times
/// 65536. The rest follows from its symmetry. Taken from `minimp3.h` (public
/// domain, CC0).
const WINDOW_HALF: [i32; 257] = [
    0, -1, -1, -1, -1, -1, -1, -2, -2, -2, -2, -3, -3, -4, -4, -5, -5, -6, -7, -7, -8, -9, -10,
    -11, -13, -14, -16, -17, -19, -21, -24, -26, -29, -31, -35, -38, -41, -45, -49, -53, -58, -63,
    -68, -73, -79, -85, -91, -97, -104, -111, -117, -125, -132, -139, -147, -154, -161, -169, -176,
    -183, -190, -196, -202, -208, 213, 218, 222, 225, 227, 228, 228, 227, 224, 221, 215, 208, 200,
    189, 177, 163, 146, 127, 106, 83, 57, 29, -2, -36, -72, -111, -153, -197, -244, -294, -347,
    -401, -459, -519, -581, -645, -711, -779, -848, -919, -991, -1064, -1137, -1210, -1283, -1356,
    -1428, -1498, -1567, -1634, -1698, -1759, -1817, -1870, -1919, -1962, -2001, -2032, -2057,
    -2075, -2085, -2087, -2080, -2063, 2037, 2000, 1952, 1893, 1822, 1739, 1644, 1535, 1414, 1280,
    1131, 970, 794, 605, 402, 185, -45, -288, -545, -814, -1095, -1388, -1692, -2006, -2330, -2663,
    -3004, -3351, -3705, -4063, -4425, -4788, -5153, -5517, -5879, -6237, -6589, -6935, -7271,
    -7597, -7910, -8209, -8491, -8755, -8998, -9219, -9416, -9585, -9727, -9838, -9916, -9959,
    -9966, -9935, -9863, -9750, -9592, -9389, -9139, -8840, -8492, -8092, -7640, -7134, 6574, 5959,
    5288, 4561, 3776, 2935, 2037, 1082, 70, -998, -2122, -3300, -4533, -5818, -7154, -8540, -9975,
    -11455, -12980, -14548, -16155, -17799, -19478, -21189, -22929, -24694, -26482, -28289, -30112,
    -31947, -33791, -35640, -37489, -39336, -41176, -43006, -44821, -46617, -48390, -50137, -51853,
    -53534, -55178, -56778, -58333, -59838, -61289, -62684, -64019, -65290, -66494, -67629, -68692,
    -69679, -70590, -71420, -72169, -72835, -73415, -73908, -74313, -74630, -74856, -74992, 75038,
];

/// Steps whose matrixing output the window still reaches.
const STEPS: usize = 16;

struct Tables {
    /// The window in 16 rows of 32.
    window: [[f32; 32]; STEPS],
    /// `1 / (2 cos(pi (2n + 1) / 2N))` for transforms of N = 32, 16, 8, 4 and
    /// 2 points, one after the other: 16 + 8 + 4 + 2 + 1 values.
    secants: [f32; 31],
}

/// Coefficient `i` of the window, 0 to 511.
pub(crate) fn window(i: usize) -> f64 {
    let value = if i <= 256 {
        WINDOW_HALF[i]
    } else if i.is_multiple_of(64) {
        WINDOW_HALF[512 - i]
    } else {
        -WINDOW_HALF[512 - i]
    };
    f64::from(value) / 65536.0
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut secants = [0f32; 31];
        let mut next = 0;
        for size in [32usize, 16, 8, 4, 2] {
            for n in 0..size / 2 {
                let angle = std::f64::consts::PI * (2 * n + 1) as f64 / (2 * size) as f64;
                secants[next] = (0.5 / angle.cos()) as f32;
                next += 1;
            }
        }
        Tables {
            window: std::array::from_fn(|row| {
                std::array::from_fn(|i| window(32 * row + i) as f32)
            }),
            secants,
        }
    })
}

/// The synthesis filter bank of one channel.
#[derive(Debug, Clone)]
pub(crate) struct Synthesis {
    /// The matrixing output `V` of the last 16 steps, as a ring.
    steps: [[f32; 64]; STEPS],
    newest: usize,
}

impl Synthesis {
    pub(crate) fn new() -> Synthesis {
        Synthesis { steps: [[0.0; 64]; STEPS], newest: 0 }
    }

    pub(crate) fn reset(&mut self) {
        *self = Synthesis::new();
    }

    /// One sample of each subband in, 32 sound samples out.
    pub(crate) fn process(&mut self, subbands: &[f32; 32], out: &mut [f32; 32]) {
        let tables = tables();
        self.newest = (self.newest + STEPS - 1) % STEPS;
        matrix(subbands, &tables.secants, &mut self.steps[self.newest]);

        // Row by row: even rows take the first half of an even step, odd
        // rows the second half of an odd one.
        *out = [0.0; 32];
        for (age, row) in tables.window.iter().enumerate() {
            let step = &self.steps[(self.newest + age) % STEPS];
            let half = if age % 2 == 0 { &step[..32] } else { &step[32..] };
            for ((out, &v), &d) in out.iter_mut().zip(half).zip(row) {
                *out += v * d;
            }
        }
    }
}

/// `v[i] = sum_k s[k] cos((16 + i)(2k + 1) pi / 64)`, for i = 0 to 63.
fn matrix(s: &[f32; 32], secants: &[f32; 31], v: &mut [f32; 64]) {
    let t = dct2_32(s, secants);
    // The transform gives the cosines of 0 to 31; those of 32 to 79 are the
    // same with other signs, and that of 32 is 0.
    v[..16].copy_from_slice(&t[16..]);
    v[16] = 0.0;
    for i in 17..49 {
        v[i] = -t[48 - i];
    }
    for i in 49..64 {
        v[i] = -t[i - 48];
    }
}

/// One halving of a type II transform of `$size` points: the sums of
/// mirrored inputs give the even outputs; the differences, over twice the
/// cosine, give sums of which neighbours add up to the odd ones.
macro_rules! dct2_split {
    ($name:ident, $size:literal, $half:literal, $next:ident) => {
        #[inline]
        fn $name(x: &[f32; $size], secants: &[f32]) -> [f32; $size] {
            let (own, rest) = secants.split_at($half);
            let mut sums = [0f32; $half];
            let mut differences = [0f32; $half];
            for n in 0..$half {
                let (a, b) = (x[n], x[$size - 1 - n]);
                sums[n] = a + b;
                differences[n] = (a - b) * own[n];
            }
            let even = $next(&sums, rest);
            let odd = $next(&differences, rest);
            let mut out = [0f32; $size];
            for m in 0..$half {
                out[2 * m] = even[m];
                out[2 * m + 1] = odd[m] + if m + 1 < $half { odd[m + 1] } else { 0.0 };
            }
            out
        }
    };
}

dct2_split!(dct2_32, 32, 16, dct2_16);
dct2_split!(dct2_16, 16, 8, dct2_8);
dct2_split!(dct2_8, 8, 4, dct2_4);
dct2_split!(dct2_4, 4, 2, dct2_2);

#[inline]
fn dct2_2(x: &[f32; 2], secants: &[f32]) -> [f32; 2] {
    [x[0] + x[1], (x[0] - x[1]) * secants[0]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filter bank as section 2.4.3.2.2 writes it, with a shifted `V`
    /// of 1024 values and direct sums.
    struct Direct {
        v: Vec<f64>,
    }

    impl Direct {
        fn process(&mut self, s: &[f32; 32]) -> [f64; 32] {
            self.v.copy_within(0..960, 64);
            for i in 0..64 {
                self.v[i] = (0..32)
                    .map(|k| {
                        let angle = ((16 + i) * (2 * k + 1)) as f64 * std::f64::consts::PI / 64.0;
                        angle.cos() * f64::from(s[k])
                    })
                    .sum();
            }
            std::array::from_fn(|j| {
                (0..8)
                    .map(|i| {
                        self.v[128 * i + j] * window(64 * i + j)
                            + self.v[128 * i + 96 + j] * window(64 * i + 32 + j)
                    })
                    .sum()
            })
        }
    }

    #[test]
    fn matches_the_direct_sum() {
        let mut fast = Synthesis::new();
        let mut direct = Direct { v: vec![0.0; 1024] };
        let mut state = 1u32;
        for step in 0..40 {
            let input: [f32; 32] = std::array::from_fn(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 8) as f32 / 8_388_608.0 - 1.0
            });
            let mut got = [0.0; 32];
            fast.process(&input, &mut got);
            for (j, (&got, want)) in got.iter().zip(direct.process(&input)).enumerate() {
                assert!(
                    (f64::from(got) - want).abs() < 1e-5,
                    "step {step} sample {j}: {got} against {want}"
                );
            }
        }
        fast.reset();
        let mut got = [1.0; 32];
        fast.process(&[0.0; 32], &mut got);
        assert_eq!(got, [0.0; 32]);
    }

    #[test]
    fn the_window_has_the_symmetry_of_table_b3() {
        assert_eq!(window(0), 0.0);
        assert!((window(1) + 0.000_015_259).abs() < 1e-8);
        assert!((window(64) - 0.003_250_122).abs() < 1e-8);
        assert!((window(256) - 1.144_989_014).abs() < 1e-8);
        assert!((window(257) - 1.144_287_109).abs() < 1e-8);
        assert!((window(448) - 0.003_250_122).abs() < 1e-8);
        assert!((window(511) - 0.000_015_259).abs() < 1e-8);
    }
}
